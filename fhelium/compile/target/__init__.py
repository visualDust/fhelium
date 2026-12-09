"""Platform graphs and single-device compilation views.

A :class:`Platform` describes compute, memory and fabric nodes, reusable device components, physical link segments and transfer routes. A :class:`Target` is the compilation view of one GPU, with its compute properties, memory hierarchy and host routes. :meth:`Platform.view` exposes the Target field paths used by device-local passes and DLTI.

Each leaf field carries a provenance: ``device`` for discovery, ``nominal`` for specifications, ``calibrated`` for measurements, ``class`` for parameters shared by a hardware or route class, and ``supplied`` for caller changes. :meth:`Target.local` combines generic defaults, discovered properties and local calibration. :meth:`Platform.local` assembles physical instances and shared resources.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._platform import Platform

FORMAT = "fhelium-target-1"
SOURCES = ("device", "nominal", "calibrated", "class", "supplied")


@dataclass(frozen=True)
class Identity:
    """The identity of a Target: Backend type (``"cuda"`` or ``"hip"``), architecture (``"sm_120"`` or the HIP ``gcnArchName``), model name and enforced power limit in watts.

    The power limit belongs to the identity because devices of one model name and specification sustain different clocks and bandwidths under different power limits.
    """

    backend: str
    architecture: str
    name: str
    power_limit_watts: float | None


@dataclass(frozen=True)
class Device:
    """A GPU as a compute node.

    ``clock_hz`` is the sustained SM clock under integer load and ``max_clock_hz`` the specified maximum. ``modmul_throughput`` gives Montgomery modular multiplications per second of the whole device by residue width (``"int32"``, ``"int64"``). ``launch_seconds`` is the device-side interval between consecutive kernels launched on one stream and ``graph_node_seconds`` the interval per kernel node of a replayed CUDA Graph. ``sustained_clock_hz`` is the SM clock while CKKS key switches run back to back for several seconds, which a power limit can hold below ``clock_hz``, the clock of a short burst at which ``modmul_throughput`` is measured. ``block_seconds`` is the device-wide interval between the dispatches of consecutive thread blocks of one kernel, which bounds the time of a kernel of many short blocks. ``l2_sector_rate`` is the attainable L2 read-sector throughput in bytes/s for scattered gathers, and ``l2_request_rate`` is their 128-byte line-request throughput in requests/s. ``memory`` names the device-memory node and ``caches`` the cache nodes from nearest to farthest.
    """

    name: str
    multiprocessors: int
    clock_hz: float
    sustained_clock_hz: float
    max_clock_hz: float
    warp_size: int
    max_warps_per_multiprocessor: int
    max_blocks_per_multiprocessor: int
    registers_per_multiprocessor: int
    max_registers_per_thread: int
    shared_memory_per_multiprocessor: int
    max_shared_memory_per_block: int
    modmul_throughput: Mapping[str, float]
    launch_seconds: float
    graph_node_seconds: float
    block_seconds: float
    memory: str
    caches: tuple[str, ...]
    l2_sector_rate: float | None = None
    l2_request_rate: float | None = None


@dataclass(frozen=True)
class Memory:
    """A storage node of kind ``"cache"``, ``"device"`` or ``"host"``.

    Bandwidths are attainable bytes per second: ``read_bandwidth`` for reads, ``write_bandwidth`` for writes and ``copy_bandwidth`` for bytes moved (read plus written) by a copy within the node; host memory has no bandwidth entries. ``reuse_capacity_bytes`` of a cache is the size of data written by one kernel up to which the next kernel reads at least 90% of it from the cache. ``latency_seconds`` is the time of one dependent load served by the node (a cache hit, or for device memory a miss of every cache); host memory has none. The device memory of a local Target has ``capacity_bytes`` rounded down to whole GiB, so that devices of one model share compilations.
    """

    name: str
    kind: str
    capacity_bytes: int
    read_bandwidth: float | None
    write_bandwidth: float | None
    copy_bandwidth: float | None = None
    reuse_capacity_bytes: int | None = None
    latency_seconds: float | None = None


@dataclass(frozen=True)
class Link:
    """A directed host route in a single-device compilation view.

    ``modes`` maps pinned/pageable modes to endpoint rate limits in bytes/s;
    ``fixed_seconds`` is the route's fixed interval. Physical sharing is held
    by the containing Platform's directional and total link capacities.
    """

    source: str
    target: str
    modes: Mapping[str, Mapping[str, float | None]]
    fixed_seconds: float
    copy_engines: int

    @property
    def name(self) -> str:
        return f"{self.source}->{self.target}"


@dataclass(frozen=True)
class Target:
    """A single-GPU compilation view with identity, compute properties, memories, host links and field sources."""

    identity: Identity
    devices: tuple[Device, ...]
    memories: tuple[Memory, ...]
    links: tuple[Link, ...]
    sources: Mapping[str, str] = field(default_factory=dict, compare=False)
    _platform: Platform | None = field(default=None, compare=False, repr=False)
    node: str = field(default="gpu0", compare=False)

    # Construction ----------------------------------------------------------

    @classmethod
    def local(cls, device: Any = None, *, calibrated: bool = True) -> Target:
        """The Target of a local CUDA device (the current device when ``device`` is None): generic defaults, the device's queried properties and local calibration, in increasing precedence."""
        from ._device import query
        from ._calibration import configured_platform

        index = _device_index(device)
        if calibrated and (platform := configured_platform()) is not None:
            return platform.view(platform.device_nodes()[index])
        return dataclasses.replace(
            cls._from_local(*query(index), calibrated=calibrated),
            node=f"gpu{index}",
        )

    @classmethod
    def _from_local(
        cls,
        queried: dict[str, Any],
        defaults: dict[str, Any],
        *,
        calibrated: bool,
    ) -> Target:
        values = {path: (value, "nominal") for path, value in defaults.items()}
        identity = {
            key: queried[f"identity.{key}"]
            for key in Identity.__dataclass_fields__
        }
        values.update(
            (path, (value, "device")) for path, value in queried.items()
        )
        calibration = (
            load_calibration(_identity_key(identity)) if calibrated else None
        )
        if calibration is not None:
            values.update(
                (path, (value, "calibrated"))
                for path, value in calibration["values"].items()
            )
        return cls._from_flat(values)

    @classmethod
    def parse(cls, src: Mapping[str, Any] | str) -> Target:
        """Read a local platform name, JSON object text or Target dictionary."""
        from ._platform import Platform

        if isinstance(src, str) and src.lstrip().startswith("{"):
            src = json.loads(src)
        if isinstance(src, str) or src["format"] != FORMAT:
            platform = Platform.parse(src)
            node = next(
                name
                for name in platform.nodes
                if platform.instance(name).get("compute", {}).get("class")
                == "gpu"
            )
            return platform.view(node)
        return cls._from_flat(_layer(src))

    def replace(
        self,
        changes: Mapping[str, Any] | None = None,
        /,
        *,
        source: str = "supplied",
        **fields: Any,
    ) -> Target:
        """A copy with fields replaced by path, as a mapping (``{"memories.device.capacity_bytes": 24 << 30}``) or as keywords whose ``__`` separates path components (``memories__device__capacity_bytes=24 << 30``); replaced fields have source ``source``, ``"supplied"`` by default."""
        updates = dict(changes or {})
        updates.update(
            (key.replace("__", "."), value) for key, value in fields.items()
        )
        values = self.flat()
        for path in updates:
            if path not in values:
                raise KeyError(f"Target has no field {path!r}")
        values.update(
            (path, (value, source)) for path, value in updates.items()
        )
        changed = dataclasses.replace(self._from_flat(values), node=self.node)
        if self._platform is not None:
            return self._platform._replace_view(changed, updates, source=source)
        return changed

    # Access ----------------------------------------------------------------

    def get(self, path: str) -> Any:
        """The value of field ``path``."""
        node: Any = self
        for part in _split(path):
            if isinstance(node, Mapping):
                node = node[part]
            elif isinstance(node, tuple):
                node = next(item for item in node if item.name == part)
            else:
                node = getattr(node, part)
        return node

    @property
    def platform(self) -> Platform:
        """The containing Platform, or a single-device platform built from this Target's fields."""
        from ._platform import Platform

        return (
            self._platform
            if self._platform is not None
            else Platform.from_target(self, node=self.node)
        )

    @property
    def device(self) -> Device:
        return self.devices[0]

    def memory(self, name: str) -> Memory:
        return next(memory for memory in self.memories if memory.name == name)

    def link(self, source: str, target: str) -> Link:
        return next(
            link
            for link in self.links
            if link.source == source and link.target == target
        )

    @property
    def key(self) -> str:
        """The file-name identity of this Target's local calibration."""
        return _identity_key(dataclasses.asdict(self.identity))

    def flat(self) -> dict[str, tuple[Any, str]]:
        """Leaf fields by path with their values and sources."""
        values: dict[str, tuple[Any, str]] = {}

        def put(path: str, value: Any) -> None:
            if isinstance(value, Mapping):
                for key, item in value.items():
                    put(f"{path}.{key}", item)
            else:
                values[path] = (value, self.sources.get(path, "nominal"))

        for item in dataclasses.fields(self.identity):
            put(f"identity.{item.name}", getattr(self.identity, item.name))
        # Collections are addressed by node name.
        for group, nodes in (
            ("devices", self.devices),
            ("memories", self.memories),
            ("links", self.links),
        ):
            for node in nodes:
                for item in dataclasses.fields(node):
                    if item.name != "name":
                        put(
                            f"{group}.{node.name}.{item.name}",
                            getattr(node, item.name),
                        )
        return values

    def dumps(self) -> dict[str, Any]:
        """Serialize the single-device values and their sources into a JSON-compatible dictionary."""
        flat = self.flat()
        return {
            "format": FORMAT,
            "values": {path: value for path, (value, _) in flat.items()},
            "sources": {path: source for path, (_, source) in flat.items()},
        }

    def system_spec(self) -> dict[str, dict[str, Any]]:
        """Entries of the DLTI system description by node: ``"identity"``, each device, memory and link (``"device->host"``), each a mapping from field name to value."""
        spec: dict[str, dict[str, Any]] = {}
        for path, (value, _) in self.flat().items():
            parts = path.split(".")
            node = parts[0] if parts[0] == "identity" else parts[1]
            spec.setdefault(node, {})[
                ".".join(parts[1:] if parts[0] == "identity" else parts[2:])
            ] = value
        return spec

    @classmethod
    def _from_flat(cls, values: Mapping[str, tuple[Any, str]]) -> Target:
        tree: dict[str, Any] = {}
        sources: dict[str, str] = {}
        for path, (value, source) in values.items():
            node = tree
            parts = _split(path)
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = value
            sources[path] = source
        identity = Identity(**tree["identity"])
        devices = tuple(
            Device(
                name=name,
                **{
                    **items,
                    "modmul_throughput": MappingProxyType(
                        dict(items["modmul_throughput"])
                    ),
                    "caches": tuple(items["caches"]),
                },
            )
            for name, items in tree["devices"].items()
        )
        memories = tuple(
            Memory(name=name, **items)
            for name, items in tree["memories"].items()
        )
        links = tuple(Link(**items) for items in tree["links"].values())
        return cls(
            identity, devices, memories, links, MappingProxyType(sources)
        )


def _split(path: str) -> list[str]:
    # Node names such as the link name "device->host" contain no dot.
    return path.split(".")


def _layer(record: Mapping[str, Any]) -> dict[str, tuple[Any, str]]:
    sources = record.get("sources", {})
    return {
        path: (value, sources.get(path, "class"))
        for path, value in record["values"].items()
    }


def _device_index(device: Any) -> int:
    import torch

    if device is None:
        return torch.cuda.current_device()
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError(f"Target.local requires a CUDA device, got {device}")
    return torch.cuda.current_device() if device.index is None else device.index


def _identity_key(identity: Mapping[str, Any]) -> str:
    power = identity.get("power_limit_watts")
    text = "-".join(
        str(part)
        for part in (
            identity["architecture"],
            identity["name"],
            None if power is None else f"{round(power)}w",
        )
        if part is not None
    )
    return re.sub(r"[^A-Za-z0-9_.]+", "-", text).strip("-").lower()


# Local calibration ---------------------------------------------------------


def calibration_directory() -> Path:
    """The ``targets`` directory under ``knobs.cache_dir``, or ``~/.cache/fhelium`` when compile-cache persistence is disabled."""
    from fhelium import knobs

    root = knobs.cache_dir
    if root is None:
        root = Path.home() / ".cache" / "fhelium"
    return root / "targets"


def calibration_path(key: str) -> Path:
    return calibration_directory() / f"{key}.json"


def load_calibration(key: str) -> dict[str, Any] | None:
    """The stored calibration record of the Target identity ``key`` (:attr:`Target.key`), or None."""
    path = calibration_path(key)
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def save_calibration(key: str, record: Mapping[str, Any]) -> Path:
    """Store calibrated Target ``values`` by field path for the hardware identity ``key``."""
    path = calibration_path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}")
    temporary.write_text(json.dumps({"format": FORMAT, **record}, indent=1))
    temporary.replace(path)
    return path


from ._platform import Platform


__all__ = [
    "Platform",
    "Device",
    "Identity",
    "Link",
    "Memory",
    "SOURCES",
    "Target",
    "calibration_directory",
    "calibration_path",
    "load_calibration",
    "save_calibration",
]
