"""Compute and memory instances connected by physical segments and transfer routes."""

from __future__ import annotations

import copy
import dataclasses
import json
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from . import Memory, Target, _identity_key

FORMAT = "fhelium-platform-1"


def _leaves(tree: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    values: dict[str, Any] = {}
    for key, value in tree.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, Mapping):
            values.update(_leaves(value, path))
        else:
            values[path] = value
    return values


def _merge(base: dict[str, Any], changes: Mapping[str, Any]) -> None:
    for key, value in changes.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)


def _memory(memory: Any) -> dict[str, Any]:
    return {k: v for k, v in dataclasses.asdict(memory).items() if k != "name"}


def _component(target: Target) -> dict[str, Any]:
    gpu = {
        item.name: getattr(target.device, item.name)
        for item in dataclasses.fields(target.device)
        if item.name
        not in (
            "name",
            "memory",
            "caches",
            "modmul_throughput",
            "launch_seconds",
            "l2_sector_rate",
            "l2_request_rate",
        )
    }
    return {
        "identity": dataclasses.asdict(target.identity),
        "compute": {
            "class": "gpu",
            "capabilities": {
                "modmul": dict(target.device.modmul_throughput),
                "launch_seconds": target.device.launch_seconds,
                "l2_sector_rate": target.device.l2_sector_rate,
                "l2_request_rate": target.device.l2_request_rate,
            },
            "gpu": gpu,
            "memory": "dram",
            "caches": list(target.device.caches),
            "copy_engines": target.link("host", "device").copy_engines,
        },
        "memories": {
            "dram" if m.name == "device" else m.name: _memory(m)
            for m in target.memories
            if m.name not in ("host", "device")
        },
        "ports": {"pcie": {"kind": "pcie"}},
    }


def _component_path(path: str) -> str:
    if path.startswith("devices.gpu."):
        tail = path.removeprefix("devices.gpu.")
        if tail.startswith("modmul_throughput."):
            return "compute.capabilities.modmul." + tail.split(".", 1)[1]
        if tail in ("launch_seconds", "l2_sector_rate", "l2_request_rate"):
            return f"compute.capabilities.{tail}"
        if tail in ("memory", "caches"):
            return f"compute.{tail}"
        return f"compute.gpu.{tail}"
    return path.replace("memories.device.", "memories.dram.")


@dataclass
class Platform:
    """A machine graph with reusable components, instances, physical links and end-to-end routes.

    A component contains ``identity``, ``compute``, ``memories`` and ``ports``. A node either instantiates a component with nested ``overrides`` or declares its ``kind`` and properties directly. Link endpoints name memory or fabric nodes; each link has directional and total ``capacity`` and ``latency_seconds``. Routes name ordered link paths and contain measured transfer parameters. ``sources`` maps dotted field paths to their provenance.
    """

    components: dict[str, Any] = field(default_factory=dict)
    nodes: dict[str, Any] = field(default_factory=dict)
    links: dict[str, Any] = field(default_factory=dict)
    routes: dict[str, Any] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    cost_tables: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def parse(cls, src: Mapping[str, Any] | str) -> Platform:
        """Read a local platform name, JSON object text or platform dictionary."""
        from ._calibration import FORMAT as CALIBRATION_FORMAT, load_named

        record = (
            (
                json.loads(src)
                if src.lstrip().startswith("{")
                else load_named(src)
            )
            if isinstance(src, str)
            else src
        )
        if record["format"] == CALIBRATION_FORMAT:
            platform = cls.parse(record["platform"])
            platform.cost_tables = copy.deepcopy(record["cost_tables"])
            return platform
        if record["format"] != FORMAT:
            raise ValueError(
                f"unsupported Platform format {record['format']!r}"
            )
        return cls(
            **{
                key: copy.deepcopy(record[key])
                for key in ("components", "nodes", "links", "routes", "sources")
            },
            cost_tables=copy.deepcopy(record.get("cost_tables", {})),
        )

    def dumps(self) -> dict[str, Any]:
        """Serialize the platform into a JSON-compatible dictionary."""
        return {"format": FORMAT, **dataclasses.asdict(self)}

    @classmethod
    def from_target(
        cls, target: Target | str, *, node: str = "gpu0"
    ) -> Platform:
        """Place a single-device Target in a platform with its host memory and routes."""
        if isinstance(target, str):
            target = Target.parse(target)
        component = _identity_key(dataclasses.asdict(target.identity))
        platform = cls(
            cost_tables=copy.deepcopy(target._platform.cost_tables)
            if target._platform is not None
            else {},
            components={component: _component(target)},
            nodes={
                node: {"component": component, "overrides": {}},
                f"{node}.dram": {
                    **_memory(target.memory("device")),
                    "kind": "memory",
                    "memory_kind": "device",
                },
                "cpu0": {
                    "kind": "compute",
                    "compute": {"class": "cpu", "memory": "host0"},
                },
                "host0": {
                    **_memory(target.memory("host")),
                    "kind": "memory",
                    "memory_kind": "host",
                },
                "rc0": {"kind": "fabric", "fabric": "pcie"},
            },
        )
        for name, source, destination in (
            (f"{node}.pcie--rc0", f"{node}.dram", "rc0"),
            ("rc0--host0", "rc0", "host0"),
        ):
            platform.links[name] = {
                "source": source,
                "target": destination,
                "kind": "pcie",
                "capacity": {"forward": None, "reverse": None, "total": None},
                "latency_seconds": 0.0,
            }
        platform._host_routes(node, target)
        host = platform.host(node)
        for path, (_, source) in target.flat().items():
            if path.startswith("memories.host."):
                destination = "nodes.host0." + path.removeprefix(
                    "memories.host."
                )
            elif path.startswith("memories.device."):
                destination = f"nodes.{node}.dram." + path.removeprefix(
                    "memories.device."
                )
            elif path.startswith("links."):
                _, direction, name = path.split(".", 2)
                route = direction.replace("device", f"{node}.dram").replace(
                    "host", host
                )
                destination = f"routes.{route}.{name}"
                if name == "copy_engines":
                    destination = f"components.{component}.compute.copy_engines"
            else:
                destination = f"components.{component}.{_component_path(path)}"
            platform.sources[destination] = source
        from ._topology import add_transfer_stages

        add_transfer_stages(platform, [node])
        for path in _leaves(platform.links, "links"):
            platform.sources[path] = "nominal"
        return platform

    def host(self, node: str) -> str:
        """The local host-memory node of a GPU instance."""
        if "host" in self.nodes[node]:
            return self.nodes[node]["host"]
        return next(
            name
            for name, entry in self.nodes.items()
            if entry.get("memory_kind") == "host"
        )

    def _host_routes(self, node: str, target: Target) -> None:
        host = self.host(node)
        for link in target.links:
            source = host if link.source == "host" else f"{node}.dram"
            destination = host if link.target == "host" else f"{node}.dram"
            self.routes[f"{source}->{destination}"] = {
                "path": self._path(source, destination),
                **{
                    k: v
                    for k, v in dataclasses.asdict(link).items()
                    if k not in ("source", "target", "copy_engines")
                },
            }

    def _load_calibration(self, saved: Platform | None = None) -> None:
        from . import calibration_directory

        if saved is None:
            path = calibration_directory() / "platform.json"
            if not path.is_file():
                return
            saved = Platform.parse(json.loads(path.read_text()))
        observed = {
            name: (entry.get("pci_bus_id"), self.instance(name).get("identity"))
            for name, entry in self.nodes.items()
            if "compute" in self.instance(name)
        }
        previous = {
            name: (
                entry.get("pci_bus_id"),
                saved.instance(name).get("identity"),
            )
            for name, entry in saved.nodes.items()
            if "compute" in saved.instance(name)
        }
        if any(
            previous.get(name) != properties
            for name, properties in observed.items()
        ):
            return
        for collection in ("components", "nodes", "links", "routes"):
            current, stored = (
                getattr(self, collection),
                getattr(saved, collection),
            )
            for name, fields in current.items():
                if name not in stored:
                    continue
                old = stored[name]
                structural = (
                    ("path",)
                    if collection == "routes"
                    else ("source", "target")
                    if collection == "links"
                    else ()
                )
                if any(old[key] != fields[key] for key in structural):
                    continue
                for path, value in _leaves(old).items():
                    full = f"{collection}.{name}.{path}"
                    if saved.sources.get(full) in ("calibrated", "class"):
                        _set(fields, path, value)
                        self.sources[full] = saved.sources[full]

    def node_for_pci(self, bus_id: str) -> str:
        """Resolve a physical PCI bus address to its GPU instance."""

        def address(value: str) -> tuple[int, int, int, int]:
            domain, bus, function = value.split(":")
            slot, index = function.split(".")
            return int(domain, 16), int(bus, 16), int(slot, 16), int(index, 16)

        physical = address(bus_id)
        return next(
            name
            for name, node in self.nodes.items()
            if "pci_bus_id" in node
            and "component" in node
            and address(node["pci_bus_id"]) == physical
        )

    def device_nodes(self) -> dict[int, str]:
        """Map this process's CUDA device indices to platform physical instances."""
        from fhelium.native.runtime import query_machine

        return {
            device["index"]: self.node_for_pci(device["pci_bus_id"])
            for device in query_machine()["devices"]
        }

    def instance(self, node: str) -> dict[str, Any]:
        """The component properties of ``node`` with its instance overrides applied."""
        entry = self.nodes[node]
        value = (
            copy.deepcopy(self.components[entry["component"]])
            if "component" in entry
            else {}
        )
        _merge(
            value,
            {
                k: v
                for k, v in entry.items()
                if k not in ("component", "overrides")
            },
        )
        _merge(value, entry.get("overrides", {}))
        return value

    def view(self, node: str) -> Target:
        """The single-device compilation Target of ``node``.

        Its field paths and DLTI specification follow the Target schema. The attached platform and node identify routes for transfer costing and do not enter device-local compilation keys.
        """
        instance = self.instance(node)
        component = self.nodes[node].get("component")
        values: dict[str, tuple[Any, str]] = {}

        def put(path: str, value: Any, origin: str) -> None:
            override = f"nodes.{node}.overrides.{origin}"
            source = self.sources.get(
                override,
                self.sources.get(f"components.{component}.{origin}", "nominal"),
            )
            values[path] = (value, source)

        for path, value in _leaves(instance["identity"]).items():
            put(f"identity.{path}", value, f"identity.{path}")
        compute = instance["compute"]
        for name, value in compute["gpu"].items():
            put(f"devices.gpu.{name}", value, f"compute.gpu.{name}")
        put(
            "devices.gpu.launch_seconds",
            compute["capabilities"]["launch_seconds"],
            "compute.capabilities.launch_seconds",
        )
        for name in ("l2_sector_rate", "l2_request_rate"):
            put(
                f"devices.gpu.{name}",
                compute["capabilities"].get(name),
                f"compute.capabilities.{name}",
            )
        for width, value in compute["capabilities"]["modmul"].items():
            put(
                f"devices.gpu.modmul_throughput.{width}",
                value,
                f"compute.capabilities.modmul.{width}",
            )
        put("devices.gpu.memory", "device", "compute.memory")
        put("devices.gpu.caches", tuple(compute["caches"]), "compute.caches")
        for name, memory in instance["memories"].items():
            for key, value in memory.items():
                put(
                    f"memories.{'device' if name == 'dram' else name}.{key}",
                    value,
                    f"memories.{name}.{key}",
                )
        for item in dataclasses.fields(Memory):
            if item.name != "name":
                key = item.name
                values[f"memories.device.{key}"] = (
                    "device"
                    if key == "kind"
                    else self.nodes[f"{node}.dram"].get(key),
                    self.sources.get(f"nodes.{node}.dram.{key}", "nominal"),
                )
        host = self.host(node)
        for item in dataclasses.fields(Memory):
            key = item.name
            if key in ("name", "kind"):
                continue
            value = self.nodes[host].get(key)
            values[f"memories.host.{key}"] = (
                value,
                self.sources.get(f"nodes.{host}.{key}", "nominal"),
            )
        values["memories.host.kind"] = (
            "host",
            self.sources.get(f"nodes.{host}.kind", "nominal"),
        )
        for source, destination in (("device", "host"), ("host", "device")):
            route_name = f"{host if source == 'host' else node + '.dram'}->{host if destination == 'host' else node + '.dram'}"
            route = self.route(*route_name.split("->"))
            prefix = f"links.{source}->{destination}"
            for key, value in _leaves(
                {
                    "modes": route["modes"],
                    "fixed_seconds": route["fixed_seconds"],
                }
            ).items():
                values[f"{prefix}.{key}"] = (
                    value,
                    self.sources.get(f"routes.{route_name}.{key}", "nominal"),
                )
            for key, value in (("source", source), ("target", destination)):
                values[f"{prefix}.{key}"] = (
                    value,
                    self.sources.get(f"routes.{route_name}.{key}", "nominal"),
                )
            put(
                f"{prefix}.copy_engines",
                compute["copy_engines"],
                "compute.copy_engines",
            )
        return dataclasses.replace(
            Target._from_flat(values), _platform=self, node=node
        )

    def _replace_view(
        self,
        target: Target,
        changes: Mapping[str, Any],
        *,
        source: str = "supplied",
    ) -> Target:
        platform = Platform.parse(self.dumps())
        node = target.node
        host = platform.host(node)
        component = platform.nodes[node]["component"]
        platform.nodes[node]["overrides"] = _differences(
            platform.components[component], _component(target)
        )
        for path, value in changes.items():
            if path.startswith("memories.host."):
                key = path.removeprefix("memories.host.")
                if key != "kind":
                    platform.nodes[host][key] = value
                destination = f"nodes.{host}.{key}"
            elif path.startswith("memories.device."):
                key = path.removeprefix("memories.device.")
                if key != "kind":
                    platform.nodes[f"{node}.dram"][key] = value
                destination = f"nodes.{node}.dram.{key}"
            elif path.startswith("links."):
                _, direction, key = path.split(".", 2)
                name = direction.replace("device", f"{node}.dram").replace(
                    "host", host
                )
                if key == "copy_engines":
                    destination = f"nodes.{node}.overrides.compute.copy_engines"
                else:
                    _set(platform.routes[name], key, value)
                    destination = f"routes.{name}.{key}"
            else:
                destination = f"nodes.{node}.overrides.{_component_path(path)}"
            platform.sources[destination] = source
        return platform.view(node)

    def _paths(self, source: str) -> dict[str, list[str]]:
        pending = deque([source])
        paths: dict[str, list[str]] = {source: []}
        while pending:
            here = pending.popleft()
            if here != source and (
                here.endswith(".dram")
                or self.nodes.get(here, {}).get("kind") == "memory"
            ):
                continue
            for name, link in self.links.items():
                if here == link["source"]:
                    other = link["target"]
                elif here == link["target"]:
                    other = link["source"]
                else:
                    continue
                if other not in paths:
                    paths[other] = [*paths[here], name]
                    pending.append(other)
        return paths

    def _path(self, source: str, target: str) -> list[str]:
        return self._paths(source)[target]

    def route(self, source: str, target: str) -> dict[str, Any]:
        """Return the declared endpoint route; rates are constrained in the cost allocator."""
        return self.routes[f"{source}->{target}"]

    @classmethod
    def local(cls, *, calibrated: bool = True) -> Platform:
        """The physical local GPUs and host, independent of CUDA visibility.

        GPUs of one model and power limit share a component; differences in instance properties are overrides. NVML supplies PCI addresses and pairwise topology ancestors. Linux PCI ancestry resolves the physical segments; other hosts use the NVML ancestor hierarchy.
        """
        from fhelium.native.runtime import query_machine
        from ._topology import local_topology
        from ._device import properties
        from ._calibration import configured_platform

        if calibrated and (platform := configured_platform()) is not None:
            return platform
        machine = query_machine()
        visible = {
            d["index"]: Target.local(d["index"], calibrated=calibrated)
            for d in machine["devices"]
        }
        classes = {target.key: target for target in visible.values()}
        targets = []
        platform = cls()
        for device in machine["physical_devices"]:
            if device["index"] is not None:
                target = visible[device["index"]]
            else:
                queried, defaults = properties(device, machine["host"])
                key = _identity_key(
                    {
                        name.removeprefix("identity."): value
                        for name, value in queried.items()
                        if name.startswith("identity.")
                    }
                )
                template = classes.get(key)
                if template is None:
                    template = Target._from_local(
                        queried, defaults, calibrated=calibrated
                    )
                target = Target._from_flat(
                    {
                        path: (value, "class")
                        for path, (value, _) in template.flat().items()
                    }
                ).replace(queried, source="device")
            targets.append(target)
            node, name = (
                f"gpu{device['physical_index']}",
                _identity_key(dataclasses.asdict(target.identity)),
            )
            component = _component(target)
            if name not in platform.components:
                platform.components[name] = component
            overrides = _differences(platform.components[name], component)
            platform.nodes[node] = {"component": name, "overrides": overrides}
            platform.sources[f"nodes.{node}.component"] = (
                "device" if device["index"] is not None else "class"
            )
            platform.nodes[f"{node}.dram"] = {
                **_memory(target.memory("device")),
                "kind": "memory",
                "memory_kind": "device",
            }
            for path, (_, source) in target.flat().items():
                if path.startswith(("memories.host.", "links.")):
                    continue
                if path.startswith("memories.device."):
                    platform.sources[
                        f"nodes.{node}.dram.{path.removeprefix('memories.device.')}"
                    ] = source
                    continue
                cp = _component_path(path)
                prefix = (
                    f"nodes.{node}.overrides"
                    if cp in _leaves(overrides)
                    else f"components.{name}"
                )
                platform.sources[f"{prefix}.{cp}"] = source
            platform.sources[f"components.{name}.compute.copy_engines"] = (
                target.sources.get("links.host->device.copy_engines", "nominal")
            )
        local_topology(platform, targets, machine)
        if calibrated:
            platform._load_calibration()
        return platform


def _set(tree: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    for part in parts[:-1]:
        tree = tree.setdefault(part, {})
    tree[parts[-1]] = copy.deepcopy(value)


def _differences(
    base: Mapping[str, Any], value: Mapping[str, Any]
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, item in value.items():
        if isinstance(item, Mapping):
            difference = _differences(base[key], item)
            if difference:
                result[key] = difference
        elif base.get(key) != item:
            result[key] = copy.deepcopy(item)
    return result


__all__ = ["Platform"]
