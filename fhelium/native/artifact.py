"""Encode Runner schedules as FHElium artifact entries and read and write artifact containers.

An artifact is a container file whose manifest describes entries, kernels, constants and materials; ``libfhelium`` loads it as ``torch.classes.fhelium.Artifact`` (C++ ``fhelium::Artifact``), whose header ``fhelium/artifact.h`` specifies the format. :class:`ArtifactWriter` encodes linked schedules into entries: their buffer tables and builder calls become int64 tensors, kernels become cubin images for the current device and the requested targets plus PTX, link-time constants become stored tensors, and material and state buffers name the material symbols the caller assigns. The caller completes the manifest with identity, configuration, signature and material records and writes it with :func:`save_artifact`.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, cast

import torch

ARTIFACT_FORMAT = "fhelium-artifact"
ARTIFACT_SCHEMA_VERSION = 3


class ExportError(ValueError):
    """A schedule cannot be stored in an artifact."""


def _io() -> Any:
    import fhelium.native.wrapper  # noqa: F401  (loads libfhelium_torch)

    return torch.ops.fhelium_io


def native_identity() -> dict[str, str]:
    """Return the identity of the loaded native library and Triton that artifacts record and loaders compare.

    ``triton_version`` is empty in environments without Triton, such as CPU-only Torch installations.
    """
    identity = json.loads(_io().native_identity())
    try:
        import triton
    except ImportError:
        identity["triton_version"] = ""
    else:
        identity["triton_version"] = triton.__version__
    return identity


def save_container(
    path: str | os.PathLike[str],
    tensors: Mapping[str, torch.Tensor],
    metadata: Mapping[str, str],
    *,
    overwrite: bool = False,
) -> None:
    """Atomically write a container file readable by owner only."""
    _io().save_container(
        os.fspath(path), dict(tensors), dict(metadata), overwrite
    )


def load_container(
    path: str | os.PathLike[str], device: torch.device | str = "cpu"
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Return the tensors on ``device`` and the metadata of a container file."""
    tensors, metadata = _io().load_container(
        os.fspath(path), torch.device(device)
    )
    return dict(tensors), dict(metadata)


def encode_container(
    tensors: Mapping[str, torch.Tensor], metadata: Mapping[str, str]
) -> bytes:
    """Return the bytes of the container file that :func:`save_container` writes for ``tensors`` and ``metadata``."""
    encoded = _io().encode_container(dict(tensors), dict(metadata))
    return encoded.numpy().tobytes()


def decode_container(
    data: bytes | bytearray | memoryview, device: torch.device | str = "cpu"
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Return the tensors on ``device`` and the metadata of a container held in ``data``."""
    buffer = torch.frombuffer(bytearray(data), dtype=torch.uint8)
    tensors, metadata = _io().decode_container(buffer, torch.device(device))
    return dict(tensors), dict(metadata)


def read_container_header(
    path: str | os.PathLike[str],
) -> tuple[dict[str, str], dict[str, Any]]:
    """Return the metadata and the tensor header (name to dtype, shape and offsets) of a container file without reading its tensors."""
    metadata, header = _io().read_container_header(os.fspath(path))
    return dict(metadata), json.loads(header)


def save_artifact(
    path: str | os.PathLike[str],
    manifest: Mapping[str, Any],
    tensors: Mapping[str, torch.Tensor],
    *,
    overwrite: bool = False,
) -> None:
    """Write an artifact; ``manifest`` receives the native identity unless it records one."""
    body = dict(manifest)
    body.setdefault("identity", native_identity())
    save_container(
        path,
        tensors,
        {
            "fhelium.format": ARTIFACT_FORMAT,
            "fhelium.schema_version": str(ARTIFACT_SCHEMA_VERSION),
            "fhelium.manifest": json.dumps(body, separators=(",", ":")),
        },
        overwrite=overwrite,
    )


def load_artifact(
    path: str | os.PathLike[str],
    device: torch.device
    | str
    | Mapping[torch.device | str, torch.device | str],
) -> Any:
    """Load an artifact as ``torch.classes.fhelium.Artifact``.

    A single ``device`` places the artifact's execution device there; a mapping places each artifact CUDA device it names on the CUDA device it maps to. Other CUDA devices of the artifact keep their indices.
    """
    _io()
    if isinstance(device, Mapping):
        return torch.classes.fhelium.Artifact(
            os.fspath(path),
            None,
            {
                str(torch.device(source)): str(torch.device(target))
                for source, target in device.items()
            },
        )
    return torch.classes.fhelium.Artifact(
        os.fspath(path), torch.device(device), {}
    )


Binding = Mapping[object, str] | Callable[[object], str | None]
"""Material symbol of a :class:`~fhelium.backend.runner.Material` or :class:`~fhelium.backend.runner.State` buffer binding."""


class ArtifactWriter:
    """Collect artifact entries with their kernels and constants.

    ``targets`` names further kernel architectures, such as ``"sm_90"``, whose cubins are compiled offline; every kernel also stores the cubin of the device it was compiled for and its PTX.

    ``kernel_directory`` stores current-device binaries in a shared content-addressed library instead of embedding images and PTX. Cache manifests name that library relative to their artifact file.

    A called function that another module provides (a :class:`~fhelium.compile.mlir._nested.ExternalCallee`, the Runner of a separately compiled specialization) is written once as its own entry when ``externals`` is given: ``externals(callee)`` returns the input positions and material symbols of the constants that its Runner supplies on every run (``fixed_inputs``), and callers pass the other inputs. Without ``externals`` the calling entry names it ``extern:<declared name>``, and the loader binds that name to a Runner (``Artifact.bind_callee``).
    """

    def __init__(
        self,
        targets: Iterable[str] = (),
        externals: Callable[[Any], Iterable[tuple[int, str]]] | None = None,
        *,
        kernel_directory: Path | None = None,
    ) -> None:
        self.kernel_directory = kernel_directory
        self.targets = tuple(targets)
        self.externals = externals
        self._entries: dict[str, dict[str, Any]] = {}
        self._kernels: list[dict[str, Any]] = []
        self._kernel_ids: dict[object, int] = {}
        self._constants: list[dict[str, Any]] = []
        self._constant_ids: dict[tuple[object, ...], int] = {}
        self._tensors: dict[str, torch.Tensor] = {}
        self._keep: list[object] = []
        self._callees: dict[object, str] = {}
        self._python: list[str] = []
        # CUDA devices of the entries and constants; a caller adds those of
        # the material records it writes.
        self.devices: set[torch.device] = set()

    def entry(self, name: str, schedule: Any, *, binding: Binding) -> str:
        """Encode ``schedule`` as entry ``name`` and return the name.

        ``schedule`` is a :class:`~fhelium.backend.runner.Schedule` or a :class:`~fhelium.backend.runner.ScheduleFunction`, whose planned schedule (arena placement and, for a graphed function, Graph segments) is stored. ``binding`` maps each material and state buffer binding to its material symbol; a :class:`~fhelium.backend.runner.Material` it does not map keeps its own symbol. Called schedules become entries ``<name>/call<k>`` with the same binding. A schedule with Python calls raises :class:`ExportError` that names their functions.
        """
        self._python = []
        self._entry(name, schedule, binding)
        if self._python:
            raise ExportError(
                "Schedules with Python calls cannot be exported: "
                + ", ".join(sorted(set(self._python)))
            )
        return name

    def build(
        self, device: torch.device
    ) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        """Return the manifest fields ``entries``, ``kernels``, ``constants`` and ``devices`` and the tensors they name.

        ``devices`` records ``device``, the device the entries' Ciphertext payloads lie on, as ``execution`` and the further CUDA devices in :attr:`devices` as ``other``.
        """
        execution = torch.device(device)
        if execution.type == "cuda" and execution.index is None:
            execution = torch.device("cuda", torch.cuda.current_device())
        return (
            {
                "entries": dict(self._entries),
                "kernels": list(self._kernels),
                "constants": list(self._constants),
                "devices": {
                    "execution": str(execution),
                    "other": sorted(str(d) for d in self.devices - {execution}),
                },
            },
            dict(self._tensors),
        )

    # Entries -------------------------------------------------------------

    def _entry(self, name: str, source: Any, binding: Binding) -> None:
        from fhelium.backend.runner import (
            CalledSchedule,
            Constant,
            Material,
            PythonCallee,
            Schedule,
        )

        if isinstance(source, Schedule):
            schedule, plan = source, None
        else:
            schedule = source._schedule()
            plan = source.plan
        code = schedule.code
        kernels: list[tuple[int, tuple[int, ...]]] = []
        callees: list[str] = []
        for event in code.references():
            if event[0] == "launch":
                _, index, signature = event
                kernels.append(
                    self._kernel(schedule.objects[index], tuple(signature))
                )
            elif event[0] == "call":
                called = cast(CalledSchedule, schedule.objects[event[1]])
                function = called.function
                if hasattr(function, "fixed_tensors"):
                    callees.append(
                        self._external(called.name, function, binding)
                    )
                    continue
                callee_name = self._callees.get(id(function))
                if callee_name is None:
                    callee_name = f"{name}/call{len(callees)}"
                    self._callees[id(function)] = callee_name
                    self._keep.append(function)
                    self._entry(callee_name, function, binding)
                callees.append(callee_name)
            else:
                function = cast(
                    PythonCallee, schedule.objects[event[1]]
                ).function
                self._python.append(
                    getattr(function, "__qualname__", repr(function))
                )
        if self._python:
            return
        buffers, stream, strings, streams, devices = code.encode(
            kernels, callees
        )
        self.devices.update(torch.device(name) for name in devices)

        bindings: list[list[Any]] = []
        for buffer, bound in schedule.bindings:
            if isinstance(bound, Constant):
                bindings.append(
                    [buffer, {"constant": self._constant(bound.tensor)}]
                )
                continue
            symbol = binding(bound) if callable(binding) else binding.get(bound)
            if symbol is None and isinstance(bound, Material):
                symbol = bound.symbol
            if symbol is None:
                raise ExportError(
                    f"Entry {name} binds buffer {buffer} to {bound!r}, which has no material symbol"
                )
            bindings.append([buffer, {"material": symbol}])

        outputs: list[list[Any]] = []
        for kind, item in schedule.outputs:
            if kind == "value":
                try:
                    json.dumps(item)
                except TypeError:
                    raise ExportError(
                        f"Entry {name} returns a constant {type(item).__name__}"
                    ) from None
            outputs.append([kind, item])

        prefix = f"entry.{name}"
        self._tensors[f"{prefix}.buffers"] = torch.frombuffer(
            bytearray(buffers), dtype=torch.int64
        )
        self._tensors[f"{prefix}.code"] = torch.frombuffer(
            bytearray(stream), dtype=torch.int64
        )
        arena_bytes = None if plan is None else dict(plan.arena_bytes)
        output_bytes = None if plan is None else plan.output_bytes
        self._entries[name] = {
            "strings": strings,
            "buffers": f"{prefix}.buffers",
            "code": f"{prefix}.code",
            "int_registers": schedule.int_registers,
            "float_registers": schedule.float_registers,
            "inputs": [list(item) for item in schedule.inputs],
            "read_in_place": list(schedule.read_in_place),
            "output_buffers": list(schedule.output_buffers),
            "outputs": outputs,
            "bindings": bindings,
            "graphs": bool(schedule.graphs),
            "callees": callees,
            "arena_bytes": arena_bytes,
            "output_bytes": output_bytes,
            "working_set": [],
            "groups": [
                {"symbol": group.symbol, "size": group.size}
                for group in schedule.groups
            ],
            "streams": streams,
        }

    def _external(self, name: str, callee: Any, binding: Binding) -> str:
        """The entry name of the separately compiled function ``callee`` that the declaration ``name`` calls, writing its entry once."""
        if self.externals is None:
            return f"extern:{name}"
        callee_name = self._callees.get(id(callee))
        if callee_name is not None:
            return callee_name
        callee_name = self._callees[id(callee)] = (
            f"function{sum(1 for k in self._callees if type(k) is int)}"
        )
        self._keep.append(callee)
        function = callee.function
        loaded = getattr(function, "loaded", None)
        if loaded is not None:
            self.copy(callee_name, loaded.path, function.name, lambda s: s)
        else:
            self._entry(callee_name, function, binding)
        self._entries[callee_name]["fixed_inputs"] = [
            [position, symbol] for position, symbol in self.externals(callee)
        ]
        return callee_name

    def copy(
        self,
        name: str,
        path: str | os.PathLike[str],
        source: str,
        symbols: Callable[[str], str],
    ) -> None:
        """Copy entry ``source`` of the artifact at ``path``, with its called entries, kernels and constants, as entry ``name``.

        The planned schedule is copied as stored. ``symbols`` names the material each stored material symbol binds in this artifact.
        """
        tensors, metadata = load_container(path)
        manifest = json.loads(metadata["fhelium.manifest"])
        self._copy(name, source, manifest, tensors, os.fspath(path), symbols)

    def _copy(
        self,
        name: str,
        source: str,
        manifest: Mapping[str, Any],
        tensors: Mapping[str, torch.Tensor],
        path: str,
        symbols: Callable[[str], str],
    ) -> None:
        record = manifest["entries"][source]
        recorded = manifest["devices"]
        self.devices.update(
            torch.device(name)
            for name in (recorded["execution"], *recorded["other"])
            if name.startswith("cuda")
        )
        strings = record["strings"]
        code = tensors[record["code"]].tolist()
        # Called entries are copied where their call appears and take names
        # under ``name``, so kernels and constants keep the order of writing.
        renamed: dict[str, str] = {}
        callees: list[str] = []
        position = 1

        def value() -> None:
            nonlocal position
            tag = code[position]
            position += 1
            if tag == 0:
                return
            if tag == 5:
                count = code[position]
                position += 1
                for _ in range(count):
                    value()
                return
            if tag == 8:
                code[position] = self._copied_kernel(
                    manifest, tensors, path, code[position]
                )
            elif tag == 9:
                callee = strings[code[position]]
                if callee not in renamed:
                    key = (path, callee)
                    callee_name = self._callees.get(key)
                    if callee_name is None:
                        callee_name = f"{name}/call{len(callees)}"
                        self._callees[key] = callee_name
                        self._copy(
                            callee_name,
                            callee,
                            manifest,
                            tensors,
                            path,
                            symbols,
                        )
                    renamed[callee] = callee_name
                callees.append(renamed[callee])
            position += 1

        for _ in range(code[0]):
            count = code[position + 1]
            position += 2
            for _ in range(count):
                value()
        strings = [renamed.get(text, text) for text in strings]
        bindings = [
            [
                buffer,
                (
                    {
                        "constant": self._copied_constant(
                            manifest, tensors, path, bound["constant"]
                        )
                    }
                    if "constant" in bound
                    else {"material": symbols(bound["material"])}
                ),
            ]
            for buffer, bound in record["bindings"]
        ]
        prefix = f"entry.{name}"
        self._tensors[f"{prefix}.buffers"] = tensors[record["buffers"]]
        self._tensors[f"{prefix}.code"] = torch.tensor(code, dtype=torch.int64)
        self._entries[name] = {
            **record,
            "strings": strings,
            "buffers": f"{prefix}.buffers",
            "code": f"{prefix}.code",
            "bindings": bindings,
            "callees": callees,
        }

    def _copied_kernel(
        self,
        manifest: Mapping[str, Any],
        tensors: Mapping[str, torch.Tensor],
        path: str,
        index: int,
    ) -> int:
        key = (path, index)
        found = self._kernel_ids.get(key)
        if found is not None:
            return found
        record = manifest["kernels"][index]
        images = {}
        for architecture, image in record["images"].items():
            if isinstance(image, str):
                images[architecture] = tensors[image].numpy().tobytes()
            else:
                library = Path(path).parent / manifest["kernel_library"]
                images[architecture] = (
                    library / f"{image['sha256']}.bin"
                ).read_bytes()
        if self.targets and any(t not in images for t in self.targets):
            raise ExportError(
                "Kernels copied from a stored artifact have no images for further architectures"
            )
        found = self._add_kernel(
            {key: value for key, value in record.items() if key != "images"},
            images,
        )
        self._kernel_ids[key] = found
        return found

    def _copied_constant(
        self,
        manifest: Mapping[str, Any],
        tensors: Mapping[str, torch.Tensor],
        path: str,
        index: int,
    ) -> int:
        key = (path, index)
        found = self._constant_ids.get(key)
        if found is not None:
            return found
        found = self._constant_ids[key] = len(self._constants)
        record = manifest["constants"][index]
        self._tensors[f"const.{found}"] = tensors[record["tensor"]]
        self._constants.append({**record, "tensor": f"const.{found}"})
        return found

    # Kernels and constants -------------------------------------------------

    def _kernel(
        self, kernel: Any, signature: tuple[object, ...]
    ) -> tuple[int, tuple[int, ...]]:
        record = kernel.record(*signature)
        index = self._kernel_ids.get(record)
        if index is not None:
            return index, record.runtime_positions
        # KernelRecord contains compiled contents and launch facts. Runtime
        # scalar values and the PreparedKernel instance do not identify a
        # different image.
        images = {_architecture(record.image_kind, record.arch): record.image}
        if self.kernel_directory is None:
            if record.ptx:
                images["ptx"] = record.ptx.encode()
            for target in self.targets:
                if target not in images:
                    images[target] = _compile_for(kernel, signature, target)
        index = self._add_kernel(
            {
                "name": record.name,
                "num_warps": record.num_warps,
                "warp_size": record.warp_size,
                "num_ctas": record.num_ctas,
                "shared": record.shared,
                "parameter_types": list(record.parameter_types),
                "scratch": [
                    record.global_scratch_size,
                    record.global_scratch_align,
                    record.profile_scratch_size,
                    record.profile_scratch_align,
                ],
                "triton_version": record.triton_version,
            },
            images,
        )
        self._kernel_ids[record] = index
        return index, record.runtime_positions

    def _add_kernel(
        self, record: dict[str, Any], images: dict[str, bytes]
    ) -> int:
        # Copied entries and compiled records use the same content identity.
        key = (
            json.dumps(record, sort_keys=True),
            tuple(sorted(images.items())),
        )
        found = self._kernel_ids.get(key)
        if found is not None:
            return found
        index = self._kernel_ids[key] = len(self._kernels)
        stored: dict[str, Any] = {}
        for architecture, data in images.items():
            if self.kernel_directory is None:
                stored[architecture] = self._bytes(
                    f"kernel.{index}.{architecture}", data
                )
            elif architecture != "ptx":
                digest = hashlib.sha256(data).hexdigest()
                path = self.kernel_directory / f"{digest}.bin"
                if not path.is_file():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_suffix(
                        f".{os.getpid()}.{threading.get_ident()}"
                    )
                    temporary.write_bytes(data)
                    temporary.replace(path)
                stored[architecture] = {"sha256": digest}
        self._kernels.append({**record, "images": stored})
        return index

    def _bytes(self, name: str, data: bytes) -> str:
        self._tensors[name] = torch.frombuffer(
            bytearray(data), dtype=torch.uint8
        )
        return name

    def _constant(self, tensor: torch.Tensor) -> int:
        key = (
            tensor.untyped_storage().data_ptr(),
            tensor.device,
            tensor.dtype,
            tuple(tensor.shape),
            tensor.stride(),
            tensor.storage_offset(),
        )
        index = self._constant_ids.get(key)
        if index is not None:
            return index
        self._keep.append(tensor)
        index = self._constant_ids[key] = len(self._constants)
        # The stored tensor is the span of storage the view reads.
        span = (
            0
            if tensor.numel() == 0
            else 1
            + sum((n - 1) * s for n, s in zip(tensor.shape, tensor.stride()))
        )
        flat = tensor.detach().as_strided(
            (span,), (1,), tensor.storage_offset()
        )
        name = f"const.{index}"
        self._tensors[name] = flat.cpu().clone()
        self._constants.append(
            {
                "tensor": name,
                "sizes": list(tensor.shape),
                "strides": list(tensor.stride()),
                "offset": 0,
                "device": str(tensor.device),
            }
        )
        if tensor.device.type == "cuda":
            self.devices.add(tensor.device)
        return index


def _architecture(image_kind: str, arch: str) -> str:
    return f"sm_{arch}" if image_kind == "cubin" else arch


def _compile_for(
    kernel: Any, signature: tuple[object, ...], target: str
) -> bytes:
    """Compile ``kernel`` for ``signature`` on architecture ``target`` without a device of that architecture."""
    import triton
    from triton.backends.compiler import GPUTarget

    binary = kernel._binary(signature)
    if target.startswith("sm_"):
        backend, arch, warp_size, kind = "cuda", int(target[3:]), 32, "cubin"
    else:
        backend, arch, warp_size, kind = "hip", target, 64, "hsaco"
    options = {
        key: item
        for key, item in binary.metadata._asdict().items()
        if key
        in (
            "num_warps",
            "num_ctas",
            "num_stages",
            "maxnreg",
            "enable_fp_fusion",
            "launch_cooperative_grid",
            "launch_pdl",
            "debug",
            "sanitize_overflow",
        )
    }
    compiled = triton.compile(
        binary.src,
        target=GPUTarget(backend, arch, warp_size),
        options=options,
    )
    return compiled.asm[kind]


__all__ = [
    "ARTIFACT_FORMAT",
    "ARTIFACT_SCHEMA_VERSION",
    "ArtifactWriter",
    "ExportError",
    "load_artifact",
    "load_container",
    "native_identity",
    "read_container_header",
    "save_artifact",
    "save_container",
]
