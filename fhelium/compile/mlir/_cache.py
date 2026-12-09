"""Disk cache of compiled MLIR functions.

An entry is an FHElium artifact container named by its trace key and the MLIR bytecode of its pipelined ``fhelium_ckks`` module beside it. The artifact holds the planned Runner schedule of the linked function, with Graph segments when the function runs graphed, the kernel images and fragment constants that schedule reads, the recipes of the schedule's constant arguments, the result value states and output structure, and the material locations of the captured function.

The trace key digests the bytecode of the captured module, the layouts of the call's ciphertext payloads and bound materials, the compile options including the Requirement, the values of all Target fields and the identity of the cost data (:func:`fhelium.compile.mlir._compile.resolve_target`), the architecture of the execution device, and the environment: Python sources, compiler libraries, the native library and Triton. Both keys write the execution device, the CUDA device of the call's Ciphertext payloads, as a relative token wherever it appears (device literals of the module, Tensor layouts, the call signature and the current device), so a call on another device of the same architecture whose Target agrees finds the entry and loads it there; other devices remain absolute. A hit skips pipeline, lowering, fusion, linking and planning; the caller's capture still supplies the materials, and the preparation function reruns on them.

A source key digests the Python source and the static values it reads (:func:`fhelium.compile._source.source_identity`) with the call signature, which records the layouts and value states of the arguments and the values of Python scalar arguments. It names a file holding the trace key of the entry compiled for it, so a later process skips capture as well: the materials are located from the call arguments, the function and the Engine at the stored locations, and the stored module's preparation function computes the prepared materials. An entry whose materials are not all located from those roots, or whose source reads values the source scan does not accept, records no source key.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from fhelium._mlir import ir
from fhelium.values import Ciphertext, Plaintext

from ._ir import ValueState
from ._prepare import _layout

SCHEMA = "fhelium-mlir-cache-3"
_identity: str | None = None


def environment_key() -> str:
    """Digest of the Python sources, compiler and native libraries and Triton of this process."""
    global _identity
    if _identity is None:
        from fhelium.compile._source import environment_identity
        from fhelium.native.artifact import native_identity

        libraries = Path(__file__).resolve().parents[2] / "_mlir" / "_mlir_libs"
        # Extension modules and libraries: .so on Linux and macOS, .pyd and
        # .dll on Windows, .dylib on macOS.
        compiled = sorted(
            (path.name, path.stat().st_size, path.stat().st_mtime_ns)
            for path in libraries.iterdir()
            if path.is_file() and path.suffix not in (".py", ".pyi")
        )
        _identity = _digest(
            [SCHEMA, environment_identity(), native_identity(), compiled]
        )
    return _identity


def _digest(value: object, device: torch.device | None = None) -> str:
    text = relative(json.dumps(value, sort_keys=True, default=repr), device)
    return hashlib.sha256(text.encode()).hexdigest()


def _execution_index(device: torch.device | None) -> int | None:
    if device is None or device.type != "cuda":
        return None
    return torch.cuda.current_device() if device.index is None else device.index


def relative(text: str, device: torch.device | None) -> str:
    """``text`` with CUDA execution device ``device`` written as a relative token: ``"cuda:<k>"`` as ``"cuda:<execution>"`` and ``device(type='cuda', index=<k>)`` as ``device(<execution>)``."""
    index = _execution_index(device)
    if index is None:
        return text
    text = text.replace(
        f"device(type='cuda', index={index})", "device(<execution>)"
    )
    # The lookbehind follows the literal "cuda" so that the search scans for
    # that prefix.
    return re.sub(
        rf"cuda(?<![\w:]cuda):{index}(?!\d)", "cuda:<execution>", text
    )


def _relative_bytes(data: bytes, device: torch.device | None) -> bytes:
    """MLIR bytecode ``data`` with the execution device strings, NUL-terminated or quoted in Tensor-call descriptors, written as the relative token."""
    index = _execution_index(device)
    if index is None:
        return data
    return re.sub(
        rb"cuda(?<![\w:]cuda):%d(?!\d)" % index, b"cuda:<execution>", data
    )


def device_architecture(device: torch.device | None) -> str | None:
    """The architecture (``sm_<major><minor>`` or the HIP ``gcnArchName``) of a CUDA execution device, for which kernel images are generated."""
    index = _execution_index(device)
    if index is None:
        return None
    properties = torch.cuda.get_device_properties(index)
    return (
        properties.gcnArchName
        if torch.version.hip
        else f"sm_{properties.major}{properties.minor}"
    )


def bytecode(module: ir.Module) -> bytes:
    buffer = io.BytesIO()
    module.operation.write_bytecode(buffer)
    return buffer.getvalue()


def payload_layouts(arguments: Sequence[object]) -> list[str]:
    return [
        repr(_layout(a))
        for a in arguments
        if isinstance(a, (Ciphertext, Plaintext))
    ]


def material_layout(value: object) -> str:
    """The layout of a material as the trace key records it; an object without a Tensor layout contributes its type."""
    layout = _layout(value)
    if (
        isinstance(layout, tuple)
        and len(layout) == 2
        and isinstance(layout[1], int)
    ):
        return f"{type(value).__module__}.{type(value).__qualname__}"
    return repr(layout)


def trace_key(
    program: bytes,
    arguments: Sequence[object],
    materials: Mapping[str, object],
    options: Mapping[str, object],
    device: torch.device,
) -> str:
    """The trace key of a captured module with bytecode ``program`` whose Ciphertext payloads lie on ``device``."""
    parts = [
        environment_key(),
        hashlib.sha256(_relative_bytes(program, device)).hexdigest(),
        payload_layouts(arguments),
        sorted((s, material_layout(v)) for s, v in materials.items()),
        dict(options),
        device_architecture(device),
    ]
    return _digest(parts, device)


def source_key(
    identity: str,
    call: object,
    options: Mapping[str, object],
    device: torch.device | None,
    *,
    relative: bool = True,
) -> str:
    """The source key of a call of the source whose identity digest is ``identity``; ``call`` describes the call signature, whose Ciphertext payloads lie on ``device``, written relative to ``device`` unless ``relative`` is false."""
    return _digest(
        [SCHEMA, identity, call, dict(options), device_architecture(device)],
        device if relative else None,
    )


def _temporary() -> str:
    """The suffix of a file written before it replaces an entry file: threads of one process may store the same entry."""
    return f".{os.getpid()}.{threading.get_ident()}"


@dataclass
class Entry:
    """A loaded cache entry.

    ``function`` runs the stored schedule on the call payloads followed by the constants that ``recipes`` describe (:func:`~._link.constant_tensors`), with their devices placed as the entry is loaded. ``execution`` is the device the entry was compiled for, whose device literals the stored module holds. ``locations`` maps material symbols to their ``(root, path)`` locations, or is None for an entry without them. ``capture_safe`` records whether every instruction of the schedule may run in a captured Graph segment, so that a caller's Graph can cover its calls. :meth:`program` reads the pipelined module's bytecode.
    """

    key: str
    function: Any
    path: Path
    recipes: tuple[tuple[str, object, int], ...]
    states: tuple[ValueState, ...]
    structure: Any
    locations: dict[str, tuple[str, list[tuple]]] | None
    execution: torch.device
    kernel_provenance: dict[str, Any]
    capture_safe: bool = False

    def program(self) -> bytes:
        return self.path.with_suffix(".mlirbc").read_bytes()


def _encode_structure(item: Any) -> Any:
    if isinstance(item, int):
        return item
    return {
        "type": type(item).__name__,
        "items": [_encode_structure(i) for i in item],
    }


def _decode_structure(item: Any) -> Any:
    if isinstance(item, int):
        return item
    kind = {"tuple": tuple, "list": list}[item["type"]]
    return kind(_decode_structure(i) for i in item["items"])


def _encode_path(path: Sequence[tuple]) -> list[list]:
    return [list(step) for step in path]


def _decode_path(path: Sequence[Sequence]) -> list[tuple]:
    steps = []
    for step in path:
        kind, *rest = step
        if kind == "engine_key":
            rest = [tuple(rest[0])]
        steps.append((kind, *rest))
    return steps


class DiskCache:
    """Trace entries and source aliases under ``directory``."""

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self.directory = Path(directory)

    def _entry_path(self, key: str) -> Path:
        return self.directory / "trace" / key[:2] / f"{key}.fhelium"

    def _alias_path(self, key: str) -> Path:
        return self.directory / "source" / key[:2] / key

    def resolve(self, source: str) -> str | None:
        """The trace key that source key ``source`` names, if stored."""
        try:
            return self._alias_path(source).read_text().strip()
        except OSError:
            return None

    def alias(self, source: str, trace: str) -> None:
        path = self._alias_path(source)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(_temporary())
        temporary.write_text(trace)
        temporary.replace(path)

    def load(
        self, key: str, device: torch.device, *, graphs: str | bool
    ) -> Entry | None:
        from fhelium.backend.runner import ArtifactFunction, LoadedArtifact

        path = self._entry_path(key)
        if not path.is_file():
            return None
        try:
            loaded = LoadedArtifact(str(path), device)
            record = loaded.manifest["mlir"]
        except (ValueError, RuntimeError, KeyError):
            # An unreadable entry is a miss; the compiled result replaces it.
            return None
        if record["schema"] != SCHEMA or record["key"] != key:
            return None
        name = record["entry"]
        function = ArtifactFunction(
            loaded,
            name,
            graphs=bool(graphs),
            adaptive=graphs == "auto",
        )
        locations = record.get("locations")
        return Entry(
            key,
            function,
            path,
            tuple(
                (
                    kind,
                    {**item, "device": str(loaded.place(item["device"]))}
                    if kind == "device"
                    else item,
                    index,
                )
                for kind, item, index in record["recipes"]
            ),
            tuple(ValueState(*_state(s)) for s in record["states"]),
            _decode_structure(record["structure"]),
            None
            if locations is None
            else {
                symbol: (root, _decode_path(path))
                for symbol, (root, path) in locations.items()
            },
            torch.device(loaded.manifest["devices"]["execution"]),
            record["kernel_provenance"],
            bool(record.get("capture_safe", False)),
        )

    def store(
        self,
        key: str,
        function: Any,
        *,
        device: torch.device,
        program: bytes,
        recipes: Sequence[tuple[str, object, int]],
        states: Sequence[ValueState],
        structure: Any,
        locations: Mapping[str, tuple[str, Sequence[tuple]]] | None,
        kernel_provenance: dict[str, Any],
    ) -> None:
        """Write the entry of ``function``, a planned schedule function whose Ciphertext payloads lie on ``device``; a schedule the artifact format does not accept is not stored."""
        from fhelium.native.artifact import (
            ArtifactWriter,
            ExportError,
            save_artifact,
        )

        name = "entry.graphs" if function.graphs else "entry"
        writer = ArtifactWriter(kernel_directory=self.directory / "kernels")
        try:
            writer.entry(name, function, binding=lambda bound: None)
        except ExportError:
            return
        parts, tensors = writer.build(device)
        module = getattr(function, "_module", None)
        capture_safe = module is not None and bool(
            module.native.capture_safe(function._key[0])
        )
        path = self._entry_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        bytecode_path = path.with_suffix(".mlirbc")
        temporary = bytecode_path.with_suffix(_temporary())
        temporary.write_bytes(program)
        temporary.replace(bytecode_path)
        save_artifact(
            path,
            {
                **parts,
                "kernel_library": "../../kernels",
                "materials": {},
                "mlir": {
                    "schema": SCHEMA,
                    "key": key,
                    "entry": name,
                    "capture_safe": capture_safe,
                    "kernel_provenance": kernel_provenance,
                    "recipes": [list(r) for r in recipes],
                    "states": [list(s) for s in states],
                    "structure": _encode_structure(structure),
                    "locations": None
                    if locations is None
                    else {
                        symbol: [root, _encode_path(path)]
                        for symbol, (root, path) in locations.items()
                    },
                },
            },
            tensors,
            overwrite=True,
        )


def _state(record: Sequence[Any]) -> list[Any]:
    fields = list(record)
    for index, value in enumerate(fields):
        if isinstance(value, list):
            fields[index] = tuple(value)
    return fields


__all__ = ["DiskCache", "Entry", "source_key", "trace_key"]
