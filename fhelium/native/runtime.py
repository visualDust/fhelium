"""Native Torch operator loading and runtime ABI validation."""

from __future__ import annotations

import importlib
import os
from collections.abc import Sequence
from typing import Any, cast
import sys
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

from ._abi import (
    SUPPORTED_NATIVE_BACKENDS,
    compatibility_mismatches,
    manifest_native_backends,
    manifest_path,
    python_abi_identity,
    read_manifest,
    runtime_identity,
    torch_library_path,
)


@dataclass(frozen=True)
class NativeStatus:
    """Native-operator availability and diagnostic paths for this runtime.

    ``available`` is true only after binary discovery, ABI-manifest validation,
    PyTorch loading, and FakeTensor registration succeed. ``reason`` and
    ``details`` explain the recorded result without triggering a new load.
    ``sdk_root`` contains libfhelium and libfhelium_torch under ``lib``, the
    public headers under ``include``, and the FHElium CMake package under
    ``share/cmake``. ``binary_path`` is the libfhelium_torch file that registers
    the operators.
    """

    available: bool
    reason: str
    details: tuple[str, ...]
    binary_path: Path
    manifest_path: Path
    backends: tuple[str, ...]
    sdk_root: Path


class NativeExtensionError(ImportError):
    """Raised when native operators are unavailable or ABI-incompatible."""


_NATIVE_DIR = Path(__file__).resolve().parent
_SOURCE_ROOT = _NATIVE_DIR.parents[1]
_TORCHOPS_DIR = _NATIVE_DIR / "torchops"
_PYTHON_ABI = python_abi_identity()
_SOABI = _PYTHON_ABI["soabi"]
_MANIFEST_PATH = manifest_path(_TORCHOPS_DIR, _SOABI)
_IS_SOURCE_CHECKOUT = all(
    path.exists()
    for path in (
        _SOURCE_ROOT / "pyproject.toml",
        _SOURCE_ROOT / "CMakeLists.txt",
        _SOURCE_ROOT / "csrc",
    )
)


def _project_version() -> str | None:
    try:
        return version("fhelium")
    except PackageNotFoundError:
        return None


def _diagnostic(status: NativeStatus) -> str:
    lines = [
        f"FHElium native extension is unavailable: {status.reason}",
        f"Expected binary: {status.binary_path}",
        f"Expected ABI manifest: {status.manifest_path}",
    ]
    lines.extend(f"  - {detail}" for detail in status.details)
    if _IS_SOURCE_CHECKOUT:
        lines.extend(
            [
                "Rebuild the editable native extension:",
                "  python -m pip install --editable . --no-build-isolation "
                "--no-cache-dir --verbose",
            ]
        )
    else:
        lines.extend(
            [
                "Remove any cached FHElium wheel and rebuild against the "
                "current Torch environment:",
                "  python -m pip cache remove fhelium",
                "  python -m pip install --no-build-isolation --no-cache-dir "
                "--verbose fhelium",
            ]
        )
    return "\n".join(lines)


def _unavailable(
    reason: str, *details: str, sdk_root: Path = _NATIVE_DIR
) -> NativeStatus:
    status = NativeStatus(
        available=False,
        reason=reason,
        details=tuple(details),
        binary_path=torch_library_path(sdk_root),
        manifest_path=_MANIFEST_PATH,
        backends=(),
        sdk_root=sdk_root,
    )
    if not _IS_SOURCE_CHECKOUT:
        raise NativeExtensionError(_diagnostic(status))
    return status


def _initialize_native() -> NativeStatus:
    if not _SOABI:
        return _unavailable("the current Python interpreter has no SOABI")
    if not _MANIFEST_PATH.is_file():
        return _unavailable("the native ABI manifest is missing")

    try:
        manifest = read_manifest(_MANIFEST_PATH)
    except ValueError as error:
        return _unavailable("the native ABI manifest is invalid", str(error))

    mismatches = compatibility_mismatches(
        manifest,
        runtime=runtime_identity(torch),
        project_version=_project_version(),
    )
    if mismatches:
        return _unavailable(
            "the native extension was built for a different Python/Torch ABI",
            *mismatches,
        )

    try:
        backends = manifest_native_backends(manifest)
    except ValueError as error:
        return _unavailable(
            "the native ABI manifest has invalid backend metadata", str(error)
        )

    # Wheels install the libfhelium SDK under native/; editable manifests
    # record their ABI-specific build-tree SDK.
    sdk_root = Path(manifest.get("sdk_root") or _NATIVE_DIR)
    library = torch_library_path(sdk_root)
    if not library.is_file():
        return _unavailable(
            "the native operator library is missing", sdk_root=sdk_root
        )
    try:
        # libfhelium_torch links libfhelium. Windows resolves it through the
        # DLL search path; other platforms use the library's runtime path.
        if sys.platform == "win32":
            os.add_dll_directory(str(sdk_root / "lib"))
        torch.ops.load_library(str(library))
    except Exception as error:
        return _unavailable(
            "PyTorch could not load the native operator library",
            f"{type(error).__name__}: {error}",
            sdk_root=sdk_root,
        )

    return NativeStatus(
        available=True,
        reason="native Python/Torch ABI matches the runtime",
        details=(),
        binary_path=library,
        manifest_path=_MANIFEST_PATH,
        backends=backends,
        sdk_root=sdk_root,
    )


_NATIVE_STATUS = _initialize_native()


def native_status() -> NativeStatus:
    """Return the immutable native-extension status recorded during import."""

    return _NATIVE_STATUS


def native_available() -> bool:
    """Return whether native operators loaded successfully for this runtime."""

    return _NATIVE_STATUS.available


def require_native() -> None:
    """Raise ``NativeExtensionError`` unless native operators are available."""

    if not _NATIVE_STATUS.available:
        raise NativeExtensionError(_diagnostic(_NATIVE_STATUS))


def _runtime_backend(backend: str) -> str:
    if backend not in SUPPORTED_NATIVE_BACKENDS:
        raise ValueError("backend must be 'cpu', 'cuda', or 'hip'")
    # PyTorch uses the CUDA device type and dispatch key on ROCm as well.
    if backend == "cuda" and torch.version.hip:
        return "hip"
    return backend


def native_backend_available(backend: str) -> bool:
    """Return availability for a native backend or PyTorch device type.

    On ROCm, the PyTorch device type ``cuda`` resolves to the HIP backend.
    """

    backend = _runtime_backend(backend)
    return _NATIVE_STATUS.available and backend in _NATIVE_STATUS.backends


def require_native_backend(backend: str) -> None:
    """Raise unless the loaded extension implements the requested backend.

    On ROCm, the PyTorch device type ``cuda`` resolves to the HIP backend.
    """

    require_native()
    backend = _runtime_backend(backend)
    if backend not in _NATIVE_STATUS.backends:
        enabled = ", ".join(_NATIVE_STATUS.backends)
        raise NativeExtensionError(
            f"FHElium was built for native backends [{enabled}], but this "
            f"operation requires {backend}. Rebuild with "
            f"-DFHELIUM_NATIVE_BACKENDS={backend.upper()} or "
            "-DFHELIUM_NATIVE_BACKENDS=AUTO."
        )


if _NATIVE_STATUS.available:
    try:
        from fhelium.native.wrapper import (
            fake_op,  # supports FakeTensor/custom-op registration # noqa: F401
        )
    except Exception as error:
        _NATIVE_STATUS = _unavailable(
            "native operators loaded, but FakeTensor registration failed",
            f"{type(error).__name__}: {error}",
        )


# CMake prefix containing the FHElium C++ package. Add it and
# ``torch.utils.cmake_prefix_path`` to ``CMAKE_PREFIX_PATH`` so that
# ``find_package(FHElium)`` locates libfhelium, its public headers, and the
# Torch build it was compiled against.
cmake_prefix_path = str(_NATIVE_STATUS.sdk_root / "share" / "cmake")


def _machine_extension() -> Any:
    return importlib.import_module("fhelium.native.runtime_info")


def query_machine(*, runtime_devices: bool = True) -> dict[str, Any]:
    """Query host/NUMA properties, CUDA-visible devices and physical GPU topology.

    ``devices`` and ``peers`` use process-visible device indices.
    ``physical_devices`` and ``physical_peers`` use management-API indices;
    NVIDIA discovery includes GPUs hidden by CUDA_VISIBLE_DEVICES. A physical
    record's ``index`` is None when it has no visible CUDA index.
    Set ``runtime_devices=False`` to query NVML/sysfs without initializing
    CUDA discovery, allowing device visibility to be configured afterward.
    """
    return cast(
        dict[str, Any], _machine_extension().query_machine(runtime_devices)
    )


def host_numa_node(address: int) -> int:
    """Query the NUMA node of the address's first host page, or -1 when unavailable."""
    return cast(int, _machine_extension().host_numa_node(address))


def sm_clock_hz(index: int) -> float | None:
    """Read the current device core clock in Hz, or None when unavailable."""
    return cast(float | None, _machine_extension().sm_clock_hz(index))


def measure_transfers(
    transfers: Sequence[dict[str, Any]], size: int = 256 << 20, repeats: int = 5
) -> dict[str, Any]:
    """Measure simultaneous native transfers and return raw per-copy intervals.

    Each request has CUDA ``source``/``target`` indices (-1 for host), a
    ``numa_node`` and a ``mode`` (pinned, pageable, p2p or host-staged);
    optional ``bytes`` overrides the size for an asymmetric transfer.
    Samples contain five large copies or fifty 4 KiB copies. Pageable host
    buffers rotate beyond L3 and use synchronized wall time; other modes use
    CUDA/HIP events. ``seconds`` records completion from pre-established
    device anchors, and ``span_seconds`` waits for all streams on one control
    stream. ``own_intervals`` contains each copy stream’s local event interval.
    """
    return cast(
        dict[str, Any],
        _machine_extension().measure_transfers(list(transfers), size, repeats),
    )


def measure_cpu(
    numa_node: int,
    repeats: int = 5,
    *,
    threads: int | None = None,
    memory_node: int | None = None,
) -> dict[str, Any]:
    """Measure CPU throughput within allowed affinity, accessing the selected NUMA memory."""
    return cast(
        dict[str, Any],
        _machine_extension().measure_cpu(
            numa_node, repeats, threads, memory_node
        ),
    )


__all__ = [
    "host_numa_node",
    "measure_cpu",
    "measure_transfers",
    "query_machine",
    "sm_clock_hz",
    "NativeExtensionError",
    "NativeStatus",
    "cmake_prefix_path",
    "native_available",
    "native_backend_available",
    "native_status",
    "require_native",
    "require_native_backend",
]
