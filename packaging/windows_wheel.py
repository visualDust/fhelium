#!/usr/bin/env python3
"""Build or inspect one FHElium Windows wheel."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path
from typing import Any, Mapping

from matrix import WINDOWS, Configuration, load_matrix
from verify_public_wheels import verification_code

ROOT = Path(os.path.abspath(Path(__file__).parent.parent))


def absolute_path(path: Path) -> Path:
    """Make a path absolute without dereferencing a caller-selected alias."""

    return Path(os.path.abspath(path))


def run(
    *command: str,
    cwd: Path,
    env: Mapping[str, str] | None = None,
    capture: bool = False,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        env=None if env is None else dict(env),
        check=True,
        capture_output=capture,
        text=True,
    )


def clean_environment() -> dict[str, str]:
    environment = dict(os.environ)
    prefixes = ("CMAKE_", "CONDA_", "CUDA_", "NVCC_", "VC", "VS", "WINDOWSSDK")
    names = {
        "CC",
        "CL",
        "CXX",
        "CUDACXX",
        "CUDAARCHS",
        "CUDA_HOME",
        "CUDA_PATH",
        "INCLUDE",
        "LIB",
        "LIBPATH",
        "LINK",
        "PYTHONHOME",
        "PYTHONPATH",
        "TORCH_CUDA_ARCH_LIST",
        "VIRTUAL_ENV",
        "_CL_",
        "_LINK_",
    }
    for name in list(environment):
        upper = name.upper()
        if upper in names or upper.startswith(prefixes):
            environment.pop(name, None)
    environment.update(
        PIP_CONFIG_FILE=os.devnull,
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        PIP_NO_CACHE_DIR="1",
        PYTHONNOUSERSITE="1",
        VSCMD_SKIP_SENDTELEMETRY="1",
    )
    return environment


def python_identity(python: Path, abi: str, *, cwd: Path) -> None:
    code = """
import json, platform, struct, sys, sysconfig
print(json.dumps({
 'implementation': sys.implementation.name,
 'version': [sys.version_info.major, sys.version_info.minor],
 'machine': platform.machine().upper(),
 'bits': struct.calcsize('P') * 8,
 'suffix': sysconfig.get_config_var('EXT_SUFFIX'),
}))
"""
    value = json.loads(
        run(str(python), "-I", "-c", code, cwd=cwd, capture=True).stdout
    )
    minor = int(abi.removeprefix("cp3").split("-", 1)[0])
    expected_suffix = f".cp3{minor}-win_amd64.pyd"
    expected = {
        "implementation": "cpython",
        "version": [3, minor],
        "machine": "AMD64",
        "bits": 64,
        "suffix": expected_suffix,
    }
    if value != expected:
        raise RuntimeError(f"Python does not match {abi}/win_amd64: {value!r}")


def vs_environment(
    builder: dict[str, Any], *, temporary_root: Path
) -> dict[str, str]:
    program_files = Path(
        os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")
    )
    vswhere = (
        program_files / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    )
    result = run(
        str(vswhere),
        "-latest",
        "-products",
        "*",
        "-version",
        "[17.0,18.0)",
        "-requires",
        "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
        "-property",
        "installationPath",
        cwd=ROOT,
        env=clean_environment(),
        capture=True,
    )
    visual_studio = Path(result.stdout.strip())
    command = visual_studio / "Common7" / "Tools" / "VsDevCmd.bat"
    with tempfile.TemporaryDirectory(
        prefix="fhelium-vs-", dir=temporary_root
    ) as temporary:
        script = Path(temporary) / "environment.cmd"
        script.write_text(
            "@echo off\n"
            f'call "{command}" -no_logo -host_arch=x64 -arch=x64 '
            f'-winsdk={builder["windows_sdk_version"]} '
            f'-vcvars_ver={builder["msvc_toolset_version"]}\n'
            "if errorlevel 1 exit /b %errorlevel%\nset\n",
            encoding="utf-8",
        )
        result = run(
            os.environ.get("ComSpec", "C:/Windows/System32/cmd.exe"),
            "/d",
            "/c",
            str(script),
            cwd=ROOT,
            env=clean_environment(),
            capture=True,
        )
    environment = clean_environment()
    for line in result.stdout.splitlines():
        if "=" in line and not line.startswith("="):
            name, value = line.split("=", 1)
            environment[name] = value
    if (
        environment.get("VCToolsVersion", "").rstrip("\\/")
        != builder["msvc_toolset_version"]
    ):
        raise RuntimeError(
            "selected MSVC toolset differs from the release matrix"
        )
    if (
        environment.get("WindowsSDKVersion", "").rstrip("\\/")
        != builder["windows_sdk_version"]
    ):
        raise RuntimeError(
            "selected Windows SDK differs from the release matrix"
        )
    return environment


def toolkit_root(
    configuration: Configuration, requested: Path | None
) -> Path | None:
    toolkit = configuration.toolkit(WINDOWS)
    if toolkit is None:
        if requested is not None:
            raise RuntimeError("CPU wheel cannot select a CUDA Toolkit")
        return None
    if requested is None:
        requested = (
            Path(os.environ.get("ProgramFiles", "C:/Program Files"))
            / "NVIDIA GPU Computing Toolkit"
            / "CUDA"
            / f"v{'.'.join(toolkit.version.split('.')[:2])}"
        )
    root = requested.resolve()
    if (
        not (root / "bin" / "nvcc.exe").is_file()
        or not (root / "bin" / "cuobjdump.exe").is_file()
    ):
        raise RuntimeError(f"incomplete CUDA Toolkit: {root}")
    return root


def cuda_compiler_root(root: Path) -> Path:
    """Return a no-space Toolkit spelling accepted by nvcc host options."""

    if " " not in str(root):
        return root
    buffer = ctypes.create_unicode_buffer(32768)
    length = ctypes.windll.kernel32.GetShortPathNameW(  # type: ignore[attr-defined]
        str(root), buffer, len(buffer)
    )
    if length == 0 or length >= len(buffer) or " " in buffer.value:
        raise RuntimeError(
            "CUDA Toolkit has no no-space Windows path for native compilation: "
            f"{root}"
        )
    return Path(buffer.value)


def build(args: argparse.Namespace) -> Path:
    if os.name != "nt" or platform.machine().upper() != "AMD64":
        raise RuntimeError("Windows wheel builds require Windows AMD64")
    source = absolute_path(args.source)
    matrix_path = source / "packaging" / "release_matrix.json"
    matrix = load_matrix(matrix_path, validate_schema=False)
    configuration = matrix.configuration(args.configuration)
    if (
        not configuration.supports(WINDOWS)
        or args.python_abi not in matrix.python_abis
    ):
        raise RuntimeError("cell is not declared by the release matrix")
    base_python = absolute_path(args.python)
    python_identity(base_python, args.python_abi, cwd=source)

    work_root = absolute_path(args.work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    work = work_root / f"{configuration.id}-{args.python_abi}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    build_environment = work / "environment"
    run(
        str(base_python),
        "-I",
        "-m",
        "venv",
        "--copies",
        str(build_environment),
        cwd=source,
        env=clean_environment(),
    )
    python = build_environment / "Scripts" / "python.exe"
    builder = matrix.platform(WINDOWS).builder
    pins = (
        f"pip=={builder['pip_version']}",
        f"cmake=={builder['cmake_version']}",
        f"ninja=={builder['ninja_version']}",
        f"packaging=={builder['packaging_version']}",
        f"jsonschema=={matrix.jsonschema_version}",
        f"scikit-build-core=={matrix.scikit_build_core_version}",
        f"nanobind=={matrix.nanobind_version}",
    )
    run(
        str(python),
        "-I",
        "-m",
        "pip",
        "install",
        "--only-binary=:all:",
        *pins,
        cwd=source,
        env=clean_environment(),
    )
    run(
        str(python),
        "-I",
        str(source / "packaging" / "matrix.py"),
        "--matrix",
        str(matrix_path),
        "validate",
        cwd=source,
        env=clean_environment(),
    )
    run(
        str(python),
        "-I",
        "-m",
        "pip",
        "install",
        "--only-binary=:all:",
        "--index-url",
        configuration.torch_index_url,
        configuration.torch_requirement,
        cwd=source,
        env=clean_environment(),
    )
    environment = vs_environment(builder, temporary_root=work)
    environment["PATH"] = str(python.parent) + os.pathsep + environment["PATH"]
    # The first cell builds the pinned LLVM/MLIR; later cells reuse it.
    mlir_prefix = absolute_path(args.mlir_prefix)
    run(
        str(python),
        "-I",
        str(source / "packaging" / "build_mlir.py"),
        "--prefix",
        str(mlir_prefix),
        "--work-dir",
        str(work_root / "mlir"),
        cwd=source,
        env=environment,
    )
    environment["FHELIUM_MLIR_DIR"] = str(
        mlir_prefix / "lib" / "cmake" / "mlir"
    )
    root = toolkit_root(configuration, args.cuda_toolkit_root)
    compiler_root = None if root is None else cuda_compiler_root(root)
    backends = "+".join(item.upper() for item in configuration.native_backends)
    cmake_args = [
        f"-DFHELIUM_NATIVE_BACKENDS={backends}",
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    if compiler_root is not None:
        cmake_arch = ";".join(configuration.cmake_cuda_architectures)
        torch_arch = ";".join(configuration.torch_cuda_architectures)
        environment.update(
            CUDA_HOME=str(compiler_root),
            CUDA_PATH=str(compiler_root),
            CUDACXX=str(compiler_root / "bin" / "nvcc.exe"),
            CUDAARCHS=cmake_arch,
            TORCH_CUDA_ARCH_LIST=torch_arch,
        )
        cmake_args.extend(
            (
                f"-DCUDAToolkit_ROOT={compiler_root}",
                f"-DCMAKE_CUDA_ARCHITECTURES={cmake_arch}",
            )
        )
    environment.update(
        CMAKE_ARGS=" ".join(
            f'"{item}"' if " " in item else item for item in cmake_args
        ),
        CMAKE_GENERATOR="Ninja",
        CMAKE_BUILD_PARALLEL_LEVEL=str(os.cpu_count() or 1),
        FHELIUM_RELEASE_CONFIGURATION_ID=configuration.id,
        FHELIUM_RELEASE_TOOLKIT_VERSION=(
            "" if root is None else configuration.toolkit(WINDOWS).version
        ),
        FHELIUM_RELEASE_CUDA_ARCHITECTURES=";".join(
            configuration.cuda_architectures
        ),
        FHELIUM_RELEASE_CUDA_PTX_ARCHITECTURES=";".join(
            configuration.cuda_ptx_architectures
        ),
        FHELIUM_RELEASE_TORCH_REQUIREMENT=configuration.torch_requirement,
    )
    output = absolute_path(args.output)
    wheelhouse = output / configuration.id / args.python_abi / "wheelhouse"
    wheelhouse.mkdir(parents=True, exist_ok=True)
    for previous in wheelhouse.glob("fhelium-*-win_amd64.whl"):
        previous.unlink()
    run(
        str(python),
        "-I",
        "-m",
        "pip",
        "wheel",
        str(source),
        "--no-build-isolation",
        "--no-deps",
        "--no-cache-dir",
        "--wheel-dir",
        str(wheelhouse),
        "--config-settings",
        f"build-dir={work / 'build'}",
        cwd=source,
        env=environment,
    )
    wheels = list(wheelhouse.glob("fhelium-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"expected one wheel, found {wheels!r}")
    if args.verify_install:
        verify_installed_wheel(
            wheels[0],
            base_python=base_python,
            configuration=configuration,
            source=source,
            work_root=work,
        )
    shutil.rmtree(work)
    print(wheels[0])
    return wheels[0]


def verify_installed_wheel(
    wheel: Path,
    *,
    base_python: Path,
    configuration: Configuration,
    source: Path,
    work_root: Path,
) -> None:
    """Install one wheel in a clean environment and run native operators."""

    root = work_root / "installed-wheel-verification"
    shutil.rmtree(root, ignore_errors=True)
    environment = clean_environment()
    run(
        str(base_python),
        "-I",
        "-m",
        "venv",
        "--copies",
        str(root),
        cwd=source,
        env=environment,
    )
    python = root / "Scripts" / "python.exe"
    system_root = Path(environment.get("SystemRoot", "C:/Windows"))
    environment["PATH"] = os.pathsep.join(
        (str(python.parent), str(system_root / "System32"), str(system_root))
    )
    run(
        str(python),
        "-I",
        "-m",
        "pip",
        "install",
        "--only-binary=:all:",
        "--index-url",
        configuration.torch_index_url,
        configuration.torch_requirement,
        cwd=root,
        env=environment,
    )
    run(
        str(python),
        "-I",
        "-m",
        "pip",
        "install",
        "--only-binary=:all:",
        "--extra-index-url",
        configuration.torch_index_url,
        str(wheel),
        cwd=root,
        env=environment,
    )
    project_version = tomllib.loads(
        (source / "pyproject.toml").read_text(encoding="utf-8")
    )["project"]["version"]
    code = verification_code(
        configuration, project_version, gpu=configuration.has_cuda
    )
    run(str(python), "-I", "-c", code, cwd=root, env=environment)
    shutil.rmtree(root)


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", required=True)
    parser.add_argument(
        "--python-abi", required=True, choices=("cp312-cp312", "cp313-cp313")
    )
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--cuda-toolkit-root", type=Path)
    parser.add_argument("--mlir-prefix", type=Path, required=True)
    parser.add_argument("--verify-install", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    build(args())
