#!/usr/bin/env python3
"""Build and validate one configured FHElium Linux wheel."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any, Protocol


class ReleaseConfiguration(Protocol):
    id: str
    torch_requirement: str
    torch_index_url: str
    torch_runtime_version: str
    torch_cuda_version: str | None
    torch_hip_version: str | None
    runtime_requirements: tuple[str, ...]
    torch_cxx11_abi: bool
    native_backends: tuple[str, ...]
    toolkit_version: str | None
    cuda_architectures: tuple[str, ...]
    cuda_ptx_architectures: tuple[str, ...]
    hip_architectures: tuple[str, ...]

    @property
    def has_hip(self) -> bool: ...

    @property
    def has_gpu(self) -> bool: ...

    @property
    def expected_runtime_soname(self) -> str | None: ...

    @property
    def has_cuda(self) -> bool: ...

    @property
    def cmake_cuda_architectures(self) -> tuple[str, ...]: ...

    @property
    def torch_cuda_architectures(self) -> tuple[str, ...]: ...


class ReleaseMatrix(Protocol):
    scikit_build_core_version: str
    nanobind_version: str

    def configuration(self, configuration_id: str) -> ReleaseConfiguration: ...


def load_release_matrix_module(source: Path) -> Any:
    path = source / "packaging" / "matrix.py"
    spec = importlib.util.spec_from_file_location(
        "_fhelium_release_matrix", path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load release-matrix implementation: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


def load_release_matrix(
    source: Path, matrix_path: Path | None = None
) -> ReleaseMatrix:
    module = load_release_matrix_module(source)
    return module.load_matrix(
        matrix_path or source / "packaging" / "release_matrix.json"
    )


def assert_torch_identity(
    python: Path, configuration: ReleaseConfiguration
) -> None:
    code = """
import json
import torch
print(json.dumps({
    'version': str(torch.__version__),
    'cuda': torch.version.cuda,
    'hip': torch.version.hip,
    'cxx11_abi': bool(torch.compiled_with_cxx11_abi()),
}))
"""
    actual = json.loads(
        subprocess.run(
            [str(python), "-c", code],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    expected = {
        "version": configuration.torch_runtime_version,
        "cuda": configuration.torch_cuda_version,
        "hip": configuration.torch_hip_version,
        "cxx11_abi": configuration.torch_cxx11_abi,
    }
    if actual != expected:
        raise RuntimeError(
            f"Torch identity does not match {configuration.id}: "
            f"expected={expected!r}, actual={actual!r}"
        )


def build_environment(
    configuration: ReleaseConfiguration,
) -> dict[str, str]:
    environment = os.environ.copy()
    toolkit_root: str | None = None
    cmake_arguments = [
        "-DFHELIUM_NATIVE_BACKENDS="
        + "+".join(backend.upper() for backend in configuration.native_backends)
    ]
    if configuration.has_cuda:
        if configuration.torch_cuda_version is None:
            raise RuntimeError(
                "CUDA configuration is missing torch_cuda_version"
            )
        toolkit_root = "/usr/local/cuda-" + configuration.torch_cuda_version
        environment.update(
            {
                "CUDA_HOME": toolkit_root,
                "CUDACXX": f"{toolkit_root}/bin/nvcc",
                "TORCH_CUDA_ARCH_LIST": ";".join(
                    configuration.torch_cuda_architectures
                ),
            }
        )
        cmake_arguments.extend(
            (
                "-DCMAKE_CUDA_ARCHITECTURES="
                + ";".join(configuration.cmake_cuda_architectures),
                f"-DCUDAToolkit_ROOT={toolkit_root}",
                f"-DCUDA_TOOLKIT_ROOT_DIR={toolkit_root}",
            )
        )
    if configuration.has_hip:
        cmake_arguments.append(
            "-DCMAKE_HIP_ARCHITECTURES="
            + ";".join(configuration.hip_architectures)
        )
        environment["PYTORCH_ROCM_ARCH"] = ";".join(
            configuration.hip_architectures
        )
    environment["CMAKE_BUILD_PARALLEL_LEVEL"] = environment.get(
        "CMAKE_BUILD_PARALLEL_LEVEL", str(os.cpu_count() or 1)
    )
    environment["CMAKE_ARGS"] = " ".join(cmake_arguments)
    environment["FHELIUM_RELEASE_CONFIGURATION_ID"] = configuration.id
    environment["FHELIUM_RELEASE_TOOLKIT_VERSION"] = (
        configuration.toolkit_version or ""
    )
    environment["FHELIUM_RELEASE_CUDA_ARCHITECTURES"] = ";".join(
        configuration.cuda_architectures
    )
    environment["FHELIUM_RELEASE_CUDA_PTX_ARCHITECTURES"] = ";".join(
        configuration.cuda_ptx_architectures
    )
    environment["FHELIUM_RELEASE_HIP_ARCHITECTURES"] = ";".join(
        configuration.hip_architectures
    )
    environment["FHELIUM_RELEASE_RUNTIME_REQUIREMENTS"] = json.dumps(
        configuration.runtime_requirements
    )
    environment["FHELIUM_RELEASE_TORCH_REQUIREMENT"] = (
        configuration.torch_requirement
    )
    return environment


def external_libraries(
    configuration: ReleaseConfiguration,
) -> tuple[str, ...]:
    libraries = ["libtorch*.so", "libc10*.so"]
    if configuration.has_cuda:
        libraries.append("libcudart.so.*")
    if configuration.has_hip:
        assert configuration.expected_runtime_soname is not None
        libraries.append(configuration.expected_runtime_soname)
    return tuple(libraries)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", required=True)
    parser.add_argument("--matrix", type=Path)
    parser.add_argument(
        "--platform-tag",
        choices=("manylinux_2_28_x86_64", "linux_x86_64"),
        default="manylinux_2_28_x86_64",
        help="raw linux_x86_64 preserves the host ABI; manylinux runs auditwheel",
    )
    parser.add_argument(
        "--use-installed-torch",
        action="store_true",
        help="reuse the preinstalled Torch after checking its declared ABI identity",
    )
    parser.add_argument("--llvm-objdump", type=Path)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--verify-install",
        action="store_true",
        help="install the repaired wheel and execute its native CPU backend",
    )
    return parser.parse_args()


def run(*command: str, env: dict[str, str] | None = None) -> None:
    subprocess.run(command, check=True, env=env)


def torch_external_library_paths(python: Path) -> str:
    code = """
from pathlib import Path
import torch
root = Path(torch.__file__).resolve().parent.parent
paths = [root / 'torch' / 'lib', *root.glob('nvidia/*/lib'), *root.glob('_rocm_sdk_core/lib')]
print(':'.join(str(path) for path in paths if path.is_dir()))
"""
    return subprocess.run(
        [str(python), "-c", code],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def main() -> None:
    args = parse_args()
    python = Path(os.path.abspath(args.python))
    source = args.source.resolve()
    output = args.output.resolve()
    matrix_path = (
        args.matrix.resolve()
        if args.matrix
        else source / "packaging" / "release_matrix.json"
    )
    release_matrix = load_release_matrix(source, matrix_path)
    configuration = release_matrix.configuration(args.configuration)
    project = tomllib.loads(
        (source / "pyproject.toml").read_text(encoding="utf-8")
    )["project"]
    project_version = project["version"]
    if output.exists():
        shutil.rmtree(output)
    raw = output / "raw"
    wheelhouse = output / "wheelhouse"
    raw.mkdir(parents=True)
    wheelhouse.mkdir()

    run(
        str(python),
        "-m",
        "pip",
        "install",
        f"scikit-build-core=={release_matrix.scikit_build_core_version}",
        f"nanobind=={release_matrix.nanobind_version}",
    )
    if not args.use_installed_torch:
        run(
            str(python),
            "-m",
            "pip",
            "install",
            configuration.torch_requirement,
            *configuration.runtime_requirements,
            "--index-url",
            configuration.torch_index_url,
        )

    assert_torch_identity(python, configuration)
    environment = build_environment(configuration)
    run(
        str(python),
        "-m",
        "pip",
        "wheel",
        str(source),
        "--no-build-isolation",
        "--no-deps",
        "--no-cache-dir",
        "--wheel-dir",
        str(raw),
        env=environment,
    )
    wheels = list(raw.glob("fhelium-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"expected one raw wheel, found {wheels!r}")

    if args.platform_tag == "linux_x86_64":
        shutil.copy2(wheels[0], wheelhouse / wheels[0].name)
    else:
        audit_environment = os.environ.copy()
        audit_environment["AUDITWHEEL_LD_LIBRARY_PATH"] = (
            torch_external_library_paths(python)
        )
        repair_command = ["auditwheel", "repair", "--plat", args.platform_tag]
        for library in external_libraries(configuration):
            repair_command.extend(("--exclude", library))
        repair_command.extend(("--wheel-dir", str(wheelhouse), str(wheels[0])))
        run(*repair_command, env=audit_environment)

    repaired_wheels = list(wheelhouse.glob("fhelium-*.whl"))
    if len(repaired_wheels) != 1:
        raise RuntimeError(
            f"expected one repaired wheel, found {repaired_wheels!r}"
        )
    check_command = [
        str(python),
        str(source / "packaging" / "linux_wheel_check.py"),
        str(repaired_wheels[0]),
        "--matrix",
        str(matrix_path),
        "--configuration",
        configuration.id,
        "--project-version",
        project_version,
        "--platform-tag",
        args.platform_tag,
    ]
    if configuration.has_cuda:
        if configuration.torch_cuda_version is None:
            raise RuntimeError(
                "CUDA configuration is missing torch_cuda_version"
            )
        toolkit_root = "/usr/local/cuda-" + configuration.torch_cuda_version
        check_command.extend(("--cuobjdump", f"{toolkit_root}/bin/cuobjdump"))
    if configuration.has_hip:
        llvm_objdump = args.llvm_objdump
        if llvm_objdump is None:
            code = "from pathlib import Path; from torch.utils.cpp_extension import ROCM_HOME; print(Path(ROCM_HOME) / 'llvm/bin/llvm-objdump')"
            llvm_objdump = Path(
                subprocess.run(
                    [str(python), "-c", code],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.strip()
            )
        check_command.extend(("--llvm-objdump", str(llvm_objdump)))
    run(*check_command)
    if args.verify_install:
        run(
            str(python),
            "-m",
            "pip",
            "install",
            "safetensors==0.8.0",
            "--force-reinstall",
        )
        # The compile check imports the NumPy and mpmath dependencies; the
        # installed Torch satisfies the pinned Torch requirement.
        run(
            str(python),
            "-m",
            "pip",
            "install",
            str(repaired_wheels[0]),
            "--extra-index-url",
            configuration.torch_index_url,
        )
        verification_code = """
import importlib
import torch
import fhelium
from fhelium.native import native_status

status = native_status()
assert status.available, status
assert set(status.backends) == set(expected_backends)
if {'cuda', 'hip'} & set(expected_backends):
    importlib.import_module('fhelium.native.cuda.cuda_info')
lhs = torch.tensor([[[1, 2, 3, 4]]], dtype=torch.int64)
parameters = torch.zeros((8, 1), dtype=torch.int64)
parameters[0, 0] = 34
actual = torch.ops.fhelium_rns_ops.add_standard(lhs, lhs, parameters)
expected = torch.tensor([[[2, 4, 6, 8]]], dtype=torch.int64)
assert torch.equal(actual, expected)
import linecache
from fhelium import compile as fc
from fhelium.eager import Engine
engine = Engine(fhelium.Preset.slots8192_scale40_depth7, rng_seed=24, rng_nonce=7)
secret = engine.create_secret_key()
message = torch.linspace(-0.02, 0.03, engine.num_slots, dtype=torch.float64)
ciphertext = engine.encrypt_message(message, engine.create_public_key(secret))
source = "def product(x):\\n    ntt = engine.coefficient_domain_to_ntt_domain(x)\\n    return engine.ntt_domain_to_coefficient_domain(engine.multiply(ntt, ntt))\\n"
linecache.cache["<fhelium-wheel-product>"] = (len(source), None, source.splitlines(True), "<fhelium-wheel-product>")
namespace = {"engine": engine}
exec(compile(source, "<fhelium-wheel-product>", "exec"), namespace)
product = namespace["product"]
assert torch.equal(fc.compile(product)(ciphertext).data, product(ciphertext).data)
print(fhelium.__file__, status)
"""
        smoke_environment = os.environ.copy()
        smoke_environment.pop("LD_LIBRARY_PATH", None)
        smoke_environment.pop("PYTHONPATH", None)
        run(
            str(python),
            "-I",
            "-c",
            f"expected_backends = {list(configuration.native_backends)!r}\n"
            + verification_code,
            env=smoke_environment,
        )
    print(repaired_wheels[0])


if __name__ == "__main__":
    main()
