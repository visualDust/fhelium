#!/usr/bin/env python3
"""Build the pinned LLVM/MLIR installation that FHElium's compiler links.

The installation contains the MLIR static libraries, TableGen tools, CMake
packages and Python binding sources. It does not depend on the Python version
of the interpreter that configures it, so one installation serves every
supported CPython. A completed installation records its recipe in
``fhelium-mlir.json``; a later run with the same recipe leaves it unchanged.

Run the script with a Python that has ``nanobind``, ``cmake`` and ``ninja``
available. On Windows, run it from an MSVC developer environment of the
compiler that builds FHElium. Configure FHElium with
``FHELIUM_MLIR_DIR=<prefix>/lib/cmake/mlir``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

LLVM_VERSION = "23.1.6"
SOURCE_URL = (
    "https://github.com/llvm/llvm-project/releases/download/"
    f"llvmorg-{LLVM_VERSION}/llvm-project-{LLVM_VERSION}.src.tar.xz"
)
SOURCE_SHA256 = (
    "d3b86ab29cfb4445a6652e5c2642ccc75e04e38084dde3701d323320f35a31da"
)
# Source directories that an MLIR build reads; the test suites are not built.
SOURCE_PARTS = ("cmake", "libc", "llvm", "mlir", "third-party")
SKIPPED_PARTS = (
    "libc/test",
    "llvm/test",
    "llvm/unittests",
    "mlir/test",
    "mlir/unittests",
)
STAMP = "fhelium-mlir.json"


def cmake_options() -> dict[str, str]:
    options = {
        "CMAKE_BUILD_TYPE": "Release",
        "LLVM_ENABLE_PROJECTS": "mlir",
        "LLVM_TARGETS_TO_BUILD": "host",
        "LLVM_ENABLE_ASSERTIONS": "OFF",
        "LLVM_INCLUDE_TESTS": "OFF",
        "LLVM_INCLUDE_BENCHMARKS": "OFF",
        "LLVM_INCLUDE_EXAMPLES": "OFF",
        "LLVM_BUILD_EXAMPLES": "OFF",
        "MLIR_INCLUDE_TESTS": "OFF",
        "MLIR_ENABLE_EXECUTION_ENGINE": "OFF",
        "LLVM_ENABLE_ZLIB": "OFF",
        "LLVM_ENABLE_ZSTD": "OFF",
        "LLVM_ENABLE_LIBXML2": "OFF",
        "LLVM_ENABLE_LIBEDIT": "OFF",
        "LLVM_ENABLE_LIBPFM": "OFF",
        "LLVM_ENABLE_PIC": "ON",
        "CMAKE_POSITION_INDEPENDENT_CODE": "ON",
        "LLVM_INSTALL_UTILS": "ON",
        "MLIR_ENABLE_BINDINGS_PYTHON": "ON",
    }
    if os.name == "nt":
        # The DIA SDK headers require ATL, which the build tools omit.
        options["LLVM_ENABLE_DIA_SDK"] = "OFF"
    else:
        # The libraries are linked into extension modules that share a
        # process with other LLVM copies, such as Triton's.
        options["CMAKE_C_FLAGS"] = "-fvisibility=hidden"
        options["CMAKE_CXX_FLAGS"] = (
            "-fvisibility=hidden -fvisibility-inlines-hidden"
        )
    return options


def fetch_source(work: Path) -> Path:
    archive = work / f"llvm-project-{LLVM_VERSION}.src.tar.xz"
    if not archive.exists():
        partial = archive.with_suffix(".partial")
        print(f"Downloading {SOURCE_URL}", flush=True)
        with urllib.request.urlopen(SOURCE_URL) as response:
            with partial.open("wb") as stream:
                shutil.copyfileobj(response, stream, 1 << 20)
        partial.replace(archive)
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != SOURCE_SHA256:
        raise SystemExit(
            f"{archive} has SHA-256 {digest.hexdigest()}, expected "
            f"{SOURCE_SHA256}; remove it and retry"
        )
    source = work / "src"
    if not (source / "llvm" / "CMakeLists.txt").exists():
        shutil.rmtree(source, ignore_errors=True)
        root = f"llvm-project-{LLVM_VERSION}.src/"
        with tarfile.open(archive) as bundle:
            members = []
            for member in bundle:
                if not member.name.startswith(root):
                    continue
                relative = member.name[len(root) :]
                if relative.split("/", 1)[0] not in SOURCE_PARTS or any(
                    relative == part or relative.startswith(part + "/")
                    for part in SKIPPED_PARTS
                ):
                    continue
                if member.issym() or member.islnk():
                    continue
                member.name = relative
                members.append(member)
            print(f"Extracting {len(members)} source files", flush=True)
            bundle.extractall(source, members=members, filter="data")
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--prefix", type=Path, required=True, help="installation directory"
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        required=True,
        help="directory for the source archive and the build tree",
    )
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument(
        "--keep-build",
        action="store_true",
        help="keep the source and build trees after installation",
    )
    args = parser.parse_args()
    prefix = args.prefix.resolve()
    work = args.work_dir.resolve()
    import nanobind

    options = cmake_options()
    identity = {"llvm_version": LLVM_VERSION, "options": options}
    stamp = prefix / STAMP
    if stamp.exists():
        recorded = json.loads(stamp.read_text(encoding="utf-8"))
        if {key: recorded.get(key) for key in identity} == identity:
            print(f"FHELIUM_MLIR_DIR={prefix / 'lib' / 'cmake' / 'mlir'}")
            return
        # The prefix holds an installation of another recipe.
        shutil.rmtree(prefix)
    work.mkdir(parents=True, exist_ok=True)
    source = fetch_source(work)
    build = work / "build"
    subprocess.run(
        [
            "cmake",
            "-G",
            "Ninja",
            "-S",
            str(source / "llvm"),
            "-B",
            str(build),
            f"-DCMAKE_INSTALL_PREFIX={prefix}",
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-DPython_EXECUTABLE={sys.executable}",
            f"-Dnanobind_DIR={nanobind.cmake_dir()}",
            *(f"-D{name}={value}" for name, value in options.items()),
        ],
        check=True,
    )
    subprocess.run(
        [
            "cmake",
            "--build",
            str(build),
            "--target",
            "install",
            "-j",
            str(args.jobs),
        ],
        check=True,
    )
    record = {
        **identity,
        "source_sha256": SOURCE_SHA256,
        "python": sys.executable,
        "nanobind": nanobind.__version__,
    }
    stamp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if not args.keep_build:
        shutil.rmtree(build)
        shutil.rmtree(source)
    print(f"FHELIUM_MLIR_DIR={prefix / 'lib' / 'cmake' / 'mlir'}")


if __name__ == "__main__":
    main()
