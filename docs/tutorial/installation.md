# Installation

On Linux and Windows, FHElium installs as a prebuilt wheel built for one PyTorch version and compute platform; install the wheel that matches the PyTorch distribution of the environment. A source build compiles the native extension against the PyTorch installation in the active environment. Use Python 3.12 or 3.13 and install the intended PyTorch distribution from the [official PyTorch selector](https://pytorch.org/get-started/locally/); a source build also requires a compiler supporting the C++ standard required by that Torch build: C++17 or C++20.

<InstallCommand :show-details-link="false" />

The `fhelium` package also contains the C++ library `libfhelium`, its headers, the `FHElium` CMake package, and the compiler extension `fhelium._mlir` used by `fhelium.compile`. Selecting C++ in the installer selects a source build and appends the commands that configure a CMake project against the installed package; [Call the native library from C++](../how-to/call-native-library-from-cpp.md) describes linking and the C++ interface.

Binary compatibility includes the Python ABI, pinned Torch version, Torch CUDA or HIP version, C++ ABI, and compiled GPU architectures. Published prebuilt wheels cover CPU and NVIDIA CUDA configurations. The CUDA configurations use CUDA 13 Torch builds and require NVIDIA driver 580 or newer. AMD ROCm builds currently use the source-checkout procedure below. Prebuilt Linux wheels are complete `fhelium` wheels served by FHElium's static release store. The installer above selects the configuration-specific wheel index corresponding to the chosen Torch and compute platform. PyPI provides the source distribution for supported source-build environments.

Source builds also compile the compiler extension, which links LLVM/MLIR 23 statically. Build the pinned LLVM/MLIR 23.1.6 installation once per machine with `packaging/build_mlir.py` from the FHElium repository or source distribution, and set `FHELIUM_MLIR_DIR` to its CMake package directory:

```bash
python -m pip install "scikit-build-core==1.0.3" "nanobind==2.15.0" "cmake>=3.20" ninja
python packaging/build_mlir.py \
  --prefix "$HOME/.local/opt/fhelium-mlir" \
  --work-dir "$HOME/.cache/fhelium-mlir-build"
export FHELIUM_MLIR_DIR="$HOME/.local/opt/fhelium-mlir/lib/cmake/mlir"
```

The script downloads the LLVM 23.1.6 source release, checks its SHA-256 digest, and builds the MLIR libraries, TableGen tools, and Python binding sources with Ninja; the build takes about 6 minutes with 48 x86-64 cores, 14 minutes on a 10-core Apple M4, and 20 minutes with 16 threads under MSVC, and the installation occupies 2–3 GB. One installation serves every supported CPython version and Torch configuration of the machine. The script records its configuration in `fhelium-mlir.json` under the prefix, so running it again with an unchanged configuration returns immediately. On Windows, run it from a Visual Studio 2022 Developer PowerShell for x64, where `cl.exe` is available. An existing LLVM/MLIR 23 build can be used instead when it was configured with `LLVM_ENABLE_PROJECTS=mlir`, `MLIR_ENABLE_BINDINGS_PYTHON=ON`, and `LLVM_INSTALL_UTILS=ON`; on Linux and macOS it should also be compiled with `-fvisibility=hidden` because the extension shares a process with the LLVM copy in Triton.

The following command then builds from the PyPI source distribution against the preinstalled target Torch environment:

```bash
CMAKE_ARGS="-DFHELIUM_NATIVE_BACKENDS=CPU+CUDA" \
  python -m pip install \
    --no-binary=fhelium \
    --no-build-isolation --no-cache-dir --verbose \
    fhelium
```

A local wheel is built with the same environment by `python -m pip wheel . --no-build-isolation --no-deps --no-cache-dir --wheel-dir dist` in a source checkout; the wheel matches the Python, Torch, and native backend selection of the build environment.

CUDA source builds require a toolkit with the same major version as the preinstalled Torch CUDA build; using the same minor version is preferred. CPU-only builds set `CMAKE_ARGS="-DFHELIUM_NATIVE_BACKENDS=CPU"`. `CMAKE_CUDA_ARCHITECTURES` optionally overrides the generated architecture list. [Environment variables](../api/environment-variables.md#build) lists the build variables and options. The generated list emits native images for its default targets and PTX for the newest target recognized by the selected toolkit.

## Experimental AMD ROCm source builds

On Linux, install the intended ROCm PyTorch distribution and its compatible HIP development toolkit. PyTorch identifies AMD GPU Tensors with `device="cuda"`; `torch.version.hip` identifies the HIP runtime. Keep the Triton distribution supplied with that Torch environment.

From a source checkout with `FHELIUM_MLIR_DIR` set as described above, build CPU and HIP execution:

```bash
python -m pip install "scikit-build-core==1.0.3" "nanobind==2.15.0" "cmake>=3.21" ninja
CMAKE_ARGS="-DFHELIUM_NATIVE_BACKENDS=CPU+HIP -DCMAKE_HIP_ARCHITECTURES=gfx942" \
  python -m pip install --no-build-isolation --no-cache-dir --verbose .
```

`gfx942` targets MI300X. `CMAKE_HIP_ARCHITECTURES` selects the AMD code objects included in the extension; omitting it uses HIP toolchain discovery. `AUTO` chooses CPU plus the GPU backend of the selected Torch build. CMake compiles the checked-in HIP implementation directly and links Torch's HIP libraries. CUDA and HIP builds use separate Torch environments and produce distinct native ABI identities.

## Verify

```bash
python -c "import torch, fhelium; print(torch.__version__, fhelium.__version__)"
python -c "from fhelium.native import native_status; print(native_status())"
```

For a CUDA or HIP build, inspect visible devices with `fhelium platform show` and peer connectivity with `fhelium platform show`. Native loading checks the Python, Torch, CUDA/HIP, and C++ ABI identities recorded at build time. Import errors include the detected mismatch and rebuild guidance; `native_status()` reports the loaded extension and its enabled backends.
