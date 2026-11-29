cmake_minimum_required(VERSION 3.18...3.26)

project(fhelium-csrc LANGUAGES CXX)

list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(FHEliumTorch)
include(FHEliumBackends)
fhelium_configure_torch_parallel()

if(FHELIUM_BUILD_CUDA)
  include(FHEliumCuda)
elseif(FHELIUM_BUILD_HIP)
  include(FHEliumHip)
endif()

include(FHEliumNativeTargets)
include(FHEliumNativeInstall)
fhelium_prepare_native_install()

set(FHELIUM_CSRC "${CMAKE_CURRENT_SOURCE_DIR}/csrc")
add_fhelium_library(
  fhelium "${FHELIUM_CSRC}/include" "${FHELIUM_CSRC}/ops"
  "${FHELIUM_CSRC}/parameters" "${FHELIUM_CSRC}/tables" "${FHELIUM_CSRC}/keys")
add_fhelium_torch_library(
  fhelium_torch "${FHELIUM_CSRC}/torchops" "${FHELIUM_CSRC}/runner"
  "${FHELIUM_CSRC}/artifact" fhelium)
if(FHELIUM_BUILD_CUDA)
  add_fhelium_runtime_info_module(
    cuda_info "${CMAKE_CURRENT_SOURCE_DIR}/csrc/runtime/cuda_info.cpp" cuda)
elseif(FHELIUM_BUILD_HIP)
  add_fhelium_runtime_info_module(
    cuda_info "${CMAKE_CURRENT_SOURCE_DIR}/csrc/runtime/hip_info.cpp" cuda)
endif()

# MLIR compiler and its Python package fhelium._mlir.
if(SKBUILD_STATE STREQUAL "editable")
  set(FHELIUM_MLIR_PYTHON_INSTALL_DIR
      "${CMAKE_CURRENT_SOURCE_DIR}/fhelium/_mlir")
elseif(SKBUILD)
  set(FHELIUM_MLIR_PYTHON_INSTALL_DIR "_mlir")
endif()
add_subdirectory(csrc/compiler)

fhelium_finalize_native_install()
