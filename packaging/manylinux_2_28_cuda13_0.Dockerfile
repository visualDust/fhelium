ARG MANYLINUX_IMAGE=quay.io/pypa/manylinux_2_28_x86_64@sha256:f854c50adf7b7a325bc4794316f3758d387a41d61f9e2ebca0f26c7dc8f761d4

# LLVM/MLIR for the FHElium compiler. The stage is identical in every builder
# Dockerfile, so the CPU and CUDA images share its build cache.
FROM ${MANYLINUX_IMAGE} AS mlir
COPY packaging/build_mlir.py /tmp/build_mlir.py
RUN export PATH=/opt/python/cp313-cp313/bin:$PATH \
    && python -m pip install --no-cache-dir --root-user-action=ignore \
        cmake==4.4.2 ninja==1.13.0 nanobind==2.15.0 \
    && python /tmp/build_mlir.py \
        --prefix /opt/mlir --work-dir /tmp/mlir-work \
    && rm -rf /tmp/mlir-work /tmp/build_mlir.py

FROM ${MANYLINUX_IMAGE}
COPY --from=mlir /opt/mlir /opt/mlir
ENV FHELIUM_MLIR_DIR=/opt/mlir/lib/cmake/mlir

RUN dnf --assumeyes install dnf-plugins-core \
    && dnf config-manager --add-repo \
        https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/cuda-rhel8.repo \
    && dnf --assumeyes install \
        cuda-compiler-13-0-13.0.3-1 \
        cuda-cudart-devel-13-0-13.0.88-1 \
        cuda-nvml-devel-13-0-13.0.87-1 \
    && dnf clean all \
    && rm -rf /var/cache/dnf

ENV CUDA_HOME=/usr/local/cuda-13.0
ENV CUDACXX=/usr/local/cuda-13.0/bin/nvcc
