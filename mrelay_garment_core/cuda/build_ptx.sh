#!/usr/bin/env bash
set -euo pipefail

# Compile all MRelay Garment Core CUDA kernels (v0.2.0 XPBD + v0.3.0 AVBD/SchurVBD/I5
# and Barrier/CCD Contact) to PTX for cudarc loading on NVIDIA GPUs, and verify byte-exact
# POD layout compatibility via static_assert in cuda/include/garment_pod.cuh.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${ROOT_DIR}/build"
ARCH="${CUDA_ARCH:-sm_80}"

mkdir -p "${OUT_DIR}"

REQUIRED_V3_KERNELS=(
    "${ROOT_DIR}/kernels/avbd_schur_i5.cu"
    "${ROOT_DIR}/kernels/contact_barrier_ccd.cu"
)
for req in "${REQUIRED_V3_KERNELS[@]}"; do
    if [[ ! -f "${req}" ]]; then
        echo "ERROR: Missing required v0.3.0 CUDA kernel: ${req}" >&2
        exit 1
    fi
done

if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERROR: nvcc not found. Run this script on an NVIDIA CUDA host." >&2
    exit 1
fi

for cu in "${ROOT_DIR}"/kernels/*.cu; do
    base="$(basename "${cu}" .cu)"
    echo "[nvcc] Compiling ${base}.cu -> ${OUT_DIR}/${base}.ptx (${ARCH})"
    nvcc -ptx -O3 -std=c++20 -arch="${ARCH}" -I"${ROOT_DIR}/include" "${cu}" -o "${OUT_DIR}/${base}.ptx"
done

echo "All CUDA PTX kernels (including avbd_schur_i5.ptx and contact_barrier_ccd.ptx) compiled successfully into ${OUT_DIR}/"
