#!/usr/bin/env bash
set -euo pipefail

# Compile all MRelay Garment Core CUDA kernels to PTX for cudarc loading on NVIDIA GPUs,
# and verify byte-exact POD layout compatibility via static_assert.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${ROOT_DIR}/build"
ARCH="${CUDA_ARCH:-sm_80}"

mkdir -p "${OUT_DIR}"

if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERROR: nvcc not found. Run this script on an NVIDIA CUDA host." >&2
    exit 1
fi

for cu in "${ROOT_DIR}"/kernels/*.cu; do
    base="$(basename "${cu}" .cu)"
    echo "[nvcc] Compiling ${base}.cu -> ${OUT_DIR}/${base}.ptx (${ARCH})"
    nvcc -ptx -O3 -std=c++20 -arch="${ARCH}" -I"${ROOT_DIR}/include" "${cu}" -o "${OUT_DIR}/${base}.ptx"
done

echo "All CUDA PTX kernels compiled successfully into ${OUT_DIR}/"
