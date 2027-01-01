#!/usr/bin/env bash
# NVIDIA GPU Host Parity & Throughput Script (requires nvcc + CUDA driver >= 12.x)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/mrelay_garment_target}"

if ! command -v nvcc >/dev/null 2>&1; then
  echo "ERROR: nvcc not found on PATH. Run this script on an NVIDIA GPU host with CUDA Toolkit installed." >&2
  exit 2
fi

echo "=== 1. Compiling 5 CUDA Kernels to PTX ==="
bash "$ROOT/cuda/build_ptx.sh"

echo "=== 2. Building garment-solver with --features cuda (cudarc) ==="
(cd "$ROOT/rust" && cargo test --release -p garment-solver --features cuda -- --nocapture)

echo "=== 3. Running CPU vs CUDA Parity & Throughput Benchmark ==="
(cd "$ROOT/rust" && cargo run --release -p garment-solver --features cuda --bin bench_garment)
