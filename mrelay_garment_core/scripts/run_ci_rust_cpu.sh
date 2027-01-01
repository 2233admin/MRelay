#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/mrelay_garment_target}"
export PYTHONPATH="$ROOT/python:${PYTHONPATH:-}"

echo "=== [Tier 1.0] Host g++ C++20 Static Layout Assertions on cuda/include/garment_pod.cuh ==="
g++ -std=c++20 -x c++ -fsyntax-only "$ROOT/cuda/include/garment_pod.cuh"
echo "PASS: garment_pod.cuh static_assert layout verified"

echo "=== [Tier 1.1] Rust Workspace Clippy (--all-targets -D warnings) ==="
(cd "$ROOT/rust" && cargo clippy --workspace --all-targets -- -D warnings)

echo "=== [Tier 1.2] Rust Workspace Unit / Physics / Collision / FFI Tests ==="
(cd "$ROOT/rust" && cargo test --workspace -- --nocapture)

echo "=== [Tier 1.3] Release Build (libgarment_ffi.so + bench_garment) ==="
(cd "$ROOT/rust" && cargo build --release -p garment-ffi -p garment-solver)
mkdir -p "$ROOT/rust/build"
cp "$CARGO_TARGET_DIR/release/libgarment_ffi.so" "$ROOT/rust/build/libgarment_ffi.so"

echo "=== [Tier 2] Rust CPU Rayon Microbenchmark (1k / 4k / 10k verts) ==="
"$CARGO_TARGET_DIR/release/bench_garment"

echo "=== [Tier 3 & 4] Python Regression, Craft Benchmarks & TailorCraft-Harness Tests ==="
pytest -v "$ROOT/python/tests"
