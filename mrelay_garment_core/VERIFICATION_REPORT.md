# MRelay Garment Core (`v0.3.0`) — Verification & Benchmark Report

**Engine Version**: `0.3.0-rust2024-md-cad-avbd-schur-paa` (Isolated 7-Crate Rust 2024 Engine + CUDA `.cu`/`cudarc` Backend + Thin Python `TailorCraft-Harness v1`)  
**Tracking Issues**: GitHub `#103` (v0.3.0 2026–2027 Frontier Architecture RFC), `#102` (v0.2.0 Baseline & M1–M4 Parity), `#65`  
**Scope Executed**: Complete **v0.3.0 Frontier Cloth Engine & Commercial-Grade 2D Pattern B-Rep CAD Stack** — Parametric B-Rep Curves + Non-Destructive Cut/Sew Line + Full ASTM D6673 DXF/RUL + Symmetry Propagation + Automatic Post-Edit Seam Topology Remapping + Ruppert/Üngör Conformal CDT + AVBD / SchurVBD / PAA-VBD + StiffGIPC Cubic $I_5$ Strain Limiting + 3-Mode Contact Suite + Implicit-Adjoint Sensitivity Layer + 100% FFI↔Schema↔Python Parity. Strictly isolated under `mrelay_garment_core/` with zero modifications to existing `rust/` workspace or `mrelay_render_core/`.

---

## 1. Architecture & Isolation Summary

| Layer | Location | Role | Key v0.3.0 Capabilities Verified |
|---|---|---|---|
| **Isolated Rust 2024 Core (7 Crates)** | `mrelay_garment_core/rust/` | Deterministic multi-threaded compute & CAD engine (`garment-ir`, `garment-pattern`, `garment-mesh`, `garment-seam`, `garment-arrange`, `garment-solver`, `garment-ffi`) | **Shared IR & CUDA POD (`garment-ir`)**: Parametric B-Rep (`AnchorPoint2D`, `CurveSegmentKind::{Line, QuadraticBezier, CubicBezier, Arc{bulge}}`, `CurveEdge`), `NotchSpec`, `SymmetryLinkSpec`, `GradingTableSpec`, non-destructive `seam_allowance_default_mm` + `cut_loop`, `EdgeTargetKind::{BoundaryEdge, InternalLine}`, `TopologyRemapReport`, `SolverConfigV3`, `AdjointSensitivityReport`, `SolverParadigmPod` (`64 B`), `AdjointGradPod` (`32 B`).<br>**MD/CLO-Grade 2D Pattern B-Rep & CAD I/O (`garment-pattern`)**: Parametric B-Rep promotion & tessellation, non-destructive `cut_loop` (Sew Line `outer_loop` invariant), self-intersection-clipped variable offsetting, `propagate_symmetry_edit`, rigid-body rolling `walk_pattern_along_edge`, topology-preserving `cut_panel_by_line[_with_remap]`, `cut_panel_by_polyline[_with_remap]`, `merge_panels_along_edge[_with_remap]`, `unfold_panel_along_edge[_with_remap]`, index-safe `add_edge_dart[_with_remap]`, `rotate_dart[_with_remap]`, boundary-splitting `slash_and_spread[_with_remap]`, `trace_internal_shape`, `convert_internal_line_to_hole`, `add_notch`, `grade_panel_pointwise`; full AAMA/ASTM D6673 DXF (`BLOCKS`/`INSERT`, `ARC`/bulge `42`, `SPLINE`→Bézier, Layer `1` Cut vs. Layer `14` Sew, Layer `4` Notches, Layer `7` Grain, Layer `8` Internal, Layer `11` Holes) + ASTM D6673 `.rul` grading export/import.<br>**Ruppert/Üngör Conformal CDT & Quad Mesh (`garment-mesh`)**: Direct B-Rep adaptive sampling, PSLG intersection resolution, diametral encroachment splitting, Shewchuk concentric-shell acute corner guard (`<35°`), 5-pass quality-guided interior smoothing, `internal_line_vertices` tracking, `MeshQualityReport` (`inspect_mesh_quality`), grain-aligned `QuadAligned` remeshing.<br>**Seam Compiler & Topology Remap (`garment-seam`)**: `EdgeTargetKind::InternalLine` sewing (e.g. patch pockets directly onto bodice panels), automatic `remap_topology_after_edit` (`SeamRemapStats`), paired-notch anchor syncing (`sync_seam_anchors_from_notches`), Welsh-Powell conflict-free coloring.<br>**2026–2027 Physics Solver (`garment-solver`)**: Dual-mode ABI (`XpbdLegacy` default for 100% legacy regression parity; `AvbdSchurPaa` activated via `set_config_v3`): graph-colored Augmented Vertex Block Descent (AVBD) + Ostrowski-safe local Schur relaxation (`SchurVBD`) + Chebyshev sweeps + energy-safeguarded `PAA-VBD` + StiffGIPC $C^2$ cubic $I_5$ strain limiting + 3-mode contact suite (`BarrierFilteredThickness`, `BarrierFreeCcd` + lagged IPC Coulomb friction, `LongRangeSmoothDiff`) + implicit-adjoint PCG sensitivity solver (`compute_adjoint_sensitivities`).<br>**Zero-Copy C ABI (`garment-ffi`)**: `46` C ABI exports (`17` backward-compatible `mrelay_*` + `29` v0.3.0 `garment_*`), `compile_seams_with_specs` internal-line sewing, structural edit `remap_report` emission (`libgarment_ffi.so`, `4,126,184` bytes). |
| **CUDA GPU Kernels (`cudarc`)** | `mrelay_garment_core/cuda/` | Byte-aligned POD header + 7 `.cu` kernels + PTX build script | `garment_pod.cuh` (`static_assert` verified against Rust `#[repr(C)]`, all 9 v0.2.0 POD structs byte-exact + `SolverParadigmPod` `64 B` + `AdjointGradPod` `32 B`), `stvk_orthotropic.cu`, `bend_buckling.cu`, `seam_attach_drape.cu`, `lbvh_morton.cu`, `contact_layershock.cu`, **`avbd_schur_i5.cu`**, **`contact_barrier_ccd.cu`**, `build_ptx.sh`, `scripts/run_cuda_parity_and_bench.sh`. |
| **IR Schemas & Presets** | `mrelay_garment_core/ir/`, `presets/` | Strict JSON Schema Draft 2020-12 contracts & reference benchmarks | `garment_spec_v2.schema.json` (B-Rep, symmetry, grading, `EdgeTargetKind`, `SolverConfigV3`), `harness_actions_v1.schema.json` (`8` bounded top-level actions, `43/43` `edit_panel` ops, `62/62` enumerated action modes, `0` unwired ops), `fabrics_v2.json` (10 calibrated presets), reference benchmarks. |
| **Thin Python Control Plane** | `mrelay_garment_core/python/` | Pattern DSL, zero-copy FFI session, adapters & resumable `TailorCraft-Harness v1` (zero per-vertex physics loops) | 100% 1-to-1 Schema↔Env↔FFI parity (`add_internal_dart` migrated off Python onto Rust; auto `garment_seam_remap_after_edit` after every structural edit; path-referenced DXF/RUL export; `NativeGarmentSession` v3 solver & adjoint sensitivity bindings). |

---

## 2. Parent Full-Workspace CI Gate Results (`v0.3.0`, Executed & Verified in Sandbox)

### Tier 1: C++20 ABI, CUDA Kernel Syntax, Rust Clippy, Unit/CAD/Physics/FFI Tests & Release Build

| Check | Command / Target | Result |
|---|---|---|
| **Tier 1.0a (C++20 POD ABI)** | `g++ -std=c++20 -x c++ -fsyntax-only cuda/include/garment_pod.cuh` | **PASS** (all 11 `static_assert` size/offset checks verified) |
| **Tier 1.0b (PTX Build Script)** | `bash -n cuda/build_ptx.sh` | **PASS** |
| **Tier 1.0c (CUDA `.cu` Syntax)** | `g++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror` across `cuda/kernels/*.cu` | **PASS** (`avbd_schur_i5.cu`, `contact_barrier_ccd.cu`, and legacy kernels syntax-checked) |
| **Tier 1.1 (Rust Lint)** | `cargo clippy --workspace --all-targets -- -D warnings` | **PASS (`0` warnings)** across all 7 crates |
| **Tier 1.2 (Rust Tests)** | `cargo test --workspace` | **PASS (`53 / 53`)** across all 7 crates (`garment-arrange` 1, `garment-ffi` 4, `garment-ir` 1, `garment-mesh` 8, `garment-pattern` 20, `garment-seam` 5, `garment-solver` 14; solver suite `32.23 s`) |
| **Tier 1.3 (Release Artifact)** | `cargo build --release -p garment-ffi` | **PASS** (`mrelay_garment_core/rust/build/libgarment_ffi.so`, `4,126,184` bytes) |
| **Tier 3 & 4 (Python Suite)** | `PYTHONPATH=python pytest -v python/tests` (Python 3.12.16, pytest 9.2.0) | **PASS (`21 / 21`)** in `56.60 s` |

---

## 3. Quantitative v0.3.0 Verification Metrics

### 3.1 Ruppert/Üngör Conformal CDT & Grain-Aligned Quad Quality (`garment-mesh`, `8/8` tests)

| Test Case | Verts ($V$) | Tris ($F$) | Quads ($Q$) | Min Angle (°) | Max Angle (°) | Slivers ($<10^\circ$ / $<20^\circ$) | Max Aspect Ratio | Euler ($V-E+F$) | Internal Lines Conformal |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| Curved Bodice B-Rep (Cubic Armhole + Quadratic Side + Arc Neck + Deep V-Dart + Princess) | 304 | 515 | — | 35.43 | 104.31 | 0 / 0 | 1.51 | 1 | `true` |
| Concave Panel + Hole + Local Refinement + Notches | 268 | 431 | — | 31.05 | — | 0 / 0 | — | 0 | `true` |
| `QuadAligned` Bias Cut (`grain_deg = 45.0°`) + Internal Line | 299 | 526 | 155 | 27.51 | — | 0 / 0 | 1.46 | 1 | `true` |
| Acute Collar Tip (`18.92°` Input Angle Guard) | 65 | 86 | — | 18.92 | — | 0 / — | — | 1 | `true` |

*Pre-baked dart geometry note*: `draft_bodice_front` ships with internal fish-eye dart crease lines meeting at `7.85°`; clearing those pre-baked internal creases prior to `cut_and_sew` yields `min_angle_deg` of `26.65°–33.91°` and `0` slivers across all post-edit panels.

### 3.2 2026–2027 Solver Physics, Contact Suite & Implicit-Adjoint Gradients (`garment-solver`, `14/14` tests)

| Verification Benchmark | Metric | Baseline / Reference | v0.3.0 (`AvbdSchurPaa` / Contact v3 / Adjoint) | Status |
|:---|:---|---:|---:|:---:|
| **Stiff Hanging Woven Panel (`7500 N/m`)** | Static Equilibrium Residual (N) | `2.825920e0` (Plain VBD) | **`1.052188e-1`** (**`26.858×` lower**, 0 NaNs) | PASS |
| **Stiff Hanging Woven Panel (`7500 N/m`)** | Total Energy (J) | `3.442968e-2` (Plain VBD) | **`2.889513e-2`** | PASS |
| **AVBD Hard Seam Weld + Cubic $I_5$ Strain Limit** | Max Seam Gap (mm) / Max Strain (%) | `8.79%` (StVK only) | **`0.0007 mm`** / **`6.93%`** (`CubicInexactI5`) | PASS |
| **Contact Mode 1 (`BarrierFilteredThickness`)** | Max Penetration (mm) / Friction Shift (m) | `mean_x(μ=0) = 0.03070` | **`0.0000 mm`** / `mean_x(μ=1.5) = 0.01658` | PASS |
| **Contact Mode 2 (`BarrierFreeCcd` + IPC Coulomb)** | Max Penetration (mm) / Friction Shift (m) | `mean_x(μ=0) = 0.01912` | **`0.0000 mm`** / `mean_x(μ=1.5) = 0.01724` | PASS |
| **Contact Mode 3 (`LongRangeSmoothDiff`)** | Max Penetration (mm) / Friction Shift (m) | `mean_x(μ=0) = 0.03125` | **`0.0000 mm`** / `mean_x(μ=1.5) = 0.01865` | PASS |
| **Implicit-Adjoint Sensitivity (PCG: 28 iters, rel. res. `8.237e-9`)** | `dL/d(stretch_warp)` (Analytic vs. Central FD) | `1.612540e-7` | **`1.618585e-7`** (**`0.37%`** rel. error) | PASS |
| **Implicit-Adjoint Sensitivity** | `dL/d(density_gsm)` (Analytic vs. Central FD) | `-3.009260e-7` | **`-3.002753e-7`** (**`0.22%`** rel. error) | PASS |
| **Implicit-Adjoint Sensitivity** | `dL/d(pattern_scale_u)` (Analytic vs. Central FD) | `-4.012448e-2` | **`-4.012451e-2`** (**`0.00%`** rel. error) | PASS |

### 3.3 FFI↔Schema↔Python End-to-End Parity (`garment-ffi` `4/4` + `pytest` `21/21`)

- **C ABI Exports**: `46 / 46` (`17` legacy `mrelay_*` + `29` v0.3.0 `garment_*`).
- **Schema / Harness Parity**: `8 / 8` bounded top-level actions, `43 / 43` `edit_panel` operations, `62 / 62` enumerated action modes, `0` unwired operations.
- **v0.3.0 End-to-End Python Tests (`test_v030_frontier_pipeline.py`)**: All 5 new end-to-end integration tests PASS (1-to-1 Schema↔Env↔FFI parity audit; post-edit multi-seam auto-remap + AVBD/SchurVBD/PAA-VBD drape; internal-line patch-pocket sewing + AVBD/SchurVBD/PAA-VBD; B-Rep symmetry propagation, rigid rolling walk pattern, trace internal shape, hole conversion, pointwise grading, and ASTM D6673 DXF/RUL roundtrip; Python-FFI implicit-adjoint sensitivity verification).
- **Legacy Backward Compatibility**: All 16 v0.2.0 tests (`test_blocks_and_benchmarks.py`, `test_ffi_and_fabrics.py`, `test_harness_v1.py`, `test_md_cad_zero_copy_and_p2.py`, including `school.json` and `maid.json`) PASS unchanged.

---

## 4. Hardware Caveat & GPU Parity Execution

The cloud sandbox environment has no physical NVIDIA GPU or `nvcc` compiler. Accordingly:
- All **7 CUDA `.cu` kernels** (`stvk_orthotropic.cu`, `bend_buckling.cu`, `seam_attach_drape.cu`, `lbvh_morton.cu`, `contact_layershock.cu`, `avbd_schur_i5.cu`, `contact_barrier_ccd.cu`), byte-aligned **`garment_pod.cuh`** (C++20 `static_assert` verified), **`cuda/build_ptx.sh`**, `cudarc` PTX host bindings in `garment-solver/src/cuda_backend.rs`, and **`scripts/run_cuda_parity_and_bench.sh`** are delivered ready for execution on an NVIDIA GPU host.
- On an NVIDIA GPU host (`sm_80` / `sm_86` / `sm_89` / `sm_90`), run:
  ```bash
  bash mrelay_garment_core/scripts/run_cuda_parity_and_bench.sh
  ```
  to compile `.ptx` modules, build with `--features cuda`, and run CPU↔CUDA parity and GPU speedup benchmarks.

## 5. Reproducible CI Command (CPU)

```bash
bash mrelay_garment_core/scripts/run_ci_rust_cpu.sh
```
