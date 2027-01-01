# MRelay Garment Core (`v0.3.5`) — Verification & Benchmark Report

**Engine Version**: `0.3.5-rust2024-decoupled-agent-studio` (Isolated 7-Crate Rust 2024 Engine + CUDA `.cu`/`cudarc` Backend + Decoupled 7-Stage MD/CLO Catalog/Document/Agent/Server Stack + Zero-CDN 2D/3D Studio Workbench)  
**Tracking Issues**: GitHub `#104` (v0.3.5 Canonical 7-Stage MD/CLO Workflow, Architecture Decoupling, Agent-First NL Drafting & Minimalist 2D/3D Studio), `#103` (v0.3.0 2026–2027 Frontier Architecture RFC), `#102` (v0.2.0 Baseline & M1–M4 Parity), `#65`  
**Scope Executed**:
- **`v0.3.0` Frontier Engine**: Parametric B-Rep Curves + Non-Destructive Cut/Sew Line + Full ASTM D6673 DXF/RUL + Symmetry Propagation + Automatic Post-Edit Seam Topology Remapping + Ruppert/Üngör Conformal CDT + AVBD / SchurVBD / PAA-VBD + StiffGIPC Cubic $I_5$ Strain Limiting + 3-Mode Contact Suite + Implicit-Adjoint Sensitivity Layer + 100% FFI↔Schema↔Python Parity.
- **`v0.3.5` Decoupled MD/CLO Workflow, Agent-First NL Drafting & Studio Workbench**: Strict one-way 5-layer DAG (`native/fabrics` ← `catalog/` ← `document/` ← `agent/` ← `server/` ← `studio/`) aligned to the 7 canonical Marvelous Designer / CLO 3D stages, shared `GarmentProject` (`.mrproj`) + `CommandBus` + SHA-256 `HistoryStack`, deterministic bilingual CN/EN NL drafting compiler + 14 semantic MCP/OpenAI/JSON-Schema tools (`ir/agent_tools_v1.schema.json`), zero-dependency `ThreadingHTTPServer` bridge (`server/app.py` + `scripts/run_studio.sh`), and zero-CDN offline 3-pane 2D/3D + AI Copilot Studio (`studio/`). Strictly isolated under `mrelay_garment_core/` with zero modifications to existing `rust/` workspace or `mrelay_render_core/`.

---

## 1. Architecture & Isolation Summary

| Layer | Location | Role | Key Verified Capabilities (`v0.3.0` + `v0.3.5`) |
|---|---|---|---|
| **Isolated Rust 2024 Core (7 Crates)** | `mrelay_garment_core/rust/` | Deterministic multi-threaded compute & CAD engine (`garment-ir`, `garment-pattern`, `garment-mesh`, `garment-seam`, `garment-arrange`, `garment-solver`, `garment-ffi`) | **Shared IR & CUDA POD (`garment-ir`)**: Parametric B-Rep (`AnchorPoint2D`, `CurveSegmentKind::{Line, QuadraticBezier, CubicBezier, Arc{bulge}}`, `CurveEdge`), `NotchSpec`, `SymmetryLinkSpec`, `GradingTableSpec`, non-destructive `seam_allowance_default_mm` + `cut_loop`, `EdgeTargetKind::{BoundaryEdge, InternalLine}`, `TopologyRemapReport`, `SolverConfigV3`, `AdjointSensitivityReport`, `SolverParadigmPod` (`64 B`), `AdjointGradPod` (`32 B`).<br>**MD/CLO-Grade 2D Pattern B-Rep & CAD I/O (`garment-pattern`)**: Parametric B-Rep promotion & tessellation, non-destructive `cut_loop` (Sew Line `outer_loop` invariant), self-intersection-clipped variable offsetting, `propagate_symmetry_edit`, rigid-body rolling `walk_pattern_along_edge`, topology-preserving `cut_panel_by_line[_with_remap]`, `cut_panel_by_polyline[_with_remap]`, `merge_panels_along_edge[_with_remap]`, `unfold_panel_along_edge[_with_remap]`, index-safe `add_edge_dart[_with_remap]`, `rotate_dart[_with_remap]`, boundary-splitting `slash_and_spread[_with_remap]`, `trace_internal_shape`, `convert_internal_line_to_hole`, `add_notch`, `grade_panel_pointwise`; full AAMA/ASTM D6673 DXF (`BLOCKS`/`INSERT`, `ARC`/bulge `42`, `SPLINE`→Bézier, Layer `1` Cut vs. Layer `14` Sew, Layer `4` Notches, Layer `7` Grain, Layer `8` Internal, Layer `11` Holes) + ASTM D6673 `.rul` grading export/import.<br>**Ruppert/Üngör Conformal CDT & Quad Mesh (`garment-mesh`)**: Direct B-Rep adaptive sampling, PSLG intersection resolution, diametral encroachment splitting, Shewchuk concentric-shell acute corner guard (`<35°`), 5-pass quality-guided interior smoothing, `internal_line_vertices` tracking, `MeshQualityReport` (`inspect_mesh_quality`), grain-aligned `QuadAligned` remeshing.<br>**Seam Compiler & Topology Remap (`garment-seam`)**: `EdgeTargetKind::InternalLine` sewing (e.g. patch pockets directly onto bodice panels), automatic `remap_topology_after_edit` (`SeamRemapStats`), paired-notch anchor syncing (`sync_seam_anchors_from_notches`), Welsh-Powell conflict-free coloring.<br>**2026–2027 Physics Solver (`garment-solver`)**: Dual-mode ABI (`XpbdLegacy` default for 100% legacy regression parity; `AvbdSchurPaa` activated via `set_config_v3`): graph-colored Augmented Vertex Block Descent (AVBD) + Ostrowski-safe local Schur relaxation (`SchurVBD`) + Chebyshev sweeps + energy-safeguarded `PAA-VBD` + StiffGIPC $C^2$ cubic $I_5$ strain limiting + 3-mode contact suite (`BarrierFilteredThickness`, `BarrierFreeCcd` + lagged IPC Coulomb friction, `LongRangeSmoothDiff`) + implicit-adjoint PCG sensitivity solver (`compute_adjoint_sensitivities`).<br>**Zero-Copy C ABI (`garment-ffi`)**: `46` C ABI exports (`17` backward-compatible `mrelay_*` + `29` v0.3.0 `garment_*`), `compile_seams_with_specs` internal-line sewing, structural edit `remap_report` emission (`libgarment_ffi.so`, `4,126,184` bytes). |
| **CUDA GPU Kernels (`cudarc`)** | `mrelay_garment_core/cuda/` | Byte-aligned POD header + 7 `.cu` kernels + PTX build script | `garment_pod.cuh` (`static_assert` verified against Rust `#[repr(C)]`, all 9 v0.2.0 POD structs byte-exact + `SolverParadigmPod` `64 B` + `AdjointGradPod` `32 B`), `stvk_orthotropic.cu`, `bend_buckling.cu`, `seam_attach_drape.cu`, `lbvh_morton.cu`, `contact_layershock.cu`, **`avbd_schur_i5.cu`**, **`contact_barrier_ccd.cu`**, `build_ptx.sh`, `scripts/run_cuda_parity_and_bench.sh`. |
| **IR Schemas & Presets** | `mrelay_garment_core/ir/`, `presets/` | Strict JSON Schema Draft 2020-12 contracts & reference benchmarks | `garment_spec_v2.schema.json`, `harness_actions_v1.schema.json` (`8` bounded top-level actions, `43/43` `edit_panel` ops, `62/62` enumerated action modes, `0` unwired ops), **`agent_tools_v1.schema.json`** (`14` stage-aligned semantic Agent/MCP tools), `fabrics_v2.json` (10 calibrated presets). |
| **Decoupled Python Control Plane (`L1`–`L4`)** | `mrelay_garment_core/python/mrelay_garment/` | Strict one-way DAG (`0` circular imports) separating FFI, catalog, document/command bus, NL agent, and HTTP studio bridge | **L1 (`native.py`, `fabrics.py`)**: Zero-copy C ABI + 10 calibrated fabrics.<br>**L2 (`catalog/`, `document/`)**: CN/ISO sizing (`155/80A`–`185/100A`, `XS`–`XL`), 4 drafting profiles, 6 ready-to-drape outfit templates, `GarmentProject` (`.mrproj`), deterministic SHA-256 `HistoryStack`, and unified `CommandBus` (`16` MD/CLO commands + `43` Rust CAD ops); `blocks.py` retained as 100% backward-compatible re-export facade.<br>**L3 (`agent/`)**: Deterministic bilingual CN/EN `parse_nl_prompt()` (with pluggable `llm_parser` hook), geometry-aware `compile_intent()`, 14 semantic tools (`json_schema`/`openai`/`mcp`), and `GarmentCopilot` with fit coaching and atomic turn rollback.<br>**L4 (`server/`)**: Zero-dependency `ThreadingHTTPServer` REST bridge (`10` API endpoints + path-traversal-hardened static serving) + `scripts/run_studio.sh`. |
| **Zero-CDN 2D/3D Studio (`L5`)** | `mrelay_garment_core/studio/` | Minimalist 3-pane offline CAD + 3D Fit + AI Copilot workbench (`6` files, `182,032` B, `0` external CDN URLs) | Top 7-Stage MD/CLO workflow stepper (`1 人台尺码` → `7 推码导出`), high-DPI 2D B-Rep canvas (Sew/Cut/Internal/Hole/Notch/Grainline/Color-Matched Seams + 6 drafting tools), native Canvas 3D shaded drape viewer (orbit/pan/zoom, fabric swatch shading, vertex strain heatmap, live health pills), bilingual AI Copilot drawer with quick-start chips and SHA-256 rollback timeline. |

---

## 2. Parent Full-Workspace CI Gate Results (`v0.3.5`, Executed & Verified in Sandbox)

### Tier 1–4: C++20 ABI, CUDA Syntax, Rust Clippy & Tests, DAG Audit, Full Python + Studio E2E Suite

| Check | Command / Target | Result |
|---|---|---|
| **Tier 1.0a (C++20 POD ABI)** | `g++ -std=c++20 -x c++ -fsyntax-only cuda/include/garment_pod.cuh` | **PASS** (all 11 `static_assert` size/offset checks verified) |
| **Tier 1.0b (Shell Scripts)** | `bash -n cuda/build_ptx.sh` & `bash -n scripts/run_studio.sh` & `test -x scripts/run_studio.sh` | **PASS** |
| **Tier 1.0c (CUDA `.cu` Syntax)** | `g++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror` across `cuda/kernels/*.cu` | **PASS** (`7 / 7` `.cu` kernels syntax-checked) |
| **Tier 1.1 (Rust Lint)** | `cargo clippy --workspace --all-targets -- -D warnings` | **PASS (`0` warnings)** across all 7 crates |
| **Tier 1.2 (Rust Tests)** | `cargo test --workspace` | **PASS (`53 / 53`)** across all 7 crates (`garment-arrange` 1, `garment-ffi` 4, `garment-ir` 1, `garment-mesh` 8, `garment-pattern` 20, `garment-seam` 5, `garment-solver` 14; solver suite `28.67 s`) |
| **Tier 1.3 (Release Artifact)** | `cargo build --release -p garment-ffi` | **PASS** (`mrelay_garment_core/rust/build/libgarment_ffi.so`, `4,126,184` bytes, `46` C ABI exports) |
| **Tier 2 (Cross-Layer AST DAG Audit)** | AST import graph audit across `L1` (`native.py`/`fabrics.py`) → `L2` (`catalog/` → `document/`) → `L3` (`agent/`) → `L4` (`server/`) | **PASS (`0` violations)** |
| **Tier 3 & 4 (Full Python + Studio Suite)** | `PYTHONPATH=python /venv/bin/pytest -v python/tests` (Python 3.12.16, pytest 9.2.0) | **PASS (`58 / 58`, `0` skipped)** in `79.97 s` (`21` legacy/v0.3.0 + `13` catalog/document + `16` agent NL drafting + `8` studio server/UI) |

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

### 3.3 FFI↔Schema↔Python End-to-End Parity (`garment-ffi` `4/4` + `pytest` `21/21` Legacy/v0.3.0)

- **C ABI Exports**: `46 / 46` (`17` legacy `mrelay_*` + `29` v0.3.0 `garment_*`).
- **Schema / Harness Parity**: `8 / 8` bounded top-level actions, `43 / 43` `edit_panel` operations, `62 / 62` enumerated action modes, `0` unwired operations.
- **v0.3.0 End-to-End Python Tests (`test_v030_frontier_pipeline.py`)**: All `5 / 5` pass.
- **Legacy Backward Compatibility**: All `16 / 16` v0.2.0 tests (`test_blocks_and_benchmarks.py`, `test_ffi_and_fabrics.py`, `test_harness_v1.py`, `test_md_cad_zero_copy_and_p2.py`, including `school.json` and `maid.json`) pass unchanged via the backward-compatible `blocks.py` facade.

---

## 4. Quantitative v0.3.5 Decoupled Workflow, Agent NL Drafting & Studio Verification

### 4.1 Test Suite Breakdown (`37` New v0.3.5 Tests, All Passing)

| Suite | Tests | Verified Scope |
|:---|---:|:---|
| `python/tests/test_catalog_and_document.py` | `13 / 13` | One-way DAG import isolation + `blocks.py` facade parity; CN/ISO size resolution (`155/80A`–`185/100A`, `XS`–`XL`); all `6` outfit templates draping cleanly via Rust FFI (`0` layer inversions, `0` contact overflows); `adjust_fit`, non-destructive Cut vs. Sew `set_seam_allowance`, `walk_edges`, `add_component` (`patch_pocket` internal-line sewing, `collar`, `sleeve`, `dart`, `pleats`), bit-exact SHA-256 `undo`/`redo`/`rollback`, `.mrproj` roundtrip, and `dxf`/`rul`/`obj` export+import roundtrip. |
| `python/tests/test_agent_nl_drafting.py` | `16 / 16` | Exact parity with `10` Rust fabric presets, `6` outfit templates, `4` drafting profiles, and `43` Rust ops; pluggable `llm_parser` hook; `9` realistic bilingual CN/EN prompts executed end-to-end against Rust FFI (jacket, shirt, pleated skirt, collar+edge walk, trousers, A-line dress slash-and-spread, princess-seam cut-and-sew, layered jacket+shirt, undo/redo + atomic `undo_last_turn`); all `14` semantic tools validated across `json_schema`/`openai`/`mcp` against `ir/agent_tools_v1.schema.json` and dispatched live; Layer L3 AST DAG isolation. |
| `python/tests/test_studio_server_and_ui.py` | `8 / 8` | Ephemeral-port live HTTP integration across `/api/health`, `/api/catalog`, `/api/project`, `/api/command`, `/api/copilot` (real `GarmentCopilot` + stub), `/api/undo`, `/api/redo`, `/api/drape`, `/api/import`, `/api/export/<fmt>` (`dxf`/`rul`/`obj`/`mrproj`/`spec_json`); raw/percent-encoded path-traversal rejection (`403 Forbidden`); live serving of all `6` zero-CDN `studio/` UI assets with exact MIME types. |

### 4.2 Live Studio HTTP + Chinese Natural-Language Copilot End-to-End Smoke Verification

- **Prompt Executed Live (`POST /api/copilot`, `auto_drape=true`)**: `"给我做一件 165/84A 女式修身西装，腰收紧 2cm，左胸加一个 11x13cm 贴袋，缝份 10mm，换羊毛呢面料并做 3D 试衣"`
- **Compiled & Executed MD/CLO Pipeline (`7` Steps across Stages `1, 2, 3, 5`)**: `set_avatar` (`womens_bunka`, `165/84A`) → `create_garment` (`tailored_jacket`) → `adjust_fit` (`2` panels) → `add_component` (`patch_pocket`, internal-line sewn) → `set_seam_allowance` (`8` panels) → `assign_fabric` (`wool_melton`) → `simulate_drape` (`avbd_schur_paa`, `8` frames).
- **Live Physics & Export Outputs**: `8` panels, `11` seams, `V = 795` vertices, `max_penetration_mm = 0.0000 mm`, `max_seam_gap_mm = 0.0000 mm`, `layer_inversions = 0`, `self_intersections = 0`, `contact_overflow_count = 0`, `solve_time_ms = 223.43 ms` (`cpu_rayon`), live exports verified (`GET /api/export/dxf` = `6,753` B, `GET /api/export/mrproj` = `951,877` B).
- **Offline Studio Bundle Check**: All `6` assets (`studio/index.html`, `studio/css/studio.css`, `studio/js/{api,canvas2d,viewport3d,copilot}.js`) served with `182,032` bytes total and **`0` external `http://`/`https://` CDN links**.

---

## 5. Hardware Caveat & GPU Parity Execution

The cloud sandbox environment has no physical NVIDIA GPU or `nvcc` compiler. Accordingly:
- All **7 CUDA `.cu` kernels** (`stvk_orthotropic.cu`, `bend_buckling.cu`, `seam_attach_drape.cu`, `lbvh_morton.cu`, `contact_layershock.cu`, `avbd_schur_i5.cu`, `contact_barrier_ccd.cu`), byte-aligned **`garment_pod.cuh`** (C++20 `static_assert` verified), **`cuda/build_ptx.sh`**, `cudarc` PTX host bindings in `garment-solver/src/cuda_backend.rs`, and **`scripts/run_cuda_parity_and_bench.sh`** are delivered ready for execution on an NVIDIA GPU host.
- On an NVIDIA GPU host (`sm_80` / `sm_86` / `sm_89` / `sm_90`), run:
  ```bash
  bash mrelay_garment_core/scripts/run_cuda_parity_and_bench.sh
  ```
  to compile `.ptx` modules, build with `--features cuda`, and run CPU↔CUDA parity and GPU speedup benchmarks.

## 6. Reproducible CI & Studio Launch Commands

```bash
# Run full CPU CI gate (Rust clippy + 53/53 Rust tests + 58/58 Python & Studio tests)
bash mrelay_garment_core/scripts/run_ci_rust_cpu.sh

# Launch the offline 2D/3D + AI Copilot Garment Studio Workbench
bash mrelay_garment_core/scripts/run_studio.sh --host 127.0.0.1 --port 8765
```

