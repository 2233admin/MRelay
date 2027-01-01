# MRelay Garment Core (`v0.4.0`) — Verification & Benchmark Report

**Engine Version**: `0.4.0-rust2024-md-cad-md-core-avbd-schur-paa` (Isolated 7-Crate Rust 2024 Engine + CUDA `.cu`/`cudarc` Backend + Raw 2D Pattern Ingestion & Healing + Image-to-Pattern Reconstruction + Full Marvelous Designer Official Core Mechanics Parity + OpenUSD/Thick-OBJ Export + Zero-CDN 2D/3D Studio Workbench)  
**Tracking Issues**: GitHub `#105` (v0.4.0 Deep Raw 2D Pattern Ingestion, Image-to-Pattern Reconstruction & MD Official Core Mechanics Parity), `#104` (v0.3.5 Canonical 7-Stage MD/CLO Workflow, Decoupling, Agent NL Drafting & Studio), `#103` (v0.3.0 2026–2027 Frontier Architecture RFC), `#102` (v0.2.0 Baseline & M1–M4 Parity), `#65`  
**Scope Executed**:
- **`v0.3.0` Frontier Engine**: Parametric B-Rep Curves + Non-Destructive Cut/Sew Line + Full ASTM D6673 DXF/RUL + Symmetry Propagation + Automatic Post-Edit Seam Topology Remapping + Ruppert/Üngör Conformal CDT + AVBD / SchurVBD / PAA-VBD + StiffGIPC Cubic $I_5$ Strain Limiting + 3-Mode Contact Suite + Implicit-Adjoint Sensitivity Layer + 100% FFI↔Schema↔Python Parity.
- **`v0.3.5` Decoupled MD/CLO Workflow, Agent-First NL Drafting & Studio Workbench**: Strict one-way 5-layer DAG aligned to the 7 canonical Marvelous Designer / CLO 3D stages, shared `GarmentProject` (`.mrproj`) + `CommandBus` + SHA-256 `HistoryStack`, bilingual CN/EN NL drafting compiler + 14 base semantic tools, zero-dependency `ThreadingHTTPServer` bridge (`server/app.py`), and zero-CDN offline 3-pane Studio (`studio/`).
- **`v0.4.0` Deep Raw 2D Pattern Ingestion, Image-to-Pattern Reconstruction & Official MD Core Parity**:
  1. **Pillar 1 — Deep Raw 2D Pattern Ingestion & Auto-Healing (`rust/` + Layer L2 `ingest/`)**: Messy non-AAMA DXF (auto-unit inference, loose polyline gap closing, Cut/Sew separation, bowtie self-intersection clipping, internal line attachment), SVG vector patterns (`10×10 cm` calibration square + dashed internal darts), GarmentCode / SewFactory JSON (preserving quadratic Bézier curves & native stitches), 2D paper-pattern raster photos (`PNG`/`JPG` with `10×10 cm` calibration square pixel-to-mm scaling and contour vectorization), plus `Auto Sewing` and MD-style `> 25.4 mm` (`> 1 inch`) seam-length mismatch warnings.
  2. **Pillar 2 — Deep Dual-Mode Image-to-Pattern Agent Reconstruction (`agent/image_to_pattern.py`)**: Automatic `mode="auto"` routing between 2D pattern sheet photos (delegated to Layer L2 raster calibration/ingestion) and garment reference photographs/flats (border-sampled foreground segmentation, vertical width profile $w(y)$, crotch-split / sleeve-span / neckline-concavity / front-opening feature extraction, pluggable Vision LLM `vision_analyzer` hook, CN/EN prompt fusion, `128×128` 2D-projection Silhouette IoU refinement loop, and live Rust 3D drape QA), plus expansion from `14` to **`20` semantic Agent tools** (`ir/agent_tools_v1.schema.json`) and bilingual MD NL instructions.
  3. **Pillar 3 — Deep Official MD Core Mechanics Parity & 3D Production Exports (`rust/` + `document/` + `server/` + `studio/`)**: Real physics/CAD implementations across both `XpbdLegacy` and `AvbdSchurPaa` for `Freeze`/`Unfreeze`, `Strengthen`/`Unstrengthen`, `Solidify`, `Press` (`Turned` `180°` seam), `Deactivate` (Pattern & Sewing / Pattern Only), `Pin`/`Pin Group`, `Tack`/`Tack on Avatar`, interactive `Zipper` (`open_ratio ∈ [0.0, 1.0]`), `InternalLineSpec` fold angle & strength (stage-2 gated & branch-cut regularized), `Shrinkage Warp/Weft`, radial `SteamZone`, `Seam Tape`, `Topstitch`, `Puckering`, `Layer Clone (Under/Over)`, custom `.obj` avatar collision + 7-BV fitting, bit-exact deterministic CDT & multi-layer separation (`BTreeMap` canonical ordering), metric-preserving 0–1 UV packing + SVG atlas, watertight Thick OBJ extrusion (`0` open edges), zero-dependency ASCII OpenUSD 1.0 (`.usda`) with `primvars:st` & strain `primvars:displayColor`, `.mrproj v1.1` roundtrip (`v1.0` compatible), `15` new `CommandBus` commands, `4` new REST endpoints + `3` new export formats, and zero-CDN offline Studio upgrades.

---

## 1. Architecture & Isolation Summary

| Layer | Location | Role | Key Verified Capabilities (`v0.3.0` + `v0.3.5` + `v0.4.0`) |
|---|---|---|---|
| **Isolated Rust 2024 Core (7 Crates)** | `mrelay_garment_core/rust/` | Deterministic multi-threaded compute & CAD engine (`garment-ir`, `garment-pattern`, `garment-mesh`, `garment-seam`, `garment-arrange`, `garment-solver`, `garment-ffi`) | **Shared IR & MD Core (`garment-ir`)**: Parametric B-Rep + `md_core.rs` (`PinSpec`, `TackSpec`, `ZipperSpec`, `SeamTapeSpec`, `TopstitchSpec`, `PuckeringSpec`, `SteamZoneSpec`, `RawHealReport`, `SewingLengthAlert`, `UvPackResult`, `SeamLineType::Turned`, `PanelSimState`, `CustomAvatarObj`).<br>**Pattern B-Rep, Healing & Exports (`garment-pattern`)**: Full AAMA/ASTM D6673 DXF/RUL + `heal_and_export.rs` (dirty DXF auto-unit healing, bowtie clipping, Cut/Sew separation, `layer_clone_panel`, `pack_panel_uvs`, watertight `export_thick_obj`, `topstitch_polylines`).<br>**Conformal CDT (`garment-mesh`)**: Deterministic `BTreeMap`-ordered Ruppert/Üngör CDT + Shewchuk acute corner guard + `QuadAligned` remeshing (`0` slivers).<br>**Seam Compiler & Auto-Sew (`garment-seam`)**: Internal-line sewing, post-edit topology remap, paired-notch sync, `auto_sew.rs` (`auto_infer_seams`, `check_sewing_lengths` flagging `> 25.4 mm`).<br>**Arrangement (`garment-arrange`)**: Deterministic 7-BV wrapping, `LayerClone` ordering, and custom `.obj` avatar parsing + BV fitting.<br>**2026–2027 Physics Solver (`garment-solver`)**: Dual-mode `XpbdLegacy` & `AvbdSchurPaa` with full MD core constraints (`Freeze`, `Deactivate`, `Strengthen`, `Solidify`, `Press`/`Turned`, `Pin`, `Tack`, `Zipper`, stage-2 gated `InternalLineSpec` folds, `Shrinkage`, radial `SteamZone`, `SeamTape`, custom `.obj` avatar collision) and bit-exact determinism across repeated runs.<br>**Zero-Copy C ABI (`garment-ffi`)**: **`53` C ABI exports** (`libgarment_ffi.so`, `4,685,048` bytes, `0.4.0-rust2024-md-cad-md-core-avbd-schur-paa`). |
| **CUDA GPU Kernels (`cudarc`)** | `mrelay_garment_core/cuda/` | Byte-aligned POD header + 7 `.cu` kernels + PTX build script | `garment_pod.cuh` (C++20 `static_assert` verified against Rust `#[repr(C)]`), `stvk_orthotropic.cu`, `bend_buckling.cu`, `seam_attach_drape.cu`, `lbvh_morton.cu`, `contact_layershock.cu`, `avbd_schur_i5.cu`, `contact_barrier_ccd.cu`, `build_ptx.sh`, `scripts/run_cuda_parity_and_bench.sh`. |
| **IR Schemas & Presets** | `mrelay_garment_core/ir/`, `presets/` | Strict JSON Schema Draft 2020-12 contracts & reference benchmarks | `garment_spec_v2.schema.json` (extended with MD core fields), `harness_actions_v1.schema.json` (`8` bounded actions, `43/43` `edit_panel` ops, `62/62` action modes), **`agent_tools_v1.schema.json`** (**`20` stage-aligned semantic Agent/MCP tools**), `fabrics_v2.json` (`10` calibrated presets). |
| **Decoupled Python Control Plane (`L1`–`L4`)** | `mrelay_garment_core/python/mrelay_garment/` | Strict one-way DAG (`0` circular imports): `native/fabrics (L1)` ← `catalog/ (L2)` ← `ingest/ (L2)` ← `document/ (L2)` ← `agent/ (L3)` ← `server/ (L4)` ← `studio/ (L5)` | **L1 (`native.py`, `fabrics.py`)**: Zero-copy C ABI + 7 new v0.4.0 native wrappers + 10 calibrated fabrics.<br>**L2 (`catalog/`, `ingest/`, `document/`)**: CN/ISO sizing, 4 profiles, 6 templates; `ingest/` (`dxf_cleaner`, `svg_parser`, `garmentcode_parser`, `raster_pattern`, `auto_sew`); `document/` (`.mrproj v1.1`, `export_3d.py` for OpenUSD `.usda` / Thick OBJ / UV SVG, `31` total `CommandBus` commands with full Undo/Redo).<br>**L3 (`agent/`)**: `image_to_pattern.py` (dual-mode CV + Vision LLM hook + Silhouette IoU refinement), bilingual CN/EN MD NL parser & intent compiler, `20` semantic tools (`json_schema`/`openai`/`mcp`), `GarmentCopilot.run_image_to_pattern(...)`.<br>**L4 (`server/`)**: Zero-dependency `ThreadingHTTPServer` REST bridge (`v0.4.0`, `14` API endpoints + `8` export formats including `usda`, `obj_thick`, `uv_svg`). |
| **Zero-CDN 2D/3D Studio (`L5`)** | `mrelay_garment_core/studio/` | Minimalist 3-pane offline CAD + 3D Fit + AI Copilot workbench (`6` files, `225,969` B, `0` external CDN URLs) | 7-Stage MD/CLO stepper, 7th 2D tool `md_core` (`Freeze`/`Strengthen`/`Solidify`/`Press`/`Deactivate`/`Shrinkage`/`Thickness`/`Layer Clone`/`Auto-Sew`/`Zipper`/`Topstitch`/`Pin`/`Steam`), live `> 25.4 mm` red seam-length mismatch overlays, 3D frozen/strengthened/deactivated shading, raw pattern & custom `.obj` avatar upload, UV atlas preview modal, OpenUSD/Thick-OBJ exports, and Copilot image attachment bar. |

---

## 2. Parent Full-Workspace CI Gate Results (`v0.4.0`, Executed & Verified in Sandbox)

| Check | Command / Target | Result |
|---|---|---|
| **Tier 1.0a (C++20 POD ABI)** | `g++ -std=c++20 -x c++ -fsyntax-only cuda/include/garment_pod.cuh` | **PASS** (all `static_assert` size/offset checks verified) |
| **Tier 1.0b (Shell Scripts)** | `bash -n cuda/build_ptx.sh` & `bash -n scripts/run_studio.sh` | **PASS** (`7` CUDA `.cu` kernels present) |
| **Tier 1.1 (Rust Lint)** | `cargo clippy --workspace --all-targets -- -D warnings` | **PASS (`0` warnings)** across all 7 crates |
| **Tier 1.2 (Rust Tests)** | `cargo test --workspace` | **PASS (`66 / 66`, `0` failed, `0` ignored)** (`garment-arrange` 2, `garment-ffi` 5, `garment-ir` 1, `garment-mesh` 8, `garment-pattern` 26, `garment-seam` 7, `garment-solver` 17; solver suite `55.76 s`) |
| **Tier 1.3 (Release Artifact)** | `cargo build --release -p garment-ffi` | **PASS** (`mrelay_garment_core/rust/build/libgarment_ffi.so`, `4,685,048` bytes, **`53` C ABI exports**, `0.4.0-rust2024-md-cad-md-core-avbd-schur-paa`) |
| **Tier 2 (Cross-Layer AST DAG Audit)** | AST import graph audit across `L1` (`native.py`/`fabrics.py`) → `L2` (`catalog/` → `ingest/` → `document/`) → `L3` (`agent/`) → `L4` (`server/`) | **PASS (`0` violations)** |
| **Tier 3 & 4 (Full Python + Studio Suite)** | `PYTHONPATH=python /venv/bin/pytest -v python/tests` (Python 3.12.16, pytest 9.2.0) | **PASS (`96 / 96`, `0` failed, `0` skipped)** in `128.14 s` (`58` legacy/v0.3.0/v0.3.5 + `38` new v0.4.0 tests) |
| **Tier 5 (Offline Studio Asset Audit)** | Static bundle & external URL audit across `mrelay_garment_core/studio/` | **PASS (`6` files, `225,969` bytes, `0` external CDN URLs)** |

---

## 3. Quantitative v0.4.0 Verification Metrics

### 3.1 Full Python Test Suite Breakdown (`96 / 96` Passed, `0` Skipped)

| Suite | Version | Tests | Verified Scope |
|:---|:---|---:|:---|
| `test_ffi_and_fabrics.py` | v0.2.0 | `4 / 4` | C ABI version, zero-copy finite checks, 10 calibrated fabrics, explicit error paths |
| `test_blocks_and_benchmarks.py` | v0.2.0 | `6 / 6` | 4 drafting profiles, grading/ZOZO adapter, tailored jacket+shirt, trousers, `school.json` & `maid.json` legacy compat |
| `test_harness_v1.py` | v0.2.0 | `2 / 2` | Bounded action schema rejection, bit-exact rollback, SoM, token ablation |
| `test_md_cad_zero_copy_and_p2.py` | v0.2.0 | `4 / 4` | MD CAD ops, 3D pen flattening, AAMA DXF / OBJ UV roundtrip, stateful zero-copy solver, trims & cavity pressure |
| `test_v030_frontier_pipeline.py` | v0.3.0 | `5 / 5` | 1:1 schema↔env↔FFI parity (`43/43` ops, `62/62` modes), post-edit multi-seam auto-remap, internal-line pocket sewing, symmetry/walk/hole/grading DXF+RUL, implicit-adjoint sensitivity |
| `test_catalog_and_document.py` | v0.3.5 | `13 / 13` | Strict DAG isolation, CN/ISO sizes, all `6` outfit templates (including bit-exact deterministic `pleated_skirt` and `jacket_and_shirt` with `0.0000 mm` seam gap and `0` layer inversions), fit/SA/walk/component edits, SHA-256 undo/redo, `.mrproj` & DXF/RUL/OBJ roundtrips |
| `test_agent_nl_drafting.py` | v0.3.5 | `16 / 16` | 10-fabric parity, pluggable LLM parser, `9` CN/EN end-to-end NL drafting workflows, legacy 14-tool schema & dispatch compat, quick prompts, Layer L3 DAG audit |
| `test_studio_server_and_ui.py` | v0.3.5 | `8 / 8` | All legacy REST endpoints, error responses, path-traversal `403`, static MIME asset serving |
| `test_raw_pattern_ingest.py` | **v0.4.0** | `6 / 6` | Dirty non-AAMA DXF (auto-inch scaling, gap closing, Cut/Sew separation, internal lines), SVG (`10×10 cm` calibration square, `0.0000%` error, dashed darts), GarmentCode JSON (`quadratic_bezier` curves & native stitches), 2D raster photo PNG (`10×10 cm` calibration, `1.9999 px/mm`, concavity preservation), `Auto Sewing` + `> 25.4 mm` alert, Layer L2 DAG purity |
| `test_v040_studio_md_and_exports.py` | **v0.4.0** | `6 / 6` | All `15` v0.4.0 `CommandBus` commands + Undo/Redo, live `> 25.4 mm` 2D scene alerts, 0–1 UV packing + SVG atlas, strictly watertight `0`-open-edge Thick OBJ, thin & thick OpenUSD `.usda`, `.mrproj v1.1` bit-exact roundtrip & `v1.0` compat + custom `.obj` avatar drape, all v0.4.0 REST endpoints, Studio zero-CDN & DOM alignment |
| `test_image_to_pattern_and_md_tools.py` | **v0.4.0** | `26 / 26` | Dual-mode `ImageToPatternEngine` (A-line skirt, long-sleeve top, trousers with crotch split, Vision LLM hook + CN zipper prompt fusion, `mode="auto"` 2D pattern sheet routing), `20`-tool Draft 2020-12 schema & dispatch, `17` bilingual CN/EN MD NL commands, live `POST /api/image-to-pattern` HTTP `200`, Layer L3 DAG purity |

### 3.2 Live v0.4.0 HTTP Studio End-to-End Smoke Verification (Parent-Verified)

- **`GET /api/health`**: HTTP `200`, `version = "0.4.0"`, `ffi_version = "0.4.0-rust2024-md-cad-md-core-avbd-schur-paa"`, `copilot_available = true`, `studio_available = true`.
- **`POST /api/image-to-pattern`** (synthetic flared A-line skirt PNG + Chinese prompt `"A字半身裙，前中加拉链并拉开40%"`, `mode = "auto"`, `refine_silhouette = true`, `auto_drape = true`):
  - HTTP `200`, `ok = true`, `detected_mode = "garment_photo"`, `garment_category = "skirt"`
  - **Silhouette IoU**: `initial_iou = 0.5529` → **`refined_iou = 0.6719`** (`+0.1190` improvement)
  - **Topology & Physics QA**: `3` panels, `2` seams, `1` interactive zipper, `max_penetration_mm = 0.0`, `max_seam_gap_mm = 0.0`, `layer_inversions = 0`, `self_intersections = 0`, `contact_overflow_count = 0`, `solve_time_ms = 611.97 ms` (`cpu_rayon`).
- **Live UV Packing & 3D Production Exports on Reconstructed Garment**:
  - `GET /api/uv-pack`: HTTP `200`, `utilization = 0.5505` across `3` panels
  - `GET /api/export/usda?thick=1&strain=1`: HTTP `200`, `275,774` bytes, verified `#usda 1.0` header
  - `GET /api/export/obj_thick`: HTTP `200`, `272,389` bytes (watertight thick shell)
  - `GET /api/export/uv_svg`: HTTP `200`, `3,021` bytes
- **`POST /api/ingest-raw`** (SVG vector pattern with `10×10 cm` calibration square + 2 panels, `auto_sew = true`): HTTP `200`, `ok = true`, `2` panels, `2` auto-sewn seams.

### 3.3 Core v0.3.0 Numerical Benchmarks (Retained & Verified in `cargo test --workspace`)

- **Ruppert/Üngör Conformal CDT (`garment-mesh`, `8/8`)**: Curved bodice B-Rep (`V=304, F=515`, min angle `35.43°`, `0` slivers `<10°`/`<20°`, Euler `1`); `QuadAligned` 45° bias cut (`V=299, Q=155`, min angle `27.51°`, `0` slivers); acute collar tip guard (`18.92°`, `0` slivers).
- **2026–2027 Solver & Adjoint (`garment-solver`, `17/17`)**: `AvbdSchurPaa` achieves `26.858×` lower static residual than Plain VBD on stiff woven cloth (`7500 N/m`); all 3 contact modes (`BarrierFilteredThickness`, `BarrierFreeCcd`, `LongRangeSmoothDiff`) achieve `0.0000 mm` max penetration; implicit-adjoint gradients match central finite differences within `0.00%–0.37%`; deterministic bit-exact repeatability across repeated multi-layer drapes (`pleated_skirt` and `jacket_and_shirt` both `0.0000 mm` seam gap, `0.0000 mm` penetration, `0` layer inversions).

---

## 4. Hardware Caveat & GPU Parity Execution

The cloud sandbox environment has no physical NVIDIA GPU or `nvcc` compiler. All **7 CUDA `.cu` kernels**, byte-aligned **`garment_pod.cuh`** (C++20 `static_assert` verified), **`cuda/build_ptx.sh`**, `cudarc` PTX host bindings in `garment-solver/src/cuda_backend.rs`, and **`scripts/run_cuda_parity_and_bench.sh`** are ready for execution on an NVIDIA GPU host (`sm_80` / `sm_86` / `sm_89` / `sm_90`):

```bash
bash mrelay_garment_core/scripts/run_cuda_parity_and_bench.sh
```

## 5. Reproducible CI & Studio Launch Commands

```bash
# Run full CPU CI gate (Rust clippy + 66/66 Rust tests + 96/96 Python & Studio tests)
bash mrelay_garment_core/scripts/run_ci_rust_cpu.sh

# Launch the offline 2D/3D + AI Copilot Garment Studio Workbench
bash mrelay_garment_core/scripts/run_studio.sh --host 127.0.0.1 --port 8765
```
