# MRelay Garment Core (`v0.3.5`) — Canonical MD/CLO 7-Stage Garment Workflow & Decoupled Product Architecture

**Purpose**: Establish an industry-standard, layer-by-layer garment creation workflow modeled on **Marvelous Designer / CLO 3D / Lectra / Gerber**, and use it as the single organizing backbone for our decoupled repository (`catalog/` → `document/` → `agent/` → `server/` → `studio/`).

---

## 1. Canonical 7-Stage Garment Workflow (MD / CLO 3D Standard)

Every workflow—whether driven by an **AI Agent via natural language**, a **human designer clicking in the 2D/3D Studio**, or a **batch Python pipeline**—maps onto the exact same 7-stage lifecycle:

```mermaid
%% caption: Figure 1: Canonical seven-stage Marvelous Designer and CLO 3D garment workflow mapped to MRelay Garment Core layers.
flowchart LR
  S1["Stage 1: Avatar & Size\n人台与尺码\n(BodyMeasurements / 160-84A / XS-XL)"]
  S2["Stage 2: 2D Block / Import\n基础纸样与导入\n(Templates / DXF+RUL / OBJ UV)"]
  S3["Stage 3: 2D Pattern Styling\n改板与款式设计\n(B-Rep, Cut&Sew, Darts, Symmetry, Pockets, SA, Walk)"]
  S4["Stage 4: Sewing & Arrange\n缝合与 3D 排片\n(M:N & Internal-Line Seams, 7-BV Wrap, Trims)"]
  S5["Stage 5: Fabric & Drape\n面料与物理试穿\n(10 Fabrics, Ruppert CDT, AVBD/SchurVBD/PAA-VBD)"]
  S6["Stage 6: Fit Inspection\n合体诊断与精修\n(Strain/Penetration Map, Wearability, 4-View SoM, Undo)"]
  S7["Stage 7: Grade & Export\n推码与生产交付\n(Pointwise Grading, ASTM DXF+RUL, OBJ, .mrproj)"]

  S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7
  S6 -. "Iterative Refinement / Undo" .-> S3
```

### Layer-by-Layer Feature Matrix (MD/CLO Workflow ↔ Rust Kernel ↔ Unified Command Bus ↔ Agent Tool ↔ Studio UI)

| Stage | Standard MD / CLO 3D User Task | Backing Rust `v0.3.0` Capability | Unified `document/` Command | High-Level Agent Tool (12 Total) | Minimalist Studio UI Surface |
|:---|:---|:---|:---|:---|:---|
| **1. Avatar & Size** | Pick avatar type (`womens_bunka`, `mens`, `knit_negative_ease`, `stylized_anime`), CN/ISO size (`160/84A`–`175/96A` / `XS`–`XL`), or custom bust/waist/hip/length | `BodyMeasurements`, `DRAFTING_PROFILES` | `SetAvatarCommand` | `1. set_avatar_measurements` | Top Bar: Size/Profile Selector & Measurement Drawer |
| **2. 2D Block / Import** | Start from garment block/outfit template (bodice, shirt, tailored jacket, trousers, pleated skirt, dress) OR import `.dxf`/`.rul`/`.obj` | `catalog.garments`, `import_aama_dxf`, `import_rul`, `extract_obj_uv` | `CreateGarmentCommand`, `ImportPatternCommand` | `2. create_garment_from_template`<br>`3. import_pattern_file` | Top Bar: 1-Click Template Gallery + DXF/OBJ Import Button |
| **3. 2D Pattern Styling** | Adjust fit/ease (收腰/放胸/改长), drag B-Rep Bézier points, `cut_and_sew` princess/yoke lines, merge, unfold, link L/R symmetry, add/rotate darts, slash & spread, add collars/sleeves/patch pockets, trace internal shape, punch holes, set Cut/Sew seam allowance, add notches, Walk Pattern | All 43 Rust `garment-pattern` ops (`brep.rs`, `ops.rs`, `curve.rs`, `library.rs`) | `AdjustFitCommand`, `EditPanelCommand`, `AddComponentCommand`, `SetSeamAllowanceCommand`, `AddNotchCommand`, `WalkEdgesCommand` | `4. adjust_garment_fit`<br>`5. edit_panel_geometry`<br>`6. add_garment_component`<br>`7. set_seam_allowance_and_notches`<br>`8. walk_and_true_edges` | Left/Center 2D B-Rep Canvas: 6 simple tool buttons (Select/Drag, Curve, Cut&Sew, Dart/Spread, SA/Notch, Walk) |
| **4. Sewing & Arrange** | Create/edit/reverse M:N or internal-line seams, auto-remap seams after edits, sync anchors from notches, arrange panels on 7-BV mannequin, add trims (buttons, piping, elastic, pleat folds) | `garment-seam` (`compile_seams_with_specs`, `remap_topology_after_edit`, `sync_seam_anchors_from_notches`), `garment-arrange` | `ManageSeamCommand`, `ArrangePanelCommand`, `AddTrimCommand` | `9. manage_seams_and_trims` | 2D Canvas: Click Edge A → Click Edge B Sewing Mode + color-coded seam overlay |
| **5. Fabric & Drape** | Assign calibrated fabric presets, set Bond/Skive/Tack interfacing zones, choose mesh density/mode (`tri` / `quad_aligned`), run 3D physics drape (`AvbdSchurPaa` + 3-mode contact) | `FabricLibrary`, `garment-mesh` (Ruppert CDT), `garment-solver` | `AssignFabricCommand`, `SimulateDrapeCommand` | `10. assign_fabric_and_zones`<br>`11. simulate_drape` | Center-Right 3D Viewport: Fabric Dropdown + Play/Pause/Reset Drape |
| **6. Fit Inspection** | Inspect fit/strain/stress heatmaps, max penetration (mm), seam gap (mm), wearability check, 4-view 2D↔3D SoM sheet, Undo/Redo / SHA-256 rollback | `inspect_mesh_quality`, `wearability_gate`, `som_renderer`, `adjoint.rs`, `HistoryStack` | `InspectDiagnosticsCommand`, `UndoCommand`, `RedoCommand` | `12. inspect_fit_diagnostics` (+ built-in `undo`/`redo`) | 3D Heatmap Toggle + Live Health Pills (`Pen mm`, `Strain %`, `Seam Gap mm`) + Undo/Redo |
| **7. Grade & Export** | Multi-size grading (`XS`–`XL` / pointwise rules) and production deliverables: AAMA/ASTM `.dxf` (Layer 1 Cut + Layer 14 Sew), `.rul`, 3D `.obj`, `.mrproj`, Spec Sheet JSON | `grade_pointwise`, `export_aama_dxf`, `export_rul`, OBJ & `.mrproj` writer | `GradeAndExportCommand` | *(Part of tool 12 / dedicated export action)* -> exposed as `export_deliverables` | Top Bar: 1-Click Export (`DXF + RUL`, `OBJ`, `.mrproj`, `Spec Sheet`) |

---

## 2. Frozen Decoupled Python Package Contract (`v0.3.5`)

Strict one-way DAG dependency rule:
`native.py / fabrics.py (L1)` ← `catalog/ (L2)` ← `document/ (L2)` ← `agent/ (L3)` ← `server/ (L4)` ← `studio/ (L5)`  
*(Zero circular imports; `harness/env.py` and `blocks.py` remain 100% backward-compatible facades.)*

### 2.1 `mrelay_garment.catalog`
- `catalog/measurements.py`:
  - `BodyMeasurements` (17 anthropometric metrics in meters)
  - `DRAFTING_PROFILES` (`womens_bunka`, `mens`, `knit_negative_ease`, `stylized_anime`)
  - `SIZE_GRADE_SCALE` (`XS`–`XL`)
  - `CN_STANDARD_SIZES` (`155/80A`, `160/84A`, `165/88A`, `170/92A`, `175/96A` for women; `170/88A`, `175/92A`, `180/96A`, `185/100A` for men) + `resolve_measurements(size_code=..., profile=..., overrides=...) -> BodyMeasurements`
  - `get_profile(profile)`
- `catalog/garments.py`:
  - All block drafters (`draft_bodice_front`, `draft_bodice_back`, `draft_trousers_front`, `draft_trousers_back`, `draft_two_piece_jacket_sleeve`, `draft_raglan_sleeve`, `draft_kimono_sleeve`, `draft_collar`, `draft_pleated_skirt_panel`, `add_internal_dart`, `add_pleat_lines`, `grade_panel`, `grade_garment_spec`)
  - High-level outfit template builders: `build_template_garment(template: str, body: BodyMeasurements | None = None, profile: str = "womens_bunka", fabric: str | None = None, size: str = "M") -> dict[str, Any]` supporting `bodice_shirt`, `tailored_jacket`, `trousers`, `pleated_skirt`, `a_line_dress`, `jacket_and_shirt`
  - Benchmark builders (`build_benchmark_1_tailored_jacket_shirt`, `build_benchmark_2_trousers_and_shirred_blouse`)
- `catalog/wearability.py`:
  - `wearability_gate(spec, body)`

### 2.2 `mrelay_garment.document`
- `document/history.py`:
  - `HistoryEntry(index: int, label: str, command_kind: str, timestamp: str, state_hash: str, summary: dict[str, Any])`
  - `HistoryStack`: deterministic deep-copy + canonical SHA-256 `state_hash(spec)`, `push(spec, label, command_kind, summary)`, `undo() -> dict`, `redo() -> dict`, `rollback_to(index: int) -> dict`, `entries() -> list[dict]`
- `document/project.py`:
  - `GarmentProject`:
    - Holds `spec: dict[str, Any]` (`GarmentSpecV2`), `body: BodyMeasurements`, `profile: str`, `history: HistoryStack`, `last_drape: dict[str, Any] | None`, `active_stage: int` (1–7)
    - Methods:
      - `from_template(template, profile="womens_bunka", size="M", body=None, fabric=None) -> GarmentProject`
      - `from_spec(spec, body=None, profile="womens_bunka") -> GarmentProject`
      - `load_mrproj(path) -> GarmentProject` / `save_mrproj(path) -> dict`
      - `to_mrproj_dict() -> dict`
      - `panel_ids() -> list[str]`, `get_panel(panel_id) -> dict`, `named_edges(panel_id) -> list[str]`
      - `summary() -> dict` (compact JSON for Studio UI & Agent context: stage, panel count, seam count, fabric list, history cursor, state_hash, last_drape diagnostics)
      - `get_2d_scene() -> dict` (normalized 2D B-Rep geometry per panel: `outer_loop`, `cut_loop`, `curve_edges`, `named_edges`, `internal_lines`, `holes`, `notches`, `grain_deg`, `seams` color-indexed for 2D canvas)
      - `get_3d_scene() -> dict | None` (latest draped `vertices`, `triangles`, `panel_ids`, `strain_per_vertex`, `avatar_mesh`, `diagnostics`)
- `document/commands.py`:
  - `CommandResult(ok: bool, command: str, stage: int, summary: str, data: dict[str, Any], state_hash: str, remap_report: dict[str, Any] | None = None)`
  - `CommandBus`:
    - Single execution entry point `execute(project: GarmentProject, command: dict[str, Any]) -> CommandResult`
    - Supported command `type`s (exact 1-to-1 match with Stages 1–7):
      1. `set_avatar` (`profile`, `size`, `measurements`)
      2. `create_garment` (`template`, `profile`, `size`, `fabric`, `measurements`)
      3. `import_pattern` (`format`: `dxf|rul|obj`, `content_or_path`, `panel_id`)
      4. `adjust_fit` (`panel_ids`, `waist_delta_cm`, `bust_delta_cm`, `hip_delta_cm`, `length_delta_cm`, `sleeve_delta_cm`, `scale_u`, `scale_v`)
      5. `edit_panel` (proxies ALL 43 Rust `garment-pattern` ops via `native.pattern_op` + automatic `garment_seam_remap_after_edit` on structural edits!)
      6. `add_component` (`component`: `patch_pocket|collar|sleeve|dart|pleats`, `target_panel`, params; auto-wires internal-line or boundary seams!)
      7. `set_seam_allowance` (`panel_ids`, `default_mm`, `edge_overrides`)
      8. `add_notch` (`panel_id`, `edge_name`, `t`, `shape`, `depth_mm`)
      9. `walk_edges` (`panel_a`, `edge_a`, `panel_b`, `edge_b`)
      10. `manage_seam` (`op`: `add|remove|reverse|sync_notches`, seam fields)
      11. `arrange_panel` (`panel_id`, `arrange`)
      12. `assign_fabric` (`panel_ids`, `fabric`, `zone`)
      13. `simulate_drape` (`solver_paradigm`: `avbd_schur_paa|xpbd_legacy`, `contact_mode`, `steps`, `substeps`, `particle_distance_mm`)
      14. `inspect_diagnostics` (`include_mesh_quality`, `include_wearability`)
      15. `grade_and_export` (`sizes`, `formats`: `dxf|rul|obj|mrproj|spec_json`, `output_dir`)
      16. `undo` / `redo` / `rollback`
    - Every mutating command validates inputs fail-fast, executes in Rust FFI where applicable, auto-remaps seams after structural edits, pushes onto `project.history`, and returns a clean `CommandResult`.
