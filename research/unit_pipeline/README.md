# Unit-Isolated Multi-Loop 3D Anime Character Pipeline (`research/unit_pipeline/`)

100% locally hostable, uncensored, clean-room Python/NumPy/SciPy/OpenCV prototype (zero `bpy` runtime dependencies, zero closed-API dependencies) implementing a 5-unit **Part-First, Search Loop + Deterministic Check Loop + Active Repair** architecture for layered 3D anime character reconstruction (`L0` intact bare body, `L1–L2` removable garments, `L4` stylized anime hair).

## Latest Verified Benchmark (`n = 6` Real VRM Characters — Unit 3 v2.2 Upgrade)

- **Overall 5-Unit Gate Pass Rate (Units 0–4)**: **`6/6` (100%)** (up from `3/6` in v1)
- **Unit 3 Stylized Anime Hair (`OAVH-Hair` Form Ruler + `@kensyouen_Y` Hood-First + Geodesic Breakout Tails + Anatomical Shoulder Drape)**:
  - Pass Rate: **`6/6`** (v1: `3/6`)
  - `HAIR-3` 18-camera scalp exposure sweep (`108` cameras total): **`529 -> 0 px`** (v1 residual: `9 px`)
  - Exact triangle intersections (Face/Ear / Body / Garment): **`0 / 0 / 0`** across all 6 characters
  - 5-View Head Hair IoU: **`0.398 ± 0.077 -> 0.632 ± 0.057`** (`+0.234`, `+58.8%` relative gain); Full Hair IoU: **`0.636 ± 0.064`**
  - Outer Normal-Proxy Jump Reduction: **`71.8%`** (`45.02° -> 12.75°`), outward-facing normals **`59.6% -> 100.0%`**
- **Unit 4 Full-Character 5-View Silhouette IoU**: **`0.625 ± 0.065`** (v1: `0.600 ± 0.045`), Layered OBJ export-reopen integrity **`6/6`**.

## Contents
- `unit_pipeline/`: `geom_core.py`, `unit0_decomposer.py`, `unit1_body_loop.py`, `unit2_garment_loop.py`, `unit3_hair_loop.py`, `unit4_assembly_gate.py`, `run_full_pipeline_benchmark.py`
- `unit_pipeline_e2e_report.md`: Full Chinese end-to-end report with v1→v2.2 ablation & honest caveats
- `unit_pipeline_6char_metrics.csv`, `unit_pipeline_6char_metrics_v1_baseline.csv`, `unit_pipeline_6char_audit.json`
- `unit_pipeline_fig1_gallery.png`, `unit_pipeline_fig2_checkloops.png`, `unit_pipeline_fig3_hair_closeup.png`

## Isolation & Guardrails
Lives strictly under `research/unit_pipeline/` (excluded from `src/mrelay/fitting/*` and protected zones per `AGENTS.md`). Verified with `pytest tests/unit/test_fitting_guard.py tests/unit/test_boundaries.py`.
