# Unit-Isolated Multi-Loop 3D Anime Character Pipeline (`research/unit_pipeline/`)

100% locally hostable, uncensored, clean-room Python/NumPy/SciPy/OpenCV prototype (zero `bpy` runtime dependencies, zero closed-API dependencies) implementing:
1. A 5-unit **Part-First, Search Loop + Deterministic Check Loop + Active Repair** architecture for layered 3D anime character reconstruction (`L0` intact bare body, `L1–L2` removable garments, `L4` stylized anime hair).
2. **`@kensyouen_Y` (`SiroinoSotai_PC.fbx` / `SiroinoSotai_Mobile.fbx`) Base-Body Quantification** (pure-Python FBX Binary v7400 parser measuring topology, anatomical proportions, custom-normal NPR smoothing priors, and PC-to-Mobile 5× LOD density budgets).
3. **Decoupled Local Open-Source VLM Policy + 3D RLVR Automated Verification Environment (`HairCard-RLVR-Env v1`) & Data RSI / Env RSI Telemetry** for head-removed pure-hair multi-scale `HairCardSet` reconstruction.

## Latest Verified Benchmarks (`n = 6` Real VRM Characters)

### 1. Head-Removed Pure Hair: `HairCard-RLVR-Env v1` vs `Unit 3 v2.2`
- **Anti-Helmet Top-1 Card Area Share**: **`28.97% -> 6.92%`** (`6/6` pass `<= 18%`; GT mean `13.30%`)
- **Multi-Scale Connected Cards**: **`30.5 (Fine = 0) -> 91.0 (Macro = 45.7, Med = 29.8, Fine = 15.5)`** (`6/6` pass)
- **Zero Skull Penetration**: **`0.0%`** across all 6 characters (`6/6` pass)
- **3D Surface Normal Error**: **`32.25° -> 29.62°`** (`-2.63°`)
- **World 3D Chamfer / Front-Zone CD**: **`11.48 -> 11.34 mm`** / **`11.55 -> 11.35 mm`**
- **5-View Hair IoU / Front-Half Hair IoU**: **`0.782 -> 0.788`** / **`0.558 -> 0.664` (`+0.106`)**
- **Front Bangs Tip Correlation `r` / MAE**: **`0.090 -> 0.306` (`3.4×`; `Anima_SampleA r = 0.893`, `Anima_SampleC r = 0.636`)** / **`20.78 -> 15.21 px`**
- **Cross-Character Rank-1 Retrieval / Diversity Ratio**: **`4/6 -> 5/6`** / **`1.207`** (zero template collapse; `42` RLVR steps logged in `data/hair_rlvr_trajectories.jsonl`)
- **RSI Quadrant Telemetry (`data/hair_rsi_quadrant_telemetry.json`)**: `4/6` dimensions in `Q1_HighAI_LowHuman` (`Crown_AntiHelmet`, `MultiScale_Topology`, `Skull_Clearance`, `Orientation_2D`), `2/6` in `Q2_ActivationNeeded` (`Front_Bangs`, `Silhouette_5View`).

### 2. `@kensyouen_Y` `SiroinoSotai` Quantification (`PC` vs `Mobile`)
- **Role & Hygiene**: Headless base body (`110.73 / 110.79 cm` height, `1` component, `11` boundary loops = `1` neck + `10` nails, `0` non-manifold/winding/degenerate errors, `0.000 mm` X-symmetry error, `62` bones / `60` skin clusters).
- **5× LOD + Custom-Normal NPR Compensation**: `16,704 -> 3,500` tris (`20.95%`), vertex Chamfer `4.911 mm`, custom-normal mean deviation doubles from `2.588°` (`p95 = 8.505°`) to `5.197°` (`p95 = 16.110°`).

### 3. Full-Character 5-Unit Pipeline Baseline (`Unit 3 v2.2`)
- **Overall 5-Unit Gate Pass Rate (Units 0–4)**: **`6/6` (100%)**, `HAIR-3` 18-camera scalp sweep `529 -> 0 px`, exact triangle intersections `0 / 0 / 0`.

## Contents
- `unit_pipeline/`: `geom_core.py`, `unit0_decomposer.py`, `unit1_body_loop.py`, `unit2_garment_loop.py`, `unit3_hair_loop.py`, `unit4_assembly_gate.py`, `run_full_pipeline_benchmark.py`, `siroino_sotai_quantifier.py`, `hair_surface_forensic_audit.py`, `hair_card_engine.py`, `hair_rlvr_env.py`
- `hair_rlvr_and_siroino_rsi_report.md`: Consolidated Chinese report on hair forensic audit, `SiroinoSotai` quantification, `HairCard-RLVR-Env v1` benchmark, and RSI quadrant telemetry
- `unit_pipeline_e2e_report.md`: End-to-end 5-unit pipeline report
- `data/`: Curated CSV/JSON audit tables, `SiroinoSotai` budgets, RLVR trajectories (`hair_rlvr_trajectories.jsonl`), and RSI telemetry
- `assets/`: Publication PNG/SVG diagnostic figures and visual galleries

## Isolation & Guardrails
Lives strictly under `research/unit_pipeline/` (excluded from `src/mrelay/fitting/*` and protected zones per `AGENTS.md`). Verified with `pytest tests/unit/test_fitting_guard.py tests/unit/test_boundaries.py`.
