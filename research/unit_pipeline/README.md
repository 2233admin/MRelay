# Unit-Isolated Multi-Loop 3D Anime Character AI Pipeline

Pure-Python (NumPy / SciPy / OpenCV, zero `bpy`, zero closed censored VLM APIs) five-unit architecture with independent **Search Loops**, **Deterministic Check Loops**, and **Active Repair Loops** for layered 3D anime character reconstruction (`L0` bare base body, `L1` upper garment, `L2` lower garment, `L4` stylized hair).

## Architecture

| Unit | Module | Responsibility | Key Deterministic Check & Active Repair Gates |
| :--- | :--- | :--- | :--- |
| Unit 0 | `unit_pipeline/unit0_decomposer.py` | PartGraph DAG & visible/occluded boundary split | Coverage IoU (`1.0`), `REF-3` occluded-skin flagging, bangs clump & `HAIR-4` eye-contact map |
| Unit 1 | `unit_pipeline/unit1_body_loop.py` | Stage 1A Head/Ears + Stage 1B decoupled `rib`/`breast` bare body (`L0`) | `0.0 mm` neck seam gap, ear-root seating active repair, `MESH-2` pose probe, independent 3D GT audit |
| Unit 2 | `unit_pipeline/unit2_garment_loop.py` | Layer-by-layer `L1 -> freeze -> L2` garments | Torso-attached cloth isolation, armhole clearance, physical `z_split` pelvis yoke + coaxial limb tubes, exact triangle-intersection repair, `OUT-2` 312-dir skin-mask leak repair |
| Unit 3 | `unit_pipeline/unit3_hair_loop.py` | Stylized anime hair (`L4`) | Scalp backing + hairline skirting, `@kensyouen_Y`-style plate-poly (`板ポリ`) front bangs, `HAIR-2` parallel-transport lofted blade locks, outer normal-proxy shell transfer, `HAIR-3` 18-camera exact Z-buffer scalp-exposure sweep |
| Unit 4 | `unit_pipeline/unit4_assembly_gate.py` | Cross-unit assembly & export gate | Hair-vs-garment collision repair, `QA-6` dependency re-check map, 5-view silhouette IoU, layered OBJ disk export/reopen integrity check |

## Verified 6-Character Benchmark Summary

Full per-character metrics: `data/unit_pipeline_6char_metrics.csv` and `data/unit_pipeline_6char_audit.json`. Full technical report: `unit_pipeline_e2e_report.md`.

| Character | Unit 0 | Unit 1 | Unit 2 (`ix`: before -> after) | Unit 3 (`HAIR-3` scalp px: before -> after) | Unit 3 Hair 5-View IoU | Unit 4 (`hair-cloth ix`) | Full 5-View IoU | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Anima_SampleA` | PASS | PASS | PASS (`139 -> 0`) | FAIL (`91 -> 4`) | `0.448` | PASS (`0 -> 0`) | `0.627` | `20.29` |
| `Anima_SampleB` | PASS | PASS | PASS (`88 -> 0`) | PASS (`65 -> 0`) | `0.381` | PASS (`47 -> 0`) | `0.594` | `16.22` |
| `Anima_SampleC` | PASS | PASS | PASS (`26 -> 0`) | FAIL (`132 -> 4`) | `0.327` | PASS (`0 -> 0`) | `0.625` | `26.56` |
| `SeedSan_VRM1` | PASS | PASS | PASS (`61 -> 0`) | FAIL (`67 -> 1`) | `0.430` | PASS (`78 -> 0`) | `0.516` | `27.53` |
| `Sharp_Moonlight` | PASS | PASS | PASS (`205 -> 0`) | PASS (`143 -> 0`) | `0.299` | PASS (`68 -> 0`) | `0.598` | `14.44` |
| `TwistSample_VRM1` | PASS | PASS | PASS (`118 -> 0`) | PASS (`70 -> 0`) | `0.502` | PASS (`52 -> 0`) | `0.643` | `12.64` |

### Visual Gallery & Check-Loop Diagnostics

![6-Character Layered Pipeline Gallery](assets/unit_pipeline_fig1_gallery.png)

![Check-Loop & Active Repair Diagnostics](assets/unit_pipeline_fig2_checkloops.png)

## Running Locally

Place the 6-character VRM ground-truth dataset under `research/unit_pipeline/data/anime3d_gt_dataset/` and run:

```bash
python3 -u research/unit_pipeline/unit_pipeline/run_full_pipeline_benchmark.py
```

## Known Open Items (Next Sprint Priority: Unit 3 Stylized Hair)

1. Seal the remaining `1–4 px` exposed rear-nape scalp at `-15 deg` elevation on 3/6 characters so `HAIR-3` reaches strict `6/6` (`0 px` across all 108 cameras).
2. Upgrade Unit 3 from a single generic hair archetype (`5-view Hair IoU = 0.299–0.502`) to a multi-archetype, multi-view silhouette-driven stylized hair generator (short bob, long straight, twintails/side-tails, asymmetric plate-poly bangs + twist-free parallel-transport blade locks).
3. Restrict Unit 2 nearest-point clearance reporting to lateral torso wall vertices (avoiding bottom pelvis-cap negative distance artifacts such as `-239.33 mm` on `Anima_SampleC` despite `0` intersections).
