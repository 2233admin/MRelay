"""Tier-3 Tests: P1 blocks, grading, wearability gate, Newton/ZOZO adapters, 2 benchmarks & school/maid compatibility."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mrelay_garment.adapters import (
    legacy_tailor_to_spec_v2,
    load_legacy_tailor_json,
    zozo_dict_to_measurements,
)
from mrelay_garment.blocks import (
    DRAFTING_PROFILES,
    build_tailored_jacket_shirt_benchmark,
    build_trousers_shirred_blouse_benchmark,
    draft_bodice_front,
    draft_collar,
    draft_kimono_sleeve,
    draft_pleated_skirt_panel,
    draft_raglan_sleeve,
    draft_trousers_back,
    draft_trousers_front,
    draft_two_piece_jacket_sleeve,
    grade_garment,
    wearability_check,
)
from mrelay_garment.native import check_finite, mesh_panel
from mrelay_garment.pipeline import execute_garment_pipeline, validate_garment_spec_v2

LEGACY_ROOT = Path(
    "/home/sandbox/workspace/.scratch/312e59e4-59b8-4d54-a6b2-dc152b152ffe/mrelay_tailor_audit/research/garment"
)


def test_all_four_profiles_and_all_p1_blocks_mesh_cleanly_in_rust() -> None:
    for profile in DRAFTING_PROFILES:
        bf = draft_bodice_front(f"bf_{profile}", profile=profile, particle_distance_mm=35.0)
        m = mesh_panel(bf)
        assert len(m["triangles"]) > 10
        assert check_finite(np.asarray(m["pos_3d"], dtype=np.float32))

    # Trousers front + back
    for panel in [
        draft_trousers_front("left", particle_distance_mm=40.0),
        draft_trousers_back("right", particle_distance_mm=40.0),
    ]:
        m = mesh_panel(panel)
        assert len(m["triangles"]) > 20
        assert len(m["quads"]) > 0  # QuadAligned grain meshing active

    # 2-piece jacket sleeve, raglan, kimono
    top_s, under_s, seams = draft_two_piece_jacket_sleeve("left", particle_distance_mm=35.0)
    assert len(seams) == 2
    for panel in [
        top_s,
        under_s,
        draft_raglan_sleeve("left", particle_distance_mm=35.0),
        draft_kimono_sleeve("kimono_f", particle_distance_mm=40.0),
    ]:
        m = mesh_panel(panel)
        assert len(m["triangles"]) > 10

    # All 4 P1 collar styles
    for style in ("lapel", "sailor", "hood", "shawl"):
        c = draft_collar(style, particle_distance_mm=30.0)
        m = mesh_panel(c)
        assert len(m["triangles"]) > 6

    # All 5 pleat types (knife + 4 new P1 types)
    for pt in ("knife", "box", "inverted", "accordion", "sunburst"):
        sk = draft_pleated_skirt_panel(f"skirt_{pt}", pleat_type=pt, pleat_count=3, particle_distance_mm=40.0)
        m = mesh_panel(sk)
        assert len(m["triangles"]) > 10
        assert len(sk["internal_lines"]) >= 5


def test_grading_zozo_adapter_and_wearability_gate() -> None:
    body = zozo_dict_to_measurements({"chest": 92.0, "waist": 70.0, "hip": 96.0, "height": 170.0}, unit="cm")
    assert body.bust == pytest.approx(0.92, abs=1e-4)
    assert body.waist == pytest.approx(0.70, abs=1e-4)

    base = build_tailored_jacket_shirt_benchmark(particle_distance_mm=40.0)
    w_ok = wearability_check(base)
    assert w_ok["passed"] is True

    graded_xl = grade_garment(base, "XL")
    graded_xs = grade_garment(base, "XS")
    # XL outer loop must be strictly wider than XS
    xl_w = max(p[0] for p in graded_xl["panels"][0]["outer_loop"])
    xs_w = max(p[0] for p in graded_xs["panels"][0]["outer_loop"])
    assert xl_w > xs_w * 1.25

    # Negative wearability gate: tiny unwearable bodice must fail explicitly
    tiny = build_tailored_jacket_shirt_benchmark(particle_distance_mm=40.0)
    for p in tiny["panels"]:
        p["outer_loop"] = [[x * 0.4, y * 0.4] for x, y in p["outer_loop"]]
    w_fail = wearability_check(tiny)
    assert w_fail["passed"] is False
    assert any(it["code"] == "BUST_EASE_INSUFFICIENT" for it in w_fail["issues"])


def test_benchmark_1_tailored_jacket_shirt_and_newton_export() -> None:
    spec = build_tailored_jacket_shirt_benchmark(particle_distance_mm=42.0)
    validate_garment_spec_v2(spec)
    out = execute_garment_pipeline(spec, export_newton=True, export_zozo_ppf=True)
    res = out["result"]
    diag = res["diagnostics"]

    assert out["wearability"]["passed"] is True
    assert diag["active_backend"] == "cpu_rayon"
    assert diag["layer_inversions"] == 0
    assert diag["contact_overflow_count"] == 0
    assert check_finite(np.asarray(res["positions_3d"], dtype=np.float32))

    # Verify NVIDIA Newton 1.9.0 / Warp VBD contiguous handoff v2 arrays
    nw = out["newton"]
    assert nw["schema"] == "nvidia_newton_cloth_handoff_v2"
    assert nw["positions"].dtype == np.float32
    assert nw["triangles"].dtype == np.int32
    assert nw["dm_inv"].shape == (nw["triangles"].shape[0], 2, 2)
    assert nw["vertex_thickness_m"].shape == (nw["positions"].shape[0],)
    assert nw["vertex_mass_kg"].shape == (nw["positions"].shape[0],)
    assert nw["vertex_layer_shock_weight"].shape == (nw["positions"].shape[0],)
    assert nw["tri_orthotropic_params"].shape == (nw["triangles"].shape[0], 6)
    assert nw["contact_overflow_audit"]["passed"] is True
    assert np.all(np.isfinite(nw["dm_inv"]))
    assert np.all(nw["rest_area"] > 0.0)
    assert np.all(nw["vertex_mass_kg"] > 0.0)

    # Verify ZOZO ppf-contact-solver export
    zozo = out["zozo_ppf"]
    assert zozo["schema"] == "zozo_ppf_contact_config_v1"
    assert zozo["vertex_count"] == nw["positions"].shape[0]
    assert zozo["contact"]["ccd_enabled"] is True
    assert len(zozo["per_panel_materials"]) == len(spec["panels"])


def test_benchmark_2_trousers_and_shirred_blouse() -> None:
    spec = build_trousers_shirred_blouse_benchmark(particle_distance_mm=42.0)
    validate_garment_spec_v2(spec)
    out = execute_garment_pipeline(spec, export_newton=False)
    diag = out["result"]["diagnostics"]
    assert out["wearability"]["passed"] is True
    assert diag["layer_inversions"] == 0
    assert diag["contact_overflow_count"] == 0
    assert check_finite(np.asarray(out["result"]["positions_3d"], dtype=np.float32))


@pytest.mark.parametrize("garment_rel", ["school/school.json", "maid/maid.json"])
def test_legacy_mrelay_school_and_maid_backward_compatibility(garment_rel: str) -> None:
    path = LEGACY_ROOT / garment_rel
    if not path.exists():
        pytest.skip(f"Read-only audit snapshot not present at {path}")
    legacy_doc = load_legacy_tailor_json(path)
    spec_v2 = legacy_tailor_to_spec_v2(
        legacy_doc,
        name=path.stem,
        particle_distance_override_mm=45.0,
    )
    validate_garment_spec_v2(spec_v2)
    out = execute_garment_pipeline(spec_v2, run_wearability_gate=True)
    diag = out["result"]["diagnostics"]
    assert diag["layer_inversions"] == 0
    assert diag["contact_overflow_count"] == 0
    assert check_finite(np.asarray(out["result"]["positions_3d"], dtype=np.float32))
    assert len(out["result"]["panel_meshes"]) >= 5
