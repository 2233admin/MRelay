"""Tier-5 Tests: MD 2D Pattern CAD (Rust), 3D-Pen Flattening, DXF/OBJ I/O, Zero-Copy Session, P2 Trims/Pressure & Resumable Pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from mrelay_garment.harness import (
    PIPELINE_STAGES,
    TailorCraftEnv,
    TailorPipelineStateMachine,
)
from mrelay_garment.native import (
    create_solver_session,
    get_bridge,
    mesh_panel,
    pattern_op,
)
from mrelay_garment.pipeline import execute_garment_pipeline, validate_garment_spec_v2


def _rect_panel(panel_id: str, w: float = 0.24, h: float = 0.36, layer: int = 0) -> dict:
    return {
        "id": panel_id,
        "fabric": "cotton_poplin",
        "layer": layer,
        "grain_deg": 0.0,
        "particle_distance_mm": 30.0,
        "mesh_mode": "tri",
        "outer_loop": [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]],
        "named_edges": [
            {"name": "bottom", "vertex_indices": [0, 1]},
            {"name": "right", "vertex_indices": [1, 2]},
            {"name": "top", "vertex_indices": [2, 3]},
            {"name": "left", "vertex_indices": [3, 0]},
        ],
        "holes": [],
        "internal_lines": [],
        "zones": [],
        "local_refinements": [],
        "arrange": None,
    }


def _polygon_area(pts: list[list[float]]) -> float:
    s = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return abs(0.5 * s)


def test_md_pattern_cad_suite_over_rust_ffi() -> None:
    assert "md-cad" in get_bridge().version()

    p = _rect_panel("front", 0.24, 0.36)
    orig_area = _polygon_area(p["outer_loop"])

    # 1. Cut & Sew + Merge preserves area
    cut = pattern_op(
        {
            "op": "cut_and_sew",
            "panel": p,
            "cut_p0": [-0.05, 0.18],
            "cut_p1": [0.30, 0.18],
            "new_id_a": "front_bot",
            "new_id_b": "front_top",
            "seam_id": "waist_cut_seam",
            "sew": True,
        }
    )
    assert cut["seam"]["id"] == "waist_cut_seam"
    area_sum = _polygon_area(cut["panel_a"]["outer_loop"]) + _polygon_area(cut["panel_b"]["outer_loop"])
    assert area_sum == pytest.approx(orig_area, rel=1e-3)

    merged = pattern_op(
        {
            "op": "merge_panels",
            "panel_a": cut["panel_a"],
            "edge_a": "cut_edge",
            "panel_b": cut["panel_b"],
            "edge_b": "cut_edge",
            "merged_id": "front_merged",
        }
    )
    assert _polygon_area(merged["outer_loop"]) == pytest.approx(orig_area, rel=2e-2)

    # 2. Walk Edge & True Edge
    short_panel = _rect_panel("back", 0.24, 0.34)
    walk = pattern_op(
        {
            "op": "walk_edge",
            "panel_a": p,
            "edge_a": "right",
            "panel_b": short_panel,
            "edge_b": "right",
        }
    )
    assert walk["diff_mm"] == pytest.approx(20.0, abs=0.2)
    trued = pattern_op(
        {
            "op": "true_edge",
            "panel": short_panel,
            "edge_name": "right",
            "target_length_m": 0.36,
        }
    )
    walk_after = pattern_op(
        {
            "op": "walk_edge",
            "panel_a": p,
            "edge_a": "right",
            "panel_b": trued,
            "edge_b": "right",
        }
    )
    assert abs(walk_after["diff_mm"]) < 0.2

    # 3. Round corner fillet, Offset internal line, Seam allowance
    filleted = pattern_op({"op": "round_corner", "panel": p, "vertex_idx": 2, "radius_m": 0.03, "segments": 6})
    assert len(filleted["outer_loop"]) > len(p["outer_loop"])

    with_int = pattern_op(
        {
            "op": "offset_internal_line",
            "panel": p,
            "line_name": "topstitch",
            "offset_m": 0.015,
            "fold_angle_deg": 180.0,
            "fold_strength": 10.0,
        }
    )
    assert any(line["id"] == "topstitch" for line in with_int["internal_lines"])

    with_sa = pattern_op({"op": "add_seam_allowance", "panel": p, "allowance_m": 0.01})
    assert _polygon_area(with_sa["outer_loop"]) == pytest.approx(orig_area, rel=1e-6)
    assert with_sa.get("cut_loop") is not None
    assert _polygon_area(with_sa["cut_loop"]) > orig_area * 1.10

    # 4. Unfold, Symmetric Clone, Edge Dart + Rotate Dart, Slash & Spread, Grading
    unfolded = pattern_op({"op": "unfold", "panel": p, "fold_edge_name": "left", "new_id": "front_full"})
    assert _polygon_area(unfolded["outer_loop"]) == pytest.approx(orig_area * 2.0, rel=2e-2)

    sym = pattern_op({"op": "symmetric_clone", "panel": p, "new_id": "front_mirror", "mirror_axis_x": 0.0})
    assert _polygon_area(sym["outer_loop"]) == pytest.approx(orig_area, rel=1e-3)

    darted = pattern_op(
        {
            "op": "add_edge_dart",
            "panel": p,
            "edge_name": "bottom",
            "center_u": 0.5,
            "dart_width_m": 0.03,
            "dart_depth_m": 0.10,
            "dart_name": "waist_dart",
        }
    )
    assert darted["dart_seam"]["id"] == "waist_dart"
    rotated = pattern_op(
        {
            "op": "rotate_dart",
            "panel": darted["panel"],
            "dart_leg_a": "waist_dart_leg_a",
            "dart_leg_b": "waist_dart_leg_b",
            "pivot_xy": [0.12, 0.10],
            "target_edge_name": "right",
            "target_u": 0.5,
        }
    )
    assert abs(rotated["rotated_angle_deg"]) > 5.0

    flared = pattern_op(
        {
            "op": "slash_and_spread",
            "panel": p,
            "slash_edge_name": "bottom",
            "slash_u": 0.5,
            "hinge_xy": [0.12, 0.36],
            "amount": 18.0,
            "mode": "pivot_angle_deg",
        }
    )
    assert _polygon_area(flared["outer_loop"]) > orig_area * 1.05

    graded = pattern_op({"op": "grade_panel", "panel": p, "size_steps": 2.0})
    assert _polygon_area(graded["outer_loop"]) > orig_area * 1.08

    # 5. Modular Rust Pattern Library (Set-In Sleeve + Patch Pocket + Pleats) & Lawson Delaunay Mesh Quality
    sleeve = pattern_op({"op": "draft_set_in_sleeve", "panel_id": "sleeve_l"})
    pocket = pattern_op({"op": "draft_patch_pocket", "panel_id": "pocket_l", "width_m": 0.12, "height_m": 0.14})
    pleats = pattern_op(
        {
            "op": "generate_pleats",
            "panel_id": "knife_skirt",
            "finished_width_m": 0.36,
            "height_m": 0.45,
            "pleat_count": 4,
            "pleat_depth_m": 0.02,
            "kind": "knife",
        }
    )
    for drafted in (sleeve, pocket, pleats):
        m = mesh_panel(drafted)
        uv = np.asarray(m["uv"], dtype=np.float64)
        tris = np.asarray(m["triangles"], dtype=np.int32)
        assert len(tris) >= 10
        min_ang = 180.0
        for a, b, c in tris:
            pts = (uv[a], uv[b], uv[c])
            for k in range(3):
                e1 = pts[(k + 1) % 3] - pts[k]
                e2 = pts[(k + 2) % 3] - pts[k]
                n1, n2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
                if n1 > 1e-9 and n2 > 1e-9:
                    cos_a = max(-1.0, min(1.0, float(np.dot(e1, e2) / (n1 * n2))))
                    min_ang = min(min_ang, math.degrees(math.acos(cos_a)))
        assert min_ang > 5.0


def test_3d_pen_flattening_aama_dxf_and_obj_uv_roundtrip() -> None:
    # 1. Curved cylindrical 3D patch -> LSCM + ARAP flattening (developable surface should be nearly isometric)
    r = 0.25
    nu, nv = 6, 5
    verts_3d = []
    for iv in range(nv):
        y = 0.08 * iv
        for iu in range(nu):
            theta = -0.5 + 0.2 * iu
            verts_3d.append([r * math.sin(theta), y, r * math.cos(theta)])
    tris = []
    for iv in range(nv - 1):
        for iu in range(nu - 1):
            a = iv * nu + iu
            b = a + 1
            c = a + nu
            d = c + 1
            tris.append([a, b, d])
            tris.append([a, d, c])

    flat = pattern_op(
        {
            "op": "flatten_3d_patch",
            "panel_id": "cyl_patch",
            "verts_3d": verts_3d,
            "triangles": tris,
            "arap_iters": 10,
            "pd_mm": 30.0,
        }
    )
    assert flat["area_distortion_pct"] < 5.0
    assert flat["angle_distortion_deg"] < 5.0
    assert len(flat["panel"]["outer_loop"]) >= 4

    # 2. Bidirectional AAMA / ASTM D6673 DXF export & import round-trip
    p = _rect_panel("dxf_panel", 0.30, 0.42)
    exp = pattern_op({"op": "export_aama_dxf", "panels": [p]})
    assert "ENTITIES" in exp["dxf"]
    imp = pattern_op({"op": "import_aama_dxf", "dxf_text": exp["dxf"]})
    assert len(imp["panels"]) == 1
    assert _polygon_area(imp["panels"][0]["outer_loop"]) == pytest.approx(_polygon_area(p["outer_loop"]), rel=2e-2)

    # 3. OBJ UV inverse 2D pattern & seam extraction
    obj_text = "\n".join(
        [
            "v 0.0 0.0 0.0",
            "v 0.2 0.0 0.0",
            "v 0.2 0.3 0.0",
            "v 0.0 0.3 0.0",
            "v 0.4 0.0 0.0",
            "v 0.4 0.3 0.0",
            "vt 0.0 0.0",
            "vt 0.2 0.0",
            "vt 0.2 0.3",
            "vt 0.0 0.3",
            "vt 0.3 0.0",
            "vt 0.5 0.0",
            "vt 0.5 0.3",
            "vt 0.3 0.3",
            "f 1/1 2/2 3/3",
            "f 1/1 3/3 4/4",
            "f 2/5 5/6 6/7",
            "f 2/5 6/7 3/8",
        ]
    )
    ext = pattern_op({"op": "extract_obj_uv", "obj_text": obj_text, "uv_scale_m": 1.0})
    assert len(ext["panels"]) == 2
    assert len(ext["seams"]) >= 1


def test_stateful_zero_copy_solver_session_and_p2_trims_pressure() -> None:
    p_front = _rect_panel("puffer_front", 0.24, 0.28, layer=0)
    p_front["arrange"] = {"kind": "manual", "translation": [-0.12, 1.0, 0.03], "rotation_euler_deg": [0.0, 0.0, 0.0]}
    p_back = _rect_panel("puffer_back", 0.24, 0.28, layer=0)
    p_back["arrange"] = {"kind": "manual", "translation": [-0.12, 1.0, -0.03], "rotation_euler_deg": [0.0, 0.0, 0.0]}

    spec = {
        "schema_version": "2.0",
        "name": "puffer_trim_test",
        "profile": "womens_bunka",
        "fabrics": {},
        "panels": [p_front, p_back],
        "seams": [
            {
                "id": "top_seam",
                "side_m": [{"panel": "puffer_front", "edge": "top"}],
                "side_n": [{"panel": "puffer_back", "edge": "top"}],
                "reverse": "forward",
            },
            {
                "id": "bot_seam",
                "side_m": [{"panel": "puffer_front", "edge": "bottom"}],
                "side_n": [{"panel": "puffer_back", "edge": "bottom"}],
                "reverse": "forward",
            },
            {
                "id": "left_seam",
                "side_m": [{"panel": "puffer_front", "edge": "left"}],
                "side_n": [{"panel": "puffer_back", "edge": "left"}],
                "reverse": "forward",
            },
        ],
        "elastics": [],
        "trims": [
            {
                "kind": "zipper",
                "id": "cf_zip",
                "side_m": [{"panel": "puffer_front", "edge": "right"}],
                "side_n": [{"panel": "puffer_back", "edge": "right"}],
                "pull_progress": 0.8,
            },
            {
                "kind": "piping",
                "id": "hem_pipe",
                "panel": "puffer_front",
                "edge_or_line": "bottom",
                "radius_mm": 3.5,
            },
            {
                "kind": "puckering",
                "id": "side_pucker",
                "panel": "puffer_front",
                "edge_or_line": "left",
                "shrinkage_ratio": 0.92,
            },
            {
                "kind": "button_pair",
                "id": "top_btn",
                "button_panel": "puffer_front",
                "button_uv": [0.12, 0.24],
                "hole_panel": "puffer_back",
                "hole_uv": [0.12, 0.24],
            },
        ],
        "pressure_zones": [
            {
                "id": "down_baffle",
                "panel_ids": ["puffer_front", "puffer_back"],
                "pressure_pa": 180.0,
                "rest_volume_scale": 1.15,
                "volume_compliance": 1e-4,
            }
        ],
        "solver": {"frames": 4, "two_stage_weld": True, "substeps": 2},
    }
    validate_garment_spec_v2(spec)
    out = execute_garment_pipeline(spec, avatar_verts=[], avatar_tris=[], run_wearability_gate=False)
    assert out["result"]["diagnostics"]["contact_overflow_count"] == 0
    assert np.all(np.isfinite(np.asarray(out["result"]["positions_3d"], dtype=np.float32)))

    # Stateful zero-copy NativeGarmentSession verification
    req = {
        "fabrics": {},
        "panels": [p_front, p_back],
        "seams": spec["seams"],
        "elastics": [],
        "trims": spec["trims"],
        "pressure_zones": spec["pressure_zones"],
        "avatar_verts": [],
        "avatar_tris": [],
        "pinned_vertices": [0, 1],
        "frames": 1,
        "two_stage_weld": False,
    }
    with create_solver_session(req) as sess:
        pos0 = sess.positions_view()
        tris = sess.triangles_view()
        uvs = sess.uv_view()
        layers = sess.layers_view()

        assert pos0.flags.writeable is False
        assert pos0.shape == (sess.num_verts, 3)
        assert tris.shape == (sess.num_tris, 3)
        assert uvs.shape == (sess.num_verts, 2)
        assert layers.shape == (sess.num_verts,)

        ptr_before = pos0.ctypes.data
        pos_copy_before = pos0.copy()
        diag1 = sess.step(frames=2, weld_stage=0, inflate_progress=1.0)
        assert diag1["active_backend"] == "cpu_rayon"
        # Same Rust backing buffer updated in-place (zero-copy!)
        assert sess.positions_view().ctypes.data == ptr_before
        assert not np.allclose(pos0, pos_copy_before)

        added = sess.weld(tol_m=0.05, bend_stiff=0.015)
        assert added >= 0
        solid_n = sess.apply_solidify("puffer_front", strength=0.75)
        assert solid_n > 0
        steam_n = sess.apply_steam("puffer_front", u=0.12, v=0.14, radius_m=0.10, relax_strength=0.6)
        assert steam_n > 0


def test_harness_md_cad_4view_som_and_resumable_pipeline(tmp_path: Path) -> None:
    # 1. Harness MD CAD ops + 4-view SoM
    env = TailorCraftEnv(work_dir=tmp_path / "env")
    env.step({"action": "draft_garment", "params": {"template": "bodice_skirt", "overrides": {"particle_distance_mm": 45.0}}})
    r_walk = env.step(
        {
            "action": "edit_panel",
            "params": {
                "panel_id": "bodice_front",
                "op": "walk_edge",
                "args": {"panel_b_id": "bodice_back", "edge_a": "side_right", "edge_b": "side_right"},
            },
        }
    )
    assert "walk_report" in r_walk["observation"]
    r_dxf = env.step({"action": "edit_panel", "params": {"panel_id": "*", "op": "export_aama_dxf"}})
    assert r_dxf["observation"]["panel_count"] == 3
    env.step({"action": "simulate_and_verify", "params": {"frames": 4, "two_stage_weld": True}})
    r_som = env.step({"action": "inspect_diagnostic", "params": {"mode": "fit"}})
    assert r_som["observation"]["views"] == ["2d_pattern", "3d_front", "3d_back", "3d_side"]
    assert Path(r_som["observation"]["png"]).exists()

    # 2. Resumable 7-stage tailor.pipeline state machine with disk checkpoint & SHA-256 verification
    ckpt_dir = tmp_path / "pipeline_ckpt"
    sm = TailorPipelineStateMachine(ckpt_dir)
    sm.run_draft(template="bodice_skirt", particle_distance_mm=45.0)
    sm.run_edit([{"panel_id": "bodice_front", "op": "scale_ease", "args": {"sx": 1.03, "sy": 1.0}}])
    sm.run_arrange()
    sm.run_stitch_stage1(frames=2)

    # Resume from disk checkpoint and finish remaining stages
    sm_resumed = TailorPipelineStateMachine.resume(ckpt_dir)
    assert sm_resumed.completed_stages == ["draft", "edit", "arrange", "stitch_stage1"]
    sm_resumed.run_weld_stage2(frames=4, layer_shock=4.0)
    sm_resumed.run_verify(mode="fit")
    exp_metrics = sm_resumed.run_export()
    assert tuple(sm_resumed.completed_stages) == PIPELINE_STAGES
    assert exp_metrics["newton_schema"] == "nvidia_newton_cloth_handoff_v2"
    assert exp_metrics["zozo_schema"] == "zozo_ppf_contact_config_v1"
    assert Path(exp_metrics["zozo_config"]).exists()
    assert Path(exp_metrics["zozo_obj"]).exists()

    # Tamper detection on SHA-256 checkpoint
    raw = json.loads(sm_resumed.checkpoint_path.read_text(encoding="utf-8"))
    raw["payload"]["current_stage"] = "corrupted_stage"
    sm_resumed.checkpoint_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        TailorPipelineStateMachine.resume(ckpt_dir)
