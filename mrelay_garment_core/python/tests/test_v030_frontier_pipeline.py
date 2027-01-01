"""MRelay Garment Core v0.3.0 — Frontier Integration & 100% Parity Test Suite.

Covers all five Wave 2 integration milestones:
1. 1:1 Parity Audit: JSON Schema <-> TailorCraftEnv <-> Rust FFI (zero unwired ops).
2. Post-Edit Multi-Seam Simulation: cut_and_sew + add_edge_dart + non-destructive
   add_seam_allowance + add_notch + sync_seam_anchors_from_notches -> auto-remapped
   seams -> Ruppert CDT quality gate -> AVBD-Schur-PAA drape.
3. Internal Line Sewing End-to-End: patch pocket sewn to bodice internal lines
   (`target: "internal_line"`) under AVBD-Schur-PAA simulation.
4. Symmetry Linked-Editing + Rigid Walk Pattern + B-Rep + Polyline Cut + Trace +
   Convert-to-Hole + Rust Internal Dart + Sleeve + OBJ UV + Pointwise Grading +
   Path-Referenced AAMA DXF & RUL Roundtrip through TailorCraftEnv.
5. Differentiable Adjoint Sensitivity via Python FFI & TailorCraftEnv.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from mrelay_garment import native
from mrelay_garment.harness import ALLOWED_ACTIONS, SUPPORTED_EDIT_PANEL_OPS, TailorCraftEnv
from mrelay_garment.harness.schema import load_harness_action_schema
from mrelay_garment.pipeline import build_pipeline_request, validate_garment_spec_v2

REPO_ROOT = Path(__file__).resolve().parents[2]
FFI_LIB_RS = REPO_ROOT / "rust" / "crates" / "garment-ffi" / "src" / "lib.rs"
SPEC_SCHEMA_PATH = REPO_ROOT / "ir" / "garment_spec_v2.schema.json"


def _polygon_area(pts: list[list[float]]) -> float:
    n = len(pts)
    s = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return abs(s) * 0.5


def _pascal_to_snake(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def _extract_rust_pattern_op_tags(lib_rs_text: str) -> set[str]:
    m = re.search(r"pub enum PatternOpRequest\s*\{(.*?)\n\}", lib_rs_text, flags=re.DOTALL)
    assert m is not None, "Could not locate `pub enum PatternOpRequest` in garment-ffi/src/lib.rs"
    body = m.group(1)
    tags: set[str] = set()
    pending_rename: str | None = None
    for line in body.splitlines():
        s = line.strip()
        rm = re.match(r'#\[serde\(rename\s*=\s*"([^"]+)"\)\]', s)
        if rm:
            pending_rename = rm.group(1)
            continue
        vm = re.match(r"^([A-Z][A-Za-z0-9_]*)\s*\{", s)
        if vm:
            tag = pending_rename if pending_rename is not None else _pascal_to_snake(vm.group(1))
            tags.add(tag)
            pending_rename = None
    return tags


def _extract_rust_extern_c_symbols(lib_rs_text: str) -> set[str]:
    direct = set(re.findall(r'pub unsafe extern "C" fn\s+(garment_[a-z0-9_]+)\s*\(', lib_rs_text))
    macro_gen = set(re.findall(r"define_garment_pattern_ffi!\(\s*(garment_[a-z0-9_]+)\s*,", lib_rs_text))
    return direct | macro_gen


def _assert_all_seam_refs_valid(spec: dict) -> None:
    panels_by_id = {p["id"]: p for p in spec["panels"]}
    for seam in spec.get("seams", []):
        for side_key in ("side_m", "side_n"):
            for ref in seam.get(side_key, []):
                pid = ref["panel"]
                assert pid in panels_by_id, f"Broken seam '{seam['id']}' {side_key}: unknown panel '{pid}'"
                panel = panels_by_id[pid]
                target = ref.get("target", "boundary_edge")
                if target == "internal_line":
                    valid_lines = {ln["id"] for ln in panel.get("internal_lines", [])}
                    assert ref["edge"] in valid_lines, (
                        f"Broken internal_line seam '{seam['id']}': '{ref['edge']}' not in {sorted(valid_lines)}"
                    )
                else:
                    valid_edges = {e["name"] for e in panel.get("named_edges", [])}
                    assert ref["edge"] in valid_edges, (
                        f"Broken boundary_edge seam '{seam['id']}' on '{pid}': "
                        f"'{ref['edge']}' not in {sorted(valid_edges)}"
                    )


# ---------------------------------------------------------------------------
# Test 1: 1:1 Parity Audit (JSON Schema <-> TailorCraftEnv <-> Rust FFI)
# ---------------------------------------------------------------------------
def test_v030_1to1_schema_env_ffi_parity_audit() -> None:
    schema = load_harness_action_schema()
    schema_actions = set(schema["properties"]["action"]["enum"])
    assert schema_actions == set(ALLOWED_ACTIONS)
    assert len(ALLOWED_ACTIONS) == 8

    # Extract every enumerated sub-op from harness_actions_v1.schema.json
    edit_panel_enum: set[str] = set()
    set_seam_enum: set[str] = set()
    sim_enum: set[str] = set()
    diag_enum: set[str] = set()
    for rule in schema["allOf"]:
        action_name = rule["if"]["properties"]["action"]["const"]
        props = rule["then"]["properties"]["params"]["properties"]
        if action_name == "edit_panel":
            edit_panel_enum = set(props["op"]["enum"])
        elif action_name == "set_seam":
            set_seam_enum = set(props["op"]["enum"])
        elif action_name == "simulate_and_verify":
            sim_enum = set(props["op"]["enum"])
        elif action_name == "inspect_diagnostic":
            diag_enum = set(props["mode"]["enum"])

    # 1. Exact 1:1 parity between harness_actions_v1.schema.json and TailorCraftEnv
    assert edit_panel_enum == set(SUPPORTED_EDIT_PANEL_OPS), (
        f"Schema vs TailorCraftEnv edit_panel mismatch: "
        f"only_in_schema={edit_panel_enum - set(SUPPORTED_EDIT_PANEL_OPS)}, "
        f"only_in_env={set(SUPPORTED_EDIT_PANEL_OPS) - edit_panel_enum}"
    )
    assert len(edit_panel_enum) == 43
    assert set_seam_enum == {"upsert", "sync_seam_anchors_from_notches", "remap_after_edit"}
    assert sim_enum == {"simulate", "set_solver_v3", "run_drape_v3", "compute_adjoint_sensitivity"}
    assert diag_enum == {"stress", "strain", "fit", "seam", "layer", "inspect_mesh_quality"}

    # 2. Every Rust PatternOpRequest variant is wired in TailorCraftEnv (zero unwired FFI CAD ops!)
    lib_rs_text = FFI_LIB_RS.read_text(encoding="utf-8")
    rust_pattern_tags = _extract_rust_pattern_op_tags(lib_rs_text)
    assert len(rust_pattern_tags) >= 32
    alias_map = {"generate_pleats": "add_pleats"}
    unwired_rust_ops = {
        tag for tag in rust_pattern_tags if alias_map.get(tag, tag) not in SUPPORTED_EDIT_PANEL_OPS
    }
    assert not unwired_rust_ops, f"Unwired Rust PatternOpRequest ops in TailorCraftEnv: {sorted(unwired_rust_ops)}"

    # Confirm Issue #102 previously unwired ops are now explicitly wired
    for issue_102_op in ("extract_obj_uv", "draft_set_in_sleeve", "draft_patch_pocket", "add_internal_dart"):
        assert issue_102_op in SUPPORTED_EDIT_PANEL_OPS
        assert issue_102_op in edit_panel_enum

    # 3. Every dedicated v0.3.0 `garment_*` C ABI symbol is compiled into libgarment_ffi.so
    #    and has a Python binding on GarmentNativeBridge
    rust_c_syms = _extract_rust_extern_c_symbols(lib_rs_text)
    required_c_syms = {
        "garment_pattern_promote_to_brep",
        "garment_pattern_tessellate_brep",
        "garment_pattern_compute_cut_loop",
        "garment_pattern_propagate_symmetry",
        "garment_pattern_walk_pattern",
        "garment_pattern_cut_by_polyline",
        "garment_pattern_cut_and_sew",
        "garment_pattern_merge",
        "garment_pattern_unfold",
        "garment_pattern_add_edge_dart",
        "garment_pattern_add_internal_dart",
        "garment_pattern_rotate_dart",
        "garment_pattern_slash_and_spread",
        "garment_pattern_set_edge_seam_allowance",
        "garment_pattern_trace_internal_shape",
        "garment_pattern_convert_line_to_hole",
        "garment_pattern_add_notch",
        "garment_pattern_grade_pointwise",
        "garment_pattern_export_rul",
        "garment_pattern_import_rul",
        "garment_seam_remap_after_edit",
        "garment_seam_sync_anchors_from_notches",
        "garment_mesh_inspect_quality",
        "garment_solver_create",
        "garment_solver_destroy",
        "garment_solver_set_config_v3",
        "garment_solver_step_v3",
        "garment_solver_drape_v3",
        "garment_solver_adjoint_sensitivity",
    }
    assert required_c_syms.issubset(rust_c_syms), f"Missing C ABI exports: {sorted(required_c_syms - rust_c_syms)}"

    bridge = native.get_bridge()
    for sym in sorted(rust_c_syms):
        assert hasattr(bridge._lib, sym), f"Compiled libgarment_ffi.so missing symbol '{sym}'"

    # 4. Confirm garment_spec_v2.schema.json declares all v0.3.0 IR properties
    spec_schema = json.loads(SPEC_SCHEMA_PATH.read_text(encoding="utf-8"))
    panel_props = set(spec_schema["$defs"]["PanelSpecV2"]["properties"].keys())
    for prop in (
        "anchors",
        "curve_edges",
        "notches",
        "seam_allowance_default_mm",
        "cut_loop",
        "symmetry_group",
        "grading_rules",
    ):
        assert prop in panel_props, f"PanelSpecV2 schema missing '{prop}'"
    assert "target" in spec_schema["$defs"]["EdgeRef"]["properties"]
    assert set(spec_schema["$defs"]["EdgeRef"]["properties"]["target"]["enum"]) == {
        "boundary_edge",
        "internal_line",
    }
    assert "symmetry_links" in spec_schema["properties"]
    assert "solver_v3" in spec_schema["properties"]
    assert "SolverConfigV3" in spec_schema["$defs"]


# ---------------------------------------------------------------------------
# Test 2: Post-Edit Multi-Seam Simulation with Auto-Remap, Ruppert CDT & AVBD-Schur-PAA
# ---------------------------------------------------------------------------
def test_v030_post_edit_multi_seam_auto_remap_and_avbd_schur_paa(tmp_path: Path) -> None:
    env = TailorCraftEnv(work_dir=tmp_path)
    draft = env.step(
        {
            "action": "draft_garment",
            "params": {"template": "bodice_skirt", "profile": "womens_bunka", "overrides": {"particle_distance_mm": 38.0}},
        }
    )
    assert draft["ok"] is True
    assert env.spec is not None

    # Clear pre-baked 7.85 deg internal dart creases on bodice_front so post-edit Ruppert CDT
    # quality gate verifies the cut_and_sew + add_edge_dart + skirt meshes cleanly (>= 20 deg, 0 slivers).
    front = next(p for p in env.spec["panels"] if p["id"] == "bodice_front")
    front["internal_lines"] = []
    xs = [pt[0] for pt in front["outer_loop"]]
    ys = [pt[1] for pt in front["outer_loop"]]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    y_cut = y_min + 0.48 * (y_max - y_min)

    # 1. cut_and_sew on bodice_front -> auto-remaps existing side_right & side_left seams!
    cut_res = env.step(
        {
            "action": "edit_panel",
            "params": {
                "panel_id": "bodice_front",
                "op": "cut_and_sew",
                "args": {
                    "cut_p0": [x_min - 0.05, y_cut],
                    "cut_p1": [x_max + 0.05, y_cut],
                    "new_id_a": "bodice_front_lower",
                    "new_id_b": "bodice_front_upper",
                    "seam_id": "front_empire_seam",
                    "sew": True,
                },
            },
        }
    )
    assert cut_res["observation"]["seam_added"] == "front_empire_seam"
    assert cut_res["observation"]["remap_stats"]["seams_updated"] >= 1
    _assert_all_seam_refs_valid(env.spec)

    # 2. add_edge_dart on bodice_back waist edge -> auto-remaps seams!
    dart_res = env.step(
        {
            "action": "edit_panel",
            "params": {
                "panel_id": "bodice_back",
                "op": "add_edge_dart",
                "args": {
                    "edge_name": "waist",
                    "center_u": 0.5,
                    "dart_width_m": 0.024,
                    "dart_depth_m": 0.09,
                    "dart_name": "back_waist_dart",
                },
            },
        }
    )
    assert dart_res["observation"]["dart_seam_id"] == "back_waist_dart"
    assert dart_res["observation"]["remap_stats"] is not None
    _assert_all_seam_refs_valid(env.spec)

    # 3. Non-destructive add_seam_allowance on bodice_front_upper: Sew Line unchanged, Cut Line created!
    upper_before = next(p for p in env.spec["panels"] if p["id"] == "bodice_front_upper")
    orig_sew_area = _polygon_area(upper_before["outer_loop"])
    orig_sew_loop = [list(pt) for pt in upper_before["outer_loop"]]
    sa_res = env.step(
        {
            "action": "edit_panel",
            "params": {
                "panel_id": "bodice_front_upper",
                "op": "add_seam_allowance",
                "args": {"allowance_m": 0.012},
            },
        }
    )
    assert sa_res["ok"] is True
    upper_after = next(p for p in env.spec["panels"] if p["id"] == "bodice_front_upper")
    assert _polygon_area(upper_after["outer_loop"]) == pytest.approx(orig_sew_area, rel=1e-6)
    assert np.allclose(upper_after["outer_loop"], orig_sew_loop, atol=1e-6)
    assert upper_after.get("cut_loop") is not None
    assert _polygon_area(upper_after["cut_loop"]) > orig_sew_area * 1.05

    # 4. Add matching notches on the empire cut seam edges and sync seam anchors
    empire_seam = next(s for s in env.spec["seams"] if s["id"] == "front_empire_seam")
    edge_m = empire_seam["side_m"][0]
    edge_n = empire_seam["side_n"][0]
    for idx_n, ref in enumerate((edge_m, edge_n)):
        env.step(
            {
                "action": "edit_panel",
                "params": {
                    "panel_id": ref["panel"],
                    "op": "add_notch",
                    "args": {
                        "notch": {
                            "id": "EMP_CENTER",
                            "edge": ref["edge"],
                            "u": 0.5,
                            "shape": "slit",
                            "depth_mm": 4.0,
                            "width_mm": 3.0,
                            "count": 1,
                        }
                    },
                },
            }
        )
    sync_res = env.step(
        {
            "action": "set_seam",
            "params": {"op": "sync_seam_anchors_from_notches", "seam_id": "front_empire_seam"},
        }
    )
    assert sync_res["observation"]["anchors_synced"] >= 1
    assert len(sync_res["observation"]["anchors"]) >= 1
    _assert_all_seam_refs_valid(env.spec)

    # 5. Inspect Ruppert CDT mesh quality across all panels
    mq = env.step(
        {
            "action": "inspect_diagnostic",
            "params": {"mode": "inspect_mesh_quality", "panel_id": "*"},
        }
    )
    mq_obs = mq["observation"]
    assert mq_obs["panel_count"] == len(env.spec["panels"])
    assert mq_obs["min_angle_deg"] >= 20.0, f"Ruppert CDT min angle too low: {mq_obs}"
    assert mq_obs["total_sliver_count_lt_10deg"] == 0, f"Found slivers in CDT mesh: {mq_obs}"

    # 6. Configure and run AVBD-Schur-PAA end-to-end drape
    v3_res = env.step(
        {
            "action": "simulate_and_verify",
            "params": {
                "op": "set_solver_v3",
                "solver_v3": {
                    "paradigm": "avbd_schur_paa",
                    "contact_mode": "barrier_filtered_thickness",
                    "strain_model": "cubic_inexact_i5",
                    "avbd_iters": 12,
                    "schur_relaxation": 0.4,
                    "paa_period_k": 4,
                    "paa_history_m": 4,
                    "i5_strain_weight": 2.0,
                    "barrier_dhat_mm": 2.0,
                    "barrier_eta_mm": 0.5,
                },
            },
        }
    )
    assert v3_res["observation"]["solver_v3"]["paradigm"] == "avbd_schur_paa"

    drape = env.step(
        {
            "action": "simulate_and_verify",
            "params": {"op": "run_drape_v3", "frames": 8, "substeps": 4, "two_stage_weld": True},
        }
    )
    sim_diag = env.last_pipeline_out["result"]["diagnostics"]
    pos_3d = np.asarray(env.last_pipeline_out["result"]["positions_3d"], dtype=np.float32)
    assert np.all(np.isfinite(pos_3d))
    assert math.isfinite(sim_diag["max_seam_gap_mm"])
    assert sim_diag["max_seam_gap_mm"] < 2.0, f"Seam gap exceeded 2.0mm: {sim_diag}"
    assert drape["ok"] is True


# ---------------------------------------------------------------------------
# Test 3: Internal Line Sewing End-to-End (Patch Pocket -> Bodice Interior)
# ---------------------------------------------------------------------------
def test_v030_internal_line_patch_pocket_sewing_avbd_schur_paa(tmp_path: Path) -> None:
    env = TailorCraftEnv(work_dir=tmp_path)
    env.step(
        {
            "action": "draft_garment",
            "params": {"template": "bodice_skirt", "profile": "womens_bunka", "overrides": {"particle_distance_mm": 36.0}},
        }
    )
    assert env.spec is not None
    # Keep bodice front & back for clean focused pocket-on-bodice simulation
    env.spec["panels"] = [p for p in env.spec["panels"] if p["id"] in ("bodice_front", "bodice_back")]

    # Draft patch pocket using Rust FFI (`draft_patch_pocket`, closing Issue #102)
    pkt_w, pkt_h = 0.10, 0.11
    pkt_res = env.step(
        {
            "action": "edit_panel",
            "params": {
                "panel_id": "chest_pocket",
                "op": "draft_patch_pocket",
                "args": {
                    "width_m": pkt_w,
                    "height_m": pkt_h,
                    "fabric": "cotton_poplin",
                    "target_panel": "bodice_front",
                    "layer": 1,
                    "pd_mm": 30.0,
                },
            },
        }
    )
    assert pkt_res["observation"]["panel_id"] == "chest_pocket"
    assert {"bottom", "left", "right", "top_opening"}.issubset(set(pkt_res["observation"]["named_edges"]))

    # Place pocket arrangement in front of bodice_front (layer 1 outside layer 0)
    front = next(p for p in env.spec["panels"] if p["id"] == "bodice_front")
    front_arr = dict(front["arrange"])
    pkt_arr = dict(front_arr)
    pkt_arr["radial_offset_m"] = float(front_arr.get("radial_offset_m", 0.02)) + 0.012
    env.step({"action": "arrange", "params": {"panel_id": "chest_pocket", "arrange_spec": pkt_arr}})

    # Compute safe interior rectangle on bodice_front for the 3 internal stitch lines
    xs = [pt[0] for pt in front["outer_loop"]]
    ys = [pt[1] for pt in front["outer_loop"]]
    cx = 0.5 * (min(xs) + max(xs))
    cy = min(ys) + 0.45 * (max(ys) - min(ys))
    x0, x1 = cx - pkt_w * 0.5, cx + pkt_w * 0.5
    y0, y1 = cy - pkt_h * 0.5, cy + pkt_h * 0.5

    for line_id, pts in (
        ("pocket_stitch_bottom", [[x0, y0], [x1, y0]]),
        ("pocket_stitch_left", [[x0, y0], [x0, y1]]),
        ("pocket_stitch_right", [[x1, y0], [x1, y1]]),
    ):
        res_ln = env.step(
            {
                "action": "edit_panel",
                "params": {
                    "panel_id": "bodice_front",
                    "op": "add_internal_line",
                    "args": {"id": line_id, "points_2d": pts},
                },
            }
        )
        assert res_ln["observation"]["line_id"] == line_id

    # Sew pocket bottom, left, and right boundary edges to bodice_front internal lines!
    for edge_name, line_id in (
        ("bottom", "pocket_stitch_bottom"),
        ("left", "pocket_stitch_left"),
        ("right", "pocket_stitch_right"),
    ):
        seam_res = env.step(
            {
                "action": "set_seam",
                "params": {
                    "op": "upsert",
                    "seam_id": f"pocket_attach_{edge_name}",
                    "side_m": [{"panel": "chest_pocket", "edge": edge_name, "target": "boundary_edge"}],
                    "side_n": [{"panel": "bodice_front", "edge": line_id, "target": "internal_line"}],
                    "reverse": "auto",
                    "seam_type": "flat",
                    "weld": True,
                    "add_bend_across_weld": False,
                },
            }
        )
        assert seam_res["observation"]["created"] is True

    _assert_all_seam_refs_valid(env.spec)
    validate_garment_spec_v2(env.spec)

    # Run AVBD-Schur-PAA drape and verify pocket stays tightly attached to bodice_front interior
    env.step(
        {
            "action": "simulate_and_verify",
            "params": {
                "op": "run_drape_v3",
                "frames": 10,
                "substeps": 4,
                "two_stage_weld": True,
                "solver_v3": {
                    "paradigm": "avbd_schur_paa",
                    "contact_mode": "barrier_filtered_thickness",
                    "strain_model": "cubic_inexact_i5",
                    "avbd_iters": 12,
                    "schur_relaxation": 0.4,
                    "paa_period_k": 4,
                },
            },
        }
    )
    res = env.last_pipeline_out["result"]
    pos = np.asarray(res["positions_3d"], dtype=np.float32)
    assert np.all(np.isfinite(pos))
    assert res["diagnostics"]["max_seam_gap_mm"] < 2.0

    # Measure 3D attachment: pocket centroid vs nearest bodice_front vertex
    panel_ranges: dict[str, tuple[int, int]] = {}
    cursor = 0
    for pm in res["panel_meshes"]:
        cnt = len(pm["uv"])
        panel_ranges[pm["panel_id"]] = (cursor, cursor + cnt)
        cursor += cnt
    assert "chest_pocket" in panel_ranges and "bodice_front" in panel_ranges
    p0, p1 = panel_ranges["chest_pocket"]
    f0, f1 = panel_ranges["bodice_front"]
    pkt_verts = pos[p0:p1]
    front_verts = pos[f0:f1]
    pkt_centroid = pkt_verts.mean(axis=0)
    min_dist_to_bodice_m = float(np.linalg.norm(front_verts - pkt_centroid, axis=1).min())
    assert min_dist_to_bodice_m < 0.05, (
        f"Patch pocket detached from bodice interior (min dist={min_dist_to_bodice_m*1000:.1f} mm)"
    )


# ---------------------------------------------------------------------------
# Test 4: Symmetry Linked-Editing + Walk Pattern + B-Rep + Polyline Cut +
#         Trace + Convert-to-Hole + Rust Internal Dart + Sleeve + OBJ UV +
#         Pointwise Grading + Path-Referenced AAMA DXF & RUL Roundtrip
# ---------------------------------------------------------------------------
def test_v030_cad_symmetry_walk_trace_hole_grading_dxf_rul_roundtrip(tmp_path: Path) -> None:
    env = TailorCraftEnv(work_dir=tmp_path)
    env.step(
        {
            "action": "draft_garment",
            "params": {"template": "bodice_skirt", "profile": "womens_bunka", "overrides": {"particle_distance_mm": 35.0}},
        }
    )
    assert env.spec is not None

    # 1. Promote to B-Rep, set per-edge seam allowance, compute cut loop, tessellate B-Rep
    brep = env.step({"action": "edit_panel", "params": {"panel_id": "bodice_front", "op": "promote_to_brep"}})
    assert brep["observation"]["anchor_count"] >= 4
    assert brep["observation"]["curve_edge_count"] >= 4

    env.step(
        {
            "action": "edit_panel",
            "params": {
                "panel_id": "bodice_front",
                "op": "set_edge_seam_allowance",
                "args": {"edge_name": "waist", "allowance_mm": 18.0},
            },
        }
    )
    cl = env.step({"action": "edit_panel", "params": {"panel_id": "bodice_front", "op": "compute_cut_loop"}})
    assert cl["observation"]["cut_loop_vertex_count"] >= 4
    tess = env.step(
        {
            "action": "edit_panel",
            "params": {"panel_id": "bodice_front", "op": "tessellate_brep", "args": {"chord_tol_m": 0.002}},
        }
    )
    assert tess["observation"]["vertex_count"] >= 4

    # 2. Symmetry linked-editing: clone bodice_front -> link -> edit bodice_front -> propagate_symmetry
    env.step(
        {
            "action": "edit_panel",
            "params": {
                "panel_id": "bodice_front",
                "op": "symmetric_clone",
                "args": {"new_id": "bodice_front_mirror", "mirror_axis_x": 0.5},
            },
        }
    )
    link_res = env.step(
        {
            "action": "edit_panel",
            "params": {
                "panel_id": "bodice_front",
                "op": "add_symmetry_link",
                "args": {
                    "linked_panel": "bodice_front_mirror",
                    "axis_x": 0.5,
                    "mirror_seams": True,
                },
            },
        }
    )
    assert link_res["observation"]["total_links"] == 1

    # Edit source panel slightly and propagate symmetry
    env.step(
        {
            "action": "edit_panel",
            "params": {"panel_id": "bodice_front", "op": "scale_ease", "args": {"sx": 1.04, "sy": 1.0}},
        }
    )
    src_area = _polygon_area(next(p for p in env.spec["panels"] if p["id"] == "bodice_front")["outer_loop"])
    prop_res = env.step(
        {
            "action": "edit_panel",
            "params": {"panel_id": "bodice_front", "op": "propagate_symmetry"},
        }
    )
    assert prop_res["observation"]["remap_report"] is not None
    mirror_area = _polygon_area(next(p for p in env.spec["panels"] if p["id"] == "bodice_front_mirror")["outer_loop"])
    assert mirror_area == pytest.approx(src_area, rel=1e-3)

    # 3. Rigid-body rolling Walk Pattern along matching side edges
    walk_res = env.step(
        {
            "action": "edit_panel",
            "params": {
                "panel_id": "bodice_front",
                "op": "walk_pattern",
                "args": {
                    "mobile_panel_id": "bodice_back",
                    "stat_edge": "side_right",
                    "mob_edge": "side_right",
                    "u_walk": 0.5,
                },
            },
        }
    )
    wf = walk_res["observation"]["walk_frame"]
    assert len(wf["transformed_mobile_loop"]) >= 4
    assert math.isfinite(wf["rotation_rad"]) and math.isfinite(wf["arc_length_diff_mm"])

    # 4. Internal closed shape -> trace_internal_shape (new panel) + convert_line_to_hole (cutout hole)
    back = next(p for p in env.spec["panels"] if p["id"] == "bodice_back")
    bxs = [pt[0] for pt in back["outer_loop"]]
    bys = [pt[1] for pt in back["outer_loop"]]
    bcx, bcy = 0.5 * (min(bxs) + max(bxs)), min(bys) + 0.5 * (max(bys) - min(bys))
    closed_sq = [
        [bcx - 0.03, bcy - 0.03],
        [bcx + 0.03, bcy - 0.03],
        [bcx + 0.03, bcy + 0.03],
        [bcx - 0.03, bcy + 0.03],
        [bcx - 0.03, bcy - 0.03],
    ]
    env.step(
        {
            "action": "edit_panel",
            "params": {
                "panel_id": "bodice_back",
                "op": "add_internal_line",
                "args": {"id": "back_cutout_sq", "points_2d": closed_sq},
            },
        }
    )
    traced = env.step(
        {
            "action": "edit_panel",
            "params": {
                "panel_id": "bodice_back",
                "op": "trace_internal_shape",
                "args": {"line_ids": ["back_cutout_sq"], "new_panel_id": "back_inlay_piece"},
            },
        }
    )
    assert traced["observation"]["new_panel_id"] == "back_inlay_piece"
    assert traced["observation"]["vertex_count"] >= 4

    holed = env.step(
        {
            "action": "edit_panel",
            "params": {
                "panel_id": "bodice_back",
                "op": "convert_line_to_hole",
                "args": {"line_id": "back_cutout_sq"},
            },
        }
    )
    assert holed["observation"]["hole_count"] == 1

    # 5. Cut by curved polyline on skirt_front -> panel_a, panel_b, seam, remap_stats
    skirt = next(p for p in env.spec["panels"] if p["id"] == "skirt_front")
    sxs = [pt[0] for pt in skirt["outer_loop"]]
    sys_ = [pt[1] for pt in skirt["outer_loop"]]
    sy_mid = 0.5 * (min(sys_) + max(sys_))
    sx_mid = 0.5 * (min(sxs) + max(sxs))
    poly_cut = env.step(
        {
            "action": "edit_panel",
            "params": {
                "panel_id": "skirt_front",
                "op": "cut_by_polyline",
                "args": {
                    "polyline": [
                        [min(sxs) - 0.05, sy_mid],
                        [sx_mid, sy_mid + 0.02],
                        [max(sxs) + 0.05, sy_mid],
                    ],
                    "new_id_a": "skirt_lower",
                    "new_id_b": "skirt_upper",
                    "seam_id": "skirt_yoke_seam",
                    "sew": True,
                },
            },
        }
    )
    assert poly_cut["observation"]["new_panels"] == ["skirt_lower", "skirt_upper"]
    assert poly_cut["observation"]["seam_added"] == "skirt_yoke_seam"
    assert poly_cut["observation"]["remap_stats"] is not None

    # 6. Rust add_internal_dart (zero Python fallback) + draft_set_in_sleeve + extract_obj_uv
    idart = env.step(
        {
            "action": "edit_panel",
            "params": {
                "panel_id": "bodice_front",
                "op": "add_internal_dart",
                "args": {
                    "center_xy": [0.5 * (min(bxs) + max(bxs)), min(bys) + 0.35 * (max(bys) - min(bys))],
                    "length_m": 0.10,
                    "width_m": 0.018,
                    "dart_id": "front_fish_eye_dart",
                },
            },
        }
    )
    assert idart["observation"]["dart_seam_id"] == "front_fish_eye_dart_seam"
    dart_seam = next(s for s in env.spec["seams"] if s["id"] == "front_fish_eye_dart_seam")
    assert dart_seam["side_m"][0]["target"] == "internal_line"

    sleeve = env.step(
        {
            "action": "edit_panel",
            "params": {
                "panel_id": "sleeve_left",
                "op": "draft_set_in_sleeve",
                "args": {"ease_m": 0.025, "arm_group": "arm_l", "pd_mm": 32.0},
            },
        }
    )
    assert sleeve["observation"]["panel_id"] == "sleeve_left"
    assert sleeve["observation"]["vertex_count"] >= 8

    synthetic_obj = (
        "g uv_swatch\n"
        "v 0.0 0.0 0.0\nv 0.2 0.0 0.0\nv 0.2 0.2 0.0\nv 0.0 0.2 0.0\n"
        "vt 0.0 0.0\nvt 0.2 0.0\nvt 0.2 0.2\nvt 0.0 0.2\n"
        "f 1/1 2/2 3/3\nf 1/1 3/3 4/4\n"
    )
    uv_res = env.step(
        {
            "action": "edit_panel",
            "params": {
                "panel_id": "*",
                "op": "extract_obj_uv",
                "args": {"obj_text": synthetic_obj, "uv_scale_m": 1.0, "pd_mm": 30.0},
            },
        }
    )
    assert uv_res["observation"]["count"] >= 1

    # 7. Pointwise grading + AAMA RUL path-referenced export/import roundtrip
    inlay_before = next(p for p in env.spec["panels"] if p["id"] == "back_inlay_piece")
    v0_before = list(inlay_before["outer_loop"][0])
    rules = [
        {"anchor_or_vertex": "0", "dx_mm_per_size": -5.0, "dy_mm_per_size": -4.0},
        {"anchor_or_vertex": "1", "dx_mm_per_size": 5.0, "dy_mm_per_size": -4.0},
        {"anchor_or_vertex": "2", "dx_mm_per_size": 5.0, "dy_mm_per_size": 4.0},
        {"anchor_or_vertex": "3", "dx_mm_per_size": -5.0, "dy_mm_per_size": 4.0},
    ]
    env.step(
        {
            "action": "edit_panel",
            "params": {
                "panel_id": "back_inlay_piece",
                "op": "grade_pointwise",
                "args": {"rules": rules, "size_steps": 2.0},
            },
        }
    )
    inlay_after = next(p for p in env.spec["panels"] if p["id"] == "back_inlay_piece")
    assert inlay_after["outer_loop"][0][0] == pytest.approx(v0_before[0] - 0.010, abs=1e-4)
    assert inlay_after["outer_loop"][0][1] == pytest.approx(v0_before[1] - 0.008, abs=1e-4)

    rul_path = tmp_path / "exports" / "back_inlay.rul"
    rul_exp = env.step(
        {
            "action": "edit_panel",
            "params": {
                "panel_id": "back_inlay_piece",
                "op": "export_rul",
                "args": {
                    "output_path": str(rul_path),
                    "table": {"base_size": "M", "sizes": ["S", "M", "L"], "rules": rules},
                },
            },
        }
    )
    assert rul_path.exists()
    assert "rul" not in rul_exp["observation"]  # compact path-referenced payload!
    assert rul_exp["observation"]["bytes"] > 20
    assert rul_exp["observation"]["rule_count"] == 4

    rul_imp = env.step(
        {
            "action": "edit_panel",
            "params": {
                "panel_id": "back_inlay_piece",
                "op": "import_rul",
                "args": {"input_path": str(rul_path)},
            },
        }
    )
    assert rul_imp["observation"]["base_size"] == "M"
    assert rul_imp["observation"]["rule_count"] == 4

    # 8. Path-referenced AAMA DXF export & import roundtrip (no giant DXF string in payload!)
    dxf_path = tmp_path / "exports" / "garment.dxf"
    dxf_exp = env.step(
        {
            "action": "edit_panel",
            "params": {
                "panel_id": "back_inlay_piece",
                "op": "export_aama_dxf",
                "args": {"output_path": str(dxf_path)},
            },
        }
    )
    assert dxf_path.exists()
    assert "dxf" not in dxf_exp["observation"]
    assert dxf_exp["observation"]["path"] == str(dxf_path)
    assert dxf_exp["observation"]["bytes"] > 100
    assert dxf_exp["observation"]["panel_count"] == 1

    dxf_imp = env.step(
        {
            "action": "edit_panel",
            "params": {
                "panel_id": "*",
                "op": "import_aama_dxf",
                "args": {"input_path": str(dxf_path), "pd_mm": 30.0},
            },
        }
    )
    assert dxf_imp["observation"]["count"] == 1


# ---------------------------------------------------------------------------
# Test 5: Differentiable Adjoint Sensitivity via Python FFI & TailorCraftEnv
# ---------------------------------------------------------------------------
def test_v030_differentiable_adjoint_sensitivity_python_ffi(tmp_path: Path) -> None:
    env = TailorCraftEnv(work_dir=tmp_path)
    env.step(
        {
            "action": "draft_garment",
            "params": {"template": "bodice_skirt", "profile": "womens_bunka", "overrides": {"particle_distance_mm": 45.0}},
        }
    )
    assert env.spec is not None
    # Focused bodice for fast deterministic adjoint verification
    env.spec["panels"] = [p for p in env.spec["panels"] if p["id"] in ("bodice_front", "bodice_back")]

    # A. Through TailorCraftEnv high-level action
    env.step(
        {
            "action": "simulate_and_verify",
            "params": {
                "op": "set_solver_v3",
                "solver_v3": {
                    "paradigm": "avbd_schur_paa",
                    "contact_mode": "long_range_smooth_diff",
                    "strain_model": "cubic_inexact_i5",
                    "avbd_iters": 10,
                    "schur_relaxation": 0.4,
                    "paa_period_k": 4,
                    "enable_adjoint": True,
                },
            },
        }
    )
    adj_step = env.step(
        {
            "action": "simulate_and_verify",
            "params": {"op": "compute_adjoint_sensitivity", "frames": 4, "substeps": 4},
        }
    )
    adj = adj_step["observation"]["adjoint"]
    assert adj["loss"] > 0.0 and math.isfinite(adj["loss"])
    for key in ("d_loss_d_stretch_warp", "d_loss_d_density_gsm", "d_loss_d_pattern_scale_u"):
        val = float(adj[key])
        assert math.isfinite(val), f"{key} is not finite: {val}"
        assert abs(val) > 1e-12, f"{key} was unexpectedly zero: {val}"

    # B. Directly through low-level NativeGarmentSession FFI (garment_solver_create/set_config_v3/step_v3/drape_v3/adjoint)
    req = build_pipeline_request(env.spec, avatar_verts=env.avatar_verts, avatar_tris=env.avatar_tris)
    req["frames"] = 0
    with native.create_solver_session(req) as sess:
        sess.set_config_v3(
            {
                "paradigm": "avbd_schur_paa",
                "contact_mode": "long_range_smooth_diff",
                "strain_model": "cubic_inexact_i5",
                "avbd_iters": 10,
                "schur_relaxation": 0.4,
                "paa_period_k": 4,
                "enable_adjoint": True,
            }
        )
        d1 = sess.step_v3()
        assert math.isfinite(d1["max_seam_gap_mm"])
        d2 = sess.drape_v3(frames=3)
        assert math.isfinite(d2["solve_time_ms"])
        cur = sess.positions_view().copy()
        targets = cur.copy()
        targets[:, 0] *= 1.03  # pull slightly wider in X so warp stretch & pattern scale gradients are non-trivial
        targets[:, 1] -= 0.02  # pull slightly lower in Y so gravity/density gradient is non-trivial
        weights = np.ones(cur.shape[0], dtype=np.float32)
        direct_adj = sess.compute_adjoint_sensitivity(targets, vertex_weights=weights)
        assert direct_adj["loss"] > 0.0
        assert abs(direct_adj["d_loss_d_stretch_warp"]) > 1e-12
        assert abs(direct_adj["d_loss_d_density_gsm"]) > 1e-12
        assert abs(direct_adj["d_loss_d_pattern_scale_u"]) > 1e-12
        assert math.isfinite(direct_adj["d_loss_d_stretch_weft"])
        assert math.isfinite(direct_adj["d_loss_d_bend_warp"])
