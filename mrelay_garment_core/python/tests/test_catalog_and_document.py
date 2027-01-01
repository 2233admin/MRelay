"""Comprehensive unit & Rust FFI integration tests for decoupled `catalog/` and `document/` layers (v0.3.5)."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

import mrelay_garment
from mrelay_garment import blocks, catalog, document
from mrelay_garment.catalog import (
    CN_STANDARD_SIZES,
    DRAFTING_PROFILES,
    OUTFIT_TEMPLATES,
    SIZE_GRADE_SCALE,
    BodyMeasurements,
    build_template_garment,
    list_templates,
    resolve_measurements,
    wearability_gate,
)
from mrelay_garment.document import (
    SUPPORTED_COMMAND_TYPES,
    SUPPORTED_EDIT_PANEL_OPS,
    CommandBus,
    CommandResult,
    GarmentProject,
    HistoryStack,
    canonical_state_hash,
)
from mrelay_garment.harness.env import SUPPORTED_EDIT_PANEL_OPS as HARNESS_EDIT_PANEL_OPS
from mrelay_garment.pipeline import validate_garment_spec_v2

PKG_ROOT = Path(__file__).resolve().parents[1] / "mrelay_garment"


def _polygon_area(pts: list[list[float]]) -> float:
    area = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def _assert_all_seam_refs_valid(spec: dict) -> None:
    panel_map = {p["id"]: p for p in spec["panels"]}
    for s in spec.get("seams", []):
        for side in ("side_m", "side_n"):
            for ref in s[side]:
                pid = ref["panel"]
                assert pid in panel_map, f"Seam {s['id']} references missing panel '{pid}'"
                p = panel_map[pid]
                target = ref.get("target", "boundary_edge")
                if target == "internal_line":
                    il_ids = {ln["id"] for ln in p.get("internal_lines", [])}
                    assert ref["edge"] in il_ids, f"Seam {s['id']} references missing internal_line '{ref['edge']}' on '{pid}'"
                else:
                    edge_names = {e["name"] for e in p.get("named_edges", [])}
                    assert ref["edge"] in edge_names, f"Seam {s['id']} references missing edge '{ref['edge']}' on '{pid}'"


# ---------------------------------------------------------------------------
# 1. Strict DAG Import Isolation & Backward-Compatible Facade
# ---------------------------------------------------------------------------
def test_strict_dag_import_isolation_and_blocks_facade() -> None:
    def imported_modules(py_path: Path) -> set[str]:
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        mods: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mods.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    mods.add(node.module)
        return mods

    for path in (PKG_ROOT / "catalog").glob("*.py"):
        mods = imported_modules(path)
        for bad in ("document", "harness", "agent", "server", "studio"):
            assert not any(bad in m.split(".") for m in mods), (
                f"catalog/{path.name} violates DAG by importing '{bad}': {mods}"
            )

    for path in (PKG_ROOT / "document").glob("*.py"):
        mods = imported_modules(path)
        for bad in ("harness", "agent", "server", "studio"):
            assert not any(bad in m.split(".") for m in mods), (
                f"document/{path.name} violates DAG by importing '{bad}': {mods}"
            )

    # Top-level exports and backward-compatible blocks.py facade identity
    assert mrelay_garment.catalog is catalog
    assert mrelay_garment.document is document
    assert blocks.BodyMeasurements is BodyMeasurements
    assert blocks.DRAFTING_PROFILES is DRAFTING_PROFILES
    assert blocks.SIZE_GRADE_SCALE is SIZE_GRADE_SCALE
    assert blocks.CN_STANDARD_SIZES is CN_STANDARD_SIZES
    assert blocks.wearability_gate is wearability_gate
    assert SUPPORTED_EDIT_PANEL_OPS == HARNESS_EDIT_PANEL_OPS
    assert len(SUPPORTED_EDIT_PANEL_OPS) == 43


# ---------------------------------------------------------------------------
# 2. Measurements & CN Standard Size Resolution
# ---------------------------------------------------------------------------
def test_cn_standard_sizes_and_resolve_measurements() -> None:
    expected_women = {"155/80A", "160/84A", "165/88A", "170/92A", "175/96A"}
    expected_men = {"170/88A", "175/92A", "180/96A", "185/100A"}
    assert expected_women.issubset(set(CN_STANDARD_SIZES.keys()))
    assert expected_men.issubset(set(CN_STANDARD_SIZES.keys()))

    # Exact CN standard code
    b_165 = resolve_measurements("165/88A", profile="womens_bunka")
    assert b_165.height == pytest.approx(1.65, abs=1e-4)
    assert b_165.bust == pytest.approx(0.88, abs=1e-4)

    # Dynamic CN code (165/84A and hyphenated 160-84A)
    b_dyn = resolve_measurements("165/84A", profile="womens_bunka")
    assert b_dyn.height == pytest.approx(1.65, abs=1e-4)
    assert b_dyn.bust == pytest.approx(0.84, abs=1e-4)
    assert b_dyn.waist < b_dyn.bust

    b_hy = resolve_measurements("160-84A", profile="womens_bunka")
    assert b_hy == CN_STANDARD_SIZES["160/84A"]

    # Alpha XS..XL scaling
    b_xs = resolve_measurements("XS", profile="womens_bunka")
    b_xl = resolve_measurements("XL", profile="womens_bunka")
    assert b_xl.bust > b_xs.bust * 1.25
    assert b_xl.height > b_xs.height

    # cm and m overrides
    b_ov = resolve_measurements("165/88A", overrides={"bust": 92.0, "waist_cm": 70.0, "hip": 0.97})
    assert b_ov.bust == pytest.approx(0.92, abs=1e-4)
    assert b_ov.waist == pytest.approx(0.70, abs=1e-4)
    assert b_ov.hip == pytest.approx(0.97, abs=1e-4)

    with pytest.raises(ValueError):
        resolve_measurements("NOT_A_SIZE")


# ---------------------------------------------------------------------------
# 3. All 6 Outfit Templates Drape Cleanly Through Rust FFI
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("template", list(OUTFIT_TEMPLATES))
def test_all_six_outfit_templates_drape_through_rust_ffi(template: str) -> None:
    assert len(list_templates()) >= 6
    spec = build_template_garment(template, profile="womens_bunka", size="M", particle_distance_mm=44.0)
    validate_garment_spec_v2(spec)
    assert "panels" in spec and len(spec["panels"]) >= 2
    assert "seams" in spec and len(spec["seams"]) >= 2
    assert "fabrics" in spec and isinstance(spec["fabrics"], dict)
    assert "avatar" in spec and isinstance(spec["avatar"], dict)
    assert "solver" in spec and isinstance(spec["solver"], dict)
    _assert_all_seam_refs_valid(spec)

    w = wearability_gate(spec)
    assert w["passed"] is True, f"Wearability gate failed for {template}: {w}"

    proj = GarmentProject.from_template(template, profile="womens_bunka", size="M", particle_distance_mm=44.0)
    assert proj.get_3d_scene() is None

    bus = CommandBus()
    res = bus.execute(
        proj,
        {
            "type": "simulate_drape",
            "steps": 4,
            "substeps": 3,
        },
    )
    assert isinstance(res, CommandResult)
    assert res.ok is True
    assert res.stage == 5

    scene_3d = proj.get_3d_scene()
    assert scene_3d is not None
    verts = np.asarray(scene_3d["vertices"], dtype=np.float32)
    tris = np.asarray(scene_3d["triangles"], dtype=np.int32)
    strain = np.asarray(scene_3d["strain_per_vertex"], dtype=np.float32)
    assert verts.ndim == 2 and verts.shape[1] == 3 and verts.shape[0] > 20
    assert tris.ndim == 2 and tris.shape[1] == 3 and tris.shape[0] > 10
    assert strain.shape == (verts.shape[0],)
    assert np.all(np.isfinite(verts))
    assert np.all(np.isfinite(strain))
    assert scene_3d["avatar_mesh"] is not None
    assert len(scene_3d["avatar_mesh"]["vertices"]) > 50

    diag = scene_3d["diagnostics"]
    assert int(diag["layer_inversions"]) == 0
    assert int(diag["contact_overflow_count"]) == 0
    assert math.isfinite(float(diag["max_seam_gap_mm"]))
    assert float(diag["max_seam_gap_mm"]) < 2.0, f"Seam gap too large for {template}: {diag}"


def test_simulate_drape_supports_xpbd_legacy_paradigm() -> None:
    proj = GarmentProject.from_template("bodice_shirt", particle_distance_mm=44.0)
    bus = CommandBus()
    res = bus.execute(
        proj,
        {
            "type": "simulate_drape",
            "solver_paradigm": "xpbd_legacy",
            "steps": 4,
            "substeps": 3,
        },
    )
    assert res.ok is True
    assert res.data["solver_paradigm"] == "xpbd_legacy"
    scene_3d = proj.get_3d_scene()
    assert scene_3d is not None
    assert scene_3d["solver_paradigm"] == "xpbd_legacy"
    assert np.all(np.isfinite(np.asarray(scene_3d["vertices"], dtype=np.float32)))


# ---------------------------------------------------------------------------
# 4. Fit Adjustment, Non-Destructive Seam Allowance, Walk Edges, Notches & Seams
# ---------------------------------------------------------------------------
def test_adjust_fit_seam_allowance_walk_edges_notches_and_remapping() -> None:
    proj = GarmentProject.from_template("bodice_shirt", size="165/88A", particle_distance_mm=38.0)
    bus = CommandBus()

    # Stage 1: set_avatar
    r_av = bus.execute(proj, {"type": "set_avatar", "profile": "womens_bunka", "size": "165/84A"})
    assert r_av.ok and r_av.stage == 1
    assert proj.body.bust == pytest.approx(0.84, abs=1e-4)

    # Stage 3: adjust_fit (increase bust +4cm and length +3cm)
    front_before = proj.get_panel("bodice_front")
    w_before = max(p[0] for p in front_before["outer_loop"]) - min(p[0] for p in front_before["outer_loop"])
    h_before = max(p[1] for p in front_before["outer_loop"]) - min(p[1] for p in front_before["outer_loop"])

    r_fit = bus.execute(
        proj,
        {"type": "adjust_fit", "bust_delta_cm": 4.0, "length_delta_cm": 3.0},
    )
    assert r_fit.ok and r_fit.data["modified_count"] == 2
    front_after = proj.get_panel("bodice_front")
    w_after = max(p[0] for p in front_after["outer_loop"]) - min(p[0] for p in front_after["outer_loop"])
    h_after = max(p[1] for p in front_after["outer_loop"]) - min(p[1] for p in front_after["outer_loop"])
    assert w_after > w_before + 0.015
    assert h_after == pytest.approx(h_before + 0.03, abs=2e-3)

    # Stage 3: set_seam_allowance (non-destructive Cut vs Sew!)
    sew_loop_before = [list(pt) for pt in front_after["outer_loop"]]
    sew_area_before = _polygon_area(sew_loop_before)
    r_sa = bus.execute(
        proj,
        {
            "type": "set_seam_allowance",
            "panel_ids": ["bodice_front"],
            "default_mm": 12.0,
            "edge_overrides": {"waist": 20.0},
        },
    )
    assert r_sa.ok
    front_sa = proj.get_panel("bodice_front")
    # Sew line (`outer_loop`) must remain identical while `cut_loop` expands
    assert np.allclose(front_sa["outer_loop"], sew_loop_before, atol=1e-6)
    assert front_sa.get("cut_loop") is not None
    assert _polygon_area(front_sa["cut_loop"]) > sew_area_before * 1.05

    # Verify get_2d_scene exposes cut_loop, curve_edges, notches, color-indexed seams, bbox
    scene_2d = proj.get_2d_scene()
    front_2d = next(p for p in scene_2d["panels"] if p["id"] == "bodice_front")
    assert front_2d["cut_loop"] is not None and len(front_2d["cut_loop"]) >= 4
    assert len(front_2d["curve_edges"]) >= 4
    assert len(scene_2d["seams"]) == len(proj.spec["seams"])
    assert all("color_index" in s and "color_hex" in s for s in scene_2d["seams"])
    assert scene_2d["bbox"]["width"] > 0.1

    # Stage 3: walk_edges
    r_walk = bus.execute(
        proj,
        {
            "type": "walk_edges",
            "panel_a": "bodice_front",
            "edge_a": "side_right",
            "panel_b": "bodice_back",
            "edge_b": "side_right",
            "u_walk": 0.5,
        },
    )
    assert r_walk.ok
    assert "walk_report" in r_walk.data and "walk_frame" in r_walk.data
    assert math.isfinite(float(r_walk.data["walk_frame"]["arc_length_diff_mm"]))
    assert len(r_walk.data["walk_frame"]["transformed_mobile_loop"]) >= 4

    # Stage 3 & 4: add_notch + manage_seam (sync_notches, reverse, add, remove)
    r_n1 = bus.execute(
        proj,
        {"type": "add_notch", "panel_id": "bodice_front", "edge_name": "side_right", "t": 0.5, "shape": "v_notch", "notch_id": "SR_MID"},
    )
    r_n2 = bus.execute(
        proj,
        {"type": "add_notch", "panel_id": "bodice_back", "edge_name": "side_right", "t": 0.5, "shape": "v_notch", "notch_id": "SR_MID"},
    )
    assert r_n1.ok and r_n2.ok
    r_sync = bus.execute(proj, {"type": "manage_seam", "op": "sync_notches", "seam_id": "side_right"})
    assert r_sync.ok and r_sync.data["anchors_synced"] >= 1

    r_rev = bus.execute(proj, {"type": "manage_seam", "op": "reverse", "seam_id": "side_right"})
    assert r_rev.ok and r_rev.data["reverse"] == "forward"
    bus.execute(proj, {"type": "manage_seam", "op": "reverse", "seam_id": "side_right", "reverse": "reversed"})

    # Stage 3: edit_panel structural cut_and_sew -> automatic Rust seam topology remap!
    ys = [p[1] for p in proj.get_panel("bodice_front")["outer_loop"]]
    y_mid = 0.5 * (min(ys) + max(ys))
    r_cut = bus.execute(
        proj,
        {
            "type": "edit_panel",
            "panel_id": "bodice_front",
            "op": "cut_and_sew",
            "args": {
                "cut_p0": [-0.5, y_mid],
                "cut_p1": [0.5, y_mid],
                "new_id_a": "bodice_front_lower",
                "new_id_b": "bodice_front_upper",
                "seam_id": "front_yoke_seam",
                "sew": True,
            },
        },
    )
    assert r_cut.ok
    assert r_cut.remap_report is not None
    assert r_cut.remap_report["seams_updated"] >= 1
    assert "bodice_front_lower" in proj.panel_ids() and "bodice_front_upper" in proj.panel_ids()
    _assert_all_seam_refs_valid(proj.spec)


# ---------------------------------------------------------------------------
# 5. Patch Pocket Component with Auto Internal-Line Sewing + Drape + Diagnostics
# ---------------------------------------------------------------------------
def test_add_component_patch_pocket_internal_line_sewing_and_diagnostics() -> None:
    proj = GarmentProject.from_template("bodice_shirt", particle_distance_mm=38.0)
    # Clear pre-baked 7.85 deg waist dart creases on bodice_front so Ruppert CDT quality
    # directly tests the 3 pocket internal stitch lines (>= 20 deg, 0 slivers).
    proj.get_panel("bodice_front")["internal_lines"] = []
    bus = CommandBus()

    r_pkt = bus.execute(
        proj,
        {
            "type": "add_component",
            "component": "patch_pocket",
            "target_panel": "bodice_front",
            "panel_id": "chest_pocket",
            "width_m": 0.10,
            "height_m": 0.11,
        },
    )
    assert r_pkt.ok
    assert "chest_pocket" in proj.panel_ids()
    assert len(r_pkt.data["internal_lines_added"]) == 3
    assert len(r_pkt.data["seams_added"]) == 3

    # Verify all 3 pocket seams use internal_line target on bodice_front
    pkt_seams = [s for s in proj.spec["seams"] if s["id"] in set(r_pkt.data["seams_added"])]
    assert len(pkt_seams) == 3
    for s in pkt_seams:
        assert s["side_m"][0]["panel"] == "chest_pocket"
        assert s["side_m"][0]["target"] == "boundary_edge"
        assert s["side_n"][0]["panel"] == "bodice_front"
        assert s["side_n"][0]["target"] == "internal_line"
    _assert_all_seam_refs_valid(proj.spec)

    # Also test assign_fabric, arrange_panel, collar, sleeve, dart, pleats
    r_fab = bus.execute(proj, {"type": "assign_fabric", "panel_ids": ["chest_pocket"], "fabric": "denim_12oz"})
    assert r_fab.ok and proj.get_panel("chest_pocket")["fabric"] == "denim_12oz"

    r_arr = bus.execute(
        proj,
        {"type": "arrange_panel", "panel_id": "chest_pocket", "arrange": {"offset_mm": 22.0}, "merge": True},
    )
    assert r_arr.ok and proj.get_panel("chest_pocket")["arrange"]["offset_mm"] == 22.0

    # Drape pocket + bodice via AVBD-Schur-PAA
    r_drape = bus.execute(proj, {"type": "simulate_drape", "solver_paradigm": "avbd_schur_paa", "steps": 6, "substeps": 4})
    assert r_drape.ok
    assert float(r_drape.data["diagnostics"]["max_seam_gap_mm"]) < 2.5

    # Inspect diagnostics (Ruppert CDT mesh quality + wearability + drape)
    r_diag = bus.execute(proj, {"type": "inspect_diagnostics", "include_mesh_quality": True, "include_wearability": True})
    assert r_diag.ok and r_diag.stage == 6
    assert r_diag.data["mesh_quality"]["panel_count"] == 3
    assert r_diag.data["mesh_quality"]["min_angle_deg"] >= 20.0
    assert r_diag.data["mesh_quality"]["total_sliver_count_lt_10deg"] == 0
    assert r_diag.data["wearability"]["passed"] is True
    assert r_diag.data["drape"] is not None

    # Additional add_component styles (collar, sleeve, dart, pleats)
    assert bus.execute(proj, {"type": "add_component", "component": "collar", "style": "lapel", "target_panel": "bodice_front"}).ok
    assert bus.execute(proj, {"type": "add_component", "component": "sleeve", "style": "set_in", "side": "left"}).ok
    assert bus.execute(proj, {"type": "add_component", "component": "dart", "kind": "edge", "target_panel": "bodice_back", "edge_name": "waist"}).ok
    assert bus.execute(proj, {"type": "add_component", "component": "pleats", "panel_id": "pleat_swatch", "pleat_type": "box", "pleat_count": 3}).ok
    _assert_all_seam_refs_valid(proj.spec)


# ---------------------------------------------------------------------------
# 6. HistoryStack Undo/Redo/SHA-256 Bit-Exact Rollback + .mrproj Roundtrip
# ---------------------------------------------------------------------------
def test_undo_redo_bit_exact_sha256_rollback_and_mrproj_roundtrip(tmp_path: Path) -> None:
    proj = GarmentProject.from_template("bodice_shirt", particle_distance_mm=42.0)
    bus = CommandBus()

    h0 = proj.state_hash()
    assert h0 == canonical_state_hash(proj.spec)
    assert proj.history.cursor == 0
    assert not proj.history.can_undo

    # Edit 1: assign silk_satin
    r1 = bus.execute(proj, {"type": "assign_fabric", "panel_ids": ["bodice_front"], "fabric": "silk_satin"})
    h1 = r1.state_hash
    assert h1 != h0 and proj.history.cursor == 1

    # Edit 2: adjust fit
    r2 = bus.execute(proj, {"type": "adjust_fit", "bust_delta_cm": 3.0})
    h2 = r2.state_hash
    assert h2 != h1 and proj.history.cursor == 2

    # Edit 3: add seam allowance
    r3 = bus.execute(proj, {"type": "set_seam_allowance", "panel_ids": ["bodice_front"], "default_mm": 10.0})
    h3 = r3.state_hash
    assert h3 != h2 and proj.history.cursor == 3

    # Undo twice -> bit-exact h1
    u1 = bus.execute(proj, {"type": "undo"})
    assert u1.state_hash == h2
    u2 = bus.execute(proj, {"type": "undo"})
    assert u2.state_hash == h1
    assert proj.state_hash() == h1
    assert proj.history.can_redo is True

    # Redo once -> bit-exact h2
    re1 = bus.execute(proj, {"type": "redo"})
    assert re1.state_hash == h2 and proj.state_hash() == h2

    # Rollback by SHA-256 prefix back to h0
    rb0 = bus.execute(proj, {"type": "rollback", "state_hash": h0[:12]})
    assert rb0.state_hash == h0
    assert proj.state_hash() == h0
    assert proj.get_panel("bodice_front")["fabric"] == "cotton_poplin"

    # Rollback by index back to h3
    rb3 = bus.execute(proj, {"type": "rollback", "index": 3})
    assert rb3.state_hash == h3 and proj.state_hash() == h3

    # Save & reload `.mrproj` and verify bit-exact state + history restoration
    mrproj_path = tmp_path / "studio_session.mrproj"
    save_info = proj.save_mrproj(mrproj_path)
    assert mrproj_path.exists()
    assert save_info["bytes"] > 200
    assert save_info["state_hash"] == h3

    reloaded = GarmentProject.load_mrproj(mrproj_path)
    assert reloaded.state_hash() == h3
    assert reloaded.profile == proj.profile
    assert reloaded.body == proj.body
    assert reloaded.history.cursor == proj.history.cursor
    assert len(reloaded.history) == len(proj.history)
    # Undo works on reloaded project too!
    bus.execute(reloaded, {"type": "rollback", "index": 0})
    assert reloaded.state_hash() == h0

    # Direct HistoryStack branch truncation test
    hs = HistoryStack()
    hs.push({"v": 1}, "s1")
    hs.push({"v": 2}, "s2")
    hs.push({"v": 3}, "s3")
    hs.undo()
    hs.push({"v": 20}, "branch")
    assert len(hs) == 3
    assert not hs.can_redo
    assert hs.current_spec() == {"v": 20}


# ---------------------------------------------------------------------------
# 7. Grade & Export (DXF + RUL + OBJ + .mrproj + spec_json) & Import Roundtrip
# ---------------------------------------------------------------------------
def test_grade_and_export_dxf_rul_obj_mrproj_and_import_roundtrip(tmp_path: Path) -> None:
    proj = GarmentProject.from_template("bodice_shirt", particle_distance_mm=44.0)
    bus = CommandBus()

    # Add seam allowance so exported DXF contains Layer 1 Cut + Layer 14 Sew
    bus.execute(proj, {"type": "set_seam_allowance", "panel_ids": "*", "default_mm": 10.0})
    bus.execute(proj, {"type": "simulate_drape", "solver_paradigm": "avbd_schur_paa", "steps": 3, "substeps": 3})

    export_dir = tmp_path / "production_deliverables"
    r_exp = bus.execute(
        proj,
        {
            "type": "grade_and_export",
            "sizes": ["S", "M", "L"],
            "formats": ["dxf", "rul", "obj", "mrproj", "spec_json"],
            "output_dir": str(export_dir),
        },
    )
    assert r_exp.ok and r_exp.stage == 7
    files = r_exp.data["files"]
    assert len(files["dxf"]) == 3
    assert len(files["rul"]) == 2
    assert len(files["obj"]) == 1
    assert len(files["mrproj"]) == 1
    assert len(files["spec_json"]) == 3

    for fmt_list in files.values():
        for entry in fmt_list:
            p = Path(entry["path"])
            assert p.exists() and p.stat().st_size > 20

    # Verify OBJ has vertices, UVs, and faces
    obj_text = Path(files["obj"][0]["path"]).read_text(encoding="utf-8")
    assert "\nv " in obj_text or obj_text.startswith("#")
    assert "\nvt " in obj_text
    assert "\nf " in obj_text

    # Verify DXF/RUL/OBJ import_pattern roundtrip into a fresh project
    proj2 = GarmentProject.from_template("bodice_shirt", particle_distance_mm=44.0)
    before_panels = len(proj2.panel_ids())

    r_imp_dxf = bus.execute(
        proj2,
        {"type": "import_pattern", "format": "dxf", "content_or_path": files["dxf"][1]["path"]},
    )
    assert r_imp_dxf.ok and r_imp_dxf.data["count"] >= 2
    assert len(proj2.panel_ids()) >= before_panels + 2

    r_imp_rul = bus.execute(
        proj2,
        {"type": "import_pattern", "format": "rul", "content_or_path": files["rul"][0]["path"], "panel_id": "bodice_front"},
    )
    assert r_imp_rul.ok and r_imp_rul.data["rule_count"] >= 4
    assert len(proj2.get_panel("bodice_front").get("grading_rules", [])) >= 4

    synthetic_obj = (
        "g imported_uv_piece\n"
        "v 0.0 0.0 0.0\nv 0.25 0.0 0.0\nv 0.25 0.25 0.0\nv 0.0 0.25 0.0\n"
        "vt 0.0 0.0\nvt 0.25 0.0\nvt 0.25 0.25\nvt 0.0 0.25\n"
        "f 1/1 2/2 3/3\nf 1/1 3/3 4/4\n"
    )
    r_imp_obj = bus.execute(
        proj2,
        {"type": "import_pattern", "format": "obj", "content_or_path": synthetic_obj},
    )
    assert r_imp_obj.ok and r_imp_obj.data["count"] >= 1
    assert len(SUPPORTED_COMMAND_TYPES) >= 16
