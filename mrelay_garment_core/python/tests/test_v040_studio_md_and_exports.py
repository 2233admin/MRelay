"""Comprehensive v0.4.0 tests for MRelay Garment Core MD Core commands,
UV packing, watertight Thick OBJ, zero-dependency OpenUSD (.usda) export,
.mrproj v1.1 persistence, v0.4.0 Studio REST Bridge endpoints, and offline UI audits.
"""

from __future__ import annotations

import ast
import http.client
import json
import math
import re
import sys
import threading
import types
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from mrelay_garment.document import (
    CommandBus,
    GarmentProject,
    MRPROJ_VERSION,
    export_obj_thick,
    export_obj_thin,
    export_openusd_usda,
    export_uv_svg,
    pack_project_uvs,
    parse_obj_mesh,
)
from mrelay_garment.server.app import SERVER_VERSION, STUDIO_DIR, create_server


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------
def _make_simple_avatar_obj() -> str:
    """Build a valid closed-ish cylindrical torso OBJ mesh (Y-up, meters)."""
    lines = ["# Simple test torso avatar"]
    rings = [
        (0.75, 0.16, 0.12),
        (1.00, 0.13, 0.10),
        (1.25, 0.16, 0.11),
        (1.42, 0.17, 0.09),
    ]
    segs = 12
    for y, rx, rz in rings:
        for s in range(segs):
            a = 2.0 * math.pi * s / segs
            lines.append(f"v {rx * math.cos(a):.5f} {y:.5f} {rz * math.sin(a):.5f}")
    for r in range(len(rings) - 1):
        r0 = r * segs + 1
        r1 = (r + 1) * segs + 1
        for s in range(segs):
            ns = (s + 1) % segs
            lines.append(f"f {r0 + s} {r0 + ns} {r1 + ns}")
            lines.append(f"f {r0 + s} {r1 + ns} {r1 + s}")
    return "\n".join(lines) + "\n"


def _parse_obj_topology(obj_text: str) -> tuple[list[tuple[float, float, float]], list[tuple[float, float]], list[tuple[int, int, int]]]:
    verts: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    tris: list[tuple[int, int, int]] = []
    for raw in obj_text.splitlines():
        line = raw.strip()
        if line.startswith("v "):
            p = line.split()
            verts.append((float(p[1]), float(p[2]), float(p[3])))
        elif line.startswith("vt "):
            p = line.split()
            uvs.append((float(p[1]), float(p[2])))
        elif line.startswith("f "):
            idxs = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:]]
            for k in range(1, len(idxs) - 1):
                tris.append((idxs[0], idxs[k], idxs[k + 1]))
    return verts, uvs, tris


class _HttpClient:
    def __init__(self, host: str, port: int) -> None:
        self.host = host
        self.port = port

    def request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=60)
        try:
            req_headers: dict[str, str] = {}
            payload: bytes | None = None
            if isinstance(body, dict):
                payload = json.dumps(body).encode("utf-8")
                req_headers["Content-Type"] = "application/json"
            elif isinstance(body, bytes):
                payload = body
            if headers:
                req_headers.update(headers)
            conn.request(method, path, body=payload, headers=req_headers)
            resp = conn.getresponse()
            raw = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_headers, raw
        finally:
            conn.close()

    def get_json(self, path: str) -> tuple[int, dict[str, str], dict[str, Any]]:
        status, headers, raw = self.request("GET", path)
        return status, headers, json.loads(raw.decode("utf-8"))

    def post_json(
        self,
        path: str,
        body: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        status, headers, raw = self.request("POST", path, body=body)
        return status, headers, json.loads(raw.decode("utf-8"))


@pytest.fixture()
def draped_project() -> tuple[GarmentProject, CommandBus]:
    proj = GarmentProject.from_template(
        "bodice_shirt",
        profile="womens_bunka",
        size="165/88A",
        particle_distance_mm=44.0,
    )
    bus = CommandBus()
    res = bus.execute(
        proj,
        {
            "type": "simulate_drape",
            "solver_paradigm": "avbd_schur_paa",
            "steps": 4,
            "substeps": 3,
            "particle_distance_mm": 44.0,
        },
    )
    assert res.ok
    assert proj.last_drape is not None
    return proj, bus


@pytest.fixture()
def studio_client_v040():
    server = create_server("127.0.0.1", 0, initial_template="bodice_shirt", quiet=True)
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield _HttpClient(host, port), server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# 1. All 15 New CommandBus Commands & History Undo/Redo
# ---------------------------------------------------------------------------
def test_all_15_v040_commands_and_undo_redo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj = GarmentProject.from_template(
        "bodice_shirt",
        profile="womens_bunka",
        size="165/88A",
        particle_distance_mm=44.0,
    )
    bus = CommandBus()
    registered = set(bus.supported_commands())
    expected_15 = {
        "ingest_raw_pattern",
        "import_avatar_obj",
        "set_panel_sim_state",
        "manage_pin",
        "manage_tack",
        "manage_zipper",
        "manage_topstitch",
        "manage_puckering",
        "manage_seam_tape",
        "manage_steam_zone",
        "set_internal_fold",
        "layer_clone",
        "auto_sew",
        "pack_uvs",
        "export_3d_asset",
    }
    assert expected_15 <= registered

    # --- 1. set_panel_sim_state: freeze / strengthen / solidify / press / deactivate / shrinkage / thickness ---
    h0 = proj.state_hash()
    r = bus.execute(proj, {"type": "set_panel_sim_state", "panel_ids": ["bodice_front"], "action": "freeze"})
    assert r.ok
    front = next(p for p in proj.spec["panels"] if p["id"] == "bodice_front")
    assert front["frozen"] is True
    assert bus.execute(proj, {"type": "undo"}).ok
    assert proj.state_hash() == h0
    assert bus.execute(proj, {"type": "redo"}).ok
    front = next(p for p in proj.spec["panels"] if p["id"] == "bodice_front")
    assert front["frozen"] is True

    assert bus.execute(proj, {"type": "set_panel_sim_state", "panel_ids": ["bodice_front"], "action": "unfreeze"}).ok
    assert bus.execute(
        proj,
        {"type": "set_panel_sim_state", "panel_ids": ["bodice_front"], "action": "strengthen", "strengthen_scale": 12.0},
    ).ok
    front = next(p for p in proj.spec["panels"] if p["id"] == "bodice_front")
    assert front["strengthened"] is True and front["strengthen_scale"] == pytest.approx(12.0)

    assert bus.execute(
        proj,
        {"type": "set_panel_sim_state", "panel_ids": ["bodice_front"], "action": "solidify", "solidify_strength": 0.65},
    ).ok
    assert bus.execute(
        proj,
        {"type": "set_panel_sim_state", "panel_ids": ["bodice_front"], "action": "shrinkage", "shrinkage_warp": 0.96, "shrinkage_weft": 0.98},
    ).ok
    assert bus.execute(
        proj,
        {"type": "set_panel_sim_state", "panel_ids": ["bodice_front"], "action": "thickness", "thickness_mm": 2.2},
    ).ok
    assert bus.execute(
        proj,
        {"type": "set_panel_sim_state", "panel_ids": ["bodice_front"], "action": "press"},
    ).ok
    touched_seams = [
        s for s in proj.spec["seams"]
        if any(ref["panel"] == "bodice_front" for ref in s.get("side_m", []) + s.get("side_n", []))
    ]
    assert touched_seams
    for s in touched_seams:
        assert s["seam_line_type"] == "Turned"
        assert s["fold_angle_deg"] == pytest.approx(180.0)
        assert s["fold_strength"] >= 0.8

    assert bus.execute(
        proj,
        {"type": "set_panel_sim_state", "panel_ids": ["bodice_back"], "action": "deactivate", "deactivate_sewing": True},
    ).ok
    back = next(p for p in proj.spec["panels"] if p["id"] == "bodice_back")
    assert back["deactivated"] is True and back["deactivate_sewing"] is True
    assert bus.execute(proj, {"type": "set_panel_sim_state", "panel_ids": ["bodice_back"], "action": "activate"}).ok

    # --- 2. manage_pin (add, move_group, remove, clear) ---
    r_pin = bus.execute(
        proj,
        {
            "type": "manage_pin",
            "op": "add",
            "pin_id": "pin_shoulder",
            "group": "shoulder_grp",
            "panel_id": "bodice_front",
            "uv": [0.5, 0.9],
            "target_xyz": [0.0, 1.35, 0.12],
            "stiffness": 1200.0,
        },
    )
    assert r_pin.ok and len(proj.spec["pins"]) == 1
    r_move = bus.execute(
        proj,
        {"type": "manage_pin", "op": "move_group", "group": "shoulder_grp", "delta_xyz": [0.01, -0.02, 0.0]},
    )
    assert r_move.ok
    assert proj.spec["pins"][0]["target_xyz"] == pytest.approx([0.01, 1.33, 0.12])
    assert bus.execute(proj, {"type": "manage_pin", "op": "remove", "pin_id": "pin_shoulder"}).ok
    assert len(proj.spec["pins"]) == 0
    assert bus.execute(proj, {"type": "manage_pin", "op": "add", "panel_id": "bodice_front", "uv": [0.5, 0.5]}).ok
    assert bus.execute(proj, {"type": "manage_pin", "op": "clear"}).ok
    assert len(proj.spec["pins"]) == 0

    # --- 3. manage_tack (panel_to_panel & panel_to_avatar) ---
    assert bus.execute(
        proj,
        {
            "type": "manage_tack",
            "op": "add",
            "tack_id": "tack_pp",
            "kind": "panel_to_panel",
            "panel_a": "bodice_front",
            "uv_a": [0.5, 0.5],
            "panel_b": "bodice_back",
            "uv_b": [0.5, 0.5],
            "rest_length_mm": 4.0,
        },
    ).ok
    assert bus.execute(
        proj,
        {
            "type": "manage_tack",
            "op": "add",
            "tack_id": "tack_av",
            "kind": "panel_to_avatar",
            "panel_a": "bodice_front",
            "uv_a": [0.5, 0.8],
            "avatar_xyz": [0.0, 1.25, 0.11],
        },
    ).ok
    assert len(proj.spec["tacks"]) == 2
    assert bus.execute(proj, {"type": "manage_tack", "op": "remove", "tack_id": "tack_pp"}).ok
    assert len(proj.spec["tacks"]) == 1
    assert bus.execute(proj, {"type": "manage_tack", "op": "clear"}).ok
    assert len(proj.spec["tacks"]) == 0

    # --- 4. manage_zipper (add, set_open, validation, remove) ---
    assert bus.execute(
        proj,
        {
            "type": "manage_zipper",
            "op": "add",
            "zipper_id": "zip_side",
            "panel_a": "bodice_front",
            "edge_a": "side_right",
            "panel_b": "bodice_back",
            "edge_b": "side_right",
            "open_ratio": 0.25,
            "tape_width_mm": 14.0,
            "teeth_gauge_mm": 5.0,
        },
    ).ok
    assert proj.spec["zippers"][0]["open_ratio"] == pytest.approx(0.25)
    assert bus.execute(proj, {"type": "manage_zipper", "op": "set_open", "zipper_id": "zip_side", "open_ratio": 0.65}).ok
    assert proj.spec["zippers"][0]["open_ratio"] == pytest.approx(0.65)
    with pytest.raises(ValueError):
        bus.execute(proj, {"type": "manage_zipper", "op": "set_open", "zipper_id": "zip_side", "open_ratio": 1.5})

    # --- 5. manage_topstitch (add, scene2d polylines, remove, clear) ---
    assert bus.execute(
        proj,
        {
            "type": "manage_topstitch",
            "op": "add",
            "topstitch_id": "ts_waist",
            "panel_id": "bodice_front",
            "edge_name": "waist",
            "offset_mm": 6.0,
            "stitch_length_mm": 4.0,
            "rows": 2,
            "row_spacing_mm": 3.0,
            "color_hex": "#D97706",
        },
    ).ok
    scene_2d = proj.get_2d_scene()
    assert len(scene_2d["topstitch_polylines"]) >= 1
    assert len(scene_2d["zippers"]) == 1

    # --- 6. manage_puckering ---
    seam_id = proj.spec["seams"][0]["id"]
    assert bus.execute(
        proj,
        {
            "type": "manage_puckering",
            "op": "add",
            "puckering_id": "puck_1",
            "seam_id": seam_id,
            "amplitude_mm": 1.8,
            "wavelength_mm": 14.0,
            "width_mm": 12.0,
        },
    ).ok
    assert len(proj.spec["puckerings"]) == 1

    # --- 7. manage_seam_tape ---
    assert bus.execute(
        proj,
        {
            "type": "manage_seam_tape",
            "op": "add",
            "tape_id": "tape_sh",
            "panel_id": "bodice_front",
            "edge_name": "shoulder_right",
            "stretch_scale": 0.98,
            "width_mm": 8.0,
        },
    ).ok
    assert len(proj.spec["seam_tapes"]) == 1

    # --- 8. manage_steam_zone ---
    assert bus.execute(
        proj,
        {
            "type": "manage_steam_zone",
            "op": "add",
            "zone_id": "steam_chest",
            "panel_id": "bodice_front",
            "center_uv": [0.5, 0.6],
            "radius_mm": 45.0,
            "shrinkage": 0.93,
            "hardness": 0.7,
        },
    ).ok
    assert len(proj.spec["steam_zones"]) == 1

    # --- 9. set_internal_fold (add dart/internal line first, then set fold) ---
    front = next(p for p in proj.spec["panels"] if p["id"] == "bodice_front")
    front.setdefault("internal_lines", []).append(
        {"id": "crease_center", "points_2d": [[0.0, 0.05], [0.0, 0.35]], "fold_angle_deg": 0.0, "fold_strength": 0.0}
    )
    assert bus.execute(
        proj,
        {
            "type": "set_internal_fold",
            "panel_id": "bodice_front",
            "line_name": "crease_center",
            "fold_angle_deg": 150.0,
            "fold_strength": 0.85,
        },
    ).ok
    ln = next(l for l in front["internal_lines"] if l.get("id") == "crease_center")
    assert ln["fold_angle_deg"] == pytest.approx(150.0)
    assert ln["fold_strength"] == pytest.approx(0.85)

    # --- 10. layer_clone (over + sew_perimeter) ---
    n_panels_before = len(proj.spec["panels"])
    n_seams_before = len(proj.spec["seams"])
    r_clone = bus.execute(
        proj,
        {
            "type": "layer_clone",
            "panel_id": "bodice_front",
            "direction": "over",
            "new_panel_id": "bodice_front_lining",
            "sew_perimeter": True,
        },
    )
    assert r_clone.ok
    assert len(proj.spec["panels"]) == n_panels_before + 1
    assert len(proj.spec["seams"]) > n_seams_before
    assert any(p["id"] == "bodice_front_lining" for p in proj.spec["panels"])

    # --- 11. auto_sew ---
    r_auto = bus.execute(proj, {"type": "auto_sew", "length_tol_pct": 15.0, "replace_existing": False})
    assert r_auto.ok
    assert "sewing_length_alerts" in r_auto.data

    # --- 12. pack_uvs ---
    r_uv = bus.execute(proj, {"type": "pack_uvs", "margin": 0.015})
    assert r_uv.ok
    assert 0.0 < r_uv.data["utilization"] <= 1.0
    assert len(r_uv.data["panels"]) == len(proj.spec["panels"])

    # --- 13. import_avatar_obj (+ undo/redo preserves/clears avatar_obj_text) ---
    avatar_obj = _make_simple_avatar_obj()
    with pytest.raises(ValueError):
        bus.execute(proj, {"type": "import_avatar_obj", "obj_text": "not an obj"})
    r_av = bus.execute(proj, {"type": "import_avatar_obj", "obj_text": avatar_obj, "auto_fit_bv": True})
    assert r_av.ok
    assert proj.avatar_obj_text == avatar_obj
    assert proj.spec["avatar"]["auto_fit_bv_from_mesh"] is True
    assert bus.execute(proj, {"type": "undo"}).ok
    assert proj.avatar_obj_text is None
    assert bus.execute(proj, {"type": "redo"}).ok
    assert proj.avatar_obj_text == avatar_obj

    # --- 14. export_3d_asset (requires drape for 3D formats, uv_svg works anytime) ---
    r_uv_svg = bus.execute(
        proj,
        {"type": "export_3d_asset", "format": "uv_svg", "output_path": str(tmp_path / "atlas.svg")},
    )
    assert r_uv_svg.ok
    assert "<svg" in r_uv_svg.data["content"]
    assert "<svg" in (tmp_path / "atlas.svg").read_text(encoding="utf-8")

    # --- 15. ingest_raw_pattern (live DXF fallback AND lazy ingest module delegation) ---
    dxf_res = bus.execute(
        proj,
        {"type": "grade_and_export", "formats": ["dxf"], "output_dir": str(tmp_path / "dxf_out")},
    )
    assert dxf_res.ok
    dxf_content = Path(dxf_res.data["files"]["dxf"][0]["path"]).read_text(encoding="utf-8")
    r_ing = bus.execute(
        proj,
        {
            "type": "ingest_raw_pattern",
            "source": dxf_content,
            "format": "dxf",
            "auto_sew": True,
            "fabric": "wool_melton",
        },
    )
    assert r_ing.ok
    assert len(proj.spec["panels"]) >= 2
    assert "heal_report" in r_ing.data and "auto_seam_report" in r_ing.data

    # Test lazy-import delegation when mrelay_garment.ingest is present
    stub_ingest = types.ModuleType("mrelay_garment.ingest")
    stub_spec = GarmentProject.from_template("bodice_shirt", particle_distance_mm=44.0).spec

    def _fake_ingest_raw_pattern(**kwargs: Any) -> dict[str, Any]:
        return {
            "spec": stub_spec,
            "heal_report": {"healed_loops": 2, "source_format": kwargs.get("format")},
            "auto_seam_report": {"inferred_seams": 4},
        }

    stub_ingest.ingest_raw_pattern = _fake_ingest_raw_pattern  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mrelay_garment.ingest", stub_ingest)
    r_stub = bus.execute(
        proj,
        {"type": "ingest_raw_pattern", "source": "<svg></svg>", "format": "svg", "auto_sew": True},
    )
    assert r_stub.ok
    assert r_stub.data["heal_report"]["healed_loops"] == 2
    assert r_stub.data["auto_seam_report"]["inferred_seams"] == 4


# ---------------------------------------------------------------------------
# 2. Seam Length Alert (>25.4 mm), UV Packing, Thick OBJ & OpenUSD (.usda)
# ---------------------------------------------------------------------------
def test_seam_length_alert_over_25_4mm_in_2d_scene() -> None:
    proj = GarmentProject.from_template("bodice_shirt", particle_distance_mm=44.0)
    bus = CommandBus()
    # Stretch only bodice_front vertically by 25% so side_right differs by > 25.4 mm from bodice_back
    assert bus.execute(
        proj,
        {"type": "adjust_fit", "panel_ids": ["bodice_front"], "scale_u": 1.0, "scale_v": 1.25},
    ).ok
    scene_2d = proj.get_2d_scene()
    alerts = scene_2d["seam_length_alerts"]
    flagged = [a for a in alerts if a.get("alert") or a.get("exceeds_threshold") or float(a.get("diff_mm", 0.0)) > 25.4]
    assert len(flagged) >= 1
    assert any(float(a.get("diff_mm", 0.0)) > 25.4 for a in flagged)


def test_uv_packing_thick_obj_watertight_and_openusd(draped_project: tuple[GarmentProject, CommandBus], tmp_path: Path) -> None:
    proj, bus = draped_project

    # 1. UV Packing in [0, 1]^2
    uv_pack = pack_project_uvs(proj, margin=0.015)
    assert 0.0 < uv_pack["utilization"] <= 1.0
    assert uv_pack["utilization_pct"] == pytest.approx(uv_pack["utilization"] * 100.0, rel=1e-3)
    packed_uvs = uv_pack["packed_vertex_uvs"]
    assert len(packed_uvs) == len(proj.last_drape["vertices"])
    for u, v in packed_uvs:
        assert -1e-6 <= u <= 1.0 + 1e-6
        assert -1e-6 <= v <= 1.0 + 1e-6

    # Verify panel UV rectangles do not overlap
    rects = list(uv_pack["panels"].values())
    assert len(rects) == 2
    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            a, b = rects[i], rects[j]
            sep_x = (a["u_max"] <= b["u_min"] + 1e-6) or (b["u_max"] <= a["u_min"] + 1e-6)
            sep_y = (a["v_max"] <= b["v_min"] + 1e-6) or (b["v_max"] <= a["v_min"] + 1e-6)
            assert sep_x or sep_y, f"Overlapping UV rects: {a} vs {b}"

    # 2. UV Atlas SVG
    svg = export_uv_svg(proj, margin=0.015)
    assert "<svg" in svg and "</svg>" in svg
    assert "bodice_front" in svg and "bodice_back" in svg
    assert "%" in svg

    # 3. Thin OBJ with clean packed 0-1 UVs and panel groups
    thin_obj = export_obj_thin(proj, include_packed_uvs=True)
    v_thin, vt_thin, f_thin = _parse_obj_topology(thin_obj)
    assert len(v_thin) == len(proj.last_drape["vertices"])
    assert len(vt_thin) == len(v_thin)
    assert len(f_thin) == len(proj.last_drape["triangles"])
    assert "g bodice_front" in thin_obj and "g bodice_back" in thin_obj
    assert all(-1e-5 <= u <= 1.0 + 1e-5 and -1e-5 <= v <= 1.0 + 1e-5 for u, v in vt_thin)

    # 4. Watertight Thick OBJ (front + offset back + boundary rim)
    thick_obj = export_obj_thick(proj, thickness_mm=2.0, include_packed_uvs=True)
    v_thk, _vt_thk, f_thk = _parse_obj_topology(thick_obj)
    assert len(v_thk) >= 2 * len(v_thin)
    assert len(f_thk) > 2 * len(f_thin)
    assert "\nvn " in thick_obj
    # Watertight 2-manifold check: every undirected edge belongs to >= 2 triangles (0 open boundary edges)
    edge_counts: Counter[tuple[int, int]] = Counter()
    for a, b, c in f_thk:
        for e0, e1 in ((a, b), (b, c), (c, a)):
            edge_counts[(min(e0, e1), max(e0, e1))] += 1
    open_edges = [e for e, cnt in edge_counts.items() if cnt < 2]
    assert len(open_edges) == 0, f"Thick OBJ has {len(open_edges)} open boundary edges!"

    # 5. OpenUSD (.usda) thin & thick
    usda_thin = export_openusd_usda(proj, thick=False, include_strain_colors=True)
    assert usda_thin.startswith("#usda 1.0")
    assert "metersPerUnit = 1" in usda_thin
    assert 'upAxis = "Y"' in usda_thin
    assert 'defaultPrim = "GarmentRoot"' in usda_thin
    assert 'def Xform "GarmentRoot"' in usda_thin
    assert 'def Mesh "GarmentMesh"' in usda_thin
    assert "point3f[] points =" in usda_thin
    assert "int[] faceVertexCounts =" in usda_thin
    assert "int[] faceVertexIndices =" in usda_thin
    assert "texCoord2f[] primvars:st =" in usda_thin
    assert 'interpolation = "vertex"' in usda_thin
    assert "color3f[] primvars:displayColor =" in usda_thin
    assert 'def GeomSubset "panel_bodice_front"' in usda_thin
    assert 'def GeomSubset "panel_bodice_back"' in usda_thin
    assert 'def Scope "Materials"' in usda_thin
    assert 'uniform token info:id = "UsdPreviewSurface"' in usda_thin
    assert usda_thin.count("{") == usda_thin.count("}")
    assert usda_thin.count("(") == usda_thin.count(")")
    assert usda_thin.count("[") == usda_thin.count("]")

    usda_thick = export_openusd_usda(proj, thick=True, thickness_mm=2.0, include_strain_colors=False)
    assert usda_thick.startswith("#usda 1.0")
    assert len(usda_thick) > len(usda_thin)
    assert usda_thick.count("{") == usda_thick.count("}")

    # 6. export_3d_asset command for all 3D formats
    for fmt, suffix in (("obj_thin", ".obj"), ("obj_thick", "_thick.obj"), ("usda", ".usda")):
        out_p = tmp_path / f"asset{suffix}"
        res = bus.execute(
            proj,
            {"type": "export_3d_asset", "format": fmt, "thickness_mm": 1.6, "output_path": str(out_p)},
        )
        assert res.ok
        assert out_p.is_file() and out_p.stat().st_size > 100


# ---------------------------------------------------------------------------
# 3. .mrproj v1.1 Persistence, v1.0 Compatibility & Live Rust MD Drape
# ---------------------------------------------------------------------------
def test_mrproj_v11_roundtrip_v10_compat_and_live_md_drape(tmp_path: Path) -> None:
    proj = GarmentProject.from_template("bodice_shirt", particle_distance_mm=44.0)
    bus = CommandBus()
    avatar_obj = _make_simple_avatar_obj()
    assert bus.execute(proj, {"type": "import_avatar_obj", "obj_text": avatar_obj, "auto_fit_bv": True}).ok
    assert bus.execute(proj, {"type": "set_panel_sim_state", "panel_ids": ["bodice_front"], "action": "freeze"}).ok
    assert bus.execute(proj, {"type": "manage_pin", "op": "add", "panel_id": "bodice_back", "uv": [0.5, 0.8]}).ok
    assert bus.execute(
        proj,
        {
            "type": "manage_zipper",
            "op": "add",
            "zipper_id": "z1",
            "panel_a": "bodice_front",
            "edge_a": "side_right",
            "panel_b": "bodice_back",
            "edge_b": "side_right",
            "open_ratio": 0.4,
        },
    ).ok

    # Live Rust drape with MD Core states + custom OBJ avatar
    drape_res = bus.execute(
        proj,
        {
            "type": "simulate_drape",
            "solver_paradigm": "avbd_schur_paa",
            "steps": 4,
            "substeps": 2,
            "particle_distance_mm": 44.0,
        },
    )
    assert drape_res.ok
    s3d = proj.get_3d_scene()
    assert s3d is not None
    assert s3d["avatar_obj_loaded"] is True
    assert s3d["panel_states"]["bodice_front"]["frozen"] is True
    assert len(s3d["pins"]) == 1
    assert len(s3d["zippers"]) == 1 and s3d["zippers"][0]["open_ratio"] == pytest.approx(0.4)
    assert all(math.isfinite(c) for v in s3d["vertices"] for c in v)

    # .mrproj v1.1 save & load roundtrip
    mrproj_path = tmp_path / "test_v11.mrproj"
    proj.save_mrproj(mrproj_path)
    raw = json.loads(mrproj_path.read_text(encoding="utf-8"))
    assert raw["format_version"] == MRPROJ_VERSION == "1.1"
    assert raw["avatar_obj_text"] == avatar_obj

    loaded = GarmentProject.load_mrproj(mrproj_path)
    assert loaded.avatar_obj_text == avatar_obj
    assert loaded.state_hash() == proj.state_hash()
    assert loaded.get_2d_scene()["panels"][0]["frozen"] is True

    # Backward compatibility: load a legacy v1.0 .mrproj without avatar_obj_text
    legacy = dict(raw)
    legacy["version"] = "1.0"
    legacy.pop("avatar_obj_text", None)
    legacy_path = tmp_path / "legacy_v10.mrproj"
    legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
    loaded_v10 = GarmentProject.load_mrproj(legacy_path)
    assert loaded_v10.avatar_obj_text is None
    assert len(loaded_v10.spec["panels"]) == 2

    # Sanity check parse_obj_mesh helper
    av_verts, av_tris = parse_obj_mesh(avatar_obj)
    assert len(av_verts) == 48
    assert len(av_tris) == 72


# ---------------------------------------------------------------------------
# 4. REST Bridge v0.4.0 Endpoints
# ---------------------------------------------------------------------------
def test_rest_v040_endpoints(studio_client_v040, monkeypatch: pytest.MonkeyPatch) -> None:
    client, server = studio_client_v040

    # Health reports 0.4.0
    st, _, health = client.get_json("/api/health")
    assert st == 200 and health["version"] == SERVER_VERSION == "0.4.0"

    # POST /api/avatar-obj
    st, _, bad_av = client.post_json("/api/avatar-obj", {"obj_text": "bad"})
    assert st == 400 and bad_av["ok"] is False

    avatar_obj = _make_simple_avatar_obj()
    st, _, ok_av = client.post_json("/api/avatar-obj", {"obj_text": avatar_obj, "auto_fit_bv": True})
    assert st == 200 and ok_av["ok"] is True
    assert ok_av["summary"]["avatar_obj_loaded"] is True

    # GET /api/uv-pack
    st, _, uv_res = client.get_json("/api/uv-pack")
    assert st == 200 and uv_res["ok"] is True
    assert 0.0 < uv_res["utilization"] <= 1.0

    # GET /api/export/uv_svg (works pre-drape)
    st, hdrs, svg_bytes = client.request("GET", "/api/export/uv_svg")
    assert st == 200
    assert hdrs.get("content-type", "").startswith("image/svg+xml")
    assert b"<svg" in svg_bytes

    # Drape then test /api/export/usda & /api/export/obj_thick
    st, _, dr = client.post_json(
        "/api/drape",
        {"solver_paradigm": "avbd_schur_paa", "steps": 3, "substeps": 2, "particle_distance_mm": 44.0},
    )
    assert st == 200 and dr["ok"] is True

    st, hdrs, usda_bytes = client.request("GET", "/api/export/usda?strain=1")
    assert st == 200
    assert ".usda" in hdrs.get("content-disposition", "")
    usda_txt = usda_bytes.decode("utf-8")
    assert usda_txt.startswith("#usda 1.0") and "primvars:displayColor" in usda_txt

    st, hdrs, thick_bytes = client.request("GET", "/api/export/obj_thick?thickness_mm=1.8")
    assert st == 200
    assert "_thick.obj" in hdrs.get("content-disposition", "")
    assert b"\nvn " in thick_bytes and b"\nf " in thick_bytes

    # POST /api/ingest-raw (DXF content)
    st, _, dxf_bytes = client.request("GET", "/api/export/dxf")
    assert st == 200
    st, _, ing_res = client.post_json(
        "/api/ingest-raw",
        {
            "content": dxf_bytes.decode("utf-8"),
            "format": "dxf",
            "auto_sew": True,
            "auto_drape": False,
        },
    )
    assert st == 200 and ing_res["ok"] is True
    assert "heal_report" in ing_res and "auto_seam_report" in ing_res
    assert ing_res["summary"]["panel_count"] >= 2

    # POST /api/image-to-pattern: 400 on missing image
    st, _, err_img = client.post_json("/api/image-to-pattern", {"prompt": "no image"})
    assert st == 400 and err_img["ok"] is False

    # POST /api/image-to-pattern: 503 when GarmentCopilot lacks run_image_to_pattern
    class _CopilotWithoutImg:
        def __init__(self, project, command_bus) -> None:
            self.project = project
            self.command_bus = command_bus

    monkeypatch.setattr(server.session, "_load_copilot_class", lambda: _CopilotWithoutImg)
    server.session._copilot = None
    st, _, unavail = client.post_json(
        "/api/image-to-pattern",
        {"image": "data:image/png;base64,iVBORw0KGgo=", "mode": "auto"},
    )
    assert st == 503 and unavail["ok"] is False

    # POST /api/image-to-pattern: 200 when GarmentCopilot implements run_image_to_pattern
    class _CopilotWithImg:
        def __init__(self, project, command_bus) -> None:
            self.project = project
            self.command_bus = command_bus

        def run_image_to_pattern(self, **kwargs: Any) -> dict[str, Any]:
            self.command_bus.execute(self.project, {"type": "adjust_fit", "waist_delta_cm": -1.0})
            return {
                "ok": True,
                "mode": kwargs.get("mode"),
                "reply": "Generated pattern from image",
                "steps": [{"command": "adjust_fit", "ok": True}],
            }

    monkeypatch.setattr(server.session, "_load_copilot_class", lambda: _CopilotWithImg)
    server.session._copilot = None
    st, _, img_ok = client.post_json(
        "/api/image-to-pattern",
        {"image": "data:image/png;base64,iVBORw0KGgo=", "prompt": "tailored fit", "mode": "garment_photo", "auto_drape": False},
    )
    assert st == 200 and img_ok["ok"] is True
    assert img_ok["turn"]["mode"] == "garment_photo"


# ---------------------------------------------------------------------------
# 5. Offline Zero-CDN Studio UI Audit & Strict DAG Import Purity Audit
# ---------------------------------------------------------------------------
def test_studio_zero_cdn_dom_alignment_and_dag_purity() -> None:
    studio_files = [
        STUDIO_DIR / "index.html",
        STUDIO_DIR / "css" / "studio.css",
        STUDIO_DIR / "js" / "api.js",
        STUDIO_DIR / "js" / "canvas2d.js",
        STUDIO_DIR / "js" / "viewport3d.js",
        STUDIO_DIR / "js" / "copilot.js",
    ]
    for path in studio_files:
        assert path.is_file(), f"Missing Studio file: {path}"
        text = path.read_text(encoding="utf-8")
        # Strict Zero-CDN check: no external http:// or https:// links anywhere in Studio assets
        urls = re.findall(r"https?://[^\s'\"<>)]+", text)
        assert not urls, f"External URL found in {path.name}: {urls}"

    html_text = (STUDIO_DIR / "index.html").read_text(encoding="utf-8")
    # Unique HTML IDs
    html_ids = re.findall(r'\bid="([^"]+)"', html_text)
    dup_ids = [k for k, c in Counter(html_ids).items() if c > 1]
    assert not dup_ids, f"Duplicate HTML IDs in index.html: {dup_ids}"
    html_id_set = set(html_ids)

    # Every getElementById("...") in JS must exist in index.html
    for js_name in ("api.js", "canvas2d.js", "viewport3d.js", "copilot.js"):
        js_text = (STUDIO_DIR / "js" / js_name).read_text(encoding="utf-8")
        # Brace balance sanity
        assert js_text.count("{") == js_text.count("}"), f"Unbalanced braces in {js_name}"
        assert js_text.count("(") == js_text.count(")"), f"Unbalanced parens in {js_name}"
        assert js_text.count("[") == js_text.count("]"), f"Unbalanced brackets in {js_name}"

        referenced_ids = set(re.findall(r'getElementById\(\s*["\']([^"\']+)["\']\s*\)', js_text))
        missing = sorted(referenced_ids - html_id_set)
        assert not missing, f"{js_name} references missing HTML IDs: {missing}"

    # Verify new v0.4.0 export formats and REST paths are wired in Studio
    api_js = (STUDIO_DIR / "js" / "api.js").read_text(encoding="utf-8")
    for ep in ("/api/ingest-raw", "/api/image-to-pattern", "/api/avatar-obj", "/api/uv-pack", "/api/export/"):
        assert ep in api_js, f"Missing endpoint {ep} in api.js"
    for fmt in ('data-export-fmt="usda"', 'data-export-fmt="obj_thick"', 'data-export-fmt="uv_svg"'):
        assert fmt in html_text, f"Missing export menu item {fmt} in index.html"

    # Strict DAG rule: document/ (L2) must NEVER import agent, server, studio, harness, or blocks
    doc_dir = Path("/home/sandbox/workspace/mrelay_garment_core/python/mrelay_garment/document")
    forbidden_roots = {"agent", "server", "studio", "harness", "blocks"}
    for py_file in sorted(doc_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = set(alias.name.split("."))
                    assert not (parts & forbidden_roots), f"DAG violation in {py_file.name}: import {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                parts = set(mod.split("."))
                assert not (parts & forbidden_roots), f"DAG violation in {py_file.name}: from {mod}"
