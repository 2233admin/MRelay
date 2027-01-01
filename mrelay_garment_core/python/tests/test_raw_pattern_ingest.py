"""Live Rust FFI verification suite for Wave 2A Layer L2 `mrelay_garment.ingest`.

Generates realistic, messy synthetic CAD/web/photo test fixtures programmatically
(zero external network calls) and verifies every pipeline end-to-end against Rust FFI
(`heal_dxf`, `promote_to_brep`, `tessellate_brep`, `mesh_panel`, `inspect_mesh_quality`,
`auto_infer_seams`, `check_sewing_lengths`, and `run_pipeline`).
"""

from __future__ import annotations

import ast
import base64
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from mrelay_garment import native
from mrelay_garment.ingest import (
    IngestResult,
    auto_sew_and_audit,
    ingest_dirty_dxf,
    ingest_garmentcode_json,
    ingest_raster_pattern_image,
    ingest_raw_pattern,
    ingest_svg_pattern,
)
from mrelay_garment.pipeline import build_pipeline_request, validate_garment_spec_v2


def _assert_clean_rust_drape(spec: dict[str, Any], frames: int = 4) -> dict[str, Any]:
    """Validate IR v2 schema and execute live Rust drape pipeline asserting 0 NaNs & 0 contact overflows."""
    validate_garment_spec_v2(spec)
    spec_run = dict(spec)
    solver_cfg = dict(spec_run.get("solver") or {})
    solver_cfg["frames"] = frames
    spec_run["solver"] = solver_cfg

    req = build_pipeline_request(spec_run)
    res = native.run_pipeline(req)

    verts = np.asarray(res["positions_3d"], dtype=np.float64)
    tris = np.asarray(res["triangles"], dtype=np.int64)
    assert verts.ndim == 2 and verts.shape[0] > 0 and verts.shape[1] == 3, "Drape returned empty positions_3d"
    assert tris.ndim == 2 and tris.shape[0] > 0 and tris.shape[1] == 3, "Drape returned empty triangles"
    assert np.all(np.isfinite(verts)), "Drape produced non-finite/NaN vertices!"

    diag = dict(res.get("diagnostics") or {})
    overflows = int(diag.get("contact_overflow_count", 0))
    nan_count = int(diag.get("nan_count", 0))
    assert nan_count == 0, f"Drape diagnostics reported {nan_count} NaNs"
    assert overflows == 0, f"Drape reported {overflows} contact overflows"
    return res


def _bbox_wh(loop: list[list[float]]) -> tuple[float, float]:
    xs = [p[0] for p in loop]
    ys = [p[1] for p in loop]
    return max(xs) - min(xs), max(ys) - min(ys)


def _signed_area(loop: list[list[float]]) -> float:
    n = len(loop)
    acc = 0.0
    for i in range(n):
        x0, y0 = loop[i]
        x1, y1 = loop[(i + 1) % n]
        acc += x0 * y1 - x1 * y0
    return 0.5 * acc


def _convex_hull_area(loop: list[list[float]]) -> float:
    pts = sorted({(float(p[0]), float(p[1])) for p in loop})
    if len(pts) < 3:
        return 0.0

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return abs(_signed_area([[p[0], p[1]] for p in hull]))


# ============================================================================
# Test 1: Dirty DXF Ingestion & Auto-Healing
# ============================================================================


def _build_dirty_inches_dxf() -> str:
    """Build a messy non-AAMA inches DXF with:
    - Non-AAMA layers: `OUTLINE_CUT`, `SEW_NET`, `INTERNAL_DART`
    - 2 panels (front & back torso panels, 0.36 m x 0.44 m = 14.1732 in x 17.3228 in)
    - Loose LINE segments on `SEW_NET` with a 1.4 mm (0.055118 in) unclosed gap, duplicate vertex,
      0.2 mm (0.007874 in) micro-edge, and CW winding!
    - Nested outer `OUTLINE_CUT` loop offset by 12 mm (0.47244 in) around the sew loop
    - Internal dart LINE segment on `INTERNAL_DART`
    """
    mm_to_in = 1.0 / 25.4
    lines: list[str] = [
        "0", "SECTION",
        "2", "HEADER",
        "9", "$INSUNITS",
        "70", "1",  # Inches
        "0", "ENDSEC",
        "0", "SECTION",
        "2", "ENTITIES",
    ]

    def add_line(layer: str, x1: float, y1: float, x2: float, y2: float) -> None:
        lines.extend([
            "0", "LINE",
            "8", layer,
            "10", f"{x1:.6f}",
            "20", f"{y1:.6f}",
            "11", f"{x2:.6f}",
            "21", f"{y2:.6f}",
        ])

    def add_cw_lwpoly(layer: str, pts_mm: list[tuple[float, float]]) -> None:
        lines.extend([
            "0", "LWPOLYLINE",
            "8", layer,
            "90", str(len(pts_mm)),
            "70", "1",
        ])
        for x, y in pts_mm:
            lines.extend(["10", f"{x * mm_to_in:.6f}", "20", f"{y * mm_to_in:.6f}"])

    # Panel 1 (Front): centered around x in [0, 360] mm, y in [0, 440] mm
    # Deliberately CW winding + 0.2 mm micro-edge + duplicate vertex + 1.4 mm gap on closing segment!
    sew1_cw_mm = [
        (0.0, 0.0),
        (0.0, 440.0),
        (0.0, 440.0),        # duplicate vertex
        (0.2, 440.0),        # 0.2 mm micro-edge
        (360.0, 440.0),
        (360.0, 0.0),
        (1.4, 0.0),          # 1.4 mm unclosed gap back to (0.0, 0.0)!
    ]
    for i in range(len(sew1_cw_mm) - 1):
        p0 = sew1_cw_mm[i]
        p1 = sew1_cw_mm[i + 1]
        add_line("SEW_NET", p0[0] * mm_to_in, p0[1] * mm_to_in, p1[0] * mm_to_in, p1[1] * mm_to_in)

    # Outer Cut Loop offset by +12 mm on OUTLINE_CUT (CW winding too)
    cut1_cw_mm = [
        (-12.0, -12.0),
        (-12.0, 452.0),
        (372.0, 452.0),
        (372.0, -12.0),
    ]
    add_cw_lwpoly("OUTLINE_CUT", cut1_cw_mm)

    # Internal dart line strictly inside panel 1
    add_line("INTERNAL_DART", 180.0 * mm_to_in, 80.0 * mm_to_in, 180.0 * mm_to_in, 220.0 * mm_to_in)

    # Panel 2 (Back): shifted to x in [500, 860] mm, y in [0, 440] mm (same dimensions so auto-sew pairs cleanly)
    sew2_cw_mm = [
        (500.0, 0.0),
        (500.0, 440.0),
        (860.0, 440.0),
        (860.0, 0.0),
        (501.3, 0.0),  # 1.3 mm unclosed gap
    ]
    for i in range(len(sew2_cw_mm) - 1):
        p0 = sew2_cw_mm[i]
        p1 = sew2_cw_mm[i + 1]
        add_line("SEW_NET", p0[0] * mm_to_in, p0[1] * mm_to_in, p1[0] * mm_to_in, p1[1] * mm_to_in)

    cut2_cw_mm = [
        (488.0, -12.0),
        (488.0, 452.0),
        (872.0, 452.0),
        (872.0, -12.0),
    ]
    add_cw_lwpoly("OUTLINE_CUT", cut2_cw_mm)

    lines.extend(["0", "ENDSEC", "0", "EOF"])
    return "\n".join(lines) + "\n"


def test_1_dirty_dxf_ingest_heal_and_drape() -> None:
    dxf_text = _build_dirty_inches_dxf()
    res = ingest_raw_pattern(dxf_text, fmt="auto", auto_sew=True)

    assert isinstance(res, IngestResult)
    assert res.ok is True
    assert res.source_format == "dxf"
    assert res.panel_count == 2
    assert res.seam_count >= 2

    hr = res.heal_report
    assert abs(float(hr["scale_to_m"]) - 0.0254) < 1e-5, f"Expected inches scale 0.0254, got {hr['scale_to_m']}"
    assert int(hr["closed_gaps"]) >= 1, f"Expected closed_gaps >= 1, got {hr}"
    assert int(hr["separated_cut_sew_count"]) >= 1, f"Expected separated_cut_sew_count >= 1, got {hr}"
    assert int(hr.get("internal_lines_attached", 0)) >= 1, f"Expected internal dart attached, got {hr}"

    # Verify CCW winding, exact meter scale (~0.36 m x 0.44 m), and 0 Ruppert CDT slivers
    mesh_q = hr["mesh_quality"]
    assert mesh_q["all_meshed_ok"] is True
    assert int(mesh_q["sliver_count_lt_10deg"]) == 0, f"Found CDT slivers: {mesh_q}"

    for panel in res.spec["panels"]:
        assert _signed_area(panel["outer_loop"]) > 0.0, f"Panel {panel['id']} is not CCW"
        pw, ph = _bbox_wh(panel["outer_loop"])
        assert abs(pw - 0.36) < 0.005, f"Panel width {pw} m deviates from 0.36 m"
        assert abs(ph - 0.44) < 0.005, f"Panel height {ph} m deviates from 0.44 m"
        assert len(panel.get("cut_loop") or []) >= 4, "Separated cut_loop missing"

    # End-to-end 3D drape via Rust `native.run_pipeline`
    _assert_clean_rust_drape(res.spec, frames=4)


# ============================================================================
# Test 2: SVG Vector Pattern Parsing, Calibration Square & Drape
# ============================================================================


def _build_bodice_svg() -> str:
    """Build a realistic multi-panel SVG with:
    - Nested `<g transform="translate(...) scale(...)">`
    - 10x10 cm calibration square (scale = 2.0 user units / mm -> 200x200 units, inside scale(0.5) -> 100x100 mm)
    - Front bodice & Back bodice (380 mm wide x 480 mm tall)
    - Cubic Bezier armholes (`C`), elliptical arc neckline (`A`), straight shoulders/sides/hem
    - Dashed internal dart line (`stroke-dasharray="5,4"`)
    """
    # Using user units where 1 unit = 2.0 mm before <g transform="scale(0.5)">?
    # Better: root has no physical unit width/height (pure px/user units) so 10x10 cm calibration square drives scale!
    # Let 1 world user unit = 0.5 mm (2.0 user units per mm).
    # Calibration square = 100 mm x 100 mm = 200 x 200 user units.
    # Bodice inside `<g transform="translate(260, 40) scale(2.0)">` uses mm directly in local coordinates!
    # In local mm (SVG Y-down: y=0 top shoulder, y=480 bottom hem, x in [0, 380]):
    #   Hem: (0, 480) -> (380, 480)
    #   Right side seam: (380, 480) -> (380, 220)   [length = 260 mm]
    #   Right armhole (Cubic Bezier C): (380, 220) C (330, 200) (320, 100) (335, 30)
    #   Right shoulder: (335, 30) -> (250, 0)       [length = sqrt(85^2 + 30^2) = 90.14 mm]
    #   Neckline (Elliptical Arc A): (250, 0) A 60 55 0 0 1 130 0  (curves down into bodice!)
    #   Left shoulder: (130, 0) -> (45, 30)         [length = 90.14 mm]
    #   Left armhole (Cubic Bezier C): (45, 30) C (60, 100) (50, 200) (0, 220)
    #   Left side seam: (0, 220) -> (0, 480)        [length = 260 mm]
    front_path = (
        "M 0 480 "
        "L 380 480 "
        "L 380 220 "
        "C 330 200, 320 100, 335 30 "
        "L 250 0 "
        "A 60 55 0 0 1 130 0 "
        "L 45 30 "
        "C 60 100, 50 200, 0 220 "
        "Z"
    )
    # Back bodice has shallower neckline arc (ry=25 instead of 55) and identical side/shoulder lengths
    back_path = (
        "M 0 480 "
        "L 380 480 "
        "L 380 220 "
        "C 330 200, 320 100, 335 30 "
        "L 250 0 "
        "A 60 25 0 0 1 130 0 "
        "L 45 30 "
        "C 60 100, 50 200, 0 220 "
        "Z"
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2000 1100">
  <g id="calibration_group" transform="translate(30, 40)">
    <rect id="calibration_square_10cm" x="0" y="0" width="200" height="200" fill="none" stroke="#000" stroke-width="2"/>
  </g>
  <g id="pattern_pieces" transform="translate(280, 40) scale(2.0)">
    <g id="bodice_front_group" transform="translate(0, 0)">
      <path id="bodice_front" d="{front_path}" fill="none" stroke="#111" stroke-width="1"/>
      <path id="front_waist_dart" d="M 190 420 L 190 250" fill="none" stroke="#666" stroke-dasharray="6,4"/>
    </g>
    <g id="bodice_back_group" transform="translate(440, 0)">
      <path id="bodice_back" d="{back_path}" fill="none" stroke="#111" stroke-width="1"/>
    </g>
  </g>
</svg>
"""


def test_2_svg_vector_pattern_ingest_and_drape() -> None:
    svg_text = _build_bodice_svg()
    res = ingest_raw_pattern(svg_text, fmt="auto", calibration_square_cm=10.0, auto_sew=True)

    assert res.ok is True
    assert res.source_format == "svg"
    assert res.panel_count == 2
    assert res.seam_count >= 2, f"Expected >= 2 auto-sewn seams, got {res.seam_count} ({res.auto_seam_report})"

    hr = res.heal_report
    assert hr["calibration_square_detected"] is True
    assert int(hr["internal_lines_extracted"]) >= 1
    assert hr["mesh_quality"]["all_meshed_ok"] is True
    assert int(hr["mesh_quality"]["sliver_count_lt_10deg"]) == 0

    # Verify dimension accuracy < 1.0% error against true 0.380 m x 0.480 m
    for panel in res.spec["panels"]:
        assert _signed_area(panel["outer_loop"]) > 0.0
        pw, ph = _bbox_wh(panel["outer_loop"])
        w_err_pct = abs(pw - 0.380) / 0.380 * 100.0
        h_err_pct = abs(ph - 0.480) / 0.480 * 100.0
        assert w_err_pct < 1.0, f"SVG width error {w_err_pct:.3f}% >= 1.0% (got {pw:.5f} m)"
        assert h_err_pct < 1.0, f"SVG height error {h_err_pct:.3f}% >= 1.0% (got {ph:.5f} m)"

    # Verify dashed internal dart line was extracted onto the front bodice panel
    front_panel = next(p for p in res.spec["panels"] if "front" in p["id"])
    assert len(front_panel["internal_lines"]) >= 1

    # End-to-end 3D drape via Rust `native.run_pipeline`
    _assert_clean_rust_drape(res.spec, frames=4)


# ============================================================================
# Test 3: GarmentCode / SewFactory JSON Importer & Drape
# ============================================================================


def _build_garmentcode_bodice_json() -> str:
    """Build a canonical ETH Zurich GarmentCodeData v2 JSON bodice (cm units) with:
    - Front & back bodice panels
    - Quadratic curved armholes and curved necklines via GarmentCode relative `[t, offset]` curvature
    - 3D `translation` & `rotation`
    - Exact `stitches` list pairing left/right side seams and left/right shoulder seams (4 seams)
    """
    # Panel vertices in cm (CCW order):
    # v0=( -19, 0) hem-left, v1=(19, 0) hem-right, v2=(19, 26) underarm-right,
    # v3=(16.5, 45) shoulder-outer-right, v4=(8.5, 48) neck-right,
    # v5=(-8.5, 48) neck-left, v6=(-16.5, 45) shoulder-outer-left, v7=(-19, 26) underarm-left
    verts_cm = [
        [-19.0, 0.0],
        [19.0, 0.0],
        [19.0, 26.0],
        [16.5, 45.0],
        [8.5, 48.0],
        [-8.5, 48.0],
        [-16.5, 45.0],
        [-19.0, 26.0],
    ]

    def make_edges(neck_depth: float) -> list[dict[str, Any]]:
        # Edge indices:
        # 0: hem (0->1)
        # 1: side_right (1->2)
        # 2: armhole_right (2->3) curved inward (+offset in left normal direction -> into bodice)
        # 3: shoulder_right (3->4)
        # 4: neckline (4->5) curved downward (+offset in left normal of (-17, 0) -> (0, -17) downward!)
        # 5: shoulder_left (5->6)
        # 6: armhole_left (6->7) curved inward (+offset in left normal of (-2.5, -19) -> (+19, -2.5) inward!)
        # 7: side_left (7->0)
        return [
            {"endpoints": [0, 1]},
            {"endpoints": [1, 2]},
            {"endpoints": [2, 3], "curvature": {"type": "quadratic", "params": [[0.5, 0.22]]}},
            {"endpoints": [3, 4]},
            {"endpoints": [4, 5], "curvature": {"type": "quadratic", "params": [[0.5, neck_depth]]}},
            {"endpoints": [5, 6]},
            {"endpoints": [6, 7], "curvature": {"type": "quadratic", "params": [[0.5, 0.22]]}},
            {"endpoints": [7, 0]},
        ]

    payload = {
        "name": "gc_curved_bodice",
        "pattern": {
            "panels": {
                "top_front": {
                    "vertices": verts_cm,
                    "edges": make_edges(neck_depth=0.35),
                    "translation": [0.0, 100.0, 18.0],
                    "rotation": [0.0, 0.0, 0.0],
                },
                "top_back": {
                    "vertices": verts_cm,
                    "edges": make_edges(neck_depth=0.14),
                    "translation": [0.0, 100.0, -18.0],
                    "rotation": [0.0, 180.0, 0.0],
                },
            },
            "stitches": [
                [{"panel": "top_front", "edge": 1}, {"panel": "top_back", "edge": 7}],
                [{"panel": "top_front", "edge": 7}, {"panel": "top_back", "edge": 1}],
                [{"panel": "top_front", "edge": 3}, {"panel": "top_back", "edge": 5}],
                [{"panel": "top_front", "edge": 5}, {"panel": "top_back", "edge": 3}],
            ],
        },
        "properties": {"units": "cm"},
    }
    return json.dumps(payload)


def test_3_garmentcode_json_ingest_and_drape() -> None:
    gc_json = _build_garmentcode_bodice_json()
    res = ingest_raw_pattern(gc_json, fmt="auto", auto_sew=True)

    assert res.ok is True
    assert res.source_format == "garmentcode"
    assert res.panel_count == 2
    assert res.seam_count == 4, f"Expected exact 4 native stitches, got {res.seam_count}"
    assert res.auto_seam_report["preserved_existing"] is True
    assert res.auto_seam_report["alert_count"] == 0

    hr = res.heal_report
    assert hr["inferred_unit"] == "cm"
    assert abs(float(hr["scale_to_m"]) - 0.01) < 1e-8
    assert int(hr["curve_edge_counts"]["quadratic_bezier"]) == 6  # 2 armholes + 1 neckline per panel
    assert hr["mesh_quality"]["all_meshed_ok"] is True
    assert int(hr["mesh_quality"]["sliver_count_lt_10deg"]) == 0

    # Verify B-Rep curve preservation and physical dimensions (0.38 m x 0.48 m)
    for panel in res.spec["panels"]:
        quad_curves = [ce for ce in panel.get("curve_edges", []) if ce["curve"]["kind"] == "quadratic_bezier"]
        assert len(quad_curves) == 3, f"Expected 3 quadratic Bezier B-Rep curves on {panel['id']}"
        pw, ph = _bbox_wh(panel["outer_loop"])
        assert abs(pw - 0.38) < 0.005
        assert abs(ph - 0.48) < 0.005

    # Clean 3D drape in Rust (0 NaNs, 0 contact overflows)
    _assert_clean_rust_drape(res.spec, frames=4)


# ============================================================================
# Test 4: 2D Paper-Pattern Raster Photo Vectorization
# ============================================================================


def _sample_quad_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    n: int = 24,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for k in range(n + 1):
        t = k / n
        mt = 1.0 - t
        pts.append((mt * mt * p0[0] + 2 * mt * t * p1[0] + t * t * p2[0],
                    mt * mt * p0[1] + 2 * mt * t * p1[1] + t * t * p2[1]))
    return pts


def _build_bodice_polygon_mm(neck_drop_mm: float = 70.0) -> list[tuple[float, float]]:
    """Return a crisp concave bodice outline in mm (width=380 mm, height=480 mm, Y-down local)."""
    pts: list[tuple[float, float]] = [
        (0.0, 480.0),      # bottom-left hem
        (380.0, 480.0),    # bottom-right hem
        (380.0, 220.0),    # right underarm
    ]
    # Concave right armhole curving inward to (325, 30)
    pts.extend(_sample_quad_bezier((380.0, 220.0), (305.0, 145.0), (325.0, 30.0), n=24)[1:])
    # Right shoulder to neckline
    pts.append((255.0, 0.0))
    # Concave neckline dipping down by `neck_drop_mm`
    pts.extend(_sample_quad_bezier((255.0, 0.0), (190.0, neck_drop_mm * 1.8), (125.0, 0.0), n=24)[1:])
    # Left shoulder
    pts.append((55.0, 30.0))
    # Concave left armhole curving inward to (0, 220)
    pts.extend(_sample_quad_bezier((55.0, 30.0), (75.0, 145.0), (0.0, 220.0), n=24)[1:])
    return pts


def _render_synthetic_pattern_png(px_per_mm: float = 2.0, dark_bg: bool = False) -> bytes:
    """Render a crisp synthetic 2D paper-pattern PNG with a 10x10 cm calibration square + 2 concave bodices."""
    # Canvas: 1120 mm x 560 mm -> at 2 px/mm = 2240 x 1120 px
    w_px = int(round(1120.0 * px_per_mm))
    h_px = int(round(560.0 * px_per_mm))
    bg = (25, 28, 32) if dark_bg else (250, 250, 248)
    fg = (242, 240, 235) if dark_bg else (22, 22, 24)

    img = Image.new("RGB", (w_px, h_px), color=bg)
    draw = ImageDraw.Draw(img)

    # 10x10 cm = 100x100 mm calibration square at (30 mm, 40 mm)
    sq_x0 = int(round(30.0 * px_per_mm))
    sq_y0 = int(round(40.0 * px_per_mm))
    sq_side = int(round(100.0 * px_per_mm))
    draw.rectangle([sq_x0, sq_y0, sq_x0 + sq_side - 1, sq_y0 + sq_side - 1], fill=fg)

    # Front bodice (380x480 mm) at x_off = 190 mm, y_off = 40 mm
    front_mm = _build_bodice_polygon_mm(neck_drop_mm=75.0)
    front_px = [(int(round((x + 190.0) * px_per_mm)), int(round((y + 40.0) * px_per_mm))) for x, y in front_mm]
    draw.polygon(front_px, fill=fg)

    # Back bodice (380x480 mm) at x_off = 660 mm, y_off = 40 mm
    back_mm = _build_bodice_polygon_mm(neck_drop_mm=30.0)
    back_px = [(int(round((x + 660.0) * px_per_mm)), int(round((y + 40.0) * px_per_mm))) for x, y in back_mm]
    draw.polygon(back_px, fill=fg)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_4_raster_pattern_photo_vectorize_calibrate_and_mesh() -> None:
    png_bytes = _render_synthetic_pattern_png(px_per_mm=2.0, dark_bg=False)
    res = ingest_raw_pattern(png_bytes, fmt="auto", calibration_square_cm=10.0, auto_sew=True)

    assert res.ok is True
    assert res.source_format == "image"
    assert res.panel_count == 2
    assert res.seam_count >= 2, f"Expected side/shoulder auto-sew >= 2, got {res.seam_count} ({res.auto_seam_report})"

    hr = res.heal_report
    assert hr["calibration_square_detected"] is True
    assert hr["polarity"] == "dark_on_light"
    assert abs(float(hr["px_per_mm"]) - 2.0) / 2.0 < 0.02
    assert hr["mesh_quality"]["all_meshed_ok"] is True
    assert int(hr["mesh_quality"]["sliver_count_lt_10deg"]) == 0

    # Verify physical width & height within < 3.0% of true 0.380 m x 0.480 m AND concavity preserved!
    for panel in res.spec["panels"]:
        loop = panel["outer_loop"]
        assert _signed_area(loop) > 0.0
        pw, ph = _bbox_wh(loop)
        w_err_pct = abs(pw - 0.380) / 0.380 * 100.0
        h_err_pct = abs(ph - 0.480) / 0.480 * 100.0
        assert w_err_pct < 3.0, f"Raster width error {w_err_pct:.2f}% >= 3.0% ({pw:.4f} m)"
        assert h_err_pct < 3.0, f"Raster height error {h_err_pct:.2f}% >= 3.0% ({ph:.4f} m)"

        # Concavity check: bodice with concave neckline & armholes has solidity strictly < 0.96 (NOT convex hull!)
        poly_area = abs(_signed_area(loop))
        hull_area = _convex_hull_area(loop)
        solidity = poly_area / hull_area
        assert solidity < 0.96, f"Panel {panel['id']} looks convex (solidity={solidity:.4f}); concavity lost!"

    # Also verify data URI auto-detection & light-on-dark polarity works cleanly
    dark_png = _render_synthetic_pattern_png(px_per_mm=1.5, dark_bg=True)
    data_uri = "data:image/png;base64," + base64.b64encode(dark_png).decode("ascii")
    res_dark = ingest_raw_pattern(data_uri, fmt="auto", auto_sew=True)
    assert res_dark.ok is True
    assert res_dark.source_format == "image"
    assert res_dark.heal_report["polarity"] == "light_on_dark"
    assert res_dark.heal_report["calibration_square_detected"] is True
    assert res_dark.panel_count == 2

    # End-to-end Rust drape on vectorized raster bodice
    _assert_clean_rust_drape(res.spec, frames=4)


# ============================================================================
# Test 5: Auto-Sew & 25.4 mm Sewing Length Mismatch Alert
# ============================================================================


def test_5_auto_sew_and_25_4mm_length_mismatch_alert() -> None:
    # Front side seam = 400 mm; Back side seam = 435 mm (35 mm longer -> exceeds 25.4 mm MD threshold!)
    spec: dict[str, Any] = {
        "schema_version": "2.0",
        "name": "mismatched_side_seam",
        "profile": "womens_bunka",
        "panels": [
            {
                "id": "front_panel",
                "fabric": "cotton_poplin",
                "outer_loop": [[0.0, 0.0], [0.36, 0.0], [0.36, 0.40], [0.0, 0.40]],
                "named_edges": [
                    {"name": "bottom", "vertex_indices": [0, 1]},
                    {"name": "side_right", "vertex_indices": [1, 2]},
                    {"name": "top", "vertex_indices": [2, 3]},
                    {"name": "side_left", "vertex_indices": [3, 0]},
                ],
                "arrange": {"kind": "bv_wrap", "group": "torso", "h_norm": 0.55, "theta_deg": 0.0},
            },
            {
                "id": "back_panel",
                "fabric": "cotton_poplin",
                "outer_loop": [[0.0, 0.0], [0.36, 0.0], [0.36, 0.435], [0.0, 0.435]],
                "named_edges": [
                    {"name": "bottom", "vertex_indices": [0, 1]},
                    {"name": "side_left", "vertex_indices": [1, 2]},
                    {"name": "top", "vertex_indices": [2, 3]},
                    {"name": "side_right", "vertex_indices": [3, 0]},
                ],
                "arrange": {"kind": "bv_wrap", "group": "torso", "h_norm": 0.55, "theta_deg": 180.0},
            },
        ],
        "seams": [],
    }

    report = auto_sew_and_audit(
        spec,
        length_tol_pct=0.15,
        alert_threshold_mm=25.4,
        replace_existing=True,
    )

    assert report["seam_count"] >= 2
    assert report["has_length_alerts"] is True
    assert report["alert_count"] >= 2, f"Expected alerts on both 35 mm mismatched side seams: {report}"
    assert abs(float(report["threshold_mm"]) - 25.4) < 1e-6
    assert float(report["max_diff_mm"]) >= 34.5, f"Expected ~35 mm mismatch, got {report['max_diff_mm']}"

    for alert in report["length_mismatch_alerts"]:
        assert float(alert["diff_mm"]) > 25.4
        assert abs(float(alert["threshold_mm"]) - 25.4) < 1e-4
        assert "mm" in str(alert["message"]).lower()

    # Also verify `replace_existing=False` preserves explicit seams while auditing them
    existing_count = len(spec["seams"])
    report_preserved = auto_sew_and_audit(
        spec,
        length_tol_pct=0.15,
        alert_threshold_mm=25.4,
        replace_existing=False,
    )
    assert report_preserved["preserved_existing"] is True
    assert report_preserved["seam_count"] == existing_count
    assert report_preserved["has_length_alerts"] is True


# ============================================================================
# Test 6: Strict Layer L2 DAG Isolation AST Audit
# ============================================================================


def test_6_strict_layer_l2_dag_ast_audit() -> None:
    ingest_dir = Path(__file__).resolve().parents[1] / "mrelay_garment" / "ingest"
    py_files = sorted(ingest_dir.glob("*.py"))
    assert len(py_files) == 6, f"Expected 6 files in ingest/, found {[p.name for p in py_files]}"

    forbidden_top = {"document", "agent", "server", "studio", "harness", "blocks"}
    violations: list[str] = []

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    if any(part in forbidden_top for part in parts):
                        violations.append(f"{py_file.name}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                mod_parts = [p for p in mod.split(".") if p]
                if any(part in forbidden_top for part in mod_parts):
                    violations.append(f"{py_file.name}:{node.lineno} from {mod} import ...")
                # Also guard relative `from .. import document` / `from mrelay_garment import blocks`
                if node.level >= 2 or mod == "mrelay_garment":
                    for alias in node.names:
                        if alias.name in forbidden_top:
                            violations.append(f"{py_file.name}:{node.lineno} from {'.' * node.level}{mod} import {alias.name}")

    assert not violations, f"Layer L2 DAG isolation violations detected:\n" + "\n".join(violations)
