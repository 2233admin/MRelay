"""Real-world SVG vector pattern parser (Seamly2D / Valentina / Illustrator / PDF-to-SVG).

Strict DAG Layer L2 (`ingest`): uses stdlib `xml.etree.ElementTree`, `mrelay_garment.native`,
`mrelay_garment.catalog`, and `.auto_sew` (zero external XML/SVG dependencies).
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mrelay_garment import native
from mrelay_garment.catalog.measurements import BodyMeasurements

from .auto_sew import (
    IngestResult,
    assemble_garment_spec_v2,
    assign_default_arrangements,
    assign_semantic_named_edges_2d,
    auto_sew_and_audit,
    dist_2d,
    heal_polygon_2d,
    make_unique_id,
    point_in_polygon_2d,
    point_to_polygon_boundary_dist_2d,
    polygon_bbox,
    sanitize_panel_id,
    signed_area_2d,
    validate_panels_mesh_quality,
)

# Physical unit conversion to millimeters (CSS/SVG 96 DPI standard)
_UNIT_TO_MM: dict[str, float] = {
    "mm": 1.0,
    "cm": 10.0,
    "m": 1000.0,
    "in": 25.4,
    "pt": 25.4 / 72.0,
    "pc": 25.4 / 6.0,
    "px": 25.4 / 96.0,
    "": 25.4 / 96.0,
}

_LEN_RE = re.compile(r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*([a-zA-Z%]*)\s*$")
_TRANSFORM_RE = re.compile(r"([a-zA-Z]+)\s*\(([^)]*)\)")
_NUM_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_PATH_TOKEN_RE = re.compile(
    r"([MmLlHhVvCcSsQqTtAaZz])|([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
)


# ============================================================================
# 2D Affine Transform Helpers (3x3 represented as 6-tuple (a, b, c, d, e, f))
# x' = a*x + c*y + e,  y' = b*x + d*y + f
# ============================================================================

Matrix2D = tuple[float, float, float, float, float, float]
_IDENTITY: Matrix2D = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _mat_mul(m1: Matrix2D, m2: Matrix2D) -> Matrix2D:
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def _mat_apply(m: Matrix2D, x: float, y: float) -> tuple[float, float]:
    a, b, c, d, e, f = m
    return (a * x + c * y + e, b * x + d * y + f)


def _parse_transform(attr: str | None) -> Matrix2D:
    if not attr:
        return _IDENTITY
    mat = _IDENTITY
    for m in _TRANSFORM_RE.finditer(attr):
        op = m.group(1).strip().lower()
        nums = [float(x) for x in _NUM_RE.findall(m.group(2))]
        if op == "translate" and nums:
            tx = nums[0]
            ty = nums[1] if len(nums) > 1 else 0.0
            mat = _mat_mul(mat, (1.0, 0.0, 0.0, 1.0, tx, ty))
        elif op == "scale" and nums:
            sx = nums[0]
            sy = nums[1] if len(nums) > 1 else sx
            mat = _mat_mul(mat, (sx, 0.0, 0.0, sy, 0.0, 0.0))
        elif op == "rotate" and nums:
            ang = math.radians(nums[0])
            ca, sa = math.cos(ang), math.sin(ang)
            if len(nums) >= 3:
                cx, cy = nums[1], nums[2]
                mat = _mat_mul(mat, (1.0, 0.0, 0.0, 1.0, cx, cy))
                mat = _mat_mul(mat, (ca, sa, -sa, ca, 0.0, 0.0))
                mat = _mat_mul(mat, (1.0, 0.0, 0.0, 1.0, -cx, -cy))
            else:
                mat = _mat_mul(mat, (ca, sa, -sa, ca, 0.0, 0.0))
        elif op == "skewx" and nums:
            t = math.tan(math.radians(nums[0]))
            mat = _mat_mul(mat, (1.0, 0.0, t, 1.0, 0.0, 0.0))
        elif op == "skewy" and nums:
            t = math.tan(math.radians(nums[0]))
            mat = _mat_mul(mat, (1.0, t, 0.0, 1.0, 0.0, 0.0))
        elif op == "matrix" and len(nums) >= 6:
            mat = _mat_mul(mat, (nums[0], nums[1], nums[2], nums[3], nums[4], nums[5]))
    return mat


# ============================================================================
# SVG Length, Style & Path Geometry Parsing
# ============================================================================


def _parse_svg_length_mm(raw: str | None) -> tuple[float | None, str]:
    if not raw:
        return None, ""
    m = _LEN_RE.match(raw)
    if not m:
        return None, ""
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit == "%" or unit not in _UNIT_TO_MM:
        return None, unit
    return val * _UNIT_TO_MM[unit], unit


def _parse_style_map(elem: ET.Element, inherited: dict[str, str]) -> dict[str, str]:
    style = dict(inherited)
    for k in ("stroke", "stroke-dasharray", "fill", "display", "visibility", "marker-end", "marker-start"):
        v = elem.attrib.get(k)
        if v is not None:
            style[k] = v.strip()
    raw_style = elem.attrib.get("style", "")
    if raw_style:
        for decl in raw_style.split(";"):
            if ":" in decl:
                k, v = decl.split(":", 1)
                style[k.strip().lower()] = v.strip()
    return style


def _is_dashed_style(style: dict[str, str]) -> bool:
    da = style.get("stroke-dasharray", "").strip().lower()
    if not da or da in ("none", "0", "0,0"):
        return False
    nums = [float(x) for x in _NUM_RE.findall(da)]
    return any(x > 0.0 for x in nums)


def _elem_label(elem: ET.Element, group_label: str) -> str:
    for key in (
        "id",
        "data-name",
        "{http://www.inkscape.org/namespaces/inkscape}label",
        "name",
        "class",
    ):
        val = elem.attrib.get(key)
        if val and val.strip():
            return val.strip()
    return group_label


@dataclass
class _CurveSeg:
    """Parametric curve segment in SVG user coordinates before Y-flip."""

    kind: str  # "line" | "quadratic_bezier" | "cubic_bezier"
    p0: tuple[float, float]
    p1: tuple[float, float]
    ctrl: tuple[float, float] | None = None
    ctrl1: tuple[float, float] | None = None
    ctrl2: tuple[float, float] | None = None


@dataclass
class _RawSubpath:
    segments: list[_CurveSeg] = field(default_factory=list)
    closed: bool = False
    is_dashed: bool = False
    has_marker: bool = False
    label: str = ""
    tag: str = "path"


def _arc_to_cubic_beziers(
    x1: float,
    y1: float,
    rx_in: float,
    ry_in: float,
    phi_deg: float,
    large_arc: int,
    sweep: int,
    x2: float,
    y2: float,
) -> list[_CurveSeg]:
    """Exact W3C SVG 1.1 F.6.5 / F.6.6 elliptical arc to cubic Bézier segment conversion."""
    if math.hypot(x2 - x1, y2 - y1) < 1e-9:
        return []
    rx, ry = abs(rx_in), abs(ry_in)
    if rx < 1e-9 or ry < 1e-9:
        return [_CurveSeg("line", (x1, y1), (x2, y2))]

    phi = math.radians(phi_deg % 360.0)
    cos_p, sin_p = math.cos(phi), math.sin(phi)

    # Step 1: midpoint in rotated frame
    dx2 = 0.5 * (x1 - x2)
    dy2 = 0.5 * (y1 - y2)
    x1p = cos_p * dx2 + sin_p * dy2
    y1p = -sin_p * dx2 + cos_p * dy2

    # Ensure radii are large enough (F.6.6.3)
    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1.0:
        s_lam = math.sqrt(lam)
        rx *= s_lam
        ry *= s_lam

    rx2, ry2 = rx * rx, ry * ry
    x1p2, y1p2 = x1p * x1p, y1p * y1p
    num = max(0.0, rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2)
    den = rx2 * y1p2 + ry2 * x1p2
    coef = math.sqrt(num / den) if den > 1e-18 else 0.0
    if large_arc == sweep:
        coef = -coef

    cxp = coef * (rx * y1p / ry)
    cyp = coef * (-ry * x1p / rx)

    # Step 3: center in original frame
    cx = cos_p * cxp - sin_p * cyp + 0.5 * (x1 + x2)
    cy = sin_p * cxp + cos_p * cyp + 0.5 * (y1 + y2)

    def _vec_ang(ux: float, uy: float, vx: float, vy: float) -> float:
        dot = ux * vx + uy * vy
        mag = math.hypot(ux, uy) * math.hypot(vx, vy)
        ang = math.acos(max(-1.0, min(1.0, dot / max(mag, 1e-18))))
        if ux * vy - uy * vx < 0.0:
            ang = -ang
        return ang

    ux = (x1p - cxp) / rx
    uy = (y1p - cyp) / ry
    vx = (-x1p - cxp) / rx
    vy = (-y1p - cyp) / ry

    theta1 = _vec_ang(1.0, 0.0, ux, uy)
    dtheta = _vec_ang(ux, uy, vx, vy)
    if sweep == 0 and dtheta > 0.0:
        dtheta -= 2.0 * math.pi
    elif sweep == 1 and dtheta < 0.0:
        dtheta += 2.0 * math.pi

    # Split into <= 90-degree cubic segments for high accuracy (< 0.02% radial error)
    n_segs = max(1, int(math.ceil(abs(dtheta) / (math.pi / 2.0))))
    delta = dtheta / n_segs
    alpha = (4.0 / 3.0) * math.tan(delta / 4.0)

    def _pt(th: float) -> tuple[float, float]:
        ct, st = math.cos(th), math.sin(th)
        return (
            cx + cos_p * rx * ct - sin_p * ry * st,
            cy + sin_p * rx * ct + cos_p * ry * st,
        )

    def _deriv(th: float) -> tuple[float, float]:
        ct, st = math.cos(th), math.sin(th)
        return (
            -cos_p * rx * st - sin_p * ry * ct,
            -sin_p * rx * st + cos_p * ry * ct,
        )

    out: list[_CurveSeg] = []
    for k in range(n_segs):
        t0 = theta1 + k * delta
        t1 = t0 + delta
        p0 = _pt(t0)
        p3 = _pt(t1)
        d0 = _deriv(t0)
        d1 = _deriv(t1)
        c1 = (p0[0] + alpha * d0[0], p0[1] + alpha * d0[1])
        c2 = (p3[0] - alpha * d1[0], p3[1] - alpha * d1[1])
        out.append(_CurveSeg("cubic_bezier", p0, p3, ctrl1=c1, ctrl2=c2))
    if out:
        out[0].p0 = (x1, y1)
        out[-1].p1 = (x2, y2)
    return out


def _tokenize_svg_path(d: str) -> list[str]:
    """Tokenize SVG `d` attribute, handling compact arc flags (e.g. `a25,25 0 1050,0`)."""
    raw_tokens: list[str] = []
    i = 0
    n = len(d)
    cmd = ""
    while i < n:
        ch = d[i]
        if ch.isspace() or ch == ",":
            i += 1
            continue
        if ch.isalpha() and ch not in ("e", "E"):
            cmd = ch
            raw_tokens.append(ch)
            i += 1
            continue
        # For arc commands, flags 4 and 5 (indices 3 and 4 mod 7) are single '0'/'1' digits even without spaces!
        m = _NUM_RE.match(d, i)
        if not m:
            i += 1
            continue
        raw_tokens.append(m.group(0))
        i = m.end()
    return raw_tokens


def _parse_arc_args(d: str, pos: int) -> tuple[list[float], int]:
    """Parse one 7-tuple of SVG arc parameters `(rx, ry, rot, large_arc, sweep, x, y)` starting at `pos`."""
    vals: list[float] = []
    n = len(d)
    for field_idx in range(7):
        while pos < n and (d[pos].isspace() or d[pos] == ","):
            pos += 1
        if pos >= n:
            break
        if field_idx in (3, 4):
            # Single-character flag ('0' or '1')
            if d[pos] in ("0", "1"):
                vals.append(float(int(d[pos])))
                pos += 1
                continue
        m = _NUM_RE.match(d, pos)
        if not m:
            break
        vals.append(float(m.group(0)))
        pos = m.end()
    return vals, pos


def _parse_svg_path_d(
    d: str,
    mat: Matrix2D,
    *,
    is_dashed: bool,
    has_marker: bool,
    label: str,
) -> list[_RawSubpath]:
    """Parse full SVG `<path d="...">` with M/m, L/l, H/h, V/v, C/c, S/s, Q/q, T/t, A/a, Z/z."""
    subpaths: list[_RawSubpath] = []
    cur_sp: _RawSubpath | None = None

    cx = cy = 0.0
    sx = sy = 0.0
    last_ctrl_c: tuple[float, float] | None = None
    last_ctrl_q: tuple[float, float] | None = None
    last_cmd = ""

    n = len(d)
    pos = 0

    def _skip_sep() -> None:
        nonlocal pos
        while pos < n and (d[pos].isspace() or d[pos] == ","):
            pos += 1

    def _read_num() -> float | None:
        nonlocal pos
        _skip_sep()
        if pos >= n:
            return None
        m = _NUM_RE.match(d, pos)
        if not m:
            return None
        pos = m.end()
        return float(m.group(0))

    def _has_num() -> bool:
        _skip_sep()
        return pos < n and bool(_NUM_RE.match(d, pos))

    def _ensure_sp() -> _RawSubpath:
        nonlocal cur_sp
        if cur_sp is None:
            cur_sp = _RawSubpath(is_dashed=is_dashed, has_marker=has_marker, label=label, tag="path")
            subpaths.append(cur_sp)
        return cur_sp

    cmd = ""
    while pos < n:
        _skip_sep()
        if pos >= n:
            break
        ch = d[pos]
        if ch.isalpha():
            cmd = ch
            pos += 1
        elif not cmd:
            pos += 1
            continue

        if cmd in ("Z", "z"):
            if cur_sp is not None:
                if math.hypot(cx - sx, cy - sy) > 1e-7:
                    cur_sp.segments.append(_CurveSeg("line", (cx, cy), (sx, sy)))
                cur_sp.closed = True
                cx, cy = sx, sy
            last_ctrl_c = None
            last_ctrl_q = None
            last_cmd = cmd
            cmd = ""
            continue

        if cmd in ("M", "m"):
            first = True
            while _has_num():
                x = _read_num()
                y = _read_num()
                if x is None or y is None:
                    break
                if cmd == "m":
                    x += cx
                    y += cy
                if first:
                    cur_sp = _RawSubpath(is_dashed=is_dashed, has_marker=has_marker, label=label, tag="path")
                    subpaths.append(cur_sp)
                    cx, cy = x, y
                    sx, sy = x, y
                    first = False
                else:
                    _ensure_sp().segments.append(_CurveSeg("line", (cx, cy), (x, y)))
                    cx, cy = x, y
                last_ctrl_c = None
                last_ctrl_q = None
            last_cmd = cmd
            cmd = "L" if cmd == "M" else "l"
            continue

        if cmd in ("L", "l"):
            while _has_num():
                x = _read_num()
                y = _read_num()
                if x is None or y is None:
                    break
                if cmd == "l":
                    x += cx
                    y += cy
                _ensure_sp().segments.append(_CurveSeg("line", (cx, cy), (x, y)))
                cx, cy = x, y
            last_ctrl_c = None
            last_ctrl_q = None
            last_cmd = cmd
            continue

        if cmd in ("H", "h"):
            while _has_num():
                x = _read_num()
                if x is None:
                    break
                if cmd == "h":
                    x += cx
                _ensure_sp().segments.append(_CurveSeg("line", (cx, cy), (x, cy)))
                cx = x
            last_ctrl_c = None
            last_ctrl_q = None
            last_cmd = cmd
            continue

        if cmd in ("V", "v"):
            while _has_num():
                y = _read_num()
                if y is None:
                    break
                if cmd == "v":
                    y += cy
                _ensure_sp().segments.append(_CurveSeg("line", (cx, cy), (cx, y)))
                cy = y
            last_ctrl_c = None
            last_ctrl_q = None
            last_cmd = cmd
            continue

        if cmd in ("C", "c"):
            while _has_num():
                x1 = _read_num()
                y1 = _read_num()
                x2 = _read_num()
                y2 = _read_num()
                x = _read_num()
                y = _read_num()
                if None in (x1, y1, x2, y2, x, y):
                    break
                assert x1 is not None and y1 is not None and x2 is not None and y2 is not None and x is not None and y is not None
                if cmd == "c":
                    x1, y1 = x1 + cx, y1 + cy
                    x2, y2 = x2 + cx, y2 + cy
                    x, y = x + cx, y + cy
                _ensure_sp().segments.append(
                    _CurveSeg("cubic_bezier", (cx, cy), (x, y), ctrl1=(x1, y1), ctrl2=(x2, y2))
                )
                last_ctrl_c = (x2, y2)
                last_ctrl_q = None
                cx, cy = x, y
                last_cmd = cmd
            continue

        if cmd in ("S", "s"):
            while _has_num():
                x2 = _read_num()
                y2 = _read_num()
                x = _read_num()
                y = _read_num()
                if None in (x2, y2, x, y):
                    break
                assert x2 is not None and y2 is not None and x is not None and y is not None
                if last_cmd in ("C", "c", "S", "s") and last_ctrl_c is not None:
                    x1 = 2.0 * cx - last_ctrl_c[0]
                    y1 = 2.0 * cy - last_ctrl_c[1]
                else:
                    x1, y1 = cx, cy
                if cmd == "s":
                    x2, y2 = x2 + cx, y2 + cy
                    x, y = x + cx, y + cy
                _ensure_sp().segments.append(
                    _CurveSeg("cubic_bezier", (cx, cy), (x, y), ctrl1=(x1, y1), ctrl2=(x2, y2))
                )
                last_ctrl_c = (x2, y2)
                last_ctrl_q = None
                cx, cy = x, y
                last_cmd = cmd
            continue

        if cmd in ("Q", "q"):
            while _has_num():
                qx = _read_num()
                qy = _read_num()
                x = _read_num()
                y = _read_num()
                if None in (qx, qy, x, y):
                    break
                assert qx is not None and qy is not None and x is not None and y is not None
                if cmd == "q":
                    qx, qy = qx + cx, qy + cy
                    x, y = x + cx, y + cy
                _ensure_sp().segments.append(
                    _CurveSeg("quadratic_bezier", (cx, cy), (x, y), ctrl=(qx, qy))
                )
                last_ctrl_q = (qx, qy)
                last_ctrl_c = None
                cx, cy = x, y
                last_cmd = cmd
            continue

        if cmd in ("T", "t"):
            while _has_num():
                x = _read_num()
                y = _read_num()
                if None in (x, y):
                    break
                assert x is not None and y is not None
                if last_cmd in ("Q", "q", "T", "t") and last_ctrl_q is not None:
                    qx = 2.0 * cx - last_ctrl_q[0]
                    qy = 2.0 * cy - last_ctrl_q[1]
                else:
                    qx, qy = cx, cy
                if cmd == "t":
                    x += cx
                    y += cy
                _ensure_sp().segments.append(
                    _CurveSeg("quadratic_bezier", (cx, cy), (x, y), ctrl=(qx, qy))
                )
                last_ctrl_q = (qx, qy)
                last_ctrl_c = None
                cx, cy = x, y
                last_cmd = cmd
            continue

        if cmd in ("A", "a"):
            while _has_num():
                args, pos = _parse_arc_args(d, pos)
                if len(args) < 7:
                    break
                rx, ry, rot, large_arc, sweep, x, y = args
                if cmd == "a":
                    x += cx
                    y += cy
                segs = _arc_to_cubic_beziers(cx, cy, rx, ry, rot, int(large_arc), int(sweep), x, y)
                _ensure_sp().segments.extend(segs)
                cx, cy = x, y
                last_ctrl_c = None
                last_ctrl_q = None
                last_cmd = cmd
            continue

        # Unknown command: skip one token
        pos += 1

    # Apply affine transform to all control points and endpoints
    transformed: list[_RawSubpath] = []
    for sp in subpaths:
        if not sp.segments:
            continue
        new_segs: list[_CurveSeg] = []
        for seg in sp.segments:
            p0 = _mat_apply(mat, seg.p0[0], seg.p0[1])
            p1 = _mat_apply(mat, seg.p1[0], seg.p1[1])
            c = _mat_apply(mat, seg.ctrl[0], seg.ctrl[1]) if seg.ctrl is not None else None
            c1 = _mat_apply(mat, seg.ctrl1[0], seg.ctrl1[1]) if seg.ctrl1 is not None else None
            c2 = _mat_apply(mat, seg.ctrl2[0], seg.ctrl2[1]) if seg.ctrl2 is not None else None
            new_segs.append(_CurveSeg(seg.kind, p0, p1, ctrl=c, ctrl1=c1, ctrl2=c2))
        sp.segments = new_segs
        transformed.append(sp)
    return transformed


def _parse_points_attr(raw: str) -> list[tuple[float, float]]:
    nums = [float(x) for x in _NUM_RE.findall(raw or "")]
    return [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]


def _collect_svg_subpaths(
    elem: ET.Element,
    parent_mat: Matrix2D,
    parent_style: dict[str, str],
    parent_label: str,
    out: list[_RawSubpath],
) -> None:
    tag = elem.tag.split("}")[-1].lower()
    if tag in ("defs", "metadata", "title", "desc", "style", "clippath", "mask", "marker", "pattern", "lineargradient", "radialgradient"):
        return

    style = _parse_style_map(elem, parent_style)
    if style.get("display", "").lower() == "none" or style.get("visibility", "").lower() == "hidden":
        return

    mat = _mat_mul(parent_mat, _parse_transform(elem.attrib.get("transform")))
    label = _elem_label(elem, parent_label)
    dashed = _is_dashed_style(style)
    has_marker = bool(style.get("marker-end") or style.get("marker-start"))

    if tag == "path":
        d_str = elem.attrib.get("d", "")
        if d_str.strip():
            out.extend(
                _parse_svg_path_d(
                    d_str,
                    mat,
                    is_dashed=dashed,
                    has_marker=has_marker,
                    label=label,
                )
            )
    elif tag in ("polygon", "polyline"):
        pts = [_mat_apply(mat, x, y) for x, y in _parse_points_attr(elem.attrib.get("points", ""))]
        if len(pts) >= 2:
            closed = tag == "polygon"
            segs = [_CurveSeg("line", pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
            if closed and dist_2d(pts[-1], pts[0]) > 1e-7:
                segs.append(_CurveSeg("line", pts[-1], pts[0]))
            out.append(_RawSubpath(segs, closed=closed, is_dashed=dashed, has_marker=has_marker, label=label, tag=tag))
    elif tag == "rect":
        x = float(elem.attrib.get("x", "0") or 0.0)
        y = float(elem.attrib.get("y", "0") or 0.0)
        w = float(elem.attrib.get("width", "0") or 0.0)
        h = float(elem.attrib.get("height", "0") or 0.0)
        if w > 0.0 and h > 0.0:
            rx = min(float(elem.attrib.get("rx", "0") or 0.0), 0.5 * w)
            ry = min(float(elem.attrib.get("ry", str(rx)) or rx), 0.5 * h)
            if rx > 1e-6 and ry > 1e-6:
                d_rect = (
                    f"M {x+rx},{y} H {x+w-rx} A {rx},{ry} 0 0 1 {x+w},{y+ry} "
                    f"V {y+h-ry} A {rx},{ry} 0 0 1 {x+w-rx},{y+h} "
                    f"H {x+rx} A {rx},{ry} 0 0 1 {x},{y+h-ry} "
                    f"V {y+ry} A {rx},{ry} 0 0 1 {x+rx},{y} Z"
                )
                out.extend(_parse_svg_path_d(d_rect, mat, is_dashed=dashed, has_marker=has_marker, label=label))
            else:
                corners = [
                    _mat_apply(mat, x, y),
                    _mat_apply(mat, x + w, y),
                    _mat_apply(mat, x + w, y + h),
                    _mat_apply(mat, x, y + h),
                ]
                segs = [_CurveSeg("line", corners[i], corners[(i + 1) % 4]) for i in range(4)]
                out.append(_RawSubpath(segs, closed=True, is_dashed=dashed, has_marker=has_marker, label=label, tag="rect"))
    elif tag == "line":
        x1 = float(elem.attrib.get("x1", "0") or 0.0)
        y1 = float(elem.attrib.get("y1", "0") or 0.0)
        x2 = float(elem.attrib.get("x2", "0") or 0.0)
        y2 = float(elem.attrib.get("y2", "0") or 0.0)
        p0 = _mat_apply(mat, x1, y1)
        p1 = _mat_apply(mat, x2, y2)
        if dist_2d(p0, p1) > 1e-7:
            out.append(
                _RawSubpath([_CurveSeg("line", p0, p1)], closed=False, is_dashed=dashed, has_marker=has_marker, label=label, tag="line")
            )
    elif tag in ("circle", "ellipse"):
        cx = float(elem.attrib.get("cx", "0") or 0.0)
        cy = float(elem.attrib.get("cy", "0") or 0.0)
        if tag == "circle":
            rx = ry = float(elem.attrib.get("r", "0") or 0.0)
        else:
            rx = float(elem.attrib.get("rx", "0") or 0.0)
            ry = float(elem.attrib.get("ry", "0") or 0.0)
        if rx > 1e-6 and ry > 1e-6:
            k = 0.5522847498307936
            raw_segs = [
                _CurveSeg("cubic_bezier", (cx + rx, cy), (cx, cy + ry), ctrl1=(cx + rx, cy + k * ry), ctrl2=(cx + k * rx, cy + ry)),
                _CurveSeg("cubic_bezier", (cx, cy + ry), (cx - rx, cy), ctrl1=(cx - k * rx, cy + ry), ctrl2=(cx - rx, cy + k * ry)),
                _CurveSeg("cubic_bezier", (cx - rx, cy), (cx, cy - ry), ctrl1=(cx - rx, cy - k * ry), ctrl2=(cx - k * rx, cy - ry)),
                _CurveSeg("cubic_bezier", (cx, cy - ry), (cx + rx, cy), ctrl1=(cx + k * rx, cy - ry), ctrl2=(cx + rx, cy - k * ry)),
            ]
            t_segs = [
                _CurveSeg(
                    "cubic_bezier",
                    _mat_apply(mat, s.p0[0], s.p0[1]),
                    _mat_apply(mat, s.p1[0], s.p1[1]),
                    ctrl1=_mat_apply(mat, s.ctrl1[0], s.ctrl1[1]),  # type: ignore[index]
                    ctrl2=_mat_apply(mat, s.ctrl2[0], s.ctrl2[1]),  # type: ignore[index]
                )
                for s in raw_segs
            ]
            out.append(_RawSubpath(t_segs, closed=True, is_dashed=dashed, has_marker=has_marker, label=label, tag=tag))

    for child in list(elem):
        _collect_svg_subpaths(child, mat, style, label, out)


def _sample_curve_seg_2d(seg: _CurveSeg, chord_tol_user: float) -> list[tuple[float, float]]:
    """Sample a single `_CurveSeg` into ordered points bounded by `chord_tol_user`."""
    if seg.kind == "line":
        return [seg.p0, seg.p1]
    if seg.kind == "quadratic_bezier" and seg.ctrl is not None:
        p0, c, p1 = seg.p0, seg.ctrl, seg.p1
        ddx = p0[0] - 2.0 * c[0] + p1[0]
        ddy = p0[1] - 2.0 * c[1] + p1[1]
        mag = math.hypot(ddx, ddy)
        steps = 1 if mag < chord_tol_user * 0.25 else max(4, min(64, int(math.ceil(math.sqrt(mag / max(4.0 * chord_tol_user, 1e-9))))))
        pts = []
        for i in range(steps + 1):
            t = i / steps
            u = 1.0 - t
            pts.append((u * u * p0[0] + 2.0 * u * t * c[0] + t * t * p1[0], u * u * p0[1] + 2.0 * u * t * c[1] + t * t * p1[1]))
        return pts
    if seg.kind == "cubic_bezier" and seg.ctrl1 is not None and seg.ctrl2 is not None:
        p0, c1, c2, p1 = seg.p0, seg.ctrl1, seg.ctrl2, seg.p1
        d1 = math.hypot(p0[0] - 2.0 * c1[0] + c2[0], p0[1] - 2.0 * c1[1] + c2[1])
        d2 = math.hypot(c1[0] - 2.0 * c2[0] + p1[0], c1[1] - 2.0 * c2[1] + p1[1])
        m2 = 6.0 * max(d1, d2)
        steps = 1 if m2 < chord_tol_user * 0.5 else max(4, min(64, int(math.ceil(math.sqrt(m2 / max(8.0 * chord_tol_user, 1e-9))))))
        pts = []
        for i in range(steps + 1):
            t = i / steps
            u = 1.0 - t
            u2, t2 = u * u, t * t
            pts.append(
                (
                    u2 * u * p0[0] + 3.0 * u2 * t * c1[0] + 3.0 * u * t2 * c2[0] + t2 * t * p1[0],
                    u2 * u * p0[1] + 3.0 * u2 * t * c1[1] + 3.0 * u * t2 * c2[1] + t2 * t * p1[1],
                )
            )
        return pts
    return [seg.p0, seg.p1]


def _sample_subpath_points(sp: _RawSubpath, chord_tol_user: float = 0.5) -> list[list[float]]:
    pts: list[list[float]] = []
    for seg in sp.segments:
        sampled = _sample_curve_seg_2d(seg, chord_tol_user)
        for p in sampled:
            if not pts or dist_2d(pts[-1], p) > 1e-7:
                pts.append([p[0], p[1]])
    if sp.closed and len(pts) >= 3 and dist_2d(pts[0], pts[-1]) <= 1e-5:
        pts.pop()
    return pts


def _infer_svg_mm_per_unit(
    root: ET.Element,
    *,
    unit_override: str | None = None,
    px_per_mm: float | None = None,
) -> tuple[float, str]:
    """Determine millimeters per SVG user-coordinate unit from `px_per_mm`, `unit_override`, or width/height+viewBox."""
    if px_per_mm is not None and px_per_mm > 0.0:
        return 1.0 / float(px_per_mm), "px_per_mm_override"

    if unit_override:
        u = unit_override.strip().lower()
        if u in _UNIT_TO_MM:
            return _UNIT_TO_MM[u], u

    w_mm, w_unit = _parse_svg_length_mm(root.attrib.get("width"))
    h_mm, h_unit = _parse_svg_length_mm(root.attrib.get("height"))
    vb_raw = root.attrib.get("viewBox") or root.attrib.get("viewbox")
    if vb_raw:
        vb_nums = [float(x) for x in _NUM_RE.findall(vb_raw)]
        if len(vb_nums) >= 4 and vb_nums[2] > 0.0 and vb_nums[3] > 0.0:
            vb_w, vb_h = vb_nums[2], vb_nums[3]
            ratios: list[float] = []
            if w_mm is not None and w_mm > 0.0:
                ratios.append(w_mm / vb_w)
            if h_mm is not None and h_mm > 0.0:
                ratios.append(h_mm / vb_h)
            if ratios:
                return sum(ratios) / len(ratios), w_unit or h_unit or "viewbox"
            return _UNIT_TO_MM["px"], "px_96dpi"

    if w_unit in _UNIT_TO_MM and w_unit:
        return _UNIT_TO_MM[w_unit], w_unit
    if h_unit in _UNIT_TO_MM and h_unit:
        return _UNIT_TO_MM[h_unit], h_unit
    return _UNIT_TO_MM["px"], "px_96dpi"


def _detect_calibration_square(
    closed_items: list[tuple[_RawSubpath, list[list[float]], float]],
    calibration_square_cm: float,
) -> tuple[int | None, float | None]:
    """Detect an optional `10x10 cm` calibration square in SVG user coordinates.

    Returns `(index_in_closed_items, mm_per_user_unit)` or `(None, None)`.
    """
    if not closed_items or calibration_square_cm <= 0.0:
        return None, None

    max_area = max(item[2] for item in closed_items)
    cal_hints = ("calibrat", "scale", "test_square", "ref_square", "10cm", "10x10", "swatch")

    candidates: list[tuple[float, int, float]] = []
    for idx, (sp, pts, area) in enumerate(closed_items):
        if len(pts) < 4:
            continue
        x0, y0, x1, y1 = polygon_bbox(pts)
        bw, bh = x1 - x0, y1 - y0
        if bw <= 1e-6 or bh <= 1e-6:
            continue
        aspect = bw / bh
        rect_ratio = area / (bw * bh)
        if not (0.95 <= aspect <= 1.05) or rect_ratio < 0.94:
            continue

        # Must not be nested inside a larger panel
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        nested = any(
            j != idx and item_area > area * 1.2 and point_in_polygon_2d((cx, cy), item_pts)
            for j, (_, item_pts, item_area) in enumerate(closed_items)
        )
        if nested:
            continue

        lbl = sp.label.lower()
        explicit_match = any(h in lbl for h in cal_hints)
        if explicit_match:
            score = 100.0 + rect_ratio - abs(aspect - 1.0)
            mm_per_u = (calibration_square_cm * 10.0) / (0.5 * (bw + bh))
            candidates.append((score, idx, mm_per_u))
        elif len(closed_items) >= 2 and area < 0.55 * max_area and len(pts) <= 8:
            # Smallest standalone crisp square marker alongside larger garment panels
            score = 10.0 + rect_ratio - abs(aspect - 1.0) - (area / max(max_area, 1e-9))
            mm_per_u = (calibration_square_cm * 10.0) / (0.5 * (bw + bh))
            candidates.append((score, idx, mm_per_u))

    if not candidates:
        return None, None
    candidates.sort(key=lambda t: t[0], reverse=True)
    _, best_idx, best_scale = candidates[0]
    return best_idx, best_scale


def _build_brep_from_svg_segments(
    sp: _RawSubpath,
    scale_to_m: float,
    y_flip_ref: float,
    *,
    is_back_panel: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Convert transformed SVG `_CurveSeg` chain into Y-up CCW `anchors` and `curve_edges`."""
    if len(sp.segments) < 2:
        return None

    def _to_m(pt: tuple[float, float]) -> list[float]:
        return [round(pt[0] * scale_to_m, 6), round((y_flip_ref - pt[1]) * scale_to_m, 6)]

    # Convert each segment to meters (Y-up) and drop zero-length segments
    segs_m: list[dict[str, Any]] = []
    for seg in sp.segments:
        p0 = _to_m(seg.p0)
        p1 = _to_m(seg.p1)
        if dist_2d(p0, p1) < 5e-4:  # < 0.5 mm micro-segment
            continue
        if seg.kind == "quadratic_bezier" and seg.ctrl is not None:
            curve: dict[str, Any] = {"kind": "quadratic_bezier", "ctrl": _to_m(seg.ctrl)}
        elif seg.kind == "cubic_bezier" and seg.ctrl1 is not None and seg.ctrl2 is not None:
            curve = {"kind": "cubic_bezier", "ctrl1": _to_m(seg.ctrl1), "ctrl2": _to_m(seg.ctrl2)}
        else:
            curve = {"kind": "line"}
        segs_m.append({"p0": p0, "p1": p1, "curve": curve})

    if len(segs_m) < 3:
        return None

    # Ensure contiguous closed chain
    for i in range(len(segs_m)):
        segs_m[i]["p1"] = segs_m[(i + 1) % len(segs_m)]["p0"]

    # Check orientation by sampling midpoints
    sample_poly: list[list[float]] = []
    for s in segs_m:
        sample_poly.append(s["p0"])
        ck = s["curve"]["kind"]
        if ck == "quadratic_bezier":
            p0, c, p1 = s["p0"], s["curve"]["ctrl"], s["p1"]
            sample_poly.append([0.25 * p0[0] + 0.5 * c[0] + 0.25 * p1[0], 0.25 * p0[1] + 0.5 * c[1] + 0.25 * p1[1]])
        elif ck == "cubic_bezier":
            p0, c1, c2, p1 = s["p0"], s["curve"]["ctrl1"], s["curve"]["ctrl2"], s["p1"]
            sample_poly.append(
                [
                    0.125 * p0[0] + 0.375 * c1[0] + 0.375 * c2[0] + 0.125 * p1[0],
                    0.125 * p0[1] + 0.375 * c1[1] + 0.375 * c2[1] + 0.125 * p1[1],
                ]
            )
    if signed_area_2d(sample_poly) < 0.0:
        rev: list[dict[str, Any]] = []
        for s in reversed(segs_m):
            ck = s["curve"]["kind"]
            if ck == "cubic_bezier":
                c_new: dict[str, Any] = {
                    "kind": "cubic_bezier",
                    "ctrl1": s["curve"]["ctrl2"],
                    "ctrl2": s["curve"]["ctrl1"],
                }
            else:
                c_new = dict(s["curve"])
            rev.append({"p0": s["p1"], "p1": s["p0"], "curve": c_new})
        segs_m = rev

    anchors = [
        {"id": f"a_{i}", "pos": segs_m[i]["p0"], "corner": True}
        for i in range(len(segs_m))
    ]
    # Use geometric semantic naming on the coarse anchor polygon
    coarse_poly = [a["pos"] for a in anchors]
    coarse_named = assign_semantic_named_edges_2d(coarse_poly, is_back_panel=is_back_panel)
    seg_name_map: dict[int, str] = {}
    for ne in coarse_named:
        idxs = ne["vertex_indices"]
        for k in range(len(idxs) - 1):
            seg_name_map[idxs[k]] = ne["name"]

    curve_edges = []
    for i, s in enumerate(segs_m):
        nxt = (i + 1) % len(segs_m)
        curve_edges.append(
            {
                "id": f"ce_{i}",
                "name": seg_name_map.get(i, f"edge_{i}"),
                "start_anchor": f"a_{i}",
                "end_anchor": f"a_{nxt}",
                "curve": s["curve"],
                "seam_allowance_mm": 0.0,
            }
        )
    return anchors, curve_edges


def _decode_svg_source(source: str | bytes | Path) -> tuple[str, str]:
    if isinstance(source, Path):
        return source.read_bytes().decode("utf-8-sig", errors="replace"), source.stem or "svg_garment"
    if isinstance(source, (bytes, bytearray)):
        return bytes(source).decode("utf-8-sig", errors="replace"), "svg_garment"
    text = str(source)
    if "\n" not in text and "\r" not in text and len(text) < 512 and not text.lstrip().startswith("<"):
        p = Path(text)
        try:
            if p.is_file():
                return p.read_bytes().decode("utf-8-sig", errors="replace"), p.stem or "svg_garment"
        except OSError:
            pass
    return text, "svg_garment"


def ingest_svg_pattern(
    source: str | bytes | Path,
    *,
    unit_override: str | None = None,
    auto_sew: bool = True,
    length_tol_pct: float = 0.15,
    rdp_eps_mm: float = 0.5,
    px_per_mm: float | None = None,
    calibration_square_cm: float = 10.0,
    fabric: str = "cotton_poplin",
    body: BodyMeasurements | None = None,
    profile: str = "womens_bunka",
) -> IngestResult:
    """Parse a real-world SVG vector sewing pattern into a healed, B-Rep, meshed `GarmentSpecV2`."""
    svg_text, doc_name = _decode_svg_source(source)
    warnings: list[str] = []

    root = ET.fromstring(svg_text)
    raw_subpaths: list[_RawSubpath] = []
    _collect_svg_subpaths(root, _IDENTITY, {}, "", raw_subpaths)

    if not raw_subpaths:
        raise ValueError("No vector shapes (<path>, <polygon>, <rect>, <line>, <circle>, <ellipse>) found in SVG.")

    # Separate closed loops vs open / dashed paths
    closed_raw: list[tuple[_RawSubpath, list[list[float]], float]] = []
    open_or_dashed: list[tuple[_RawSubpath, list[list[float]]]] = []

    for sp in raw_subpaths:
        pts = _sample_subpath_points(sp, chord_tol_user=0.25)
        if len(pts) < 2:
            continue
        is_geometrically_closed = sp.closed or (len(pts) >= 3 and dist_2d(pts[0], pts[-1]) <= 1.0)
        if sp.is_dashed or not is_geometrically_closed or len(pts) < 3:
            open_or_dashed.append((sp, pts))
        else:
            area = abs(signed_area_2d(pts))
            if area > 1e-4:
                closed_raw.append((sp, pts, area))
            else:
                open_or_dashed.append((sp, pts))

    if not closed_raw:
        raise ValueError("No closed outer panel contours found in SVG.")

    # Physical unit calibration
    mm_per_unit, inferred_unit = _infer_svg_mm_per_unit(
        root, unit_override=unit_override, px_per_mm=px_per_mm
    )
    cal_idx, cal_mm_per_unit = _detect_calibration_square(closed_raw, calibration_square_cm)
    cal_detected = False
    if cal_idx is not None:
        if px_per_mm is None and unit_override is None and cal_mm_per_unit is not None:
            mm_per_unit = cal_mm_per_unit
            inferred_unit = f"calibration_square_{calibration_square_cm:g}cm"
            cal_detected = True
        else:
            cal_detected = True
        # Exclude the calibration square from garment panels
        closed_raw.pop(cal_idx)

    scale_to_m = mm_per_unit * 0.001

    # Determine Y-flip reference across all closed shapes so SVG Y-down -> canonical Y-up
    all_ys = [p[1] for _, pts, _ in closed_raw for p in pts]
    y_flip_ref = max(all_ys) if all_ys else 0.0

    # Heal all closed contours in meters (Y-up)
    healed_loops: list[dict[str, Any]] = []
    heal_totals: dict[str, int] = {
        "dedup_vertices": 0,
        "closed_gaps": 0,
        "removed_micro_edges": 0,
        "fixed_winding_count": 0,
        "clipped_bowties": 0,
        "simplified_vertices": 0,
    }
    rdp_eps_m = max(0.0, float(rdp_eps_mm)) * 0.001

    for sp, pts_u, _ in closed_raw:
        pts_m = [[p[0] * scale_to_m, (y_flip_ref - p[1]) * scale_to_m] for p in pts_u]
        try:
            # Preserve curves faithfully: only apply RDP if curve-free or requested > 0
            has_curves = any(seg.kind != "line" for seg in sp.segments)
            eff_rdp = 0.0 if has_curves else rdp_eps_m
            clean, st = heal_polygon_2d(pts_m, gap_tol_m=0.002, micro_edge_m=0.0005, rdp_eps_m=eff_rdp)
            heal_totals["dedup_vertices"] += st["dedup_vertices"]
            heal_totals["closed_gaps"] += st["closed_gaps"]
            heal_totals["removed_micro_edges"] += st["removed_micro_edges"]
            if st["fixed_winding"]:
                heal_totals["fixed_winding_count"] += 1
            heal_totals["clipped_bowties"] += st["clipped_bowties"]
            heal_totals["simplified_vertices"] += st["simplified_vertices"]
            area = abs(signed_area_2d(clean))
            if area >= 1e-4:
                healed_loops.append(
                    {
                        "sp": sp,
                        "poly": clean,
                        "area": area,
                        "has_curves": has_curves,
                    }
                )
        except ValueError as exc:
            warnings.append(f"Skipped degenerate SVG loop '{sp.label}': {exc}")

    if not healed_loops:
        raise ValueError("All SVG closed loops were degenerate after healing.")

    # Sort descending by area and separate concentric Cut/Sew pairs + interior holes
    healed_loops.sort(key=lambda d: d["area"], reverse=True)
    m = len(healed_loops)
    consumed = [False] * m
    panels: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    separated_cut_sew_count = 0
    holes_extracted = 0

    for i in range(m):
        if consumed[i]:
            continue
        consumed[i] = True
        outer_item = healed_loops[i]
        outer_poly = outer_item["poly"]
        outer_area = outer_item["area"]

        sew_item = outer_item
        cut_loop: list[list[float]] = []
        inferred_sa_mm = 0.0
        holes: list[list[list[float]]] = []

        for j in range(i + 1, m):
            if consumed[j]:
                continue
            inner_item = healed_loops[j]
            inner_poly = inner_item["poly"]
            inner_area = inner_item["area"]
            inside_cnt = sum(1 for p in inner_poly if point_in_polygon_2d(p, outer_poly))
            if inside_cnt * 4 < len(inner_poly) * 3:
                continue

            dists = [point_to_polygon_boundary_dist_2d(p, outer_poly) for p in inner_poly]
            mean_d = sum(dists) / max(1, len(dists))
            max_d = max(dists) if dists else 0.0
            min_d = min(dists) if dists else 0.0
            area_ratio = inner_area / max(outer_area, 1e-12)
            uniform_offset = (max_d - min_d) <= max(0.015, mean_d * 0.9)

            if (
                not cut_loop
                and area_ratio >= 0.45
                and 0.004 <= mean_d <= 0.030
                and uniform_offset
            ):
                sew_item = inner_item
                cut_loop = outer_poly
                inferred_sa_mm = round(mean_d * 1000.0, 1)
                consumed[j] = True
                separated_cut_sew_count += 1
            elif area_ratio < 0.15:
                hole_cw = list(inner_poly)
                if signed_area_2d(hole_cw) > 0.0:
                    hole_cw.reverse()
                holes.append(hole_cw)
                consumed[j] = True
                holes_extracted += 1

        raw_label = sew_item["sp"].label or outer_item["sp"].label
        pid = make_unique_id(sanitize_panel_id(raw_label, len(panels), prefix="svg_panel"), used_ids)
        is_back = ("back" in pid) or (pid.endswith("_b")) or (len(panels) == 1 and "front" not in pid and any("front" in p["id"] for p in panels))

        panel: dict[str, Any] = {
            "id": pid,
            "fabric": fabric,
            "layer": 0,
            "grain_deg": 0.0,
            "particle_distance_mm": 20.0,
            "mesh_mode": "tri",
            "outer_loop": sew_item["poly"],
            "named_edges": assign_semantic_named_edges_2d(sew_item["poly"], is_back_panel=is_back),
            "holes": holes,
            "internal_lines": [],
            "zones": [],
            "local_refinements": [],
            "seam_allowance_default_mm": inferred_sa_mm,
            "cut_loop": cut_loop,
        }

        # Preserve true analytic B-Rep curves for curved SVG paths and promote via Rust native.promote_to_brep
        if sew_item["has_curves"]:
            brep_data = _build_brep_from_svg_segments(
                sew_item["sp"], scale_to_m, y_flip_ref, is_back_panel=is_back
            )
            if brep_data is not None:
                anchors, curve_edges = brep_data
                panel["anchors"] = anchors
                panel["curve_edges"] = curve_edges
                try:
                    panel = native.tessellate_brep(panel, chord_tol_m=0.002)
                    # Re-apply semantic edge naming cleanly if curve segments were fine-grained
                    if len(panel.get("named_edges") or []) < 3:
                        panel["named_edges"] = assign_semantic_named_edges_2d(
                            panel["outer_loop"], is_back_panel=is_back
                        )
                except Exception as exc:
                    warnings.append(f"B-Rep tessellation fallback on SVG panel '{pid}': {exc}")
                    panel.pop("anchors", None)
                    panel.pop("curve_edges", None)

        try:
            panel = native.promote_to_brep(panel)
        except Exception as exc:
            warnings.append(f"B-Rep promotion skipped for SVG panel '{pid}': {exc}")

        panels.append(panel)

    # Classify dashed strokes & open paths inside panels -> internal_lines or grainline
    internal_lines_count = 0
    grainlines_count = 0
    for line_idx, (sp, pts_u) in enumerate(open_or_dashed):
        pts_m = [[round(p[0] * scale_to_m, 6), round((y_flip_ref - p[1]) * scale_to_m, 6)] for p in pts_u]
        if len(pts_m) < 2:
            continue
        mid = [
            sum(p[0] for p in pts_m) / len(pts_m),
            sum(p[1] for p in pts_m) / len(pts_m),
        ]
        lbl_low = sp.label.lower()
        for panel in panels:
            loop = panel["outer_loop"]
            if not point_in_polygon_2d(mid, loop):
                continue
            is_grain = (
                len(pts_m) == 2
                and (
                    "grain" in lbl_low
                    or sp.has_marker
                    or (not sp.is_dashed and sp.tag == "line" and "dart" not in lbl_low and "fold" not in lbl_low and "pleat" not in lbl_low)
                )
            )
            if is_grain:
                dx = pts_m[1][0] - pts_m[0][0]
                dy = pts_m[1][1] - pts_m[0][1]
                panel["grain_deg"] = round(math.degrees(math.atan2(dx, dy)), 3)
                grainlines_count += 1
            else:
                # Keep interior points cleanly inside outer_loop
                panel.setdefault("internal_lines", []).append(
                    {
                        "id": sanitize_panel_id(sp.label, line_idx, prefix=f"{panel['id']}_int"),
                        "points_2d": pts_m,
                        "fold_angle_deg": 180.0,
                        "fold_strength": 0.0,
                    }
                )
                internal_lines_count += 1
            break

    # Assign sensible non-overlapping 3D bv_wrap placements
    assign_default_arrangements(panels, body=body, profile=profile, overwrite=True)

    # Validate meshing via Rust CDT
    mesh_diag = validate_panels_mesh_quality(panels, warnings)

    heal_report: dict[str, Any] = {
        "source_format": "svg",
        "inferred_unit": inferred_unit,
        "mm_per_user_unit": round(mm_per_unit, 6),
        "scale_to_m": round(scale_to_m, 8),
        "px_per_mm": round(1.0 / mm_per_unit, 6) if mm_per_unit > 0 else 0.0,
        "calibration_square_detected": cal_detected,
        "calibration_square_cm": float(calibration_square_cm),
        "panel_count": len(panels),
        "separated_cut_sew_count": separated_cut_sew_count,
        "holes_extracted": holes_extracted,
        "internal_lines_extracted": internal_lines_count,
        "grainlines_extracted": grainlines_count,
        **heal_totals,
        "mesh_quality": mesh_diag,
        "warnings": list(warnings),
    }

    spec = assemble_garment_spec_v2(
        panels,
        seams=[],
        name=doc_name,
        fabric=fabric,
        profile=profile,
        body=body,
    )

    if auto_sew and len(panels) >= 2:
        auto_seam_report = auto_sew_and_audit(
            spec,
            length_tol_pct=length_tol_pct,
            alert_threshold_mm=25.4,
            replace_existing=True,
        )
    else:
        auto_seam_report = {
            "inferred_seams": [],
            "seams": [],
            "preserved_existing": False,
            "seam_count": 0,
            "length_mismatch_alerts": [],
            "alert_count": 0,
            "threshold_mm": 25.4,
            "has_length_alerts": False,
            "max_diff_mm": 0.0,
            "summary": "Auto-sew skipped (disabled or fewer than 2 panels).",
        }

    ok = bool(len(panels) > 0 and mesh_diag.get("all_meshed_ok", False))
    return IngestResult(
        ok=ok,
        source_format="svg",
        spec=spec,
        heal_report=heal_report,
        auto_seam_report=auto_seam_report,
        warnings=warnings,
        panel_count=len(panels),
        seam_count=len(spec["seams"]),
    )


__all__ = ["ingest_svg_pattern"]
