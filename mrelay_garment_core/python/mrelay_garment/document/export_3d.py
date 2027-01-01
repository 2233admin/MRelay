"""UV packing, UV SVG preview, Thin/Thick Wavefront OBJ, and zero-dependency OpenUSD (.usda) export.

Strict DAG Layer L2 (`document`): imports only from `native`, `fabrics`, sibling `document/` modules, and stdlib/numpy.
Zero external USD SDK dependencies.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any
from xml.sax.saxutils import escape as xml_escape

import numpy as np

from ..native import export_thick_obj as native_export_thick_obj
from ..native import pack_panel_uvs as native_pack_panel_uvs
from ..native import run_pipeline as native_run_pipeline

if TYPE_CHECKING:
    from .project import GarmentProject

# Calibrated RGB (0..1) swatches & roughness for UsdPreviewSurface material bindings
_FABRIC_PREVIEW_STYLE: dict[str, tuple[tuple[float, float, float], float]] = {
    "wool_melton": ((0.204, 0.267, 0.376), 0.78),
    "cotton_poplin": ((0.878, 0.910, 0.949), 0.68),
    "cotton_twill": ((0.761, 0.698, 0.588), 0.72),
    "silk_satin": ((0.894, 0.808, 0.737), 0.28),
    "silk_chiffon": ((0.910, 0.722, 0.761), 0.45),
    "denim_12oz": ((0.227, 0.337, 0.525), 0.82),
    "jersey_knit": ((0.431, 0.486, 0.573), 0.80),
    "rib_knit": ((0.463, 0.557, 0.502), 0.82),
    "organza": ((0.831, 0.816, 0.918), 0.34),
    "interlining_canvas": ((0.824, 0.800, 0.753), 0.84),
}

_SVG_PANEL_FILLS: tuple[str, ...] = (
    "#DBEAFE",
    "#FCE7F3",
    "#DCFCE7",
    "#FEF3C7",
    "#EDE9FE",
    "#CFFAFE",
    "#FFEDD5",
    "#E0E7FF",
    "#F3E8FF",
    "#ECFCCB",
)

_SVG_PANEL_STROKES: tuple[str, ...] = (
    "#2563EB",
    "#DB2777",
    "#059669",
    "#D97706",
    "#7C3AED",
    "#0891B2",
    "#EA580C",
    "#4F46E5",
    "#9333EA",
    "#65A30D",
)


def _sanitize_usd_ident(name: str, prefix: str = "p_") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", str(name or "").strip())
    if not cleaned:
        cleaned = f"{prefix}unnamed"
    if cleaned[0].isdigit():
        cleaned = f"{prefix}{cleaned}"
    return cleaned


def _strain_to_rgb01(strain_pct: float) -> tuple[float, float, float]:
    """Smooth perceptual strain (%) -> RGB in [0, 1] matching Studio 3D viewport."""
    s = max(-6.0, min(12.0, float(strain_pct) if math.isfinite(float(strain_pct)) else 0.0))
    if s <= 0.0:
        t = (s + 6.0) / 6.0
        r = (37.0 + (16.0 - 37.0) * t) / 255.0
        g = (99.0 + (185.0 - 99.0) * t) / 255.0
        b = (235.0 + (129.0 - 235.0) * t) / 255.0
    elif s <= 4.0:
        t = s / 4.0
        r = (16.0 + (245.0 - 16.0) * t) / 255.0
        g = (185.0 + (158.0 - 185.0) * t) / 255.0
        b = (129.0 + (11.0 - 129.0) * t) / 255.0
    else:
        t = max(0.0, min(1.0, (s - 4.0) / 8.0))
        r = (245.0 + (239.0 - 245.0) * t) / 255.0
        g = (158.0 + (68.0 - 158.0) * t) / 255.0
        b = (11.0 + (68.0 - 11.0) * t) / 255.0
    return (round(r, 4), round(g, 4), round(b, 4))


def _fabric_style(fabric_name: str) -> tuple[tuple[float, float, float], float]:
    return _FABRIC_PREVIEW_STYLE.get(str(fabric_name or ""), ((0.64, 0.70, 0.78), 0.70))


def _apply_uv_transform(pt_2d: list[float] | tuple[float, float], tf: dict[str, Any]) -> list[float]:
    """Apply Rust `PanelUvTransform` to a 2D rest point `[x, y]` in meters."""
    x = float(pt_2d[0])
    y = float(pt_2d[1])
    off = tf["offset"]
    scale = float(tf["scale"])
    if bool(tf.get("rotated_90", False)):
        u = float(off[0]) + y * scale
        v = float(off[1]) + x * scale
    else:
        u = float(off[0]) + x * scale
        v = float(off[1]) + y * scale
    u = max(0.0, min(1.0, u))
    v = max(0.0, min(1.0, v))
    return [round(u, 6), round(v, 6)]


def _ensure_mesh_snapshot(project: GarmentProject) -> dict[str, Any]:
    """Return latest draped mesh snapshot, or build a 0-frame arranged mesh via Rust FFI."""
    drape = project.last_drape
    if isinstance(drape, dict) and drape.get("vertices") and drape.get("triangles"):
        return {
            "vertices": drape["vertices"],
            "triangles": drape["triangles"],
            "panel_meshes": drape.get("panel_meshes") or [],
            "panel_vertex_offsets": drape.get("panel_vertex_offsets") or {},
            "panel_ids": drape.get("panel_ids") or [
                str(pm["panel_id"]) for pm in (drape.get("panel_meshes") or [])
            ],
            "strain_per_vertex": drape.get("strain_per_vertex") or [],
            "is_draped": True,
        }

    # Build a 0-frame arranged mesh directly through Rust FFI
    spec = project.spec
    av_v, av_t = project.avatar_mesh()
    raw_seams = spec.get("seams") or []
    norm_seams = [
        {**s, "seam_line_type": str(s["seam_line_type"]).lower()}
        if isinstance(s, dict) and isinstance(s.get("seam_line_type"), str) and s["seam_line_type"] != s["seam_line_type"].lower()
        else s
        for s in raw_seams
    ]
    req: dict[str, Any] = {
        "fabrics": spec.get("fabrics") or {},
        "panels": spec.get("panels") or [],
        "seams": norm_seams,
        "elastics": spec.get("elastics") or [],
        "trims": spec.get("trims") or [],
        "pressure_zones": spec.get("pressure_zones") or [],
        "pins": spec.get("pins") or [],
        "tacks": spec.get("tacks") or [],
        "zippers": spec.get("zippers") or [],
        "topstitches": spec.get("topstitches") or [],
        "puckerings": spec.get("puckerings") or [],
        "seam_tapes": spec.get("seam_tapes") or [],
        "steam_zones": spec.get("steam_zones") or [],
        "avatar_verts": av_v,
        "avatar_tris": av_t,
        "pinned_vertices": [],
        "frames": 0,
        "two_stage_weld": False,
    }
    if getattr(project, "avatar_obj_text", None):
        req["avatar_obj_text"] = project.avatar_obj_text
    rust_res = native_run_pipeline(req)
    verts = rust_res.get("positions_3d") or []
    return {
        "vertices": verts,
        "triangles": rust_res.get("triangles") or [],
        "panel_meshes": rust_res.get("panel_meshes") or [],
        "panel_vertex_offsets": rust_res.get("panel_vertex_offsets") or {},
        "panel_ids": [str(pm["panel_id"]) for pm in (rust_res.get("panel_meshes") or [])],
        "strain_per_vertex": [0.0] * len(verts),
        "is_draped": False,
    }


def _ordered_panel_spans(
    mesh: dict[str, Any],
    spec_panels: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return sorted per-panel `(panel_id, start_vert, end_vert, fabric, thickness_mm)` spans."""
    n_verts = len(mesh["vertices"])
    offsets_map: dict[str, int] = {
        str(k): int(v) for k, v in (mesh.get("panel_vertex_offsets") or {}).items()
    }
    panel_meta = {str(p["id"]): p for p in spec_panels}

    if not offsets_map:
        p0 = spec_panels[0] if spec_panels else {}
        pid = str(p0.get("id") or "garment")
        return [
            {
                "panel_id": pid,
                "start": 0,
                "end": n_verts,
                "fabric": str(p0.get("fabric") or "cotton_poplin"),
                "thickness_mm": float(p0.get("thickness_mm", 1.0) or 1.0),
            }
        ]

    ordered = sorted(offsets_map.items(), key=lambda kv: kv[1])
    spans: list[dict[str, Any]] = []
    for idx, (pid, start) in enumerate(ordered):
        end = ordered[idx + 1][1] if idx + 1 < len(ordered) else n_verts
        p_spec = panel_meta.get(pid, {})
        spans.append(
            {
                "panel_id": pid,
                "start": max(0, min(start, n_verts)),
                "end": max(0, min(end, n_verts)),
                "fabric": str(p_spec.get("fabric") or "cotton_poplin"),
                "thickness_mm": float(p_spec.get("thickness_mm", 1.0) or 1.0),
            }
        )
    return spans


def pack_project_uvs(project: GarmentProject, margin: float = 0.015) -> dict[str, Any]:
    """Pack all project panels into non-overlapping `[0, 1]^2` UV space via Rust FFI and map mesh vertex UVs."""
    panels = list(project.spec.get("panels") or [])
    m = float(margin)
    if not math.isfinite(m) or not (0.0 <= m < 0.25):
        raise ValueError("margin must be finite and in [0.0, 0.25).")

    rust_pack = native_pack_panel_uvs(panels, margin=m)
    panel_uvs = list(rust_pack.get("panel_uvs") or [])
    tf_by_panel: dict[str, dict[str, Any]] = {str(t["panel_id"]): t for t in panel_uvs}

    panel_outlines_uv: dict[str, list[list[float]]] = {}
    for p in panels:
        pid = str(p["id"])
        tf = tf_by_panel.get(pid)
        if tf is not None:
            panel_outlines_uv[pid] = [
                _apply_uv_transform(pt, tf) for pt in (p.get("outer_loop") or [])
            ]

    packed_vertex_uvs: list[list[float]] = []
    mesh_available = False
    if isinstance(project.last_drape, dict) and project.last_drape.get("vertices"):
        mesh = _ensure_mesh_snapshot(project)
        mesh_available = True
    elif panels:
        mesh = _ensure_mesh_snapshot(project)
        mesh_available = True
    else:
        mesh = {"vertices": [], "panel_meshes": [], "panel_vertex_offsets": {}}

    if mesh_available:
        n_verts = len(mesh["vertices"])
        packed_vertex_uvs = [[0.0, 0.0] for _ in range(n_verts)]
        offsets = mesh.get("panel_vertex_offsets") or {}
        for pm in mesh.get("panel_meshes") or []:
            pid = str(pm["panel_id"])
            off = int(offsets.get(pid, 0))
            tf = tf_by_panel.get(pid)
            raw_uvs = pm.get("uv") or []
            for local_i, pt in enumerate(raw_uvs):
                vi = off + local_i
                if 0 <= vi < n_verts:
                    if tf is not None:
                        packed_vertex_uvs[vi] = _apply_uv_transform(pt, tf)
                    else:
                        packed_vertex_uvs[vi] = [
                            max(0.0, min(1.0, float(pt[0]))),
                            max(0.0, min(1.0, float(pt[1]))),
                        ]

    panel_rects: dict[str, dict[str, Any]] = {}
    for pid, poly in panel_outlines_uv.items():
        if poly:
            us = [float(pt[0]) for pt in poly]
            vs = [float(pt[1]) for pt in poly]
            tf = tf_by_panel.get(pid, {})
            panel_rects[pid] = {
                "u_min": round(min(us), 6),
                "v_min": round(min(vs), 6),
                "u_max": round(max(us), 6),
                "v_max": round(max(vs), 6),
                "rotated_90": bool(tf.get("rotated_90", False)),
            }

    util = float(rust_pack.get("utilization", 0.0))
    return {
        "panel_uvs": panel_uvs,
        "panels": panel_rects,
        "utilization": util,
        "utilization_pct": round(util * 100.0, 2),
        "atlas_width": float(rust_pack.get("atlas_width", 0.0)),
        "atlas_height": float(rust_pack.get("atlas_height", 0.0)),
        "margin": float(rust_pack.get("margin", m)),
        "panel_outlines_uv": panel_outlines_uv,
        "packed_vertex_uvs": packed_vertex_uvs,
        "panel_count": len(panel_uvs),
        "vertex_count": len(packed_vertex_uvs),
    }


def export_uv_svg(project: GarmentProject, margin: float = 0.015) -> str:
    """Render a clean vector SVG preview of the packed `[0, 1]^2` UV atlas."""
    pack = pack_project_uvs(project, margin=margin)
    panel_uvs = pack["panel_uvs"]
    outlines = pack["panel_outlines_uv"]
    util_pct = pack["utilization"] * 100.0
    name = str(project.spec.get("name") or "garment")

    canvas_w = 900
    canvas_h = 980
    pad_x = 50.0
    pad_top = 80.0
    square = 800.0

    def to_svg(u: float, v: float) -> tuple[float, float]:
        sx = pad_x + u * square
        sy = pad_top + (1.0 - v) * square
        return sx, sy

    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {canvas_w} {canvas_h}" '
            f'width="{canvas_w}" height="{canvas_h}">'
        ),
        "  <style>",
        "    .bg { fill: #f8fafc; }",
        "    .atlas-frame { fill: #ffffff; stroke: #334155; stroke-width: 2; }",
        "    .grid { stroke: #e2e8f0; stroke-width: 1; }",
        "    .bbox { fill: none; stroke: #94a3b8; stroke-width: 1; stroke-dasharray: 4 3; }",
        "    .title { font-family: -apple-system, BlinkMacSystemFont, sans-serif; font-size: 20px; font-weight: 700; fill: #0f172a; }",
        "    .meta { font-family: ui-monospace, Menlo, monospace; font-size: 13px; fill: #475569; }",
        "    .label { font-family: -apple-system, BlinkMacSystemFont, sans-serif; font-size: 13px; font-weight: 600; fill: #0f172a; text-anchor: middle; dominant-baseline: central; }",
        "    .axis { font-family: ui-monospace, Menlo, monospace; font-size: 11px; fill: #64748b; }",
        "  </style>",
        f'  <rect class="bg" x="0" y="0" width="{canvas_w}" height="{canvas_h}" />',
        f'  <text class="title" x="{pad_x:.0f}" y="36">MRelay UV Atlas — {xml_escape(name)}</text>',
        (
            f'  <text class="meta" x="{pad_x:.0f}" y="58">'
            f"Panels: {len(panel_uvs)} · Utilization: {util_pct:.1f}% · "
            f"Atlas: {pack['atlas_width']:.3f}×{pack['atlas_height']:.3f} · "
            f"Margin: {pack['margin']:.3f}</text>"
        ),
        f'  <rect class="atlas-frame" x="{pad_x:.1f}" y="{pad_top:.1f}" width="{square:.1f}" height="{square:.1f}" />',
    ]

    # Quarter-unit UV grid lines & axis ticks
    for frac in (0.25, 0.5, 0.75):
        gx, _ = to_svg(frac, 0.0)
        _, gy = to_svg(0.0, frac)
        lines.append(
            f'  <line class="grid" x1="{gx:.1f}" y1="{pad_top:.1f}" x2="{gx:.1f}" y2="{pad_top + square:.1f}" />'
        )
        lines.append(
            f'  <line class="grid" x1="{pad_x:.1f}" y1="{gy:.1f}" x2="{pad_x + square:.1f}" y2="{gy:.1f}" />'
        )
        lines.append(f'  <text class="axis" x="{gx - 12:.1f}" y="{pad_top + square + 18:.1f}">{frac:.2f}</text>')
        lines.append(f'  <text class="axis" x="14" y="{gy + 4:.1f}">{frac:.2f}</text>')
    lines.append(f'  <text class="axis" x="{pad_x:.1f}" y="{pad_top + square + 18:.1f}">(0,0)</text>')
    lines.append(f'  <text class="axis" x="{pad_x + square - 28:.1f}" y="{pad_top + square + 18:.1f}">U=1</text>')
    lines.append(f'  <text class="axis" x="14" y="{pad_top + 10:.1f}">V=1</text>')

    # Draw each packed panel bounding rect, polygon outline, and label
    for idx, tf in enumerate(panel_uvs):
        pid = str(tf["panel_id"])
        u0, v0 = float(tf["uv_min"][0]), float(tf["uv_min"][1])
        u1, v1 = float(tf["uv_max"][0]), float(tf["uv_max"][1])
        x0, y1_svg = to_svg(u0, v0)
        x1, y0_svg = to_svg(u1, v1)
        bw = max(1.0, x1 - x0)
        bh = max(1.0, y1_svg - y0_svg)
        fill = _SVG_PANEL_FILLS[idx % len(_SVG_PANEL_FILLS)]
        stroke = _SVG_PANEL_STROKES[idx % len(_SVG_PANEL_STROKES)]

        lines.append(
            f'  <rect class="bbox" x="{x0:.2f}" y="{y0_svg:.2f}" width="{bw:.2f}" height="{bh:.2f}" />'
        )
        poly = outlines.get(pid) or []
        if len(poly) >= 3:
            pts_str = " ".join(f"{to_svg(pt[0], pt[1])[0]:.2f},{to_svg(pt[0], pt[1])[1]:.2f}" for pt in poly)
            lines.append(
                f'  <polygon points="{pts_str}" fill="{fill}" fill-opacity="0.78" '
                f'stroke="{stroke}" stroke-width="1.8" />'
            )
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0_svg + y1_svg)
        rot_tag = " [90°]" if tf.get("rotated_90") else ""
        lines.append(
            f'  <text class="label" x="{cx:.2f}" y="{cy:.2f}">{xml_escape(pid + rot_tag)}</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def export_obj_thin(
    project: GarmentProject,
    include_packed_uvs: bool = True,
    margin: float = 0.015,
) -> str:
    """Export single-layer draped (or arranged) mesh as Wavefront OBJ with clean packed `[0, 1]^2` UVs."""
    mesh = _ensure_mesh_snapshot(project)
    verts = mesh["vertices"]
    tris = mesh["triangles"]
    panel_meshes = mesh["panel_meshes"]
    offsets = mesh["panel_vertex_offsets"]
    n_verts = len(verts)

    if include_packed_uvs:
        pack = pack_project_uvs(project, margin=margin)
        uv_all = pack["packed_vertex_uvs"]
        if len(uv_all) != n_verts:
            uv_all = [[0.0, 0.0] for _ in range(n_verts)]
    else:
        uv_all = [[0.0, 0.0] for _ in range(n_verts)]
        for pm in panel_meshes:
            off = int(offsets.get(pm["panel_id"], 0))
            for local_i, uv in enumerate(pm.get("uv") or []):
                if 0 <= off + local_i < n_verts:
                    uv_all[off + local_i] = [float(uv[0]), float(uv[1])]

    lines: list[str] = [
        f"# MRelay Garment Core v0.4.0 Thin OBJ Export (verts={n_verts}, tris={len(tris)}, packed_uv={include_packed_uvs})"
    ]
    for v in verts:
        lines.append(f"v {float(v[0]):.6f} {float(v[1]):.6f} {float(v[2]):.6f}")
    for uv in uv_all:
        lines.append(f"vt {float(uv[0]):.6f} {float(uv[1]):.6f}")

    if panel_meshes:
        for pm in panel_meshes:
            pid = str(pm["panel_id"])
            off = int(offsets.get(pid, 0))
            lines.append(f"g {pid}")
            for tri in pm.get("triangles") or []:
                a = off + int(tri[0]) + 1
                b = off + int(tri[1]) + 1
                c = off + int(tri[2]) + 1
                lines.append(f"f {a}/{a} {b}/{b} {c}/{c}")
    else:
        lines.append("g garment")
        for tri in tris:
            a, b, c = int(tri[0]) + 1, int(tri[1]) + 1, int(tri[2]) + 1
            lines.append(f"f {a}/{a} {b}/{b} {c}/{c}")

    return "\n".join(lines) + "\n"


def export_obj_thick(
    project: GarmentProject,
    thickness_mm: float | None = None,
    include_packed_uvs: bool = True,
    margin: float = 0.015,
) -> str:
    """Export watertight double-sided shell (`front + offset back + boundary rim`) via Rust FFI."""
    mesh = _ensure_mesh_snapshot(project)
    verts = mesh["vertices"]
    tris = mesh["triangles"]
    spec_panels = list(project.spec.get("panels") or [])
    spans = _ordered_panel_spans(mesh, spec_panels)

    panel_ids = [s["panel_id"] for s in spans]
    panel_offsets = [int(s["start"]) for s in spans]
    if thickness_mm is not None:
        t_val = max(0.05, float(thickness_mm))
        panel_thickness = [t_val for _ in spans]
    else:
        panel_thickness = [max(0.05, float(s["thickness_mm"])) for s in spans]

    uvs: list[list[float]] | None = None
    if include_packed_uvs:
        pack = pack_project_uvs(project, margin=margin)
        if len(pack["packed_vertex_uvs"]) == len(verts):
            uvs = pack["packed_vertex_uvs"]

    clean_tris = [
        [int(t[0]), int(t[1]), int(t[2])]
        for t in tris
        if len(t) >= 3 and int(t[0]) != int(t[1]) and int(t[1]) != int(t[2]) and int(t[2]) != int(t[0])
    ]

    res = native_export_thick_obj(
        verts,
        clean_tris,
        panel_ids=panel_ids,
        panel_vertex_offsets=panel_offsets,
        panel_thickness_mm=panel_thickness,
        uvs=uvs,
    )
    return str(res["obj"])


def _compute_vertex_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    n = verts.shape[0]
    normals = np.zeros((n, 3), dtype=np.float64)
    if n == 0 or tris.shape[0] == 0:
        return normals
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    for col in range(3):
        np.add.at(normals, tris[:, col], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    safe = np.where(lens > 1e-12, lens, 1.0)
    normals = normals / safe
    zero_mask = (lens[:, 0] <= 1e-12)
    if np.any(zero_mask):
        normals[zero_mask] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return normals


def _parse_thick_obj_for_usd(obj_text: str) -> dict[str, Any]:
    """Parse Rust `export_thick_obj` output into structured geometry arrays for OpenUSD export."""
    verts: list[list[float]] = []
    uvs: list[list[float]] = []
    normals: list[list[float]] = []
    tris: list[list[int]] = []
    face_groups: dict[str, list[int]] = {}
    cur_group = "garment"

    for raw_line in obj_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("v "):
            parts = line.split()
            if len(parts) >= 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif line.startswith("vt "):
            parts = line.split()
            if len(parts) >= 3:
                uvs.append([float(parts[1]), float(parts[2])])
        elif line.startswith("vn "):
            parts = line.split()
            if len(parts) >= 4:
                normals.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif line.startswith("g "):
            cur_group = line[2:].strip() or "garment"
            face_groups.setdefault(cur_group, [])
        elif line.startswith("f "):
            toks = line.split()[1:]
            if len(toks) >= 3:
                idxs = [int(tok.split("/")[0]) - 1 for tok in toks[:3]]
                f_idx = len(tris)
                tris.append(idxs)
                face_groups.setdefault(cur_group, []).append(f_idx)

    return {
        "vertices": verts,
        "uvs": uvs,
        "normals": normals,
        "triangles": tris,
        "face_groups": face_groups,
    }


def export_openusd_usda(
    project: GarmentProject,
    *,
    thick: bool = False,
    thickness_mm: float | None = None,
    include_strain_colors: bool = True,
    margin: float = 0.015,
) -> str:
    """Export standards-compliant ASCII OpenUSD 1.0 (`.usda`) with zero external SDK dependencies.

    Compatible with Unreal Engine, Houdini, NVIDIA Omniverse, and Blender USD importers.
    """
    mesh = _ensure_mesh_snapshot(project)
    spec_panels = list(project.spec.get("panels") or [])
    spans = _ordered_panel_spans(mesh, spec_panels)
    pack = pack_project_uvs(project, margin=margin)
    base_verts = mesh["vertices"]
    base_tris = mesh["triangles"]
    n_base = len(base_verts)
    strain = mesh.get("strain_per_vertex") or []
    is_draped = bool(mesh.get("is_draped")) and len(strain) == n_base

    # Build base per-vertex displayColor (strain heatmap or fabric RGB)
    base_colors: list[tuple[float, float, float]] = [(0.7, 0.75, 0.82)] * n_base
    if include_strain_colors and is_draped:
        base_colors = [_strain_to_rgb01(s) for s in strain]
    else:
        for sp in spans:
            rgb, _ = _fabric_style(sp["fabric"])
            for vi in range(sp["start"], min(sp["end"], n_base)):
                base_colors[vi] = rgb

    if thick and n_base > 0 and len(base_tris) > 0:
        thick_obj = export_obj_thick(
            project,
            thickness_mm=thickness_mm,
            include_packed_uvs=True,
            margin=margin,
        )
        parsed = _parse_thick_obj_for_usd(thick_obj)
        out_verts = parsed["vertices"]
        out_tris = parsed["triangles"]
        out_uvs = parsed["uvs"] if len(parsed["uvs"]) == len(out_verts) else [[0.0, 0.0]] * len(out_verts)
        out_normals = (
            parsed["normals"]
            if len(parsed["normals"]) == len(out_verts)
            else _compute_vertex_normals(
                np.asarray(out_verts, dtype=np.float64),
                np.asarray(out_tris, dtype=np.int64),
            ).tolist()
        )
        # Back-side vertices (n_base..2*n_base) mirror front-side vertex colors
        if len(out_verts) == 2 * n_base:
            out_colors = base_colors + base_colors
        else:
            out_colors = [base_colors[i % max(1, n_base)] for i in range(len(out_verts))]
        face_groups = parsed["face_groups"]
    else:
        out_verts = base_verts
        out_tris = base_tris
        out_uvs = (
            pack["packed_vertex_uvs"]
            if len(pack["packed_vertex_uvs"]) == n_base
            else [[0.0, 0.0] for _ in range(n_base)]
        )
        if n_base > 0 and len(base_tris) > 0:
            out_normals = _compute_vertex_normals(
                np.asarray(out_verts, dtype=np.float64),
                np.asarray(out_tris, dtype=np.int64),
            ).tolist()
        else:
            out_normals = [[0.0, 0.0, 1.0] for _ in range(n_base)]
        out_colors = base_colors

        # Map each triangle index to its owning panel via vertex span
        vert_to_panel: list[str] = ["garment"] * n_base
        for sp in spans:
            for vi in range(sp["start"], min(sp["end"], n_base)):
                vert_to_panel[vi] = sp["panel_id"]
        face_groups = {}
        for f_idx, tri in enumerate(out_tris):
            pid = vert_to_panel[int(tri[0])] if 0 <= int(tri[0]) < n_base else "garment"
            face_groups.setdefault(pid, []).append(f_idx)

    # Compute mesh bounding extent
    if out_verts:
        v_np = np.asarray(out_verts, dtype=np.float64)
        vmin = v_np.min(axis=0)
        vmax = v_np.max(axis=0)
        extent_str = (
            f"[({vmin[0]:.6f}, {vmin[1]:.6f}, {vmin[2]:.6f}), "
            f"({vmax[0]:.6f}, {vmax[1]:.6f}, {vmax[2]:.6f})]"
        )
    else:
        extent_str = "[(0, 0, 0), (0, 0, 0)]"

    # Collect unique fabrics for UsdPreviewSurface material scope
    panel_fabric_lookup = {sp["panel_id"]: sp["fabric"] for sp in spans}
    fabrics_ordered: list[str] = []
    for sp in spans:
        if sp["fabric"] not in fabrics_ordered:
            fabrics_ordered.append(sp["fabric"])
    if not fabrics_ordered:
        fabrics_ordered = ["cotton_poplin"]

    mat_prim_by_fabric: dict[str, str] = {}
    used_mat_names: set[str] = set()
    for fab in fabrics_ordered:
        base_ident = f"Mat_{_sanitize_usd_ident(fab, prefix='f_')}"
        ident = base_ident
        k = 2
        while ident in used_mat_names:
            ident = f"{base_ident}_{k}"
            k += 1
        used_mat_names.add(ident)
        mat_prim_by_fabric[fab] = ident

    primary_mat_prim = mat_prim_by_fabric[fabrics_ordered[0]]

    # Format flat USD arrays
    face_counts_str = ", ".join("3" for _ in out_tris)
    face_indices_str = ", ".join(
        f"{int(t[0])}, {int(t[1])}, {int(t[2])}" for t in out_tris
    )
    points_str = ", ".join(
        f"({float(v[0]):.6f}, {float(v[1]):.6f}, {float(v[2]):.6f})" for v in out_verts
    )
    normals_str = ", ".join(
        f"({float(n[0]):.6f}, {float(n[1]):.6f}, {float(n[2]):.6f})" for n in out_normals
    )
    uvs_str = ", ".join(
        f"({float(uv[0]):.6f}, {float(uv[1]):.6f})" for uv in out_uvs
    )
    colors_str = ", ".join(
        f"({float(c[0]):.4f}, {float(c[1]):.4f}, {float(c[2]):.4f})" for c in out_colors
    )

    garment_name = str(project.spec.get("name") or "mrelay_garment").replace('"', "'")
    doc_note = (
        f"MRelay Garment Core v0.4.0 OpenUSD Export | name={garment_name} | "
        f"thick={str(bool(thick)).lower()} | panels={len(spans)} | "
        f"uv_utilization={pack['utilization']:.4f}"
    )

    out: list[str] = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "GarmentRoot"',
        f'    doc = "{doc_note}"',
        "    metersPerUnit = 1",
        '    upAxis = "Y"',
        ")",
        "",
        'def Xform "GarmentRoot" (',
        '    kind = "component"',
        ")",
        "{",
        '    def Scope "Materials"',
        "    {",
    ]

    for fab in fabrics_ordered:
        m_prim = mat_prim_by_fabric[fab]
        rgb, rough = _fabric_style(fab)
        out.extend(
            [
                f'        def Material "{m_prim}"',
                "        {",
                f"            token outputs:surface.connect = </GarmentRoot/Materials/{m_prim}/PreviewSurface.outputs:surface>",
                "",
                '            def Shader "PreviewSurface"',
                "            {",
                '                uniform token info:id = "UsdPreviewSurface"',
                f"                color3f inputs:diffuseColor = ({rgb[0]:.4f}, {rgb[1]:.4f}, {rgb[2]:.4f})",
                "                float inputs:metallic = 0.0",
                f"                float inputs:roughness = {rough:.3f}",
                "                token outputs:surface",
                "            }",
                "        }",
            ]
        )

    out.extend(
        [
            "    }",
            "",
            '    def Mesh "GarmentMesh" (',
            '        prepend apiSchemas = ["MaterialBindingAPI"]',
            "    )",
            "    {",
            "        uniform bool doubleSided = true",
            f"        float3[] extent = {extent_str}",
            f"        int[] faceVertexCounts = [{face_counts_str}]",
            f"        int[] faceVertexIndices = [{face_indices_str}]",
            f"        rel material:binding = </GarmentRoot/Materials/{primary_mat_prim}>",
            f"        normal3f[] normals = [{normals_str}] (",
            '            interpolation = "vertex"',
            "        )",
            f"        point3f[] points = [{points_str}]",
            f"        color3f[] primvars:displayColor = [{colors_str}] (",
            '            interpolation = "vertex"',
            "        )",
            f"        texCoord2f[] primvars:st = [{uvs_str}] (",
            '            interpolation = "vertex"',
            "        )",
            '        uniform token subdivisionScheme = "none"',
        ]
    )

    used_subset_names: set[str] = set()
    for pid, f_indices in face_groups.items():
        if not f_indices:
            continue
        base_sub = f"panel_{_sanitize_usd_ident(pid, prefix='p_')}"
        sub_name = base_sub
        k = 2
        while sub_name in used_subset_names:
            sub_name = f"{base_sub}_{k}"
            k += 1
        used_subset_names.add(sub_name)

        fab = panel_fabric_lookup.get(pid, fabrics_ordered[0])
        m_prim = mat_prim_by_fabric.get(fab, primary_mat_prim)
        idx_str = ", ".join(str(i) for i in f_indices)
        out.extend(
            [
                "",
                f'        def GeomSubset "{sub_name}" (',
                '            prepend apiSchemas = ["MaterialBindingAPI"]',
                "        )",
                "        {",
                '            uniform token elementType = "face"',
                '            uniform token familyName = "materialBind"',
                f"            int[] indices = [{idx_str}]",
                f"            rel material:binding = </GarmentRoot/Materials/{m_prim}>",
                "        }",
            ]
        )

    out.extend(
        [
            "    }",
            "}",
            "",
        ]
    )
    return "\n".join(out)


__all__ = [
    "pack_project_uvs",
    "export_uv_svg",
    "export_obj_thin",
    "export_obj_thick",
    "export_openusd_usda",
]
