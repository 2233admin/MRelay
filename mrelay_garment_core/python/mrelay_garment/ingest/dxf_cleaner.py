"""Dirty DXF pattern ingestion & auto-healing powered by Rust `native.heal_dxf`.

Strict DAG Layer L2 (`ingest`): imports only from `mrelay_garment.native`,
`mrelay_garment.catalog`, `.auto_sew`, and stdlib.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from mrelay_garment import native
from mrelay_garment.catalog.measurements import BodyMeasurements

from .auto_sew import (
    IngestResult,
    assemble_garment_spec_v2,
    assign_default_arrangements,
    auto_sew_and_audit,
    dist_2d,
    point_in_polygon_2d,
    point_to_polygon_boundary_dist_2d,
    validate_panels_mesh_quality,
)


def _decode_dxf_source(source: str | bytes | Path) -> tuple[str, str]:
    """Read a DXF file path or decode raw DXF string/bytes gracefully (UTF-8 -> latin-1)."""
    if isinstance(source, Path):
        raw = source.read_bytes()
        name = source.stem or "dxf_garment"
        return _decode_bytes(raw), name

    if isinstance(source, (bytes, bytearray)):
        return _decode_bytes(bytes(source)), "dxf_garment"

    text = str(source)
    # Heuristic: check if `source` is a filesystem path (single line, reasonable length, exists on disk)
    if "\n" not in text and "\r" not in text and len(text) < 512:
        cand = Path(text)
        try:
            if cand.is_file():
                return _decode_bytes(cand.read_bytes()), cand.stem or "dxf_garment"
        except OSError:
            pass
    return text, "dxf_garment"


def _decode_bytes(raw: bytes) -> str:
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="replace")


def _extract_dxf_internal_strokes(
    dxf_text: str,
    scale_to_m: float,
) -> list[tuple[str, list[list[float]]]]:
    """Extract open internal strokes (darts, grainlines, notches, fold lines) from non-AAMA & AAMA DXF layers."""
    lines = [ln.strip() for ln in dxf_text.splitlines()]
    pairs: list[tuple[int, str]] = []
    i = 0
    while i + 1 < len(lines):
        try:
            code = int(lines[i])
            pairs.append((code, lines[i + 1]))
            i += 2
        except ValueError:
            i += 1

    internal_layer_hints = ("internal", "dart", "fold", "pleat", "grain", "stitch", "mark", "int", "layer_8", "8")
    out: list[tuple[str, list[list[float]]]] = []
    idx = 0
    n = len(pairs)
    while idx < n:
        if pairs[idx][0] != 0:
            idx += 1
            continue
        kind = pairs[idx][1].upper()
        idx += 1
        ent_start = idx
        while idx < n and pairs[idx][0] != 0:
            idx += 1
        ent = pairs[ent_start:idx]

        if kind == "LINE":
            layer = "0"
            x1 = y1 = x2 = y2 = 0.0
            has10 = has11 = False
            for c, v in ent:
                if c == 8:
                    layer = v
                elif c == 10:
                    try:
                        x1 = float(v)
                        has10 = True
                    except ValueError:
                        pass
                elif c == 20:
                    try:
                        y1 = float(v)
                    except ValueError:
                        pass
                elif c == 11:
                    try:
                        x2 = float(v)
                        has11 = True
                    except ValueError:
                        pass
                elif c == 21:
                    try:
                        y2 = float(v)
                    except ValueError:
                        pass
            l_low = layer.strip().lower()
            if has10 and has11 and any(h in l_low for h in internal_layer_hints):
                p0 = [x1 * scale_to_m, y1 * scale_to_m]
                p1 = [x2 * scale_to_m, y2 * scale_to_m]
                if dist_2d(p0, p1) >= 0.005:
                    out.append((layer, [p0, p1]))
        elif kind == "LWPOLYLINE":
            layer = "0"
            closed = False
            pts: list[list[float]] = []
            cx: float | None = None
            cy: float | None = None
            for c, v in ent:
                if c == 8:
                    layer = v
                elif c == 70:
                    try:
                        closed = (int(v) & 1) != 0
                    except ValueError:
                        pass
                elif c == 10:
                    if cx is not None and cy is not None:
                        pts.append([cx * scale_to_m, cy * scale_to_m])
                    try:
                        cx = float(v)
                    except ValueError:
                        cx = None
                    cy = None
                elif c == 20:
                    try:
                        cy = float(v)
                    except ValueError:
                        cy = None
            if cx is not None and cy is not None:
                pts.append([cx * scale_to_m, cy * scale_to_m])
            l_low = layer.strip().lower()
            if not closed and len(pts) >= 2 and any(h in l_low for h in internal_layer_hints):
                out.append((layer, pts))
    return out


def _attach_internal_strokes_to_panels(
    panels: list[dict[str, Any]],
    strokes: list[tuple[str, list[list[float]]]],
) -> int:
    """Attach strictly-interior DXF dart/fold/grainline strokes onto their enclosing healed panels."""
    attached = 0
    for stroke_idx, (layer, pts) in enumerate(strokes):
        if len(pts) < 2:
            continue
        l_low = layer.strip().lower()
        mid = [
            sum(p[0] for p in pts) / len(pts),
            sum(p[1] for p in pts) / len(pts),
        ]
        for panel in panels:
            loop = panel.get("outer_loop") or []
            if len(loop) < 3:
                continue
            if not point_in_polygon_2d(mid, loop):
                continue
            if "grain" in l_low and len(pts) == 2:
                dx = pts[1][0] - pts[0][0]
                dy = pts[1][1] - pts[0][1]
                # Grain angle relative to +Y warp axis
                panel["grain_deg"] = round(math.degrees(math.atan2(dx, dy)), 3)
                attached += 1
                break
            # Ensure all vertices lie strictly inside with >= 3 mm clearance so CDT stays sliver-free
            if all(
                point_in_polygon_2d(p, loop) and point_to_polygon_boundary_dist_2d(p, loop) >= 0.003
                for p in pts
            ):
                lines = panel.setdefault("internal_lines", [])
                lines.append(
                    {
                        "id": f"{panel['id']}_int_{stroke_idx}",
                        "points_2d": [[round(p[0], 6), round(p[1], 6)] for p in pts],
                        "fold_angle_deg": 180.0,
                        "fold_strength": 0.0,
                    }
                )
                attached += 1
                break
    return attached


def ingest_dirty_dxf(
    source: str | bytes | Path,
    *,
    unit_override: str | None = None,
    auto_sew: bool = True,
    length_tol_pct: float = 0.15,
    rdp_eps_mm: float = 0.5,
    fabric: str = "cotton_poplin",
    body: BodyMeasurements | None = None,
    profile: str = "womens_bunka",
) -> IngestResult:
    """Ingest and auto-heal a messy real-world DXF pattern file or text via Rust `native.heal_dxf`."""
    dxf_text, doc_name = _decode_dxf_source(source)
    warnings: list[str] = []

    raw = native.heal_dxf(
        dxf_text,
        unit_override=unit_override,
        rdp_eps_mm=float(rdp_eps_mm),
    )
    panels: list[dict[str, Any]] = list(raw.get("panels") or [])
    heal_report: dict[str, Any] = dict(raw.get("report") or {})
    warnings.extend(str(w) for w in (heal_report.get("warnings") or []))

    # Apply requested fabric & extract optional internal dart/fold/grain strokes from non-AAMA layers
    scale_to_m = float(heal_report.get("scale_to_m", 1.0))
    for p in panels:
        p["fabric"] = fabric
        p["particle_distance_mm"] = max(15.0, float(p.get("particle_distance_mm", 20.0)))

    internal_strokes = _extract_dxf_internal_strokes(dxf_text, scale_to_m)
    internal_attached = _attach_internal_strokes_to_panels(panels, internal_strokes)
    heal_report["internal_lines_attached"] = internal_attached

    # Assign sensible non-overlapping 3D bv_wrap placements around avatar
    assign_default_arrangements(panels, body=body, profile=profile, overwrite=True)

    # Promote panels to B-Rep so downstream CAD edits & seam allowances work out of the box
    promoted_panels: list[dict[str, Any]] = []
    for p in panels:
        try:
            promoted_panels.append(native.promote_to_brep(p))
        except Exception as exc:
            warnings.append(f"B-Rep promotion skipped for panel '{p.get('id')}': {exc}")
            promoted_panels.append(p)
    panels = promoted_panels

    # Validate every panel via Rust CDT meshing & quality inspection
    mesh_diag = validate_panels_mesh_quality(panels, warnings)
    heal_report["mesh_quality"] = mesh_diag
    heal_report["warnings"] = list(warnings)

    spec = assemble_garment_spec_v2(
        panels,
        seams=[],
        name=doc_name,
        fabric=fabric,
        profile=profile,
        body=body,
    )

    auto_seam_report: dict[str, Any]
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
        source_format="dxf",
        spec=spec,
        heal_report=heal_report,
        auto_seam_report=auto_seam_report,
        warnings=warnings,
        panel_count=len(panels),
        seam_count=len(spec["seams"]),
    )


__all__ = ["ingest_dirty_dxf"]
