"""Native ETH Zurich GarmentCode / GarmentCodeData v2 / SewFactory JSON importer.

Strict DAG Layer L2 (`ingest`): imports only from `mrelay_garment.native`,
`mrelay_garment.catalog`, `.auto_sew`, and Python stdlib.
"""

from __future__ import annotations

import json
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
    make_unique_id,
    sanitize_panel_id,
    signed_area_2d,
    validate_panels_mesh_quality,
)

_UNIT_TO_M: dict[str, float] = {
    "m": 1.0,
    "cm": 0.01,
    "mm": 0.001,
    "in": 0.0254,
}


def _load_garmentcode_payload(source: str | bytes | Path | dict[str, Any]) -> tuple[dict[str, Any], str]:
    if isinstance(source, dict):
        return source, str(source.get("name") or "garmentcode_garment")
    if isinstance(source, Path):
        data = json.loads(source.read_bytes().decode("utf-8-sig"))
        return data, source.stem or "garmentcode_garment"
    if isinstance(source, (bytes, bytearray)):
        data = json.loads(bytes(source).decode("utf-8-sig"))
        return data, str(data.get("name") or "garmentcode_garment")

    text = str(source)
    stripped = text.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        data = json.loads(text)
        return data, str(data.get("name") or "garmentcode_garment")
    p = Path(text)
    if p.is_file():
        data = json.loads(p.read_bytes().decode("utf-8-sig"))
        return data, p.stem or "garmentcode_garment"
    data = json.loads(text)
    return data, str(data.get("name") or "garmentcode_garment")


def _infer_garmentcode_unit_scale(
    panels_dict: dict[str, Any],
    payload: dict[str, Any],
    unit_override: str | None = None,
) -> tuple[str, float]:
    if unit_override:
        u = unit_override.strip().lower()
        if u in _UNIT_TO_M:
            return u, _UNIT_TO_M[u]

    meta_unit = str(
        payload.get("units")
        or (payload.get("properties") or {}).get("units")
        or (payload.get("pattern") or {}).get("units")
        or ""
    ).strip().lower()
    if meta_unit in _UNIT_TO_M:
        return meta_unit, _UNIT_TO_M[meta_unit]

    # Auto-detect cm vs m vs mm from vertex bounding span
    max_span = 0.0
    for pdata in panels_dict.values():
        verts = pdata.get("vertices") or []
        if len(verts) >= 2:
            xs = [float(v[0]) for v in verts]
            ys = [float(v[1]) for v in verts]
            max_span = max(max_span, max(xs) - min(xs), max(ys) - min(ys))

    if max_span > 200.0:
        return "mm", 0.001
    if max_span > 2.5:
        return "cm", 0.01
    return "m", 1.0


def _rel_to_abs_2d(
    p0: list[float],
    p1: list[float],
    rel: list[float] | tuple[float, float],
) -> list[float]:
    """GarmentCode relative-edge control point convention (`pygarment.pattern.utils.rel_to_abs_2d`):
    `abs = p0 + t * (p1 - p0) + offset * [-dy, dx]`.
    """
    t = float(rel[0])
    off = float(rel[1])
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    return [
        round(p0[0] + t * dx + off * (-dy), 6),
        round(p0[1] + t * dy + off * dx, 6),
    ]


def _convert_garmentcode_curvature(
    p0: list[float],
    p1: list[float],
    curvature: Any,
    scale_to_m: float,
) -> dict[str, Any]:
    """Convert GarmentCode v1/v2 `curvature` spec into Rust `CurveSegmentKind` JSON."""
    if curvature is None:
        return {"kind": "line"}

    # GarmentCode v1 bare list: [t, offset] for quadratic Bézier
    if isinstance(curvature, (list, tuple)):
        if len(curvature) == 2 and all(isinstance(x, (int, float)) for x in curvature):
            ctrl = _rel_to_abs_2d(p0, p1, [float(curvature[0]), float(curvature[1])])
            return {"kind": "quadratic_bezier", "ctrl": ctrl}
        if len(curvature) == 2 and all(isinstance(x, (list, tuple)) and len(x) >= 2 for x in curvature):
            c1 = _rel_to_abs_2d(p0, p1, curvature[0])
            c2 = _rel_to_abs_2d(p0, p1, curvature[1])
            return {"kind": "cubic_bezier", "ctrl1": c1, "ctrl2": c2}
        return {"kind": "line"}

    if not isinstance(curvature, dict):
        return {"kind": "line"}

    ctype = str(curvature.get("type") or curvature.get("kind") or "").strip().lower()
    params = curvature.get("params")
    is_abs = bool(curvature.get("absolute", False))

    if ctype in ("quadratic", "quadratic_bezier", "quad"):
        if "ctrl" in curvature and isinstance(curvature["ctrl"], (list, tuple)):
            c = curvature["ctrl"]
            ctrl = [round(float(c[0]) * scale_to_m, 6), round(float(c[1]) * scale_to_m, 6)]
            return {"kind": "quadratic_bezier", "ctrl": ctrl}
        if isinstance(params, (list, tuple)) and params:
            # GarmentCode v2: params = [[t, offset]] or [t, offset]
            rel = params[0] if isinstance(params[0], (list, tuple)) else params
            if len(rel) >= 2:
                ctrl = (
                    [round(float(rel[0]) * scale_to_m, 6), round(float(rel[1]) * scale_to_m, 6)]
                    if is_abs
                    else _rel_to_abs_2d(p0, p1, [float(rel[0]), float(rel[1])])
                )
                return {"kind": "quadratic_bezier", "ctrl": ctrl}

    if ctype in ("cubic", "cubic_bezier"):
        if "ctrl1" in curvature and "ctrl2" in curvature:
            c1_r, c2_r = curvature["ctrl1"], curvature["ctrl2"]
            return {
                "kind": "cubic_bezier",
                "ctrl1": [round(float(c1_r[0]) * scale_to_m, 6), round(float(c1_r[1]) * scale_to_m, 6)],
                "ctrl2": [round(float(c2_r[0]) * scale_to_m, 6), round(float(c2_r[1]) * scale_to_m, 6)],
            }
        if isinstance(params, (list, tuple)) and len(params) >= 2:
            if isinstance(params[0], (list, tuple)) and isinstance(params[1], (list, tuple)):
                c1 = (
                    [round(float(params[0][0]) * scale_to_m, 6), round(float(params[0][1]) * scale_to_m, 6)]
                    if is_abs
                    else _rel_to_abs_2d(p0, p1, params[0])
                )
                c2 = (
                    [round(float(params[1][0]) * scale_to_m, 6), round(float(params[1][1]) * scale_to_m, 6)]
                    if is_abs
                    else _rel_to_abs_2d(p0, p1, params[1])
                )
                return {"kind": "cubic_bezier", "ctrl1": c1, "ctrl2": c2}

    if ctype in ("circle", "arc"):
        if "bulge" in curvature:
            return {"kind": "arc", "bulge": float(curvature["bulge"])}
        if isinstance(params, (list, tuple)) and len(params) >= 1:
            # GarmentCode circle params: [radius, large_arc, right]
            radius_m = abs(float(params[0])) * scale_to_m
            large_arc = bool(params[1]) if len(params) > 1 else False
            right = bool(params[2]) if len(params) > 2 else False
            chord = dist_2d(p0, p1)
            if radius_m > 0.5 * chord and chord > 1e-6:
                half_sweep = math.asin(min(1.0, chord / (2.0 * radius_m)))
                sweep = (2.0 * math.pi - 2.0 * half_sweep) if large_arc else (2.0 * half_sweep)
                bulge = math.tan(0.25 * sweep) * (-1.0 if right else 1.0)
                return {"kind": "arc", "bulge": round(bulge, 6)}

    return {"kind": "line"}


def _arrange_from_garmentcode_transform(
    panel_id: str,
    translation: list[float] | None,
    rotation: list[float] | None,
    scale_to_m: float,
) -> dict[str, Any] | None:
    """Map GarmentCode 3D translation/rotation onto an avatar-adaptive `bv_wrap` placement."""
    if not translation and not rotation:
        return None
    tx = float(translation[0]) * scale_to_m if translation and len(translation) >= 1 else 0.0
    ty = float(translation[1]) * scale_to_m if translation and len(translation) >= 2 else 0.0
    tz = float(translation[2]) * scale_to_m if translation and len(translation) >= 3 else 0.0
    ry = float(rotation[1]) if rotation and len(rotation) >= 2 else 0.0

    pid = panel_id.lower()
    # Determine BV group from panel name & height/lateral offset
    if any(k in pid for k in ("collar", "neck", "hood")):
        grp = "neck"
        h_norm = 0.40
    elif any(k in pid for k in ("sleeve", "arm", "cuff")):
        if any(k in pid for k in ("_r", "right", "r_")) or tx < -0.15:
            grp = "arm_r"
        else:
            grp = "arm_l"
        h_norm = 0.50
    elif any(k in pid for k in ("pant", "trouser", "leg", "short")):
        if any(k in pid for k in ("_r", "right", "r_")) or tx < -0.02:
            grp = "leg_r"
        else:
            grp = "leg_l"
        h_norm = 0.50
    elif any(k in pid for k in ("skirt", "wb", "waistband", "pelvis")):
        grp = "pelvis"
        h_norm = 0.45
    else:
        grp = "torso"
        h_norm = 0.55

    # Determine azimuthal orientation from rotation.y and translation.z / panel name
    ry_norm = ((ry + 180.0) % 360.0) - 180.0
    if "back" in pid:
        theta_deg = 180.0
    elif "front" in pid:
        theta_deg = 0.0
    elif abs(ry_norm) > 120.0:
        theta_deg = 180.0
    elif abs(tz) > 0.01 or abs(tx) > 0.01:
        theta_deg = round(math.degrees(math.atan2(tx, tz)), 2)
    else:
        theta_deg = round(ry_norm, 2)

    return {
        "kind": "bv_wrap",
        "group": grp,
        "h_norm": h_norm,
        "theta_deg": theta_deg,
        "offset_mm": 10.0,
        "curvature_ratio": 0.62 if grp == "torso" else 0.58,
    }


def _order_garmentcode_edges(
    edges_raw: list[dict[str, Any]],
) -> list[tuple[int, int, int, dict[str, Any], bool]]:
    """Order GarmentCode edges into a contiguous closed boundary loop.

    Returns list of `(orig_edge_idx, v_start, v_end, edge_dict, was_flipped)`.
    """
    if not edges_raw:
        return []

    # Check if already sequentially chained
    already_ordered = True
    for i in range(len(edges_raw)):
        e0 = edges_raw[i].get("endpoints") or []
        e1 = edges_raw[(i + 1) % len(edges_raw)].get("endpoints") or []
        if len(e0) < 2 or len(e1) < 2 or int(e0[1]) != int(e1[0]):
            already_ordered = False
            break
    if already_ordered:
        return [
            (i, int(e["endpoints"][0]), int(e["endpoints"][1]), e, False)
            for i, e in enumerate(edges_raw)
        ]

    # General edge chaining for out-of-order edge lists
    remaining = list(enumerate(edges_raw))
    idx0, e0 = remaining.pop(0)
    ordered: list[tuple[int, int, int, dict[str, Any], bool]] = [
        (idx0, int(e0["endpoints"][0]), int(e0["endpoints"][1]), e0, False)
    ]
    while remaining:
        cur_end = ordered[-1][2]
        found = -1
        flip = False
        for k, (_, ed) in enumerate(remaining):
            ep = ed.get("endpoints") or []
            if len(ep) < 2:
                continue
            if int(ep[0]) == cur_end:
                found = k
                flip = False
                break
            if int(ep[1]) == cur_end:
                found = k
                flip = True
                break
        if found < 0:
            # Append next remaining edge as-is
            orig_i, ed = remaining.pop(0)
            ep = ed["endpoints"]
            ordered.append((orig_i, int(ep[0]), int(ep[1]), ed, False))
        else:
            orig_i, ed = remaining.pop(found)
            ep = ed["endpoints"]
            if flip:
                ordered.append((orig_i, int(ep[1]), int(ep[0]), ed, True))
            else:
                ordered.append((orig_i, int(ep[0]), int(ep[1]), ed, False))
    return ordered


def _flip_curve_kind(curve: dict[str, Any]) -> dict[str, Any]:
    k = curve.get("kind", "line")
    if k == "cubic_bezier":
        return {"kind": "cubic_bezier", "ctrl1": curve["ctrl2"], "ctrl2": curve["ctrl1"]}
    if k == "arc":
        return {"kind": "arc", "bulge": -float(curve["bulge"])}
    return dict(curve)


def ingest_garmentcode_json(
    source: str | bytes | Path | dict[str, Any],
    *,
    unit_override: str | None = None,
    auto_sew: bool = True,
    length_tol_pct: float = 0.15,
    fabric: str = "cotton_poplin",
    body: BodyMeasurements | None = None,
    profile: str = "womens_bunka",
) -> IngestResult:
    """Import an ETH Zurich GarmentCode / GarmentCodeData v2 JSON pattern directly into `GarmentSpecV2`."""
    payload, doc_name = _load_garmentcode_payload(source)
    warnings: list[str] = []

    pattern_block = payload.get("pattern") if isinstance(payload.get("pattern"), dict) else payload
    panels_dict = pattern_block.get("panels")
    stitches_raw = pattern_block.get("stitches") or []

    if not isinstance(panels_dict, dict) or not panels_dict:
        raise ValueError("GarmentCode JSON must contain a non-empty 'panels' dictionary.")

    inferred_unit, scale_to_m = _infer_garmentcode_unit_scale(
        panels_dict, payload, unit_override=unit_override
    )

    panels: list[dict[str, Any]] = []
    panel_id_map: dict[str, str] = {}
    edge_name_map: dict[tuple[str, int], str] = {}
    edge_reversed_map: dict[tuple[str, int], bool] = {}
    used_panel_ids: set[str] = set()
    curve_edge_counts: dict[str, int] = {"line": 0, "quadratic_bezier": 0, "cubic_bezier": 0, "arc": 0}
    raw_transforms: dict[str, Any] = {}
    fixed_winding_count = 0

    for idx, (raw_name, pdata) in enumerate(panels_dict.items()):
        pid = make_unique_id(sanitize_panel_id(str(raw_name), idx, prefix="gc_panel"), used_panel_ids)
        panel_id_map[str(raw_name)] = pid

        raw_verts = pdata.get("vertices") or []
        raw_edges = pdata.get("edges") or []
        if len(raw_verts) < 3 or len(raw_edges) < 3:
            warnings.append(f"Skipped GarmentCode panel '{raw_name}' with fewer than 3 vertices/edges.")
            continue

        verts_m = [
            [round(float(v[0]) * scale_to_m, 6), round(float(v[1]) * scale_to_m, 6)]
            for v in raw_verts
        ]
        ordered_edges = _order_garmentcode_edges(raw_edges)

        # Build parametric B-Rep curves in original edge order
        seg_records: list[dict[str, Any]] = []
        used_edge_names: set[str] = set()
        for orig_e_idx, v0, v1, ed, was_flipped in ordered_edges:
            p0 = verts_m[v0]
            p1 = verts_m[v1]
            # Convert curvature using original (unflipped) endpoints first, then flip if edge was flipped
            orig_ep = ed["endpoints"]
            p0_orig = verts_m[int(orig_ep[0])]
            p1_orig = verts_m[int(orig_ep[1])]
            curve = _convert_garmentcode_curvature(p0_orig, p1_orig, ed.get("curvature"), scale_to_m)
            if was_flipped:
                curve = _flip_curve_kind(curve)

            raw_lbl = str(ed.get("label") or ed.get("name") or "").strip()
            base_ename = sanitize_panel_id(raw_lbl, orig_e_idx, prefix="edge") if raw_lbl else f"edge_{orig_e_idx}"
            ename = make_unique_id(base_ename, used_edge_names)
            edge_name_map[(str(raw_name), orig_e_idx)] = ename
            edge_reversed_map[(str(raw_name), orig_e_idx)] = was_flipped

            seg_records.append(
                {
                    "orig_idx": orig_e_idx,
                    "name": ename,
                    "p0": p0,
                    "p1": p1,
                    "curve": curve,
                }
            )

        # Check CCW orientation using curve midpoints + anchors
        test_poly: list[list[float]] = []
        for s in seg_records:
            test_poly.append(s["p0"])
            ck = s["curve"]["kind"]
            if ck == "quadratic_bezier":
                c = s["curve"]["ctrl"]
                test_poly.append(
                    [0.25 * s["p0"][0] + 0.5 * c[0] + 0.25 * s["p1"][0], 0.25 * s["p0"][1] + 0.5 * c[1] + 0.25 * s["p1"][1]]
                )
            elif ck == "cubic_bezier":
                c1, c2 = s["curve"]["ctrl1"], s["curve"]["ctrl2"]
                test_poly.append(
                    [
                        0.125 * s["p0"][0] + 0.375 * c1[0] + 0.375 * c2[0] + 0.125 * s["p1"][0],
                        0.125 * s["p0"][1] + 0.375 * c1[1] + 0.375 * c2[1] + 0.125 * s["p1"][1],
                    ]
                )
        if signed_area_2d(test_poly) < 0.0:
            fixed_winding_count += 1
            rev_records: list[dict[str, Any]] = []
            for s in reversed(seg_records):
                edge_reversed_map[(str(raw_name), s["orig_idx"])] = not edge_reversed_map[(str(raw_name), s["orig_idx"])]
                rev_records.append(
                    {
                        "orig_idx": s["orig_idx"],
                        "name": s["name"],
                        "p0": s["p1"],
                        "p1": s["p0"],
                        "curve": _flip_curve_kind(s["curve"]),
                    }
                )
            seg_records = rev_records

        anchors = [
            {"id": f"a_{i}", "pos": seg_records[i]["p0"], "corner": True}
            for i in range(len(seg_records))
        ]
        curve_edges = []
        for i, s in enumerate(seg_records):
            nxt = (i + 1) % len(seg_records)
            ck = s["curve"]["kind"]
            curve_edge_counts[ck] = curve_edge_counts.get(ck, 0) + 1
            curve_edges.append(
                {
                    "id": f"ce_{i}",
                    "name": s["name"],
                    "start_anchor": f"a_{i}",
                    "end_anchor": f"a_{nxt}",
                    "curve": s["curve"],
                    "seam_allowance_mm": 0.0,
                }
            )

        trans = pdata.get("translation")
        rot = pdata.get("rotation")
        raw_transforms[pid] = {"translation": trans, "rotation": rot}
        arrange = _arrange_from_garmentcode_transform(pid, trans, rot, scale_to_m)

        panel: dict[str, Any] = {
            "id": pid,
            "fabric": fabric,
            "layer": int(pdata.get("layer", 0)),
            "grain_deg": 0.0,
            "particle_distance_mm": 20.0,
            "mesh_mode": "tri",
            "outer_loop": [a["pos"] for a in anchors],
            "named_edges": [
                {"name": seg_records[i]["name"], "vertex_indices": [i, (i + 1) % len(seg_records)]}
                for i in range(len(seg_records))
            ],
            "holes": [],
            "internal_lines": [],
            "zones": [],
            "local_refinements": [],
            "anchors": anchors,
            "curve_edges": curve_edges,
            "arrange": arrange,
        }

        # Tessellate B-Rep curves in Rust so `outer_loop` and `named_edges` carry exact sampled curves
        panel = native.tessellate_brep(panel, chord_tol_m=0.002)
        panels.append(panel)

    if not panels:
        raise ValueError("No valid panels extracted from GarmentCode JSON.")

    # Fill in default arrangements for any panels missing translation/rotation (or colliding at same theta)
    assign_default_arrangements(panels, body=body, profile=profile, overwrite=False)

    # Convert GarmentCode `stitches` directly into exact `SeamSpecV2` entries
    seams: list[dict[str, Any]] = []
    for s_idx, stitch in enumerate(stitches_raw):
        right_wrong = False
        if isinstance(stitch, (list, tuple)) and len(stitch) >= 2:
            side_a = stitch[0]
            side_b = stitch[1]
            if len(stitch) >= 3:
                flag = stitch[2]
                if isinstance(flag, str) and "wrong" in flag.lower():
                    right_wrong = True
                elif isinstance(flag, dict) and flag.get("right_wrong"):
                    right_wrong = True
                elif isinstance(flag, bool):
                    right_wrong = flag
        elif isinstance(stitch, dict):
            side_a = stitch.get("side_a") or stitch.get("a") or stitch.get("panel_a")
            side_b = stitch.get("side_b") or stitch.get("b") or stitch.get("panel_b")
            right_wrong = bool(stitch.get("right_wrong", False))
        else:
            warnings.append(f"Skipped unrecognized stitch entry at index {s_idx}.")
            continue

        if not isinstance(side_a, dict) or not isinstance(side_b, dict):
            warnings.append(f"Skipped malformed stitch entry at index {s_idx}.")
            continue

        pa_raw = str(side_a.get("panel", ""))
        pb_raw = str(side_b.get("panel", ""))
        ea_idx = int(side_a.get("edge", -1))
        eb_idx = int(side_b.get("edge", -1))

        pa_id = panel_id_map.get(pa_raw)
        pb_id = panel_id_map.get(pb_raw)
        ea_name = edge_name_map.get((pa_raw, ea_idx))
        eb_name = edge_name_map.get((pb_raw, eb_idx))

        if not (pa_id and pb_id and ea_name and eb_name):
            warnings.append(
                f"Skipped stitch #{s_idx}: unresolved reference ({pa_raw}:{ea_idx} <-> {pb_raw}:{eb_idx})."
            )
            continue

        # GarmentCode stitches default to face-to-face opposite traversal; `right_wrong` flips parity.
        # Using `auto` lets Rust garment-seam align endpoints in 3D without twisting, unless right_wrong is explicit.
        rev_a = edge_reversed_map.get((pa_raw, ea_idx), False)
        rev_b = edge_reversed_map.get((pb_raw, eb_idx), False)
        if right_wrong:
            reverse_mode = "forward" if (rev_a == rev_b) else "reversed"
        else:
            reverse_mode = "auto"

        seams.append(
            {
                "id": f"gc_stitch_{s_idx}_{pa_id}_{ea_name}_to_{pb_id}_{eb_name}",
                "side_m": [{"panel": pa_id, "edge": ea_name, "t0": 0.0, "t1": 1.0}],
                "side_n": [{"panel": pb_id, "edge": eb_name, "t0": 0.0, "t1": 1.0}],
                "reverse": reverse_mode,
                "seam_type": "flat",
                "seam_line_type": "custom",
                "fold_angle_deg": 180.0,
                "fold_strength": 0.0,
                "weld": True,
                "add_bend_across_weld": True,
                "compliance": 1e-6,
            }
        )

    # Validate meshing via Rust CDT
    mesh_diag = validate_panels_mesh_quality(panels, warnings)

    spec = assemble_garment_spec_v2(
        panels,
        seams=seams,
        name=doc_name,
        fabric=fabric,
        profile=profile,
        body=body,
    )

    if auto_sew:
        # Preserves explicit GarmentCode stitches when non-empty and runs length audit!
        auto_seam_report = auto_sew_and_audit(
            spec,
            length_tol_pct=length_tol_pct,
            alert_threshold_mm=25.4,
            replace_existing=False,
        )
    else:
        auto_seam_report = {
            "inferred_seams": [],
            "seams": seams,
            "preserved_existing": True,
            "seam_count": len(seams),
            "length_mismatch_alerts": [],
            "alert_count": 0,
            "threshold_mm": 25.4,
            "has_length_alerts": False,
            "max_diff_mm": 0.0,
            "summary": "Auto-sew disabled; preserved native GarmentCode stitches.",
        }

    heal_report: dict[str, Any] = {
        "source_format": "garmentcode",
        "inferred_unit": inferred_unit,
        "scale_to_m": scale_to_m,
        "panel_count": len(panels),
        "native_stitch_count": len(seams),
        "fixed_winding_count": fixed_winding_count,
        "curve_edge_counts": curve_edge_counts,
        "garmentcode_transforms": raw_transforms,
        "mesh_quality": mesh_diag,
        "warnings": list(warnings),
    }

    ok = bool(len(panels) > 0 and mesh_diag.get("all_meshed_ok", False))
    return IngestResult(
        ok=ok,
        source_format="garmentcode",
        spec=spec,
        heal_report=heal_report,
        auto_seam_report=auto_seam_report,
        warnings=warnings,
        panel_count=len(panels),
        seam_count=len(spec["seams"]),
    )


__all__ = ["ingest_garmentcode_json"]
