"""2D paper-pattern photo / PNG / JPG vectorizer into healed, sewable GarmentSpecV2.

Strict DAG Layer L2 (`ingest`): uses `PIL.Image`, `numpy`, `scipy.ndimage`,
`mrelay_garment.native`, `mrelay_garment.catalog`, `.auto_sew`, and stdlib.
"""

from __future__ import annotations

import base64
import io
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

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
    polygon_bbox,
    signed_area_2d,
    simplify_closed_rdp_2d,
    validate_panels_mesh_quality,
)

_DATA_URI_RE = re.compile(r"^\s*data:image/[A-Za-z0-9.+-]+(?:;[^,]*)?;base64,(.*)$", re.DOTALL | re.IGNORECASE)


def _load_raster_image(source: str | bytes | Path) -> tuple[Image.Image, str]:
    """Load an image from a filesystem path, raw bytes, or base64 data URI."""
    if isinstance(source, Path):
        img = Image.open(source)
        img.load()
        return img, source.stem or "raster_garment"

    if isinstance(source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(bytes(source)))
        img.load()
        return img, "raster_garment"

    text = str(source)
    m = _DATA_URI_RE.match(text)
    if m:
        raw = base64.b64decode(m.group(1).strip())
        img = Image.open(io.BytesIO(raw))
        img.load()
        return img, "raster_garment"

    if "\n" not in text and "\r" not in text and len(text) < 512:
        p = Path(text)
        if p.is_file():
            img = Image.open(p)
            img.load()
            return img, p.stem or "raster_garment"

    # Attempt raw base64 fallback
    raw = base64.b64decode(text.strip())
    img = Image.open(io.BytesIO(raw))
    img.load()
    return img, "raster_garment"


def _image_to_grayscale_u8(img: Image.Image) -> np.ndarray:
    """Convert PIL Image (including alpha-channel PNGs) into uint8 grayscale array."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        arr = np.asarray(rgba, dtype=np.float32)
        alpha = arr[:, :, 3] / 255.0
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        opaque = alpha > 0.5
        bg_val = 0.0 if (np.any(opaque) and float(np.median(lum[opaque])) > 200.0) else 255.0
        comp = lum * alpha + bg_val * (1.0 - alpha)
        return np.clip(np.rint(comp), 0, 255).astype(np.uint8)

    gray = img.convert("L")
    return np.asarray(gray, dtype=np.uint8)


def _otsu_threshold(gray_u8: np.ndarray) -> float:
    """Compute classic Otsu's optimal global threshold on a uint8 grayscale array."""
    hist, _ = np.histogram(gray_u8.ravel(), bins=256, range=(0, 256))
    total = float(gray_u8.size)
    if total <= 0.0:
        return 128.0

    prob = hist.astype(np.float64) / total
    omega = np.cumsum(prob)
    bins = np.arange(256, dtype=np.float64)
    mu = np.cumsum(prob * bins)
    mu_t = mu[-1]

    denom = omega * (1.0 - omega)
    valid = denom > 1e-12
    sigma_b2 = np.zeros(256, dtype=np.float64)
    sigma_b2[valid] = ((mu_t * omega[valid] - mu[valid]) ** 2) / denom[valid]

    best_idx = int(np.argmax(sigma_b2))
    return float(best_idx) + 0.5


def _segment_foreground_mask(gray_u8: np.ndarray) -> tuple[np.ndarray, str, float]:
    """Segment pattern foreground via automatic polarity detection + Otsu + closing + hole filling."""
    h, w = gray_u8.shape
    thresh = _otsu_threshold(gray_u8)

    # Sample image border margin to determine background polarity (white paper vs dark cutting mat)
    bw = max(2, min(h, w) // 40)
    border_samples = np.concatenate(
        [
            gray_u8[:bw, :].ravel(),
            gray_u8[-bw:, :].ravel(),
            gray_u8[:, :bw].ravel(),
            gray_u8[:, -bw:].ravel(),
        ]
    )
    border_median = float(np.median(border_samples))

    if border_median >= thresh:
        polarity = "dark_on_light"
        fg = gray_u8 < thresh
    else:
        polarity = "light_on_dark"
        fg = gray_u8 >= thresh

    # Gentle cross-kernel morphological closing bridges 1-2 px ink breaks without inflating straight edges
    cross = ndimage.generate_binary_structure(2, 1)
    fg = ndimage.binary_closing(fg, structure=cross, iterations=1)
    # Fill interior of closed outline patterns and eliminate interior dust/text pinholes
    fg = ndimage.binary_fill_holes(fg)
    # Remove isolated 1-px speckles without shrinking valid pattern shapes
    fg = ndimage.binary_opening(fg, structure=cross, iterations=1)
    return fg, polarity, thresh


def _trace_crack_outer_boundary(comp_mask: np.ndarray) -> list[tuple[float, float]]:
    """Trace exact ordered outer boundary of a binary component using directed grid-edge crack walking.

    Preserves all concavities (armholes, necklines, darts) with zero convex-hull distortion
    and zero pixel-erosion bias (`bbox` width/height and area match the foreground pixels exactly).
    Returns vertices in image coordinates `(x=col, y=row)` with CW orientation (which becomes CCW after Y-flip).
    """
    # Ensure interior holes are filled before tracing outer contour
    filled = ndimage.binary_fill_holes(comp_mask)
    padded = np.pad(filled, pad_width=1, mode="constant", constant_values=False)

    # Build directed boundary edges keeping foreground on the RIGHT in Y-down image coords (CW):
    # For each foreground pixel (r, c) occupying [c, c+1] x [r, r+1]:
    #   top edge    (r-1, c is bg): (c, r)     -> (c+1, r)     dir = 0 (+x)
    #   right edge  (r, c+1 is bg): (c+1, r)   -> (c+1, r+1)   dir = 1 (+y)
    #   bottom edge (r+1, c is bg): (c+1, r+1) -> (c, r+1)     dir = 2 (-x)
    #   left edge   (r, c-1 is bg): (c, r+1)   -> (c, r)       dir = 3 (-y)
    top_mask = padded[1:-1, 1:-1] & (~padded[:-2, 1:-1])
    right_mask = padded[1:-1, 1:-1] & (~padded[1:-1, 2:])
    bot_mask = padded[1:-1, 1:-1] & (~padded[2:, 1:-1])
    left_mask = padded[1:-1, 1:-1] & (~padded[1:-1, :-2])

    adj: dict[tuple[int, int], list[tuple[int, int, int]]] = {}

    def _add_edges(mask: np.ndarray, dx0: int, dy0: int, dx1: int, dy1: int, direction: int) -> None:
        rs, cs = np.nonzero(mask)
        # Coordinates shifted back to original unpadded image frame (0..W, 0..H)
        for r, c in zip(rs.tolist(), cs.tolist()):
            u = (c + dx0, r + dy0)
            v = (c + dx1, r + dy1)
            adj.setdefault(u, []).append((v[0], v[1], direction))

    _add_edges(top_mask, 0, 0, 1, 0, 0)
    _add_edges(right_mask, 1, 0, 1, 1, 1)
    _add_edges(bot_mask, 1, 1, 0, 1, 2)
    _add_edges(left_mask, 0, 1, 0, 0, 3)

    if not adj:
        return []

    # Start at the top-most, left-most vertex which is guaranteed to lie on the outer boundary
    start_v = min(adj.keys(), key=lambda pt: (pt[1], pt[0]))
    # Pick initial outgoing edge (prefer +x direction=0)
    start_opts = adj[start_v]
    first_edge = min(start_opts, key=lambda e: e[2])

    loop: list[tuple[int, int]] = [start_v]
    curr_v = (first_edge[0], first_edge[1])
    curr_dir = first_edge[2]
    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = {(start_v, curr_v)}

    # Direction priority at saddle vertices (degree 2): prefer sharpest right turn to stay on outer hull
    # Relative turns in Y-down CW order: right=(d+1)%4, straight=d, left=(d+3)%4, back=(d+2)%4
    max_steps = sum(len(v) for v in adj.values()) + 4
    steps = 0
    while curr_v != start_v and steps < max_steps:
        steps += 1
        loop.append(curr_v)
        cands = adj.get(curr_v)
        if not cands:
            break
        if len(cands) == 1:
            nxt = cands[0]
        else:
            turn_order = [(curr_dir + 1) % 4, curr_dir, (curr_dir + 3) % 4, (curr_dir + 2) % 4]
            nxt = None
            for desired_dir in turn_order:
                for cand in cands:
                    if cand[2] == desired_dir and (curr_v, (cand[0], cand[1])) not in visited_edges:
                        nxt = cand
                        break
                if nxt is not None:
                    break
            if nxt is None:
                nxt = cands[0]
        nxt_v = (nxt[0], nxt[1])
        visited_edges.add((curr_v, nxt_v))
        curr_v = nxt_v
        curr_dir = nxt[2]

    if len(loop) < 4:
        return []

    # Convert unit crack-code edges to mid-edge marching-squares contour points (eliminates 90-deg
    # staircase corners on diagonals while keeping exact x_min/x_max/y_min/y_max on axis-aligned edges)
    n_raw = len(loop)
    marching: list[tuple[float, float]] = [
        (
            0.5 * (loop[i][0] + loop[(i + 1) % n_raw][0]),
            0.5 * (loop[i][1] + loop[(i + 1) % n_raw][1]),
        )
        for i in range(n_raw)
    ]

    # Collapse strictly collinear runs while keeping all bend/corner vertices
    collapsed: list[tuple[float, float]] = []
    n = len(marching)
    for i in range(n):
        p_prev = marching[(i - 1) % n]
        p_curr = marching[i]
        p_next = marching[(i + 1) % n]
        dx1, dy1 = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
        dx2, dy2 = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        if abs(dx1 * dy2 - dy1 * dx2) > 1e-9:
            collapsed.append(p_curr)

    return collapsed if len(collapsed) >= 3 else marching


def _corner_preserving_smooth_2d(
    pts: list[list[float]],
    *,
    sharp_corner_interior_deg: float = 145.0,
    iterations: int = 2,
    alpha: float = 0.28,
) -> list[list[float]]:
    """Gentle Taubin-style corner-preserving smoothing on a closed 2D polygon.

    Vertices whose interior angle is `< sharp_corner_interior_deg` (default 145 deg) are pinned
    at their exact positions, while smooth curved segments (armholes, necklines) are denoised
    without shrinking enclosed area.
    """
    n = len(pts)
    if n < 5 or iterations <= 0:
        return [list(p) for p in pts]

    # Identify sharp corners (interior angle < 145 deg)
    pinned = [False] * n
    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]
        u1x, u1y = p_prev[0] - p_curr[0], p_prev[1] - p_curr[1]
        u2x, u2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        l1 = math.hypot(u1x, u1y)
        l2 = math.hypot(u2x, u2y)
        if l1 <= 1e-9 or l2 <= 1e-9:
            pinned[i] = True
            continue
        cos_int = max(-1.0, min(1.0, (u1x * u2x + u1y * u2y) / (l1 * l2)))
        interior_deg = math.degrees(math.acos(cos_int))
        if interior_deg < sharp_corner_interior_deg:
            pinned[i] = True

    curr = [list(p) for p in pts]
    mu = -0.30  # Mild Taubin anti-shrinkage factor
    for _ in range(iterations):
        # Forward smoothing pass
        nxt = [list(p) for p in curr]
        for i in range(n):
            if pinned[i]:
                continue
            p0 = curr[(i - 1) % n]
            p1 = curr[i]
            p2 = curr[(i + 1) % n]
            mid_x = 0.5 * (p0[0] + p2[0])
            mid_y = 0.5 * (p0[1] + p2[1])
            nxt[i] = [
                p1[0] + alpha * (mid_x - p1[0]),
                p1[1] + alpha * (mid_y - p1[1]),
            ]
        # Reverse inflation pass (prevents concave/convex curve shrinkage)
        curr2 = [list(p) for p in nxt]
        for i in range(n):
            if pinned[i]:
                continue
            p0 = nxt[(i - 1) % n]
            p1 = nxt[i]
            p2 = nxt[(i + 1) % n]
            mid_x = 0.5 * (p0[0] + p2[0])
            mid_y = 0.5 * (p0[1] + p2[1])
            curr2[i] = [
                p1[0] + mu * (mid_x - p1[0]),
                p1[1] + mu * (mid_y - p1[1]),
            ]
        curr = curr2

    return curr


def _convex_hull_area_2d(pts: list[list[float]]) -> float:
    """Andrew's monotone chain 2D convex hull area (diagnostic for concavity verification)."""
    uniq = sorted({(float(p[0]), float(p[1])) for p in pts})
    if len(uniq) < 3:
        return 0.0

    def _cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in uniq:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(uniq):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return abs(signed_area_2d([[p[0], p[1]] for p in hull]))


def ingest_raster_pattern_image(
    source: str | bytes | Path,
    *,
    px_per_mm: float | None = None,
    calibration_square_cm: float = 10.0,
    auto_sew: bool = True,
    length_tol_pct: float = 0.15,
    rdp_eps_mm: float = 0.5,
    fabric: str = "cotton_poplin",
    body: BodyMeasurements | None = None,
    profile: str = "womens_bunka",
) -> IngestResult:
    """Vectorize a 2D paper-pattern PNG/JPG photo into healed, B-Rep promoted, Rust-meshed GarmentSpecV2."""
    img, doc_name = _load_raster_image(source)
    gray_u8 = _image_to_grayscale_u8(img)
    img_h, img_w = gray_u8.shape
    warnings: list[str] = []

    fg_mask, polarity, otsu_thresh = _segment_foreground_mask(gray_u8)

    # Connected component labeling (8-connected for region grouping)
    labeled, num_features = ndimage.label(fg_mask, structure=np.ones((3, 3), dtype=np.int32))
    slices = ndimage.find_objects(labeled)

    min_area_px = max(64, int(0.0005 * img_h * img_w))
    max_area_px_limit = int(0.85 * img_h * img_w)

    components: list[dict[str, Any]] = []
    for label_id in range(1, num_features + 1):
        sl = slices[label_id - 1]
        if sl is None:
            continue
        sy, sx = sl
        sub_mask = labeled[sy, sx] == label_id
        area_px = int(np.count_nonzero(sub_mask))
        if area_px < min_area_px or area_px > max_area_px_limit:
            continue
        bh = int(sy.stop - sy.start)
        bw = int(sx.stop - sx.start)
        if bw < 8 or bh < 8:
            continue
        aspect = float(bw) / float(bh)
        rectangularity = float(area_px) / float(bw * bh)
        cx = 0.5 * (sx.start + sx.stop)
        cy = 0.5 * (sy.start + sy.stop)
        components.append(
            {
                "label_id": label_id,
                "slice": sl,
                "sub_mask": sub_mask,
                "x0": int(sx.start),
                "y0": int(sy.start),
                "x1": int(sx.stop),
                "y1": int(sy.stop),
                "bw": bw,
                "bh": bh,
                "cx": cx,
                "cy": cy,
                "area_px": area_px,
                "aspect": aspect,
                "rectangularity": rectangularity,
            }
        )

    if not components:
        raise ValueError("No valid foreground pattern components detected in raster image.")

    # Auto-detect calibration square (high rectangularity > 0.90, aspect in [0.92, 1.08], smaller than garment panels)
    cal_detected = False
    cal_comp_idx: int | None = None
    cal_side_px: float | None = None
    scale_source = "explicit_px_per_mm"

    max_comp_area = max(c["area_px"] for c in components)
    if px_per_mm is None and calibration_square_cm > 0.0 and len(components) >= 2:
        cal_candidates: list[tuple[float, int]] = []
        for idx, c in enumerate(components):
            if (
                c["rectangularity"] > 0.90
                and 0.92 <= c["aspect"] <= 1.08
                and c["area_px"] < 0.65 * max_comp_area
                and min(c["bw"], c["bh"]) >= 16
            ):
                # Prefer highest rectangularity and closest-to-1.0 aspect ratio
                score = c["rectangularity"] - 2.0 * abs(c["aspect"] - 1.0)
                cal_candidates.append((score, idx))
        if cal_candidates:
            cal_candidates.sort(key=lambda pair: (-pair[0], components[pair[1]]["area_px"]))
            cal_comp_idx = cal_candidates[0][1]
            cc = components[cal_comp_idx]
            bbox_side = 0.5 * (cc["bw"] + cc["bh"])
            area_side = math.sqrt(float(cc["area_px"]))
            cal_side_px = area_side if abs(area_side - bbox_side) <= 2.5 else bbox_side
            px_per_mm = cal_side_px / (float(calibration_square_cm) * 10.0)
            cal_detected = True
            scale_source = f"calibration_square_{calibration_square_cm:g}cm"

    panel_comps = [c for idx, c in enumerate(components) if idx != cal_comp_idx]
    if not panel_comps:
        panel_comps = components
        cal_detected = False

    # Fallback scale heuristic: tallest garment panel height = 0.45 m bodice height
    if px_per_mm is None or px_per_mm <= 0.0:
        max_h_px = max(float(c["bh"]) for c in panel_comps)
        px_per_mm = max_h_px / 450.0  # 0.45 m = 450 mm
        scale_source = "bodice_height_heuristic_0.45m"
        warnings.append(
            f"No calibration square or px_per_mm supplied; estimated scale ({px_per_mm:.4f} px/mm) "
            "using 0.45 m bodice-height heuristic."
        )

    px_per_m = float(px_per_mm) * 1000.0
    mm_per_px = 1.0 / float(px_per_mm)

    # Sort panels deterministically left-to-right (then top-to-bottom)
    panel_comps.sort(key=lambda c: (c["cx"], c["cy"]))

    panels: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    panel_concavities: dict[str, float] = {}
    heal_totals: dict[str, int] = {
        "dedup_vertices": 0,
        "closed_gaps": 0,
        "removed_micro_edges": 0,
        "fixed_winding_count": 0,
        "clipped_bowties": 0,
        "simplified_vertices": 0,
    }

    for p_idx, comp in enumerate(panel_comps):
        boundary_local = _trace_crack_outer_boundary(comp["sub_mask"])
        if len(boundary_local) < 3:
            warnings.append(f"Skipped raster component #{comp['label_id']}: contour tracing produced < 3 vertices.")
            continue

        # Shift to full image coords and flip Y-down -> Y-up in meters
        x0_off = float(comp["x0"])
        y0_off = float(comp["y0"])
        pts_m = [
            [(pt[0] + x0_off) / px_per_m, (float(img_h) - (pt[1] + y0_off)) / px_per_m]
            for pt in boundary_local
        ]

        # Enforce CCW winding before simplification
        if signed_area_2d(pts_m) < 0.0:
            pts_m.reverse()

        # Effective RDP tolerance removes 1-px staircase quantization while honoring rdp_eps_mm
        eff_rdp_m = max(float(rdp_eps_mm) / 1000.0, 1.35 / px_per_m)
        before_n = len(pts_m)
        pts_simp = simplify_closed_rdp_2d(pts_m, eff_rdp_m)
        heal_totals["simplified_vertices"] += max(0, before_n - len(pts_simp))

        # Apply gentle corner-preserving smoothing (pinning sharp corners < 145 deg)
        pts_smooth = _corner_preserving_smooth_2d(
            pts_simp,
            sharp_corner_interior_deg=145.0,
            iterations=2,
            alpha=0.25,
        )

        try:
            healed_poly, hstats = heal_polygon_2d(
                pts_smooth,
                gap_tol_m=0.002,
                micro_edge_m=max(0.0005, 0.6 * mm_per_px / 1000.0),
                rdp_eps_m=0.0,
            )
        except ValueError as exc:
            warnings.append(f"Skipped degenerate raster component #{comp['label_id']}: {exc}")
            continue

        heal_totals["dedup_vertices"] += int(hstats["dedup_vertices"])
        heal_totals["closed_gaps"] += int(hstats["closed_gaps"])
        heal_totals["removed_micro_edges"] += int(hstats["removed_micro_edges"])
        heal_totals["fixed_winding_count"] += 1 if hstats["fixed_winding"] else 0
        heal_totals["clipped_bowties"] += int(hstats["clipped_bowties"])

        # Diagnostic solidity (area / convex_hull_area) to confirm concavity preservation
        poly_area = abs(signed_area_2d(healed_poly))
        hull_area = _convex_hull_area_2d(healed_poly)
        solidity = poly_area / max(hull_area, 1e-12)

        # Assign intuitive front/back IDs when 2 torso-like panels are present
        if len(panel_comps) == 2:
            is_back = p_idx == 1
            base_id = "bodice_back" if is_back else "bodice_front"
        else:
            is_back = (p_idx % 2 == 1) and len(panel_comps) <= 4
            base_id = f"raster_panel_{p_idx}"

        pid = make_unique_id(base_id, used_ids)
        panel_concavities[pid] = round(solidity, 4)

        named_edges = assign_semantic_named_edges_2d(healed_poly, is_back_panel=is_back)

        panel: dict[str, Any] = {
            "id": pid,
            "fabric": fabric,
            "layer": 0,
            "grain_deg": 0.0,
            "particle_distance_mm": 20.0,
            "mesh_mode": "tri",
            "outer_loop": healed_poly,
            "named_edges": named_edges,
            "holes": [],
            "internal_lines": [],
            "zones": [],
            "local_refinements": [],
        }

        try:
            panel = native.promote_to_brep(panel)
        except Exception as exc:
            warnings.append(f"B-Rep promotion skipped for raster panel '{pid}': {exc}")

        panels.append(panel)

    if not panels:
        raise ValueError("No valid panels remained after raster contour healing.")

    # Assign 3D bv_wrap placements around avatar
    assign_default_arrangements(panels, body=body, profile=profile, overwrite=True)

    # Validate meshing via Rust CDT
    mesh_diag = validate_panels_mesh_quality(panels, warnings)

    # Compute recovered physical bbox dimensions per panel for diagnostics
    panel_dimensions_m: dict[str, dict[str, float]] = {}
    for p in panels:
        x0, y0, x1, y1 = polygon_bbox(p["outer_loop"])
        panel_dimensions_m[p["id"]] = {
            "width_m": round(x1 - x0, 5),
            "height_m": round(y1 - y0, 5),
            "area_m2": round(abs(signed_area_2d(p["outer_loop"])), 6),
            "solidity": panel_concavities.get(p["id"], 1.0),
        }

    heal_report: dict[str, Any] = {
        "source_format": "image",
        "image_size_px": [int(img_w), int(img_h)],
        "polarity": polarity,
        "otsu_threshold": round(otsu_thresh, 2),
        "scale_source": scale_source,
        "calibration_square_detected": cal_detected,
        "calibration_square_cm": float(calibration_square_cm),
        "calibration_square_side_px": round(cal_side_px, 3) if cal_side_px is not None else None,
        "px_per_mm": round(float(px_per_mm), 6),
        "scale_to_m": round(1.0 / px_per_m, 8),
        "panel_count": len(panels),
        "panel_dimensions_m": panel_dimensions_m,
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
        source_format="image",
        spec=spec,
        heal_report=heal_report,
        auto_seam_report=auto_seam_report,
        warnings=warnings,
        panel_count=len(panels),
        seam_count=len(spec["seams"]),
    )


__all__ = ["ingest_raster_pattern_image"]
