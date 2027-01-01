"""Auto-sewing, sewing length auditing, and shared Layer-L2 ingestion utilities.

Strict DAG Layer L2 (`ingest`): imports only from `mrelay_garment.native`,
`mrelay_garment.fabrics`, `mrelay_garment.catalog`, stdlib, and numeric/image libs.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from typing import Any

from mrelay_garment import native
from mrelay_garment.catalog.measurements import BodyMeasurements, get_profile


@dataclass
class IngestResult:
    """Standardized output envelope for all raw 2D pattern ingestion pipelines."""

    ok: bool
    source_format: str
    spec: dict[str, Any]
    heal_report: dict[str, Any]
    auto_seam_report: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    panel_count: int = 0
    seam_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "source_format": str(self.source_format),
            "spec": self.spec,
            "heal_report": self.heal_report,
            "auto_seam_report": self.auto_seam_report,
            "warnings": list(self.warnings),
            "panel_count": int(self.panel_count),
            "seam_count": int(self.seam_count),
        }


# ============================================================================
# Shared 2D Geometry & Healing Utilities (Layer L2)
# ============================================================================


def sanitize_panel_id(raw: str | None, fallback_idx: int = 0, prefix: str = "panel") -> str:
    """Normalize an arbitrary CAD/SVG/JSON label into a clean snake_case panel ID."""
    text = (raw or "").strip()
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()
    if not cleaned:
        return f"{prefix}_{fallback_idx}"
    if cleaned[0].isdigit():
        cleaned = f"{prefix}_{cleaned}"
    return cleaned


def make_unique_id(base: str, used: set[str]) -> str:
    """Ensure deterministic unique panel/edge ID within a set."""
    if base not in used:
        used.add(base)
        return base
    k = 1
    while f"{base}_{k}" in used:
        k += 1
    out = f"{base}_{k}"
    used.add(out)
    return out


def dist_2d(a: tuple[float, float] | list[float], b: tuple[float, float] | list[float]) -> float:
    return math.hypot(float(b[0]) - float(a[0]), float(b[1]) - float(a[1]))


def signed_area_2d(pts: list[list[float]] | list[tuple[float, float]]) -> float:
    """Signed area of a 2D polygon (>0 for CCW, <0 for CW)."""
    n = len(pts)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        acc += x0 * y1 - x1 * y0
    return 0.5 * acc


def polygon_bbox(pts: list[list[float]] | list[tuple[float, float]]) -> tuple[float, float, float, float]:
    """Return `(x_min, y_min, x_max, y_max)`."""
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def polyline_length_2d(pts: list[list[float]] | list[tuple[float, float]]) -> float:
    if len(pts) < 2:
        return 0.0
    total = 0.0
    for i in range(len(pts) - 1):
        total += dist_2d(pts[i], pts[i + 1])
    return total


def point_in_polygon_2d(pt: tuple[float, float] | list[float], poly: list[list[float]]) -> bool:
    """Ray-casting point-in-polygon test."""
    n = len(poly)
    if n < 3:
        return False
    px, py = float(pt[0]), float(pt[1])
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi + 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def point_to_segment_dist_2d(
    p: tuple[float, float] | list[float],
    a: tuple[float, float] | list[float],
    b: tuple[float, float] | list[float],
) -> float:
    px, py = float(p[0]), float(p[1])
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-16:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def point_to_polygon_boundary_dist_2d(
    p: tuple[float, float] | list[float],
    poly: list[list[float]],
) -> float:
    n = len(poly)
    if n == 0:
        return float("inf")
    best = float("inf")
    for i in range(n):
        d = point_to_segment_dist_2d(p, poly[i], poly[(i + 1) % n])
        if d < best:
            best = d
    return best


def _rdp_open_indices(pts: list[list[float]], eps: float, i0: int, i1: int, keep: list[bool]) -> None:
    if i1 <= i0 + 1:
        return
    a = pts[i0]
    b = pts[i1]
    max_d = 0.0
    max_idx = i0
    for idx in range(i0 + 1, i1):
        d = point_to_segment_dist_2d(pts[idx], a, b)
        if d > max_d:
            max_d = d
            max_idx = idx
    if max_d > eps:
        keep[max_idx] = True
        _rdp_open_indices(pts, eps, i0, max_idx, keep)
        _rdp_open_indices(pts, eps, max_idx, i1, keep)


def simplify_closed_rdp_2d(pts: list[list[float]], eps_m: float) -> list[list[float]]:
    """Closed-loop Ramer-Douglas-Peucker simplification preserving farthest corner anchors."""
    n = len(pts)
    if n <= 3 or eps_m <= 0.0:
        return [list(p) for p in pts]
    # Pick farthest pair of vertices for split (for huge polygons, stride-sample first to stay fast)
    step = max(1, n // 256)
    best_d2 = -1.0
    ia, ib = 0, n // 2
    sample_indices = list(range(0, n, step))
    for idx_i, i in enumerate(sample_indices):
        pi = pts[i]
        for j in sample_indices[idx_i + 1 :]:
            pj = pts[j]
            d2 = (pj[0] - pi[0]) ** 2 + (pj[1] - pi[1]) ** 2
            if d2 > best_d2:
                best_d2 = d2
                ia, ib = i, j
    if ia > ib:
        ia, ib = ib, ia

    arc1 = pts[ia : ib + 1]
    keep1 = [False] * len(arc1)
    keep1[0] = True
    keep1[-1] = True
    _rdp_open_indices(arc1, eps_m, 0, len(arc1) - 1, keep1)

    arc2 = pts[ib:] + pts[: ia + 1]
    keep2 = [False] * len(arc2)
    keep2[0] = True
    keep2[-1] = True
    _rdp_open_indices(arc2, eps_m, 0, len(arc2) - 1, keep2)

    out: list[list[float]] = [arc1[k] for k in range(len(arc1)) if keep1[k]]
    out.extend(arc2[k] for k in range(1, len(arc2) - 1) if keep2[k])
    if len(out) < 3:
        return [list(p) for p in pts]
    return out


def _seg_intersect_2d(
    a: list[float],
    b: list[float],
    c: list[float],
    d: list[float],
) -> tuple[float, float, list[float]] | None:
    rx, ry = b[0] - a[0], b[1] - a[1]
    sx, sy = d[0] - c[0], d[1] - c[1]
    denom = rx * sy - ry * sx
    if abs(denom) < 1e-12:
        return None
    qpx, qpy = c[0] - a[0], c[1] - a[1]
    t = (qpx * sy - qpy * sx) / denom
    u = (qpx * ry - qpy * rx) / denom
    if -1e-7 <= t <= 1.0 + 1e-7 and -1e-7 <= u <= 1.0 + 1e-7:
        tc = max(0.0, min(1.0, t))
        uc = max(0.0, min(1.0, u))
        return tc, uc, [a[0] + tc * rx, a[1] + tc * ry]
    return None


def heal_polygon_2d(
    pts: list[list[float]] | list[tuple[float, float]],
    *,
    gap_tol_m: float = 0.002,
    micro_edge_m: float = 0.0005,
    rdp_eps_m: float = 0.0,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Heal a raw 2D closed polygon loop in meters: dedup, micro-edge removal, RDP, CCW, bowtie clip."""
    stats: dict[str, Any] = {
        "dedup_vertices": 0,
        "closed_gaps": 0,
        "removed_micro_edges": 0,
        "fixed_winding": False,
        "clipped_bowties": 0,
        "simplified_vertices": 0,
    }
    finite = [
        [float(p[0]), float(p[1])]
        for p in pts
        if math.isfinite(float(p[0])) and math.isfinite(float(p[1]))
    ]
    if len(finite) < 3:
        raise ValueError("Raw polygon has fewer than 3 finite vertices.")

    dedup_eps = 1e-5
    micro_tol = max(1e-5, float(micro_edge_m))

    poly: list[list[float]] = []
    for p in finite:
        if poly and dist_2d(p, poly[-1]) <= dedup_eps:
            stats["dedup_vertices"] += 1
            continue
        poly.append(p)

    if len(poly) >= 3:
        d_close = dist_2d(poly[0], poly[-1])
        if d_close <= dedup_eps:
            poly.pop()
            stats["dedup_vertices"] += 1
        elif gap_tol_m > dedup_eps and d_close <= gap_tol_m:
            poly.pop()
            stats["closed_gaps"] += 1

    if len(poly) < 3:
        raise ValueError("Polygon collapsed below 3 vertices after deduplication.")

    # Remove micro-edges & 180-deg foldback spikes
    changed = True
    guard = 0
    while changed and len(poly) > 3 and guard < 10_000:
        changed = False
        guard += 1
        n = len(poly)
        for i in range(n):
            a = poly[i]
            b = poly[(i + 1) % n]
            if dist_2d(a, b) < micro_tol:
                poly.pop((i + 1) % n)
                stats["removed_micro_edges"] += 1
                changed = True
                break
            prev = poly[(i - 1) % n]
            v1x, v1y = a[0] - prev[0], a[1] - prev[1]
            v2x, v2y = b[0] - a[0], b[1] - a[1]
            l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            if l1 > 1e-9 and l2 > 1e-9:
                cos_ang = (v1x * v2x + v1y * v2y) / (l1 * l2)
                if cos_ang < -0.9995:
                    poly.pop(i)
                    stats["removed_micro_edges"] += 1
                    changed = True
                    break

    if rdp_eps_m > 0.0 and len(poly) > 4:
        before = len(poly)
        simp = simplify_closed_rdp_2d(poly, rdp_eps_m)
        if len(simp) >= 3 and len(simp) < before:
            stats["simplified_vertices"] += before - len(simp)
            poly = simp

    if signed_area_2d(poly) < 0.0:
        poly.reverse()
        stats["fixed_winding"] = True

    # Clip self-intersections / bowties keeping dominant positive-area loop
    max_iters = max(32, len(poly) * 4)
    for _ in range(max_iters):
        n = len(poly)
        if n < 4:
            break
        crossing: tuple[int, int, list[float]] | None = None
        for i in range(n):
            a = poly[i]
            b = poly[(i + 1) % n]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                c = poly[j]
                d = poly[(j + 1) % n]
                hit = _seg_intersect_2d(a, b, c, d)
                if hit is not None:
                    t, u, xpt = hit
                    if (1e-5 < t < 1.0 - 1e-5) or (1e-5 < u < 1.0 - 1e-5):
                        crossing = (i, j, xpt)
                        break
            if crossing is not None:
                break
        if crossing is None:
            break
        i, j, xpt = crossing
        loop1 = [xpt] + poly[i + 1 : j + 1]
        loop2 = [xpt] + poly[j + 1 :] + poly[: i + 1]

        def _dedup(lp: list[list[float]]) -> list[list[float]]:
            res: list[list[float]] = []
            for p in lp:
                if not res or dist_2d(p, res[-1]) > dedup_eps:
                    res.append(p)
            if len(res) > 2 and dist_2d(res[0], res[-1]) <= dedup_eps:
                res.pop()
            return res

        loop1 = _dedup(loop1)
        loop2 = _dedup(loop2)
        poly = loop1 if abs(signed_area_2d(loop1)) >= abs(signed_area_2d(loop2)) else loop2
        if signed_area_2d(poly) < 0.0:
            poly.reverse()
        stats["clipped_bowties"] += 1

    # Final micro-edge pass
    i = 0
    while i < len(poly) and len(poly) > 3:
        nxt = (i + 1) % len(poly)
        if dist_2d(poly[i], poly[nxt]) < micro_tol:
            poly.pop(nxt)
            stats["removed_micro_edges"] += 1
        else:
            i += 1

    if signed_area_2d(poly) < 0.0:
        poly.reverse()

    if len(poly) < 3 or signed_area_2d(poly) <= 1e-8:
        raise ValueError("Healed polygon is degenerate (area <= 1e-8 m^2 or < 3 vertices).")

    return [[round(p[0], 6), round(p[1], 6)] for p in poly], stats


# ============================================================================
# Semantic Edge Naming & 3D Arrangement Placement
# ============================================================================


def assign_semantic_named_edges_2d(
    outer_loop: list[list[float]],
    *,
    is_back_panel: bool = False,
    corner_angle_deg: float = 28.0,
) -> list[dict[str, Any]]:
    """Detect structural corners and assign tailoring semantic edge names aligned with Rust `auto_infer_seams`."""
    n = len(outer_loop)
    if n < 3:
        return []

    cos_thresh = math.cos(math.radians(corner_angle_deg))
    x_min, y_min, x_max, y_max = polygon_bbox(outer_loop)
    w = max(x_max - x_min, 1e-6)
    h = max(y_max - y_min, 1e-6)
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    half_w = 0.5 * w
    half_h = 0.5 * h

    # Detect sharp corners using local chord vectors (~10 mm lookback/lookahead for discretized curves)
    chord_window = min(0.014, 0.06 * min(w, h))
    raw_corners: list[tuple[int, float]] = []
    for i in range(n):
        p_curr = outer_loop[i]
        # Walk backward until distance >= chord_window (or 1 vertex)
        k_prev = (i - 1) % n
        acc_b = dist_2d(p_curr, outer_loop[k_prev])
        steps_b = 1
        while acc_b < chord_window and steps_b < max(2, n // 10):
            nxt_prev = (k_prev - 1) % n
            if nxt_prev == i:
                break
            acc_b += dist_2d(outer_loop[k_prev], outer_loop[nxt_prev])
            k_prev = nxt_prev
            steps_b += 1

        k_next = (i + 1) % n
        acc_f = dist_2d(p_curr, outer_loop[k_next])
        steps_f = 1
        while acc_f < chord_window and steps_f < max(2, n // 10):
            nxt_next = (k_next + 1) % n
            if nxt_next == i:
                break
            acc_f += dist_2d(outer_loop[k_next], outer_loop[nxt_next])
            k_next = nxt_next
            steps_f += 1

        # Exact adjacent angle AND chord-window angle (take sharpest local turn, avoiding micro noise)
        p_prev_adj = outer_loop[(i - 1) % n]
        p_next_adj = outer_loop[(i + 1) % n]
        v1x, v1y = p_curr[0] - p_prev_adj[0], p_curr[1] - p_prev_adj[1]
        v2x, v2y = p_next_adj[0] - p_curr[0], p_next_adj[1] - p_curr[1]
        l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
        cos_adj = ((v1x * v2x + v1y * v2y) / (l1 * l2)) if (l1 > 1e-8 and l2 > 1e-8) else 1.0

        w1x, w1y = p_curr[0] - outer_loop[k_prev][0], p_curr[1] - outer_loop[k_prev][1]
        w2x, w2y = outer_loop[k_next][0] - p_curr[0], outer_loop[k_next][1] - p_curr[1]
        wl1, wl2 = math.hypot(w1x, w1y), math.hypot(w2x, w2y)
        cos_win = ((w1x * w2x + w1y * w2y) / (wl1 * wl2)) if (wl1 > 1e-8 and wl2 > 1e-8) else 1.0

        # A true geometric corner has both a significant chord-window turn and local support
        eff_cos = max(cos_adj, cos_win) if n > 12 else cos_adj
        if eff_cos < cos_thresh:
            turn_deg = math.degrees(math.acos(max(-1.0, min(1.0, eff_cos))))
            raw_corners.append((i, turn_deg))

    # Non-maximum suppression: merge corners closer than min_corner_sep along perimeter
    min_corner_sep = min(0.018, 0.07 * min(w, h))
    corners: list[int] = []
    if raw_corners:
        # Sort by index, cluster adjacent corners within min_corner_sep
        clusters: list[list[tuple[int, float]]] = [[raw_corners[0]]]
        for item in raw_corners[1:]:
            prev_idx = clusters[-1][-1][0]
            if dist_2d(outer_loop[item[0]], outer_loop[prev_idx]) < min_corner_sep:
                clusters[-1].append(item)
            else:
                clusters.append([item])
        # Wrap-around cluster merge
        if (
            len(clusters) > 1
            and dist_2d(outer_loop[clusters[0][0][0]], outer_loop[clusters[-1][-1][0]]) < min_corner_sep
        ):
            clusters[0] = clusters[-1] + clusters[0]
            clusters.pop()
        for cl in clusters:
            best = max(cl, key=lambda pair: pair[1])
            corners.append(best[0])
        corners = sorted(set(corners))

    if len(corners) < 3:
        if n <= 8:
            corners = list(range(n))
        else:
            q = n // 4
            corners = [0, q, 2 * q, 3 * q]

    m = len(corners)
    chains: list[list[int]] = []
    for k in range(m):
        start = corners[k]
        end = corners[(k + 1) % m]
        ch = [start]
        cur = start
        while cur != end:
            cur = (cur + 1) % n
            ch.append(cur)
        chains.append(ch)

    # Exact 4-sided semantic naming matching Rust `auto_assign_named_edges` (top/bottom/left/right)
    if len(chains) == 4:
        scores: list[list[float]] = []
        for ch in chains:
            mx = sum(outer_loop[vi][0] for vi in ch) / len(ch)
            my = sum(outer_loop[vi][1] for vi in ch) / len(ch)
            nx = (mx - cx) / half_w
            ny = (my - cy) / half_h
            scores.append([ny, -ny, -nx, nx])
        names4 = ["top", "bottom", "left", "right"]
        best_perm = (0, 1, 2, 3)
        best_sc = -1e18
        import itertools

        for perm in itertools.permutations(range(4)):
            sc = sum(scores[idx][perm[idx]] for idx in range(4))
            if sc > best_sc:
                best_sc = sc
                best_perm = perm
        return [
            {"name": names4[best_perm[idx]], "vertex_indices": ch}
            for idx, ch in enumerate(chains)
        ]

    # Multi-edge bodice/garment panel semantic classification (5..16 edges)
    used_names: set[str] = set()
    named: list[dict[str, Any]] = []

    def _side_label(nx_val: float) -> str:
        # On front panel (+X is wearer's right); on back panel wrapped at 180 deg (+X is wearer's left)
        if not is_back_panel:
            return "right" if nx_val >= 0.0 else "left"
        return "left" if nx_val >= 0.0 else "right"

    # Pre-compute geometric features per chain
    chain_info: list[dict[str, Any]] = []
    for idx, ch in enumerate(chains):
        pts_c = [outer_loop[vi] for vi in ch]
        mx = sum(p[0] for p in pts_c) / len(pts_c)
        my = sum(p[1] for p in pts_c) / len(pts_c)
        nx = (mx - cx) / half_w
        ny = (my - cy) / half_h
        dx = pts_c[-1][0] - pts_c[0][0]
        dy = pts_c[-1][1] - pts_c[0][1]
        chord = math.hypot(dx, dy)
        arc = polyline_length_2d(pts_c)
        curviness = (arc / max(chord, 1e-6)) - 1.0
        chain_info.append(
            {
                "idx": idx,
                "chain": ch,
                "nx": nx,
                "ny": ny,
                "dx": dx,
                "dy": dy,
                "arc": arc,
                "curviness": curviness,
                "y_min": min(p[1] for p in pts_c),
                "y_max": max(p[1] for p in pts_c),
            }
        )

    # Identify top-center neckline & bottom hem first
    for info in chain_info:
        nx = info["nx"]
        ny = info["ny"]
        dx = abs(info["dx"])
        dy = abs(info["dy"])

        # Bottom horizontal hem
        if ny < -0.60 and dx >= dy * 0.7:
            base = "hem"
        # Top center neckline cutout
        elif ny > 0.40 and abs(nx) < 0.38 and dx >= dy * 0.45:
            # Distinct front vs back label avoids sealing neckline shut in sleeveless auto-sew
            base = "top_neckline_back" if is_back_panel else "top_neckline_front"
        # Top sloping shoulders (left / right of center)
        elif ny > 0.58 and abs(nx) >= 0.20 and dx >= dy * 0.55:
            base = f"shoulder_{_side_label(nx)}"
        # Lower vertical side seam
        elif abs(nx) > 0.55 and ny < 0.25 and dy >= dx * 0.7:
            base = f"side_{_side_label(nx)}"
        # Upper side curved armhole (concave opening)
        elif abs(nx) > 0.45 and ny >= 0.15 and ny <= 0.85:
            base = (
                f"armhole_open_b_{_side_label(nx)}"
                if is_back_panel
                else f"armhole_open_f_{_side_label(nx)}"
            )
        # Full vertical side edge (if no separate armhole)
        elif abs(nx) > 0.55 and dy >= dx * 0.8:
            base = f"side_{_side_label(nx)}"
        else:
            base = f"edge_{info['idx']}"

        name = make_unique_id(base, used_names)
        named.append({"name": name, "vertex_indices": info["chain"]})

    return named


def assign_default_arrangements(
    panels: list[dict[str, Any]],
    body: BodyMeasurements | None = None,
    profile: str = "womens_bunka",
    *,
    overwrite: bool = False,
) -> None:
    """Assign sensible 3D `bv_wrap` placement around torso/pelvis/legs/arms so imported panels drape cleanly."""
    if not panels:
        return
    _ = body or get_profile(profile)["default_body"]

    # First pass: determine target bv_group and explicit theta from panel ID + dimensions
    group_indices: dict[str, list[int]] = {}
    explicit_theta: dict[int, float] = {}
    panel_group: list[str] = []

    sleeve_count = 0
    leg_count = 0

    for idx, panel in enumerate(panels):
        existing = panel.get("arrange")
        if existing and not overwrite:
            # Check whether all panels are stacked at identical default (theta_deg == 0)
            panel_group.append(str(existing.get("group", "torso")))
            continue

        pid = str(panel.get("id", f"panel_{idx}")).lower()
        loop = panel.get("outer_loop", [])
        if len(loop) >= 3:
            x0, y0, x1, y1 = polygon_bbox(loop)
            pw, ph = x1 - x0, y1 - y0
        else:
            pw, ph = 0.35, 0.45

        # Infer anatomical BV group
        if any(k in pid for k in ("collar", "neck", "hood", "lapel")):
            grp = "neck"
            explicit_theta[idx] = 180.0
        elif any(k in pid for k in ("sleeve", "arm", "cuff")):
            if any(k in pid for k in ("_r", "right", "r_")):
                grp = "arm_r"
            elif any(k in pid for k in ("_l", "left", "l_")):
                grp = "arm_l"
            else:
                grp = "arm_l" if (sleeve_count % 2 == 0) else "arm_r"
                sleeve_count += 1
            if "under" in pid or "back" in pid:
                explicit_theta[idx] = 180.0
            elif "top" in pid or "front" in pid:
                explicit_theta[idx] = 0.0
        elif any(k in pid for k in ("trouser", "pant", "leg", "short", "inseam")):
            if any(k in pid for k in ("_r", "right", "r_")):
                grp = "leg_r"
            elif any(k in pid for k in ("_l", "left", "l_")):
                grp = "leg_l"
            else:
                grp = "leg_l" if (leg_count % 2 == 0) else "leg_r"
                leg_count += 1
            if "back" in pid:
                explicit_theta[idx] = 180.0
            elif "front" in pid:
                explicit_theta[idx] = 0.0
        elif any(k in pid for k in ("skirt", "pelvis", "hip", "peplum", "waistband")):
            grp = "pelvis"
            if "back" in pid:
                explicit_theta[idx] = 180.0
            elif "front" in pid:
                explicit_theta[idx] = 0.0
        elif ph > 0.72 and pw < 0.45:
            grp = "leg_l" if (leg_count % 2 == 0) else "leg_r"
            leg_count += 1
        else:
            grp = "torso"
            if "back" in pid or pid.endswith("_b"):
                explicit_theta[idx] = 180.0
            elif "front" in pid or pid.endswith("_f"):
                explicit_theta[idx] = 0.0

        panel_group.append(grp)
        group_indices.setdefault(grp, []).append(idx)

    # Distribute azimuthal angles for panels in the same BV group without explicit theta
    default_angles = [0.0, 180.0, 90.0, -90.0, 45.0, -135.0, -45.0, 135.0]
    for grp, idxs in group_indices.items():
        used_thetas = {round(explicit_theta[i], 1) for i in idxs if i in explicit_theta}
        unassigned = [i for i in idxs if i not in explicit_theta]
        if len(unassigned) == 1 and not used_thetas:
            explicit_theta[unassigned[0]] = 0.0
        else:
            avail = [a for a in default_angles if round(a, 1) not in used_thetas]
            for pos, pi in enumerate(unassigned):
                if pos < len(avail):
                    explicit_theta[pi] = avail[pos]
                else:
                    explicit_theta[pi] = round((360.0 * pos / max(1, len(unassigned))) % 360.0 - 180.0, 2)

        # If two explicit panels still collided on the exact same angle in the same group, offset second slightly
        seen_angles: dict[float, int] = {}
        for pi in idxs:
            th = explicit_theta[pi]
            cnt = seen_angles.get(th, 0)
            seen_angles[th] = cnt + 1
            if cnt > 0:
                if grp == "torso" and cnt == 1 and th == 0.0 and 180.0 not in seen_angles:
                    explicit_theta[pi] = 180.0
                    seen_angles[180.0] = 1
                else:
                    explicit_theta[pi] = ((th + 45.0 * cnt + 180.0) % 360.0) - 180.0

    # Write ArrangeSpecV2 onto each panel
    for idx, panel in enumerate(panels):
        if panel.get("arrange") and not overwrite:
            continue
        grp = panel_group[idx]
        theta = float(explicit_theta.get(idx, 0.0))
        layer = int(panel.get("layer", 0))
        h_norm = 0.55 if grp == "torso" else (0.45 if grp == "pelvis" else (0.40 if grp == "neck" else 0.50))
        curv = 0.62 if grp == "torso" else (0.58 if grp == "pelvis" else 0.65)
        panel["arrange"] = {
            "kind": "bv_wrap",
            "group": grp,
            "h_norm": h_norm,
            "theta_deg": theta,
            "offset_mm": 10.0 + layer * 6.0,
            "curvature_ratio": curv,
        }


def validate_panels_mesh_quality(
    panels: list[dict[str, Any]],
    warnings: list[str],
) -> dict[str, Any]:
    """Mesh every panel through Rust `native.mesh_panel` & `native.inspect_mesh_quality` and collect diagnostics."""
    per_panel: dict[str, dict[str, Any]] = {}
    total_verts = 0
    total_tris = 0
    total_slivers_10 = 0
    total_slivers_20 = 0
    min_angle_global = 180.0
    all_ok = True

    for panel in panels:
        pid = str(panel.get("id", "unknown"))
        mesh_ok = False
        last_err = ""
        quality: dict[str, Any] = {}

        # Try current particle_distance_mm first, then adaptive fallbacks if needed
        orig_pd = float(panel.get("particle_distance_mm", 20.0))
        candidate_pds = [orig_pd]
        for fallback_pd in (20.0, 25.0, 30.0):
            if abs(fallback_pd - orig_pd) > 0.5:
                candidate_pds.append(fallback_pd)

        for pd in candidate_pds:
            panel["particle_distance_mm"] = pd
            try:
                _mesh = native.mesh_panel(panel)
                quality = native.inspect_mesh_quality(panel)
                mesh_ok = True
                if abs(pd - orig_pd) > 0.5:
                    warnings.append(
                        f"Adjusted particle_distance_mm on panel '{pid}' from {orig_pd:.1f} to {pd:.1f} mm for clean CDT."
                    )
                break
            except Exception as exc:
                last_err = str(exc)

        if mesh_ok:
            vc = int(quality.get("vertex_count", 0))
            tc = int(quality.get("triangle_count", 0))
            s10 = int(quality.get("sliver_count_lt_10deg", 0))
            s20 = int(quality.get("sliver_count_lt_20deg", 0))
            ma = float(quality.get("min_angle_deg", 0.0))
            total_verts += vc
            total_tris += tc
            total_slivers_10 += s10
            total_slivers_20 += s20
            if tc > 0:
                min_angle_global = min(min_angle_global, ma)
            per_panel[pid] = {
                "ok": True,
                "particle_distance_mm": float(panel["particle_distance_mm"]),
                **quality,
            }
        else:
            all_ok = False
            warnings.append(f"Panel '{pid}' failed Rust CDT meshing: {last_err}")
            per_panel[pid] = {"ok": False, "error": last_err}

    return {
        "all_meshed_ok": all_ok,
        "panel_count": len(panels),
        "total_vertices": total_verts,
        "total_triangles": total_tris,
        "sliver_count_lt_10deg": total_slivers_10,
        "sliver_count_lt_20deg": total_slivers_20,
        "min_angle_deg": 0.0 if total_tris == 0 else round(min_angle_global, 3),
        "per_panel": per_panel,
    }


def assemble_garment_spec_v2(
    panels: list[dict[str, Any]],
    seams: list[dict[str, Any]] | None = None,
    *,
    name: str = "ingested_garment",
    fabric: str = "cotton_poplin",
    profile: str = "womens_bunka",
    body: BodyMeasurements | None = None,
) -> dict[str, Any]:
    """Build a schema-valid `GarmentSpecV2` dictionary ready for Rust `run_pipeline`."""
    prof = get_profile(profile)
    resolved_body = body or prof["default_body"]

    # Ensure every panel carries required schema fields and requested fabric
    for p in panels:
        p.setdefault("fabric", fabric)
        p.setdefault("layer", 0)
        p.setdefault("grain_deg", 0.0)
        p.setdefault("particle_distance_mm", 20.0)
        p.setdefault("mesh_mode", "tri")
        p.setdefault("named_edges", [])
        p.setdefault("holes", [])
        p.setdefault("internal_lines", [])
        p.setdefault("zones", [])
        p.setdefault("local_refinements", [])
        p.setdefault("anchors", [])
        p.setdefault("curve_edges", [])
        p.setdefault("notches", [])
        p.setdefault("seam_allowance_default_mm", 0.0)
        p.setdefault("cut_loop", [])
        p.setdefault("grading_rules", [])

    return {
        "schema_version": "2.0",
        "name": name,
        "profile": profile,
        "avatar": {
            "height_m": round(float(resolved_body.height), 5),
            "chest_m": round(float(resolved_body.bust), 5),
            "waist_m": round(float(resolved_body.waist), 5),
            "hip_m": round(float(resolved_body.hip), 5),
        },
        "fabrics": {},
        "panels": panels,
        "seams": list(seams or []),
        "elastics": [],
        "trims": [],
        "pressure_zones": [],
        "solver": {
            "frames": 10,
            "two_stage_weld": True,
            "substeps": 4,
            "gs_iters": 4,
            "jacobi_iters": 1,
            "post_collision_passes": 4,
            "polish_passes": 2,
            "layer_shock": 4.0,
            "deflate_offset_m": 0.008,
            "max_contacts_per_vert": 128,
        },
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
    }


# ============================================================================
# Frozen Public API: `auto_sew_and_audit`
# ============================================================================


def auto_sew_and_audit(
    spec: dict[str, Any],
    *,
    length_tol_pct: float = 0.15,
    alert_threshold_mm: float = 25.4,
    replace_existing: bool = False,
) -> dict[str, Any]:
    """Infer seams via Rust `native.auto_infer_seams` (when empty or `replace_existing=True`)
    and audit all seams via Rust `native.check_sewing_lengths(threshold_mm=alert_threshold_mm)`.

    Preserves existing seams verbatim when `replace_existing=False` and `spec["seams"]` is non-empty.
    Mutates `spec["seams"]` in place when seams are inferred, and returns an annotated `AutoSeamReport` dict.
    """
    panels: list[dict[str, Any]] = list(spec.get("panels") or [])
    existing_seams: list[dict[str, Any]] = list(spec.get("seams") or [])
    inferred_seams: list[dict[str, Any]] = []
    preserved_existing = False

    if not panels:
        return {
            "inferred_seams": [],
            "seams": existing_seams,
            "preserved_existing": bool(existing_seams),
            "seam_count": len(existing_seams),
            "length_mismatch_alerts": [],
            "alert_count": 0,
            "threshold_mm": float(alert_threshold_mm),
            "has_length_alerts": False,
            "max_diff_mm": 0.0,
            "summary": "No panels present; skipped auto-sew and length audit.",
        }

    if replace_existing or not existing_seams:
        raw_infer = native.auto_infer_seams(panels, length_tol_pct=float(length_tol_pct))
        inferred_seams = list(raw_infer.get("inferred_seams") or [])
        active_seams = copy.deepcopy(inferred_seams)
        spec["seams"] = active_seams
    else:
        preserved_existing = True
        active_seams = existing_seams

    # Always run explicit Rust check_sewing_lengths with the caller's alert_threshold_mm
    check_resp = native.check_sewing_lengths(
        panels,
        active_seams,
        threshold_mm=float(alert_threshold_mm),
    )
    alerts: list[dict[str, Any]] = list(check_resp.get("alerts") or [])
    max_diff_mm = max((float(a.get("diff_mm", 0.0)) for a in alerts), default=0.0)
    notch_alert_count = sum(1 for a in alerts if bool(a.get("notch_mismatch", False)))

    if alerts:
        summary = (
            f"{len(active_seams)} seams audited; {len(alerts)} length/notch mismatch alert(s) "
            f"(threshold={alert_threshold_mm:.1f} mm, max_diff={max_diff_mm:.2f} mm)."
        )
    else:
        summary = (
            f"{len(active_seams)} seams audited; 0 length/notch mismatch alerts "
            f"(threshold={alert_threshold_mm:.1f} mm)."
        )

    return {
        "inferred_seams": inferred_seams,
        "seams": active_seams,
        "preserved_existing": preserved_existing,
        "seam_count": len(active_seams),
        "length_mismatch_alerts": alerts,
        "alert_count": len(alerts),
        "notch_mismatch_count": notch_alert_count,
        "threshold_mm": float(alert_threshold_mm),
        "has_length_alerts": len(alerts) > 0,
        "max_diff_mm": round(max_diff_mm, 3),
        "summary": summary,
    }


__all__ = [
    "IngestResult",
    "auto_sew_and_audit",
    "sanitize_panel_id",
    "make_unique_id",
    "dist_2d",
    "signed_area_2d",
    "polygon_bbox",
    "polyline_length_2d",
    "point_in_polygon_2d",
    "point_to_segment_dist_2d",
    "point_to_polygon_boundary_dist_2d",
    "simplify_closed_rdp_2d",
    "heal_polygon_2d",
    "assign_semantic_named_edges_2d",
    "assign_default_arrangements",
    "validate_panels_mesh_quality",
    "assemble_garment_spec_v2",
]
