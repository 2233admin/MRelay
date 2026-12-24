# SPDX-License-Identifier: GPL-3.0-only
import math

def stroke(points, spacing):
    """
    Resample a stylus stroke to uniform spacing.
    points: list of (x, y, pressure) tuples. pressure is expected in [0, 1].
    spacing: target distance between consecutive output points (in XY space).
    Returns a list of (x, y, pressure) tuples, endpoints included, max 10000 points.
    """
    # ---- validation -------------------------------------------------
    if not isinstance(points, (list, tuple)) or len(points) < 2:
        raise ValueError("points must be a list with at least two (x,y,pressure) tuples")
    for p in points:
        if (not isinstance(p, (list, tuple)) or len(p) != 3 or
            not all(isinstance(v, (int, float)) for v in p)):
            raise ValueError("each point must be a 3‑element numeric tuple")
    if not isinstance(spacing, (int, float)) or spacing <= 0:
        raise ValueError("spacing must be a positive number")

    # ---- helpers ----------------------------------------------------
    def xy_dist(a, b):
        dx = a[0] - b[0]
        dy = a[1] - b[1]
        return math.hypot(dx, dy)

    def lerp(a, b, t):
        return a + (b - a) * t

    # ---- cumulative distances ---------------------------------------
    cum = [0.0]
    for i in range(1, len(points)):
        cum.append(cum[-1] + xy_dist(points[i-1], points[i]))
    total_len = cum[-1]
    if total_len == 0:
        raise ValueError("total path length is zero")

    # ---- generate uniformly spaced points ---------------------------
    if not math.isfinite(total_len) or not math.isfinite(spacing) or total_len/spacing>9999:
        raise ValueError("Invalid spacing or too many samples")
    res=[]
    seg_idx=0
    for i in range(math.ceil(total_len/spacing)+1):
        cur_d=min(i*spacing,total_len)
        while seg_idx < len(cum) - 2 and cum[seg_idx+1] < cur_d:
            seg_idx += 1
        d0, d1 = cum[seg_idx], cum[seg_idx+1]
        t = (cur_d - d0) / (d1 - d0) if d1 != d0 else 0.0
        p0, p1 = points[seg_idx], points[seg_idx+1]
        x = lerp(p0[0], p1[0], t)
        y = lerp(p0[1], p1[1], t)
        p = lerp(p0[2], p1[2], t)
        # clamp pressure
        p = max(0.0, min(1.0, p))
        res.append((x, y, p))
    return res
