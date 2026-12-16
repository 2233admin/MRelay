# SPDX-License-Identifier: GPL-3.0-only
import math

def stroke_filter(points, tol):
    """
    Simplify a stroke using the Ramer‑Douglas‑Peucker algorithm.
    Points are (x, y, pressure). Pressure is weighted by 0.2 as a third axis.
    Returns a subset of the original points preserving order.
    """
    # ---- validation ----
    if not isinstance(points, (list, tuple)):
        raise ValueError("points must be a list or tuple")
    if len(points) < 2:
        raise ValueError("at least two points required")
    if not isinstance(tol, (int, float)) or tol < 0:
        raise ValueError("tol must be a non‑negative number")
    for p in points:
        if not (isinstance(p, (list, tuple)) and len(p) == 3):
            raise ValueError("each point must be a 3‑element sequence")
        if not all(isinstance(v, (int, float)) for v in p):
            raise ValueError("point coordinates must be numeric")

    # ---- normalization ----
    norm=[(x,y,.2*p) for x,y,p in points]
    def dot(a, b):
        return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

    def point_seg_dist(pt, a, b):
        ab = (b[0]-a[0], b[1]-a[1], b[2]-a[2])
        ap = (pt[0]-a[0], pt[1]-a[1], pt[2]-a[2])
        ab_len2 = dot(ab, ab)
        if ab_len2 == 0.0:
            return math.sqrt(dot(ap, ap))
        t = dot(ap, ab) / ab_len2
        if t < 0.0:
            closest = a
        elif t > 1.0:
            closest = b
        else:
            closest = (a[0] + ab[0]*t, a[1] + ab[1]*t, a[2] + ab[2]*t)
        diff = (pt[0]-closest[0], pt[1]-closest[1], pt[2]-closest[2])
        return math.sqrt(dot(diff, diff))

    # ---- RDP iterative ----
    n = len(norm)
    keep = {0, n-1}
    stack = [(0, n-1)]
    while stack:
        start, end = stack.pop()
        if end <= start + 1:
            continue
        max_dist = -1.0
        idx = None
        a, b = norm[start], norm[end]
        for i in range(start + 1, end):
            d = point_seg_dist(norm[i], a, b)
            if d > max_dist:
                max_dist = d
                idx = i
        if max_dist > tol:
            keep.add(idx)
            stack.append((start, idx))
            stack.append((idx, end))

    # ---- assemble result ----
    result = [points[i] for i in sorted(keep)]
    return result
