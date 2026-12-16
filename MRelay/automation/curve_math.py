# SPDX-License-Identifier: GPL-3.0-only
import math
from mathutils import Vector

def _to_vec(v):
    if isinstance(v, Vector):
        return v.copy()
    try:
        return Vector(v)
    except Exception:
        raise ValueError("Point must be a 3‑element iterable or mathutils.Vector")

def blend(a, b, c, trim, tension, steps):
    """
    Rounded corner at vertex *b* using a cubic Bézier.
    *trim* – distance from *b* along edges ba and bc.
    *tension* – fraction (0‑1) of trim used for Bézier handles.
    *steps* – number of samples (≥2).
    Returns list of mathutils.Vector points from start to end.
    """
    a, b, c = map(_to_vec, (a, b, c))
    if trim <= 0:
        raise ValueError("trim must be positive")
    if not (0.0 <= tension <= 1.0):
        raise ValueError("tension must be in [0, 1]")
    if steps < 2 or not isinstance(steps, int):
        raise ValueError("steps must be an integer ≥ 2")

    # start and end points at distance *trim* from *b*
    ba = (a - b).normalized()
    bc = (c - b).normalized()
    p0 = b + ba * trim
    p3 = b + bc * trim

    # handles with length *trim*tension* in appropriate direction
    hlen = trim * tension
    p1 = p0 + (-ba) * hlen   # toward b
    p2 = p3 - bc * hlen      # tangent points away at exit

    points = []
    for i in range(steps):
        t = i / (steps - 1)
        mt = 1 - t
        pt = (mt**3) * p0 + 3 * (mt**2) * t * p1 + 3 * mt * (t**2) * p2 + (t**3) * p3
        points.append(pt)
    return points
def intersection(a, b, c, d, eps=1e-5):
    """
    Return the intersection point of two 3‑D lines defined by points a‑b and c‑d.
    Raises ValueError if the lines are parallel, coincident, or skew.
    """
    a, b, c, d = map(_to_vec, (a, b, c, d))
    u = b - a
    v = d - c
    w0 = a - c
    n = u.cross(v)

    if n.length < eps:
        raise ValueError("Lines are parallel or coincident")
    # Check coplanarity: (c - a) · n == 0
    if abs(w0.dot(n)) > eps*n.length:
        raise ValueError("Lines are skew (non‑coplanar)")

    # Compute parameter s on line a‑b
    s = v.cross(w0).dot(n) / n.dot(n)
    point = a + u * s

    # Verify point lies on second line within tolerance
    if (point - (c + v * ((point - c).dot(v) / v.dot(v)))).length > eps:
        raise ValueError("Lines do not intersect at a single point")
    return point
def reducepath(points, tolerance):
    """
    Iterative Douglas-Peucker polyline simplification.
    Returns list of indices of points to keep (including first and last).
    """
    # Validate inputs
    if not isinstance(points, (list, tuple)):
        raise ValueError("points must be a list or tuple")
    if len(points) < 2:
        raise ValueError("at least two points required")
    try:
        pts = [Vector(p) for p in points]
    except Exception:
        raise ValueError("each point must be iterable of 3 numbers")
    if not isinstance(tolerance, (int, float)) or tolerance < 0:
        raise ValueError("tolerance must be a non‑negative number")

    keep = [False] * len(pts)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]

    while stack:
        start, end = stack.pop()
        seg_start, seg_end = pts[start], pts[end]
        seg_vec = seg_end - seg_start
        seg_len2 = seg_vec.length_squared
        max_dist = -1.0
        idx_max = None

        for i in range(start + 1, end):
            proj = (pts[i] - seg_start).dot(seg_vec) / seg_len2 if seg_len2 else 0.0
            if proj < 0.0:
                nearest = seg_start
            elif proj > 1.0:
                nearest = seg_end
            else:
                nearest = seg_start + seg_vec * proj
            dist = (pts[i] - nearest).length
            if dist > max_dist:
                max_dist, idx_max = dist, i

        if max_dist > tolerance:
            keep[idx_max] = True
            stack.append((start, idx_max))
            stack.append((idx_max, end))
    return [i for i, k in enumerate(keep) if k]
def spacepath(points, count, cyclic):
    """
    Return `count` equally spaced points along the polyline defined by `points`.
    If `cyclic` is False the first and last points are the original endpoints.
    If `cyclic` is True the path is treated as a closed loop (no duplicated endpoint).
    """
    # ---- validation -------------------------------------------------
    if not isinstance(points, (list, tuple)) or len(points) < 2:
        raise ValueError("points must be a sequence of at least two 3‑D points")
    try:
        pts = [Vector(p) for p in points]
        for v in pts:
            if len(v) != 3:
                raise ValueError
    except Exception:
        raise ValueError("each point must be an iterable of three numbers")
    if not isinstance(count, int) or count < 2:
        raise ValueError("count must be an integer >= 2")
    if not isinstance(cyclic, bool):
        raise ValueError("cyclic must be a bool")
    # ---- build segment data -----------------------------------------
    seg_len = []
    seg_vec = []
    n = len(pts)
    for i in range(n if cyclic else n - 1):
        a = pts[i]
        b = pts[(i + 1) % n]
        d = b - a
        l = d.length
        if l == 0:
            raise ValueError("Remove repeated points before resampling")
        seg_vec.append(d)
        seg_len.append(l)
    if not seg_len:
        raise ValueError("degenerate path with zero length")
    total_len = sum(seg_len)
    # ---- spacing ----------------------------------------------------
    if cyclic:
        step = total_len / count
    else:
        step = total_len / (count - 1)
    # ---- interpolation -----------------------------------------------
    result = []
    cur_seg = 0
    cur_pos = 0.0                # distance from start of current segment
    cur_dist = 0.0                # target distance along path
    for i in range(count):
        target = step * i
        while cur_seg+1<len(seg_len) and cur_dist + seg_len[cur_seg] < target:
            cur_dist += seg_len[cur_seg]
            cur_seg = (cur_seg + 1) % len(seg_len)
        # fraction along current segment
        t = (target - cur_dist) / seg_len[cur_seg] if seg_len[cur_seg] else 0.0
        point = (pts[cur_seg] + seg_vec[cur_seg] * t).to_tuple()
        result.append(point)
    # Ensure exact endpoint for open case
    if not cyclic:
        result[-1] = pts[-1].to_tuple()
    return result

def curve_groups(n, selected, closed):
    sel = tuple(sorted(set(selected)))
    if not sel:
        return []
    if any(not isinstance(i, int) or i < 0 or i >= n for i in sel):
        raise ValueError("point ID out of range")
    if closed and len(sel) == n:
        raise ValueError("ambiguous full closed selection")
    groups = []
    run = [sel[0]]
    for a, b in zip(sel, sel[1:]):
        if b - a == 1:
            run.append(b)
        else:
            groups.append(run)
            run = [b]
    groups.append(run)
    if closed and groups and groups[0][0] == 0 and groups[-1][-1] == n - 1:
        groups[0] = groups[-1] + groups[0]
        groups.pop()
    return groups

def curve_pick(mouse, points, closed):
    """
    Find the nearest point on a 2D polyline to a mouse coordinate.

    Args:
        mouse (tuple): (x, y) screen coordinate.
        points (iterable): sequence of (x, y) tuples or None (behind camera).
        closed (bool): if True, treat polyline as closed.

    Returns:
        tuple or None: (segment_index, fraction_along_segment, distance) or None.
    """
    if not (isinstance(mouse, (list, tuple)) and len(mouse) == 2):
        raise ValueError("mouse must be a 2‑element tuple of numbers")
    if not isinstance(closed, bool):
        raise ValueError("closed must be a bool")
    pts = list(points)
    if len(pts) < 2:
        raise ValueError("points must contain at least two elements")
    mx, my = mouse
    best = None
    n = len(pts)
    seg_total = n if closed else n - 1
    for i in range(seg_total):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        if p0 is None or p1 is None:
            continue
        x0, y0 = p0
        x1, y1 = p1
        dx, dy = x1 - x0, y1 - y0
        seg_len2 = dx * dx + dy * dy
        if seg_len2 == 0:
            continue
        t = ((mx - x0) * dx + (my - y0) * dy) / seg_len2
        if t < 0:
            cx, cy = x0, y0
            t = 0.0
        elif t > 1:
            cx, cy = x1, y1
            t = 1.0
        else:
            cx, cy = x0 + t * dx, y0 + t * dy
        dist2 = (mx - cx) ** 2 + (my - cy) ** 2
        if best is None or dist2 < best[2]:
            best = (i, t, dist2)
    return None if best is None else (best[0], best[1], math.sqrt(best[2]))

def curve_split(a, b, c, d, t):
    if not (isinstance(t, (int, float)) and 0 <= t <= 1):
        raise ValueError("t must be a number in [0, 1]")
    for p in (a, b, c, d):
        if not (isinstance(p, tuple) and len(p) == 3):
            raise ValueError("Each control point must be a 3‑tuple")
        for v in p:
            if not isinstance(v, (int, float)):
                raise ValueError("Point coordinates must be numeric")
    def lerp(p, q):
        return tuple((1 - t) * p[i] + t * q[i] for i in range(3))
    p01 = lerp(a, b)
    p12 = lerp(b, c)
    p23 = lerp(c, d)
    p012 = lerp(p01, p12)
    p123 = lerp(p12, p23)
    p0123 = lerp(p012, p123)
    left = [a, p01, p012, p0123]
    right = [p0123, p123, p23, d]
    return left, right

def corner_tangent(a,b,c):
    u,v=a-b,c-b
    if min(u.length,v.length)<1e-9:
        raise ValueError("Repeated points")
    cosine=u.normalized().dot(v.normalized())
    if abs(cosine)>1-1e-7:
        raise ValueError("Degenerate angle")
    return math.sqrt((1-cosine)/(1+cosine))
