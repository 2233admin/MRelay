# SPDX-License-Identifier: GPL-3.0-only
import math

def curve_clip(vals, keep_positive=True, eps=1e-6):
    """
    Clip an open polyline defined by signed distances `vals` to one side of a plane.
    Returns a list of tuples (i, j, t) describing the clipped polyline:
        - (i, i, 0) for kept original vertices,
        - (i, i+1, t) for interpolation points where the polyline crosses the plane.
    Raises ValueError if the kept region is empty or disjoint.
    """
    # -------- input validation ----------
    if not isinstance(vals, (list, tuple)):
        raise ValueError("vals must be a list or tuple of numbers")
    if len(vals) < 2:
        raise ValueError("vals must contain at least two points")
    if not isinstance(keep_positive, bool):
        raise ValueError("keep_positive must be a bool")
    if not (isinstance(eps, (int, float)) and eps >= 0):
        raise ValueError("eps must be a non‑negative number")

    # -------- helper to decide side ----------
    def inside(v):
        if keep_positive:
            return v > -eps or math.isclose(v, 0.0, abs_tol=eps)
        return v < eps or math.isclose(v, 0.0, abs_tol=eps)

    # -------- find contiguous region ----------
    inside_flags = [inside(v) for v in vals]
    try:
        start = inside_flags.index(True)
    except ValueError:
        raise ValueError("no points satisfy the keep condition")
    end = start
    while end + 1 < len(vals) and inside_flags[end + 1]:
        end += 1
    if any(inside_flags[end + 1:]):
        raise ValueError("kept region is disjoint")

    # -------- build result ----------
    result = []

    # crossing at the start edge
    if start > 0 and abs(vals[start])>eps:
        d0, d1 = vals[start - 1], vals[start]
        if not math.isclose(d0 - d1, 0.0):
            t = -d0 / (d1 - d0)
            if -eps <= t <= 1 + eps:
                result.append((start - 1, start, t))

    # kept vertices
    for i in range(start, end + 1):
        result.append((i, i, 0.0))

    # crossing at the end edge
    if end < len(vals) - 1 and abs(vals[end])>eps:
        d0, d1 = vals[end], vals[end + 1]
        if not math.isclose(d0 - d1, 0.0):
            t = -d0 / (d1 - d0)
            if -eps <= t <= 1 + eps:
                result.append((end, end + 1, t))

    return result


def _distance(p1, p2):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))

def curve_blend_attrs(xyz, radius, tilt):
    # Validate xyz
    if not isinstance(xyz, (list, tuple)) or len(xyz) < 2:
        raise ValueError("xyz must be a sequence with at least two 3‑D points")
    for pt in xyz:
        if (not isinstance(pt, (list, tuple)) or len(pt) != 3 or
            not all(isinstance(coord, (int, float)) for coord in pt)):
            raise ValueError("Each point in xyz must be a 3‑element numeric sequence")
    # Validate radius and tilt
    if (not isinstance(radius, (list, tuple)) or len(radius) != 2 or
        not all(isinstance(v, (int, float)) for v in radius)):
        raise ValueError("radius must be a pair of numeric values")
    if (not isinstance(tilt, (list, tuple)) or len(tilt) != 2 or
        not all(isinstance(v, (int, float)) for v in tilt)):
        raise ValueError("tilt must be a pair of numeric values")
    # Compute cumulative distances
    seg_lengths = [_distance(xyz[i], xyz[i + 1]) for i in range(len(xyz) - 1)]
    total_len = sum(seg_lengths)
    if total_len == 0:
        raise ValueError("All points in xyz are coincident; cannot compute blending")
    cum = [0.0]
    for l in seg_lengths:
        cum.append(cum[-1] + l)
    # Normalized parameter t for each point
    ts = [c / total_len for c in cum]
    # Linear interpolation of radius and tilt
    r0, r1 = radius
    t0, t1 = tilt
    result = []
    for t in ts:
        r = r0 + t * (r1 - r0)
        ti = t0 + t * (t1 - t0)
        result.append((r, ti))
    return result

from typing import Iterable, Tuple

def _vec_len_sq(v: Tuple[float, float]) -> float:
    return v[0] * v[0] + v[1] * v[1]

def _vec_norm(v: Tuple[float, float]) -> Tuple[float, float]:
    l = math.hypot(v[0], v[1])
    if l == 0.0:
        raise ValueError("Zero-length vector cannot be normalized")
    return (v[0] / l, v[1] / l)

def _dot2(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1]

def curve_flick(mouse: Tuple[float, float],
                axes: Iterable[Tuple[float, float]],
                threshold: float) -> Tuple[int, int]:
    """Return (axis_index, sign) for the axis most aligned with mouse motion.

    mouse: 2‑D delta vector.
    axes: iterable of 2‑D axis vectors (need not be unit length).
    threshold: minimum length of mouse vector to consider.
    """
    if not isinstance(mouse, tuple) or len(mouse) != 2:
        raise ValueError("mouse must be a 2‑tuple")
    if threshold < 0:
        raise ValueError("threshold must be non‑negative")
    if _vec_len_sq(mouse) < threshold * threshold:
        raise ValueError("mouse motion below threshold")

    mouse_n = _vec_norm(mouse)
    best_idx = -1
    best_sign = 0
    best_val = -1.0

    for idx, ax in enumerate(axes):
        if not isinstance(ax, tuple) or len(ax) != 2:
            raise ValueError("each axis must be a 2‑tuple")
        if _vec_len_sq(ax)<1e-10:
            continue
        ax_n = _vec_norm(ax)
        dot = _dot2(mouse_n, ax_n)
        val = abs(dot)
        if val > best_val:
            best_val = val
            best_idx = idx
            best_sign = 1 if dot >= 0 else -1

    if best_idx == -1:
        raise ValueError("no valid axes provided")
    return (best_idx, best_sign)


def _vec_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

def _cross(u, v):
    return (u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0])

def _dot(u, v):
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]

def _norm_sq(v):
    return _dot(v, v)


def curve_simplify(points, eps, cyclic):
    if not isinstance(cyclic, bool):
        raise ValueError("cyclic must be bool")
    if not isinstance(eps, (int, float)) or eps < 0:
        raise ValueError("eps must be a non‑negative number")
    pts = list(points)
    if any(len(p) != 3 for p in pts):
        raise ValueError("each point must be a 3‑tuple")
    uniq = []
    for i, p in enumerate(pts):
        if i == 0 or _norm_sq(_vec_sub(p,uniq[-1][1]))>eps**2:
            uniq.append((i, tuple(float(x) for x in p)))
    if cyclic and len(uniq)>1 and _norm_sq(_vec_sub(uniq[-1][1],uniq[0][1]))<=eps**2:
        uniq.pop()
    if len(uniq) < 2:
        return [idx for idx, _ in uniq]
    changed = True
    while changed and len(uniq) > 2:
        changed = False
        n = len(uniq)
        for i in range(n):
            prev = (i - 1) % n if cyclic else i - 1
            nxt = (i + 1) % n if cyclic else i + 1
            if prev < 0 or nxt >= n:
                continue
            a = uniq[prev][1]
            b = uniq[i][1]
            c = uniq[nxt][1]
            ab = _vec_sub(b, a)
            bc = _vec_sub(c, b)
            cross = _cross(ab, bc)
            if _dot(ab,bc)>0 and _norm_sq(cross) <= (eps ** 2) * _norm_sq(ab) * _norm_sq(bc):
                del uniq[i]
                changed = True
                break
    return [idx for idx, _ in uniq]
