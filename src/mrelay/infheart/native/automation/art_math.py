# SPDX-License-Identifier: GPL-3.0-only
import typing

def atlas(sizes: typing.Iterable[typing.Tuple[int, int]], width: int, padding: int):
    if not isinstance(width, int) or width <= 0:
        raise ValueError("width must be a positive integer")
    if not isinstance(padding, int) or padding < 0:
        raise ValueError("padding must be a non‑negative integer")
    try:
        orig = [(int(w), int(h)) for w, h in sizes]
    except Exception:
        raise ValueError("sizes must be iterable of (int, int) pairs")
    for w, h in orig:
        if w <= 0 or h <= 0:
            raise ValueError("texture dimensions must be positive integers")
    padded = [(w + 2 * padding, h + 2 * padding) for w, h in orig]
    for pw, _ in padded:
        if pw > width:
            raise ValueError("padded texture width exceeds atlas width")
    order = sorted(range(len(orig)), key=lambda i: padded[i][1], reverse=True)
    positions = [None] * len(orig)
    cur_x = cur_y = 0
    shelf_h = 0
    for i in order:
        pw, ph = padded[i]
        if cur_x + pw > width:
            cur_y += shelf_h
            cur_x = 0
            shelf_h = 0
        if cur_x + pw > width:
            raise ValueError("cannot fit texture into atlas")
        positions[i] = (cur_x + padding, cur_y + padding)
        cur_x += pw
        shelf_h = max(shelf_h, ph)
    used_height = cur_y + shelf_h
    return used_height, positions
import numpy as np
import math

def brush(mask, x, y, radius, opacity):
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.dtype != np.float32:
        raise ValueError("mask must be a 2‑D np.float32 array")
    if radius <= 0 or not (0.0 <= opacity <= 1.0):
        raise ValueError("radius must be positive and opacity in [0, 1]")
    H, W = mask.shape
    # bounding box with 1‑pixel antialias margin
    x0 = max(int(math.floor(x - radius - 1)), 0)
    x1 = min(int(math.ceil(x + radius + 1)), W)
    y0 = max(int(math.floor(y - radius - 1)), 0)
    y1 = min(int(math.ceil(y + radius + 1)), H)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = xx - x
    dy = yy - y
    d = np.hypot(dx, dy)
    coverage = np.clip(radius + 0.5 - d, 0.0, 1.0)
    mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], coverage * opacity)
def over(dst, src):
    """Source‑over composite of two H×W×4 float32 RGBA arrays (straight alpha)."""
    if not isinstance(dst, np.ndarray) or not isinstance(src, np.ndarray):
        raise ValueError("dst and src must be numpy arrays")
    if dst.shape != src.shape or dst.shape[-1] != 4:
        raise ValueError("Arrays must have identical shape and 4 channels")
    if dst.dtype != np.float32 or src.dtype != np.float32:
        raise ValueError("Arrays must be of dtype float32")
    # Ensure values are within [0,1] for safety
    if (dst < 0).any() or (dst > 1).any() or (src < 0).any() or (src > 1).any():
        raise ValueError("RGBA values must be in range [0, 1]")
    Sa = src[..., 3:4]
    Da = dst[..., 3:4]
    out_rgb = src[..., :3] * Sa + dst[..., :3] * Da * (1 - Sa)
    out_a = Sa + Da * (1 - Sa)
    result = np.empty_like(src)
    result[..., :3] = np.divide(out_rgb,out_a,out=np.zeros_like(out_rgb),where=out_a>0)
    result[..., 3] = out_a[..., 0]
    return result


def _validate_vec(v, name):
    if (not isinstance(v, (list, tuple)) or len(v) != 3 or
        not all(isinstance(coord, (int, float)) for coord in v)):
        raise ValueError(f"{name} must be a 3‑element iterable of numbers")

def _dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def _sub(a, b):
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])

def _add(a, b):
    return (a[0]+b[0], a[1]+b[1], a[2]+b[2])

def _scale(v, s):
    return (v[0]*s, v[1]*s, v[2]*s)

def sliceedge(points, normal, origin):
    """
    Intersect a triangle (list of three 3‑D points) with a plane defined by
    `normal` and `origin`. Returns None or a pair of intersection points.
    """
    if (not isinstance(points, (list, tuple)) or len(points) != 3):
        raise ValueError("points must be a list/tuple of three vertices")
    for i, p in enumerate(points):
        _validate_vec(p, f"points[{i}]")
    _validate_vec(normal, "normal")
    _validate_vec(origin, "origin")

    # Signed distances of vertices to the plane
    d = [_dot(_sub(p, origin), normal) for p in points]

    # Coplanar or fully on one side → no slice
    d = [0 if abs(val)<1e-9 else val for val in d]
    if not any(d):
        return None
    if all(val > 0 for val in d) or all(val < 0 for val in d):
        return None

    intersections = []
    for i in range(3):
        p1, p2 = points[i], points[(i+1)%3]
        d1, d2 = d[i], d[(i+1)%3]

        if abs(d1) < 1e-9:          # vertex lies on plane
            intersections.append(p1)
        if d1*d2 < 0:               # edge crosses plane
            t = d1/(d1 - d2)        # interpolation factor
            inter = _add(p1, _scale(_sub(p2, p1), t))
            intersections.append(inter)

    # Remove duplicates (possible when a vertex is counted twice)
    uniq = []
    for pt in intersections:
        if not any(all(abs(a-b) < 1e-9 for a, b in zip(pt, q)) for q in uniq):
            uniq.append(pt)

    if len(uniq) < 2:
        return None
    return (uniq[0], uniq[1])
