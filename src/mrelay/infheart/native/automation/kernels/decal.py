# SPDX-License-Identifier: GPL-3.0-only
import math

def _dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def _intersect(p1, p2, n, d):
    """Return intersection point of segment p1->p2 with plane n·x = d."""
    v = (p2[0]-p1[0], p2[1]-p1[1], p2[2]-p1[2])
    denom = _dot(n, v)
    if abs(denom) < 1e-12:
        return None
    t = (d - _dot(n, p1)) / denom
    return (p1[0]+t*v[0], p1[1]+t*v[1], p1[2]+t*v[2])

def _clip(poly, n, d):
    """Clip convex polygon poly (list of 3‑tuples) against plane n·x <= d."""
    if not poly:
        return []
    out = []
    inside = lambda p: _dot(n, p) <= d
    prev = poly[-1]
    prev_in = inside(prev)
    for cur in poly:
        cur_in = inside(cur)
        if cur_in:
            if not prev_in:
                ip = _intersect(prev, cur, n, d)
                if ip: out.append(ip)
            out.append(cur)
        elif prev_in:
            ip = _intersect(prev, cur, n, d)
            if ip: out.append(ip)
        prev, prev_in = cur, cur_in
    return out

def decal(triangles, width, height, depth):
    """
    Clip 3‑D triangles against an axis‑aligned box centered at the origin
    with dimensions (width, height, depth). Return list of triangles where
    each vertex is (x, y, z, u, v) with u,v in [0,1] derived from x,y.
    """
    # ---- input validation -------------------------------------------------
    if not (isinstance(width, (int, float)) and width > 0):
        raise ValueError("width must be a positive number")
    if not (isinstance(height, (int, float)) and height > 0):
        raise ValueError("height must be a positive number")
    if not (isinstance(depth, (int, float)) and depth > 0):
        raise ValueError("depth must be a positive number")
    if not hasattr(triangles, '__iter__'):
        raise ValueError("triangles must be iterable")
    # ---------------------------------------------------------------------

    half_w, half_h, half_d = width*0.5, height*0.5, depth*0.5
    planes = [
        ((-1, 0, 0), half_w),  # x >= -half_w  -> -x <= half_w
        (( 1, 0, 0), half_w),  # x <=  half_w
        (( 0,-1, 0), half_h),  # y >= -half_h
        (( 0, 1, 0), half_h),  # y <=  half_h
        (( 0, 0,-1), half_d),  # z >= -half_d
        (( 0, 0, 1), half_d),  # z <=  half_d
    ]

    result = []
    for tri in triangles:
        if (not hasattr(tri, '__len__') or len(tri) != 3 or
            any(len(v) != 3 for v in tri)):
            raise ValueError("each triangle must be three 3‑D vertices")
        poly = list(tri)
        for n, d in planes:
            poly = _clip(poly, n, d)
            if not poly:
                break
        if len(poly) < 3:
            continue
        v0 = poly[0]
        for i in range(1, len(poly)-1):
            v1, v2 = poly[i], poly[i+1]
            def add_uv(v):
                u = (v[0] + half_w) / width
                v_coord = (v[1] + half_h) / height
                return (v[0], v[1], v[2], u, v_coord)
            if len(result)>=11999: raise ValueError("Decal too large")
            if abs((v1[0]-v0[0])*(v2[1]-v0[1])-(v1[1]-v0[1])*(v2[0]-v0[0]))<1e-12: continue
            result.append((add_uv(v0), add_uv(v1), add_uv(v2)))
    return result
