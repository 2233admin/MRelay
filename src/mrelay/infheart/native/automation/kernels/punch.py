# SPDX-License-Identifier: GPL-3.0-only
import math

def _vec_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

def _vec_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])

def _vec_mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)

def _vec_len(v):
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])

def _vec_norm(v):
    l = _vec_len(v)
    return (0.0, 0.0, 0.0) if l == 0 else _vec_mul(v, 1.0 / l)

def _polygon_normal(poly):
    # Newell's method
    nx = ny = nz = 0.0
    n = len(poly)
    for i in range(n):
        x0, y0, z0 = poly[i]
        x1, y1, z1 = poly[(i + 1) % n]
        nx += (y0 - y1) * (z0 + z1)
        ny += (z0 - z1) * (x0 + x1)
        nz += (x0 - x1) * (y0 + y1)
    return _vec_norm((nx, ny, nz))

def punch(loop, depth):
    """
    Create a capped prism from a closed planar 3‑D polygon.
    Returns (verts, faces) where verts is a list of (x,y,z) tuples
    and faces is a list of index lists.
    """
    # ---- validation -------------------------------------------------
    if not isinstance(loop, (list, tuple)) or len(loop) < 3:
        raise ValueError("loop must contain at least three vertices")
    for v in loop:
        if not (isinstance(v, (list, tuple)) and len(v) == 3):
            raise ValueError("each vertex must be a 3‑tuple")
        if not all(isinstance(c, (int, float)) for c in v):
            raise ValueError("vertex coordinates must be numeric")

    if not isinstance(depth, (int, float)) or depth <= 0:
        raise ValueError("depth must be a positive number")

    # ---- geometry ----------------------------------------------------
    n = len(loop)
    normal = _polygon_normal(loop)               # unit normal
    normal = _vec_mul(normal, -1.0)               # negative winding direction

    # centroid for outward offset
    if not any(normal) or len(set(map(tuple,loop)))!=n:
        raise ValueError("Degenerate loop")
    extent=max(math.dist(loop[0],v) for v in loop)
    if any(abs(sum(x*y for x,y in zip(normal,_vec_sub(v,loop[0]))))>extent*1e-6 for v in loop):
        raise ValueError("Non-planar loop")
    top_verts=[_vec_add(v,_vec_mul(normal,-extent*1e-5)) for v in loop]
    bottom_verts=[_vec_add(v,_vec_mul(normal,depth)) for v in loop]
    verts = top_verts + bottom_verts

    # ---- faces -------------------------------------------------------
    faces = []

    # top cap (original winding)
    faces.append(list(range(n)))

    # bottom cap (reversed winding)
    faces.append([2 * n - 1 - i for i in range(n)])

    # side quads
    for i in range(n):
        a = i
        b = (i + 1) % n
        c = b + n
        d = i + n
        faces.append([d, c, b, a])

    return verts, faces
