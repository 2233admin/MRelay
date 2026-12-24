# SPDX-License-Identifier: GPL-3.0-only
import math

def _vec_sub(a, b):
    return (a[0] - b[0], a[1] - b[1])

def _vec_len(v):
    return math.hypot(v[0], v[1])

def _vec_norm(v):
    l = _vec_len(v)
    return (v[0] / l, v[1] / l) if l else (0.0, 0.0)

def _vec_add(a, b):
    return (a[0] + b[0], a[1] + b[1])

def ribbon(points, width):
    """
    Generate a ribbon (quad strip) from a 3‑D polyline.
    points : iterable of (x, y, z) with at least two points
    width  : total width of the strip (must be >0)

    Returns (vertices, faces) where vertices are (x, y, z) tuples
    and faces are 4‑index tuples suitable for Blender mesh data.
    """
    # ---- validation ----
    if not isinstance(points, (list, tuple)):
        raise ValueError("points must be a list or tuple")
    if not 2<=len(points)<=6000:
        raise ValueError("at least two points required")
    for p in points:
        if not (isinstance(p, (list, tuple)) and len(p) == 3):
            raise ValueError("each point must be a 3‑tuple")
        if not all(isinstance(v, (int, float)) for v in p):
            raise ValueError("point coordinates must be numeric")
    if not isinstance(width, (int, float)) or width <= 0:
        raise ValueError("width must be a positive number")

    half = width * 0.5
    n = len(points)

    # ----- segment directions -----
    seg_dir = []
    for i in range(n - 1):
        d = _vec_sub(points[i + 1], points[i])
        l = _vec_len(d)
        if l == 0:
            raise ValueError("zero‑length segment at index %d" % i)
        seg_dir.append(_vec_norm(d))

    verts = []
    # ----- compute offset for each point -----
    for i, p in enumerate(points):
        if i == 0:
            d = seg_dir[0]
            nvec = (-d[1], d[0])
            offset = (nvec[0] * half, nvec[1] * half)
        elif i == n - 1:
            d = seg_dir[-1]
            nvec = (-d[1], d[0])
            offset = (nvec[0] * half, nvec[1] * half)
        else:
            d1, d2 = seg_dir[i - 1], seg_dir[i]
            n1 = (-d1[1], d1[0])
            n2 = (-d2[1], d2[0])
            m = _vec_add(n1, n2)
            m_len = _vec_len(m)
            if m_len < 1e-8:
                # 180° turn – use a single normal
                offset = (n1[0] * half, n1[1] * half)
            else:
                m_norm = (m[0] / m_len, m[1] / m_len)
                dot = m_norm[0] * n1[0] + m_norm[1] * n1[1]  # cos(θ/2)
                if dot == 0:
                    dist = half * 2
                else:
                    dist = half / dot
                max_dist = half * 2
                if dist > max_dist:
                    dist = max_dist
                offset = (m_norm[0] * dist, m_norm[1] * dist)

        # left and right vertices share the original Z coordinate
        verts.append((p[0] + offset[0], p[1] + offset[1], p[2]))
        verts.append((p[0] - offset[0], p[1] - offset[1], p[2]))

    # ----- build quad faces (strip) -----
    faces = []
    for i in range(n - 1):
        a = 2 * i
        b = a + 1
        c = a + 3
        d = a + 2
        faces.append((a, b, c, d))

    return verts, faces
