# SPDX-License-Identifier: GPL-3.0-only
import math

def _vec_sub(u, v):
    return (u[0] - v[0], u[1] - v[1], u[2] - v[2])

def _vec_add(u, v):
    return (u[0] + v[0], u[1] + v[1], u[2] + v[2])

def _vec_mul(u, s):
    return (u[0] * s, u[1] * s, u[2] * s)

def _dot(u, v):
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]

def _cross(u, v):
    return (u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0])

def _len(u):
    return math.sqrt(_dot(u, u))

def _norm(u):
    l = _len(u)
    if l == 0:
        raise ValueError("Zero length vector")
    return _vec_mul(u, 1.0 / l)

def fillet(a, b, c, radius, segments):
    """
    Return a list of 3‑D points (tuples) describing a circular fillet at corner b
    between edges BA and BC. The list includes the start and end tangency points
    and segments - 1 intermediate points equally spaced along the arc.
    """
    # ---- validation -------------------------------------------------
    if not (len(a) == len(b) == len(c) == 3):
        raise ValueError("Points must be 3‑element tuples")
    if radius <= 0:
        raise ValueError("Radius must be positive")
    if not isinstance(segments, int) or not 1 <= segments <= 4096:
        raise ValueError("Segments must be positive integer")
    # ---- geometry ----------------------------------------------------
    v1 = _vec_sub(a, b)               # BA
    v2 = _vec_sub(c, b)               # BC
    len1 = _len(v1)
    len2 = _len(v2)
    if len1 == 0 or len2 == 0:
        raise ValueError("Degenerate edge")
    u1 = _norm(v1)
    u2 = _norm(v2)

    # angle between edges
    dot = _dot(u1, u2)
    dot = max(-1.0, min(1.0, dot))
    theta = math.acos(dot)            # 0 < theta <= pi
    if theta == 0 or theta == math.pi:
        raise ValueError("Edges are colinear")

    half = theta / 2.0
    # distance from vertex to each tangency point
    d = radius / math.tan(half)
    if d > len1 or d > len2:
        raise ValueError("Radius too large for given edges")

    # points of tangency
    p_start = _vec_add(b, _vec_mul(u1, d))
    p_end   = _vec_add(b, _vec_mul(u2, d))

    # center of the fillet circle
    bis = _norm(_vec_add(u1, u2))
    center_dist = radius / math.sin(half)
    center = _vec_add(b, _vec_mul(bis, center_dist))

    # plane normal
    normal = _norm(_cross(u1, u2))

    # basis vectors in the plane
    x_axis = _norm(_vec_sub(p_start, center))
    y_axis = _norm(_cross(x_axis, normal))

    # arc angle (interior complement)
    arc = math.pi - theta

    # generate points
    points = []
    for i in range(segments + 1):
        t = i / segments
        ang = t * arc
        cos_a = math.cos(ang)
        sin_a = math.sin(ang)
        pt = _vec_add(
            center,
            _vec_add(_vec_mul(x_axis, radius * cos_a), _vec_mul(y_axis, radius * sin_a))
        )
        points.append((pt[0], pt[1], pt[2]))
    points[0],points[-1]=p_start,p_end
    return points
