# SPDX-License-Identifier: GPL-3.0-only
import math
from mathutils import Vector, Quaternion

def framing(points, direction, fov, aspect):
    if not points:
        raise ValueError("points must be non‑empty")
    try:
        pts = [Vector(p) for p in points]
    except Exception:
        raise ValueError("points must be iterable of 3 numbers")
    if len(direction) != 3:
        raise ValueError("direction must have 3 components")
    dir_vec = Vector(direction)
    if dir_vec.length == 0:
        raise ValueError("direction vector must be non‑zero")
    if not 0 < fov < math.pi or aspect <= 0:
        raise ValueError("fov and aspect must be positive")
    mins = [min(p[i] for p in pts) for i in range(3)]
    maxs = [max(p[i] for p in pts) for i in range(3)]
    center = Vector([(mins[i] + maxs[i]) / 2 for i in range(3)])
    max_dist = max((p - center).length for p in pts)
    radius = max_dist * 1.1
    dh = radius / math.sin(fov / 2)
    fv = 2 * math.atan(math.tan(fov / 2) / aspect)
    dv = radius / math.sin(fv / 2)
    distance = max(dh, dv)
    location = center - dir_vec.normalized() * distance
    quaternion = dir_vec.to_track_quat('-Z','Y')
    return location, quaternion
