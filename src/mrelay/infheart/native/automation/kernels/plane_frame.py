# SPDX-License-Identifier: GPL-3.0-only
import math
from mathutils import Vector, Matrix

def plane_frame(a, b, c):
    if not (len(a) == len(b) == len(c) == 3):
        raise ValueError("Points must be 3‑element iterables")
    aV, bV, cV = Vector(a), Vector(b), Vector(c)
    ab = bV - aV
    if ab.length < 1e-6:
        raise ValueError("Points a and b are too close")
    normal = ab.cross(cV - aV)
    if normal.length < 1e-6:
        raise ValueError("Degenerate triangle")
    x = ab.normalized()
    z = normal.normalized()
    y = z.cross(x)
    return Matrix((
        (x.x, y.x, z.x, aV.x),
        (x.y, y.y, z.y, aV.y),
        (x.z, y.z, z.z, aV.z),
        (0.0, 0.0, 0.0, 1.0),
    ))
