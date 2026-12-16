# SPDX-License-Identifier: GPL-3.0-only
import math
from mathutils import Vector, Matrix

def _vec(p):
    return Vector(p)

def pipe(points, radius, sides):
    if not isinstance(points, (list, tuple)) or len(points) < 2:
        raise ValueError("points must be a sequence of at least two 3‑D points")
    if not isinstance(radius, (int, float)) or radius <= 0:
        raise ValueError("radius must be a positive number")
    if not isinstance(sides, int) or sides < 3:
        raise ValueError("sides must be an integer >= 3")
    n = len(points)

    # triangle budget check (2 triangles per quad + caps)
    if sides * 2 * (n - 1) + 2 * sides > 11999:
        raise ValueError("mesh would exceed 11999 triangles with given parameters")

    verts = []
    rings = []          # list of start index of each ring in verts
    # initial frame
    p0 = _vec(points[0])
    p1 = _vec(points[1])
    if any(math.dist(a,b)<1e-8 for a,b in zip(points,points[1:])):
        raise ValueError("Repeated point")
    tan = (p1 - p0).normalized()
    # pick a stable initial normal
    alt = Vector((0.0, 0.0, 1.0)) if abs(tan.dot(Vector((0.0, 0.0, 1.0)))) < 0.9 else Vector((0.0, 1.0, 0.0))
    normal = tan.cross(alt).normalized()
    binorm = tan.cross(normal).normalized()

    for i, pt in enumerate(points):
        pt = _vec(pt)

        if i > 0:
            prev_tan = tan
            tan = (pt - _vec(points[i - 1])).normalized()
            # parallel transport rotation
            if i+1<n:
                tan=(tan+(_vec(points[i+1])-pt).normalized()).normalized()
                if tan.length<.5: raise ValueError("Path doubles back")
            axis = prev_tan.cross(tan)
            if axis.length > 1e-6:
                axis.normalize()
                angle = math.acos(max(-1.0, min(1.0, prev_tan.dot(tan))))
                # rotate normal and binorm around axis by angle
                rot = Matrix.Rotation(angle, 4, axis)
                normal = rot @ normal
                binorm = rot @ binorm

        ring_start = len(verts)
        rings.append(ring_start)
        for j in range(sides):
            theta = 2 * math.pi * j / sides
            offset = radius * (math.cos(theta) * normal + math.sin(theta) * binorm)
            verts.append(tuple((pt + offset).to_tuple()))
    # cap center vertices
    start_center_idx = len(verts)
    verts.append(tuple(p0.to_tuple()))
    end_center_idx = len(verts)
    verts.append(tuple(_vec(points[-1]).to_tuple()))

    faces = []
    # side faces (quads split into two triangles)
    for i in range(n - 1):
        a0 = rings[i]
        a1 = rings[i + 1]
        for j in range(sides):
            v0 = a0 + j
            v1 = a0 + (j + 1) % sides
            v2 = a1 + (j + 1) % sides
            v3 = a1 + j
            faces.append((v0, v1, v2))
            faces.append((v0, v2, v3))
    # start cap (winding opposite to first segment direction)
    for j in range(sides):
        v0 = start_center_idx
        v1 = rings[0] + (j + 1) % sides
        v2 = rings[0] + j
        faces.append((v0, v1, v2))
    # end cap (winding same as last segment direction)
    for j in range(sides):
        v0 = end_center_idx
        v1 = rings[-1] + j
        v2 = rings[-1] + (j + 1) % sides
        faces.append((v0, v1, v2))

    return verts, faces
