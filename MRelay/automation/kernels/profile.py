# SPDX-License-Identifier: GPL-3.0-only
from math import sin, cos, pi, sqrt
from mathutils import Vector


def _to_vector(p):
    """Convert an iterable of 3 numbers to a mathutils.Vector."""
    try:
        x, y, z = p
    except Exception:
        raise ValueError("Point must be an iterable of three numeric values.")
    return Vector((float(x), float(y), float(z)))


def profile(start, end, radius, segments):
    """
    Generate a tapered capsule-like mesh between *start* and *end*.

    Parameters
    ----------
    start, end : iterable of 3 numbers
        End points of the capsule.
    radius : float or (float, float)
        Radius at *start* and *end*. If a single float is given the capsule is uniform.
    segments : int
        Number of segments around the circumference (>=3).

    Returns
    -------
    verts : list[tuple[float, float, float]]
        Vertices of the mesh.
    faces : list[tuple[int, ...]]
        Faces (triangles or quads) with positive winding.
    """
    # ---- validation -------------------------------------------------
    start_v = _to_vector(start)
    end_v = _to_vector(end)

    if isinstance(radius, (list, tuple)):
        if len(radius) != 2:
            raise ValueError("radius tuple must contain exactly two values.")
        r0, r1 = map(float, radius)
    else:
        r0 = r1 = float(radius)

    if r0 <= 0 or r1 <= 0:
        raise ValueError("Radii must be positive numbers.")
    if not isinstance(segments, int) or segments < 3:
        raise ValueError("segments must be an integer >= 3.")

    axis = end_v - start_v
    length = axis.length
    if length <= r0 + r1:
        raise ValueError("Distance between points must exceed sum of radii.")
    direction = axis.normalized()

    # Orthogonal basis for the circular cross‑section
    # Choose a vector not parallel to direction
    arbitrary = Vector((1.0, 0.0, 0.0)) if abs(direction.dot(Vector((1.0, 0.0, 0.0)))) < 0.9 else Vector((0.0, 1.0, 0.0))
    u = direction.cross(arbitrary).normalized()
    v = direction.cross(u).normalized()

    # Positions of the two circles that bound the cylindrical part
    inner_start = start_v + direction * r0
    inner_end = end_v - direction * r1

    count=max(2,segments//4)
    if 4*count*segments>=12000:
        raise ValueError("Triangle budget exceeded")
    verts=[tuple(start_v)]
    faces=[]
    for sign,center,r in [(-1,inner_start,r0),(1,inner_end,r1)]:
        for j in range(count):
            angle=sign*pi*.5*((count-1-j if sign<0 else j)/count)
            for i in range(segments):
                a=2*pi*i/segments
                verts.append(tuple(center+r*(direction*sin(angle)+(u*cos(a)+v*sin(a))*cos(angle))))
    verts.append(tuple(end_v))
    last=len(verts)-1
    for i in range(segments):
        a,b=i+1,(i+1)%segments+1
        faces.append((0,b,a))
        for row in range(2*count-1):
            faces.append((a,b,b+segments,a+segments))
            a+=segments
            b+=segments
        faces.append((last,a,b))
    return verts,faces
