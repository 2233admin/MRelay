# SPDX-License-Identifier: GPL-3.0-only
def patch(bottom, top, left, right):
    """
    Generate a discrete Coons quad patch.
    bottom/top: left‑to‑right points,
    left/right: bottom‑to‑top points.
    Returns (vertices, quad_faces) with +Z normal.
    """
    # Validate types and lengths
    for name, seq in (("bottom", bottom), ("top", top), ("left", left), ("right", right)):
        if not isinstance(seq, (list, tuple)):
            raise ValueError(f"{name} must be a list or tuple of points")
        if len(seq) < 2:
            raise ValueError(f"{name} must contain at least two points")
        for p in seq:
            if not (isinstance(p, (list, tuple)) and len(p) == 3):
                raise ValueError(f"All points in {name} must be 3D tuples")

    if len(bottom) != len(top):
        raise ValueError("bottom and top must have the same number of points")
    if len(left) != len(right):
        raise ValueError("left and right must have the same number of points")

    # Corner check
    if bottom[0] != left[0]:
        raise ValueError("bottom[0] must equal left[0]")
    if bottom[-1] != right[0]:
        raise ValueError("bottom[-1] must equal right[0]")
    if top[0] != left[-1]:
        raise ValueError("top[0] must equal left[-1]")
    if top[-1] != right[-1]:
        raise ValueError("top[-1] must equal right[-1]")

    nu = len(bottom)      # points along u (left‑right)
    nv = len(left)        # points along v (bottom‑top)

    if 2*(nu-1)*(nv-1)>=12000:
        raise ValueError("Patch too large")
    vertices = []
    for j in range(nv):
        v = j / (nv - 1)   # param along vertical direction
        L = left[j]
        R = right[j]
        for i in range(nu):
            u = i / (nu - 1)   # param along horizontal direction
            B = bottom[i]
            T = top[i]

            # Coons blending
            p00 = bottom[0]
            p10 = bottom[-1]
            p01 = top[0]
            p11 = top[-1]

            vertices.append(tuple(
                (1-u)*L[k]+u*R[k]+(1-v)*B[k]+v*T[k]
                - (1-v)*((1-u)*p00[k]+u*p10[k])-v*((1-u)*p01[k]+u*p11[k])
                for k in range(3)))
    quad_faces = []
    for j in range(nv - 1):
        for i in range(nu - 1):
            v0 = j * nu + i
            v1 = v0 + 1
            v2 = v0 + nu + 1
            v3 = v0 + nu
            quad_faces.append((v0, v1, v2, v3))

    return vertices, quad_faces
