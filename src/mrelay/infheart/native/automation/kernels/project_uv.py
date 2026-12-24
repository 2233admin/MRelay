# SPDX-License-Identifier: GPL-3.0-only
import math

def project_uv(points, axis):
    """
    Projects a list of 3D points onto a plane orthogonal to the given axis,
    centers them, and uniformly scales them to fit inside the unit square [0,1]².

    Args:
        points: iterable of (x, y, z) tuples or lists with numeric values.
        axis: one of 'X', 'Y', or 'Z' (case‑insensitive) indicating the projection plane.

    Returns:
        List of (u, v) tuples in the range [0, 1].

    Raises:
        ValueError: for invalid input.
    """
    # --- validation ---------------------------------------------------------
    if not hasattr(points, '__iter__'):
        raise ValueError("points must be an iterable of 3‑D coordinates")
    pts = list(points)
    if not pts:
        raise ValueError("points iterable is empty")
    for p in pts:
        if not (hasattr(p, '__len__') and len(p) == 3):
            raise ValueError(f"point {p} is not a 3‑tuple")
        if not all(isinstance(coord, (int, float)) for coord in p):
            raise ValueError(f"point {p} contains non‑numeric values")

    axis = axis.upper()
    if axis not in ('X', 'Y', 'Z'):
        raise ValueError("axis must be one of 'X', 'Y', 'Z'")

    # --- centering -----------------------------------------------------------
    n = len(pts)
    cx = sum(p[0] for p in pts) / n
    cy = sum(p[1] for p in pts) / n
    cz = sum(p[2] for p in pts) / n
    centered = [(p[0] - cx, p[1] - cy, p[2] - cz) for p in pts]

    # --- orthographic projection --------------------------------------------
    if axis == 'X':
        proj = [(p[1], p[2]) for p in centered]   # (y, z)
    elif axis == 'Y':
        proj = [(p[0], p[2]) for p in centered]   # (x, z)
    else:  # 'Z'
        proj = [(p[0], p[1]) for p in centered]   # (x, y)

    # --- compute uniform scale to fit unit square ---------------------------
    us, vs = zip(*proj)
    min_u, max_u = min(us), max(us)
    min_v, max_v = min(vs), max(vs)
    range_u = max_u - min_u
    range_v = max_v - min_v
    max_range = max(range_u, range_v)

    if math.isclose(max_range, 0.0):
        # all points coincide; map them to the centre of the UV square
        return [(0.5, 0.5) for _ in proj]

    scale = 1.0 / max_range
    center_u = (max_u + min_u) * 0.5
    center_v = (max_v + min_v) * 0.5

    # --- apply scaling and shift to unit square ------------------------------
    uv = [((u - center_u) * scale + 0.5, (v - center_v) * scale + 0.5) for u, v in proj]
    return uv
