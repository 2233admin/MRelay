# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
from math import isfinite

def flatten(points):
    """
    Orthogonal projection of 3D coordinates onto the least‑squares best‑fit plane.
    Parameters
    ----------
    points : iterable of 3‑tuple floats
        Input coordinates. Must contain at least three non‑collinear points.
    Returns
    -------
    list[tuple[float, float, float]]
        Projected points lying on the fitted plane.
    Raises
    ------
    ValueError
        If input validation fails or points are collinear/degenerate.
    """
    # ---- input validation -------------------------------------------------
    pts = list(points)
    if len(pts) < 3:
        raise ValueError("At least three points required to define a plane.")
    for i, p in enumerate(pts):
        if not (isinstance(p, (list, tuple)) and len(p) == 3):
            raise ValueError(f"Point {i} is not a 3‑tuple.")
        if not all(isfinite(coord) for coord in p):
            raise ValueError(f"Point {i} contains non‑finite coordinates.")
    # ---- compute centroid --------------------------------------------------
    arr = np.asarray(pts, dtype=float)
    centroid = arr.mean(axis=0)
    # ---- center data --------------------------------------------------------
    centered = arr - centroid
    # ---- singular value decomposition ----------------------------------------
    #  Vt rows are right singular vectors; the last corresponds to smallest sigma.
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    # ---- check for degeneracy (collinear or coincident) --------------------
    eps = 1e-12
    if s[0] < eps:
        raise ValueError("All points are coincident.")
    if s[1] < eps * s[0]:
        raise ValueError("Points are collinear; cannot define a unique plane.")
    # ---- plane normal is the singular vector of smallest singular value ----------
    normal = vt[-1]
    # ---- project each point orthogonally onto the plane ------------------------
    proj = []
    for p in arr:
        diff = p - centroid
        distance = np.dot(diff, normal)
        projected = p - distance * normal
        proj.append((float(projected[0]), float(projected[1]), float(projected[2])))
    return proj
