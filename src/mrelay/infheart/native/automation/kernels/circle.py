# SPDX-License-Identifier: GPL-3.0-only
import numpy as np, math

def circle(points):
    """Best‑fit circle for a set of 3‑D points.
    Returns the projected points onto the fitted circle, preserving angular
    position. Raises ValueError for invalid input.
    """
    # ---- Validate input -------------------------------------------------
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points must be an Nx3 sequence of 3‑D coordinates")
    n = pts.shape[0]
    if n < 3:
        raise ValueError("at least three points are required")
    # ---- Plane fit via PCA ---------------------------------------------
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    cov = centered.T @ centered
    eig_vals, eig_vecs = np.linalg.eigh(cov)
    if eig_vals[1]<=1e-12*eig_vals[-1]: raise ValueError("Degenerate ring")
    normal = eig_vecs[:, np.argmin(eig_vals)]
    # ---- Build orthonormal basis in the plane ---------------------------
    if abs(normal[0]) < 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    else:
        ref = np.array([0.0, 1.0, 0.0])
    u = np.cross(normal, ref)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)  # already unit length
    # ---- Project points onto the plane ----------------------------------
    proj = centered - np.outer(centered @ normal, normal)
    x = proj @ u
    y = proj @ v
    # ---- Least‑squares circle fit in 2‑D ---------------------------------
    A = np.column_stack((2 * x, 2 * y, np.ones_like(x)))
    b = x * x + y * y
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c = sol
    r2 = cx * cx + cy * cy + c
    if r2 <= 0:
        raise ValueError("degenerate configuration: cannot fit a circle")
    r = math.sqrt(r2)
    # ---- Preserve angular coordinate, map back to 3‑D --------------------
    if np.min(np.hypot(y-cy,x-cx))<1e-10*r: raise ValueError("Ambiguous angle")
    angles = np.arctan2(y - cy, x - cx)
    circ_x = cx + r * np.cos(angles)
    circ_y = cy + r * np.sin(angles)
    result = centroid + np.outer(circ_x, u) + np.outer(circ_y, v)
    return [tuple(p) for p in result]
