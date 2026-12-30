# SPDX-License-Identifier: GPL-3.0-only
"""Epipolar shared-Z front/side turnaround consistency audit and weighted Huber-IRLS reconciliation."""

from __future__ import annotations

import numpy as np

from .robust_lm import huber_weights


def _slice_extents(coords_2d: np.ndarray, z_bins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-Z-slice (half_span, center) for a 2D silhouette point cloud [(u, z)]."""
    pts = np.asarray(coords_2d, dtype=float)
    u, z = pts[:, 0], pts[:, 1]
    n_bins = len(z_bins) - 1
    half_span = np.full(n_bins, np.nan, dtype=float)
    center = np.full(n_bins, np.nan, dtype=float)
    for k in range(n_bins):
        lo, hi = z_bins[k], z_bins[k + 1]
        mask = (z >= lo) & (z <= hi) if k == n_bins - 1 else (z >= lo) & (z < hi)
        if np.any(mask):
            uk = u[mask]
            half_span[k] = 0.5 * float(np.max(uk) - np.min(uk))
            center[k] = 0.5 * float(np.max(uk) + np.min(uk))
    return half_span, center


def audit_turnaround_epipolar(
    front_xz: np.ndarray,
    side_yz: np.ndarray,
    *,
    n_bins: int = 24,
    z_tol: float = 0.03,
) -> dict[str, float | bool | list[int]]:
    """Audit front (x, z) vs side (y, z) orthographic views along their shared epipolar Z-axis."""
    front = np.asarray(front_xz, dtype=float)
    side = np.asarray(side_yz, dtype=float)
    if front.ndim != 2 or front.shape[1] != 2 or side.ndim != 2 or side.shape[1] != 2:
        raise ValueError("front_xz and side_yz must be (N, 2) arrays")

    fz_min, fz_max = float(front[:, 1].min()), float(front[:, 1].max())
    sz_min, sz_max = float(side[:, 1].min()), float(side[:, 1].max())
    f_height = max(fz_max - fz_min, 1e-9)
    s_height = max(sz_max - sz_min, 1e-9)
    scale_ratio = s_height / f_height
    z_min_shift = abs(sz_min - fz_min) / f_height
    z_max_shift = abs(sz_max - fz_max) / f_height
    z_extent_mismatch = max(abs(1.0 - scale_ratio), z_min_shift, z_max_shift)

    # Quantile-matched vertical landmark residual along shared Z
    qs = np.linspace(0.05, 0.95, n_bins)
    fq = np.quantile(front[:, 1], qs)
    sq = np.quantile(side[:, 1], qs)
    dz = np.abs(sq - fq) / f_height
    mean_abs_dz = float(np.mean(dz))
    max_abs_dz = float(np.max(dz))

    # Normalized cross-section profile correlation along common Z overlap
    z_lo = min(fz_min, sz_min)
    z_hi = max(fz_max, sz_max)
    z_bins = np.linspace(z_lo, z_hi, n_bins + 1)
    f_span, _ = _slice_extents(front, z_bins)
    s_span, _ = _slice_extents(side, z_bins)
    valid = np.isfinite(f_span) & np.isfinite(s_span)
    if int(valid.sum()) >= 3 and np.std(f_span[valid]) > 1e-9 and np.std(s_span[valid]) > 1e-9:
        corr = float(np.corrcoef(f_span[valid], s_span[valid])[0, 1])
    else:
        corr = 0.0

    mismatch_bins = [int(i) for i, val in enumerate(dz) if val > z_tol]
    consistent = bool(z_extent_mismatch <= z_tol and max_abs_dz <= z_tol)
    return {
        "scale_ratio": float(scale_ratio),
        "z_extent_mismatch": float(z_extent_mismatch),
        "mean_abs_dz": mean_abs_dz,
        "max_abs_dz": max_abs_dz,
        "epipolar_corr_r": corr,
        "mismatch_bins": mismatch_bins,
        "consistent": consistent,
    }


def reconcile_turnaround_irls(
    front_xz: np.ndarray,
    side_yz: np.ndarray,
    *,
    front_weight: float = 1.0,
    side_weight: float = 1.0,
    huber_delta: float = 0.02,
    n_slices: int = 32,
    max_iters: int = 15,
) -> dict[str, np.ndarray | float]:
    """Reconcile inconsistent front (x, z) and side (y, z) views via weighted Huber-IRLS on Z.

    Fits an affine vertical alignment ``z_aligned = a * z_side + b`` minimizing Huber-reweighted
    quantile residuals against a confidence-weighted consensus Z-frame, then reconstructs
    consistent elliptical 3D cross-sections ``(rx, ry, cy, z)`` per slice.
    """
    front = np.asarray(front_xz, dtype=float)
    side = np.asarray(side_yz, dtype=float)
    if front.ndim != 2 or front.shape[1] != 2 or side.ndim != 2 or side.shape[1] != 2:
        raise ValueError("front_xz and side_yz must be (N, 2) arrays")
    if front_weight <= 0.0 or side_weight <= 0.0:
        raise ValueError("front_weight and side_weight must be positive")

    qs = np.linspace(0.02, 0.98, max(n_slices, 12))
    zf = np.quantile(front[:, 1], qs)
    zs = np.quantile(side[:, 1], qs)

    # Robust affine fit mapping side Z -> front Z via Huber-IRLS
    design = np.c_[zs, np.ones_like(zs)]
    scale = max(float(zf.max() - zf.min()), 1e-9)
    w = np.ones_like(zf)
    a, b = 1.0, 0.0
    for _ in range(max_iters):
        sw = np.sqrt(w)
        lhs = design * sw[:, None]
        rhs = zf * sw
        sol, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
        a_new, b_new = float(sol[0]), float(sol[1])
        res = (a_new * zs + b_new - zf) / scale
        w = huber_weights(res, huber_delta, redescending=True)
        if abs(a_new - a) < 1e-10 and abs(b_new - b) < 1e-10:
            a, b = a_new, b_new
            break
        a, b = a_new, b_new

    # Blend consensus vertical transform according to view confidence weights
    alpha = side_weight / (front_weight + side_weight)
    # Transform side toward consensus, and front by complementary fraction
    side_to_cons_a = 1.0 + (1.0 - alpha) * (a - 1.0)
    side_to_cons_b = (1.0 - alpha) * b
    front_to_cons_a = side_to_cons_a / max(a, 1e-9)
    front_to_cons_b = side_to_cons_b - front_to_cons_a * b

    front_aligned = front.copy()
    front_aligned[:, 1] = front_to_cons_a * front[:, 1] + front_to_cons_b
    side_aligned = side.copy()
    side_aligned[:, 1] = side_to_cons_a * side[:, 1] + side_to_cons_b

    z_lo = max(float(front_aligned[:, 1].min()), float(side_aligned[:, 1].min()))
    z_hi = min(float(front_aligned[:, 1].max()), float(side_aligned[:, 1].max()))
    if z_hi <= z_lo:
        z_lo = min(float(front_aligned[:, 1].min()), float(side_aligned[:, 1].min()))
        z_hi = max(float(front_aligned[:, 1].max()), float(side_aligned[:, 1].max()))

    z_edges = np.linspace(z_lo, z_hi, n_slices + 1)
    z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])
    rx, cx = _slice_extents(front_aligned, z_edges)
    ry, cy = _slice_extents(side_aligned, z_edges)

    # Interpolate any empty slice gaps cleanly
    for arr in (rx, cx, ry, cy):
        good = np.isfinite(arr)
        if good.any() and not good.all():
            arr[~good] = np.interp(z_mid[~good], z_mid[good], arr[good])
        elif not good.any():
            arr[:] = 0.0

    post_audit = audit_turnaround_epipolar(front_aligned, side_aligned, n_bins=min(n_slices, 24))
    return {
        "front_aligned": front_aligned,
        "side_aligned": side_aligned,
        "z_slices": z_mid,
        "rx": rx,
        "cx": cx,
        "ry": ry,
        "cy": cy,
        "side_scale_z": float(a),
        "side_shift_z": float(b),
        "post_max_abs_dz": float(post_audit["max_abs_dz"]),
        "post_mean_abs_dz": float(post_audit["mean_abs_dz"]),
    }
