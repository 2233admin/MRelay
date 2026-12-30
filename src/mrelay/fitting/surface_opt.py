# SPDX-License-Identifier: GPL-3.0-only
"""Pure-NumPy surface RBF, sphere Gauss-Newton, PSOR draping, mesh relaxation, A* and Taubin smoothing."""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable

import numpy as np

_SQRT2 = math.sqrt(2.0)
_SQRT2_MINUS_1 = _SQRT2 - 1.0
_STEP_8 = (
    (-1, -1, _SQRT2),
    (-1, 0, 1.0),
    (-1, 1, _SQRT2),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (1, -1, _SQRT2),
    (1, 0, 1.0),
    (1, 1, _SQRT2),
)


def solve_rbf_weights(
    directions: np.ndarray,
    radii: np.ndarray,
    *,
    ease: float = 0.008,
    kernel_eps: float = 0.004,
    dedup_tol: float = 1e-6,
    cond_limit: float = 1e10,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve multiquadric spherical RBF saddle-point system with deduplication and SVD fallback."""
    dirs = np.asarray(directions, dtype=float)
    rads = np.asarray(radii, dtype=float)
    if len(dirs) == 0:
        raise ValueError("directions must be non-empty")

    # Merge near-coincident directions by averaging radii so K stays well-conditioned.
    unique_dirs: list[np.ndarray] = []
    unique_rads: list[float] = []
    counts: list[int] = []
    tol2 = dedup_tol * dedup_tol
    for u, r in zip(dirs, rads, strict=True):
        merged = False
        for idx, prev in enumerate(unique_dirs):
            diff = u - prev
            if float(diff @ diff) <= tol2:
                c = counts[idx]
                unique_rads[idx] = (unique_rads[idx] * c + float(r)) / (c + 1)
                counts[idx] = c + 1
                merged = True
                break
        if not merged:
            unique_dirs.append(u.copy())
            unique_rads.append(float(r))
            counts.append(1)

    at = np.asarray(unique_dirs, dtype=float)
    far = np.asarray(unique_rads, dtype=float)
    n = len(at)
    diff_mat = at[:, None, :] - at[None, :, :]
    k_mat = np.sqrt(np.sum(diff_mat * diff_mat, axis=2) + kernel_eps) - ease * np.eye(n, dtype=float)
    line = np.c_[np.ones(n, dtype=float), at]
    system = np.block([[k_mat, line], [line.T, np.zeros((4, 4), dtype=float)]])
    rhs = np.r_[far, np.zeros(4, dtype=float)]

    cond = float(np.linalg.cond(system))
    if not np.isfinite(cond) or cond > cond_limit:
        weights, *_ = np.linalg.lstsq(system, rhs, rcond=1e-10)
    else:
        try:
            weights = np.linalg.solve(system, rhs)
        except np.linalg.LinAlgError:
            weights, *_ = np.linalg.lstsq(system, rhs, rcond=1e-10)
    return at, np.asarray(weights, dtype=float), cond


def fit_sphere_gn(
    points: np.ndarray,
    radius: float,
    *,
    max_iters: int = 20,
    tol: float = 1e-12,
) -> np.ndarray:
    """Damped Gauss-Newton center fit for a fixed-radius sphere bulging toward -Y."""
    pts = np.asarray(points, dtype=float)
    if len(pts) == 0:
        raise ValueError("points must be non-empty")
    at = pts.mean(axis=0) + np.array([0.0, float(radius), 0.0], dtype=float)
    damp = 1e-6
    eye3 = np.eye(3, dtype=float)

    d = at - pts
    far = np.maximum(np.linalg.norm(d, axis=1), 1e-12)
    res = far - float(radius)
    cost = float(res @ res)

    for _ in range(max_iters):
        jac = d / far[:, None]
        hess = jac.T @ jac
        grad = jac.T @ res
        accepted = False
        for _ in range(8):
            try:
                step = np.linalg.solve(hess + damp * eye3, -grad)
            except np.linalg.LinAlgError:
                damp *= 10.0
                continue
            cand = at + step
            d_new = cand - pts
            far_new = np.maximum(np.linalg.norm(d_new, axis=1), 1e-12)
            res_new = far_new - float(radius)
            cost_new = float(res_new @ res_new)
            if np.isfinite(cost_new) and cost_new <= cost:
                step_norm = float(np.linalg.norm(step))
                at, d, far, res, cost = cand, d_new, far_new, res_new, cost_new
                damp = max(damp * 0.25, 1e-12)
                accepted = True
                if step_norm < tol:
                    return at
                break
            damp *= 10.0
        if not accepted:
            break
    return at


def drape_psor(
    quads: list[tuple[int, int, int, int]],
    wanted: np.ndarray,
    gap: float,
    pins: list[int] | np.ndarray,
    *,
    passes: int = 300,
    points: np.ndarray | None = None,
    omega: float = 1.55,
    tol: float = 1e-9,
) -> np.ndarray:
    """Vectorized multi-color Projected SOR obstacle membrane solver guaranteeing y <= limit - gap."""
    wanted_arr = np.asarray(wanted, dtype=float)
    n = len(wanted_arr)
    beside: list[set[int]] = [set() for _ in range(n)]
    for q in quads:
        for a, b in zip(q, (*q[1:], q[0]), strict=True):
            beside[a].add(b)
            beside[b].add(a)

    known = ~np.isnan(wanted_arr)
    if not known.any():
        raise ValueError("这片在头的正面投影里找不到表面")

    y = np.where(known, wanted_arr, float(np.nanmean(wanted_arr))).astype(float)
    limit = np.where(known, wanted_arr, np.inf)
    held = np.zeros(n, dtype=bool)
    held[list(pins)] = True
    held &= known

    pts = np.asarray(points, dtype=float) if points is not None else None
    nbrs = [sorted(s) for s in beside]
    counts = np.array([len(ns) for ns in nbrs], dtype=int)
    deg = np.maximum(counts, 1).astype(float)
    start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    flat = np.concatenate([np.array(ns, dtype=int) for ns in nbrs]) if int(counts.sum()) else np.empty(0, int)

    if pts is not None and len(flat):
        owners = np.repeat(np.arange(n, dtype=int), counts)
        edge_len = np.linalg.norm(pts[owners] - pts[flat], axis=1)
        flat_w = 1.0 / np.maximum(edge_len, 1e-6)
        wsum = np.maximum(np.add.reduceat(flat_w, start), 1e-12)
    else:
        flat_w = None
        wsum = deg

    # Greedy graph coloring (quad meshes are typically 2-colorable) for vectorized Gauss-Seidel PSOR
    colors = np.full(n, -1, dtype=int)
    for i in range(n):
        used = {colors[j] for j in nbrs[i] if colors[j] >= 0}
        c = 0
        while c in used:
            c += 1
        colors[i] = c
    n_colors = int(colors.max()) + 1 if n else 0
    color_groups: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]] = []
    for c in range(n_colors):
        idx = np.flatnonzero((colors == c) & ~held & (counts > 0))
        if len(idx) == 0:
            continue
        c_counts = counts[idx]
        c_start = np.concatenate([[0], np.cumsum(c_counts)[:-1]])
        c_flat = np.concatenate([np.array(nbrs[int(i)], dtype=int) for i in idx])
        if pts is not None:
            c_own = np.repeat(idx, c_counts)
            c_w = 1.0 / np.maximum(np.linalg.norm(pts[c_own] - pts[c_flat], axis=1), 1e-6)
            c_wsum = np.maximum(np.add.reduceat(c_w, c_start), 1e-12)
        else:
            c_w = None
            c_wsum = c_counts.astype(float)
        color_groups.append((idx, c_start, c_flat, c_w, c_wsum))

    w_relax = float(np.clip(omega, 1.0, 1.85))
    one_minus_w = 1.0 - w_relax

    for _ in range(passes):
        max_delta = 0.0
        for idx, c_start, c_flat, c_w, c_wsum in color_groups:
            vals = y[c_flat] if c_w is None else y[c_flat] * c_w
            avg = np.add.reduceat(vals, c_start) / c_wsum
            proposed = one_minus_w * y[idx] + w_relax * avg
            new_vals = np.minimum(proposed, limit[idx])
            delta = float(np.max(np.abs(new_vals - y[idx])))
            if delta > max_delta:
                max_delta = delta
            y[idx] = new_vals
        if max_delta < tol:
            break

    # Gentle forward kink easing away from pins, strictly preserving y <= limit.
    def around(values: np.ndarray) -> np.ndarray:
        if flat_w is None:
            return np.add.reduceat(values[flat], start) / deg
        return np.add.reduceat(values[flat] * flat_w, start) / wsum

    free = np.where(held, 0.0, 1.0)
    for _ in range(3):
        free = np.where(held, 0.0, around(free))
    eased = np.minimum(y, np.minimum.reduceat(y[flat], start))
    for _ in range(4):
        eased = around(eased)
    y = np.minimum(y * (1.0 - 0.5 * free) + eased * (0.5 * free), limit)
    return y - float(gap)


def relax_mesh_weighted(
    points: np.ndarray,
    faces: np.ndarray,
    held: set[int],
    surface_fn: Callable[[np.ndarray], np.ndarray],
    *,
    turns: int = 60,
    damping: float = 0.5,
) -> np.ndarray:
    """Length-proportional spring relaxation on a surface preserving midline x=0 and pinned vertices."""
    p = np.array(points, dtype=float)
    n = len(p)
    free_mask = np.ones(n, dtype=bool)
    if held:
        free_mask[list(held)] = False
    on = np.flatnonzero(free_mask)
    middle = np.abs(p[:, 0]) < 1e-4
    mid_free = np.flatnonzero(middle & free_mask)

    pairs = np.unique(
        np.sort(np.vstack([faces[:, [i, (i + 1) % 4]] for i in range(4)]), axis=1),
        axis=0,
    )
    a_idx, b_idx = pairs[:, 0], pairs[:, 1]
    if len(on):
        p[on] = surface_fn(p[on])
    if len(mid_free):
        p[mid_free, 0] = 0.0
        p[mid_free] = surface_fn(p[mid_free])
        p[mid_free, 0] = 0.0

    for _ in range(turns):
        # Pull proportionally stronger toward longer incident edges to equalize quad aspect ratios.
        edge_len = np.linalg.norm(p[a_idx] - p[b_idx], axis=1)
        med = float(np.median(edge_len)) if len(edge_len) else 1.0
        w = np.clip(edge_len / max(med, 1e-9), 0.25, 4.0)

        total = np.zeros_like(p)
        wsum = np.zeros(n, dtype=float)
        np.add.at(total, a_idx, p[b_idx] * w[:, None])
        np.add.at(total, b_idx, p[a_idx] * w[:, None])
        np.add.at(wsum, a_idx, w)
        np.add.at(wsum, b_idx, w)
        mean = total / np.maximum(wsum[:, None], 1e-12)

        q = p.copy()
        if len(on):
            q[on] = surface_fn(p[on] + damping * (mean[on] - p[on]))
        if len(mid_free):
            q[mid_free, 0] = 0.0
            q[mid_free] = surface_fn(q[mid_free])
            q[mid_free, 0] = 0.0
        p = q
    return p


def astar_grid_path(
    cost: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
) -> list[tuple[int, int]]:
    """Exact optimal 8-connected shortest path via admissible octile-heuristic A*."""
    grid = np.asarray(cost, dtype=float)
    h, w = grid.shape
    sy, sx = int(start[0]), int(start[1])
    gy, gx = int(goal[0]), int(goal[1])
    if (sy, sx) == (gy, gx):
        return [(sy, sx)]

    min_c = max(float(grid.min()), 0.0)
    flat_cost = grid.ravel().tolist()
    start_idx = sy * w + sx
    goal_idx = gy * w + gx

    g_score = [math.inf] * (h * w)
    parent = [-1] * (h * w)
    g_score[start_idx] = 0.0

    dy0 = abs(gy - sy)
    dx0 = abs(gx - sx)
    h0 = min_c * (max(dy0, dx0) + _SQRT2_MINUS_1 * min(dy0, dx0))
    queue: list[tuple[float, float, int]] = [(h0, 0.0, start_idx)]

    while queue:
        _, g_cur, idx = heapq.heappop(queue)
        if idx == goal_idx:
            break
        if g_cur > g_score[idx]:
            continue
        cy, cx = divmod(idx, w)
        for dy, dx, step_len in _STEP_8:
            ny = cy + dy
            nx = cx + dx
            if 0 <= ny < h and 0 <= nx < w:
                n_idx = ny * w + nx
                cand_g = g_cur + flat_cost[n_idx] * step_len
                if cand_g < g_score[n_idx]:
                    g_score[n_idx] = cand_g
                    parent[n_idx] = idx
                    rdy = abs(gy - ny)
                    rdx = abs(gx - nx)
                    heur = min_c * (
                        (rdy if rdy >= rdx else rdx) + _SQRT2_MINUS_1 * (rdx if rdy >= rdx else rdy)
                    )
                    heapq.heappush(queue, (cand_g + heur, cand_g, n_idx))

    if parent[goal_idx] == -1:
        raise ValueError("no path between start and goal")
    path_idx = [goal_idx]
    cur = goal_idx
    while cur != start_idx:
        cur = parent[cur]
        path_idx.append(cur)
    path_idx.reverse()
    return [divmod(i, w) for i in path_idx]


def taubin_smooth_polyline(
    points: np.ndarray,
    *,
    iters: int = 8,
    lam: float = 0.45,
    mu: float = -0.48,
    keep_ends: bool = True,
) -> np.ndarray:
    """Non-shrinking Taubin (lambda/mu) polyline smoothing that removes stairs while preserving corners."""
    p = np.array(points, dtype=float)
    if len(p) < 4:
        return p
    for _ in range(iters):
        for factor in (lam, mu):
            lap = 0.5 * (p[:-2] + p[2:]) - p[1:-1]
            p[1:-1] = p[1:-1] + factor * lap
            if not keep_ends:
                p[0] = p[0] + factor * (p[1] - p[0])
                p[-1] = p[-1] + factor * (p[-2] - p[-1])
    return p
