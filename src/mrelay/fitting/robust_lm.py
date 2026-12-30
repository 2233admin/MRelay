# SPDX-License-Identifier: GPL-3.0-only
"""Pure-NumPy central-difference Levenberg-Marquardt with grouped Huber / redescending IRLS."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def _group_norms(values: np.ndarray, group_size: int) -> np.ndarray:
    if group_size <= 1:
        return np.abs(values)
    n = len(values) // group_size
    if n * group_size != len(values):
        raise ValueError(f"residual length {len(values)} is not divisible by group_size={group_size}")
    return np.linalg.norm(values.reshape(n, group_size), axis=1)


def huber_weights(
    residuals: np.ndarray,
    delta: float,
    *,
    group_size: int = 1,
    redescending: bool = False,
) -> np.ndarray:
    """Return IRLS weights (1.0 on inliers <= delta) matching the exact M-estimator objective.

    When ``redescending=False``, computes convex Huber weights ``min(1, delta / r)``.
    When ``redescending=True``, computes C1 Huber-Log weights ``(delta / r)^2`` for ``r > delta``.
    """
    r = _group_norms(np.asarray(residuals, dtype=float), group_size)
    if delta <= 0.0:
        return np.ones(len(residuals), dtype=float)
    safe_r = np.maximum(r, 1e-12)
    if redescending:
        w = np.where(r <= delta, 1.0, (delta / safe_r) ** 2)
    else:
        w = np.where(r <= delta, 1.0, delta / safe_r)
    if group_size > 1:
        w = np.repeat(w, group_size)
    return w


def _robust_objective(
    residuals: np.ndarray,
    *,
    robust_delta: float | None,
    robust_slice: slice | None,
    group_size: int,
    redescending: bool,
) -> float:
    e = np.asarray(residuals, dtype=float)
    if robust_delta is None or robust_delta <= 0.0:
        return float(e @ e)
    idx = slice(None) if robust_slice is None else robust_slice
    data = e[idx]
    mask = np.ones(len(e), dtype=bool)
    mask[idx] = False
    priors = e[mask]

    r = _group_norms(data, group_size)
    d = float(robust_delta)
    if redescending:
        safe_r = np.maximum(r, d)
        # 2 * rho(r) so inlier zone equals exact r^2
        loss = np.where(r <= d, r * r, d * d * (1.0 + 2.0 * np.log(safe_r / d)))
    else:
        loss = np.where(r <= d, r * r, 2.0 * d * r - d * d)
    return float(np.sum(loss) + float(priors @ priors))


def _sqrt_weights(
    residuals: np.ndarray,
    *,
    robust_delta: float | None,
    robust_slice: slice | None,
    group_size: int,
    redescending: bool,
) -> np.ndarray:
    sw = np.ones(len(residuals), dtype=float)
    if robust_delta is None or robust_delta <= 0.0:
        return sw
    idx = slice(None) if robust_slice is None else robust_slice
    w = huber_weights(residuals[idx], robust_delta, group_size=group_size, redescending=redescending)
    sw[idx] = np.sqrt(w)
    return sw


def levenberg_marquardt(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    start: np.ndarray | list[float],
    *,
    rounds: int = 60,
    robust_delta: float | None = None,
    robust_slice: slice | None = None,
    group_size: int = 1,
    redescending: bool = False,
    eps: float = 1e-5,
    max_step: float = 0.5,
    central_diff: bool = True,
) -> tuple[np.ndarray, float]:
    """Damped Levenberg-Marquardt with optional central differences and grouped IRLS reweighting."""
    p = np.array(start, dtype=float)
    n_params = len(p)
    damp = 1e-2
    e = np.asarray(residual_fn(p), dtype=float)
    cost = _robust_objective(
        e,
        robust_delta=robust_delta,
        robust_slice=robust_slice,
        group_size=group_size,
        redescending=redescending,
    )
    eye = np.eye(n_params, dtype=float) * eps

    for _ in range(rounds):
        sw = _sqrt_weights(
            e,
            robust_delta=robust_delta,
            robust_slice=robust_slice,
            group_size=group_size,
            redescending=redescending,
        )
        cols = []
        if central_diff:
            for d in eye:
                ep = np.asarray(residual_fn(p + d), dtype=float)
                em = np.asarray(residual_fn(p - d), dtype=float)
                cols.append((ep - em) / (2.0 * eps))
        else:
            for d in eye:
                ep = np.asarray(residual_fn(p + d), dtype=float)
                cols.append((ep - e) / eps)
        jac = np.stack(cols, axis=1)
        wjac = jac * sw[:, None]
        we = e * sw
        hess = wjac.T @ wjac
        grad = wjac.T @ we
        diag = np.diag(np.diag(hess) + 1e-9)

        better = False
        gain = 0.0
        for _ in range(8):
            try:
                step = np.linalg.solve(hess + damp * diag, -grad)
            except np.linalg.LinAlgError:
                damp *= 4.0
                continue
            if not np.isfinite(step).all():
                damp *= 4.0
                continue
            inf_norm = float(np.max(np.abs(step)))
            if inf_norm > max_step:
                step = step * (max_step / inf_norm)
            cand_p = p + step
            tried = np.asarray(residual_fn(cand_p), dtype=float)
            if not np.isfinite(tried).all():
                damp *= 4.0
                continue
            tried_cost = _robust_objective(
                tried,
                robust_delta=robust_delta,
                robust_slice=robust_slice,
                group_size=group_size,
                redescending=redescending,
            )
            if tried_cost < cost:
                gain = 1.0 - tried_cost / max(cost, 1e-30)
                p, e, cost = cand_p, tried, tried_cost
                damp = max(damp / 3.0, 1e-9)
                better = True
                break
            damp *= 4.0
        if not better or gain < 1e-9:
            break
    return p, float(cost)


def multistart_lm(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    starts: list[list[float]] | list[np.ndarray],
    *,
    coarse_rounds: int = 8,
    refine_top: int = 3,
    refine_rounds: int = 25,
    polish_rounds: int = 80,
    robust_delta: float | None = None,
    robust_slice: slice | None = None,
    group_size: int = 1,
    redescending_polish: bool = True,
    basin_tol: float = 0.2,
) -> tuple[np.ndarray, float]:
    """Two-stage coarse-to-fine multi-start Levenberg-Marquardt with basin deduplication.

    Stage 1 screens all starts with fast forward-difference convex Huber LM.
    Stage 2 refines the top distinct basins with central-difference LM.
    Stage 3 polishes the winner with optional redescending C1 Huber-Log IRLS.
    """
    if not starts:
        raise ValueError("starts must be non-empty")

    coarse: list[tuple[float, np.ndarray]] = []
    for s in starts:
        p0, c0 = levenberg_marquardt(
            residual_fn,
            s,
            rounds=coarse_rounds,
            robust_delta=robust_delta,
            robust_slice=robust_slice,
            group_size=group_size,
            redescending=False,
            central_diff=False,
        )
        coarse.append((c0, p0))
    coarse.sort(key=lambda item: item[0])

    selected: list[np.ndarray] = []
    for _, cand in coarse:
        if len(selected) >= refine_top:
            break
        if all(float(np.linalg.norm(cand - prev)) > basin_tol for prev in selected):
            selected.append(cand)
    if len(selected) < min(refine_top, len(coarse)):
        for _, cand in coarse:
            if len(selected) >= refine_top:
                break
            if not any(np.allclose(cand, prev, atol=1e-9) for prev in selected):
                selected.append(cand)

    best_p: np.ndarray | None = None
    best_c = float("inf")
    use_redesc = bool(redescending_polish and robust_delta is not None and robust_delta > 0.0)
    for cand in selected:
        p1, c1 = levenberg_marquardt(
            residual_fn,
            cand,
            rounds=refine_rounds,
            robust_delta=robust_delta,
            robust_slice=robust_slice,
            group_size=group_size,
            redescending=use_redesc,
            central_diff=False,
        )
        if c1 < best_c:
            best_p, best_c = p1, c1

    assert best_p is not None
    return levenberg_marquardt(
        residual_fn,
        best_p,
        rounds=polish_rounds,
        robust_delta=robust_delta,
        robust_slice=robust_slice,
        group_size=group_size,
        redescending=use_redesc,
        central_diff=True,
    )
