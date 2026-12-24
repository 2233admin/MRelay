# SPDX-License-Identifier: GPL-3.0-only
import math
from typing import Iterable, List, Tuple

Vector = Tuple[float, float, float]

def _add(a: Vector, b: Vector) -> Vector:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])

def _sub(a: Vector, b: Vector) -> Vector:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

def _mul(a: Vector, s: float) -> Vector:
    return (a[0] * s, a[1] * s, a[2] * s)

def _div(a: Vector, s: float) -> Vector:
    return (a[0] / s, a[1] / s, a[2] / s)

def _avg(*vs: Vector) -> Vector:
    n = len(vs)
    sum_v = (0.0, 0.0, 0.0)
    for v in vs:
        sum_v = _add(sum_v, v)
    return _div(sum_v, n)

def fair(points: Iterable[Vector],
         strength: float,
         iterations: int,
         closed: bool = False) -> List[Vector]:
    """
    Smooth a 3‑D polyline using Taubin's λ/μ filter.
    Endpoints are kept fixed for open curves.
    Returns a new list of 3‑tuples.
    """
    # ---- validation ---------------------------------------------------------
    pts = list(points)
    if not pts:
        raise ValueError("points sequence is empty")
    if any(len(p) != 3 for p in pts):
        raise ValueError("each point must be a 3‑tuple")
    if len(pts) < 2:
        raise ValueError("need at least two points")
    if not isinstance(strength, (int, float)) or not 0 < strength <= .5:
        raise ValueError("strength must be a positive number")
    if not isinstance(iterations, int) or not 1<=iterations<=100:
        raise ValueError("iterations must be a positive integer")
    if not isinstance(closed, bool):
        raise ValueError("closed must be a bool")

    # ---- Taubin parameters ---------------------------------------------------
    lam = strength
    mu = -strength/(1-.1*strength)

    n = len(pts)
    for _ in range(iterations):
        # first (λ) pass
        tmp = pts[:]
        for i in range(n):
            if not closed and (i == 0 or i == n - 1):
                continue
            prev = pts[i - 1] if i > 0 else pts[-1]
            nxt = pts[i + 1] if i < n - 1 else pts[0]
            avg = _avg(prev, nxt)
            diff = _sub(avg, pts[i])
            tmp[i] = _add(pts[i], _mul(diff, lam))

        # second (μ) pass
        new_pts = tmp[:]
        for i in range(n):
            if not closed and (i == 0 or i == n - 1):
                continue
            prev = tmp[i - 1] if i > 0 else tmp[-1]
            nxt = tmp[i + 1] if i < n - 1 else tmp[0]
            avg = _avg(prev, nxt)
            diff = _sub(avg, tmp[i])
            new_pts[i] = _add(tmp[i], _mul(diff, mu))

        pts = new_pts

    return pts
