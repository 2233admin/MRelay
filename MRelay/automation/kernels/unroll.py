# SPDX-License-Identifier: GPL-3.0-only
import math
from typing import Iterable, List, Tuple

Number = float

def _is_number(x) -> bool:
    return isinstance(x, (int, float))

def _validate_points(points: Iterable) -> List[Tuple[Number, Number, Number]]:
    pts = list(points)
    if len(pts) < 2:
        raise ValueError("At least two points required")
    for i, p in enumerate(pts):
        if not (isinstance(p, tuple) and len(p) == 3):
            raise ValueError(f"Point {i} is not a 3‑tuple")
        if not all(_is_number(coord) for coord in p):
            raise ValueError(f"Point {i} contains non‑numeric coordinates")
    return pts

def _dist(a: Tuple[Number, Number, Number], b: Tuple[Number, Number, Number]) -> Number:
    return math.sqrt((b[0]-a[0])**2 + (b[1]-a[1])**2 + (b[2]-a[2])**2)

def unroll(points: Iterable) -> List[Number]:
    """Return normalized cumulative arc lengths for an ordered 3D centerline."""
    pts = _validate_points(points)
    cum_lengths = [0.0]
    total = 0.0
    for i in range(1, len(pts)):
        seg = _dist(pts[i-1], pts[i])
        total += seg
        cum_lengths.append(total)
    if total == 0.0:
        raise ValueError("Total length of polyline is zero")
    return [c/total for c in cum_lengths]
