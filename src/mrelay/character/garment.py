# SPDX-License-Identifier: GPL-3.0-only
"""Clothes as lofted shells: rings along a path, folds in the hem line itself, all quads and closed. No bpy."""

from __future__ import annotations

import numpy as np

from .hair import _unit, close, spline


def loft(points, radii, *, rows=8, sides=24, folds=0, wave=None, start=0.0, end=360.0, hem=None, thickness=0.03,
         edge=0.5, front=(0, -1, 0)):  # fmt: skip
    """A shell around the path. radii are [across, front to back] per point; degrees run from the front (0) to the left.

    folds with wave (one amplitude per point) make the cloth ripple. start/end leave a panel open. hem is
    [[degrees, 0..1], ...]: how far down the path the cloth reaches there.
    Returns verts, quads, creases, the number of outer faces, and (around, down) per vertex.
    """
    path, sizes = np.asarray(points, float), np.asarray(radii, float)
    if path.ndim != 2 or path.shape[1] != 3 or len(path) < 2 or sizes.shape != (len(path), 2):
        raise ValueError("points 至少两个 [x,y,z]，radii 每点一对 [横半径, 前后半径]")
    if (sizes <= 0).any():
        raise ValueError("半径必须大于 0")
    ripple = np.zeros(len(path)) if wave is None else np.asarray(wave, float)
    if ripple.shape != (len(path),):
        raise ValueError("wave 每个点一个幅度")
    whole = end - start >= 360
    if not 0 < end - start <= 360:
        raise ValueError("end 要大于 start，最多一整圈")
    if folds:
        sides = max(4, round(folds * 2 * (end - start) / 360))
    if whole:
        sides += sides % 2
    curve = spline(np.column_stack([path, sizes, ripple]), 97)
    count = sides if whole else sides + 1
    angles = np.radians(np.linspace(start, end, sides + 1)[:count])
    reach = np.ones(count)
    if hem:
        table = sorted((float(a), float(t)) for a, t in hem)
        if not all(0.05 <= t <= 1 for _, t in table):
            raise ValueError("hem 的长度在 0.05 到 1 之间")
        reach = np.interp(np.degrees(angles), *zip(*table, strict=True))
    down = np.linspace(0, 1, rows + 1)
    at = down[:, None] * reach[None] * 96
    low = np.minimum(at.astype(int), 95)
    ring = curve[low] + (curve[low + 1] - curve[low]) * (at - low)[..., None]
    along = _unit(np.gradient(curve[:, :3], axis=0))[low]
    ahead = np.asarray(front, float) * np.ones_like(along)
    ahead = _unit(ahead - (ahead * along).sum(-1, keepdims=True) * along)
    across = np.cross(ahead, along)
    sign = np.where(np.arange(count) % 2, 1.0, -1.0)[None]
    a, b = ring[..., 3] + sign * ring[..., 5], ring[..., 4] + sign * ring[..., 5]
    out = across * (a * np.sin(angles))[..., None] + ahead * (b * np.cos(angles))[..., None]
    outer = ring[..., :3] + out
    normal = (
        across * (np.sin(angles) / ring[..., 3])[..., None]
        + ahead * (np.cos(angles) / ring[..., 4])[..., None]
    )
    inner = outer - _unit(normal) * thickness
    total = outer.shape[0] * count
    faces = []
    for r in range(rows):
        for c in range(sides):
            d = (c + 1) % count
            faces.append((r * count + c, (r + 1) * count + c, (r + 1) * count + d, r * count + d))
    creases = {}
    solid = close(faces, total, creases, edge)
    flow = np.stack(np.broadcast_arrays(np.linspace(0, 1, count)[None], down[:, None]), axis=-1).reshape(
        -1, 2
    )
    verts = np.concatenate([outer.reshape(-1, 3), inner.reshape(-1, 3)])
    return verts, solid, creases, len(faces), np.concatenate([flow, flow])


JOINTS = {
    # name: (parent, head, tail) in the units of the doll base, 6.84 tall. ".L" ones are mirrored.
    "hips": (None, (0, 0, 2.62), (0, 0, 3.0)),
    "spine": ("hips", (0, 0, 3.0), (0, 0, 3.5)),
    "chest": ("spine", (0, 0, 3.5), (0, 0, 4.15)),
    "neck": ("chest", (0, 0.02, 4.15), (0, 0.05, 4.5)),
    "head": ("neck", (0, 0.05, 4.5), (0, 0.05, 6.8)),
    "shoulder.L": ("chest", (0.08, 0, 4.0), (0.42, 0, 4.0)),
    "upper_arm.L": ("shoulder.L", (0.42, 0, 4.0), (1.22, 0, 4.0)),
    "forearm.L": ("upper_arm.L", (1.22, 0, 4.0), (1.82, 0, 4.0)),
    "hand.L": ("forearm.L", (1.82, 0, 4.0), (2.3, 0, 4.0)),
    "thigh.L": ("hips", (0.27, 0, 2.5), (0.29, -0.03, 1.36)),
    "shin.L": ("thigh.L", (0.29, -0.03, 1.36), (0.3, 0.08, 0.32)),
    "foot.L": ("shin.L", (0.3, 0.08, 0.32), (0.32, -0.42, 0.06)),
}


def skeleton(scale: float, joints=None) -> list[tuple[str, str | None, tuple, tuple]]:
    """Both sides of `joints` (or those of the doll base), scaled."""
    out = []
    for name, (parent, head, tail) in (joints or JOINTS).items():
        for side in (1, -1) if name.endswith(".L") else (1,):
            swap = (lambda n: n.replace(".L", ".R")) if side < 0 else (lambda n: n)
            ends = [(p[0] * side * scale, p[1] * scale, p[2] * scale) for p in (head, tail)]
            out.append((swap(name), swap(parent) if parent else None, *ends))
    return out
