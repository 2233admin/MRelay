# SPDX-License-Identifier: GPL-3.0-only
"""Move a quad cage by numbers so that its smooth surface, not the cage, lands where it should. No bpy.

Places are named on the base as shipped (`rest`), so the same numbers fit every proportion made from it.
"""

from __future__ import annotations

import numpy as np

ROUNDS = 80


class Surface:
    """A closed quad mesh and the smooth surface it stands for."""

    def __init__(self, faces, count):
        self.faces = np.asarray(faces)
        if self.faces.ndim != 2 or self.faces.shape[1] != 4:
            raise ValueError("只能修全四边面的网格")
        self.count = count
        self.edges = np.unique(
            np.sort(np.stack([self.faces, np.roll(self.faces, -1, 1)], 2).reshape(-1, 2), axis=1), axis=0
        )
        self.valence = np.bincount(self.faces.ravel(), minlength=count)
        if (np.bincount(self.edges.ravel(), minlength=count) != self.valence).any():
            raise ValueError("只能修封闭的网格")

    def _around(self, p):
        """Sum over the neighbours, and over the points across each face."""
        beside, across = np.zeros_like(p), np.zeros_like(p)
        a, b = self.edges.T
        np.add.at(beside, a, p[b])
        np.add.at(beside, b, p[a])
        for k in range(4):
            np.add.at(across, self.faces[:, k], p[self.faces[:, (k + 2) % 4]])
        return beside, across

    def limit(self, p):
        beside, across = self._around(p)
        k = self.valence[:, None]
        return (k * k * p + 4 * beside + across) / (k * (k + 5))

    def reach(self, p, goal):
        """The cage whose smooth surface passes through `goal`, starting from `p`."""
        for _ in range(ROUNDS):
            p = p + (goal - self.limit(p))
        return p

    def normals(self, q):
        c = q[self.faces]
        flat = np.cross(c[:, 2] - c[:, 0], c[:, 3] - c[:, 1])
        out = np.zeros_like(q)
        for k in range(4):
            np.add.at(out, self.faces[:, k], flat)
        return out / np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None]

    def grain(self, q):
        """Mean edge length at every point: how large the figure is there."""
        long = np.linalg.norm(q[self.edges[:, 0]] - q[self.edges[:, 1]], axis=1)
        total = np.bincount(self.edges.ravel(), np.repeat(long, 2), self.count)
        return total / self.valence


def near(q, one, two, reach):
    """1 on the stretch from `one` to `two`, fading over `reach`. Left and right alike."""
    p = np.abs(q) * [1, 0, 0] + q * [0, 1, 1]
    one, two = np.asarray(one, float), np.asarray(two, float)
    way = two - one
    t = np.clip((p - one) @ way / max(way @ way, 1e-12), 0, 1)
    return np.exp(-(((p - one - t[:, None] * way) ** 2).sum(1)) / reach**2)


def ease(v, low, high):
    t = np.clip((v - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def parse(rows):
    """Check the numbers: [{"what", "from", "to"?, "reach", "lift"? , "move"?}]."""
    if not isinstance(rows, list) or not 1 <= len(rows) <= 200:
        raise ValueError("要 1 到 200 条")
    out = []
    for row in rows:
        try:
            one = [float(x) for x in row["from"]]
            two = [float(x) for x in row.get("to", one)]
            reach, lift = float(row["reach"]), float(row.get("lift", 0))
            move = [float(x) for x in row.get("move", (0, 0, 0))]
            if not (
                len(one) == len(two) == len(move) == 3
                and 0.01 <= reach <= 2
                and abs(lift) <= 0.3
                and max(map(abs, move)) <= 0.5
            ):
                raise ValueError
        except (KeyError, TypeError, ValueError, AttributeError):
            raise ValueError(
                f'每条是 {{"what", "from": [x,y,z], "to": [x,y,z], "reach": 半径, "lift": 往外推, "move": [x,y,z]}}，'
                f"坐标用出厂素体（6.84 高，朝 -y）：{row}"
            ) from None
        out.append((one, two, reach, lift, move))
    return out


def lifts(surface, p, rest, rows):
    """`rest`: the cage as shipped, point for point. Returns the new cage and the longest move."""
    home, now = surface.limit(rest), surface.limit(p)
    size = np.clip(surface.grain(now) / np.maximum(surface.grain(home), 1e-9), 0.3, 3)[:, None]
    side = np.sign(home[:, :1])
    push, shift = np.zeros(len(p)), np.zeros_like(p)
    for one, two, reach, lift, move in rows:
        w = near(home, one, two, reach)
        push += lift * w
        shift += w[:, None] * move
    shift[:, :1] *= side
    step = (push[:, None] * surface.normals(now) + shift) * size
    step[np.abs(home[:, 0]) < 1e-6, 0] = 0
    return surface.reach(p, now + step), float(np.linalg.norm(step, axis=1).max())
