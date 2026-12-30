# SPDX-License-Identifier: GPL-3.0-only
"""The camera a picture was taken or drawn with, from edges in it that are parallel in the world.

Lines along one axis of a building meet in one point of the picture. Two or three such points give the turn
and the focal length; one edge of known length gives the distance. Pixels count from the top left corner; the
camera looks down its own -Z with +Y up, as Blender's does. Only numpy, so it can be tested without Blender.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

AXES = {"x": 0, "y": 1, "z": 2}


def _turn(way):
    """Rotation matrix of a rotation vector."""
    angle = float(np.linalg.norm(way))
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = np.asarray(way) / angle
    cross = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * cross @ cross


@dataclass
class View:
    """turn: camera to world, columns are the axes of the camera; focal: pixels."""

    turn: np.ndarray
    place: np.ndarray
    focal: float
    size: tuple[int, int]

    def rays(self, pixels):
        """World directions through these pixels, not normalised."""
        p = np.atleast_2d(np.asarray(pixels, float))
        w, h = self.size
        own = np.stack(((p[:, 0] - w / 2) / self.focal, (h / 2 - p[:, 1]) / self.focal, -np.ones(len(p))), 1)
        return own @ self.turn.T

    def project(self, points):
        own = (np.atleast_2d(np.asarray(points, float)) - self.place) @ self.turn
        w, h = self.size
        away = -own[:, 2]
        return np.stack((w / 2 + self.focal * own[:, 0] / away, h / 2 - self.focal * own[:, 1] / away), 1)

    def on_plane(self, pixels, normal=(0, 0, 1), offset=0.0):
        """Where the pixels meet the plane normal·p = offset; nan where they never do."""
        rays, normal = self.rays(pixels), np.asarray(normal, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            far = (offset - self.place @ normal) / (rays @ normal)
        far = np.where(far > 0, far, np.nan)
        return self.place + rays * far[:, None]


def _misses(turn, focal, size, lines):
    """How many pixels each end of each edge lies off the line from its middle to the vanishing point."""
    out = []
    for axis, edges in lines.items():
        x, y, z = turn.T[:, AXES[axis]]  # the axis as the camera sees it
        gone = np.array((focal * x - size[0] / 2 * z, -focal * y - size[1] / 2 * z, -z))
        for edge in edges:
            a, b = np.array(edge[:2], float), np.array(edge[2:], float)
            middle = (a + b) / 2
            line = np.cross((*middle, 1.0), gone)
            out.append((line @ (*a, 1.0)) / max(np.hypot(*line[:2]), 1e-12))
    return np.array(out)


def _backwards(turn, focal, size, lines, but):
    """The share of edges drawn against the way their axis runs in the picture; `but` is not looked at."""
    out = []
    for axis, edges in lines.items():
        x, y, z = turn.T[:, AXES[axis]]
        for edge in edges if axis != but else ():
            a, b = np.array(edge[:2], float), np.array(edge[2:], float)
            off = (a + b) / 2 - np.array(size) / 2
            out.append((b - a) @ (focal * x + off[0] * z, -focal * y + off[1] * z) < 0)
    return float(np.mean(out)) if out else 0.0


def _fit(miss, start, steps=60):
    """Levenberg and Marquardt with differences for slopes."""
    at, damp = np.array(start, float), 1e-2
    now = miss(at)
    for _ in range(steps):
        slope = np.stack([(miss(at + d) - now) / 1e-6 for d in np.eye(len(at)) * 1e-6], 1)
        square = slope.T @ slope
        step = np.linalg.solve(square + damp * np.diag(np.diag(square) + 1e-9), -slope.T @ now)
        new = miss(at + step)
        if new @ new < now @ now:
            done = now @ now - new @ new < 1e-12
            at, now, damp = at + step, new, damp / 5
            if done:
                break
        else:
            damp *= 5
            if damp > 1e12:
                break
    return at, now


def solve(size, lines, measure, axis, length, origin=(0.0, 0.0, 0.0)):
    """lines: {"x": [(x1, y1, x2, y2), …], …}, edges by the axis they run along, for two axes or more.

    measure: an edge (x1, y1, x2, y2) that starts at `origin` and runs `length` along +axis, or against it
    for "-x". The camera is taken to be upright. Returns the view and the misses in
    pixels, one for each end of an edge and the last for the far end of the measured edge.
    Half a turn about the vertical leaves every line where it is, so draw the edges from - to +: that tells
    the front from the back.
    """
    lines = {k: [tuple(map(float, e)) for e in v] for k, v in lines.items() if len(v)}
    if any(math.dist(e[:2], e[2:]) < 1.0 for v in (*lines.values(), [measure]) for e in v):
        raise ValueError("有一条边的两头几乎重合，看不出方向")
    if sum(len(v) >= 2 for v in lines.values()) < 2:
        raise ValueError("至少要两个方向，每个方向两条以上的边")
    if length <= 0:
        raise ValueError("已知长度要大于 0")
    side = max(size)
    way = np.zeros(3)
    way[AXES[axis[-1]]] = -1.0 if axis.startswith("-") else 1.0
    best = None
    level = _turn((math.pi / 2, 0, 0))
    for spin in np.arange(0, 2 * math.pi, math.pi / 8):
        for pitch in (0.1, 0.5):
            base = _turn((0, 0, spin)) @ _turn((-pitch, 0, 0)) @ level

            def miss(v, base=base):
                return _misses(_turn(v[:3]) @ base, side * math.exp(min(max(v[3], -4.0), 4.0)), size, lines)

            found, left = _fit(miss, (0, 0, 0, 0.3))
            turn, focal = _turn(found[:3]) @ base, side * math.exp(min(max(found[3], -4.0), 4.0))
            if turn[2, 1] <= 0 or not 0.2 < focal / side < 20:  # upside down, or no lens
                continue
            view = _placed(View(turn, np.zeros(3), focal, tuple(size)), measure, way, length, origin)
            if view is None:
                continue
            ends = view.project([origin, np.asarray(origin) + way * length]) - np.reshape(measure, (2, 2))
            score = float(left @ left + (ends**2).sum())
            score += _backwards(turn, focal, size, lines, axis[-1])  # only decides between equals
            if best is None or score < best[0]:
                best = score, view, np.append(left, np.hypot(*ends.T).max())
    if best is None:
        raise ValueError("这些边对不出相机，检查每条边归的方向和已知长度的两端")
    return best[1], best[2]


def _placed(view, measure, way, length, origin):
    """The view moved back along the ray of `origin` until the measured edge has its length."""
    start, end = view.rays(np.reshape(measure, (2, 2)))
    # origin - d * start + length * way is on the ray of the other end: least squares for d and that ray.
    a = np.stack((start, -end), 1)
    (near, far), *_ = np.linalg.lstsq(a, -length * way, rcond=None)
    if near <= 0 or far <= 0:
        return None
    view.place = np.asarray(origin, float) - near * start
    return view
