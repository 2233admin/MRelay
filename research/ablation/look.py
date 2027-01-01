# SPDX-License-Identifier: GPL-3.0-only
"""Does a head look like the drawing, as a viewer would see it? Against the drawn lines and the answer mesh, not
against the gates of the tool. Three things: the drawn lines are there; eyes, nose, mouth and chin stand where they
are drawn, as large as they are drawn; the skin between them is as soft as that of the answer."""

from __future__ import annotations

import cases
import numpy as np
import shape
from mrelay.vision import raster

NEAR = 0.005  # of the diagonal: a drawn line has an edge of the model this near, or it is missed
GRID = 120  # pixels to the distance from eye to chin
PLACES = {  # half width, from, to round the mark, in distances from eye to chin
    "eyes": (0.34, -0.2, 0.2),
    "nose": (0.2, -0.14, 0.24),
    "mouth": (0.3, -0.13, 0.11),
}
STEPS = np.arange(-8, 9) * 0.03
SIZES = np.array([0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6])


def _wider(mask, r):
    """True within r pixels, by a square."""
    total = np.pad(mask, r + 1).astype(np.int32).cumsum(0).cumsum(1)
    n, (high, wide) = 2 * r + 1, mask.shape
    return (total[n:, n:] - total[:-n, n:] - total[n:, :-n] + total[:-n, :-n])[:high, :wide] > 0


def _blurred(plane, r):
    """Mean over a square, three times: close to a bell."""
    for _ in range(3):
        total = np.pad(np.pad(plane, r, mode="edge").cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        n = 2 * r + 1
        plane = (total[n:, n:] - total[:-n, n:] - total[n:, :-n] + total[:-n, :-n]) / n**2
    return plane


def lines_met(made, answer, marks):
    """{view: share of the drawn lines that have an edge of the model beside them}; front, side and three-quarter."""
    points, faces = answer
    frame, long = cases.framed(points), shape.diagonal(points)
    reach, parts = round(NEAR * long * frame[1]), cases.pieces(points, faces, marks)
    plain, out = np.full(len(made[1]), "face", object), {}
    for name in ("front", "left", "front45"):
        drawn = cases.drawn(points, faces, parts, marks, cases.VIEWS[name], frame)[2]
        own = cases.drawn(*made, plain, marks, cases.VIEWS[name], frame)[2]
        out[name] = float((_wider(own, reach) & drawn).sum() / max(drawn.sum(), 1))
    return out


def _front(points, faces, marks):
    """(normals, depth, where something is) from the front, in a window round the face; flat faces made soft."""
    unit, size = marks["eye"][2] - marks["chin"], int(2.6 * GRID)
    k = GRID / unit
    p = points[shape.flat(faces)[0]]
    flat = np.stack([p[..., 0] * k + size / 2, size / 2 - (p[..., 2] - _level(marks)) * k, p[..., 1]], -1)
    top, deep = raster.frontmost(flat, size, size)
    there, turn = top >= 0, shape.normals(p)
    turn = turn * np.where(turn[:, 1:2] > 0, -1, 1)
    normal = np.where(there[..., None], turn[top], 0)
    weight = _blurred(there.astype(float), 2)[..., None] + 1e-9
    normal = np.stack([_blurred(normal[..., i], 2) for i in range(3)], -1) / weight
    return normal, np.where(there, deep, np.nan) / unit, there


def _level(marks):
    return marks["eye"][2] - 0.35 * (marks["eye"][2] - marks["chin"])


def _window(marks, name, side=1):
    """Columns and rows of the grid round a mark."""
    unit, size = marks["eye"][2] - marks["chin"], int(2.6 * GRID)
    wide, low, high = PLACES[name]
    at = marks["eye" if name == "eyes" else name]
    x = size / 2 + side * at[0] / unit * GRID + np.arange(-wide, wide, 1.5 / GRID) * GRID
    y = size / 2 - (at[2] - _level(marks)) / unit * GRID - np.arange(low, high, 1.5 / GRID) * GRID
    return x, y


def places(made, answer, marks):
    """{eyes, nose, mouth: {off: how far it stands from where it is drawn, in distances from eye to chin, size: how
    large against the drawn one, unlike: how much its relief differs there even so}, chin: {off}}."""
    own, its = _front(*made, marks)[0], _front(*answer, marks)[0]
    out, last = {}, len(own) - 1

    def taken(plane, x, y):
        x, y = (np.round(q).astype(int).clip(0, last) for q in (x, y))
        return plane[y[:, None], x]

    for name in PLACES:
        found = []
        for side in (1, -1) if name == "eyes" else (1,):
            x, y = _window(marks, name, side)
            target, best = taken(its, x, y), (np.inf,)
            for k in SIZES:
                far_x, far_y = (q.mean() + (q - q.mean()) * k for q in (x, y))
                for dx in STEPS:
                    for dz in STEPS:
                        there = taken(own, far_x + dx * GRID, far_y - dz * GRID)
                        unlike = np.linalg.norm(there - target, axis=-1).mean()
                        # a place counts as moved only if it fits clearly better there
                        pays = unlike + 0.2 * (np.hypot(dx, dz) + abs(np.log(k)))
                        if pays < best[0]:
                            best = pays, unlike, float(np.hypot(dx, dz)), float(k)
            found.append(best)
        worst = max(found, key=lambda q: (q[2] + abs(np.log(q[3])), q[1]))
        out[name] = {"off": worst[2], "size": worst[3], "unlike": float(np.mean([q[1] for q in found]))}
    unit, chins = marks["eye"][2] - marks["chin"], []
    for points, faces in (made, answer):
        ahead = points[np.unique(shape.flat(faces)[0])]
        ahead = ahead[(np.abs(ahead[:, 0]) < 0.12 * unit) & (ahead[:, 1] < marks["eye"][1] + 0.35 * unit)]
        # the lowest place in front is the chin only if nothing hangs below it: a neck lies further back
        chins.append(ahead[:, 2].min() if len(ahead) else np.inf)
    out["chin"] = {"off": float(min(abs(chins[0] - chins[1]) / unit, 9))}
    return out


def hollows(made, answer, marks):
    """How much deeper than the answer the skin sinks between brow, nose, mouth and jaw: the ninety-fifth part of a
    hundred, in distances from eye to chin. Only folds and hollows speak, not where the face stands as a whole."""
    planes = []
    for head in (made, answer):
        _, deep, there = _front(*head, marks)
        filled = np.where(there, deep, 0)
        wide = GRID // 7
        mean = _blurred(filled, wide) / (_blurred(there.astype(float), wide) + 1e-9)
        planes.append((_blurred(np.where(there, filled - mean, 0), 2), _blurred(there.astype(float), wide) > 0.98))
    skin = planes[0][1] & planes[1][1]
    for name in PLACES:
        for side in (1, -1):
            x, y = _window(marks, name, side)
            skin[int(y.min()) : int(y.max()) + 1, int(x.min()) : int(x.max()) + 1] = False
    more = np.maximum(planes[0][0] - planes[1][0], 0)[skin]
    return float(np.percentile(more, 95)) if len(more) else 0.0


def seen(made, answer, marks):
    """All three, flat: {name: number}. `made`, `answer`: (points, faces)."""
    met, at = lines_met(made, answer, marks), places(made, answer, marks)
    out = {"lines": min(met.values()), "chin_off": at.pop("chin")["off"]}
    for name, q in at.items():
        out |= {f"{name}_off": q["off"], f"{name}_size": abs(float(np.log(q["size"]))), f"{name}_unlike": q["unlike"]}
    return out | {"hollows": hollows(made, answer, marks)}
