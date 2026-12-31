# SPDX-License-Identifier: GPL-3.0-only
"""What is worn on the head, as meshes from a few drawn lines: a frilled band, a bow, a fin or animal ear, a braid laid on
the hair. Every shape gives (points, quads, which of its colours each quad has). No bpy here."""

from __future__ import annotations

import numpy as np

from .groom import braid
from .groom.picked import along, ease, run, spline


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def paired(flat, side, many=60):
    """A line in space from the same line seen from in front or behind, [(across, up)], and from the side, [(back, up)]:
    both begin and end at the same places. The height is taken from the first."""
    t = np.linspace(0, 1, many)
    a, b = (spline(q, run(q), t * run(q)[-1]) for q in (np.asarray(flat, float), np.asarray(side, float)))
    return np.stack([a[:, 0], b[:, 0], a[:, 1]], 1)


def grid(p, colour=0, closed=False):
    """A sheet of points [rows][columns] as quads. `closed`: the last column goes on to the first."""
    r, c = p.shape[:2]
    at = np.arange(r * c).reshape(r, c)
    if closed:
        at = np.concatenate([at, at[:, :1]], 1)
    q = np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]], -1).reshape(-1, 4)
    colour = np.broadcast_to(colour, (r - 1, at.shape[1] - 1)).reshape(-1)
    return p.reshape(-1, 3), q, colour


def joined(parts):
    points, faces, colours, n = [], [], [], 0
    for p, q, c in parts:
        points.append(p)
        faces.append(q + n)
        colours.append(c)
        n += len(p)
    return np.concatenate(points), np.concatenate(faces), np.concatenate(colours)


def mirrored(made):
    """The shape and its mirror image."""
    p, q, c = made
    return joined([made, (p * [-1, 1, 1], q[:, ::-1], c)])


def _thick(sheet, normal, thick):
    """The two sides of a sheet as one closed sleeve, thin at the edges."""
    c = sheet.shape[1]
    v = np.linspace(0, 1, c)
    half = (thick / 2 * np.sqrt(np.clip(4 * v * (1 - v), 0, 1)) + 0.08 * thick)[None, :, None] * normal
    return np.concatenate([sheet + half, (sheet - half)[:, ::-1]], 1)


def frill(line, away, band, high, puffs, thick=0.006, fold=0.5):
    """A band on the hair along `line` with a gathered frill that stands off it: `band` is how broad the band is, `high`
    how far the frill stands out, `puffs` how many swellings it has between its gathers."""
    long = run(line)
    t = np.linspace(0, 1, 16 * puffs + 1)
    c, out = along(line, long, t * long[-1]), unit(along(np.asarray(away, float), long, t * long[-1]))
    way = unit(np.gradient(c, axis=0))
    out = unit(out - (out * way).sum(1)[:, None] * way)
    side = np.cross(way, out)
    v = np.linspace(-0.5, 0.5, 5)
    flat = c[:, None] + band * v[None, :, None] * side[:, None]
    belt = grid(_thick(flat, out[:, None], thick * 1.6), 1, True)
    step = long[-1] / puffs  # how long one puff is
    a = 2 * np.pi * puffs * t
    slim = ease(np.minimum(t, 1 - t) / 0.06)  # it runs out at the ends of the band
    rows = []
    for w in np.linspace(0, 1, 8):
        up = high * (0.45 + 0.55 * slim) * w * (0.86 + 0.14 * np.cos(a) ** 2 * np.sign(np.cos(a / 2) ** 2))
        wave = fold * step * 0.55 * w**0.7 * np.sin(a)
        over = (
            fold * step * 0.32 * w * np.sin(2 * a)
        )  # the folds lie over their neighbours, as gathered cloth does
        lean = 0.12 * high * np.sin(np.pi * w)
        rows.append(c + up[:, None] * out + (wave + lean)[:, None] * side + over[:, None] * way)
    sheet = np.stack(rows, 1)
    n = unit(np.cross(np.gradient(sheet, axis=0), np.gradient(sheet, axis=1)))
    ruffle = grid(np.concatenate([sheet + n * thick / 2, (sheet - n * thick / 2)[:, ::-1]], 1), 0, True)
    return joined([ruffle, belt])


def bow(centre, right, up, wide, high, tails=0.0, spread=0.35, knot=0.17):
    """A tied bow with its knot at `centre`, `right` and `up` the way it is turned; `tails`: how long they hang."""
    right, up = unit(np.asarray(right, float)), np.asarray(up, float)
    up = unit(up - (up @ right) * right)
    out = np.cross(right, up)
    parts = []
    u, a = np.linspace(0, 1, 15)[:, None], np.linspace(0, 2 * np.pi, 25)[:-1][None]
    for sign in (1, -1):
        tall = high / 2 * (0.2 + 0.8 * ease(u / 0.8)) * (1 - 0.1 * u**6)
        deep = 0.5 * high * (0.16 + 0.55 * np.sin(np.pi * np.clip(u, 0, 0.94) ** 0.8))
        crease = 1 - 0.28 * np.exp(-((u / 0.45) ** 2)) * np.cos(3 * a) ** 2  # gathered at the knot
        x = wide / 2 * (0.06 + 0.94 * u) * (1 + 0.05 * np.sin(a) ** 2 * u)
        y = tall * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.8 * crease + 0.1 * high * u**2
        z = deep * np.cos(a) * crease
        p = centre + sign * x[..., None] * right + y[..., None] * up + z[..., None] * out
        q, f, _ = grid(p, 0, True)
        end = [np.arange(24 * k, 24 * (k + 1)) for k in (0, 14)]
        caps = np.array([[e[i], e[i + 1], e[22 - i], e[23 - i]] for e in end for i in range(11)])
        f = np.concatenate([f, caps[:, ::-1] if sign > 0 else caps])
        parts.append((q, f if sign > 0 else f[:, ::-1], np.zeros(len(f), int)))
        if tails:
            s = np.linspace(0, 1, 11)
            way = unit(-up + sign * spread * right)
            across = unit(right - (right @ way) * way)
            half = high * (0.12 + 0.24 * s)
            mid = (
                centre
                - 0.1 * high * out
                + tails * (s[:, None] * way)
                + 0.07 * tails * np.sin(3 * s)[:, None] * out
            )
            v = np.linspace(-1, 1, 5)
            sheet = mid[:, None] + (half[:, None] * v)[..., None] * across
            sheet = sheet + (0.45 * high * (s**8)[:, None] * -sign * v)[..., None] * way  # cut slanting
            parts.append(grid(_thick(sheet, out, 0.06 * high), 0, True))
    b = np.linspace(0, np.pi, 9)[:, None]
    size = knot * wide * np.array([0.5, 0.75, 0.55])
    ball = [
        np.sign(q) * np.abs(q) ** 0.75
        for q in (np.sin(b) * np.cos(a), np.cos(b) * np.ones_like(a), np.sin(b) * np.sin(a))
    ]
    p = (
        centre
        + 0.12 * high * out
        + sum(s * q[..., None] * d for s, q, d in zip(size, ball, (right, up, out), strict=True))
    )
    parts.append(grid(p, 0, True))
    return joined(parts)


def fin(top, low, thick, split=0.6, scallops=7, deep=0.05):
    """A fin or an ear between its two edges, both from the root to the tip, in space. Below the share `split` it has the
    second colour, with a scalloped edge like a flipper or down."""
    n = 41
    t = np.linspace(0, 1, n)
    a, b = (spline(q, run(q), t * run(q)[-1]) for q in (np.asarray(top, float), np.asarray(low, float)))
    v = np.linspace(0, 1, 11)
    edge = 1 + deep * (np.abs(np.sin(np.pi * scallops * t)) - 0.6) * np.minimum(6 * t, 1) * np.minimum(
        6 * (1 - t), 1
    )
    sheet = a[:, None] + (b - a)[:, None] * (v[None] ** 0.95 * edge[:, None])[..., None]
    normal = unit(np.cross(np.gradient(sheet, axis=0), np.gradient(sheet, axis=1)) + 1e-12)
    normal[-3:] = normal[-4]
    sheet = sheet + normal * (thick * np.sin(np.pi * v)[None] * (1 - t[:, None]))[..., None]  # it is hollow
    size = thick * (1 - 0.75 * t)[:, None, None]
    body = _thick(sheet, normal, 1.0)
    middle = np.concatenate([sheet, sheet[:, ::-1]], 1)
    body = middle + (body - middle) * size
    low_part = np.r_[(v[:-1] + v[1:]) / 2 > split, True, ((v[:-1] + v[1:]) / 2 > split)[::-1], False]
    return grid(body, np.broadcast_to(low_part.astype(int), (n - 1, 22)), True)


def plait(line, away, half, kind="三股", turns=0.0, rows=12):
    """A braid along `line`, every strand a round rope."""
    parts, a = [], np.linspace(0, 2 * np.pi, rows + 1)[:-1]
    for c, wide in braid.weave(line, half, away, kind, 0, turns):
        c = spline(c, run(c), np.linspace(0, run(c)[-1], 5 * len(c)))
        way = unit(np.gradient(c, axis=0))
        out = unit(along(np.asarray(away, float), np.linspace(0, 1, len(away)), np.linspace(0, 1, len(c))))
        out = unit(out - (out * way).sum(1)[:, None] * way)
        side = np.cross(way, out)
        s = np.linspace(0, 1, len(c))
        size = wide * (0.3 + 0.7 * ease(np.minimum(s, 1 - s) / 0.05))
        ring = np.cos(a)[None, :, None] * side[:, None] + 0.72 * np.sin(a)[None, :, None] * out[:, None]
        parts.append(grid(c[:, None] + size[:, None, None] * ring, 0, True))
    return joined(parts)
