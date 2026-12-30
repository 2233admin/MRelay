# SPDX-License-Identifier: GPL-3.0-only
"""The lines a pen would draw to write a text: the middle lines of the letters of a font, any language.

A letter is drawn as a picture, thinned until its lines are one dot wide (Zhang and Suen 1984), and followed
from end to end; where lines cross the pen goes straight on. The order is by place, not that taught at school.
"""

import itertools
import math

import bpy
import numpy as np

DOTS = 96  # dots to the height of a letter
AROUND = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))


def _picture(letter, font):
    curve = bpy.data.curves.new("字", "FONT")
    curve.body, curve.size = letter, 1.0
    if font:
        curve.font = font
    obj = bpy.data.objects.new("字", curve)
    try:
        mesh = obj.to_mesh()
        mesh.calc_loop_triangles()
        points = np.array([v.co[:2] for v in mesh.vertices]).reshape(-1, 2)
        tris = [tuple(t.vertices) for t in mesh.loop_triangles]
        obj.to_mesh_clear()
    finally:
        bpy.data.objects.remove(obj)
        bpy.data.curves.remove(curve)
    if not tris:
        return None, None
    low = points.min(axis=0) - 3 / DOTS
    size = np.ceil((points.max(axis=0) - low) * DOTS).astype(int) + 4
    dots = np.zeros((size[1], size[0]), dtype=bool)
    for tri in tris:
        a, b, c = (points[list(tri)] - low) * DOTS
        x0, y0 = np.floor(np.minimum(np.minimum(a, b), c)).astype(int)
        x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int) + 1
        y, x = np.mgrid[y0:y1, x0:x1]
        side = [(q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0]) for p, q in ((a, b), (b, c), (c, a))]
        inside = np.minimum.reduce(side) >= 0
        dots[y0:y1, x0:x1] |= inside | (np.maximum.reduce(side) <= 0)
    return dots, low


def _thin(dots):
    dots = np.pad(dots, 1)
    while True:
        before = dots.sum()
        for first in (True, False):
            ring = [np.roll(dots, (-dy, -dx), (0, 1)) for dy, dx in AROUND]
            count = sum(r.astype(int) for r in ring)
            turns = sum((~ring[k] & ring[(k + 1) % 8]).astype(int) for k in range(8))
            n, e, s, w = ring[0], ring[2], ring[4], ring[6]
            keep = (n & e & s) | (e & s & w) if first else (n & e & w) | (n & s & w)
            dots = dots & ~((count >= 2) & (count <= 6) & (turns == 1) & ~keep)
        if dots.sum() == before:
            return dots[1:-1, 1:-1]


def _follow(dots):
    """[(line of dots, knot at its start or None, knot at its end or None)]"""
    todo = {tuple(p) for p in np.argwhere(dots)}

    def near(p):
        straight = [(p[0] + y, p[1] + x) for y, x in AROUND[::2] if (p[0] + y, p[1] + x) in todo]
        # Round a corner the dot beside it is the way, not the one across.
        across = [
            (p[0] + y, p[1] + x)
            for y, x in AROUND[1::2]
            if (p[0] + y, p[1] + x) in todo and (p[0] + y, p[1]) not in todo and (p[0], p[1] + x) not in todo
        ]
        return straight + across

    links = {p: near(p) for p in todo}
    knot, knots = {}, 0
    for p in sorted(todo):
        if len(links[p]) > 2 and p not in knot:
            stack = [p]
            knot[p] = knots
            while stack:
                for q in links[stack.pop()]:
                    if len(links[q]) > 2 and q not in knot:
                        knot[q] = knots
                        stack.append(q)
            knots += 1
    lines, used = [], set()

    def walk(p, q):
        line = [p, q]
        while q not in knot and len(links[q]) == 2:
            following = [r for r in links[q] if r != line[-2]]
            if not following or following[0] == line[0]:
                line += following
                break
            q = following[0]
            line.append(q)
        for a, b in itertools.pairwise(line):
            used.update(((a, b), (b, a)))
        lines.append((line, knot.get(line[0]), knot.get(line[-1])))

    ends = [p for p in sorted(todo) if p in knot or len(links[p]) == 1]
    for p in ends + sorted(todo):  # what is left after the ends are rings
        for q in links[p]:
            if (p, q) not in used and not (p in knot and knot.get(q) == knot[p]):
                walk(p, q)
    return lines


def _join(lines, short):
    """Drops spurs, and goes on through each knot as straight as may be."""
    lines = [
        (np.array(line, dtype=float), a, b)
        for line, a, b in lines
        if len(line) > short or ((a is None) == (b is None) and len(line) > 2)
    ]
    while True:
        best = None
        for i, one in enumerate(lines):
            for j in range(i + 1, len(lines)):
                for turn_i in (False, True):
                    for turn_j in (False, True):
                        here, there = one[1 if turn_i else 2], lines[j][2 if turn_j else 1]
                        if here is None or here != there:
                            continue
                        p = one[0][::-1] if turn_i else one[0]
                        q = lines[j][0][::-1] if turn_j else lines[j][0]
                        u, v = p[-1] - p[-min(len(p), 9)], q[min(len(q), 9) - 1] - q[0]
                        straight = u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-9)
                        if straight > 0.6 and (best is None or straight > best[0]):
                            best = straight, i, j, turn_i, turn_j
        if best is None:
            return [line for line, _, _ in lines]
        _, i, j, turn_i, turn_j = best
        p, a, b = lines[i]
        q, c, d = lines[j]
        p, a = (p[::-1], b) if turn_i else (p, a)
        q, d = (q[::-1], c) if turn_j else (q, d)
        lines = [k for n, k in enumerate(lines) if n not in (i, j)] + [(np.concatenate([p, q]), a, d)]


def _even(line):
    """The same line without the steps of the dots."""
    closed = np.linalg.norm(line[0] - line[-1]) < 2
    for _ in range(6):
        inner = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
        line = np.concatenate([line[:1], inner, line[-1:]])
    return np.concatenate([line, line[:1]]) if closed else line


def write(text, font=None):
    """[line of (x, y)], where the height of a letter is about 1; the text starts at 0, 0."""
    out, x = [], 0.0
    for letter in text:
        dots, low = _picture(letter, font) if letter.strip() else (None, None)
        if dots is None:
            x += 0.35
            continue
        thick = 2 * dots.sum() / max(_thin(dots).sum() * 2, 1)
        lines = [_even(k) for k in _join(_follow(_thin(dots)), 1.2 * thick)]
        lines = [(k[:, ::-1] + 0.5) / DOTS + (x, low[1]) for k in lines]
        # As one writes: from the top left, across to the right and down.
        lines = [k if (k[0] - k[-1]) @ (-1, 1) >= -1e-6 else k[::-1] for k in lines]
        lines.sort(key=lambda k: (round(-k[:, 1].max() / 0.12), k[:, 0].min()))
        out += lines
        x += dots.shape[1] / DOTS + 0.08
    return out


def spread(lines, speed, lift):
    """[(x, y, how far up)] for frame after frame: at one pace along a line, and up in the air to the next."""
    out = []
    for line in lines:
        if out:
            start, end = np.array(out[-1][:2]), line[0]
            steps = max(math.ceil(np.linalg.norm(end - start) / (2.5 * speed)), 3)
            for k in range(1, steps):
                share = k / steps
                x, y = start + (end - start) * share
                out.append((x, y, lift * math.sin(math.pi * share)))
        far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        for at in np.linspace(0, far[-1], max(math.ceil(far[-1] / speed), 1) + 1):
            out.append((np.interp(at, far, line[:, 0]), np.interp(at, far, line[:, 1]), 0.0))
    return out
