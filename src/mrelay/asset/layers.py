# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""A finished mesh taken apart by size, and a line of edits on top of it that can be changed anywhere. No bpy here.

Every second line of the mesh is left out, three times over: what stays are the big planes, and between them come
the middle ones and the fine ones. Where the lines that stay meet are the handles of that layer. An edit names a
layer, some of its handles and how far they go; the handles it does not name stay, and everything between them,
fine lines and painted vertices too, follows smoothly. So the big shape is put right without building the small
one again, and an edit in the middle can be altered or dropped while those after it are done again."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from . import wires

DEPTH = 3  # how often half of the lines are taken out
MOST = 900  # handles of one layer; more than that and the nearest ones become one
NEAR = (
    0.012  # of the size of the piece: two corners this close, as on the two sides of a sheet, are one handle
)


def levels(faces):
    """For every line of the mesh the layer it first appears in, 0 the biggest: [(points in order, closed, layer)]."""
    runs = wires.lines(faces)
    of = {}
    for n, (run, closed) in enumerate(runs):
        for a, b in zip(run, run[1:] + run[:1] if closed else run[1:], strict=False):
            of[(a, b) if a < b else (b, a)] = n
    beside, uses = defaultdict(set), defaultdict(int)
    for face in faces:
        mine = [of[min(a, b), max(a, b)] for a, b in zip(face, (*face[1:], face[0]), strict=True)]
        for a, b in zip(face, (*face[1:], face[0]), strict=True):
            uses[min(a, b), max(a, b)] += 1
        if len(mine) == 4:
            for a, b in ((mine[0], mine[2]), (mine[1], mine[3])):
                beside[a].add(b)
                beside[b].add(a)
    stays = {of[e] for e, n in uses.items() if n != 2}
    layer = [0] * len(runs)
    order = sorted(range(len(runs)), key=lambda n: -len(runs[n][0]))
    for depth in range(DEPTH, 0, -1):
        gone, seen = set(), set()
        for first in order:
            if first in seen:
                continue
            seen.add(first)
            line = [first]
            for n in line:  # grows while it is walked, so that neighbours are taken in turn
                near = beside[n]
                if not layer[n] and n not in stays and n not in near and len(near) < 60 and not near & gone:
                    gone.add(n)
                new = sorted(near - seen)
                seen.update(new)
                line += new
        for n in gone:
            layer[n], near = depth, beside[n]
            for m in near:
                beside[m].discard(n)
            if len(near) < 12:
                for m in near:
                    beside[m] |= near - {m}
            beside[n] = set()
    return [(run, closed, layer[n]) for n, (run, closed) in enumerate(runs)]


def handles(points, faces, lines=None):
    """The handles of every layer: [[[points of the mesh that are this handle]]], coarse to fine."""
    points, lines = np.asarray(points, float), lines or levels(faces)
    size = np.ptp(points, axis=0).max()
    out = []
    for depth in range(DEPTH + 1):
        ways = defaultdict(set)
        for run, closed, layer in lines:
            if layer <= depth:
                for a, b in zip(run, run[1:] + run[:1] if closed else run[1:], strict=False):
                    ways[a].add(b)
                    ways[b].add(a)
        corners = sorted(n for n, to in ways.items() if len(to) != 2)
        if len(corners) < 4:
            corners = sorted({int(f(points[:, k])) for k in range(3) for f in (np.argmin, np.argmax)})
        near = NEAR * size
        while True:
            groups = _groups(points, corners, near)
            if len(groups) <= MOST:
                break
            near *= 1.3
        out.append(groups)
    return out


def _groups(points, corners, near):
    left, out = np.array(corners), []
    while len(left):
        close = np.linalg.norm(points[left] - points[left[0]], axis=1) <= near
        out.append([int(n) for n in left[close]])
        left = left[~close]
    return sorted(out, key=lambda g: tuple(-points[g].mean(0)[[2]]))


def middles(points, groups):
    points = np.asarray(points, float)
    return np.array([points[g].mean(0) for g in groups])


def warp(points, at, by):
    """Moves `at` by `by`, and all points with them as smoothly as that lets them."""
    points, at, by = (np.asarray(q, float) for q in (points, at, by))
    if not np.abs(by).max(initial=0):
        return points.copy()
    if len(at) == 1:
        return points + by[0]
    mid, size = at.mean(0), max(np.ptp(at, axis=0).max(), 1e-9)
    at, here, n = (at - mid) / size, (points - mid) / size, len(at)

    def far(a):
        return np.linalg.norm(a[:, None] - at[None], axis=2)

    full = np.zeros((n + 4, n + 4))
    full[:n, :n] = far(at)
    full[:n, n], full[:n, n + 1 :] = 1, at
    full[n:, :n] = full[:n, n:].T
    found = np.linalg.lstsq(full, np.vstack([by, np.zeros((4, 3))]), rcond=1e-10)[0]
    out = points.copy()
    for a in range(0, len(here), 4096):  # a dense table of everything at once would fill the memory
        part = here[a : a + 4096]
        out[a : a + 4096] += far(part) @ found[:n] + found[n] + part @ found[n + 1 :]
    return out


def seen_from(turn):
    """What right, up and nearer are in the world for someone at `turn` degrees; 0 is the front, 90 her left side."""
    a = np.radians(float(turn))
    return np.array([[np.cos(a), np.sin(a), 0], [0, 0, 1], [np.sin(a), -np.cos(a), 0]])


def play(points, faces, edits, known=None):
    """The mesh after every edit, the untouched one first. An edit: {"layer", "move": {handle: [x, y, z]}, "why"};
    with "turn" the three numbers are right, up and nearer as seen from there, with "off" it is left out."""
    known = known or handles(points, faces)
    ticks = [np.asarray(points, float)]
    for n, edit in enumerate(edits):
        layer = int(edit["layer"])
        if not 0 <= layer < len(known):
            raise ValueError(f"第 {n + 1} 条写了第 {layer} 层，只有 0 到 {len(known) - 1}")
        groups, by = known[layer], np.zeros((len(known[layer]), 3))
        for name, move in edit["move"].items():
            if not 0 <= int(name) < len(groups):
                raise ValueError(
                    f"第 {n + 1} 条的抓手 {name} 不在第 {layer} 层，那层是 0 到 {len(groups) - 1}"
                )
            by[int(name)] = np.asarray(move, float) @ seen_from(edit["turn"]) if "turn" in edit else move
        ticks.append(ticks[-1] if edit.get("off") else warp(ticks[-1], middles(ticks[-1], groups), by))
    return ticks


def harm(before, after, faces):
    """What an edit did to the mesh itself: how far it went, faces folded over, edges pulled or squeezed hard."""
    before, after = np.asarray(before, float), np.asarray(after, float)
    edges = np.array(
        sorted({(min(a, b), max(a, b)) for f in faces for a, b in zip(f, (*f[1:], f[0]), strict=True)})
    )
    long = [np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1) for p in (before, after)]
    ratio = long[1] / np.maximum(long[0], 1e-12)
    three = np.array([f[:3] for f in faces])
    out = [
        np.cross(p[three[:, 1]] - p[three[:, 0]], p[three[:, 2]] - p[three[:, 0]]) for p in (before, after)
    ]
    return {
        "farthest": float(np.linalg.norm(after - before, axis=1).max()),
        "folded": int(((out[0] * out[1]).sum(1) < 0).sum()),
        "pulled": int(((ratio > 1.6) | (ratio < 0.6)).sum()),
    }


def told(points, known, layer, turn=None):
    """The handles of one layer to read, top to bottom: number, then millimetres, in the world or as seen from a side."""
    at = middles(points, known[layer]) * 1000
    at = at if turn is None else at @ seen_from(turn).T
    return [f"{n}: {a:.0f} {b:.0f} {c:.0f}" for n, (a, b, c) in enumerate(at)]
