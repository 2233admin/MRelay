# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Gathered cloth: a sleeve that swells, is drawn in by a band, and swells again.

What is given is what the drawing shows, the two edges of the tube from its top to its end. Every ring of
the mesh is laid between them, so the edges may turn back under themselves where the cloth droops over its
band. Pleats start at the bands, where there is too much cloth for the round, and die out where it swells."""

from collections import defaultdict

import numpy as np


def rings(faces, points):
    """The rings of an open tube of quads, from its higher end to its lower, each an index list; the same
    place in two rings is the same line along the tube."""
    near, used = defaultdict(set), defaultdict(int)
    for f in faces:
        for a, b in zip(f, [*f[1:], f[0]], strict=True):
            near[a].add(b)
            near[b].add(a)
            used[frozenset((a, b))] += 1
    rim = defaultdict(list)
    for edge, n in used.items():
        if n == 1:
            a, b = edge
            rim[a].append(b)
            rim[b].append(a)
    ends, left = [], set(rim)
    while left:
        loop = [min(left)]
        left.discard(loop[0])
        while ahead := [v for v in rim[loop[-1]] if v in left]:
            loop.append(ahead[0])
            left.discard(ahead[0])
        ends.append(loop)
    if len(ends) != 2:
        raise ValueError(f"an open tube has two ends, this has {len(ends)}")
    out = [max(ends, key=lambda e: np.asarray(points)[e][:, 2].mean())]
    seen = set(out[0])
    while True:
        ahead = [[v for v in near[a] if v not in seen] for a in out[-1]]
        if not any(ahead):
            return np.array(out)
        if any(len(v) != 1 for v in ahead):
            raise ValueError("the tube is not a plain grid of quads")
        out.append([v[0] for v in ahead])
        seen.update(out[-1])


def along(edge, share):
    """Points at these shares (0 to 1) of the way along a polyline, rounded at its corners."""
    edge = np.asarray(edge, float)
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(edge, axis=0), axis=1))]
    fine = np.linspace(0, far[-1], 400)
    line = np.stack([np.interp(fine, far, c) for c in edge.T], 1)
    wide = 21  # a corner is rounded over a twentieth of the edge
    bell = np.hanning(wide + 2)[1:-1]
    long = np.pad(line, ((wide // 2, wide // 2), (0, 0)), mode="reflect", reflect_type="odd")
    line = np.stack([np.convolve(c, bell / bell.sum(), "valid") for c in long.T], 1)
    return np.stack([np.interp(np.asarray(share) * far[-1], fine, c) for c in line.T], 1)


def pleats(around, many, seed=0):
    """A wave round the tube, -1 to 1, its folds not all alike: real gathers never are."""
    rng = np.random.default_rng(seed)
    at = np.asarray(around) / (2 * np.pi)
    shift = sum(
        a * np.sin(2 * np.pi * (k * at + b))
        for k, a, b in zip((1, 2, 3), rng.normal(0, 0.06, 3), rng.random(3), strict=True)
    )
    return np.cos(2 * np.pi * many * (at + shift / many * 2))


def lay(
    points,
    tube,
    left,
    right,
    away,
    bands=(True, True),
    many=9,
    deep=0.16,
    calm=0.03,
    round_=1.0,
    seed=0,
    arm=0.88,
):
    """Points of the tube laid between the two edges. `left` and `right` are in space, from top to end, with
    as many corners each; `away` is the way the drawing is looked at. `bands` says which ends are drawn in.
    `arm` is how much of the narrowest place the limb inside fills: a band presses the cloth on it, so no
    fold may sink deeper than that, however much cloth there is."""
    p = np.asarray(points, float)
    out, tube = p.copy(), np.asarray(tube)
    share = np.linspace(0, 1, len(tube))
    a, b = along(left, share), along(right, share)
    away = np.asarray(away, float) / np.linalg.norm(away)
    old = p[tube]
    middle = old.mean(1)
    across = (b - a).sum(0)
    across = across / np.linalg.norm(across)
    # where a point sits round its ring stays as it is, so the weave and its picture do not turn
    first = old[len(tube) // 2] - middle[len(tube) // 2]
    turn = np.unwrap(np.arctan2(first @ away, first @ across))
    way = np.sign(turn[-1] - turn[0]) or 1
    start = np.angle(np.exp(1j * (turn - way * 2 * np.pi * np.arange(len(turn)) / len(turn))).mean())
    round_about = start + way * 2 * np.pi * np.arange(len(turn)) / len(turn)
    wave = pleats(round_about, many, seed)
    near = np.zeros(len(tube))
    if bands[0]:
        near = np.maximum(near, 1 - share / 0.45)
    if bands[1]:
        near = np.maximum(near, 1 - (1 - share) / 0.45)
    halves, hearts = (b - a) / 2, (a + b) / 2
    size = np.linalg.norm(halves, axis=1)
    fold = (
        1 + np.outer(calm + (deep - calm) * near.clip(0, 1), wave - 1) / 2
    )  # the crests keep the drawn edge
    if any(bands):
        fold = np.maximum(fold, (arm * size.min() / size)[:, None])
    for ring, half, heart, thick, f in zip(tube, halves, hearts, size, fold, strict=True):
        out[ring] = heart + np.outer(np.cos(round_about) * f, half)
        out[ring] += np.outer(np.sin(round_about) * f * thick * round_, away)
    return out
