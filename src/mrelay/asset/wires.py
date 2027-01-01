# SPDX-License-Identifier: GPL-3.0-only
"""How a mesh is wired: which edges run on into each other, and how many of those lines close round an eye or
the mouth. A face that moves well has rings there; a face cut out of slices or a net pulled over has none."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

QUADS = 0.95  # of the faces of a part
RINGS = 3  # closed lines round each eye and the mouth, at the least
SPOTS = {  # size of the window, in distances from the eyes to the chin
    "head": 3.1,
    "eye": 0.85,
    "nose": 0.65,
    "mouth": 0.7,
    "ear": 1.0,
}


def quads(faces):
    return sum(len(f) == 4 for f in faces) / max(len(faces), 1)


def lines(faces):
    """Every line of edges that runs straight on through the crossings of four: [(points in order, closed)]."""
    beside, at = defaultdict(list), defaultdict(set)
    for n, face in enumerate(faces):
        for a, b in zip(face, (*face[1:], face[0]), strict=True):
            edge = (a, b) if a < b else (b, a)
            beside[edge].append(n)
            at[a].add(edge)
            at[b].add(edge)

    def on(edge, point):
        """The edge across the crossing, if it is one of four; along an open border the next one of the border."""
        others = at[point] - {edge}
        if len(beside[edge]) == 1:
            border = [e for e in others if len(beside[e]) == 1]
            return border[0] if len(border) == 1 else None
        if len(others) != 3:
            return None
        mine = set(beside[edge])
        across = [e for e in others if not mine & set(beside[e])]
        return across[0] if len(across) == 1 else None

    out, used = [], set()
    for first in beside:
        if first in used:
            continue
        used.add(first)
        chain, closed = list(first), False
        for _ in range(2):  # one way, then the other
            edge, point = first, chain[-1]
            while (after := on(edge, point)) is not None:
                if after == first:
                    closed = True
                    break
                if after in used:
                    break
                used.add(after)
                point = after[0] if after[1] == point else after[1]
                chain.append(point)
                edge = after
            if closed:
                break
            chain.reverse()
        out.append((chain[:-1] if closed and chain[0] == chain[-1] else chain, closed))
    return out


def rings(points, runs, middle, reach):
    """The closed lines that go once round `middle` (x, z), seen from the front, no further out than `reach`
    (x, z): [half their size to the side], from the inside out."""
    out = []
    for chain, closed in runs:
        if not closed or len(chain) < 6:
            continue
        flat = points[chain][:, [0, 2]] - middle
        if (np.abs(flat) > reach).any():
            continue
        angle = np.arctan2(flat[:, 1], flat[:, 0])
        turn = np.diff(np.append(angle, angle[0]))
        turn = (turn + np.pi) % (2 * np.pi) - np.pi
        if abs(abs(turn.sum()) - 2 * np.pi) < 0.1:
            out.append(float(np.ptp(flat[:, 0]) / 2))
    return sorted(out)


def read(points, faces, marks):
    """{faces, quads, eye_L, eye_R, mouth: how many rings} of a skin. `marks`: eye, mouth (x, y, z) and chin (z)."""
    far = marks["eye"][2] - marks["chin"]
    wide = abs(marks["eye"][0])
    runs = lines(faces)
    count = {}
    for name, x, z, reach in (
        ("eye_L", wide, marks["eye"][2], (wide, 0.75 * far)),
        ("eye_R", -wide, marks["eye"][2], (wide, 0.75 * far)),
        ("mouth", 0, marks["mouth"][2], (1.2 * wide, 0.6 * far)),
    ):
        count[name] = len(rings(points, runs, np.array([x, z]), np.array(reach)))
    return {"faces": len(faces), "quads": round(quads(faces), 3)} | count


def wrong(read_):
    """What keeps the wires of a face from being sound, in words."""
    out = []
    if read_["quads"] < QUADS:
        out.append(f"四边面只占 {read_['quads']:.0%}，要 {QUADS:.0%} 以上")
    for key, name in (("eye_L", "左眼"), ("eye_R", "右眼"), ("mouth", "嘴")):
        if read_[key] < RINGS:
            out.append(f"{name}外面只有 {read_[key]} 圈闭合的环线，至少 {RINGS} 圈")
    return out


def heavy(read_, most):
    """A cage has to stay light enough to be pushed about; it is made smooth by subdivision."""
    return read_["faces"] > most
