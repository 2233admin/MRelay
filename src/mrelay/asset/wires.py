# SPDX-License-Identifier: GPL-3.0-only
"""How a mesh is wired: which edges run on into each other, and how many of those lines close round an eye or
the mouth. A face that moves well has rings there; a face cut out of slices or a net pulled over has none."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

QUADS = 0.95  # of the faces of a part
RINGS = 3  # closed lines round each eye and the mouth, at the least
KINDS = ("anime", "real")
SUNK = (
    0.06  # how far an anime face may lie behind the line from forehead to cheek; finished ones 0.01 to 0.05
)
BACK = 0.35  # how far behind the tip of the nose an anime eye lies at the least; finished ones 0.40 and 0.44
CREASE = 0.3  # length of hard creases at one ear, smoothed, in distances from eye to chin; finished ones 0.07 to 0.16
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


def rings(points, runs, middle, reach, deep=np.inf):
    """The closed lines that go once round `middle` (x, z), seen from the front, no further out than `reach`
    (x, z): [half their size to the side], from the inside out. Lines that lie
    further back than `deep` (y) are in the socket or the bag of the mouth, not round it."""
    out = []
    for chain, closed in runs:
        if not closed or len(chain) < 6:
            continue
        flat = points[chain][:, [0, 2]] - middle
        if (np.abs(flat) > reach).any() or points[chain][:, 1].mean() > deep:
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
        count[name] = len(
            rings(
                points,
                runs,
                np.array([x, z]),
                np.array(reach),
                marks[name[:3] if name != "mouth" else name][1] + (0.15 if name == "mouth" else 0.3) * far,
            )
        )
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


def flaws(points, faces):
    """Small faults nobody asks about but everybody trips over: {what: [where (x, y, z)]}."""
    edges, around = defaultdict(list), defaultdict(set)
    for n, face in enumerate(faces):
        for a, b in zip(face, (*face[1:], face[0]), strict=True):
            edges[(a, b) if a < b else (b, a)].append(n)
            around[a].add(b)
            around[b].add(a)
    turn = []
    for face in faces:  # Newell: also right for a bent quad
        p = points[face]
        turn.append(np.cross(p, np.roll(p, -1, 0)).sum(0))
    turn = np.array(turn).reshape(-1, 3)
    size = np.linalg.norm(turn, axis=1)
    turn = turn / (size[:, None] + 1e-15)
    out = defaultdict(list)
    for (a, b), of in edges.items():
        place = ((points[a] + points[b]) / 2).round(4).tolist()
        if len(of) > 2:
            out["一条边接了三个以上的面"].append(place)
        elif (
            len(of) == 2 and min(size[of]) > 1e-12 and turn[of[0]] @ turn[of[1]] < -0.94
        ):  # lips and lids do turn back, but not flat onto themselves
            out["面对折了"].append(place)
    out["一个点接了六条以上的边"] = [points[q].round(4).tolist() for q, n in around.items() if len(n) > 5]
    out["面缩成了一条线或一个点"] = [
        points[faces[i]].mean(0).round(4).tolist() for i in np.flatnonzero(size <= 1e-12)
    ]
    return {k: q for k, q in out.items() if q}


def creases(points, faces, marks, sharp=35):
    """(length of the hard inward creases at the ears, for one of them, in distances from eye to chin; where the
    longest stretch lies). An ear grows out of the cheek in front and has a soft groove behind; one that was
    stuck on has a crease all round. Of the smoothed skin."""
    far = marks["eye"][2] - marks["chin"]
    sides = defaultdict(list)
    turn, middle = np.zeros((len(faces), 3)), np.zeros((len(faces), 3))
    for n, face in enumerate(faces):
        p = points[face]
        middle[n], turn[n] = p.mean(0), np.cross(p - p[0], np.roll(p, -1, 0) - p[0]).sum(0)
        for a, b in zip(face, (*face[1:], face[0]), strict=True):
            sides[(a, b) if a < b else (b, a)].append(n)
    turn /= np.linalg.norm(turn, axis=1)[:, None] + 1e-15
    rows = np.array([(*e, *of) for e, of in sides.items() if len(of) == 2]).reshape(-1, 4)
    one, two = rows[:, 2], rows[:, 3]
    bend = np.degrees(np.arccos(np.clip((turn[one] * turn[two]).sum(1), -1, 1)))
    inward = ((turn[two] - turn[one]) * (middle[two] - middle[one])).sum(1) < 0
    place = (points[rows[:, 0]] + points[rows[:, 1]]) / 2
    nose = points[np.abs(points[:, 0]) < 0.1 * far][:, 1].min()
    level = (place[:, 2] - marks["chin"]) / far
    ear = (np.abs(place[:, 0]) > 1.35 * abs(marks["eye"][0])) & (place[:, 1] > nose + 0.5 * far)
    hard = inward & (bend > sharp) & ear & (level > -0.1) & (level < 1.7)
    if not hard.any():
        return 0.0, None
    long = np.linalg.norm(points[rows[:, 0]] - points[rows[:, 1]], axis=1) / far
    where = place[hard][(long * bend)[hard].argmax()]
    return float(long[hard].sum() / 2), where.round(4).tolist()


def sunk(heights, depths):
    """How far a profile lies behind the straight line from forehead to cheek, above the eye. `heights` from the
    eye up, `depths` to the back, both in distances from eye to chin; a brow that stands out is below zero."""
    top, low = np.interp([-0.3, 0.6], heights, depths)
    look = np.linspace(0.15, 0.4, 6)
    return float((np.interp(look, heights, depths) - (top + (low - top) * (look + 0.3) / 0.9)).max())


def heavy(read_, most):
    """A cage has to stay light enough to be pushed about; it is made smooth by subdivision."""
    return read_["faces"] > most
