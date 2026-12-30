"""The hair of the Q character cut from one sheet: `spec()` is the "shell" of `character.hair`.

From her left eye round the back to her right eye; the parting is where both halves start.
"""

import math

import hair as guides
from hair import CENTER, LOCKS, along, bk

LEFT = ["B1b", "B1a", "B2b", "B2a", "B3c", "B3b", "B3a"]
RIGHT = ["B4a", "B4b", "B5a", "B5b", "B6a", "B6b"]


def end(id, faces, k, fork=0.45, lift=0.0):
    """One lock of the back on the line traced for it, with a large and a small point."""
    line = along(LOCKS[id]["line"], 10)
    out = (
        [0.06] * 6 + [0.08, 0.12, 0.12, 0.02] if id[:2] in ("B1", "B6") else [0.06] * 7 + [0.02, -0.06, -0.16]
    )
    side = 1 if k % 2 else -1
    tips = [{"share": 0.62}, {"share": 0.38, "length": 0.86, "aside": 0.25 * side, "lift": 1}]
    return {
        "name": id,
        "faces": faces,
        "width": LOCKS[id]["width"],
        "wide": LOCKS[id]["width"] * 0.021,
        "path": [bk(x, y, o) for (x, y), o in zip(line, out)],
        "lift": lift,
        "fork": fork,
        "tips": tips[::side],
    }


def calm(line, one, two):
    """A flow line that runs between its two neighbours at the root and turns into its own way over the ear."""
    size = lambda p: sum(math.dist(a, b) for a, b in zip(p, p[1:]))  # noqa: E731
    out = []
    for k in range(17):
        s = size(line) * k / 16
        own, a, b = (along(p, 2, 0, min(1, max(s, 1e-3) / size(p)))[1] for p in (line, one, two))
        t = min(1, max(0, (s - 0.8) / 1.1))
        t = t * t * (3 - 2 * t)
        out.append([(u + v) / 2 * (1 - t) + w * t for u, v, w in zip(a, b, own)])
    return out


def spec():
    fringe = guides.middle()["panels"]
    right_face, left_face = fringe[0]["guides"], fringe[1]["guides"]
    left, right = (p["guides"] for p in guides.back()["panels"])
    left, right = [list(g) for g in left], [list(g) for g in right]
    for half in (left[:5], right[:0:-1]):  # the roots spread evenly along the parting, back over the crown
        for g, (y, z) in zip(half, ((-0.16, 6.84), (0.08, 6.93), (0.32, 6.98), (0.54, 6.98), (0.70, 6.94))):
            g[0] = [g[0][0], y, z]
    left[0] = calm(left[0], left_face[2], left[1])
    right[5] = calm(right[5], right_face[0], right[4])
    middle = [
        [0, 0.80, 6.90],
        *[
            bk(1262 + d, y, 0.02)
            for d, y in ((8, 95), (13, 145), (14, 200), (13, 260), (13, 320), (13, 380), (13, 430))
        ],
    ]
    lines = [*left_face, *left[:5], middle, *right[1:], *right_face]
    face = lambda s: [  # noqa: E731
        {"faces": 2, "width": 0.75, "length": 0.96, "tips": [{"aside": -0.5 * s}]},
        {"faces": 3, "width": 1.35, "length": 1.0, "tips": [{"aside": -0.45 * s}], "lift": 0.5},
        {"faces": 2, "width": 0.5, "length": 0.97, "tips": [{"aside": -0.6 * s}]},
    ][::s]
    over = lambda g: {"faces": 3, "path": along(g, 9, 0.4, 0.97), "wide": 0.42, "fork": 0.5,  # noqa: E731
                      "tips": [{"share": 0.6}, {"share": 0.4, "length": 0.85}]}  # fmt: skip
    return {
        "parting": True,
        "guides": lines,
        "sections": [
            {"name": "侧刘海.左", "guides": [0, 2], "locks": face(1), "cuts": [1, 0.8, 0.85]},
            {"name": "过耳.左", "guides": [2, 3], "locks": [over(left[0])], "cuts": [0.4]},
            {"name": "后发.左", "guides": [3, 8], "locks": [end(k, f, i, lift=i % 2) for i, (k, f) in enumerate(zip(LEFT, (2, 2, 3, 2, 2, 2, 2)))],
             "cuts": [0.45, 0.62, 0.5, 0.62, 0.5, 0.6, 0.62]},
            {"name": "后发.右", "guides": [8, 13], "locks": [end(k, f, i + 1, lift=(i + 1) % 2) for i, (k, f) in enumerate(zip(RIGHT, (2, 2, 2, 3, 3, 3)))],
             "cuts": [0.55, 0.62, 0.5, 0.62, 0.5, 0.62]},
            {"name": "过耳.右", "guides": [13, 14], "locks": [over(right[5])], "cuts": [0.45]},
            {"name": "侧刘海.右", "guides": [14, 16], "locks": face(-1), "cuts": [0.4, 0.85, 0.8]},
        ],
    }  # fmt: skip


def under():
    """The inner layer: a plain sheet with a few large points."""
    lines = guides.under()["panels"][0]["guides"]
    point = lambda k: {"faces": 2, "width": 1 + 0.3 * (k % 2), "length": 1.04 - 0.07 * (k % 2), "tips": [{"aside": (-0.4, 0.5, -0.2)[k % 3]}]}  # noqa: E731, E501  # fmt: skip
    return {"guides": lines, "step": 0.22, "sections": [
        {"name": "里层", "guides": [0, len(lines) - 1], "locks": [point(k) for k in range(9)], "cuts": [0.62 + 0.08 * (k % 2) for k in range(9)]}]}  # fmt: skip


def fringe():
    """The fringe as a second sheet, rooted under the arches: two wings, and between them the middle on top."""
    front = guides.fringe()["panels"]
    lines = [g for k in (0, 2, 1) for g in front[k]["guides"]]
    wing = lambda s: {"faces": 4, "tips": [{"aside": 0.75 * s}], "belly": 0.07, "taper": 2.5}  # noqa: E731
    tip = lambda w, f, long, aside, lift=0, **k: {"width": w, "faces": f, "length": long, "lift": lift, "tips": [{"aside": aside}], **k}  # noqa: E731, E501  # fmt: skip
    return {
        "guides": lines,
        "step": 0.09,
        "thickness": 0.035,
        "depth": 0.04,
        "belly": 0.1,
        "sections": [
            {"name": "刘海.右翼", "guides": [0, 2.5], "locks": [wing(-1)], "cuts": [1]},
            {"name": "刘海.中", "guides": [2.5, 6.5], "cuts": [0.52, 0.8, 0.66, 0.82], "locks": [
                tip(0.75, 2, 0.93, -0.3, 0.2), tip(1.2, 3, 1.0, 0.5, 0.7), tip(1.3, 3, 1.0, 0.35, 0.4), tip(0.7, 2, 0.9, -0.3, 0.2)]},
            {"name": "刘海.左翼", "guides": [6.5, 9], "locks": [wing(1)], "cuts": [0.52]},
        ],
    }  # fmt: skip


def pieces():
    """Every piece of this hair as the `piece` of `character.hair`: three sheets, and what stays of the older pieces."""
    old = guides.pieces()
    return {
        "Hair.Scalp": old["Hair.Scalp"],
        "Hair.Inner": {"shell": under()},
        "Hair.Whole": {"shell": spec()},
        "Hair.Side": old["Hair.Side"],
        "Hair.Front": {"shell": fringe()},
        "Hair.Loose": old["Hair.Loose"],
    }


if __name__ == "__main__":
    import sys

    import compare

    run = compare.start()
    compare.build(run, pieces(), CENTER)
    compare.look(run, sys.argv[1])
