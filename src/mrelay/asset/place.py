# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""How far every part of a figure has to go, in metres. Whoever models marks in the drawing where each part shows, a box
a view; the program finds the same boxes on the model and turns the difference into a move. Comparing pixels does not
do this: a drawing and a render of the same flower differ more than two flowers do. Telling that it is the same
flower is easy for whoever looks, and measuring is easy for a program.

numpy only."""

from __future__ import annotations

import numpy as np

from ..vision import raster

TALL = 700  # rows the model is brought to
LEAST = 25  # pixels; what shows less has no box
TIGHT = 0.007  # of the height: both edges of a box have to ask for the same move, and all views too
APART = 0.15  # of the height: only parts this far from each other tell the scale
FEW = 4  # parts a view needs in common
ASKEW = (
    12.0  # degrees: a side view turned less than this beside what it is called is taken for what it is called
)
LIKE = 0.15  # a part that shows this much less high than in the other view is partly hidden
SIDES = (("左", "右"), ("left", "right"), ("Left", "Right"))  # how the names of a pair begin
ENDS = ((".L", ".R"), ("_L", "_R"), (".l", ".r"), ("_l", "_r"))  # or end; the left one is on +x


def _view(points, turn):
    """Points as (to the right, up, away) of a view; 0 looks from the front, which is -y, 90 from +x."""
    a = np.radians(turn)
    return np.stack(
        [
            points[:, 0] * np.cos(a) + points[:, 1] * np.sin(a),
            points[:, 2],
            points[:, 1] * np.cos(a) - points[:, 0] * np.sin(a),
        ],
        1,
    )


def looked(parts, turn):
    """(names, which of them is in front at every pixel or -1, metres at the left edge, metres at the top, pixels a
    metre) of a view; `parts` is {part: (points, triangles)}."""
    names = [n for n, (_, t) in parts.items() if len(t)]
    seen = [_view(np.asarray(parts[n][0], float), turn) for n in names]
    faces = [np.asarray(parts[n][1]) for n in names]
    used = np.concatenate([p[np.unique(t)] for p, t in zip(seen, faces, strict=True)])
    (left, low), (right, high) = used[:, :2].min(0), used[:, :2].max(0)
    scale = TALL / (high - low)
    corners = np.concatenate([p[t] for p, t in zip(seen, faces, strict=True)])
    corners = np.stack(
        [(corners[..., 0] - left) * scale, (high - corners[..., 1]) * scale, corners[..., 2] * scale], -1
    )
    first, _ = raster.frontmost(corners, TALL + 1, int((right - left) * scale) + 2)
    of = np.concatenate([np.full(len(t), i) for i, t in enumerate(faces)])
    return names, np.where(first >= 0, of[first], -1), left, high, scale


def shown(parts, turn):
    """{part: (left, low, right, high)} in metres of what shows of every part in a view."""
    names, part, left, high, scale = looked(parts, turn)
    out = {}
    for i, n in enumerate(names):
        r, c = np.nonzero(part == i)
        if len(r) >= LEAST:
            out[n] = (
                left + c.min() / scale,
                high - r.max() / scale,
                left + c.max() / scale,
                high - r.min() / scale,
            )
    return out


def _fitted(drawn, own):
    """(pixels a metre, {view: (column of 0, row of 0)}) that most parts agree to."""
    slopes, pairs = [], {}
    for turn, boxes in drawn.items():
        both = [n for n in boxes if n in own[turn]]
        if len(both) < FEW:
            raise ValueError(f"{turn} 度那个视图里只有 {len(both)} 件两边都看得见，至少要 {FEW} 件")
        a = np.array([[(b[0] + b[2]) / 2, -(b[1] + b[3]) / 2] for b in (boxes[n] for n in both)])
        b = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in (own[turn][n] for n in both)])
        pairs[turn] = a, b
        i, j = np.triu_indices(len(both), 1)
        d, e = a[i] - a[j], b[i] - b[j]
        far = abs(e) > APART * max(np.ptp(b[:, 1]), 1e-9)
        slopes.append(d[far] / e[far])
    scale = float(np.median(np.concatenate(slopes)))
    if scale <= 0:
        raise ValueError("框和模型对不上：角度写反了，或者框的上下左右写乱了")
    at = {t: np.median(a - b * scale, 0) for t, (a, b) in pairs.items()}
    return scale, {t: (float(q[0]), float(-q[1])) for t, q in at.items()}


def _other(name):
    """What the right one of a pair is called, given the left one; "" if the name is not that of a left one."""
    for a, b in SIDES:
        if name.startswith(a):
            return b + name[len(a) :]
    for a, b in ENDS:
        if name.endswith(a):
            return name[: -len(a)] + b
    return ""


def turned(drawn):
    """{turn: {part: the turn it is really drawn at}} of the pairs that are not drawn at the turn of their view. Who
    draws a figure from the side likes to turn a skirt towards us while the shoes stay in profile. Both parts of a
    pair lie equally far out, so how much nearer they come to each other than in the front view tells the turn."""
    out = {}
    front = drawn.get(0, {})
    middle = {t: {n: (b[0] + b[2]) / 2 for n, b in boxes.items()} for t, boxes in drawn.items()}
    for turn, boxes in drawn.items():
        if abs(np.cos(np.radians(turn))) > 0.5:
            continue
        for left in boxes:
            right = _other(left)
            if not right or right not in boxes or left not in front or right not in front:
                continue
            high = [[b[n][3] - b[n][1] for b in (front, boxes)] for n in (left, right)]
            if any(max(h) - min(h) > max(LIKE * max(h), 3) for h in high):
                continue
            wide = middle[0][left] - middle[0][right]
            near = (middle[turn][left] - middle[turn][right]) / wide if wide > 0 else 2.0
            if abs(near) >= 1:
                continue
            real = float(np.degrees(np.arccos(near)))
            real = real if np.sin(np.radians(turn)) > 0 else 360 - real
            if abs(real - turn % 360) > ASKEW:
                out.setdefault(turn, {}).update({left: real, right: real})
    return out


def _agreed(says, tight):
    """The mean of [(move, weight)], or None where there is none or they lie further apart than `tight`."""
    v, w = np.array(says).reshape(-1, 2).T
    return round(float((v * w).sum() / w.sum()), 4) if len(v) and np.ptp(v) <= tight else None


def moves(drawn, parts, askew=None):
    """({part: {"move": [x, y, z] in metres, "larger": {view: [wide, high]}}}, {"scale", "at", "turned", "missing",
    "extra"}).

    `drawn` is {turn: {part: (left, top, right, bottom) in pixels of the drawing}}. A number of a move is None where no
    view tells it or the views do not agree. `larger` is how much larger the part shows in the drawing; what lies
    over it counts too. A part whose edges ask for different moves has another size or shape, so it gets no number.

    `askew`, as from `turned`, names parts that a view shows at another turn than its own; what is found by pairs is
    used without asking, what is given here goes before it."""
    real = {t: dict(q) for t, q in turned(drawn).items()}
    for turn, told in (askew or {}).items():
        real.setdefault(turn, {}).update(told)
    own = {t: shown(parts, t) for t in drawn}
    # the place of a view is told by what it shows at its own turn, if there is enough of that
    true = {t: {n: b for n, b in boxes.items() if n not in real.get(t, {})} for t, boxes in drawn.items()}
    fair = {t: b if sum(n in own[t] for n in b) >= FEW else drawn[t] for t, b in true.items()}
    scale, at = _fitted(fair, own)
    for turn, told in real.items():
        for angle in sorted(set(told.values())):
            seen = shown(parts, angle)
            for n in (n for n, v in told.items() if v == angle and n in drawn.get(turn, {})):
                own[turn].pop(n, None)
                own[turn].update({n: seen[n]} if n in seen else {})
    tall = np.ptp(np.concatenate([np.asarray(p)[np.unique(t)] for p, t in parts.values() if len(t)])[:, 2])
    tight = TIGHT * tall
    out = {}
    for name in dict.fromkeys(n for boxes in drawn.values() for n in boxes):
        says, larger, slant = ([], [], []), {}, []
        for turn, boxes in drawn.items():
            if name not in boxes or name not in own[turn]:
                continue
            left, top, right, bottom = boxes[name]
            column, row = at[turn]
            want = np.array([left - column, row - bottom, right - column, row - top]) / scale
            have = np.array(own[turn][name])
            off = want - have
            size = (want[2:] - want[:2]) / np.maximum(have[2:] - have[:2], 1 / scale)
            larger[turn] = [round(float(v), 2) for v in size]
            a = np.radians(real.get(turn, {}).get(name, turn))
            if abs(np.sin(a)) <= 0.9 and abs(np.cos(a)) <= 0.9:
                slant.append((a, off[0], off[2]))
            for axis, along, k in ((0, np.cos(a), 0), (1, np.sin(a), 0), (2, 1.0, 1)):
                apart = abs(off[k] - off[k + 2])
                if abs(along) > 0.9 and apart <= tight:
                    says[axis].append(((off[k] + off[k + 2]) / 2 / along, 1 / (1 + apart * scale)))
        if not larger:
            continue
        move = [_agreed(s, tight) for s in says]
        if move[0] is not None:  # a slanting view mixes two directions; the front view has told one of them
            for a, first, last in slant:
                if abs(first - last) <= tight:
                    away = ((first + last) / 2 - move[0] * np.cos(a)) / np.sin(a)
                    says[1].append((away, 1 / (1 + abs(first - last) * scale)))
            move[1] = _agreed(says[1], 2 * tight if slant else tight)
        out[name] = {"move": move, "larger": larger}
    far = {n: float(np.linalg.norm([v or 0 for v in q["move"]])) for n, q in out.items()}
    out = {n: out[n] for n in sorted(out, key=lambda n: -far[n])}
    both = {(t, n) for t in drawn for n in drawn[t]}, {(t, n) for t in own for n in own[t]}
    note = {"scale": round(scale, 2), "at": at}
    note["turned"] = {t: {n: round(v) for n, v in q.items()} for t, q in real.items()}
    note["missing"] = [list(q) for q in sorted(both[0] - both[1])]  # drawn, but hidden or absent on the model
    note["extra"] = [
        list(q) for q in sorted(both[1] - both[0])
    ]  # shows on the model, not marked in the drawing
    return out, note
