# SPDX-License-Identifier: GPL-3.0-only
"""Who lies over whom, as the drawing shows it.

A drawing says two things about a lock that is partly covered, and neither can be measured on the model: which lock is on
top, and that the lower one goes on underneath. Both are kept here, on the scene and by name, so they outlive every rebuild:
  - the pair (upper, lower) goes to the solver, which otherwise guesses the order from how the hair happens to lie;
  - the lower lock gets `tuck`, the length it goes on for past the end of its drawn line. That part is left out when the
    lock is compared with the picture.

A lock may lie over its neighbour high up and go under it lower down, so a pair can also be told for a span of heights
only: (upper, lower, low, high). This way of telling the order follows WaifuInTheLoop (azunyaa-factory, MIT).
"""

from __future__ import annotations

import json
from itertools import pairwise

import numpy as np

from . import live, solver, store
from .sheet import lock_of

TUCK = 0.18  # how far a point goes on under what covers it when nobody says how far
WRONG = 0.15  # so much of the part they share may lie the wrong way round before it counts


def everything(state):
    """Whole pairs and the ones told for a span of heights."""
    return [tuple(q) for q in json.loads(state.over)] if state.over else []


def load(state):
    """The pairs that hold all the way down."""
    return [q for q in everything(state) if len(q) == 2]


def spans(state):
    return [q for q in everything(state) if len(q) == 4]


def save(state, pairs, told=None):
    told = spans(state) if told is None else told
    state.over = json.dumps([list(q) for q in [*pairs, *told]], ensure_ascii=False)


def parse(text):
    """'A>B, C>D' or [["A", "B"], ..] -> [(upper, lower)]"""
    text = str(text).strip()
    if text.startswith("["):
        try:
            pairs = [tuple(map(str, q)) for q in json.loads(text)]
        except (TypeError, ValueError):
            pairs = [()]
    else:
        parts = text.replace("，", ",").replace("；", ",").replace("＞", ">").split(",")
        pairs = [tuple(w.strip() for w in q.split(">")) for q in parts if q.strip()]
        pairs = [q for row in pairs for q in (pairwise(row) if len(row) > 2 else [row])]
    if not pairs or any(len(q) != 2 or not all(q) or q[0] == q[1] for q in pairs):
        raise ValueError("写成“脸侧>刘海”，前面的压在后面的上面；几对用逗号隔开")
    return pairs


def names(scene, without=()):
    """Every name a lock can be called by: with its point and without. Not of the hair objects in `without`."""
    all_ = [n for o in live.hair(scene) if o not in without for n in json.loads(o[store.KEY])["name"]]
    return {n: True for q in all_ for n in (lock_of(q), q)}


def circle(pairs):
    """One ring of locks each lying over the next, or nothing."""
    below: dict = {}
    for a, b in pairs:
        below.setdefault(a, []).append(b)
    done = set()

    def down(name, way):
        if name in way:
            return [*way[way.index(name) :], name]
        if name in done:
            return None
        for b in below.get(name, ()):
            if found := down(b, [*way, name]):
                return found
        done.add(name)
        return None

    return next((r for name in below if (r := down(name, []))), None)


def add(scene, pairs):
    """Later words win: the same two locks the other way round are taken out."""
    known = names(scene)
    state, new = scene.mrelay_groom, {frozenset(q) for q in pairs}
    save(state, joined(state, pairs, known), [q for q in spans(state) if frozenset(q[:2]) not in new])


def add_span(scene, pairs, low, high):
    """The pairs hold between two heights. What was said before about the same two locks gives way there and stays
    everywhere else."""
    state = scene.mrelay_groom
    joined(state, pairs, names(scene))  # says so if there is no such lock
    if high - low < 0.01:
        raise ValueError("两个高度离得太近，写成从上到下的一段")
    new, kept = {frozenset(q) for q in pairs}, []
    for a, b, lo, hi in spans(state):
        if frozenset((a, b)) not in new:
            kept.append((a, b, lo, hi))
            continue
        kept += [
            (a, b, *part) for part in ((lo, min(hi, low)), (max(lo, high), hi)) if part[1] - part[0] > 0.01
        ]
    save(state, load(state), [*kept, *((a, b, low, high) for a, b in pairs)])


def joined(state, pairs, known):
    """What was said so far with `pairs`, or why that cannot be. Changes nothing."""
    if wrong := [n for q in pairs for n in q if n not in known]:
        some = "、".join(n for n in known if n == lock_of(n))
        raise ValueError(f"没有这几束：{'、'.join(dict.fromkeys(wrong))}；现有：{some}")
    new = {frozenset(q) for q in pairs}
    kept = [
        q for q in load(state) if frozenset(q) not in new and known.keys() >= set(q)
    ]  # deleted hair says nothing
    now = kept + list(dict.fromkeys(pairs))
    if ring := circle(now):
        raise ValueError(f"绕成圈了，谁都不在最上面：{'>'.join(ring)}；先用 remove=true 去掉说错的一对")
    return now


def drop(scene, pairs):
    gone = {frozenset(q) for q in pairs}
    state = scene.mrelay_groom
    save(
        state,
        [q for q in load(state) if frozenset(q) not in gone],
        [q for q in spans(state) if frozenset(q[:2]) not in gone],
    )


def upside_down(whole, fine, over, middle=solver.Settings.middle):
    """[(upper, lower, share that lies the wrong way, a place where it does)] of the pairs that were told."""
    out = []
    whole.plate = [not lines for x in whole.meshes.values() for lines in x[5]["lines"]]
    pairs = [q for q in solver.told(whole, over, guess=False) if not (whole.plate[q[0]] or whole.plate[q[1]])]
    parts = {i: solver.Part(whole, i, fine, middle) for i in {n for q in pairs for n in q}}
    for a, b in sorted(pairs):
        me, other = parts[a], parts[b]
        pick = me.near(other, 0.05)
        pick = pick[me.down[pick] > solver.ROOT]
        pick = pick[whole.holds(a, b, me.points[pick, 2])]
        if len(pick) < 4:
            continue
        way = me.way(other)[pick]
        under, _ = solver.cast(other.tree, me.points[pick], way, solver.REACH)
        above, _ = solver.cast(other.tree, me.points[pick], -way, solver.REACH)
        # the two sides of a lock: a point inside the other has it above and below and says nothing
        low = np.setdiff1d(under[:, 0].astype(int), above[:, 0].astype(int))
        high = np.setdiff1d(above[:, 0].astype(int), under[:, 0].astype(int))
        share = len(low) / max(len(low) + len(high), 1)
        if len(low) >= 4 and share > WRONG:
            spots = me.points[pick[low]]
            out.append((a, b, share, spots[np.argsort(spots[:, 2])[len(spots) // 2]]))
    return out
