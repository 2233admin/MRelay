# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Several futures of one figure, grown from any moment of its past. No bpy here.

An edit is a choice, and at the moment it is made the other choices are as real. So they are all kept: a world is a
parent, the number of its edits that still hold, and the edits that came after. Nothing is copied; a figure is what
its line of edits makes of the untouched one, so a moment long past can be gone back to, changed, and lived on from.

Worlds are not only there to pick one of. Where all agree, the drawing leaves no choice. Where they part, it does not
say, and that is the place to look closer. And since an edit says where a point should be and not how far it goes, one
world's hair can be carried over into another's."""

from __future__ import annotations

import copy

import numpy as np

ROOT = "起点"


def line(worlds, name):
    """Every edit that made this world, from the beginning on."""
    path = []
    while name != ROOT:
        if name not in worlds:
            raise ValueError(f"没有叫“{name}”的世界，只有 {[ROOT, *worlds]}")
        if name in (seen for seen, _ in path):
            raise ValueError(f"“{name}”成了自己的祖先")
        path.append((name, worlds[name]))
        name = worlds[name].get("from", ROOT)
    edits = []
    for child, world in reversed(path):
        after = world.get("after", len(edits))
        if not 0 <= after <= len(edits):
            raise ValueError(f"“{child}”要从第 {after} 步分出来，那条线只有 {len(edits)} 步")
        edits = edits[:after] + copy.deepcopy(world["edits"])
    return edits


def fork(worlds, name, parent, edits, after=None):
    """A new world beside the others, from the parent's step `after` on, or from its end. The others stay as they are."""
    if name in worlds or name == ROOT:
        raise ValueError(f"已经有“{name}”了，过去的世界不覆盖，换个名字")
    new = {"from": parent, "after": len(line(worlds, parent)) if after is None else after, "edits": edits}
    grown = {**worlds, name: new}
    line(grown, name)
    return grown


def apart(ends):
    """How far the worlds lie apart at every point of every part: {part: metres}. `ends` is [{part: points}]."""
    out = {}
    for part in ends[0]:
        all_of_them = np.stack([end[part] for end in ends])
        middle = all_of_them.mean(0)
        out[part] = np.linalg.norm(all_of_them - middle, axis=2).max(0)
    return out


def graft(worlds, name, parent, best):
    """One world out of several: `best` is {part: world it came out best in}. Starts from what the parent has.

    The edits of a part come from its best world, in their order; what hangs on it comes along. A thing wanted from
    two worlds at once is refused, since it can only be in one place."""
    edits, taken = [], {}
    for part, source in best.items():
        for edit in line(worlds, source)[shared(worlds, parent, source) :]:
            if edit["part"] != part:
                continue
            for thing in (part, *edit.get("with", [])):
                if thing != part and thing in best:
                    raise ValueError(f"“{thing}”跟着“{part}”走，不能又从“{best[thing]}”里另拿一个")
                if taken.setdefault(thing, source) != source:
                    raise ValueError(f"“{thing}”同时要从“{taken[thing]}”和“{source}”里拿")
            edits.append(edit)
    start = shared(worlds, parent, *best.values())
    return fork(worlds, name, parent, edits, min(start, len(line(worlds, parent))))


def shared(worlds, *names):
    """How many steps these worlds have in common before they part."""
    lines = [
        [{k: v for k, v in e.items() if k != "pull"} | {"pull": _said(e)} for e in line(worlds, n)]
        for n in names
    ]
    n = 0
    while all(len(one) > n for one in lines) and all(one[n] == lines[0][n] for one in lines):
        n += 1
    return n


def _said(edit):
    return [{k: v for k, v in pull.items() if k != "held"} for pull in edit["pull"]]
