# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""What a figure's parts are to each other, kept from round to round, so that work on one part does not lose another.

`think` says which parts to look at while one is worked on, `lost` which parts are now worse than they have been, and
`back` which to take from an earlier round. Parts sewn together, or one thing seen from two sides, go back together.
Pure Python. Scores are errors, lower is better, from any ruler; what a person picked by eye stands above them.

`python -m mrelay.asset.relations FILE` prints it for a file:
{"relations": [[part, kind, part, why]], "rounds": [{"number", "worked": [part], "scores": {part: error}}],
"picked": {part: number}, "keep": {part: [words never to lose]}}
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

KINDS = {"same": 1.0, "joined": 0.9, "covers": 0.8, "moves": 0.5, "hangs": 0.5}  # by hand, not fitted
NAMES = {"同一件": "same", "连着": "joined", "压着": "covers", "一起动": "moves", "垂着": "hangs"}
TOGETHER = ("same", "joined")  # a part from another round would not meet these
STEP = 0.8  # lost with every relation passed
STALE = 0.15  # lost by a part nobody has touched for long
LOOK, GLANCE = 0.45, 0.25


def read(relations):
    """Checked relations, kinds in English. A wrong line is refused, not skipped."""
    out = []
    for line in relations:
        one, kind, other, *why = line
        kind = NAMES.get(kind, kind)
        if kind not in KINDS:
            raise ValueError(f"没有“{kind}”这种关系，只有：{'、'.join(NAMES)}")
        if one == other:
            raise ValueError(f"“{one}”不能和自己有关系")
        out.append((one, kind, other, why[0] if why else ""))
    return out


def _near(relations):
    near = {}
    for one, kind, other, why in relations:
        near.setdefault(one, []).append((other, KINDS[kind], why))
        near.setdefault(other, []).append((one, KINDS[kind], why))
    return near


def think(book, part):
    """{"look": [(part, closeness, why)], "glance", "skip", "keep"} for a round of work on `part`."""
    relations = read(book["relations"])
    near = _near(relations)
    close, why = {part: 1.0}, {part: ""}
    for _ in range(2):
        for one in list(close):
            for other, weight, said in near.get(one, ()):
                if close[one] * weight * STEP > close.get(other, 0):
                    close[other], why[other] = close[one] * weight * STEP, said
    rounds = book.get("rounds", [])
    now = rounds[-1]["number"] if rounds else 0
    touched = {p: r["number"] for r in rounds for p in r.get("worked", ())}
    for other in close:
        close[other] *= 1 - STALE + STALE * math.exp((touched.get(other, 0) - now) / 2)
    order = sorted((p for p in close if p != part), key=lambda p: -close[p])
    known = set(near) | {p for r in rounds for p in r.get("scores", ())}
    look = [p for p in order if close[p] >= LOOK]
    glance = [p for p in order if GLANCE <= close[p] < LOOK]
    return {
        "look": [(p, round(close[p], 2), why[p]) for p in look],
        "glance": glance,
        "skip": sorted(known - {part, *look, *glance}),
        "keep": list(book.get("keep", {}).get(part, ())),
    }


def best(book):
    """{part: (number, error)}: where each part was at its best; a round picked by eye wins over the ruler."""
    out = {}
    for r in book["rounds"]:
        for part, error in r["scores"].items():
            if part not in out or error < out[part][1]:
                out[part] = (r["number"], error)
    by = {r["number"]: r["scores"] for r in book["rounds"]}
    for part, number in book.get("picked", {}).items():
        if number not in by:
            raise ValueError(f"“{part}”挑了第 {number} 版，账上没有这一版")
        out[part] = (number, by[number].get(part))
    return out


def lost(book, least=0.5):
    """[(part, now, best, number of the best)] worse now than they have been by `least` or more, worst first."""
    last = book["rounds"][-1]
    found = []
    for part, (number, error) in best(book).items():
        now = last["scores"].get(part)
        if None not in (now, error) and number != last["number"] and now - error >= least:
            found.append((part, now, error, number))
    return sorted(found, key=lambda f: f[2] - f[1])


def forgotten(book):
    """Mean of how much worse every part is now than at its best: 0 when nothing was lost."""
    last, tops = book["rounds"][-1]["scores"], best({**book, "picked": {}})
    return sum(last[p] - tops[p][1] for p in last) / len(last)


def groups(book):
    """Parts that can only be taken back together, as sorted lists."""
    near = _near([r for r in read(book["relations"]) if r[1] in TOGETHER])
    left, out = {p for r in book["rounds"] for p in r["scores"]}, []
    while left:
        group, todo = set(), [min(left)]
        while todo:
            one = todo.pop()
            if one not in group:
                group.add(one)
                todo += [other for other, _, _ in near.get(one, ())]
        out.append(sorted(group & left))
        left -= group
    return sorted(out)


def back(book, least=0.5):
    """[(parts, number)]: groups to take from an earlier round whole.

    Only groups nobody worked on in the last round: what was worked on may be worse by the ruler and better by eye.
    """
    rounds, out = book["rounds"], []
    last, picked = rounds[-1], book.get("picked", {})
    for group in groups(book):
        chosen = {picked[p] for p in group if p in picked}
        if len(chosen) > 1:
            raise ValueError(f"{'、'.join(group)} 是连着的，却挑了不同的版：{sorted(chosen)}")
        if chosen:
            if chosen != {last["number"]}:
                out.append((group, chosen.pop()))
            continue
        if set(group) & set(last.get("worked", ())):
            continue
        whole = [r for r in rounds if all(p in r["scores"] for p in group)]
        if not whole or whole[-1] is not last:
            continue
        mean = {r["number"]: sum(r["scores"][p] for p in group) / len(group) for r in whole}
        top = min(mean, key=mean.get)
        if mean[last["number"]] - mean[top] >= least:
            out.append((group, top))
    return out


def shuffled(book, seed):
    """The same book with the parts' names dealt anew among the relations: as much text, the wrong facts."""
    relations = read(book["relations"])
    names = sorted({p for one, _, other, _ in relations for p in (one, other)})
    dealt = names[:]
    random.Random(seed).shuffle(dealt)
    to = dict(zip(names, dealt, strict=True))
    return {**book, "relations": [[to[a], kind, to[b], ""] for a, kind, b, _ in relations]}


def told(book, part=None, least=0.5):
    """What the next worker is told, in Chinese."""
    lines = []
    if part:
        t = think(book, part)
        lines += [f"做：{part}", "一起看，做完一起过："]
        lines += [f"  {p} {c}　{why}" for p, c, why in t["look"]] or ["  没有写过它和谁有关系，先写"]
        lines += [
            f"看一眼，别动：{'、'.join(t['glance']) or '无'}",
            f"这轮不用想：{'、'.join(t['skip']) or '无'}",
        ]
        lines += ["不能忘："] * bool(t["keep"]) + [f"  {words}" for words in t["keep"]]
    if book.get("rounds"):
        lines += [f"{p}：现在 {n:.1f}，第 {k} 版是 {e:.1f}，去看图" for p, n, e, k in lost(book, least)]
        lines += [f"一起退回第 {k} 版：{'、'.join(g)}" for g, k in back(book, least)]
        lines += [f"平均忘了 {forgotten(book):.2f}"]
    return "\n".join(lines)


if __name__ == "__main__":
    print(told(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), *sys.argv[2:3]))
