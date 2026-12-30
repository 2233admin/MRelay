# SPDX-License-Identifier: GPL-3.0-only
"""One stroke per lock, from its root to its point: the drawing is taken apart along its own ink lines around them.

Fills that follow ink alone fall into dozens of splinters, because a lock is full of strands. Here every pixel of the
hair goes to the stroke it is reached from over the least ink, so there are exactly as many parts as strokes, splinters
join their lock by themselves, and a stroke whose name starts with "-" takes away what is no hair."""

import re
from itertools import pairwise

import numpy as np

from ..vision import pixels
from . import inklines, likeness, trace

FINE = 2  # the parts are cut in pixels half the size of the drawing's
WALL = 400  # what crossing the middle of a clear line costs, in steps over plain hair
OVER = 3  # a lock ends where this many such middles would have to be crossed: a strand is thinner, an outline is not
SHADE = 0.72  # hair darker than this share of its flat colour is the shadow between two locks
FAR = 80  # pixels: how far out on the paper nobody asks any more


def even(points, count):
    """A line as `count` points equally far apart."""
    p = np.asarray(points, float)
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    at = np.linspace(0, far[-1], count)
    return np.stack([np.interp(at, far, p[:, c]) for c in range(p.shape[1])], 1)


def many(told):
    """The strokes of one lock in one view, however they are written: [[x, y], ...] or several of these."""
    return [told] if np.ndim(told[0][0]) == 0 else list(told)


def group(name):
    """Big lock a part belongs to: "左A5.前" is a tip of "左A5"."""
    return name.split(".")[0]


def flood(cost, seeds, most):
    """Which seed every pixel is reached from most cheaply, -1 beyond `most`. `cost` are whole numbers, 0 is closed;
    `seeds` {number: (rows, columns)}."""
    far, owner = np.full(cost.shape, most + 1), np.full(cost.shape, -1)
    wide = cost.shape[1]
    flat, reach, whose = cost.ravel(), far.ravel(), owner.ravel()
    waiting = {0: []}
    for k, (r, c) in seeds.items():
        at = np.asarray(r) * wide + np.asarray(c)
        at = at[flat[at] > 0]
        reach[at], whose[at] = 0, k
        waiting[0].append(at)
    edge = np.zeros(cost.shape, bool)
    edge[:, 0] = True
    first, last = edge.ravel(), np.roll(edge, -1, 1).ravel()
    level = 0
    while waiting and level <= most:
        if level not in waiting:
            level = min(waiting)
        at = np.unique(np.concatenate(waiting.pop(level) or [np.zeros(0, int)]))
        at = at[reach[at] == level]
        for step, closed in ((1, last), (-1, first), (wide, None), (-wide, None)):
            here = at if closed is None else at[~closed[at]]
            to = here + step
            fits = (to >= 0) & (to < len(flat))
            here, to = here[fits], to[fits]
            new = level + flat[to]
            better = (flat[to] > 0) & (new < reach[to])
            here, to, new = here[better], to[better], new[better]
            reach[to], whose[to] = new, whose[here]
            for n in np.unique(new):
                waiting.setdefault(int(n), []).append(to[new == n])
        level += 1
    return owner


def along(points, corner, shape):
    """The fine pixels a stroke of the sheet runs over, in a cut whose upper left corner is there."""
    p = (np.asarray(points, float) - corner[:2]) * FINE
    size = int(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() * 2) + 2
    p = np.rint(even(p, size)).astype(int)
    p = p[(p >= 0).all(1) & (p[:, 0] < shape[1]) & (p[:, 1] < shape[0])]
    return p[:, 1], p[:, 0]


def part(rgb, two, told, box, eyes=()):
    """One view taken apart: {"names", "label" (number of the name at every fine pixel, -1 none), "ink", "kind"}.

    `told` {name: strokes in pixels of the sheet}, `box` where the view is on the sheet, `eyes` boxes in which an iris of
    the colour of the hair may lie."""
    x0, y0, x1, y1 = box
    own = rgb[y0:y1, x0:x1]
    kind = likeness.kinds(own, two)
    # The shade on white cloth lies between skin and hair as well, but it is grey: hair is at least half as colourful.
    # Grey, white and black hair has no colour either, so there nothing can be told by it.
    rich = lambda a: 1 - likeness.span(a)[0] / np.maximum(likeness.span(a)[1], 1e-6)  # noqa: E731
    if rich(two[1]) > 0.15:
        kind[(kind == 1) & (rich(own) < min((rich(two[0]) + rich(two[1])) / 2, 0.7 * rich(two[1])))] = 0
    number, count = pixels.labels(kind == 1) if len(eyes) else (None, 0)
    for a, b, c, d in eyes:
        spot = number[max(int(b) - y0, 0) : int(d) - y0 + 1, max(int(a) - x0, 0) : int(c) - x0 + 1]
        inside = np.bincount(spot.ravel(), minlength=count + 1)
        iris = inside > 0.7 * np.bincount(number.ravel(), minlength=count + 1)
        iris[0] = False
        kind[iris[number]] = 0
    names, whole = list(told), inklines.on_hair(kind == 1, 2)
    # From here on only where hair and strokes are, with room for the ink along the rim.
    spots = np.vstack([np.asarray(s, float).reshape(-1, 2) for n in names for s in many(told[n])]) - [x0, y0]
    c, r = np.rint(spots).astype(int).clip(0, [x1 - x0 - 1, y1 - y0 - 1]).T
    there = whole.copy()
    there[r, c] = True
    here = inklines.within(there, 12)
    hair, corner = whole[here], np.array([x0 + here[1].start, y0 + here[0].start])
    big = lambda a: np.repeat(np.repeat(a, FINE, 0), FINE, 1)  # noqa: E731
    grey = trace.enlarge(own[here].mean(-1), FINE)
    flat = float(np.mean(two[1]))
    ink = trace.ink(grey, 1.6, inklines.strength(flat))
    shade = trace._blur(grey, 2.0) < SHADE * flat
    # Where a line is dark but wide it is the gap between two locks. Nobody wades through it either.
    cost = 1 + np.rint(WALL * np.clip((ink - inklines.FAINT) / 0.4, 0, 1)).astype(int)
    cost = np.where(big(hair), cost, 0)
    seeds, shape = {}, cost.shape
    for k, name in enumerate(names):
        lines = [along(s, corner, shape) for s in many(told[name])]
        rows, columns = (np.concatenate(q) for q in zip(*lines, strict=True))
        seeds[k] = rows, columns
        cost[rows, columns] = np.maximum(cost[rows, columns], 1)
    label = flood(cost, seeds, most=OVER * WALL)
    for k, name in enumerate(names):  # what lies ahead of the point is no longer this lock
        lines = [(np.asarray(s, float) - corner) * FINE for s in many(told[name])]
        if len(lines) == 1 and not name.startswith("-"):
            line = even(lines[0], 60)
            way = (line[-1] - line[-5]) / np.linalg.norm(line[-1] - line[-5])
            r, c = np.nonzero(label == k)
            ahead = (np.stack([c, r], 1) - line[-1]) @ way > 3 * FINE
            r, c = r[ahead], c[ahead]
            last = np.linalg.norm(np.stack([c, r], 1)[:, None] - line[None, ::4], axis=2).argmin(1) == 14
            label[r[last], c[last]] = -1
    label = _tidy(_smooth(_whole(label, len(names)), ink < inklines.FAINT, len(names)), seeds)

    def full(part, rest):
        out = np.full((kind.shape[0] * FINE, kind.shape[1] * FINE), rest, part.dtype)
        out[tuple(slice(s.start * FINE, s.start * FINE + n) for s, n in zip(here, shape, strict=True))] = part
        return out

    return {
        "names": names,
        "label": full(label, -1),
        "ink": full(ink, 0),
        "kind": big(kind),
        "shade": full(shade & big(hair), False),
        "beyond": beyond(own),
    }


def beyond(own, white=0.93):
    """How many pixels every pixel of a view lies out on the paper around the figure, 0 on the figure itself. In a large
    view only every few pixels are measured: it says how far to come back, not where the edge is."""
    low, high = likeness.span(own)
    paper = (low > white) & (high - low < 0.05)
    number, count = pixels.labels(paper)
    outside = np.zeros(count + 1, bool)
    for side in (number[0], number[-1], number[:, 0], number[:, -1]):
        outside[side] = True
    outside[0] = False
    open_, step = outside[number], max(min(paper.shape) // 700, 1)
    far = pixels.distance(open_[::step, ::step], most=FAR / step) * step
    far = np.repeat(np.repeat(far, step, 0), step, 1)[: paper.shape[0], : paper.shape[1]]
    return np.where(open_, far, 0.0)


def _spots(label, count, margin):
    """Where every number below `count` lies, as slices `margin` pixels wider; None for one that is nowhere. What is done
    to one lock is done there and not on the whole picture."""
    at = np.flatnonzero(label >= 0)
    whose, places = label.ravel()[at], np.divmod(at, label.shape[1])
    sides = []
    for place, size in zip(places, label.shape, strict=True):
        there = np.zeros((count, size), bool)
        there[whose, place] = True
        first, last = there.argmax(1), size - there[:, ::-1].argmax(1)
        sides.append([slice(max(a - margin, 0), b + margin) for a, b in zip(first, last, strict=True)])
    found = np.bincount(whose, minlength=count) > 0
    return [spot if here else None for spot, here in zip(zip(*sides, strict=True), found, strict=True)]


def _whole(label, count, thin=1.5):
    """Without the threads that run on along an outline: they are ink, not hair."""
    out = np.full(label.shape, -1)
    for k, spot in enumerate(_spots(label, count, 1)):
        if spot:
            mine = label[spot] == k
            out[spot][pixels.grown(pixels.shrunk(mine, thin), thin + 0.5) & mine] = k
    return out


def _smooth(label, plain, count, wide=3.0):
    """Where no line parts two locks the border between them is only a guess: let it run evenly."""
    best, whose = np.zeros(label.shape), label.copy()
    for k, spot in enumerate(_spots(label, count, int(3 * wide) + 2)):
        if spot:
            mine = trace._blur((label[spot] == k).astype(float), wide)
            more = mine > best[spot]
            best[spot][more], whose[spot][more] = mine[more], k
    return np.where(plain & (label >= 0), whose, label)


def _tidy(label, seeds):
    """No islands: a splinter that lost its lock belongs to whoever is around it."""
    out, own = label.copy(), np.zeros(label.shape, bool)
    for (k, stroke), spot in zip(seeds.items(), _spots(label, len(seeds), 1), strict=True):
        if not spot:
            continue
        mine, now = label[spot] == k, out[spot]
        own[stroke] = True
        parts = pixels.parts(mine)
        for patch in parts[1:]:
            if own[spot][patch].any() or len(patch[0]) > 0.25 * sum(len(p[0]) for p in parts):
                continue  # a stroke of its own, or one lock in two places, on both sides of a flower
            r, c = patch
            r, c = np.concatenate([r - 1, r + 1, r, r]), np.concatenate([c, c, c - 1, c + 1])
            inside = (r >= 0) & (c >= 0) & (r < mine.shape[0]) & (c < mine.shape[1])
            r, c = np.unique(np.stack([r, c])[:, inside], axis=1)
            round_ = now[r, c]
            round_ = round_[(round_ >= 0) & (round_ != k)]
            if len(round_):
                now[patch] = np.bincount(round_).argmax()
        own[stroke] = False
    return out


def rim(view, k, stroke, box, above=(), only=None, least=0.3):
    """The drawn sides of lock number `k`: (left, right, tip) in pixels of the sheet, as seen going from the root to
    the point; only where the drawing has an edge. Where a lock of `above` lies over it the side is hidden;
    `only` asks for the sides toward these locks alone."""
    mine = view["label"] == k
    here = inklines.within(mine, 3)
    label, ink, kind, mine = view["label"][here], view["ink"][here], view["kind"][here], mine[here]
    line = even((np.asarray(stroke, float) - box[:2]) * FINE, 60)
    ways = np.gradient(line, axis=0)
    near = pixels.grown(ink > least, 1.5)
    open_ = kind != 1
    points = []
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        other = np.full(label.shape, -2)
        h, w = label.shape
        rows, columns = slice(max(-dy, 0), h - max(dy, 0)), slice(max(-dx, 0), w - max(dx, 0))
        rows2, columns2 = slice(max(dy, 0), h - max(-dy, 0)), slice(max(dx, 0), w - max(-dx, 0))
        other[rows, columns] = label[rows2, columns2]
        edge = mine & (other != k) & (other != -2) & (near | open_)
        edge &= np.isin(other, list(only)) if only is not None else ~np.isin(other, list(above))
        r, c = np.nonzero(edge)
        r, c = r + here[0].start, c + here[1].start
        points.append(np.stack([c + 0.5 + dx * 0.5, r + 0.5 + dy * 0.5], 1))
    points = np.unique(np.vstack(points), axis=0)
    out = [np.zeros((0, 2)), np.zeros((0, 2))]
    if len(points):
        at = np.linalg.norm(points[:, None] - line[None], axis=2).argmin(1)
        off = points - line[at]
        turn = (
            ways[at, 0] * off[:, 1] - ways[at, 1] * off[:, 0]
        )  # rows count down: positive is her right hand
        inner = (at > 1) & (at < 58)
        for side, sign in ((0, 1), (1, -1)):
            own = points[inner & (turn * sign > 0)]
            order = np.argsort(at[inner & (turn * sign > 0)], kind="stable")
            out[side] = own[order] / FINE + box[:2]
    return out[0], out[1], np.asarray(stroke[-1], float)


def bare(view, stroke, box):
    """Whether nothing of the hair goes on ahead of the point of a stroke: then it ends there and is not hidden."""
    line = even((np.asarray(stroke, float) - box[:2]) * FINE, 60)
    way = np.arctan2(*(line[-1] - line[-8])[::-1])
    turn, far = np.meshgrid(way + np.radians(np.linspace(-40, 40, 9)), FINE * np.linspace(3, 7, 5))
    c = np.rint(line[-1, 0] + far * np.cos(turn)).astype(int).clip(0, view["kind"].shape[1] - 1)
    r = np.rint(line[-1, 1] + far * np.sin(turn)).astype(int).clip(0, view["kind"].shape[0] - 1)
    return bool((view["kind"][r, c] != 1).mean() > 0.6)


def pairs(told, middle, share=0.06):
    """Which locks are a left and a right one of the same form: {name: its twin}. Names that differ in 左 and 右 or in L
    and R say so. For the others the front view decides: mirrored at the middle and gone along at the same pace, two
    strokes have to stay within `share` of their length of each other, each the closest to the other."""
    names = [n for n in told if not n.startswith("-")]
    out = {}
    for n in names:
        for one, two in (("左", "右"), ("右", "左"), ("L.", "R."), ("R.", "L.")):
            if n.startswith(one) and two + n[len(one) :] in names:
                out[n] = two + n[len(one) :]
    lines = {n: even(many(told[n])[0], 24) for n in names if n not in out}
    size = {n: np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for n, p in lines.items()}

    def apart(a, b):
        other = lines[b] * [-1, 1] + [2 * middle, 0]
        return np.linalg.norm(lines[a] - other, axis=1).mean() / min(size[a], size[b])

    side = {n: np.sign(p[:, 0].mean() - middle) for n, p in lines.items()}
    best = {}
    for a in lines:
        found = [(apart(a, b), b) for b in lines if side[b] == -side[a]]
        if found and min(found)[0] < share:
            best[a] = min(found)[1]
    out |= {a: b for a, b in best.items() if best.get(b) == a}
    big = {group(a): group(b) for a, b in out.items()}
    for n in names:  # the tips of two such locks go together as well
        twin = big.get(group(n), "") + n[len(group(n)) :]
        if n not in out and twin in names and twin != n:
            out[n] = twin
    return out


def filled(points, shape):
    """The inside of an outline [[x, y], ...] as a mask."""
    p = np.asarray(points, float)
    out = np.zeros(shape, bool)
    for r in range(max(int(p[:, 1].min()), 0), min(int(p[:, 1].max()) + 1, shape[0])):
        y, hits = r + 0.5, []
        for (ax, ay), (bx, by) in pairwise([*p, p[0]]):
            if (ay <= y) != (by <= y):
                hits.append(ax + (y - ay) / (by - ay) * (bx - ax))
        for a, b in zip(*[iter(sorted(hits))] * 2, strict=False):
            out[r, max(int(np.ceil(a - 0.5)), 0) : max(int(np.floor(b - 0.5)) + 1, 0)] = True
    return out


def overlap(one, two):
    """How much of two masks is common to both, 0..1."""
    return float((one & two).sum() / max((one | two).sum(), 1))


def tints(names, twins):
    """A colour for every part: left and right twins the same, the tips of one lock shades of one colour, everything that
    is no lock of its own (names without a letter and a number) grey."""
    import colorsys

    out, hues = {}, {}
    for name in names:
        big = group(name)
        if not re.search(r"[A-Za-z]\d", big):
            out[name] = (0.72, 0.72, 0.74)
            continue
        other = group(twins.get(name, name))
        key = frozenset((big, other))
        known = next((h for k, h in hues.items() if k & key), None)
        if known is None:
            known = hues[key] = (0.56 + len(hues) * 0.381966) % 1
        tips = [n for n in names if group(n) == big]
        step = tips.index(name) / max(len(tips) - 1, 1)
        out[name] = colorsys.hsv_to_rgb(known, 0.85 - 0.35 * step, 0.8 + 0.2 * step)
    return out


def notch(view, a, b, stroke, box, black=0.5, most=0.45, weak=3):
    """Where two neighbours part, or None: where the gap between them begins; if they touch down to their points, where
    the line between them turns black, at most `most` of the way up from the points. A line that is only faint is a
    strand on one and the same sheet."""
    label, ink = view["label"], view["ink"]
    here = inklines.within(label == a, 3)
    r, c = np.nonzero(pixels.grown(label[here] == a, 2) & pixels.grown(label[here] == b, 2))
    r, c = r + here[0].start, c + here[1].start
    if len(r) < 4:
        return None
    line = even((np.asarray(stroke, float) - box[:2]) * FINE, 60)
    p = np.stack([c + 0.5, r + 0.5], 1)
    at = np.linalg.norm(p[:, None] - line[None], axis=2).argmin(1)
    low = at.max()
    if (
        low >= 60 * 0.9
    ):  # they touch to the end, more or less: where they already hang apart there is no line to look at
        faint = 0
        for i in np.unique(at[at >= 60 * (1 - most)])[::-1]:
            dark = ink[r[at == i], c[at == i]].max() > black
            low, faint = (i, 0) if dark else (low, faint + 1)
            if faint > weak:  # a thin spot does not end a line, a stretch of them does
                break
    return p[np.abs(at - low) <= 1].mean(0) / FINE + box[:2]


def outline(view, numbers, box, toward, above=(), count=14):
    """The outer line of a sheet against the paper in a side view, `toward` the side the face looks to (-1 left): points
    and the way out at each, or None where the view has nothing of it. Only its round upper part: the ends below hang
    apart. What lies `above` it hides it, but says nothing in the rows it has for itself."""
    rows = np.flatnonzero(np.isin(view["label"], numbers).any(1))
    mine = np.isin(view["label"], [*numbers, *above])
    rows = rows[int(0.1 * len(rows)) : int(0.75 * len(rows))]
    if len(rows) < 2:
        return None
    points = []
    for r in rows:
        c = np.flatnonzero(mine[r])
        points.append((c.min() if toward < 0 else c.max() + 1, r + 0.5))
    p = trace.smooth(np.array(points, float), 8)
    way = np.gradient(p, axis=0)
    out = np.stack([way[:, 1], -way[:, 0]], 1) * toward
    out /= np.linalg.norm(out, axis=1)[:, None]
    keep = np.linspace(0, len(p) - 1, count).round().astype(int)
    return p[keep] / FINE + box[:2], out[keep]
