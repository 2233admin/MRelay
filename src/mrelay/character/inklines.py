"""The locks a drawing shows: every ink line inside the hair is the side of a lock. Found by themselves, so that nobody has
to see them all by eye, and held against the model: a line without an edge is a lock that was missed."""

import copy
import hashlib
import itertools
import math

import numpy as np

from ..vision import pixels
from . import trace

SCALE = 3  # the drawing is enlarged so often; ink is two or three pixels wide
FAINT, CLEAR = 0.07, 0.16  # how much darker than around it a line is all along, and somewhere
SHORT = 14  # pixels; less is a glint or a lash
FULL = 0.72  # an ink line is so much darker than the hair it runs over, as a share of how bright that hair is


AROUND = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))


def within(mask, margin):
    """The part of the picture that holds the mask and `margin` pixels round it, as slices: what looks at one shape need
    not go through the whole picture."""
    out = []
    for axis in (1, 0):
        at = np.flatnonzero(mask.any(axis))
        out.append(slice(max(at[0] - margin, 0), at[-1] + margin + 1) if len(at) else slice(0, 0))
    return tuple(out)


def bones(mask):
    """The mask thinned to lines one pixel wide (Zhang and Suen). Whether a pixel goes depends on the eight round it, so
    after the first two rounds only the neighbours of what went are looked at again."""
    on = np.pad(mask, 1)
    edge = np.flatnonzero(on & ~pixels.shrunk(on, 1.5))
    beside = np.array([y * on.shape[1] + x for y, x in AROUND])  # from above clockwise
    on, todo, turn = on.ravel(), [edge, edge], 0
    while len(todo[0]) or len(todo[1]):
        at = todo[turn][on[todo[turn]]]
        p = on[at[:, None] + beside]
        count, steps = p.sum(1), (~p & np.roll(p, -1, 1)).sum(1)
        up, right, down, left = p[:, ::2].T
        if turn:
            free = ~(up & right & left) & ~(up & down & left)
        else:
            free = ~(up & right & down) & ~(right & down & left)
        at = at[(count >= 2) & (count <= 6) & (steps == 1) & free]
        on[at] = False
        near = np.unique(at[:, None] + beside)
        todo[turn], todo[1 - turn] = near, np.union1d(todo[1 - turn], near)
        turn = 1 - turn
    return on.reshape(mask.shape[0] + 2, -1)[1:-1, 1:-1]


def _spread(seed, mask):
    """All of `mask` that hangs together with the seed."""
    number, count = pixels.labels(mask, corners=True)
    keep = np.zeros(count + 1, bool)
    keep[number[seed & mask]] = True
    return keep[number]


def _walk(thin):
    """The lines of a skeleton, each as straight on as it can go: [[(row, column), ...], ...]."""
    left = {tuple(p) for p in np.argwhere(thin)}

    def beside(p):
        return [q for dy, dx in AROUND if (q := (p[0] + dy, p[1] + dx)) in left]

    def on(line):
        while found := beside(line[-1]):
            back = line[max(len(line) - 8, 0)]
            way = np.subtract(line[-1], back)
            size = np.linalg.norm(way)

            def bend(q, way=way, size=size, at=line[-1]):
                step = np.subtract(q, at)
                return 1.0 if not size else float(step @ way / size / np.linalg.norm(step))

            best = max(found, key=bend)
            if bend(best) < 0.2:
                return line
            left.discard(best)
            for q in found:  # corners of the same step
                if q != best and max(abs(q[0] - best[0]), abs(q[1] - best[1])) == 1 and bend(q) > 0.5:
                    left.discard(q)
            line.append(best)
        return line

    out = []
    ends = sorted(p for p in left if len(beside(p)) == 1)
    for start in [*ends, *sorted(left)]:  # what has an end first, then the rings
        if start not in left:
            continue
        left.discard(start)
        line = on([start])
        out.append(on(line[::-1]))
    return out


_KNOWN = {}  # the lines of the last few drawings: a drawing does not change while the hair is worked on


def lines(rgb, hair):
    """The ink lines on `hair` (a mask) from the longest to the shortest: [{"points": [[x, y], ...], "length",
    "strength"}], in pixels of the drawing."""
    key = hashlib.sha256(rgb.tobytes() + np.packbits(hair).tobytes() + repr(rgb.shape).encode()).digest()
    if key not in _KNOWN:
        while len(_KNOWN) >= 8:
            del _KNOWN[next(iter(_KNOWN))]
        _KNOWN[key] = _lines(rgb, hair)
    return copy.deepcopy(_KNOWN[key])


def strength(bright):
    """How much darker than around it full ink is on hair of that brightness. It is measured against the hair and not
    against the rest of the picture: a line is as strong in a large picture as in a small one, and on dark hair as on
    light. On hair that is nearly black the grain of the picture would pass for lines, hence the least."""
    return max(FULL * float(bright), 0.06)


def _lines(rgb, hair):
    if not hair.any():
        return []
    here = within(hair, 8)
    y0, x0 = here[0].start, here[1].start
    grey, hair = rgb[here].mean(-1), hair[here]
    flat = np.median(grey[hair])
    grey = np.where(
        hair, grey, np.minimum(grey, flat)
    )  # or the rim of dark hair is a line against the lighter paper
    dark = trace.ink(trace.enlarge(grey, SCALE), 1.6 * SCALE / 2, strength(flat))
    where = np.repeat(np.repeat(hair, SCALE, 0), SCALE, 1)
    faint = (dark > FAINT) & where
    thin = bones(_spread((dark > CLEAR) & where, faint))
    out = []
    for walk in _walk(thin):
        points = np.array(walk, float)
        size = np.linalg.norm(np.diff(points, axis=0), axis=1).sum() / SCALE if len(walk) > 1 else 0
        if size < SHORT:
            continue
        flat = trace.smooth(points[:, ::-1], 4)[::4] / SCALE + [x0, y0]
        full = float(np.mean([dark[p] for p in walk]))
        out.append({"points": flat.round(1).tolist(), "length": round(size, 1), "strength": round(full, 3)})
    return sorted(out, key=lambda x: -x["length"])


def on_hair(is_hair, reach=4):
    """The hair of a drawing together with the ink that runs through it, without its own rim against the paper."""
    return pixels.shrunk(pixels.grown(is_hair, reach), reach)


def edges(lock, depth, normal, step=1.5, turn=15.0):
    """Where the model would have an ink line: between two locks one of which lies on the other or that meet in a crease,
    and at the rim of the hair. `lock` is 0 where there is no hair; depth in pixels."""
    out = np.zeros(lock.shape, bool)
    flat = math.cos(math.radians(turn))
    for axis in (0, 1):
        low, high = [slice(None)] * 2, [slice(None)] * 2
        low[axis], high[axis] = slice(0, -1), slice(1, None)
        a, b = tuple(low), tuple(high)
        rim = (lock[a] > 0) != (lock[b] > 0)
        inside = (lock[a] > 0) & (lock[b] > 0)
        jump = np.abs(depth[a] - depth[b])
        bent = (normal[a] * normal[b]).sum(-1) < flat
        out[a] |= rim | (inside & ((jump > 3 * step) | ((lock[a] != lock[b]) & ((jump > step) | bent))))
    return out


def _runs(points, off, least):
    """Pieces of a line at least `least` long that are all `off`; a gap of a few points does not end one."""
    out, start, last = [], None, None
    for i, wrong in enumerate([*off, *[False] * 4]):
        if wrong:
            start, last = i if start is None else start, i
        elif start is not None and i - last > 3:
            part = points[start : last + 1]
            if len(part) > 1 and np.linalg.norm(np.diff(part, axis=0), axis=1).sum() >= least:
                out.append(part)
            start = None
    return out


def compare(drawn, model, hair, near=6, border=0.3, least=18):
    """(missed, extra, share). `drawn` are lines from `lines`, `model` the mask from `edges`, `hair` where the model has
    hair, all in the same pixels. `missed`: pieces of clear lines without an edge of the model within `near`: a lock that
    was not made, or not there. `extra`: edges of the model where the drawing has not even a faint line. `share` of the
    clear lines that the model has."""
    close, scope = pixels.grown(model, near), pixels.grown(hair, near)
    ink = np.zeros(model.shape, bool)
    missed, full, found = [], 0, 0
    for line in drawn:
        points = np.array(line["points"], float)
        x = np.clip(points[:, 0].round().astype(int), 0, model.shape[1] - 1)
        y = np.clip(points[:, 1].round().astype(int), 0, model.shape[0] - 1)
        ink[y, x] = True
        if line["strength"] < border:
            continue
        here = scope[y, x]
        full, found = full + here.sum(), found + (here & close[y, x]).sum()
        missed += [p.round().tolist() for p in _runs(points, here & ~close[y, x], least)]
    extra = model & ~pixels.grown(ink, near + 1)
    return missed, extra, float(found / max(full, 1))


FINE = 2  # parts are cut at twice the size of the drawing, so that thin points stay whole


def _drawn(found, shape, border):
    """The clear lines as a mask at FINE times the size."""
    out = np.zeros(shape, bool)
    for line in found:
        if line["strength"] < border:
            continue
        points = np.array(line["points"]) * FINE
        for a, b in itertools.pairwise(points):
            n = max(int(np.abs(b - a).max()) * 2, 1)
            at = (a + (b - a) * np.linspace(0, 1, n + 1)[:, None]).round().astype(int)
            out[np.clip(at[:, 1], 0, shape[0] - 1), np.clip(at[:, 0], 0, shape[1] - 1)] = True
    return out


def pieces(hair, found, border=0.2, cuts=(), gaps=(7, 5, 3.5, 2), least=60):
    """The hair cut into its locks along the clear ink lines: a picture of numbers from 1 on, 0 where no hair is, the
    largest first, at FINE times the size.

    Lines stop short of each other. So first everything near a line is taken away, far enough to close wide gaps: what
    still hangs together is the heart of a lock. Narrow locks get their heart when less is taken away. Then the hearts
    grow back until they meet. `cuts` are lines [[x, y], ...] added by hand where the drawing leaves two locks open to
    each other, as at the whorl."""
    mask = np.repeat(np.repeat(hair, FINE, 0), FINE, 1)
    ink = _drawn([*found, *({"strength": 1, "points": c} for c in cuts)], mask.shape, border)
    whole, here = np.zeros(mask.shape, int), within(mask, math.ceil(max(gaps)) + 1)
    mask, ink = mask[here], ink[here]
    out, count = np.zeros(mask.shape, int), 0
    free, edge = mask & ~ink, ink | ~mask  # a line that stops short of the outline is closed too
    for gap in gaps:
        core = free & ~pixels.grown(edge, gap)
        for patch in pixels.parts(core, least):
            if not out[patch].any():
                count += 1
                out[patch] = count
        out = _grow(out, core)
    out = _grow(out, free)
    out = _grow(out, mask)
    sizes = np.bincount(out.ravel(), minlength=count + 1)[1:]
    order = np.argsort(-sizes)
    number = np.zeros(count + 1, int)
    number[order + 1] = np.arange(1, count + 1)
    whole[here] = number[out]
    return whole


def _grow(numbers, mask):
    """Every number spreads over the mask, all at the same speed, until they meet. Only what was won last has anything
    new beside it."""
    out, wide = np.pad(numbers, 1).ravel(), mask.shape[1] + 2
    free = np.pad(mask, 1).ravel() & (out == 0)
    at = np.flatnonzero(out)
    while len(at):
        won = []
        for step in (1, -1, wide, -wide):
            to = at + step
            here = free[to]
            to, whose = to[here], out[at[here]]
            out[to], free[to] = whose, False
            won.append(to)
        at = np.concatenate(won)
    return out.reshape(-1, wide)[1:-1, 1:-1]


def spine(mask, root):
    """A lock from its root to its point: [{"middle": [x, y], "sides": [[x, y], [x, y]], "wide"}] in the pixels of the
    mask. Steps of equal way from the root, so a bent lock is followed round its bend. A mask without a pixel has none."""
    points = np.argwhere(mask)
    if not len(points):
        return []
    start = points[np.linalg.norm(points - np.asarray(root, float)[::-1], axis=1).argmin()]
    wide = mask.shape[1] + 2
    beside = np.array([y * wide + x for y, x in AROUND])
    free, way = np.pad(mask, 1).ravel(), np.full((mask.shape[0] + 2) * wide, -1)
    at = (start[0] + 1) * wide + start[1] + 1
    free[at], way[at] = False, 0
    won, step = [np.array([at])], 0
    while True:  # in turn over corners too and only straight on: a corner left out last time comes now
        ways = beside[::2] if step % 2 else beside
        to = np.unique(np.concatenate(won[-2:])[:, None] + ways)
        to = to[free[to]]
        if not len(to):
            break
        step += 1
        free[to], way[to] = False, step
        won.append(to)
    way = way.reshape(-1, wide)[1:-1, 1:-1][mask]
    out, before = [], None
    count = max(min(step // 6, 12), 2)
    for k in range(count + 1):
        at = step * k / count
        ring = points[(way >= max(at - 1, 0)) & (way <= at + 1)]
        middle = ring.mean(0)
        if before is None:
            ahead = points[(way > 0) & (way < max(step / count, 1.5))].mean(0) if step else middle
            along = ahead - middle
        else:
            along = middle - before
        across = np.array([-along[1], along[0]]) / (np.linalg.norm(along) + 1e-9)
        far = (ring - middle) @ across
        ends = [ring[far.argmin()], ring[far.argmax()]]
        out.append(
            {
                "middle": middle[::-1].round(1).tolist(),
                "sides": [e[::-1].tolist() for e in ends],
                "wide": round(float(np.ptp(far)), 1),
            }
        )
        before = middle
    return out
