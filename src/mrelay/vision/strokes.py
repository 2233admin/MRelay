# SPDX-License-Identifier: GPL-3.0-only
"""The lines of a painted picture as open curves, nothing filled: found, thinned, followed and joined.
And from a picture of how near things are, which side of a border lies over the other."""

from __future__ import annotations

import math

import numpy as np

TURN = 0.5  # the most a line turns from one step to the next, in radians
TURNS = np.linspace(-TURN, TURN, 9).tolist()


def blur(m, wide):
    k = np.exp(-((np.arange(-int(3 * wide) - 1, int(3 * wide) + 2) / wide) ** 2) / 2)
    k /= k.sum()
    r = len(k) // 2
    for ax in (0, 1):
        q = np.pad(np.moveaxis(m, ax, 0), ((r, r), (0, 0)), "edge")
        m = np.moveaxis(sum(v * q[i : i + m.shape[ax]] for i, v in enumerate(k)), 0, ax)
    return m


def larger(m, k):
    """`m` with k times as many pixels each way, straight in between."""
    for ax in (0, 1):
        n = m.shape[ax]
        at = np.clip((np.arange(n * k) + 0.5) / k - 0.5, 0, n - 1)
        i = np.minimum(at.astype(int), max(n - 2, 0))
        f = (at - i).reshape([-1 if a == ax else 1 for a in range(m.ndim)])
        m = np.take(m, i, ax) * (1 - f) + np.take(m, np.minimum(i + 1, n - 1), ax) * f
    return m


def inside(ring, shape):
    """The pixels inside a closed outline."""
    out, ring = np.zeros(shape, bool), np.asarray(ring, float)
    x = np.arange(shape[1])
    for (ax, ay), (bx, by) in zip(ring, np.roll(ring, -1, 0), strict=True):
        if ay == by:
            continue
        rows = np.arange(max(int(np.ceil(min(ay, by))), 0), min(int(np.ceil(max(ay, by))), shape[0]))
        out[rows] ^= x[None] >= (ax + (rows - ay) * (bx - ax) / (by - ay))[:, None]
    return out


def ridges(grey, wides=(1.6, 2.4, 3.6)):
    """(how much every pixel lies on a dark line, the way that line runs)."""
    best, way = np.zeros(grey.shape), np.zeros(grey.shape)
    for wide in wides:
        gy, gx = np.gradient(blur(grey, wide))
        yy, yx = np.gradient(gy)
        xx = np.gradient(gx, axis=1)
        c = np.hypot((xx - yy) / 2, yx)
        top, low = (xx + yy) / 2 + c, (xx + yy) / 2 - c
        v = np.where(top > 0, top - np.abs(low) / 2, 0) * wide**1.5
        more = v > best
        best[more] = v[more]
        way[more] = (0.5 * np.arctan2(2 * yx, xx - yy) + np.pi / 2)[more]
    return best, way


def _at(m, x, y):
    h, w = m.shape
    x, y = np.clip(x, 0, w - 1.001), np.clip(y, 0, h - 1.001)
    i, j = y.astype(int), x.astype(int)
    f, g = y - i, x - j
    return (m[i, j] * (1 - g) + m[i, j + 1] * g) * (1 - f) + (m[i + 1, j] * (1 - g) + m[i + 1, j + 1] * g) * f


def _crest(v, way):
    y, x = np.mgrid[: v.shape[0], : v.shape[1]]
    nx, ny = -np.sin(way), np.cos(way)
    return (v > 0) & (v >= _at(v, x + nx, y + ny)) & (v >= _at(v, x - nx, y - ny))


def _next(v, way, keep, x, y, t, low, high):
    """The best pixel to go on to, or None."""
    h, w = v.shape
    own = round(y), round(x)
    for r in (1.5, 2.5):
        best = None
        for d in TURNS:
            j, i = round(x + r * math.cos(t + d)), round(y + r * math.sin(t + d))
            if not (0 <= i < h and 0 <= j < w) or (i, j) == own or not keep[i, j]:
                continue
            here = float(v[i, j])
            if not here > low:
                continue
            bend = (float(way[i, j]) - t + math.pi / 2) % math.pi - math.pi / 2
            score = here / high - 1.2 * abs(d) - abs(bend)
            if abs(bend) < TURN + 0.1 and (best is None or score > best[0]):
                best = score, j, i, bend
        if best:
            return best[1:]
    return None


def _follow(v, way, keep, low, high, gap):
    used, out = np.zeros(v.shape, bool), []
    ys, xs = np.nonzero(keep & (v > high))
    for k in np.argsort(-v[ys, xs], kind="stable"):
        if used[ys[k], xs[k]]:
            continue
        ends = []
        for back in (0, np.pi):
            x, y, t, run, miss = float(xs[k]), float(ys[k]), float(way[ys[k], xs[k]]) + back, [], 0
            while miss < gap and len(run) < sum(v.shape):
                found = _next(v, way, keep, x, y, t, low, high)
                if found is None:
                    miss, x, y = miss + 1, x + math.cos(t), y + math.sin(t)
                    continue
                x, y, bend = found
                miss, t = 0, t + bend / 2
                run.append((x, y))
                if used[y, x]:
                    break
            ends.append(run)
        line = np.array(ends[1][::-1] + [(xs[k], ys[k])] + ends[0], float)
        for x, y in line.astype(int):
            used[max(y - 1, 0) : y + 2, max(x - 1, 0) : x + 2] = True
        if len(line) > 5:
            out.append(line)
    return out


def long(line):
    return float(np.hypot(*np.diff(line, axis=0).T).sum())


def even(line, step=4.0):
    """The line at even steps without the stairs of its pixels; its ends stay."""
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    s = np.linspace(0, d[-1], max(int(d[-1] / step), 3) + 1)
    q = np.stack([np.interp(s, d, line[:, i]) for i in (0, 1)], 1)
    if len(q) < 7:
        return q
    k = np.exp(-((np.arange(-5, 6) / 2) ** 2) / 2)
    e = np.vstack([2 * q[0] - q[5:0:-1], q, 2 * q[-1] - q[-2:-7:-1]])
    return np.stack([np.convolve(e[:, i], k / k.sum(), "valid") for i in (0, 1)], 1)


def _joined(lines, gap, turn=0.7):
    """Two lines become one where the end of one looks at the beginning of the other."""
    lines = list(lines)
    while True:
        ends = []
        for i, line in enumerate(lines):
            for far in (False, True):
                q = line if far else line[::-1]
                t = q[-1] - q[-1 - min(6, len(q) - 1)]
                ends.append((i, far, q[-1], t / (np.hypot(*t) + 1e-9)))
        if not ends:
            return lines
        at, to, best = np.array([e[2] for e in ends]), np.array([e[3] for e in ends]), None
        for a in range(len(ends)):
            d = at - at[a]
            r = np.hypot(*d.T)
            for b in np.flatnonzero((r < gap) & (np.arange(len(ends)) > a)):
                if ends[a][0] == ends[b][0]:
                    continue
                u = d[b] / r[b] if r[b] > 2 else to[a]
                off = np.arccos(np.clip(to[a] @ u, -1, 1)) + np.arccos(np.clip(-to[b] @ u, -1, 1))
                if off < turn and (best is None or off + 0.3 * r[b] / gap < best[0]):
                    best = off + 0.3 * r[b] / gap, a, b
        if best is None:
            return lines
        (i, far, *_), (j, end, *_) = ends[best[1]], ends[best[2]]
        whole = np.vstack([lines[i] if far else lines[i][::-1], lines[j][::-1] if end else lines[j]])
        lines = [q for n, q in enumerate(lines) if n not in (i, j)] + [whole]


def drawn(rgb, there, fine=0.5, size=None):
    """[(strength, points)] of the dark lines in a picture (0 to 1) inside `there`, the strongest first.
    `size`: how large what is looked at is in it, when that is not the whole picture."""
    size = size or max(there.shape)
    grey = 255 * rgb @ [0.35, 0.5, 0.15]
    v, way = ridges(grey)
    v = (
        v * 80 / np.maximum(blur(grey, 14), 30) * there
    )  # a line counts as much in a dark place as in a light one
    high = 7 - 6 * fine  # how dark against what is round it
    lines = _follow(v, way, _crest(v, way), high / 3, high, 7)
    lines = [even(q) for q in lines if long(q) > size / 45]
    lines = [even(q) for q in _joined(lines, size / 37) if long(q) > size / (12 + 18 * fine)]
    out = [(float(np.median(_at(v, *q.T))) / high, q) for q in lines]
    return sorted(out, key=lambda one: -one[0] * long(one[1]))


def step(near, line, there=None):
    """How much nearer the left of a line is than its right, at every point where that can be told. Half the
    slope on either side is taken out: with all of it in, a head that turns away looks like one lock over
    another; with all of it gone, a step the depth picture has smeared looks like a mere slope."""
    t = np.gradient(line, axis=0)
    t /= np.hypot(*t.T)[:, None] + 1e-9
    side = np.stack([-t[:, 1], t[:, 0]], 1)
    off = np.arange(15, 40, 3.0)
    edge = []
    ok = np.ones(len(line), bool)
    for s, room in zip((1, -1), there or (None, None), strict=True):
        x, y = np.moveaxis(line[:, None] + s * off[None, :, None] * side[:, None], 2, 0)
        z = _at(near, x, y)
        m = off - off.mean()
        edge.append(z.mean(1) - (z @ m) / (m @ m) * off.mean() / 2)
        if room is not None:
            ok &= _at(room.astype(float), x[:, 0], y[:, 0]) > 0.5
    return (edge[0] - edge[1])[ok]


def over(near, ring, own, other):
    """(share of the shared border where `own` lies on top, by how much, points seen), or None: no border."""
    line = even(np.vstack([ring, ring[:1]]).astype(float), 5)
    left = step(near, line, (own, other & ~own))
    right = -step(near, line, (other & ~own, own))
    all_ = np.r_[left, right]
    if len(all_) < 9:
        return None
    return float((all_ > 0).mean()), float(np.median(all_)), len(all_)


class Pull:
    """Draws rough lines onto what the picture shows. A line read off by eye is a few pixels out; the
    drawn one beside it is the way of least cost through a strip along it: on dark strokes and
    borders, without jumps."""

    def __init__(self, rgb):
        self.grey = blur(255 * rgb @ [0.35, 0.5, 0.15], 0.6)
        self.light = np.maximum(blur(self.grey, 14), 30) / 80
        soft = np.stack([blur(rgb[..., k] * 255, 1.0) for k in range(3)], -1)
        down, right = np.gradient(soft, axis=(0, 1))
        self.slope = (right / 40, down / 40)

    def __call__(self, line, reach, stiff=0.25):
        """(the line on the drawing, how sure every point of it is 0..1). Where nothing is drawn it stays."""
        p = even(np.asarray(line, float), 1.5)
        t = np.gradient(even(p, 1.5) if len(p) > 6 else p, axis=0)
        t = t[np.linspace(0, len(t) - 1, len(p)).round().astype(int)]
        t /= np.hypot(*t.T)[:, None] + 1e-9
        side = np.stack([-t[:, 1], t[:, 0]], 1)
        off = np.arange(-round(reach * 2), round(reach * 2) + 1) / 2.0
        x, y = np.moveaxis(p[:, None] + off[None, :, None] * side[:, None], 2, 0)
        inside = (x >= 0) & (y >= 0) & (x <= self.grey.shape[1] - 1) & (y <= self.grey.shape[0] - 1)
        # a stroke is darker than both its sides; a border, or a stroke that crosses this one, is not
        grey = lambda d: _at(self.grey, x + d * side[:, :1], y + d * side[:, 1:])  # noqa: E731
        ink = max((np.minimum(grey(d), grey(-d)) for d in (1.5, 3.0)), key=np.sum) - grey(0)
        ink = np.maximum(ink, 0) / _at(self.light, x, y) / 12
        across = sum(
            (_at(self.slope[0][..., k], x, y) * side[:, :1] + _at(self.slope[1][..., k], x, y) * side[:, 1:])
            ** 2
            for k in range(3)
        )
        sign = np.where(inside, np.maximum(ink, 0.6 * np.sqrt(across)), 0)
        sign = 1.5 * sign / (1 + sign)  # more is always better, but never without end
        cost = -sign + 0.12 * (off / max(reach, 1)) ** 2
        jump = stiff * (off[:, None] - off[None]) ** 2
        best, came = cost[0], []
        for row in cost[1:]:
            all_ = best[None] + jump
            came.append(all_.argmin(1))
            best = row + all_.min(1)
        at = [int(best.argmin())]
        for row in came[::-1]:
            at.append(int(row[at[-1]]))
        at = np.array(at[::-1])
        i = np.arange(len(p))
        a, b, c = (sign[i, np.clip(at + d, 0, len(off) - 1)] for d in (-1, 0, 1))
        bend = a - 2 * b + c
        fine = np.where(bend < -1e-6, np.clip((a - c) / (2 * np.minimum(bend, -1e-6)), -0.5, 0.5), 0) / 2
        move, sure = off[at] + fine, np.clip(sign[i, at], 0, 1)
        weight = sure + 0.02
        k = np.exp(-((np.arange(-4, 5) / 1.5) ** 2) / 2)
        soft = lambda v: np.convolve(np.pad(v, 4, "edge"), k / k.sum(), "valid")  # noqa: E731
        return p + (soft(move * weight) / soft(weight))[:, None] * side, sure
