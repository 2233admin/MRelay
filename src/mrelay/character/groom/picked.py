# SPDX-License-Identifier: GPL-3.0-only
"""How many locks there are, how they run and where they end, read off the pictures of a character.

Nobody types a lock. Who looks at the pictures says only where a group of hair lies (`zone`) and where it springs from
(`root`); from there on it goes by itself:

  1. `Zone`    the strokes of the drawing give the way the hair runs; a tip is a place from which it goes no further;
               from every tip the way is followed back up to the root, and that is a lock;
  2. `Form`    the round body the hair lies on, from the outlines of two pictures;
  3. `settle`  a lock seen from the side and the same one seen from in front are paired by their order and the height of
               their tips: how far forward comes from one picture, how far out from the other, nothing is guessed;
  4. `weave`   the locks side by side as one net (`block.Net`): they share their edges from the root down to where they
               part, so it is one sheet with cuts and not a heap of strips.

Lengths are in heads, x to the character's left, y backwards, z up; pictures have y downwards. Only numpy."""

from __future__ import annotations

from functools import cmp_to_key

import numpy as np

INK = 0.35  # how dark a stroke is that a tip does not lie beyond
SIZE = 600  # pixels to a head at which a picture is read, whatever its own size


# ---------------------------------------------------------------- small tools
def soft(a, r, times=2):
    """A picture blurred by a box, a few times over."""
    for _ in range(times):
        for ax in (0, 1):
            n = a.shape[ax]
            wide = [np.take(a, [0], ax).repeat(r + 1, ax), a, np.take(a, [-1], ax).repeat(r, ax)]
            c = np.cumsum(np.concatenate(wide, ax), ax, dtype=float)
            a = (np.take(c, np.arange(n) + 2 * r + 1, ax) - np.take(c, np.arange(n), ax)) / (2 * r + 1)
    return a


def calm(a, r=2, times=2):
    """A line smoothed along itself; its ends stay."""
    a = np.array(a, float)
    r = min(r, (len(a) - 1) // 2)
    for _ in range(times if r else 0):
        q = np.concatenate([2 * a[:1] - a[r:0:-1], a, 2 * a[-1:] - a[-2 : -r - 2 : -1]])
        c = np.cumsum(np.concatenate([np.zeros_like(q[:1]), q]), 0)
        a = (c[2 * r + 1 :] - c[: -2 * r - 1]) / (2 * r + 1)
    return a


def ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def run(c):
    """How far along a line each of its points lies."""
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]


def along(c, s, want):
    return np.stack([np.interp(want, s, c[:, k]) for k in range(c.shape[1])], -1)


def swept(c, bend=1.1, most=9):
    """One sweep of a curve through points that shake: a cubic spline with as few handles as the turns it makes ask for
    (one more for every `bend` radians), its ends where they were. Smoothing point by point leaves the shaking of the
    longer waves in and shortens the hook at the end; this does neither."""
    c = np.asarray(c, float)
    s = run(c)
    if len(c) < 6 or s[-1] < 1e-9:
        return c
    t = s / s[-1]
    rough = calm(along(c, t, np.linspace(0, 1, 60)), 4, 3)
    way = _unit(np.diff(rough, axis=0))
    turn = np.arccos(np.clip((way[1:] * way[:-1]).sum(1), -1, 1)).sum()
    many = int(np.clip(4 + turn // bend, 4, most))
    base = _basis(t, many)
    ends = base[:, :1] * c[:1] + base[:, -1:] * c[-1:]
    inner = np.linalg.lstsq(base[:, 1:-1], c - ends, rcond=None)[0]
    return ends + base[:, 1:-1] @ inner


def _basis(t, many):
    """The cubic B-splines with `many` handles on 0..1, held at both ends."""
    knots = np.r_[[0.0] * 3, np.linspace(0, 1, many - 2), [1.0] * 3]
    t = np.clip(t, 0, 1 - 1e-12)[:, None]
    b = ((t >= knots[:-1]) & (t < knots[1:])).astype(float)
    for k in range(1, 4):
        lo, hi = knots[: -k - 1], knots[k + 1 :]
        a, z = knots[k:-1] - lo, hi - knots[1:-k]
        up = np.divide(t - lo, a, out=np.zeros((len(t), len(lo))), where=a > 0)
        down = np.divide(hi - t, z, out=np.zeros((len(t), len(lo))), where=z > 0)
        b = up * b[:, :-1] + down * b[:, 1:]
    return b


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def _pick(a, p):
    y = np.clip(np.round(p[..., 1]).astype(int), 0, a.shape[0] - 1)
    x = np.clip(np.round(p[..., 0]).astype(int), 0, a.shape[1] - 1)
    return a[y, x]


def inside(poly, shape):
    """The pixels inside a polygon."""
    p = np.asarray(poly, float)
    y, x = np.arange(shape[0])[:, None] + 0.5, np.arange(shape[1])[None] + 0.5
    out = np.zeros(shape, bool)
    for (x0, y0), (x1, y1) in zip(p, np.roll(p, -1, 0), strict=True):
        if y0 == y1:
            continue
        rows = ((y0 <= y) != (y1 <= y))[:, 0]
        out[rows] ^= x < (x0 + (y[rows] - y0) * (x1 - x0) / (y1 - y0))
    return out


def filled(mask):
    """Holes with hair all round them are hair too."""
    free, seen = ~mask, np.zeros_like(mask)
    seen[0], seen[-1], seen[:, 0], seen[:, -1] = free[0], free[-1], free[:, 0], free[:, -1]

    def sweep(s, ax, back):
        f = np.flip(free, ax) if back else free
        s = np.flip(s, ax) if back else s
        i = np.arange(s.shape[ax]).reshape((-1, 1) if ax == 0 else (1, -1))
        reached = np.maximum.accumulate(np.where(s, i, -1), ax)
        got = f & (reached > np.maximum.accumulate(np.where(f, -1, i), ax))
        return np.flip(got, ax) if back else got

    while True:
        now = seen
        for ax in (0, 1):
            for back in (False, True):
                now = now | sweep(now, ax, back)
        if now.sum() == seen.sum():
            return mask | (free & ~seen)
        seen = now


def resized(a, k):
    """A picture `k` times as large; made smaller, many pixels become one."""
    a = np.asarray(a, float)
    if k < 0.75:
        a = soft(a, max(1, round(0.5 / k)), 1)
    y, x = (np.clip((np.arange(round(n * k)) + 0.5) / k - 0.5, 0, n - 1.001) for n in a.shape[:2])
    i, j, u, v = y.astype(int), x.astype(int), (y % 1)[:, None, None], (x % 1)[None, :, None]
    return (a[i][:, j] * (1 - v) + a[i][:, j + 1] * v) * (1 - u) + (
        a[i + 1][:, j] * (1 - v) + a[i + 1][:, j + 1] * v
    ) * u


def coloured(rgb, hair, other):
    """The pixels nearer to a colour of the hair than to any other."""

    def near(colours):
        return np.min([np.linalg.norm(rgb - np.asarray(c, float), axis=2) for c in colours], 0)

    return near(hair) < near(other)


def inked(grey, hair, r=9, full=0.18):
    """How much of a stroke every pixel is, 0 to 1: darker than the hair around it. Only hair is compared with, so that a
    thin strand before a white sheet is not taken for a stroke."""
    much = soft(hair.astype(float), r)
    around = soft(np.where(hair, grey, 0.0), r) / np.maximum(much, 1e-3)
    out = np.clip((around - soft(grey, 1, 1)) / full, 0, 1)
    return np.where(much > 0.02, out, 0.0)


def patched(mask, most):
    """Small holes filled: a glint in the hair, not a face with hair round it."""
    holes = filled(mask) & ~mask
    return mask | (holes & ~opened(holes, most))


def grown(mask, r):
    """A mask grown by a disc of `r` pixels."""
    out, tall = mask.copy(), len(mask)
    for dy in range(-r, r + 1):
        wide = int((r * r + r - dy * dy) ** 0.5)
        row = np.zeros_like(mask)
        row[max(0, dy) : tall - max(0, -dy)] = mask[max(0, -dy) : tall - max(0, dy)]
        c = np.cumsum(np.pad(row, ((0, 0), (wide + 1, wide))), 1, dtype=int)
        out |= c[:, 2 * wide + 1 :] - c[:, : -2 * wide - 1] > 0
    return out


def opened(mask, r):
    """What of a mask a disc of `r` pixels can lie in."""
    return grown(~grown(~mask, r), r) & mask


# ---------------------------------------------------------------- one picture
class Eye:
    """A picture without perspective: from which side (0, 90, 180, 270 degrees), the pixel `middle` falls on, and how
    many pixels a head is."""

    def __init__(self, turn, x, y, px, middle=(0, 0, 0)):
        self.turn, self.x, self.y, self.px = round(turn) % 360, x, y, px
        self.middle = np.array(middle, float)
        if self.turn not in (0, 90, 180, 270):
            raise ValueError(f"读发束只认正面、侧面和背面的图，不认转了 {turn:g} 度的")

    def place(self, p):
        """Pixels -> (x from in front and behind, y from the sides), z."""
        p = np.asarray(p, float)
        off = (p[..., 0] - self.x) / self.px * (1 if self.turn in (0, 90) else -1)
        return self.middle[self.turn // 90 % 2] + off, self.middle[2] + (self.y - p[..., 1]) / self.px


def _flow(grey, mask, root):
    """The way the hair runs in every pixel, away from the root: along the strokes, by the clearest ones around."""
    gy, gx = np.gradient(soft(grey, 1, 1))
    gx, gy = gx * mask, gy * mask
    xx, yy, xy = (soft(q, 4) for q in (gx * gx, gy * gy, gx * gy))
    n = 1 / (xx + yy + 1e-5)
    c, s = -(xx - yy) * n, -2 * xy * n  # the doubled angle of the strokes
    size = np.hypot(xx - yy, 2 * xy)
    y, x = np.mgrid[: grey.shape[0], : grey.shape[1]]
    rx, ry = x - root[0], y - root[1]
    d = np.hypot(rx, ry) + 1e-6
    pc, ps = (rx**2 - ry**2) / d**2, 2 * rx * ry / d**2  # straight out from the root, where nothing is drawn
    w = mask * size / (size + 1e-5)
    c, s, w = (soft(q, 7, 3) for q in (c * w + 0.06 * pc * mask, s * w + 0.06 * ps * mask, w + 0.06 * mask))
    near = np.clip(1 - d / 40, 0, 1)
    c, s = c / (w + 1e-6) * (1 - near) + pc * near, s / (w + 1e-6) * (1 - near) + ps * near
    a = 0.5 * np.arctan2(s, c)
    vx, vy = np.cos(a), np.sin(a)
    f = np.where(vx * rx + vy * ry < 0, -1, 1)
    return vx * f, vy * f


def _back(flow, inward, starts, ways, root, step=2.0, most=3000):
    """From every tip up the hair to the root, all at once, setting out the way the tip points back. `inward`: the push
    that keeps a line in the middle of its lock and in the hair."""
    vx, vy = flow
    h, w = vx.shape
    p = np.array(starts, float)
    out, end = [p.copy()], np.full(len(p), most)
    last, live = np.array(ways, float), np.ones(len(p), bool)
    for k in range(most):
        x, y = np.round(p).astype(int).T
        live &= (x >= 0) & (x < w) & (y >= 0) & (y < h)
        end[~live] = np.minimum(end[~live], k)
        if not live.any():
            break
        x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
        d = -np.stack([vx[y, x], vy[y, x]], 1)
        d *= np.where((d * last).sum(1) < 0, -1, 1)[:, None]
        last = _unit(0.85 * last + 0.15 * d + np.stack([inward[0][y, x], inward[1][y, x]], 1))
        p = p + last * step * live[:, None]
        out.append(p.copy())
        live &= np.linalg.norm(p - root, axis=1) >= 8
        end[~live] = np.minimum(end[~live], k + 1)
    out = np.array(out)
    return [out[: max(e, 1) + 1, i] for i, e in enumerate(end)]


def edges(hair):
    """The outline of the hair as lines of points, longest first."""
    pad = np.pad(hair, 1)
    y, x = np.nonzero(pad)
    step = {}
    for dy, dx, a, b in (
        (-1, 0, (0, 0), (1, 0)),
        (0, 1, (1, 0), (1, 1)),
        (1, 0, (1, 1), (0, 1)),
        (0, -1, (0, 1), (0, 0)),
    ):
        bare = ~pad[y + dy, x + dx]
        for px, py in zip(x[bare].tolist(), y[bare].tolist(), strict=True):
            step.setdefault((px + a[0], py + a[1]), []).append((px + b[0], py + b[1]))
    out = []
    while step:
        at = next(iter(step))
        line = [at]
        while at in step:
            to = step[at].pop()
            if not step[at]:
                del step[at]
            at = to
            line.append(at)
        out.append(np.array(line, float) - 1)
    return sorted(out, key=len, reverse=True)


def points_of(free, arm, sharp=62.0):
    """The points hair runs out in: where the outline of what lies between the strokes turns round within `arm` pixels.
    It is the shape that tells, not how far down a place lies, so a tip that hooks back up is one too. Gives the places
    and the way each points back into the hair."""
    at, ways = [], []
    for line in edges(free):
        n = len(line)
        if n < 5 * arm:
            break
        line = np.concatenate([line[-4 * arm - 1 : -1], line, line[1 : 4 * arm]])
        c = calm(line, max(2, arm // 6), 2)
        i = np.arange(2 * arm, len(c) - 2 * arm)
        one, two = _unit(c[i - arm] - c[i]), _unit(c[i + arm] - c[i])
        angle = np.degrees(np.arccos(np.clip((one * two).sum(1), -1, 1)))
        far1, far2 = _unit(c[i - 2 * arm] - c[i]), _unit(c[i + 2 * arm] - c[i])
        angle = np.minimum(angle, 10 + np.degrees(np.arccos(np.clip((far1 * far2).sum(1), -1, 1))))
        way = _unit(one + two)
        inner = _pick(free, c[i] + way * arm * 0.6)
        angle = np.where(inner, angle, 180.0)
        for j in np.argsort(angle):
            if angle[j] > sharp:
                break
            if all(np.hypot(*(c[i[j]] - q)) > arm for q in at):
                at.append(c[i[j]])
                ways.append(way[j])
    return np.array(at).reshape(-1, 2), np.array(ways).reshape(-1, 2)


def _blunt(far, free, reach):
    """Places further from the root than all that can be reached around them without crossing a stroke: ends that fade
    out or are cut straight have no point."""
    g = np.where(free, far, -1.0)
    for _ in range(reach):
        n = g.copy()
        for ax in (0, 1):
            for s in (1, -1):
                n = np.maximum(n, np.roll(g, s, ax))
        g = np.where(free, n, -1.0)
    y, x = np.nonzero(free & (far >= g - 1e-9) & (far > 0))
    return np.stack([x, y], 1).astype(float)


class Zone:
    """The locks of one group of hair in one picture. `locks`: from left to right (pixels from root to tip, how far from
    the root each lies, how wide the lock is there)."""

    def __init__(self, rgb, zone, root, eye, hair, other, **more):
        opt = {
            "gap": 0.03,
            "tie": 0.12,
            "short": 0.18,
            "reach": 0.035,
            "whole": False,
            "blot": (),
            "broad": 0.09,
            "loose": 0.0,
            "hook": 0.2,
            "few": False,
        } | more
        poly = np.asarray(zone, float)
        low = np.maximum(poly.min(0) - 24, 0).astype(int)
        high = (poly.max(0) + 24).astype(int)
        rgb = np.asarray(rgb, float)[low[1] : high[1], low[0] : high[0], :3]
        if min(rgb.shape[:2]) < 16:
            raise ValueError("圈的范围在图外面，或太小")
        self.eye, self.off, self.root = eye, low.astype(float), np.asarray(root, float) - low
        self.k, self.few = SIZE / eye.px, opt["few"]
        if abs(self.k - 1) > 0.1:
            rgb = resized(rgb, self.k)
        else:
            self.k = 1.0
        self.root, px = self.root * self.k, eye.px * self.k
        grey, self.px = rgb.mean(2), px
        near = coloured(rgb, hair, other)
        self.ink = inked(grey, near)
        for b in opt["blot"]:  # a mark drawn on the hair is no stroke of it
            self.ink[inside((np.asarray(b, float) - low) * self.k, grey.shape)] = 0
        mask = near | (self.ink > 0.5)
        mask = (soft(mask.astype(float), 1, 1) > 0.5) & inside((poly - low) * self.k, grey.shape)
        self.mask = filled(mask) if opt["whole"] else patched(mask, round(0.03 * px))
        free = self.mask & (self.ink < INK)
        tips, ways = points_of(free, max(4, round(opt["reach"] * px)))
        y, x = np.mgrid[: grey.shape[0], : grey.shape[1]]
        off = np.hypot(x - self.root[0], y - self.root[1]) * self.mask
        for q in _blunt(off, free, round(0.035 * px)):
            if not len(tips) or np.hypot(*(tips - q).T).min() > 0.04 * px:
                tips, ways = np.vstack([tips, q]), np.vstack([ways, _unit(self.root - q)])
        far = np.linalg.norm(tips - self.root, axis=1)
        ok = far > opt["short"] * px
        tips, ways, far = tips[ok], ways[ok], far[ok]
        self.found = len(tips)
        self.start = eye.place(np.asarray(root, float))
        out = np.gradient(soft(self.mask.astype(float), 5) + 0.25 * soft(free.astype(float), 3))
        back = (
            _back(self.flow(grey), (2.0 * out[1], 2.0 * out[0]), tips + ways * 0.01 * px, ways, self.root)
            if len(tips)
            else []
        )
        got = self._kept(far, [np.concatenate([t[None], q]) for t, q in zip(tips, back, strict=True)], opt)
        self.locks = [(q / self.k, r / self.k, w / self.k) for q, r, w in got]

    def flow(self, grey):
        return _flow(grey, self.mask, self.root)

    def _kept(self, far, ways, opt):
        """Lines that do come from the root, the longer ones first; one that runs beside another is the same lock."""
        px, got = self.px, []
        for k in np.argsort(-far):
            q = ways[k]
            out = np.nonzero(~_pick(self.mask, q[4:]))[0]  # as far up as there is hair
            q = q[: out[0] + 4] if len(out) else q
            d = np.linalg.norm(q - self.root, axis=1)
            q = q[: int(d.argmin()) + 1]
            if d.max() > far[k] + opt["hook"] * px:  # it goes down first: the upper end of a gap, no tip
                continue
            if len(q) < 8 or d.min() > max(opt["tie"] * px, opt["loose"] * far[k]):
                continue
            if d.min() > 8:  # what is above is one with the rest: straight on to the root
                rest = np.linspace(0, 1, max(2, int(d.min() / 2)))[1:, None]
                q = np.concatenate([q, q[-1] * (1 - rest) + self.root * rest])
            q = q[::-1]
            r = run(q)
            if r[-1] > (1.45 if opt["few"] else 1.6) * far[k]:
                continue
            for oq, o in got:
                m = min(o[-1], r[-1]) * np.array([0.6, 0.8, 0.97])
                off = np.linalg.norm(along(q, r, m) - along(oq, o, m), axis=1)
                if off.max() < 0.35 * opt["gap"] * px or (
                    off.max() < opt["gap"] * px and abs(o[-1] - r[-1]) < 3 * opt["gap"] * px
                ):
                    break
            else:
                got.append((q, r))

        def left(a, b):
            m = min(a[1][-1], b[1][-1]) * 0.96
            p, q = along(*a, [m])[0] - self.root, along(*b, [m])[0] - self.root
            return -1 if p[0] * q[1] - p[1] * q[0] < 0 else 1

        got.sort(key=cmp_to_key(left))
        out = [self._wide(q, r, opt["broad"]) for q, r in got]
        return self._fewest(out) if opt["few"] else out

    def _fewest(self, locks, grid=100, upper=0.62):
        """As few locks as cover the hair: the one that covers most of what is still bare comes first, so the wide ones
        are taken before the stray hairs, and what only repeats another is not taken. The upper part is not counted,
        all lie on each other there."""
        k, spots = grid / self.px, []
        shape = tuple(int(n * k) + 2 for n in self.mask.shape)
        for q, r, w in locks:
            t = np.linspace(upper, 1, max(8, int((1 - upper) * r[-1] * k * 1.5))) * r[-1]
            c, wide = along(q, r, t), np.interp(t, r, w)
            way = _unit(np.gradient(c, axis=0))
            u = np.linspace(-0.5, 0.5, max(3, int(wide.max() * k * 1.5)))
            p = (
                c[:, None] + np.stack([way[:, 1], -way[:, 0]], 1)[:, None] * (wide[:, None] * u)[..., None]
            ) * k
            i = np.clip(p.astype(int), 0, [shape[1] - 1, shape[0] - 1])
            spots.append(np.unique(i[..., 1] * shape[1] + i[..., 0]))
        bare, keep, left = np.ones(shape[0] * shape[1], bool), [], set(range(len(locks)))
        while left:
            gain = {i: bare[spots[i]].sum() for i in left}
            i = max(gain, key=gain.get)
            if gain[i] < 8:
                break
            left.remove(i)
            if gain[i] > 0.4 * len(spots[i]):
                keep.append(i)
                bare[spots[i]] = False
        return [locks[i] for i in sorted(keep)]

    def _wide(self, q, r, broad):
        """How wide the lock is: out to the next stroke or the end of the hair, on both sides. A tip is where one of its
        edges ends, so what was followed is often that edge: the line is moved to the middle."""
        px = self.px
        way = _unit(np.gradient(calm(q, 6), axis=0))
        side = np.stack([way[:, 1], -way[:, 0]], 1)
        s, both = np.arange(1, broad * px), []
        for sign in (1, -1):
            spot = q[:, None] + sign * side[:, None] * s[None, :, None]
            stop = (_pick(self.ink, spot) > 0.45) | ~_pick(self.mask, spot)
            w = np.where(stop.any(1), stop.argmax(1) + 1, 0.6 * broad * px).astype(float)
            if broad > 0.1:  # a long ribbon: its width does not follow every stroke that crosses it
                w = calm(w, len(w) // 12, 3)
            both.append(calm(np.minimum(w, 2.5 + 0.62 * np.maximum(r[-1] - r, 0) ** 0.85), 4))
        if broad > 0.1:
            off = calm((both[0] - both[1]) / 2, len(q) // 12, 2) * ease(r / (0.3 * r[-1]))
            q = calm(q + side * off[:, None], len(q) // 24)
        return q, r, both[0] + both[1]


def outline(rgb, zone, eye, hair, other):
    """The first and the last column with hair, row by row, and the opening there is between them (a face)."""
    rows = int(
        np.clip(eye.px / 40, 2, 12)
    )  # as fine on a small drawing as on a large one, or its dome goes flat
    poly = np.asarray(zone, float)
    rgb = np.asarray(rgb, float)[..., :3]
    low = np.maximum(poly.min(0), 0).astype(int)
    high = np.minimum(poly.max(0) + 1, rgb.shape[1::-1]).astype(int)
    rgb = rgb[low[1] : high[1], low[0] : high[0]]

    near = coloured(rgb, hair, other)
    mask = (near | (inked(rgb.mean(2), near) > 0.5)) & inside(poly - low, rgb.shape[:2])
    mask = soft(mask.astype(float), 2, 1) > 0.6
    at, ends, gap = np.arange(0, len(mask), rows), [], []
    for row in at:
        h = np.nonzero(mask[row])[0]
        if len(h) < 5:
            ends.append((np.nan, np.nan))
            gap.append(0)
            continue
        ends.append((h[0], h[-1]))
        mid = (h[0] + h[-1]) // 2
        a, b = h[h <= mid], h[h >= mid]
        gap.append(min(mid - a[-1], b[0] - mid))
    ends = np.array(ends, float)
    good = np.isfinite(ends[:, 0])
    if good.sum() < 4:
        raise ValueError("圈的范围里认不出头发，看看头发和别的颜色点对了没有")
    first, last = np.nonzero(good)[0][[0, -1]]
    at, ends, gap = at[first : last + 1], ends[first : last + 1], np.array(gap, float)[first : last + 1]
    good = good[first : last + 1]
    i = np.arange(len(at))
    ends = np.stack([calm(np.interp(i, i[good], ends[good, k]), 3) for k in (0, 1)], 1)
    shut = np.nonzero(gap < 4)[0]  # the face is open from below up to the first row that is closed
    gap[: shut[-1] + 1 if len(shut) else 0] = 0
    return at + low[1], ends + low[0], calm(np.maximum.accumulate(gap), 6, 3)


# ---------------------------------------------------------------- the body it lies on
class Form:
    """A round body, level by level: from x0 to x1 and from y0 to y1 at the height z."""

    def __init__(self, z, x0, x1, y0, y1, n=2.3, bends=False):
        k = np.argsort(z)
        self.z, self.x0, self.x1, self.y0, self.y1 = (np.asarray(q, float)[k] for q in (z, x0, x1, y0, y1))
        self.n, self.bends, self.open = n, bends, None

    def at(self, z):
        return [np.interp(z, self.z, q) for q in (self.x0, self.x1, self.y0, self.y1)]

    def put(self, turn, u, z, edge=0.995):
        """The place on the side turned to the eye that is seen at `u` across and `z` up. `edge`: how far out it still
        follows the form round; hair seen at the very outline may hang anywhere, it does not run round to the other
        side because it touches it."""
        x0, x1, y0, y1 = self.at(z)
        sides, deep = ((x0, x1), (y0, y1)) if turn in (0, 180) else ((y0, y1), (x0, x1))
        t = np.clip(np.abs(u - (sides[0] + sides[1]) / 2) / ((sides[1] - sides[0]) / 2), 0, edge)
        v = (1 - t**self.n) ** (1 / self.n) * (deep[1] - deep[0]) / 2
        v = (deep[0] + deep[1]) / 2 + v * (1 if turn in (90, 180) else -1)
        return np.stack([u, v, z] if turn in (0, 180) else [v, u, z], -1)

    def way(self, p):
        """Straight out of the body."""
        x0, x1, y0, y1 = self.at(p[..., 2])
        half = np.stack([(x1 - x0) / 2, (y1 - y0) / 2], -1) + 1e-6
        q = (p[..., :2] - np.stack([(x0 + x1) / 2, (y0 + y1) / 2], -1)) / half
        g = _unit(np.sign(q) * np.abs(q) ** (self.n - 1) / half)

        def wide(z):
            a = self.at(z)
            return (a[1] - a[0] + a[3] - a[2]) / 4

        up = -(wide(p[..., 2] + 0.02) - wide(p[..., 2] - 0.02)) / 0.04
        return _unit(np.concatenate([g, np.clip(up, -1, 3)[..., None]], -1))

    def round(self, c):
        """How far round the body a piece of a line lies: 0 in front, 90 at x1."""
        x0, x1, y0, y1 = self.at(c[:, 2]) if self.bends else (self.x0, self.x1, self.y0, self.y1)
        u, v = c[:, 0] - np.mean((x0 + x1) / 2), c[:, 1] - np.mean((y0 + y1) / 2)
        if self.bends:
            u, v = (c[:, 0] - (x0 + x1) / 2) / (x1 - x0), (c[:, 1] - (y0 + y1) / 2) / (y1 - y0)
        return float(np.degrees(np.arctan2(u.mean(), -v.mean())))

    def ray(self, start, way):
        """From a place inside straight out to the skin."""
        way = _unit(way)
        lo, hi = np.zeros(way.shape[:-1]), np.full(way.shape[:-1], 3.0)
        for _ in range(30):
            m = (lo + hi) / 2
            p = start + way * m[..., None]
            x0, x1, y0, y1 = self.at(p[..., 2])
            u = np.abs(p[..., 0] - (x0 + x1) / 2) / ((x1 - x0) / 2 + 1e-6)
            v = np.abs(p[..., 1] - (y0 + y1) / 2) / ((y1 - y0) / 2 + 1e-6)
            out = (u**self.n + v**self.n > 1) | (p[..., 2] > self.z[-1]) | (p[..., 2] < self.z[0])
            lo, hi = np.where(out, lo, m), np.where(out, m, hi)
        return start + way * lo[..., None]


def body(front, side, back=None, n=2.3, **more):
    """The form from its outlines: `front`, `side` are (eye, rows, ends, gap); `back`: how far back it goes, [(z, y)],
    where the picture from the side does not show it."""
    (fe, fr, fx, gap), (se, sr, sx, _) = front, side
    x, z = fe.place(np.stack([fx, np.stack([fr, fr], 1)], -1))
    y, zs = se.place(np.stack([sx, np.stack([sr, sr], 1)], -1))
    z, x, order = z[:, 0], np.sort(x, 1), np.argsort(zs[:, 0])
    y = np.sort(y, 1)[order]
    y0, y1 = (np.interp(z, zs[order, 0], y[:, k]) for k in (0, 1))
    if back is not None:
        b = np.array(sorted(back), float)
        y1 = np.interp(z, b[:, 0], b[:, 1])
    gap = gap / fe.px
    half = np.maximum((x[:, 1] - x[:, 0]) / 2, 1e-6)
    # where the face lies open, the front edge seen from the side is as far out as the opening is wide
    u, b = np.clip(gap / half, 0, 0.93), (y1 - y0) / 2
    for _ in range(12):
        b = b / 2 + (y1 - b - y0) / (1 - u**n) ** (1 / n) / 2
    form = Form(z, x[:, 0], x[:, 1], calm(y1 - 2 * b, 6), y1, n, **more)
    form.open = (z[::-1], gap[::-1])
    return form


# ---------------------------------------------------------------- locks in space
def spline(c, s, want):
    """A smooth curve through every point: a natural cubic spline over the way `s`."""
    c, s = np.asarray(c, float), np.asarray(s, float)
    n, h = len(c), np.diff(s)
    if n < 3:
        return along(c, s, want)
    a, r = np.eye(n), np.zeros_like(c)
    for i in range(1, n - 1):
        a[i, i - 1 : i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        r[i] = 6 * ((c[i + 1] - c[i]) / h[i] - (c[i] - c[i - 1]) / h[i - 1])
    m = np.linalg.solve(a, r)
    i = np.clip(np.searchsorted(s, want, "right") - 1, 0, n - 2)
    g, d = h[i][:, None], (np.asarray(want) - s[i])[:, None]
    slope = (c[i + 1] - c[i]) / g - g * (2 * m[i] + m[i + 1]) / 6
    return c[i] + d * (slope + d * (m[i] / 2 + d * (m[i + 1] - m[i]) / (6 * g)))


class Lock:
    """The middle of a lock from its root to its tip, how wide it is along it, and how far round it hangs."""

    def __init__(self, line, wide, turn=0.0, view=""):
        self.line, self.far = np.asarray(line, float), run(np.asarray(line, float))
        self.wide = np.broadcast_to(np.asarray(wide, float), (len(self.line),)).copy()
        self.turn, self.view = turn, view

    @property
    def long(self):
        return float(self.far[-1])

    def moved(self, line, form):
        out = Lock(line, self.wide, 0, self.view)
        out.turn = form.round(out.line[len(line) * 45 // 100 : len(line) * 80 // 100])
        return out


def lifted(zone, form, view="", put=None):
    """The locks of a picture on the form (or wherever `put` puts them)."""
    out = []
    for q, r, w in zone.locks:
        t = np.linspace(0, r[-1], 80)
        u, z = zone.eye.place(along(q, r, t) + zone.off)
        line = calm(put(u, z) if put else form.put(zone.eye.turn, u, z))
        if zone.few:  # the curve of the whole lock, not of every pixel on the way
            line = swept(line)
        out.append(Lock(line, np.interp(t, r, w) / zone.eye.px, view=view).moved(line, form))
    return out


def _paired(side, front, skip=0.07):
    """Both in order, from the face backwards: which one is which, by the height of their tips."""
    n, m = len(side), len(front)
    cost, came = np.zeros((n + 1, m + 1)), np.zeros((n + 1, m + 1), int)
    cost[1:, 0], cost[0, 1:] = skip * np.arange(1, n + 1), skip * np.arange(1, m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            off = 2 * abs(side[i - 1].line[-1, 2] - front[j - 1].line[-1, 2])
            told = (cost[i - 1, j - 1] + off, cost[i - 1, j] + skip, cost[i, j - 1] + skip)
            came[i, j] = int(np.argmin(told))
            cost[i, j] = told[came[i, j]]
    i, j, out = n, m, []
    while i and j:
        if came[i, j] == 0:
            out.append((i - 1, j - 1))
        i, j = i - (came[i, j] != 2), j - (came[i, j] != 1)
    return out[::-1]


def settle(side, front, sign, form):
    """The locks seen from the side (`sign` 1: the character's left) get how far out they hang from the picture from in
    front. Gives them and how many were found in both pictures."""
    side = sorted(side, key=lambda k: k.line[-1, 1])
    front = [k for k in front if k.line[-1, 0] * sign > 0.12]
    pairs = _paired(side, sorted(front, key=lambda k: k.line[-1, 0] * sign))
    front = sorted(front, key=lambda k: k.line[-1, 0] * sign)
    t = np.linspace(0, 1, 40)
    off = np.full((len(side), 40), np.nan)
    for i, j in pairs:
        a, b = side[i], front[j].line
        c = along(a.line, a.far, t * a.long)
        top = a.line[0, 2] - 0.05
        z = np.where(c[:, 2] < top, top - (top - c[:, 2]) * (top - b[-1, 2]) / (top - a.line[-1, 2]), c[:, 2])
        fall = np.minimum.accumulate(b[:, 2]) - np.arange(len(b)) * 1e-7
        off[i] = (np.interp(z, fall[::-1], b[::-1, 0]) - c[:, 0]) * ease(t / 0.3)
    known = np.nonzero(np.isfinite(off[:, 0]))[0]
    if len(known):  # the ones between move with their neighbours
        off = np.stack([np.interp(np.arange(len(side)), known, off[known, k]) for k in range(40)], 1)
        wide = np.pad(off, ((1, 1), (0, 0)), "edge")
        off = calm((wide[:-2] / 4 + wide[1:-1] / 2 + wide[2:] / 4).T, 2, 1).T
    out = []
    for i, k in enumerate(side):
        line = k.line.copy()
        if len(known):
            line[:, 0] += np.interp(k.far / k.long, t, off[i])
        if form.open is not None:  # no hair where the picture from in front shows the face
            line[:, 0] = sign * np.maximum(sign * line[:, 0], np.interp(line[:, 2], *form.open))
            line = calm(line, 3)
        out.append(k.moved(line, form))
    return out, len(pairs)


def thin(locks, gap, ends):
    """Without those that run beside a longer one all the way."""
    keep = []
    for k in sorted(locks, key=lambda k: -k.long):
        for o in keep:
            t = np.linspace(0.35, 1, 12) * min(k.long, o.long)
            off = np.linalg.norm(along(k.line, k.far, t) - along(o.line, o.far, t), axis=1).max()
            tip = np.linalg.norm(k.line[-1] - o.line[-1])
            if (off < gap and tip < ends) or tip < 0.4 * ends:
                break
        else:
            keep.append(k)
    return keep


def filled_round(locks, form, most=26, limit=60):
    """Where there is none for more than `most` degrees, one is laid half way between its neighbours."""
    locks = sorted(locks, key=lambda k: k.turn)
    while 1 < len(locks) < limit:
        gaps = [(locks[(i + 1) % len(locks)].turn - k.turn) % 360 for i, k in enumerate(locks)]
        i = int(np.argmax(gaps))
        if gaps[i] <= most:
            break
        a, b = locks[i], locks[(i + 1) % len(locks)]
        one, turn = max(a, b, key=lambda k: k.long), np.radians(a.turn + gaps[i] / 2)
        z = one.line[:, 2]
        x0, x1, y0, y1 = form.at(z)
        line = np.stack(
            [(x0 + x1) / 2 + np.sin(turn) * (x1 - x0) / 2, (y0 + y1) / 2 - np.cos(turn) * (y1 - y0) / 2, z], 1
        )
        new = Lock(line, one.wide, float((np.degrees(turn) + 180) % 360 - 180))
        locks = sorted([*locks, new], key=lambda k: k.turn)
    return locks


def _in_order(locks, form, seam=-180.0):
    """Round the body from left to right, as they lie where both hang; counted from `seam` degrees."""

    def past(a, b):
        t = np.linspace(0.5, 0.95, 8) * min(a.long, b.long)
        one, two = form.round(along(a.line, a.far, t)), form.round(along(b.line, b.far, t))
        return (one - seam) % 360 > (two - seam) % 360

    out = sorted(locks, key=lambda k: (k.turn - seam) % 360)
    for _ in out:
        for i in range(len(out) - 1):
            if past(out[i], out[i + 1]):
                out[i], out[i + 1] = out[i + 1], out[i]
    return out


# ---------------------------------------------------------------- the net
class Sheet:
    """What `block.Net` is made from: for every lock its lines of points, how much it swells (a share of its width) and
    how far it stands out where it hangs free. `mirrored`: the same on the other side of the character."""

    def __init__(self, lines, points, swell, layer=None, thick=0.02):
        self.lines, self.points, self.thick = [np.asarray(q, int) for q in lines], np.asarray(points), thick
        self.swell, self.layer = [float(swell)] * len(lines), list(layer or [0.0] * len(lines))

    def mirrored(self, middle=0.0):
        out = Sheet([q[::-1] for q in self.lines[::-1]], self.points.copy(), 0, self.layer[::-1], self.thick)
        out.swell = self.swell[::-1]
        out.points[:, 0] = 2 * middle - out.points[:, 0]
        return out


def _part(a, b, off, wide, step, hold, widest, cling, keep, held):
    """Down to which row two neighbours hang together."""
    m = min(a.long, b.long)
    w = max(int((m - np.clip(0.3 * m, 0.08, hold)) / step), 2)
    first = max(2, int(keep * m / step), held)
    w = max(w, min(first, int((m - 0.08) / step)))
    first = min(first, w)
    far = np.nonzero(off[first : w + 1] > np.minimum(2.4 * widest, cling * wide[first : w + 1] + 0.02))[0]
    return min(w, int(far[0]) + first) if len(far) else w


def _bends(c):
    """The radius of the bend at every point of a line."""
    s = run(c)
    way = _unit(np.gradient(c, axis=0))
    turn = np.linalg.norm(np.gradient(way, axis=0), axis=1)
    return np.gradient(s) / np.maximum(turn, 1e-3)


def _spaced(k, start, step, turn):
    """Where the rows of a lock lie below `start`: every `step`, closer where it bends and towards its tip."""
    s = np.linspace(start, k.long, 80)
    way = _unit(np.gradient(along(k.line, k.far, s), axis=0))
    bend = np.r_[0, np.arccos(np.clip((way[1:] * way[:-1]).sum(1), -1, 1))]
    much = np.diff(s, prepend=start) / step * (0.7 + 0.8 * ((s - start) / max(k.long - start, 1e-6)) ** 2)
    much = np.cumsum(much + bend / np.radians(turn))
    many = max(3, round(much[-1]))
    return np.interp(np.linspace(0, much[-1], many + 1)[1:], much, s)


def weave(locks, form, **more):
    """One sheet of locks side by side. `closed`: it goes all the way round; `cling`: two part where they are further
    from each other than that many of their widths, but not above the share `keep` of their length; `hold`: they hang
    free at least that far from their tips."""
    opt = {"step": 0.05, "columns": 4, "swell": 0.22, "layer": 0.03, "closed": False, "thick": 0.02}
    opt |= {
        "widest": 0.15,
        "least": 0.028,
        "hold": 0.22,
        "cling": 9.0,
        "keep": 0.0,
        "lift": 0.0,
        "turn": 9.0,
        "seam": -180.0,
        "shut": 9.0,
        "full": 0.0,
        "told": None,  # the locks lie in order already, and hang together down to that height
    } | more
    if len(locks) < 3:
        raise ValueError(f"只读出 {len(locks)} 束，连不成一片；看看圈的范围和发根点对了没有")
    step, closed, told_at = opt["step"], opt["closed"], opt["told"]
    locks = locks if told_at is not None else _in_order(locks, form, opt["seam"])
    n, fused = len(locks), opt["cling"] > 5 and told_at is None
    levels = np.arange(int(max(k.long for k in locks) / step) + 2) * step + 0.012
    middle = np.array([along(k.line, k.far, levels) for k in locks])
    wide = np.array([np.clip(np.interp(levels, k.far, k.wide), opt["least"], opt["widest"]) for k in locks])
    edge, parts = np.empty((n + 1, *middle.shape[1:])), [0] * (n + 1)
    for e in range(0 if closed else 1, n):
        a, b = e - 1, e
        edge[e] = (middle[a] + middle[b]) / 2
        off = np.linalg.norm(middle[a] - middle[b], axis=1)
        above = np.nonzero(np.minimum(middle[a][:, 2], middle[b][:, 2]) > opt["shut"])[
            0
        ]  # no cut on the head
        held = int(above[-1]) if len(above) else 0
        told = (wide[a] + wide[b]) / 2
        parts[e] = _part(
            locks[a], locks[b], off, told, step, opt["hold"], opt["widest"], opt["cling"], opt["keep"], held
        )
        if told_at is not None:
            above = np.nonzero(np.minimum(middle[a][:, 2], middle[b][:, 2]) > told_at)[0]
            parts[e] = max(int(above[-1]) if len(above) else 1, 1)
    if closed:
        edge[n], parts[n] = edge[0], parts[0]
    else:
        for e, i, j in (
            (0, 0, 1),
            (n, n - 1, n - 2),
        ):  # half its own width further, not half way to a far neighbour
            out = middle[i] - middle[j]
            much = np.linalg.norm(out, axis=1, keepdims=True)
            edge[e] = middle[i] + out / np.maximum(much, 1e-6) * np.minimum(much, wide[i][:, None]) / 2
    longs = np.array([k.long for k in locks])
    across = np.linspace(0, 1, opt["columns"] + 1)
    points, lines, layer, shared = [], [], [], {}
    for i, k in enumerate(locks):
        low = max(parts[i], parts[i + 1])
        rows = [r for r in range(low + 1) if levels[r] < k.long - 0.05] or [0]
        last = levels[rows[-1]]
        hang = k.long - last
        at = np.r_[levels[rows], _spaced(k, last, step, opt["turn"])]
        c = along(k.line, k.far, at)
        side = _unit(np.cross(_unit(np.gradient(c, axis=0)), form.way(c)))
        if side[len(rows) - 1] @ (edge[i][rows[-1]] - c[len(rows) - 1]) < 0:
            side = -side
        begin = np.linalg.norm(edge[i][rows[-1]] - edge[i + 1][rows[-1]]) / 2
        own = np.clip(np.interp(at, k.far, k.wide), opt["least"], opt["widest"]) / 2
        if fused:
            own = np.clip(own, 0.4 * begin, 1.1 * begin)
        else:  # the net brings a free lock to its point; what was measured has that in it already
            own = own / np.maximum(1 - np.clip((at - last) / max(hang, 1e-6), 0, 1) ** 2.2, 0.3)
        t = np.clip((at - last) / max(hang, 1e-6), 0, 1)
        own = np.maximum(own, opt["full"] * begin * (1 - 0.3 * t))
        if opt["full"] and not fused:  # no wider than the bend leaves room for on its inner side
            own = np.minimum(own, calm(0.8 * _bends(c), 1, 1))
        t = ease(t * 1.6)
        half = begin * (1 - t) + own * t
        ends = []
        for sign, e in ((1, i), (-1, i + 1)):
            held = levels[1 if e in (0, n) and not closed else parts[e]]
            free = ease((at - held) / 0.12)[:, None]
            ends.append(along(edge[e], levels, at) * (1 - free) + (c + side * (sign * half)[:, None]) * free)
        p = ends[0][:, None] * (1 - across)[None, :, None] + ends[1][:, None] * across[None, :, None]
        bow = np.linalg.norm(ends[1] - ends[0], axis=1) ** 2 / 3.6  # the form is round between the two edges
        p = (
            p
            + form.way(p)
            * (bow[:, None] * 4 * across * (1 - across) + opt["lift"] * ease(at / 0.15)[:, None])[..., None]
        )
        mine = np.empty((opt["columns"] + 1, len(at)), int)
        for r in range(len(at)):
            for col in range(opt["columns"] + 1):
                key = None
                if r < len(rows) and col == 0 and (i or closed) and rows[r] <= parts[i]:
                    key = (i, rows[r])
                elif (
                    r < len(rows)
                    and col == opt["columns"]
                    and (i < n - 1 or closed)
                    and rows[r] <= parts[i + 1]
                ):
                    key = ((i + 1) % n, rows[r])
                if key not in shared or key is None:
                    points.append(p[r, col])
                    mine[col, r] = len(points) - 1
                    if key:
                        shared[key] = len(points) - 1
                else:
                    mine[col, r] = shared[key]
        lines.append(mine)
        layer.append(opt["layer"] * (1 - (k.long - longs.min()) / max(np.ptp(longs), 1e-6)))
    return Sheet(lines, points, opt["swell"], layer, opt["thick"])


def hood(locks, form, step=0.06, swell=0.035, thick=0.02):
    """Locks side by side, all round, that stay one sheet to the hem: hair drawn back to a tie, or what lies under other
    hair. One low fold for every lock."""
    t = np.linspace(0, 1, max(int(np.median([k.long for k in locks]) / step), 6))
    c = np.array([along(k.line, k.far, t * k.long) for k in locks])
    n, rows = len(locks), len(t)
    points = np.concatenate([(c + np.roll(c, 1, 0)) / 2, c]).reshape(-1, 3)
    at = np.arange(2 * n * rows).reshape(2 * n, rows)
    lines = [np.stack([at[i], at[n + i], at[(i + 1) % n]]) for i in range(n)]
    down, right = c[0, 1:] - c[0, :-1], c[1, 1:] - c[0, 1:]
    if (np.cross(down, right) * form.way(c[0, 1:])).sum() < 0:  # told the other way round
        lines = [q[::-1] for q in lines[::-1]]
    return Sheet(lines, points, swell, None, thick)


def tufts(locks, away, rows=11, swell=0.18, thick=0.03):
    """Locks each by itself: narrow where they spring from, pointed at the end. `away`: points -> the way they face."""
    lines, points = [], []
    for k in locks:
        t = np.linspace(0, 1, rows) ** 0.9
        c = calm(along(k.line, k.far, t * k.long), 1, 1)
        down = _unit(np.gradient(c, axis=0))
        out = away(c)
        out = _unit(out - down * (out * down).sum(1)[:, None])
        half = np.interp(t * k.long, k.far, k.wide) * np.minimum(0.45 + 1.6 * t, 1) / 2
        side = np.cross(out, down) * half[:, None]
        at = len(points) * rows + np.arange(3 * rows).reshape(3, rows)
        lines.append(at)
        points += [c - side, c, c + side]
    return Sheet(lines, np.concatenate(points), swell, None, thick)


# ---------------------------------------------------------------- groups of hair
def hanging(zones, back):
    """Hair that falls round the head from one place: a fringe with what hangs beside the face. `zones`: {view: Zone},
    with the outline of it, as {view: (zone, rows, ends, gap)}. Gives the sheet, and what was read."""
    if "front" not in zones or not {"left", "right"} & set(zones):
        raise ValueError("垂下来的头发要正面图和至少一张侧面图，深浅才有依据")
    side = zones.get("right") or zones["left"]
    form = body((zones["front"][0].eye, *zones["front"][1:]), (side[0].eye, *side[1:]), back)
    front = lifted(zones["front"][0], form, "front")
    said, beside, pairs = {"front": len(front)}, [], 0
    low, high = -180.0, 180.0
    for name, sign in (("right", 1), ("left", -1)):
        if name not in zones:
            continue
        seen = [k for k in lifted(zones[name][0], form, name) if abs(k.turn) >= 42]
        seen, both = settle(seen, front, sign, form)
        said[name], pairs = len(seen), pairs + both
        if seen:
            low, high = (low, min(k.turn for k in seen)) if sign > 0 else (max(k.turn for k in seen), high)
        beside += seen
    locks = thin([k for k in front if low + 3 < k.turn < high - 3] + beside, 0.026, 0.04)
    return weave(locks, form, lift=0.012), said | {"in both": pairs, "locks": len(locks)}


def tail(zones, sign=1):
    """A tail with its inside. The side turned to the body is in no picture: the outer one, mirrored in the tail."""
    side = "right" if sign > 0 else "left"
    if "front" not in zones or side not in zones:
        raise ValueError(f"马尾要正面图和 {side} 那张侧面图")
    form = body(
        (zones["front"][0].eye, *zones["front"][1:]),
        (zones[side][0].eye, *zones[side][1:]),
        None,
        2.0,
        bends=True,
    )
    form.open = None
    top = form.z[-1]
    tie = 0.12 + 0.88 * np.clip((top - form.z) / 0.37, 0, 1) ** 0.7  # it is gathered at the tie
    for a, b in (("x0", "x1"), ("y0", "y1")):
        lo, hi = getattr(form, a), getattr(form, b)
        setattr(form, a, (lo + hi) / 2 - (hi - lo) / 2 * tie)
        setattr(form, b, (lo + hi) / 2 + (hi - lo) / 2 * tie)
    seen, said = [], {}
    for name, (zone, *_) in zones.items():
        got = lifted(zone, form, name)
        middle = zone.eye.turn
        got = [k for k in got if abs((k.turn - middle + 180) % 360 - 180) < 52]
        said[name] = len(got)
        seen += got
    if not seen:
        raise ValueError("马尾里一束也没读出来，看看圈的范围和发根点对了没有")
    longest = max(k.long for k in seen)
    seen = [k for k in seen if k.long > 0.45 * longest]
    for k in [k for k in seen if abs(k.turn * sign - 90) < 50]:
        x0, x1, _, _ = form.at(k.line[:, 2])
        line = k.line.copy()
        line[:, 0] = x0 + x1 - line[:, 0]
        seen.append(k.moved(line, form))
    broad, stray = sorted_out(seen)
    locks = filled_round(thin(broad, 0.1, 0.16), form, 40)
    step = float(np.clip(longest / 24, 0.05, 0.16))
    outer = weave(
        locks,
        form,
        step=step,
        closed=True,
        widest=0.42,
        hold=0.5 * longest,
        cling=0.8,
        keep=0.22,
        full=0.7,
        columns=2,
        layer=0.03,
        thick=0.025,
        least=0.07,
    )
    out = [outer, _core(form)]
    if stray := thin(stray, 0.05, 0.1):
        for k in stray:  # above the locks, and into them at the root
            k.line = k.line + form.way(k.line) * (0.025 * ease(k.far / k.long / 0.3))[:, None]
        out.append(tufts(stray, form.way, 14, 0.12, 0.015))
    return out, said | {"locks": len(locks), "strays": len(stray)}


def _loose_form(zones, hold=1.0):
    """The body of hair that falls loose behind, from its outlines, and what was read from the side."""
    if "back" not in zones or not {"left", "right"} & set(zones):
        raise ValueError("披发要背面图和至少一张侧面图")
    side = zones.get("right") or zones["left"]
    form = body((zones["back"][0].eye, *zones["back"][1:]), (side[0].eye, *side[1:]), None, 2.2, bends=True)
    form.open = None
    # below the widest place only single tips are left of the outline, on one side or the other: it stays as wide
    form.x0 = np.minimum.accumulate(form.x0[::-1])[::-1]
    form.x1 = np.maximum.accumulate(form.x1[::-1])[::-1]
    form.y1 += hold * (np.maximum.accumulate(form.y1[::-1])[::-1] - form.y1)
    front = np.interp(form.z, *_front(side, form))
    head = np.minimum.accumulate(front[::-1])[
        ::-1
    ]  # on the head it goes as far forward as at the crown, whatever
    front += (head - front) * ease((form.z - 0.05) / 0.25)  # an ornament or an ear hides of it
    form.y0 = 2 * front - form.y1
    return form, side


def falling(zones, back=(90.0, 270.0)):
    """Long hair that falls loose behind: from the crown round the back from one side of the face to the other, one sheet
    above, wide locks below, stray hairs over them, and an inner layer that is the dark hair one sees beside the neck.
    `back`: from where to where round the head it lies, in degrees from the face; at its front edge, 90, it is widest."""
    form, side = _loose_form(zones)
    seen, said = [], {}
    for name, (zone, *_) in zones.items():
        if name == "front":
            continue
        got = [
            k
            for k in lifted(zone, form, name, _outer(form, zone.eye.turn))
            if abs((k.turn - zone.eye.turn + 180) % 360 - 180) < (70 if name == "back" else 50)
        ]
        said[name] = len(got)
        seen += got
        if name != "back" and not {"left", "right"} <= set(
            zones
        ):  # the other side is in no picture: the same mirrored
            for k in got:
                x0, x1, _, _ = form.at(k.line[:, 2])
                line = k.line.copy()
                line[:, 0] = x0 + x1 - line[:, 0]
                seen.append(k.moved(line, form))
    if len(seen) < 3:
        raise ValueError("披发里没读出几束，看看圈的范围和发根点对了没有")
    seen = [k for k in seen if back[0] - 8 <= k.turn % 360 <= back[1] + 8]
    longest = max(k.long for k in seen)
    broad, stray = sorted_out([k for k in seen if k.long > 0.35 * longest])
    crown = np.array(
        [zones["back"][0].start[0], side[0].start[0], (zones["back"][0].start[1] + side[0].start[1]) / 2]
    )
    for k in broad + stray:  # one turn round the back, not round the face, and all from the crown
        k.turn %= 360
        k.line = k.line + (crown - k.line[0]) * (1 - ease(k.far / 0.4))[:, None]
    locks = _bridged(thin(broad, 0.1, 0.14), form, *back)
    step = float(np.clip(longest / 24, 0.05, 0.14))
    outer = weave(
        locks,
        form,
        step=step,
        widest=0.5,
        hold=0.45 * longest,
        cling=1.3,
        keep=0.4,
        shut=0.1,
        full=1.35,
        columns=4,
        layer=0.03,
        thick=0.03,
        least=0.1,
        seam=0.0,
    )
    out = [outer, _lining(form, *back, locks)]
    if stray := thin(stray, 0.05, 0.1):
        for k in stray:
            k.line = k.line + form.way(k.line) * (0.03 * ease(k.far / k.long / 0.3))[:, None]
        out.append(tufts(stray, form.way, 14, 0.12, 0.015))
    return out, said | {"locks": len(locks), "strays": len(stray)}


FULL = 1.4  # the net draws a free lock together towards its tip; told is how wide it looks


def combed(zones, drawn, strays=(), apart=None, back=None, front=False):
    """Hair whose locks were told in the pictures, for hair that waves and crosses itself so that no reader of lines
    keeps the locks apart. One sheet from the crown down to the height `apart`; below it every lock swings as drawn, its
    depth from the outlines. drawn, strays: [(view, across, up, wide)], lowest first; what was drawn from one side only
    lies mirrored on the other. `front`: it hangs round the face, `back`: the line of the back of the head."""
    if front:
        if "front" not in zones or not {"left", "right"} & set(zones):
            raise ValueError("脸前的头发要正面图和至少一张侧面图的范围，深浅才有依据")
        side = zones.get("right") or zones["left"]
        form, seam = (
            body((zones["front"][0].eye, *zones["front"][1:]), (side[0].eye, *side[1:]), back),
            -180.0,
        )
        form.open = None
    else:
        (form, _), seam = _loose_form(zones, 0.4), 0.0
    apart = float(np.quantile(form.z, 0.45)) if apart is None else apart

    def laid(told):
        out = []
        for view, u, z, wide in told:
            eye = zones[view][0].eye
            points = np.stack([u, z, wide], 1)
            s = run(points[:, :2])
            fine = spline(points, s, np.linspace(0, s[-1], 90))
            line = form.put(eye.turn, fine[:, 0], fine[:, 1], 0.95 if eye.turn in (0, 180) else 0.75)
            k = Lock(line, np.maximum(FULL * fine[:, 2], 0.004), view=view)
            level = np.argmin(np.abs(k.line[:, 2] - apart))
            k.turn = (form.round(k.line[max(level - 3, 0) : level + 4]) - seam) % 360 + seam
            out.append(k)
            if view in ("left", "right") and not {"left", "right"} <= set(zones):
                x0, x1, _, _ = form.at(line[:, 2])
                other = Lock(np.stack([x0 + x1 - line[:, 0], line[:, 1], line[:, 2]], 1), k.wide, view=view)
                other.turn = (-k.turn - seam) % 360 + seam
                out.append(other)
        return out

    locks = laid(drawn)
    if len(locks) < 3:
        raise ValueError("至少要画三束")
    for i, k in enumerate(locks):  # those told later lie over the others
        free = ease((apart - k.line[:, 2]) / 0.25)
        k.line = k.line + form.way(k.line) * (0.012 * (i % 4) * free)[:, None]
    locks.sort(key=lambda k: k.turn)
    outer = weave(
        locks, form, step=0.05, widest=0.6, least=0.02, columns=4, thick=0.03, swell=0.12, layer=0.0, told=apart,
        shut=0.1, lift=0.012 if front else 0.0,
    )  # fmt: skip
    out = [outer, _lining(form, locks[0].turn, locks[-1].turn, locks, 13, 0.9, step=0.08, columns=3)]
    if loose := laid(strays):
        for k in loose:
            k.line = k.line + form.way(k.line) * (0.03 * ease(k.far / k.long / 0.3))[:, None]
        out.append(tufts(loose, form.way, 18, 0.12, 0.015))
    return out, {"locks": len(locks), "strays": len(loose)}


def _outer(form, turn):
    return lambda u, z: form.put(turn, u, z, 0.95 if turn == 180 else 0.75)


def _front(side, form):
    """How far forward the hair goes, level by level, as the picture from the side shows it: (z, y)."""
    (zone, rows, ends, _) = side
    y, z = zone.eye.place(np.stack([ends, np.stack([rows, rows], 1)], -1))
    k = np.argsort(z[:, 0])
    return z[k, 0], np.minimum(y.min(1)[k], np.interp(z[k, 0], form.z, form.y1) - 0.12)


def _bridged(locks, form, low, high, most=34):
    """Between `low` and `high` degrees nowhere without a lock for more than `most`."""
    locks = sorted(locks, key=lambda k: k.turn)
    while len(locks) < 60:
        at = np.array([low - most / 2, *(k.turn for k in locks), high + most / 2])
        i = int(np.argmax(np.diff(at)))
        if at[i + 1] - at[i] <= most:
            return locks
        near = [k for k in (locks[i - 1] if i else None, locks[i] if i < len(locks) else None) if k]
        one = max(near, key=lambda k: k.long)
        turn = (at[i] + at[i + 1]) / 2
        locks = sorted([*locks, _turned(one, form, turn)], key=lambda k: k.turn)
    return locks


def _turned(lock, form, turn):
    """The same lock at another place round the form."""
    z = lock.line[:, 2]
    x0, x1, y0, y1 = form.at(z)
    a = np.radians(turn)
    out = np.stack(
        [(x0 + x1) / 2 + np.sin(a) * (x1 - x0) / 2, (y0 + y1) / 2 - np.cos(a) * (y1 - y0) / 2, z], 1
    )
    out = Lock(out, lock.wide)
    out.turn = turn
    return out


def _lining(form, low, high, over, many=9, shrink=0.86, **more):
    """The inner layer of loose hair: a plain sheet a size smaller, everywhere a little shorter than what lies over it."""
    turns = np.linspace(low, high, many)
    deep = np.interp(turns, [k.turn for k in over], [k.line[0, 2] - k.line[:, 2].min() for k in over])
    locks = []
    for i, turn in enumerate(np.radians(turns)):
        z = np.linspace(form.z[-1] - 0.02, form.z[-1] - deep[i] * (0.86 if i % 2 else 0.72), 40)
        x0, x1, y0, y1 = form.at(z)
        small = shrink * (1 - 0.3 * np.linspace(0, 1, 40) ** 3) / 2
        x = (x0 + x1) / 2 + np.sin(turn) * (x1 - x0) * small
        k = Lock(np.stack([x, (y0 + y1) / 2 - np.cos(turn) * (y1 - y0) * small, z], 1), 0.2)
        k.turn = float(turns[i])
        locks.append(k)
    opt = {
        "step": 0.16,
        "columns": 2,
        "swell": 0.08,
        "layer": 0.0,
        "hold": 0.5,
        "widest": 0.4,
        "shut": 0.0,
    } | more
    return weave(locks, form, seam=low - 5.0, **opt)


def sorted_out(locks, stray=0.06):
    """The locks that carry the shape, and the stray hairs."""
    size = [np.percentile(k.wide[len(k.wide) * 4 // 10 : len(k.wide) * 95 // 100], 80) for k in locks]
    return [k for k, w in zip(locks, size, strict=True) if w >= stray], [
        k for k, w in zip(locks, size, strict=True) if w < stray
    ]


def _core(form, many=8, shrink=0.72):
    """The inner layer of a tail: a plain tube a size smaller that ends before the tips do."""
    z = np.linspace(form.z[-1], form.z[-1] - 0.55 * np.ptp(form.z), 40)
    x0, x1, y0, y1 = form.at(z)
    small = shrink * (1 - 0.75 * np.linspace(0, 1, 40) ** 3) / 2
    locks = []
    for turn in 2 * np.pi * np.arange(many) / many:
        x = (x0 + x1) / 2 + np.sin(turn) * (x1 - x0) * small
        locks.append(Lock(np.stack([x, (y0 + y1) / 2 - np.cos(turn) * (y1 - y0) * small, z], 1), 0.1))
    return hood(locks, form, step=0.2)


def drawn_back(skull, tie, hem, many=30, under=0.045):
    """One half of the hair that lies close to the head and is drawn to a tie at the side: from the tie to the parting,
    round the nape and up the hairline, one sheet. It is also what lies under the fringe, and is lower there."""
    heart = np.array(
        [np.mean((skull.x0 + skull.x1) / 2), np.mean((skull.y0 + skull.y1) / 2), np.mean(skull.z)]
    )
    side = 1 if tie[0] > heart[0] else -1
    hem = np.asarray(hem, float)  # nape to brow
    turn = np.arctan2(hem[:, 1] - heart[1], hem[:, 2] - heart[2])
    a, b = turn[-1], turn[0]  # over the head in the middle, from the brow to the nape
    deep = np.linspace(a, b if b > a else b + 2 * np.pi, 14)
    ridge = skull.ray(heart, np.stack([0 * deep, np.sin(deep), np.cos(deep)], 1))
    ridge[:, 0] = heart[0]
    rim = np.concatenate([ridge, hem])
    rim = np.concatenate([rim, rim[:1]])
    rim = along(rim, run(rim), np.linspace(0, run(rim)[-1], many + 1)[:-1])
    locks, a = [], _unit(np.asarray(tie, float) - heart)
    t = np.linspace(0.03, 1, 40)[:, None]
    for q in rim:
        b = _unit(q - heart)
        w = np.arccos(np.clip(a @ b, -0.999, 0.999))
        line = skull.ray(heart, (np.sin((1 - t) * w) * a + np.sin(t * w) * b) / np.sin(w))
        deeper = ease((heart[1] + 0.08 - line[:, 1]) / 0.25)
        locks.append(Lock(line - skull.way(line) * (under * deeper)[:, None], 0.1))
    return hood(locks[::side], skull)


def tuft(zones, tie, reach=0.3, sign=1):
    """What springs from a tie in all directions: a bun with loose ends. Seen from the side it stands further out the
    further it is from the tie; seen from in front and behind, further forward and back."""
    x, y, z = np.asarray(tie, float)

    def beside(u, h):
        r = np.hypot(u - y, h - z)
        out = reach * (1 - np.exp(-r / 0.16)) - 0.25 * np.maximum(r - 0.28, 0)
        return np.stack([x + sign * out, u, h], -1)

    def facing(way):
        def put(u, h):
            r = np.hypot(u - x, h - z)
            return np.stack([u, y + 0.05 + way * 0.13 * (1 - np.exp(-r / 0.12)), h], -1)

        return put

    round_ = Form([z - 2, z + 2], [x - 0.3] * 2, [x + 0.3] * 2, [y - 0.3] * 2, [y + 0.3] * 2)
    locks, said = [], {}
    for name, (zone, *_) in zones.items():
        put = beside if zone.eye.turn in (90, 270) else facing(-1 if zone.eye.turn == 0 else 1)
        got = lifted(zone, round_, name, put)
        said[name] = len(got)
        locks += got
    locks = thin(locks, 0.045, 0.06)
    hub = np.array([x + sign * 0.1, y + 0.03, z - 0.02]) - [sign * 0.12, 0, 0.03]

    def away(p):
        return _unit(p - hub)

    for i, k in enumerate(locks):
        k.line = k.line + away(k.line) * 0.014 * (i % 3)
        k.wide[:] = np.clip(np.percentile(k.wide, 85) * 1.35, 0.09, 0.17)
    if not locks:
        raise ValueError("发包里一束也没读出来，看看圈的范围和发根点对了没有")
    return tufts(locks, away), said | {"locks": len(locks)}
