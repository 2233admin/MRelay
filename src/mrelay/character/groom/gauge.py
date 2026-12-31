# SPDX-License-Identifier: GPL-3.0-only
"""One ruler for any head of hair, whoever made it: how many ends it has, how thick and how pointed they are, how many
strokes a drawing of it would have. Nothing to set, and no bpy, no window: a model takes about a second.

Every length is a share of the head, from the chin to the crown, so a game model in metres and one in centimetres can be
compared. `alike` lays two of them over each other: that is for marking a copy, never for making one.
"""

from __future__ import annotations

import re
import warnings

import numpy as np

from ...vision import raster

HAIR = re.compile(r"hair(?!.{0,3}(shadow|band|pin|clip|tie|acc|ornament|orna))|髪|髮|头发|頭髪", re.I)
FACE = (
    re.compile(r"face(?!.*shadow)|脸|顔|颜", re.I),
    re.compile(r"head|头|頭", re.I),
    re.compile(r"skin|肌", re.I),
)
NOT = re.compile(
    r"shadow|影|outline|描边|eye|iris|pupil|brow|眉|目|眼|mouth|口|舌|tongue|teeth|歯|牙|饰|飾", re.I
)
FINE = 200  # pixels to a head
BOX = (-1.3, -2.6, 1.3, 1.2)  # left, low, right, high of what is drawn, from the chin
STEP, FOLD = 0.012, 28.0  # a step in depth or a fold (degrees) that somebody would draw a line for
SLIP = 0.012  # lines this near to each other are the same line
TURNS = (0, 45, 90, 135, 180, 225, 270, 315)
# what five finished heads of hair have, by three makers, 6 000 to 30 000 triangles, long and short, straight and curled
# (measured 2026-12-31): the lowest and the highest
DONE = {
    "ends": (43, 200),
    "strokes by the crown": (6.6, 20.9),
    "strokes by the face": (13.0, 30.9),
    "strokes under the chin": (13.9, 32.9),
    "thick to wide at the tips": (0.33, 0.68),
}
VIEWS = {
    "front": (0, 0),
    "side": (90, 0),
    "back": (180, 0),
    "front 45": (45, 0),
    "back 45": (225, 0),
    "top": (0, 60),
}


# ---------------------------------------------------------------- finding it
def find(parts):
    """`parts`: (name, points, triangles, name of the material of every triangle). -> (hair, face), each points and
    triangles, standing up along z and looking along -y, in heads from the chin; and what was taken for what."""
    hair, faces, rest = [], [[] for _ in FACE], []
    for name, p, t, stuff in parts:
        for one in dict.fromkeys(stuff):
            mine = t[np.asarray(stuff) == one]
            if not NOT.search(one) and (HAIR.search(one) or (HAIR.search(name) and not FACE[0].search(one))):
                hair.append((name, one, p, mine))
                continue
            rest.append(p[np.unique(mine)])
            if not NOT.search(one + name):
                for rank, rule in zip(faces, FACE, strict=True):
                    if rule.search(one) or rule.search(name):
                        rank.append((name, one, p, mine))
                        break
    if not hair:
        raise ValueError(
            "no hair: no object and no material has hair, 髪 or 头发 in its name; name it with hair="
        )
    points = np.concatenate([p[np.unique(t)] for _, _, p, t in hair])
    low, high = points.min(0), points.max(0)

    def beside(p, t):  # a file may hold a second face somewhere else
        middle = p[np.unique(t)].mean(0)
        return ((middle > low) & (middle < high)).all()

    faces = [[f for f in rank if beside(f[2], f[3])] for rank in faces]
    face = next((f for f in faces if f), None)
    if not face:
        raise ValueError(
            "no face: no object and no material has face, 脸 or 顔 in its name; name it with face="
        )
    h, f = _join(hair), _join(face)
    # up: where the hair is, seen from everything else; forward: where the face is, seen from the hair
    off = h[0].mean(0) - np.concatenate(rest).mean(0)
    up = int(np.abs(off).argmax())
    flat = [k for k in range(3) if k != up]
    ahead = min(
        flat, key=lambda k: -_lopsided(f[0], k)
    )  # a face is the same left and right, not front and back
    way = _bare(f[0], h[0], ahead, up, 3 - ahead - up)
    turn = np.zeros((3, 3))
    turn[2, up] = np.sign(off[up])
    turn[1, ahead] = -way
    turn[0] = np.cross(turn[1], turn[2])
    hp, fp = h[0] @ turn.T, f[0] @ turn.T
    low, high = _chin(fp), _crown(hp, np.ptp(fp[:, 0]))
    middle = np.array([np.median(fp[:, 0]), (hp[:, 1].min() + hp[hp[:, 2] > low][:, 1].max()) / 2, low])
    told = {
        "hair": sorted({f"{n}|{m}" for n, m, _, _ in hair}),
        "face": sorted({f"{n}|{m}" for n, m, _, _ in face}),
        "head": round(float(high - low), 4),
    }
    return ((hp - middle) / (high - low), h[1]), ((fp - middle) / (high - low), f[1]), told


def _join(some):
    points, tris, many = [], [], 0
    for _, _, p, t in some:
        used, t = np.unique(t, return_inverse=True)
        points.append(p[used])
        tris.append(t.reshape(-1, 3) + many)
        many += len(used)
    return np.concatenate(points), np.concatenate(tris)


def _lopsided(p, side):
    """How unlike its own mirror image a face is across the axis `side`."""
    q = (p - (p.max(0) + p.min(0)) / 2) / np.ptp(p, 0).max()
    many = 24
    cell = np.clip(((q + 0.5) * many).astype(int), 0, many - 1)
    other = cell.copy()
    other[:, side] = np.clip(((0.5 - q[:, side]) * many).astype(int), 0, many - 1)
    here = {tuple(c) for c in cell.tolist()}
    there = {tuple(c) for c in other.tolist()}
    return 1 - len(here & there) / len(here | there)


def _bare(face, hair, ahead, up, side):
    """1 or -1: the way along `ahead` in which more of the face lies open. Behind a head there is hair."""
    middle, wide = np.median(face[:, side]), np.ptp(face[:, side])
    f, h = (p[np.abs(p[:, side] - middle) < 0.12 * wide] for p in (face, hair))
    rows = np.linspace(face[:, up].min(), face[:, up].max(), 40)
    seen = {1: 0, -1: 0}
    for z in rows:
        a = f[np.abs(f[:, up] - z) < 2 * (rows[1] - rows[0])][:, ahead]
        b = h[np.abs(h[:, up] - z) < 2 * (rows[1] - rows[0])][:, ahead]
        for way in seen:
            seen[way] += len(a) > 0 and (way * a).max() > (way * b).max(initial=-np.inf)
    if seen[1] == seen[-1]:
        return float(np.sign(np.median(face[:, ahead]) - np.median(hair[:, ahead])) or -1)
    return float(max(seen, key=seen.get))


def _chin(p):
    """How high the chin is. A face that goes on into a neck steps back under it."""
    mid = p[np.abs(p[:, 0] - np.median(p[:, 0])) < 0.12 * np.ptp(p[:, 0])]
    rows = np.linspace(p[:, 2].min(), p[:, 2].max(), 60)
    front = np.array([mid[np.abs(mid[:, 2] - z) < rows[1] - rows[0]][:, 1].min(initial=np.inf) for z in rows])
    nose = int(front.argmin())
    if not np.isfinite(front[nose]):
        return float(rows[0])
    deep = np.ptp(p[:, 1])
    for k in range(nose, -1, -1):
        if front[k] - front[nose] > 0.3 * deep and np.isfinite(front[k]):
            return float(rows[min(k + 1, nose)])
    return float(rows[0])


def _crown(p, face):
    """How high the hair is, without what sticks up out of it: where it is a quarter as wide as the face."""
    for z in np.linspace(p[:, 2].max(), p[:, 2].min(), 400):
        row = p[p[:, 2] > z]
        if len(row) > 8 and np.ptp(np.percentile(row[:, 0], [5, 95])) > 0.25 * face:
            return float(z)
    return float(p[:, 2].max())


# ---------------------------------------------------------------- the net
class Net:
    """Points that lie in one place are one point, however the file split them."""

    def __init__(self, points, tris):
        keys = np.round(np.asarray(points) / 2e-5).astype(np.int64)
        _, first, back = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        t = back.ravel()[tris]
        self.t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
        self.p = np.asarray(points, float)[first]
        e = np.sort(self.t[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1)
        self.e = np.unique(e, axis=0)
        both = np.concatenate([self.e, self.e[:, ::-1]])
        both = both[np.argsort(both[:, 0], kind="stable")]
        self.a, self.b = both[:, 0], both[:, 1]
        self.has, self.start = np.unique(self.a, return_index=True)
        self.far = np.linalg.norm(self.p[self.a] - self.p[self.b], axis=1)
        piece = np.arange(len(self.p))
        while True:
            new = piece.copy()
            new[self.has] = np.minimum(piece[self.has], np.minimum.reduceat(piece[self.b], self.start))
            new = new[new]
            if (new == piece).all():
                break
            piece = new
        self.piece = piece

    def spread(self, begin, most=np.inf):
        """The way along the net from where `begin` is 0."""
        d = np.asarray(begin, float).copy()
        for _ in range(4000):
            new = np.minimum(d[self.has], np.minimum.reduceat(d[self.b] + self.far, self.start))
            new = np.where(new > most, d[self.has], new)
            if (new == d[self.has]).all():
                break
            d[self.has] = new
        return d

    def ends(self):
        """The points where locks end: further from the top of their piece than everything beside them."""
        top = np.full(len(self.p), -np.inf)
        np.maximum.at(top, self.piece, self.p[:, 2])
        d = self.spread(np.where(self.p[:, 2] > top[self.piece] - 0.02, 0, np.inf))
        d[~np.isfinite(d)] = -1
        round_ = np.full(len(d), -np.inf)
        round_[self.has] = np.maximum.reduceat(d[self.b], self.start)
        out = []
        for i in np.flatnonzero((d >= round_) & (d > 0.12))[::1]:
            if not out or np.linalg.norm(self.p[out] - self.p[i], axis=1).min() > 0.02:
                out.append(int(i))
        return np.array(out, int)

    def tips(self):
        """Of every end: how wide and how thick the lock is 0.03, 0.06 and 0.12 of a head above it (nan: unknown)."""
        ends = self.ends()
        own = np.full(len(self.p), -1)
        d = np.full(len(self.p), np.inf)
        d[ends], own[ends] = 0, np.arange(len(ends))
        d = self.spread(d, 0.2)
        near = np.isfinite(d)
        if len(ends):
            q = np.flatnonzero(near)
            for part in np.array_split(q, max(1, len(q) // 4000)):
                gap = np.linalg.norm(self.p[part][:, None] - self.p[ends][None], axis=2)
                gap[self.piece[part][:, None] != self.piece[ends][None]] = np.inf
                own[part] = gap.argmin(1)
        size = np.full((len(ends), 3, 2), np.nan)
        for k in range(len(ends)):
            mine = np.flatnonzero(own == k)
            for j, at in enumerate((0.03, 0.06, 0.12)):
                ring = self.p[mine[np.abs(d[mine] - at) < 0.35 * at]]
                if len(ring) < 5:
                    continue
                along = ring.mean(0) - self.p[ends[k]]
                along /= np.linalg.norm(along) + 1e-12
                flat = ring - ring.mean(0)
                flat = flat - np.outer(flat @ along, along)
                _, _, axes = np.linalg.svd(flat, full_matrices=False)
                size[k, j] = np.ptp(flat @ axes[0]), np.ptp(flat @ axes[1])
        return ends, size


# ---------------------------------------------------------------- seeing it
def see(p, t, turn, pitch=0.0, fine=FINE):
    """(is there hair, how near, which way it faces as seen from there) for every pixel."""
    a, b = np.radians(turn), np.radians(pitch)
    right = np.array([np.cos(a), np.sin(a), 0])
    eye = np.array([np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), np.sin(b)])
    up = np.cross(eye, right)
    up = up if up[2] >= 0 else -up
    wide, tall = round((BOX[2] - BOX[0]) * fine), round((BOX[3] - BOX[1]) * fine)
    at = np.stack([(p @ right - BOX[0]) * fine, (BOX[3] - p @ up) * fine, p @ eye * -fine], 1)
    face, far = raster.frontmost(at[t], tall, wide)
    n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    n = np.where((n @ eye)[:, None] < 0, -n, n) @ np.stack([right, up, eye]).T
    seen = face >= 0
    return seen, np.where(seen, -far / fine, -9.0), np.where(seen[..., None], n[face], 0.0)


def strokes(seen, depth, normal):
    """Where a drawing of it has a line inside the hair."""
    out = np.zeros(seen.shape, bool)
    for axis in (0, 1):
        # what turns away from the eye falls off by itself: that is no step
        lean = np.abs(normal[..., 1 - axis]) / np.maximum(normal[..., 2], 0.05) / FINE
        lean = np.maximum(lean, np.roll(lean, 1, axis))
        near, over = np.roll(seen, 1, axis) & seen, np.roll(seen, 2, axis) & seen
        out |= near & (np.abs(np.roll(depth, 1, axis) - depth) > STEP + 1.5 * lean)
        out |= over & ((np.roll(normal, 2, axis) * normal).sum(2) < np.cos(np.radians(FOLD)))
    out[:2] = out[:, :2] = False
    return out


def _met(line, seen, band):
    """How many lines are crossed on the way across the hair, for one head of width."""
    row = slice(int((BOX[3] - band[1]) * FINE), int((BOX[3] - band[0]) * FINE))
    return (line[row, 1:] & ~line[row, :-1]).sum() / max(seen[row].sum() / FINE, 1e-9)


# ---------------------------------------------------------------- the numbers
def measure(p, t):
    net = Net(p, t)
    ends, size = net.tips()
    wide, thick = size[..., 0], size[..., 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a lock too coarse to tell
        solid = np.nanmedian(thick / np.maximum(wide, 1e-9), 0) if len(ends) else np.full(3, np.nan)
        width = np.nanmedian(wide, 0) if len(ends) else np.full(3, np.nan)
    line = []
    for turn in TURNS:
        seen, depth, normal = see(net.p, net.t, turn)
        s = strokes(seen, depth, normal)
        line.append([_met(s, seen, b) for b in ((0.45, 0.95), (0.0, 0.45), (-1.2, 0.0))])
    line = np.mean(line, 0)
    pieces = np.unique(net.piece[net.t[:, 0]])
    return {
        "triangles": len(net.t),
        "pieces": len(pieces),
        "ends": len(ends),
        "strokes": [round(float(x), 1) for x in line],  # by the crown, by the face, under the chin
        "tip_width": [round(float(x), 3) for x in width],  # 0.03, 0.06 and 0.12 above the end
        "tip_solid": [round(float(x), 2) for x in solid],  # thick / wide there
    }


def short(n):
    """Where hair with these numbers is outside of what finished hair has: [(what, its number, low, high)]."""
    have = dict(zip(DONE, (n["ends"], *n["strokes"], n["tip_solid"][1]), strict=True))
    return [
        (k, v, *DONE[k])
        for k, v in have.items()
        if np.isfinite(v)
        and not DONE[k][0] * 0.95 <= v <= DONE[k][1] * 1.05
        and (v or k != "strokes under the chin")  # short hair has nothing there
    ]


def alike(one, two):
    """How near `two` (points, triangles) comes to `one`, from six sides. The worst side counts, not the mean: a copy
    that is only right from the front is not right."""
    out = {}
    for name, (turn, pitch) in VIEWS.items():
        a, b = see(*one, turn, pitch), see(*two, turn, pitch)
        la, lb = strokes(*a), strokes(*b)
        both, any_ = (a[0] & b[0]).sum(), (a[0] | b[0]).sum()
        out[name] = {
            "outline": round(float(both / max(any_, 1)), 3),
            "found": round(_found(la, lb), 3),  # of its strokes, how many are there
            "extra": round(1 - _found(lb, la), 3),  # of the strokes there, how many it has not
        }
    ends = [n.p[n.ends()] for n in (Net(*one), Net(*two))]
    hit = _pairs(*ends)
    return {
        "worst": {
            "outline": min(v["outline"] for v in out.values()),
            "found": min(v["found"] for v in out.values()),
            "extra": max(v["extra"] for v in out.values()),
        },
        "ends_found": round(hit / max(len(ends[0]), 1), 2),
        "ends_extra": round(1 - hit / max(len(ends[1]), 1), 2),
        "views": out,
    }


def _run(line):
    """Which way the lines round every pixel run, 0 to pi."""

    def soft(x, times):
        for _ in range(times):
            x = (x + np.roll(x, 1, 0) + np.roll(x, -1, 0) + np.roll(x, 1, 1) + np.roll(x, -1, 1)) / 5
        return x

    y, x = np.gradient(soft(line.astype(float), 2))
    return 0.5 * np.arctan2(2 * soft(x * y, 3), soft(x * x, 3) - soft(y * y, 3)) + np.pi / 2


def _found(line, other):
    """The share of `line` that has a stroke of `other` beside it that runs the same way."""
    if not line.any():
        return 1.0
    reach, high, wide = round(SLIP * FINE), *line.shape
    y, x = np.nonzero(line)
    mine, ways, there = _run(line)[y, x], _run(other), np.zeros(len(y), bool)
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            if dy * dy + dx * dx <= reach * reach + 0.5:
                at = np.clip(y + dy, 0, high - 1), np.clip(x + dx, 0, wide - 1)
                off = np.abs((mine - ways[at] + np.pi / 2) % np.pi - np.pi / 2)
                there |= other[at] & (off < np.radians(25))
    return float(there.mean())


def _pairs(one, two, reach=0.06):
    if not len(one) or not len(two):
        return 0
    d = np.linalg.norm(one[:, None] - two[None], axis=2)
    hit = 0
    while d.min() < reach:
        i, j = np.unravel_index(d.argmin(), d.shape)
        d[i], d[:, j], hit = np.inf, np.inf, hit + 1
    return hit
