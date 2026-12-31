# SPDX-License-Identifier: GPL-3.0-only
"""One drawn eye taken apart: iris, pupil, lights, lashes, white. No colour is known beforehand: everything
is told from the skin under the eye and from what stands beside it, so blue, gold and odd eyes read alike.
numpy only."""

from __future__ import annotations

import numpy as np

from . import arcs, lids, pixels, see
from .strokes import blur

SIDE = 480  # pixels of the enlarged, upright picture of one eye
REACH = 0.42  # half of that picture, in distances between the eyes
RAYS = 180
FAR, RAISED = 0.56, 0.3  # the same for the picture that has the brow in it, and how much higher it lies


def _cubic(t):
    """Weights of the four pixels around a place, for a curve that passes through all of them."""
    return np.stack(
        [
            ((-0.5 * t + 1.0) * t - 0.5) * t,
            (1.5 * t - 2.5) * t * t + 1.0,
            ((-1.5 * t + 2.0) * t + 0.5) * t,
            (0.5 * t - 0.5) * t * t,
        ]
    )


def sample(p, x, y):
    """The picture between its pixels; outside it goes on as at the border."""
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    u, v = _cubic(x - i), _cubic(y - j)
    out = 0.0
    for b in range(4):
        row = np.clip(j + b - 1, 0, p.shape[0] - 1)
        for a in range(4):
            out = out + p[row, np.clip(i + a - 1, 0, p.shape[1] - 1)] * (u[a] * v[b])[..., None]
    return out


class Upright:
    """The eye enlarged and turned so that the head stands straight; `back` says where a place really is."""

    def __init__(self, rgb, at, turn, apart, reach=REACH, raised=0.0):
        self.at, self.apart = np.asarray(at, float), float(apart)
        self.k = SIDE / (2 * reach * apart)  # enlarged pixels to one of the picture
        c, s = np.cos(turn), np.sin(turn)
        self.turn = np.array([[c, s], [-s, c]])  # rows: rightwards and downwards of the head
        self.at = self.at - raised * apart * self.turn[1]
        y, x = np.indices((SIDE, SIDE)) + 0.5
        put = self.back(np.stack([x, y], -1))
        self.rgb = np.clip(sample(rgb, put[..., 0], put[..., 1]), 0, 1)

    def back(self, p):
        return (np.asarray(p, float) - SIDE / 2) / self.k @ self.turn + self.at

    def ahead(self, p):
        """The way there: a place of the picture in this one."""
        return (np.asarray(p, float) - self.at) @ self.turn.T * self.k + SIDE / 2


def _skin(lab):
    """The colour under the eye, where neither hair nor lashes are: what is there most."""
    low = lab[int(SIDE * 0.72) : int(SIDE * 0.95), int(SIDE * 0.3) : int(SIDE * 0.7)].reshape(-1, 3)
    m = np.median(low, 0)
    for _ in range(4):
        near = np.linalg.norm(low - m, axis=1)
        m = np.median(low[near <= max(np.median(near), 1e-4)], 0)
    return m


def _ring(lab, skin, middle, wide):
    """The visible outline of the iris: the closed line round `middle` along which what lies outside looks
    like skin, white or ink and what lies inside does not, and the colour changes most."""
    a = np.arange(RAYS) * 2 * np.pi / RAYS
    r = np.arange(int(wide * 0.26), int(wide * 0.85))
    x, y = middle[0] + np.cos(a)[:, None] * r, middle[1] + np.sin(a)[:, None] * r
    soft = np.dstack([blur(lab[..., i], wide * 0.02) for i in range(3)])
    d = max(wide * 0.035, 1.5)

    def look(off):
        u = np.clip((x + off * np.cos(a)[:, None]).round().astype(int), 0, SIDE - 1)
        v = np.clip((y + off * np.sin(a)[:, None]).round().astype(int), 0, SIDE - 1)
        return soft[v, u]

    inner, outer = look(-d), look(d)
    change = np.linalg.norm(outer - inner, axis=2)
    dark = np.percentile(lab[..., 0], 2)

    def plain(c):
        """How much a colour is skin or white: light, and with no more colour than the skin has."""
        light = np.clip((c[..., 0] - skin[0] + 0.16) / 0.1, 0, 1)
        grey = np.hypot(c[..., 1], c[..., 2])
        own = np.linalg.norm(c - skin, axis=-1)
        return light * np.maximum(np.clip((0.05 - grey) / 0.025, 0, 1), np.clip((0.09 - own) / 0.05, 0, 1))

    def ink(c):
        return np.clip((dark + 0.32 * (skin[0] - dark) - c[..., 0]) / (0.12 * (skin[0] - dark)), 0, 1)

    gain = (
        np.minimum(change / 0.12, 1.5) + 1.1 * np.maximum(plain(outer), 0.8 * ink(outer)) - 1.3 * plain(inner)
    )
    # what has been passed on the way out may not be skin already
    over = (ink(inner) > 0.5) & (np.sin(a)[:, None] * r < -0.2 * wide)  # the lashes, seen from below
    passed = np.cumsum((plain(inner) > 0.6) | over, 1) / (wide * 0.12)
    gain -= np.minimum(passed, 2.0) + 0.5 * np.abs(r / (wide * 0.5) - 1)
    steps = max(2, round(wide * 0.022))
    best = None
    for _ in range(2):  # the second time round starts where the first one ended, so the line closes
        total = gain[0].copy() if best is None else gain[0] - 0.2 * np.abs(r - r[best[0]])
        came = np.zeros((RAYS, len(r)), int)
        for i in range(1, RAYS):
            pad = np.pad(total, steps, constant_values=-1e9)
            choice = np.stack([pad[j : j + len(r)] - 0.05 * abs(j - steps) for j in range(2 * steps + 1)])
            came[i] = choice.argmax(0) - steps
            total = choice.max(0) + gain[i]
        if best is not None:
            total = total - 0.2 * np.abs(r - r[best[0]])
        at = np.zeros(RAYS, int)
        at[-1] = int(total.argmax())
        for i in range(RAYS - 1, 0, -1):
            at[i - 1] = np.clip(at[i] + came[i, at[i]], 0, len(r) - 1)
        best = at
    far = r[best].astype(float)
    far = np.convolve(np.r_[far[-3:], far, far[:3]], np.ones(7) / 7, "valid")
    sure = float(np.clip(gain[np.arange(RAYS), best], 0, 2).mean() / 2)
    return np.stack([middle[0] + np.cos(a) * far, middle[1] + np.sin(a) * far], 1), sure


def _filled(ring):
    """Everything inside a closed line."""
    y, x = np.indices((SIDE, SIDE))
    inside = np.zeros((SIDE, SIDE), bool)
    for (x0, y0), (x1, y1) in zip(ring, np.roll(ring, -1, 0), strict=True):
        if y0 != y1:
            inside ^= ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
    return inside


def _nearest(mask, x, y):
    """The piece of a mask at a place, or the one closest to it."""
    number = pixels.labels(mask)[0]
    v, u = np.nonzero(number)
    if not len(v):
        return np.zeros_like(mask)
    i = np.argmin(np.hypot(u - x, v - y))
    return number == number[v[i], u[i]]


def _pupil(light, iris, wide):
    """What is darker than the rest of its own row near the middle: the shade of the lid lies on whole rows
    and does not count."""
    v, u = np.nonzero(iris)
    mid, top, low = (u.min() + u.max()) / 2, v.min(), v.max()
    rows = np.full(SIDE, np.nan)
    for y in range(top, low + 1):
        at = np.flatnonzero(iris[y])
        if len(at) > wide * 0.3:
            rows[y] = np.percentile(light[y, at], 55)
    have = np.flatnonzero(~np.isnan(rows))
    if not len(have):
        return None
    rows = blur(np.repeat(np.interp(np.arange(SIDE), have, rows[have])[:, None], 3, 1), wide * 0.03)[:, 1]
    down = blur(np.where(iris, rows[:, None] - light, 0), wide * 0.015)
    y, x = np.indices(light.shape)
    zone = pixels.shrunk(iris, int(wide * 0.06)) & (np.abs(x - mid) < wide * 0.17)
    zone &= (y > top + 0.12 * (low - top)) & (y < top + 0.85 * (low - top))
    if not zone.any() or down[zone].max() < 0.025:
        return None
    peak = np.unravel_index(np.where(zone, down, -1).argmax(), down.shape)
    got, was = None, 0
    for part in np.arange(0.8, 0.28, -0.04):  # it grows until it spills
        piece = pixels.labels((down > part * down[peak]) & iris)[0]
        piece = piece == piece[peak]
        n = piece.sum()
        if (
            n > 0.1 * wide**2
            or np.ptp(np.nonzero(piece)[1]) > 0.38 * wide
            or (was > 0.006 * wide**2 and n > 1.5 * was)
        ):
            break
        got, was = piece, n
    return None if got is None or was < 0.002 * wide**2 else pixels.solid(got)


def _spread(mask):
    """Centre, half width and half height of a piece as if it were an ellipse."""
    y, x = np.nonzero(mask)
    return [float(x.mean() + 0.5), float(y.mean() + 0.5)], [float(2 * x.std()), float(2 * y.std())]


def read(rgb, at, turn, apart, iris=0.3, outer=0):
    """One eye. `at`: about where its pupil is; `turn`: how the head leans; `apart`: distance of the eyes;
    `iris`: about how wide it is in those. (what was found in pixels of the picture, the enlarged picture,
    {part: mask})."""
    up = Upright(rgb, at, turn, apart)
    lab = see.oklab(up.rgb)
    skin = _skin(lab)
    wide, middle = iris * apart * up.k, np.array([SIDE / 2, SIDE / 2])
    for _ in range(3):  # the place that was pointed at need not be the middle
        ring, sure = _ring(lab, skin, middle, wide)
        middle = (ring.min(0) + ring.max(0)) / 2
        wide = float(np.clip(np.ptp(ring[:, 0]), 0.6 * iris * apart * up.k, 1.6 * iris * apart * up.k))
    body = _filled(ring)
    light = lab[..., 0]
    y, x = np.indices(light.shape)
    dark = np.percentile(light, 2)
    top = ring[:, 1].min()
    # lashes: the ink that hangs together over the iris
    ink = (light < dark + 0.42 * (skin[0] - dark)) & ~pixels.shrunk(body, 2)
    ink &= (
        (np.abs(x - middle[0]) < 1.25 * wide) & (y > top - 0.55 * wide) & (y < ring[:, 1].max() + 0.2 * wide)
    )
    number = pixels.labels(ink)[0]
    over = number[
        max(int(top - 0.3 * wide), 0) : int(top + 0.15 * wide),
        int(middle[0] - 0.4 * wide) : int(middle[0] + 0.4 * wide),
    ]
    count = np.bincount(over[over > 0])
    lash = number == count.argmax() if len(count) else np.zeros_like(ink)
    # where the ink is thin for good it is the outline of the hair that runs into the lashes
    everything = lash
    number = pixels.labels(pixels.shrunk(lash, max(1, int(0.03 * wide))))[0]
    near = np.abs(x - middle[0]) < 0.45 * wide
    count = np.bincount(number[near & (number > 0)])
    if len(count):
        lash = lash & pixels.grown(number == count.argmax(), 0.16 * wide)
    # the dark rim down the sides of the iris is not a lash
    rim = pixels.grown(body, 0.09 * wide) & (y > top + 0.2 * np.ptp(ring[:, 1]))
    lash &= ~rim
    # white: pale, beside the iris and under the lashes, closer to its own colour than to the skin's
    grey = np.hypot(lab[..., 1], lab[..., 2])
    like = (lab[..., 1] * skin[1] + lab[..., 2] * skin[2]) / (skin[1] ** 2 + skin[2] ** 2 + 1e-9)
    # as warm as skin it can still be white in the shade of the lid: then it is darker than skin
    pale = (like < 0.62) | ((light < skin[0] - 0.05) & (grey < 0.045))
    pale &= (light > skin[0] - 0.32) & (grey < 0.06) & ~body & ~lash
    line = np.full(SIDE, SIDE)
    for c in range(SIDE):
        edge = np.flatnonzero(np.diff(np.r_[0, lash[:, c].astype(int), 0]))
        runs = [b for a, b in zip(edge[::2], edge[1::2], strict=True) if b - a > 0.02 * wide]
        if runs:
            line[c] = runs[0]
    # the lower lid is hardly ever drawn: it swings from the ends of the lashes to under the iris
    held = np.flatnonzero(line < SIDE)
    under = np.full(SIDE, -1.0)
    if len(held):
        low = ring[:, 1].max()
        for side in (held[held <= middle[0]], held[held > middle[0]][::-1]):
            if len(side):
                far = np.clip((side - side[0]) / (middle[0] - side[0] + 1e-6), 0, 1)
                under[side] = (
                    line[side[0]] + (low - line[side[0]]) * np.sin(np.minimum(far * 1.5, 1) * np.pi / 2) + 1
                )
    pale &= (y >= line[None]) & (y < under[None])
    number = pixels.labels(pixels.shrunk(pale, 1))[0]
    beside = np.unique(number[pixels.grown(body, max(2, int(0.1 * wide))) & (number > 0)])
    kept = [n for n in beside if (number == n).sum() > 0.01 * wide**2]
    white = pixels.grown(np.isin(number, kept), 1) & ~body & ~lash
    lights = (light > min(skin[0] - 0.02, 0.93)) & (grey < 0.05) & pixels.shrunk(pixels.grown(body, 3), 3)
    lights &= (np.abs(x - middle[0]) < 0.36 * wide) & (y < middle[1] + 0.12 * wide)
    pupil = _pupil(light, body & ~pixels.grown(lights, 2), wide)
    out = {
        "iris": {
            "centre": up.back(middle).tolist(),
            "wide": wide / up.k,
            "seen": float(np.ptp(ring[:, 1])) / up.k,
            "ring": up.back(ring[::4]).tolist(),
            "sure": round(sure, 2),
        },
        "pupil": None,
        "lights": [],
        "lash": None,
        "opening": float((body | white).sum()) / up.k**2,
    }
    if pupil is not None:
        c, half = _spread(pupil)
        out["pupil"] = {"centre": up.back(c).tolist(), "wide": 2 * half[0] / up.k, "tall": 2 * half[1] / up.k}
    number = pixels.labels(lights)[0]
    for n in np.unique(number[number > 0]):
        one = number == n
        if one.sum() > 0.0008 * wide**2:
            out["lights"].append(
                {"at": up.back(_spread(one)[0]).tolist(), "size": float(np.sqrt(one.sum())) / up.k}
            )
    out["lights"] = sorted(out["lights"], key=lambda h: -h["size"])[:4]
    half = (ring[:, 1].min() + ring[:, 1].max()) / 2
    core = pixels.shrunk(body, int(0.08 * wide)) & ~pixels.grown(lights, 3)
    core &= ~pupil if pupil is not None else True
    out["colours"] = {
        k: [round(float(c), 3) for c in np.median(up.rgb[core & part], 0)]
        for k, part in {"upper": y < half - 0.1 * wide, "lower": y > half + 0.15 * wide}.items()
        if (core & part).any()
    }
    masks = {
        "iris": body,
        "white": white,
        "lash": lash,
        "pupil": np.zeros_like(body) if pupil is None else pupil,
        "lights": lights,
    }
    far = Upright(rgb, at, turn, apart, FAR, RAISED)
    high = see.oklab(far.rgb)[..., 0]
    shapes = lids.read(up, far, lab, high, masks | {"ink": everything & ~rim}, skin, wide, middle)
    out["lash"], out["crease"] = (lids.told(one, up, outer) for one in shapes[:2])
    out["brow"] = lids.told(shapes[2], far, outer)
    # only its sides: above the lid cuts it, and often below
    under = np.interp(ring[:, 0], np.arange(SIDE), np.minimum(line, SIDE)) + 0.08 * wide
    free = ring[(ring[:, 1] > under) & (ring[:, 1] < ring[:, 1].max() - 0.1 * wide)]
    level = None if pupil is None else _spread(pupil)[0][1]
    round_ = arcs.ellipse(free if len(free) > 20 else ring, level)
    out["iris"]["ellipse"] = {
        "centre": up.back(round_[:2]).tolist(),
        "wide": 2 * round_[2] / up.k,
        "tall": 2 * round_[3] / up.k,
    }
    edges = lids.opening(body, white, lash, line, lab, skin, wide)
    out["upper"], out["lower"] = (lids.told(one, up, outer) for one in edges or (None, None))
    if edges:  # the white is what is open and not iris, however it is shaded
        up_, low_ = (np.interp(np.arange(SIDE), *e["line"].T, left=np.nan, right=np.nan) for e in edges)
        with np.errstate(invalid="ignore"):
            masks["white"] = (y > up_) & (y < low_) & ~body & ~lash
    return out, [shown(up.rgb, masks), lids.shown(far, up, *shapes)], up.rgb, masks


TINTS = {
    "iris": (0.1, 0.45, 1.0),
    "white": (1.0, 0.75, 0.0),
    "lash": (0.9, 0.0, 0.25),
    "pupil": (0.0, 0.8, 0.4),
    "lights": (1.0, 0.0, 1.0),
}


def shown(rgb, masks):
    """The enlarged eye and beside it the same with every part in a colour of its own."""
    p = rgb.copy()
    for name, tint in TINTS.items():
        m = masks[name]
        p[m] = p[m] * 0.5 + np.array(tint) * 0.5
        p[m & ~pixels.shrunk(m, 1)] = np.array(tint) * 0.6
    return np.concatenate([rgb, p], 0)
