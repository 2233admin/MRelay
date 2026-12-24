# SPDX-License-Identifier: GPL-3.0-only
"""Fit the doll's face to lines traced from a picture, without touching its edge flow.

The face is a front surface given by tables, with an eyeball behind each opening: skin near the eye is always the surface
pushed out by the ball, so moving an opening moves the ball and the skin follows. All numbers are in assets/faces/doll.json,
in doll units (6.84 tall, facing -y). Left eye only; the right one is its mirror.
"""

from __future__ import annotations

import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np

from .sculpt import ease

DATA = json.loads((Path(__file__).parent / "assets" / "faces" / "doll.json").read_text(encoding="utf-8"))
BALL, TURN, LID = DATA["ball"], DATA["turn"], DATA["lid"]


def solver():
    """The backend's fixed-topology fit, loaded without the workbench around it so that it runs headless too."""
    name = f"{__package__}._native"
    if name not in sys.modules:
        home = Path(__file__).parents[1] / "infheart" / "native"
        for label, path in ((name, home), (f"{name}.automation", home / "automation")):
            module = types.ModuleType(label)
            module.__path__ = [str(path)]
            sys.modules[label] = module
    return importlib.import_module(f"{name}.automation.curve_fit")


# --- the surface ---------------------------------------------------------------------------------------------------


def curve(table, z):
    fine = np.linspace(4.2, 6.6, 241)
    v = np.interp(fine, *zip(*table, strict=True))
    k = np.exp(-(np.linspace(-2, 2, 13) ** 2) / 2)
    return np.interp(z, fine, np.convolve(np.pad(v, 6, mode="edge"), k / k.sum(), "valid"))


class Skin:
    """The front of the face for an eyeball at `c`; `down` is how far the mouth sits below where it was drawn first."""

    def __init__(self, c, home):
        self.c = np.array(c, float)
        self.shift = self.c - home

    def surface(self, x, z):
        x = np.abs(x)
        front = curve(DATA["front"], z)
        r = np.clip(x / curve(DATA["side"], z), 0, 0.999)
        y = front + (curve(DATA["edge"], z) - front) * (1 - (1 - r ** curve(DATA["round"], z)) ** 0.6)
        for k, (cx, cz, wide, tall, much) in enumerate(DATA["bumps"]):
            move = (
                (self.shift[0], self.shift[2]) if k == 0 else (0, 0)
            )  # the first is the dent the eye sits in
            y += much * np.exp(-(((x - cx - move[0]) / wide) ** 2) - ((z - cz - move[1]) / tall) ** 2)
        return y

    def ball(self, x, z):
        left = BALL**2 - (np.abs(x) - self.c[0]) ** 2 - (z - self.c[2]) ** 2
        return self.c[1] - np.sqrt(np.maximum(left, 0))

    def skin(self, x, z):
        a, b, k = self.surface(x, z), self.ball(x, z) - LID, 0.012
        low = np.minimum(a, b)
        return low - k * np.log(np.exp(-(a - low) / k) + np.exp(-(b - low) / k))


class Plain:
    """The head without its features: a thin plate through the skin that is left, y over x and z, even in x."""

    def __init__(self, points):
        n = DATA["plain"]["knots"]
        low, high = points[:, [0, 2]].min(0), points[:, [0, 2]].max(0)
        self.knots = np.stack(np.meshgrid(*np.linspace([0, low[1]], high, n).T), -1).reshape(-1, 2)
        a = self._rows(points[:, 0], points[:, 2])
        stiff = DATA["plain"]["stiff"] * np.diag(np.r_[np.ones(len(self.knots)), np.zeros(3)]) * len(points)
        self.k = np.linalg.solve(a.T @ a + stiff + 1e-9 * np.eye(a.shape[1]), a.T @ points[:, 1])

    def _rows(self, x, z):
        x = np.abs(x)
        out = 0.0
        for sign in (1, -1):
            d = (x[:, None] * sign - self.knots[:, 0]) ** 2 + (z[:, None] - self.knots[:, 1]) ** 2
            out = out + d * np.log(d + 1e-9)
        return np.c_[out, np.ones(len(x)), z, x**2]

    def __call__(self, x, z):
        return self._rows(np.atleast_1d(x), np.atleast_1d(z)) @ self.k


def centre(points):
    """The eyeball is an exact sphere, so its middle can always be read back from its points."""
    q = np.asarray(points)
    return np.linalg.lstsq(np.c_[2 * q, np.ones(len(q))], (q**2).sum(1), rcond=None)[0][:3]


def seat(before, after, c0, c):
    """Shift the eyeball sideways until no point of the opening is further from its middle than one was before."""
    far = lambda ring, c: np.linalg.norm((ring - c)[:, [0, 2]], axis=1).max()  # noqa: E731
    most, c = far(before, c0), np.array(c, float)
    middle = (after.min(0) + after.max(0)) / 2
    for _ in range(100):
        if far(after, c) <= most:
            break
        c[[0, 2]] += 0.05 * (middle - c)[[0, 2]]
    return c


def follow(ring, goal, c0):
    """The eyeball goes with its opening, and as far in or out as the face there."""
    middle = lambda r: (r.min(0) + r.max(0)) / 2  # noqa: E731
    side, up = middle(goal) - middle(ring)
    c = c0 + np.array([side, 0, up])
    was, now = Skin(c0, c0), Skin(c, c0)
    c[1] += np.mean(now.surface(goal[:, 0], goal[:, 1])) - np.mean(was.surface(ring[:, 0], ring[:, 1]))
    return c


# --- lines ---------------------------------------------------------------------------------------------------------


def resample(line, share):
    line = np.asarray(line, float)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    return np.stack([np.interp(np.asarray(share) * s[-1], s, line[:, c]) for c in (0, 1)], 1)


class Sheet:
    """Traced lines in doll units. The head in the picture is laid on the doll's: crown, chin and cheeks match."""

    def __init__(self, data):
        try:
            marks = data["marks"]
            crown, chin = float(marks["crown"][1]), float(marks["chin"][1])
            left, right = float(marks["cheek.R"][0]), float(marks["cheek.L"][0])
        except (KeyError, TypeError, IndexError, ValueError):
            raise ValueError("描线文件缺标记点 crown、chin、cheek.L、cheek.R") from None
        self.lines = {k: v for k, v in data["lines"].items() if v["view"] == "front"}
        self.middle = float(data["views"]["front"])
        self.low, self.high = DATA["head"]["chin"], DATA["head"]["crown"]
        if not (crown < chin and left < self.middle < right):
            raise ValueError("标记点不对：crown 在 chin 上面，cheek.R 在中线左边，cheek.L 在右边")
        self.unit = (self.high - self.low) / (chin - crown), DATA["head"]["half"] * 2 / (right - left)
        self.chin = chin

    def map(self, points):
        p = np.asarray(points, float)
        return np.stack(
            [(p[:, 0] - self.middle) * self.unit[1], self.low + (self.chin - p[:, 1]) * self.unit[0]], 1
        )

    def one(self, name):
        return self.map(self.lines[name]["points"]) if name in self.lines else None

    def both(self, name, count=41, closed=False):
        """Mean of the left line and the mirrored right one; either may be missing. Open lines start at the nose."""
        found = []
        for side, sign in (("L", 1), ("R", -1)):
            p = self.one(f"{name}.{side}")
            if p is None:
                continue
            p = p * [sign, 1]
            if closed:
                p = np.vstack([p, p[:1]])
                low, high = p.min(0), p.max(0)
                found.append(np.array([*(low + high) / 2, *(high - low) / 2]))
                continue
            if p[0, 0] > p[-1, 0]:
                p = p[::-1]
            found.append(resample(p, np.linspace(0, 1, count)))
        return np.mean(found, axis=0) if found else None

    def stroke(self, name, count=15):
        """One curve through both sides, as long as they reach together: hair hides a different stretch on each."""
        sides = [p * [g, 1] for s, g in (("L", 1), ("R", -1)) if (p := self.one(f"{name}.{s}")) is not None]
        if not sides:
            return None
        sides = [p[np.argsort(p[:, 0])] for p in sides]
        low, high = min(p[0, 0] for p in sides), max(p[-1, 0] for p in sides)
        if len(sides) == 2:  # level them first
            x = np.linspace(max(p[0, 0] for p in sides), min(p[-1, 0] for p in sides), 20)
            if x[-1] > x[0]:
                half = np.mean([np.interp(x, *sides[1].T) - np.interp(x, *sides[0].T)]) / 2
                sides = [sides[0] + [0, half], sides[1] - [0, half]]
        p = np.vstack(sides)
        x = np.linspace(low, high, count)
        return np.stack([x, np.polyval(np.polyfit(p[:, 0], p[:, 1], min(3, len(p) - 1)), x)], 1)

    def need(self, name, **kw):
        line = self.both(name, **kw)
        if line is None:
            raise ValueError(f"描线里没有 {name}.L 或 {name}.R")
        return line


# --- moving the head -----------------------------------------------------------------------------------------------


def opening(ring, top, low):
    """Where the points of the eye opening go: the same share of the way along the new lids as along the old ones."""
    n = len(ring)
    outer = int(np.argmax(ring[:, 0]))
    inner = (ring[0] + ring[-1]) / 2

    def spread(old, new):
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(old, axis=0).T))])
        return resample(new, s / s[-1])

    start, end = (top[0] + low[0]) / 2, (top[-1] + low[-1]) / 2
    below = spread(np.vstack([inner, ring[: outer + 1]]), np.vstack([start, low[1:-1], end]))
    above = spread(np.vstack([inner, ring[outer:][::-1]]), np.vstack([start, top[1:-1], end]))
    goal = np.zeros((n, 2))
    goal[: outer + 1] = below[1:]
    goal[outer:] = above[1:][::-1]
    return goal


LOOPS = ("eye0", "eye1", "eye2", "eye3", "back")


def whole(edge, shift):
    """The part of a move that takes the edge as one piece: where it goes and how much larger it gets."""
    local = edge - edge.mean(0)
    return shift.mean(0) + local * ((local * shift).sum(0) / np.maximum((local**2).sum(0), 1e-9))


def bend(p, at, goes, hold):
    """Skin as a thin plate, seen from the front: pinned to `goes` at `at`, still at `hold`, the same on both sides."""
    keep = [0]
    while len(keep) < min(DATA["plate"]["walls"], len(hold)):  # spread evenly over what stays
        far = np.min(np.linalg.norm(hold[:, None] - hold[keep][None], axis=2), axis=1)
        keep.append(int(far.argmax()))
    pins = np.concatenate([at, hold[keep]])
    move = np.concatenate([goes, np.zeros((len(keep), 2))])
    pins, move = np.concatenate([pins, pins * [-1, 1]]), np.concatenate([move, move * [-1, 1]])

    def kernel(a):
        d = ((a[:, None] - pins[None]) ** 2).sum(2)
        return d * np.log(d + 1e-12)

    n = len(pins)
    side = np.c_[np.ones(n), pins]
    big = np.block([[kernel(pins) + DATA["plate"]["soft"] * np.eye(n), side], [side.T, np.zeros((3, 3))]])
    k = np.linalg.lstsq(big, np.concatenate([move, np.zeros((3, 2))]), rcond=None)[0]
    return np.c_[kernel(p), np.ones(len(p)), p] @ k


def apart(p, edges, parts, shift):
    """Move the loops round the eye with its opening, less and less outward, and never into each other.

    shift: how far each point of the opening goes, x and z. Returns the points that are set, and where to."""
    first = p[np.array(parts["eye0"])][:, [0, 2]] + shift
    way = np.roll(first, -1, 0) - np.roll(first, 1, 0)
    out = np.stack([way[:, 1], -way[:, 0]], 1)
    out /= np.linalg.norm(out, axis=1)[:, None]
    index = [list(parts[n]) for n in ("eye0", "eye1", "eye2", "eye3")]
    used = {i for row in index for i in row}
    beside = {}
    for a, b in edges:
        beside.setdefault(int(a), []).append(int(b))
        beside.setdefault(int(b), []).append(int(a))
    while len(index) < len(DATA["rings_follow"]):  # further loops: the next point outward
        row = []
        for i, w in zip(index[-1], out, strict=True):
            free = [j for j in beside.get(i, ()) if j not in used and p[j, 0] > 1e-6]
            row.append(max(free, key=lambda j: (p[j] - p[i])[[0, 2]] @ w / np.linalg.norm(p[j] - p[i])) if free else i)
        index.append(row)
        used |= set(row)
    where, at, last = {}, [], None
    for row, much, least in zip(index, DATA["rings_follow"], (0, *DATA["rings_apart"]), strict=True):
        now = p[row][:, [0, 2]] + much * shift
        if last is not None:
            gap = ((now - last) * out).sum(1)
            now = now + np.maximum(least - gap, 0)[:, None] * out
        for i, q in zip(row, now, strict=True):
            if i not in where:
                where[i] = len(at)
                at.append([q[0], p[i, 1], q[1]])
        last = now
    for i, d in zip(parts["back"], shift, strict=True):
        where[i] = len(at)
        at.append(p[i] + [d[0], 0, d[1]])
    return np.array(list(where)), np.array(at)


def width_at(p, edges, z):
    """Half width of the head at every height, seen from the front."""
    a, b = p[edges[:, 0]], p[edges[:, 1]]
    out = []
    for h in z:
        m = (a[:, 2] - h) * (b[:, 2] - h) < 0
        t = (h - a[m, 2]) / (b[m, 2] - a[m, 2])
        out.append(np.max(a[m, 0] + (b[m, 0] - a[m, 0]) * t, initial=0.0))
    return np.array(out)


def jaw_to(p, edges, ears, line, most):
    """Bring the lower outline to the traced jaw, by at most `most`: a picture is not worth a broken cheek."""
    left, right = line[line[:, 0] > 0], line[line[:, 0] < 0] * [-1, 1]
    top = min(left[:, 1].max(), right[:, 1].max())
    z = np.linspace(max(left[:, 1].min(), right[:, 1].min()) + 0.06, top, 12)
    want = np.mean([np.interp(z, *q[np.argsort(q[:, 1])][:, ::-1].T) for q in (left, right)], axis=0)
    have = width_at(p, edges[~ears[edges].any(1)], z)
    ratio = np.clip(want / np.maximum(have, 1e-6), 1 - most, 1 + most)
    ratio = np.convolve(np.pad(ratio, 2, mode="edge"), np.ones(5) / 5, "valid")
    k = 1 + (np.interp(p[:, 2], z, ratio) - 1) * (1 - ease(p[:, 2], top, top + DATA["jaw_fade"]))
    out = p.copy()
    out[~ears, 0] *= k[~ears]
    # the ear goes along in one piece with the skin it stands on
    root = np.concatenate([edges[ears[edges[:, 0]] & ~ears[edges[:, 1]], 1], edges[ears[edges[:, 1]] & ~ears[edges[:, 0]], 0]])
    if len(root):
        far = np.linalg.norm(p[ears][:, None] - p[root][None], axis=2)
        near = 1 / np.maximum(far, 1e-3) ** 2
        out[ears, 0] += near @ (out[root, 0] - p[root, 0]) / near.sum(1)
    return out


def move(p, edges, triangles, quads, parts, sheet, c0, most):
    """Points of the half head after the fit, the new eyeball, how far the mouth moved, and what the solver says."""
    home = Skin(c0, c0)
    ears = np.zeros(len(p), bool)
    ears[slice(*DATA["ear"])] = True
    seam = p[:, 0] < 1e-6
    ring = np.array(parts["eye0"])
    goal = opening(p[ring][:, [0, 2]], sheet.need("lid.top"), sheet.need("lid.low"))
    shift = goal - p[ring][:, [0, 2]]
    mouth = sheet.one("mouth")
    drop = 0.0
    lips = np.unique(
        [v for k, r in parts.items() if k in ("lips", "bag0", "bag1", "bag2", "bag3") for v in r]
    )
    if mouth is not None:
        drop = float(np.clip(mouth[:, 1].mean() - DATA["mouth"], -DATA["mouth_most"], DATA["mouth_most"]))
    # the outline of the head, the nose and the mouth stay: only the skin round the eye goes with it
    across = np.cross(p[quads[:, 2]] - p[quads[:, 0]], p[quads[:, 3]] - p[quads[:, 1]])
    facing = np.zeros(len(p))
    for k in range(4):
        np.add.at(facing, quads[:, k], -across[:, 1] / np.maximum(np.linalg.norm(across, axis=1), 1e-12) / 4)
    low, high = np.array(DATA["nose_box"], float).T
    stay = (facing < DATA["outline_from"]) | ((p >= low) & (p <= high)).all(1)
    stay[np.concatenate([parts[n] for n in LOOPS])] = False
    stay[np.linalg.norm(p[:, None] - p[lips][None], axis=2).min(1) < DATA["plate"]["wall"]] = False  # folds of the lips
    stay[lips] = True
    # Each feature goes as one piece and the skin bends between them; only then does the lid take its own shape.
    flat, eye0 = p[:, [0, 2]], p[ring][:, [0, 2]]
    pins = np.concatenate([eye0, flat[lips]])
    goes = np.concatenate([whole(eye0, shift), np.tile([0.0, drop], (len(lips), 1))])
    still = np.flatnonzero(stay & ~np.isin(np.arange(len(p)), lips))
    walls = still[facing[still] > -DATA["outline_from"]]  # not the back of the head, which lies behind the same spots
    go = bend(flat, pins, goes, flat[walls])
    go *= ease(np.min(np.linalg.norm(p[:, None] - p[still][None], axis=2), axis=1), 0, DATA["plate"]["wall"])[:, None]
    go[lips] = [0, drop]
    far = np.linalg.norm(p[:, None] - p[ring][None], axis=2)
    share = 1 / np.maximum(far, 1e-4) ** 3
    left = share @ (shift - go[ring]) / share.sum(1)[:, None]
    go += (1 - ease(far.min(1), 0, DATA["reach"]))[:, None] * left
    go[parts["back"]] = shift
    q = p.copy()
    q[:, [0, 2]] += go
    q[seam, 0] = 0
    # what is left to settle: loops that a flat lid pressed together
    where, at = apart(q, edges, parts, np.zeros_like(shift))
    fit = solver()
    q = fit._deform(q, edges, where, at, DATA["rings"], seam, triangles)
    c = follow(p[ring][:, [0, 2]], goal, c0)
    now = Skin(c, c0)
    on_ball = np.zeros(len(p), bool)
    on_ball[np.concatenate([parts[n] for n in ("eye0", "eye1", "back")])] = True
    inside = np.zeros(len(p), bool)
    inside[np.setdiff1d(lips, parts["lips"])] = True
    front = ~ears & ~inside & (ease(-p[:, 1], *DATA["front_from"]) > 0)
    much = np.where(front, ease(-p[:, 1], *DATA["front_from"]), 0.0)
    x, z, u, v = p[:, 0], p[:, 2], q[:, 0], q[:, 2]
    # The head itself never changes: a point keeps its height over the plain head (no eyes, no nose, no mouth) and only
    # slides along it. Round the eye the skin goes in or out with the eyeball instead, fading into the head.
    eye = np.min(np.linalg.norm(p[:, None, [0, 2]] - p[ring][None][:, :, [0, 2]], axis=2), axis=1)
    near = 1 - ease(eye, *DATA["plain"]["eye"])
    plain = Plain(p[front & (eye > DATA["plain"]["eye"][0]) & ~((p >= low) & (p <= high)).all(1)])
    slide = plain(u, v) - plain(x, z)
    # the eyeball goes with its opening, but never so that a corner looks onto a steeper side of it than before
    now.c = seat(p[ring], q[ring], c0, now.c)
    now.c[1] = c0[1]
    now.c[1] += float(np.mean(slide[ring] + home.ball(*p[ring][:, [0, 2]].T) - now.ball(*q[ring][:, [0, 2]].T)))
    rim = now.ball(*q[ring][:, [0, 2]].T) - home.ball(*p[ring][:, [0, 2]].T)
    share = 1 / np.maximum(np.linalg.norm(p[:, None, [0, 2]] - p[ring][None][:, :, [0, 2]], axis=2), 1e-3) ** 2
    pull = share @ rim / share.sum(1)
    q[:, 1] = p[:, 1] + much * (near * pull + (1 - near) * slide)
    q[on_ball, 1] = now.ball(u, v)[on_ball] + (p[:, 1] - home.ball(x, z))[on_ball]
    lip = plain(np.zeros(1), np.array([DATA["mouth"] + drop])) - plain(np.zeros(1), np.array([DATA["mouth"]]))
    q[inside, 1] = p[inside, 1] + lip
    if (jaw := sheet.one("face.jaw")) is not None:
        q = jaw_to(q, edges, ears, jaw, most)
    q[seam, 0] = 0
    _, hits = fit._diagnose(triangles, p.astype(np.float32), q.astype(np.float32))
    across = [np.cross(r[quads[:, 2]] - r[quads[:, 0]], r[quads[:, 3]] - r[quads[:, 1]]) for r in (p, q)]
    flips = int(((across[0] * across[1]).sum(1) <= 0).sum())
    return (
        q,
        now,
        drop,
        {"flipped": flips, "crossing": hits, "moved": round(float(np.linalg.norm(q - p, axis=1).max()), 4)},
    )


# --- what lies on the eyeball ----------------------------------------------------------------------------------------


def rounded(points, power):
    """Middle and half sizes of the rounded shape that best follows the visible part of an outline."""
    p = np.asarray(points, float)
    low, high = p.min(0), p.max(0)
    v = np.array([*(low + high) / 2, *np.maximum((high - low) / 2, 1e-3)])
    if v[3] < v[2]:  # the lid hides the top: start from a shape as tall as it is wide
        v[3], v[1] = v[2], low[1] + v[2]

    def off(v):
        d = np.abs((p - v[:2]) / np.maximum(v[2:], 1e-3)) ** power
        tall = 0.05 * (v[3] / v[2] - 1.1)
        return np.append((d.sum(1) ** (1 / power) - 1) * v[2], tall * v[2])

    for _ in range(40):
        r = off(v)
        jac = np.stack([(off(v + h) - r) / 1e-5 for h in np.eye(4) * 1e-5], 1)
        v = v - 0.7 * np.linalg.lstsq(jac.T @ jac + 1e-9 * np.eye(4), jac.T @ r, rcond=None)[0]
    return v


def disc(shape, power, n, low=None, high=None):
    """A square grid pressed into a rounded outline; `low` and `high` are curves (x -> z) that cut it off."""
    x, z, wide, tall = shape
    side = np.linspace(-1, 1, n)
    v, u = np.meshgrid(side, side, indexing="ij")
    if low is None and high is None:
        far = np.maximum(np.abs(u), np.abs(v))
        turn = np.arctan2(v, u)
        r = (np.abs(np.cos(turn)) ** power + np.abs(np.sin(turn)) ** power) ** (-1 / power) * far
        q = np.stack([x + wide * r * np.cos(turn), z + tall * r * np.sin(turn)], -1)
    else:
        a = x + wide * np.sign(u) * np.abs(u * 0.985) ** 0.8
        half = tall * (1 - np.abs((a - x) / wide) ** power) ** (1 / power)
        lo, hi = z - half, z + half
        lo = lo if low is None else np.maximum(lo, low(a))
        hi = hi if high is None else np.minimum(hi, high(a))
        hi = np.maximum(hi, lo + 0.002)
        q = np.stack([a, lo + (hi - lo) * (v + 1) / 2], -1)
    i = np.arange(n * n).reshape(n, n)
    faces = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    return q.reshape(-1, 2), faces


def layers(sheet, skin):
    """Iris, body, shade under the lid, glow, pupil, light, ticks: what the picture shows, each a patch on the ball."""
    d = DATA["iris"]
    iris = [
        rounded(line, d["power"])
        for side, sign in (("L", 1), ("R", -1))
        if (line := _mirror(sheet, "iris", side, sign)) is not None
    ]
    if not iris:
        raise ValueError("描线里没有 iris.L 或 iris.R")
    iris = np.mean(iris, axis=0)
    body = iris - [0, 0, d["rim"], d["rim"]]
    found = {"Iris": [disc(iris, d["power"], 11)], "Amber": [disc(body, d["power"], 11)]}
    for name, line, where in (("Shade", "shade", "low"), ("Shine", "glow", "high")):
        if (p := sheet.both(line)) is not None:
            fit = np.polyfit(p[:, 0], p[:, 1], 2)
            found[name] = [disc(body, d["power"], 11, **{where: lambda x, fit=fit: np.polyval(fit, x)})]
    for name, lines, n in (
        ("Pupil", ("pupil",), 9),
        ("Spark", ("light",), 5),
        ("Accent", ("tick.in", "tick.out"), 5),
    ):
        patches = [disc(p, 2.0, n) for line in lines if (p := sheet.both(line, closed=True)) is not None]
        if patches:
            found[name] = patches
    out = {}
    for name, patches in found.items():
        points = np.vstack([q for q, _ in patches])
        starts = np.cumsum([0, *(len(q) for q, _ in patches[:-1])])
        faces = np.vstack([f + s for (_, f), s in zip(patches, starts, strict=True)])
        p = np.c_[points[:, 0], skin.ball(points[:, 0], points[:, 1]), points[:, 1]]
        out[name] = skin.c + (p - skin.c) * (1 + d["gap"][name] / BALL), faces
    return out


def _mirror(sheet, name, side, sign):
    p = sheet.one(f"{name}.{side}")
    return None if p is None else p * [sign, 1]


def white(c, n=14):
    """The front of the eyeball as a grid without a pole in the middle."""
    t = np.radians(np.linspace(-38, 38, n))
    u, w = np.meshgrid(np.tan(t / 2), np.tan(t / 2))
    d = np.stack([2 * u, -(1 - u**2 - w**2), 2 * w], -1).reshape(-1, 3) / (1 + u**2 + w**2).reshape(-1, 1)
    turn = np.array([[np.cos(TURN), -np.sin(TURN), 0], [np.sin(TURN), np.cos(TURN), 0], [0, 0, 1]])
    i = np.arange(n * n).reshape(n, n)
    return c + BALL * d @ turn.T, np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(
        -1, 4
    )


def plates(sheet):
    """Outlines for character.plate: lash with its wing and flicks, brow, lid crease."""
    out = {}
    top, low = sheet.both("lash.top", 21), sheet.both("lash.low", 21)
    if (top is None) != (low is None):
        raise ValueError("睫毛要 lash.top 和 lash.low 两条线")
    if top is not None:
        ends = (top[0] + low[0]) / 2, (top[-1] + low[-1]) / 2
        smooth = lambda p: np.stack([p[:, 0], np.polyval(np.polyfit(p[:, 0], p[:, 1], 5), p[:, 0])], 1)  # noqa: E731
        top, low = smooth(top), smooth(low)
        gap = np.array([0, 0.004])
        for k, e in zip((0, -1), ends, strict=True):  # never quite closed: the tip keeps a face
            top[k], low[k] = e + gap, e - gap
        spurs = []
        for name, side, cuts in (
            ("lash.wing", "low", 4),
            ("lash.flick1", "top", 3),
            ("lash.flick2", "top", 3),
            ("lash.flick3", "top", 3),
        ):
            line = [p for s, g in (("L", 1), ("R", -1)) if (p := _mirror(sheet, name, s, g)) is not None]
            if not line:
                continue
            tips, sides = [], []
            for p in line:  # each runs from one root over the tip to the other
                if p[0, 0] > p[-1, 0]:
                    p = p[::-1]
                chord = p[-1] - p[0]
                k = int(np.argmax(np.abs(np.cross(np.r_[chord, 0], np.c_[p - p[0], np.zeros(len(p))])[:, 2])))
                k = min(max(k, 1), len(p) - 2)
                tips.append(p[k])
                sides.append(
                    [
                        resample(p[: k + 1], np.linspace(0, 0.85, 4)),
                        resample(p[k:][::-1], np.linspace(0, 0.85, 4)),
                    ]
                )
            left, right = np.mean([s[0] for s in sides], axis=0), np.mean([s[1] for s in sides], axis=0)
            spurs.append({"side": side, "left": left.tolist(), "right": right.tolist(), "tip": np.mean(tips, axis=0).tolist(), "cuts": cuts})  # fmt: skip
        out["Doll.Lash"] = {"top": top.tolist(), "low": low.tolist(), "spurs": spurs, "columns": 16}
    for name, line, wide, columns in (
        ("Doll.Crease", "crease", DATA["crease"], 8),
        ("Doll.Brow", "brow", DATA["brow"], 10),
    ):
        if (p := sheet.stroke(line)) is not None:
            t = np.linspace(0, 1, len(p))[:, None]
            half = np.array([[0, 1]]) * wide * (0.12 + 0.88 * np.sin(np.pi * t) ** 0.7) / 2
            out[name] = {
                "top": (p + half).tolist(),
                "low": (p - half).tolist(),
                "columns": columns,
                "rows": 2,
            }
    return out


# --- blink and jaw ---------------------------------------------------------------------------------------------------


def closing(edge):
    """The line both lids close on, and the lids it was made from. edge: the opening at rest."""
    a = int(np.argmin(edge[:, 0]))
    ring = np.roll(edge, -a, 0)
    b = int(np.argmax(ring[:, 0]))
    one, two = ring[: b + 1], np.vstack([ring[b:], ring[:1]])[::-1]
    high, low = (one, two) if one[:, 2].mean() > two[:, 2].mean() else (two, one)
    left, right = ring[0, 0], ring[b, 0]
    fine = np.linspace(left, right, 40)
    top, bottom = (np.interp(fine, e[:, 0], e[:, 2]) for e in (high, low))
    return np.polyfit(fine, bottom + 0.3 * (top - bottom), 2), fine, top, bottom


def blink(p, edge, only_upper=False):
    """How far every point moves down or up when both lids meet on one smooth line near the lower one."""
    line, fine, top, bottom = closing(edge)
    left, right = fine[0], fine[-1]
    if only_upper:  # a flat lid drops steeply at its inner end; the lash on it must stay one smooth stroke
        top = np.polyval(np.polyfit(fine, top, 2), fine)
    x, z = np.abs(p[:, 0]), p[:, 2]
    at = np.clip(x, left, right)
    top, bottom, meet = np.interp(at, fine, top), np.interp(at, fine, bottom), np.polyval(line, at)
    side = (1 - ease(left - x, 0.02, 0.14)) * (1 - ease(x - right, 0.0, 0.16))
    upper = np.ones(len(p), bool) if only_upper else z > (top + bottom) / 2
    down = (meet - 0.004 - top) * (1 - ease(z - top, 0.03, 0.3))
    rise = (meet + 0.004 - bottom) * (1 - ease(bottom - z, 0.03, 0.18))
    return np.where(upper, down, rise) * side


def jaw(p, drop):
    z = p[:, 2] - drop
    high = 4.62 + 0.3 * ease(np.abs(p[:, 0]), 0.12, 0.5)  # stops at the lips, fades out over the cheeks
    return -0.08 * (1 - ease(z, 4.42, high)) * np.clip((0.25 - p[:, 1]) / 0.7, 0, 1)


def keys(points, parts, skin, drop):
    """{object: {key: points}} for every piece that moves with the lids or the jaw. `points`: rest points by name."""
    p = points["Doll.Head"]
    ids = {k: list(v) for k, v in parts.items()}
    edge = p[ids["eye0"]]
    out = {n: {} for n in points}
    q = p.copy()
    above, below = edge[:, 2].max(), edge[:, 2].min()
    near = (p[:, 0] > 0.1) & (p[:, 1] < 0.1) & (p[:, 2] > below - 0.17) & (p[:, 2] < above + 0.53)
    step = np.where(near, blink(p, edge), 0)
    # the edge itself closes point by point: the lids overlap a hair, the corners stay on the line
    outer, over = int(np.argmax(edge[:, 0])), 0.004
    lap = np.where(np.arange(len(edge)) < outer, over, -over)
    lap[outer] = 0
    step[ids["eye0"]] = np.polyval(closing(edge)[0], edge[:, 0]) + lap - edge[:, 2]
    for name in ("eye1", "eye2", "eye3", "back"):  # the lid moves as one piece
        step[ids[name]] = step[ids["eye0"]]
    held = np.array([*ids["eye0"], *ids["eye1"], *ids["back"]])
    gap = skin.ball(p[held, 0], p[held, 2]) - p[held, 1]
    q[:, 2] += step
    q[:, 1] += skin.skin(q[:, 0], q[:, 2]) - skin.skin(p[:, 0], p[:, 2])
    q[held, 1] = skin.ball(q[held, 0], q[held, 2]) - gap
    out["Doll.Head"]["eyeBlink"] = q
    for name in points:
        if name.startswith(("Doll.Lash.", "Doll.Crease.")):
            a = points[name]
            b = a.copy()
            b[:, 2] += blink(a, edge, only_upper=True)
            b[:, 1] += skin.skin(b[:, 0], b[:, 2]) - skin.skin(a[:, 0], a[:, 2])
            b[:, 1] -= 0.022 * ease(a[:, 2] - b[:, 2], 0, 0.08)  # the closed lid bulges over the ball
            out[name]["eyeBlink"] = b

    q = p.copy()
    q[:, 2] += jaw(p, drop)
    lips = ids["lips"]
    u, t = np.linspace(0, 1, 5), np.linspace(0, np.pi / 2, 5)
    goal = np.zeros((9, 2))
    goal[:5] = np.stack([0.12 * u, 4.628 + drop - 0.012 * u**2], 1)
    goal[4:] = np.stack([0.12 * np.cos(t) ** 0.8, 4.616 + drop - 0.146 * np.sin(t)], 1)
    extra = goal - q[lips][:, ::2]
    for start, much in zip(DATA["lips"], (1, 0.96, 0.86, 0.68, 0.38, 0.1), strict=True):
        ring = np.arange(start, start + 9)
        q[ring[:, None], [0, 2]] += extra * much
        down = q[ring, 2] - p[ring, 2]
        q[ring, 1] += skin.surface(
            q[ring, 0], q[ring, 2] - np.minimum(jaw(p[ring], drop), 0) * (down < 0)
        ) - skin.surface(p[ring, 0], p[ring, 2])
    for i, much in enumerate((1, 0.4, 0, 0)):
        ring = np.array(ids[f"bag{i}"])
        q[ring[:, None], [0, 2]] += extra * much
        if i == 0:
            q[ring, 1] = q[lips, 1] + 0.045
    out["Doll.Head"]["jawOpen"] = q
    fall = jaw(np.array([[0, -0.8, 4.5 + drop]]), drop)[0]
    for name in ("Doll.Teeth.Lower", "Doll.Tongue"):
        if name in points:
            out[name]["jawOpen"] = points[name] + [0, 0, fall]
    if "Doll.Lip" in points:
        a = points["Doll.Lip"]
        b = a.copy()
        k = np.clip(a[:, 0] / 0.045, 0, 1)
        b[:, 0] = 0.12 * k
        b[:, 2] = (
            4.63 + drop - 0.012 * k**2 + (a[:, 2] - np.interp(a[:, 0], p[lips[:5], 0], p[lips[:5], 2])) * 0.5
        )
        b[:, 1] = skin.surface(b[:, 0], b[:, 2]) - 0.006
        out["Doll.Lip"]["jawOpen"] = b
    return {n: k for n, k in out.items() if k}
