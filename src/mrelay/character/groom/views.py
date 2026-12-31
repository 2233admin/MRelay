# SPDX-License-Identifier: GPL-3.0-only
"""Drawn views of a character as something to build on and to be measured by.

A view is a picture without perspective: from which side it looks, and where in it the head is. With that a line of
pixels becomes a line in space (one view and the guide, or two views and no guess at all), the model can be drawn over
the picture pixel on pixel, and how far a lock is off is a number and not an opinion.

Points are (x, y) pixels of the picture, y downwards; a third number is how wide the lock is there. In space: head units.
"""

from __future__ import annotations

import json

import numpy as np

from ...vision import photo, raster
from .guide import unit
from .sheet import lock_of
from .store import HEAD, MIDDLE

# degrees the eye has gone round the character; named like the views of character.reference
TURN = {"front": 0.0, "right": 90.0, "back": 180.0, "left": 270.0}
MARKS = "chin 下巴、nose 鼻尖、crown 光头的头顶、feet 脚底"
FINE = 96  # steps a line is compared in


# ---------------------------------------------------------------- views
class View:
    """`x`, `y`: the pixel the middle of the head falls on; `scale`: pixels to a head unit. `nod`: degrees the eye is
    above the head, `lean`: degrees the head is tilted in the picture, clockwise."""

    def __init__(self, turn=0.0, x=0.0, y=0.0, scale=1.0, path="", nod=0.0, lean=0.0):
        a, b, c = np.radians([turn, nod, lean])
        self.turn, self.x, self.y, self.scale, self.path = float(turn), float(x), float(y), float(scale), path
        self.nod, self.lean = float(nod), float(lean)
        flat, level = np.array([np.cos(a), np.sin(a), 0.0]), np.array([np.sin(a), -np.cos(a), 0.0])
        high = np.array([0, 0, 1.0])
        self.eye = np.cos(b) * level + np.sin(b) * high  # the way from the head to who looks at it
        rise = np.cos(b) * high - np.sin(b) * level
        self.right = np.cos(c) * flat + np.sin(c) * rise
        self.up = np.cos(c) * rise - np.sin(c) * flat

    def data(self):
        return {
            "turn": self.turn,
            "x": round(self.x, 3),
            "y": round(self.y, 3),
            "scale": round(self.scale, 5),
            "path": self.path,
            **({"nod": round(self.nod, 3), "lean": round(self.lean, 3)} if self.nod or self.lean else {}),
        }

    def pixels(self, points):
        p = np.asarray(points, float) - MIDDLE
        return np.stack([self.x + p @ self.right * self.scale, self.y - p @ self.up * self.scale], -1)

    def mirrored(self):
        """The same drawing held for the other side of the head."""
        other, flip = View(**self.data()), np.array([-1.0, 1, 1])
        other.x, other.y, other.scale = self.x, self.y, self.scale
        other.right, other.eye, other.up = self.right * flip, self.eye * flip, self.up * flip
        return other

    def plane(self, pixels):
        """Pixels -> places in the plane through the middle of the head that faces the eye."""
        q = np.asarray(pixels, float)
        across, up = (q[..., 0] - self.x) / self.scale, (self.y - q[..., 1]) / self.scale
        return MIDDLE + across[..., None] * self.right + up[..., None] * self.up


def pair(seen, names):
    if (
        not isinstance(names, list)
        or len(names) != 2
        or not all(isinstance(n, str) and n in seen for n in names)
    ):
        raise ValueError('views 写标定过的两个视图，如 ["front", "right"]')
    first, second = (seen[n] for n in names)
    if abs(first.eye @ second.right) < 0.05:
        raise ValueError("两张图的视线平行，量不出深度，换一张侧面图")
    return first, second


def paired(first, second, points):
    """Two columns and the row in the first view, including when their scales and origins differ."""
    q = np.asarray(points, float)
    p = first.plane(q[..., [0, 2]])
    depth = ((q[..., 1] - second.x) / second.scale - (p - MIDDLE) @ second.right) / (first.eye @ second.right)
    return p + depth[..., None] * first.eye


def turn_of(name):
    """A named view or degrees: 0 the face, 90 the side of the character's left hand."""
    if name in TURN:
        return TURN[name]
    try:
        return float(name)
    except (TypeError, ValueError):
        raise ValueError(f"没有视图 {name}：可用 {'、'.join(TURN)}，或转几度") from None


def marks(head, body=None):
    """Heights and places of the model one can also find in a drawing, in head units."""
    p = np.asarray(head, float)
    wide = np.ptp(p[:, 0])
    near = p[np.abs(p[:, 0] - MIDDLE[0]) < 0.12 * wide]
    front = near[near[:, 1].argmin()]
    jaw = near[near[:, 1] < front[1] + 0.35 * np.ptp(p[:, 1])]
    low = min(p[:, 2].min(), body[:, 2].min() if body is not None and len(body) else np.inf)
    return {"chin": jaw[:, 2].min(), "nose": front[2], "crown": p[:, 2].max(), "feet": low, "front": front[1]}


def calibrate(spots, columns, rows, frame, path=""):
    """`columns`: {view: column}, the middle of the figure from the front and the back, the tip of the nose from the side;
    [column, place in the scene] says it another way. `rows`: {mark or height in the scene: row}. A view may have its own
    file and rows: {"x", "path", "rows"}. Gives the views and what does not fit."""
    if not isinstance(columns, dict) or not columns:
        raise ValueError('views 写成 {"front": 中线那一列, "right": 鼻尖那一列, ...}')
    out, said = {}, []
    for name, told in columns.items():
        told = told if isinstance(told, dict) else {"x": told}
        if "points" in told:
            out[name], off = _tilted(told["points"], frame, told.get("path") or path)
            if off > 0.03:
                said.append(f"{name}的点最多差 {off:.0%} 头高：看看是不是点错了")
            continue
        turn = turn_of(name)
        x, at = told.get("x"), None
        if isinstance(x, list | tuple) and len(x) == 2:
            x, at = x
        table = told.get("rows") or rows
        if not _number(x) or not isinstance(table, dict) or len(table) < 2:
            raise ValueError(f"{name}要给一列像素，和至少两个高度的行（{MARKS}，或场景里的高度）")
        heights, pixels = [], []
        for mark, row in table.items():
            if mark in ("chin", "nose", "crown", "feet"):
                heights.append(spots[mark])
            else:
                try:
                    heights.append((float(mark) - frame.middle[2]) * frame.scale + MIDDLE[2])
                except ValueError:
                    raise ValueError(f"没有高度 {mark}：可用 {MARKS}，或场景里的高度") from None
            if not _number(row):
                raise ValueError(f"{mark}的行要写成像素数")
            pixels.append(float(row))
        heights, pixels = np.array(heights), np.array(pixels)
        if np.ptp(heights) < 0.1 * HEAD:
            raise ValueError("两个高度离得太近，量不出比例")
        slope, begin = np.polyfit(heights, pixels, 1)
        if slope > -1e-6:
            raise ValueError("行是从上往下数的：高的地方行数要小")
        off = np.abs(pixels - (slope * heights + begin)).max() / -slope / HEAD
        if off > 0.02:
            said.append(
                f"{name}的几个高度对不到一起，差到 {off:.0%} 头高：图和模型的头身比例不一样，或行读错了"
            )
        view = View(turn, 0, slope * MIDDLE[2] + begin, -slope, told.get("path") or path)
        side = abs(view.right[1])
        if at is not None:  # a place along the way across the picture, in the scene
            axis = int(side > 0.7)
            place = np.array(MIDDLE)
            place[axis] = (float(at) - frame.middle[axis]) * frame.scale + MIDDLE[axis]
        else:
            place = np.array([MIDDLE[0], spots["front"] if side > 0.7 else MIDDLE[1], 0])
        view.x = float(x) - float((place - MIDDLE) @ view.right) * view.scale
        out[name] = view
    return out, said


def _tilted(points, frame, path):
    """The view of a picture in which the head is turned, nods and leans, from places of the model found in it:
    [[[x, y, z] in the scene, [column, row]], ..]. Gives the view and the worst miss in heights of a head."""
    try:
        place = (np.array([p for p, _ in points], float) - frame.middle) * frame.scale + MIDDLE
        pixel = np.array([q for _, q in points], float)
    except (TypeError, ValueError):
        place = pixel = np.zeros((0, 2))
    if place.shape != (len(pixel), 3) or pixel.shape != (len(place), 2) or len(place) < 4:
        raise ValueError(
            "points 写成 [[[x,y,z],[列,行]], ...]，场景里的点对图上的点，至少四个，不要在一条线上"
        )
    if np.linalg.svd(place - place.mean(0), compute_uv=False)[1] < 0.05 * HEAD:
        raise ValueError("这几个点差不多在一条线上，量不出头怎么歪")
    size = np.ptp(pixel, axis=0).max() / np.ptp(place, axis=0).max()

    def view(a):
        return View(a[0], a[3] * size, a[4] * size, a[5] * size, path, a[1], a[2])

    def miss(a):  # of two poses that fit as well the one that turns less
        return np.r_[(view(a).pixels(place) - pixel).ravel() / size, a[:3] * 1e-4]

    best = None
    for turn in (-50, 0, 50, 130, 180, 230):
        a = np.array([turn, 0, 0, *(pixel.mean(0) / size), 1.0])
        damp = 1e-2
        for _ in range(60):
            e = miss(a)
            step = np.array([1e-3, 1e-3, 1e-3, 1e-5, 1e-5, 1e-5])
            slope = np.stack([(miss(a + d) - e) / d.sum() for d in np.diag(step)], 1)
            square = slope.T @ slope
            more = np.linalg.solve(square + damp * np.diag(np.diag(square) + 1e-12), -slope.T @ e)
            if (miss(a + more) ** 2).sum() < (e**2).sum():
                a, damp = a + more, damp * 0.4
            else:
                damp *= 4
        if a[5] > 0 and (best is None or (miss(a) ** 2).sum() < best[0]):
            best = (miss(a) ** 2).sum(), a
    if best is None:
        raise ValueError("这几个点摆不出一个头来，看看列和行有没有写反")
    out = view(best[1])
    out.turn = (out.turn + 180) % 360 - 180
    return out, float(np.linalg.norm(out.pixels(place) - pixel, axis=1).max() / out.scale / HEAD)


def _number(v):
    return isinstance(v, int | float) and not isinstance(v, bool) and np.isfinite(v)


# ---------------------------------------------------------------- lines
def told_lines(told, views):
    """{view: [[x, y] or [x, y, width], ..]} checked."""
    if not isinstance(told, dict) or not told:
        raise ValueError(
            '照图画时点写成 {"front": [[x, y], ...], "right": [[x, y], ...]}，从发根到发梢，原图像素'
        )
    out = {}
    for name, points in told.items():
        if name not in views:
            raise ValueError(f"还没有标定视图 {name}；现有：{'、'.join(views) or '无，先用 groom.views'}")
        try:
            p = np.array(points, float)
        except (TypeError, ValueError):
            p = np.zeros(0)
        if p.ndim != 2 or p.shape[1] not in (2, 3) or len(p) < 2 or not np.isfinite(p).all():
            raise ValueError(f"{name}的点写成 [[x, y], ...] 或都带宽度 [[x, y, 宽], ...]，至少两个")
        if p.shape[1] == 3 and (p[:, 2] < 0).any():
            raise ValueError("宽度不能是负数")
        out[name] = p
    return out


def even(line, many=FINE):
    """The line at even steps of its length; further columns come along."""
    p = np.asarray(line, float)
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))]
    if far[-1] < 1e-9:
        raise ValueError("这一笔太短")
    return np.stack([np.interp(np.linspace(0, far[-1], many), far, p[:, k]) for k in range(p.shape[1])], 1)


def _partner(a, b):
    """For every height of `a` the step of `b` that is the same place: as high, and never back up the line."""
    n = len(a)
    step = np.arange(n) / (n - 1)
    size = max(np.ptp(a), np.ptp(b), 1e-6)
    cost = (a[:, None] - b[None]) ** 2 + (0.1 * size * (step[:, None] - step[None])) ** 2
    best = cost.copy()
    came = np.zeros((n, n), int)
    for i in range(1, n):
        low = np.minimum.accumulate(best[i - 1])
        first = np.where(best[i - 1] <= low, np.arange(n), 0)
        came[i] = np.maximum.accumulate(first)
        best[i] = cost[i] + low
    out = [int(best[-1].argmin())]
    for i in range(n - 1, 0, -1):
        out.append(int(came[i, out[-1]]))
    return np.array(out[::-1])


def crosses(views, names):
    """Two of these views look from sides different enough to give a place in space."""
    return any(abs(views[a].right @ views[b].eye) > 0.35 for a in names for b in names)


def in_space(net, views, lines, behind=False):
    """One lock as seen in one view or several -> its middle line in space, and how far the views disagree about the
    height of one place and of the tip (head units).

    Two views give the place without any guess. With one the line lies on the guide, on the side of the eye."""
    names = list(lines)
    fine = {k: even(v) for k, v in lines.items()}
    if not crosses(views, names):
        view, line = views[names[0]], fine[names[0]]
        start = view.plane(line[:, :2])
        return np.array([net.meet(p, view.eye, behind) for p in start]), (0.0, 0.0)
    first = names[0]
    place = {k: views[k].plane(fine[k][:, :2]) - MIDDLE for k in names}
    rows, values, heights, tips = [], [], [], [0.0]
    for k in names:
        at = np.arange(FINE)
        # two eyes agree on how far a place is along the way that lies across both of them: the height, if both are level
        axis = np.cross(views[first].eye, views[k].eye)
        if k != first and np.linalg.norm(axis) > 0.05:
            axis = unit(axis)
            one, two = place[first] @ axis, place[k] @ axis
            at = _partner(one, two)
            heights.append(np.abs(one - two[at]))
            tips.append(abs(one[-1] - two[-1]))
        rows += [views[k].right, views[k].up]
        values += [place[k][at] @ views[k].right, place[k][at] @ views[k].up]
    line = np.linalg.lstsq(np.array(rows), np.array(values), rcond=None)[0].T + MIDDLE
    row = np.exp(-((np.arange(-6, 7) / 3.0) ** 2))
    # what is odd about the ends stays, so that the line does not get shorter
    pad = np.concatenate([2 * line[:1] - line[6:0:-1], line, 2 * line[-1:] - line[-2:-8:-1]])
    line = np.stack([np.convolve(pad[:, k], row / row.sum(), "valid") for k in range(3)], 1)
    return line, (float(np.max(heights, initial=0)), float(max(tips)))


def width_of(net, views, lines, line):
    """(width, curve of five) of a lock from the widths told in the views, or nothing. A lock seen on edge is wider than
    it looks: every width is put right by how the lock is turned to the eye."""
    *_, out = net.locate(line)
    along = unit(np.gradient(line, axis=0))
    across = unit(np.cross(along, out))
    found, sure = [], []
    for name, told in lines.items():
        if told.shape[1] < 3:
            continue
        view = views[name]
        flat = along - (along @ view.eye)[:, None] * view.eye
        flat = unit(flat)
        side = across - (across @ view.eye)[:, None] * view.eye
        side = side - (side * flat).sum(1)[:, None] * flat
        share = np.linalg.norm(side, axis=1)
        found.append(even(told)[:, 2] / view.scale / np.clip(share, 0.35, 1))
        sure.append(np.clip(share, 0.05, 1) ** 2)
    if not found:
        return None
    wide = (np.array(found) * sure).sum(0) / np.sum(sure, 0)
    five = np.interp(np.linspace(0, 1, 5), np.linspace(0, 1, len(wide)), wide)
    size = float(five.max())
    if size < 0.01:
        raise ValueError("宽度太小，看看是不是写成了别的单位；要原图像素")
    curve = np.where(five < 0.03 * size, 0, five / size)
    return min(size, 2.0), curve.round(3).tolist()


def points_of(x, lock):
    """All points of one lock: itself and what is called after it; a point by its own name stands alone."""
    name = x[5]["name"][lock]
    return [i for i, n in enumerate(x[5]["name"]) if lock_of(n) == name] or [lock]


def lock_in(view, x, points, lock, alone=False):
    """The middle and the width of a lock with all its points as this view shows it, ring by ring from the root:
    [[x, y, width], ..]. `alone`: only the one point of that name."""
    known = {lock} if alone else set(points_of(x, lock))
    mine = np.unique(
        np.array([v for f, own in zip(x[1], x[5]["face"], strict=False) if own in known for v in f])
    )
    if not len(mine):
        return np.zeros((0, 3))
    ring = np.asarray(x[5]["at"])[mine, 2]
    p = view.pixels(np.asarray(points)[mine])
    each = [p[ring == r] for r in np.unique(ring)]
    middle = np.array([q.mean(0) for q in each])
    way = unit(np.gradient(middle, axis=0)) if len(middle) > 1 else np.array([[0.0, 1.0]])
    out = []
    for q, m, w in zip(each, middle, way, strict=True):
        side = np.array([-w[1], w[0]])
        far = (q - m) @ side
        out.append([*(m + side * (far.max() + far.min()) / 2), np.ptp(far)])
    return np.array(out)


def apart(told, seen):
    """How far a lock (`seen`, from lock_in) is from its drawn line, in pixels."""
    a, b = even(told), even(seen)
    far = np.linalg.norm(a[:, None, :2] - b[None, :, :2], axis=2)
    out = {
        "mean": float((far.min(1).mean() + far.min(0).mean()) / 2),
        "most": float(max(far.min(1).max(), far.min(0).max())),
        "root": (b[0, :2] - a[0, :2]).round(1).tolist(),
        "tip": (b[-1, :2] - a[-1, :2]).round(1).tolist(),
    }
    if a.shape[1] == 3 and a[:, 2].mean() > 0:
        out["wide"] = float(b[:, 2].mean() / a[:, 2].mean())
    return out


def corrected(told, aim, seen, gain=0.8):
    """Where to aim next so that the lock ends up on the drawn line: past it by what it fell short of it."""
    t, a = np.asarray(told, float), np.asarray(aim, float)
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(t[:, :2], axis=0), axis=1))]
    want, have = even(t), even(seen)
    step = np.linspace(0, far[-1], FINE)
    miss = np.stack([np.interp(far, step, want[:, k] - have[:, k]) for k in (0, 1)], 1)
    a = a.copy()
    a[:, :2] += gain * miss
    return a


# ---------------------------------------------------------------- pictures
def colour_of(i, part=0):
    """A colour of its own for every lock, neighbours far apart."""
    k = np.array([0, 2 / 3, 1 / 3]) + (part * 0.17 + i * 0.381966) % 1
    return (0.38 + 0.55 * np.clip(np.abs((k % 1) * 6 - 3) - 1, 0, 1)) * (1 if i % 2 else 0.9)


def render(points, triangles, owner, view, box, size, *, smooth=False):
    """What the eye sees in `box` (left, low, right, high; head units from the middle of the head), `size` pixels wide:
    (owner of every pixel or -1, depth, normal)."""
    scale = size / (box[2] - box[0])
    wide, tall = round(size), max(1, round((box[3] - box[1]) * scale))
    t = np.asarray(triangles, int).reshape(-1, 3)
    if not len(t):
        return np.full((tall, wide), -1), np.full((tall, wide), -np.inf), np.zeros((tall, wide, 3))
    points = np.asarray(points, float)
    p = points - MIDDLE
    at = np.stack(
        [(p @ view.right - box[0]) * scale, (box[3] - p @ view.up) * scale, p @ view.eye * -scale], 1
    )
    face, far = raster.frontmost(at[t], tall, wide)
    if smooth:
        return (
            np.where(face >= 0, np.asarray(owner)[face], -1),
            -far,
            _interpolated(points, t, at, face, view),
        )
    normal = unit(np.cross(points[t[:, 1]] - points[t[:, 0]], points[t[:, 2]] - points[t[:, 0]]))
    normal = np.where((normal @ view.eye)[:, None] < 0, -normal, normal)
    return np.where(face >= 0, np.asarray(owner)[face], -1), -far, normal[face]


def _interpolated(points, tri, at, face, view):
    """Smooth vertex normals at the visible samples. Faces sharing a vertex contribute by corner angle."""
    normals = np.zeros_like(points)
    for a, b, c in (tri.T, tri.T[[1, 2, 0]], tri.T[[2, 0, 1]]):
        n = np.cross(unit(points[b] - points[a]), unit(points[c] - points[a]))
        np.add.at(normals, a, n)

    def area(a, b):
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    y, x = np.nonzero(face >= 0)
    hit = tri[face[y, x]]
    a, b, c = at[hit, :2].transpose(1, 0, 2)
    q = np.c_[x, y] - a
    den = area(b - a, c - a)
    u = area(q, c - a) / den
    v = area(b - a, q) / den
    normal = unit((unit(normals)[hit] * np.stack([1 - u - v, u, v], 1)[..., None]).sum(1))
    normal[normal @ view.eye < 0] *= -1
    result = np.zeros((*face.shape, 3))
    result[y, x] = normal
    return result


def clay(cells, depth, normal, view, hair):
    """A light from above and soft shadows from nearer surfaces, with a second copy showing polygon edges."""
    tall, size = cells.shape
    y, x = np.nonzero(cells >= 0)
    normal = normal[y, x]
    light = -0.46 * view.right + 0.57 * view.eye + np.array([0, 0, 0.68])
    diffuse = normal @ light
    facing = normal @ view.eye
    value = (
        0.42
        + 0.38 * np.clip(diffuse, -0.55, 1)
        + 0.14 * np.maximum(normal @ unit(light + view.eye), 0) ** 18
        + 0.13 * (1 - facing) ** 3
    )
    shadow = np.zeros(len(x))
    for k in range(24):
        angle = k * 2.4
        r = (0.007 + 0.052 * (k / 24) ** 2) * size
        dx, dy = round(r * np.sin(angle)), round(r * np.cos(angle))
        diff = depth[(y + dy).clip(0, tall - 1), (x + dx).clip(0, size - 1)] - depth[y, x]
        shadow += np.clip(diff / r - 0.36, 0, 1)
    gray = np.full(cells.shape, 0.945)
    gray[y, x] = value * np.exp(-1.4 * shadow / 24)
    line = (cells != np.roll(cells, 1, axis=0)) | (cells != np.roll(cells, 1, axis=1))
    wired = gray.copy()
    wired[line & hair] *= 0.32
    return np.repeat(gray[..., None], 3, 2), np.repeat(wired[..., None], 3, 2)


def edges(who, depth, jump=14.0):
    out = np.zeros(who.shape, bool)
    d = np.where(np.isfinite(depth), depth, -1e6)
    for axis in (0, 1):
        out |= (np.roll(who, 1, axis) != who) | (np.abs(np.roll(d, 1, axis) - d) > jump) & (who >= 0)
    out[0], out[:, 0] = False, False
    return out


def shaded(who, depth, normal, colours, view):
    """Every lock in its colour, light and dark by its form, with an outline: rows of 0..1 rgb."""
    light = -0.45 * view.right + 0.6 * view.eye + np.array([0, 0, 0.66])
    lit = np.clip(normal @ light, 0, 1)
    out = np.asarray(colours)[np.maximum(who, 0)] * (0.45 + 0.58 * lit)[..., None]
    d = np.where(np.isfinite(depth), depth, -1e6)
    for reach in (3, 9):  # a soft shadow beside what lies in front
        for axis, step in ((0, reach), (0, -reach), (1, reach), (1, -reach)):
            over = np.roll(d, step, axis) - d
            out[(over > 5) & (over < 90) & (who >= 0)] *= 0.9
    out[who < 0] = 1
    out[edges(who, depth)] = 0.1
    return np.clip(out, 0, 1)


def wires(picture, cells, on):
    """The edges of the faces, thin: `cells` is which face every pixel shows, `on` where they are to be drawn."""
    line = np.zeros(cells.shape, bool)
    for axis in (0, 1):
        line |= np.roll(cells, 1, axis) != cells
    line &= on
    picture[line] = 0.6 * picture[line] + 0.4 * np.array([0.1, 0.14, 0.42])


def between(view, others):
    """The columns of the picture that belong to this view: up to half way to the figures beside it."""
    near = 0.4 * HEAD * view.scale  # the same figure, only taken to be turned a little differently
    beside = [v.x for v in others if v is not view and v.path == view.path and abs(v.x - view.x) > near]
    left = max((x for x in beside if x < view.x), default=-np.inf)
    right = min((x for x in beside if x > view.x), default=np.inf)
    return (view.x + left) / 2, (view.x + right) / 2


def crop(rgb, view, box, size, limits=(-np.inf, np.inf)):
    """The same window of the drawing at the same size; beyond the paper and the `limits` it is white."""
    scale = size / (box[2] - box[0])
    wide, tall = round(size), max(1, round((box[3] - box[1]) * scale))
    x = view.x + (box[0] + np.arange(wide) / scale) * view.scale
    y = view.y - (box[3] - np.arange(tall) / scale) * view.scale
    i, j = np.floor(y).astype(int), np.floor(x).astype(int)
    u, v = (y - i)[:, None, None], (x - j)[None, :, None]
    sheet = np.pad(rgb, ((1, 2), (1, 2), (0, 0)), constant_values=1.0)
    i, j = np.clip(i + 1, 0, rgb.shape[0] + 1), np.clip(j + 1, 0, rgb.shape[1] + 1)
    at = lambda a, b: sheet[a[:, None], b[None]]  # noqa: E731
    out = (at(i, j) * (1 - v) + at(i, j + 1) * v) * (1 - u) + (
        at(i + 1, j) * (1 - v) + at(i + 1, j + 1) * v
    ) * u
    out[(y < 0) | (y > rgb.shape[0])] = 1
    out[:, (x < max(limits[0], 0)) | (x > min(limits[1], rgb.shape[1]))] = 1
    return out


def stroke(picture, line, colour, thick=1.0):
    """Draw a line of pixels of this picture into it."""
    p = np.asarray(line, float)[:, :2]
    if len(p) < 2:
        return
    size = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
    if not np.isfinite(size) or size < 1e-6 or size > 1e5:
        return
    p = even(p, int(size * 2) + 2)
    r = int(np.ceil(thick))
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    near = np.hypot(y, x) <= thick
    q = (p.round().astype(int)[:, None] + np.stack([x[near], y[near]], 1)[None]).reshape(-1, 2)
    q = q[(q >= 0).all(1) & (q[:, 0] < picture.shape[1]) & (q[:, 1] < picture.shape[0])]
    picture[q[:, 1], q[:, 0]] = colour


def write(picture, x, y, text, colour=(0.8, 0, 0), size=2):
    """A number, small, on a ground that lets the picture through."""
    photo.write(picture, x, y, text, colour, size, 0.7)


def grid(picture, view, box, size, step=0):
    """Lines every few pixels of the drawing with their numbers, to read places off instead of guessing them."""
    scale = size / (box[2] - box[0]) / view.scale  # pixels here for one there
    if not step:
        step = next((s for s in (5, 10, 20, 25, 50, 100, 200, 250, 500) if s * scale >= 44), 1000)
    left, top = view.x + box[0] * view.scale, view.y - box[3] * view.scale
    for axis, begin, many in ((1, left, picture.shape[1]), (0, top, picture.shape[0])):
        for n in range(int(np.ceil(begin / step)), int((begin + many / scale) / step) + 1):
            at = round((n * step - begin) * scale)
            if 0 <= at < many:
                line = picture[:, at] if axis else picture[at]
                line[:] = 0.55 * line + 0.45 * np.array([0.1, 0.45, 0.9])
                write(picture, *((at + 1, 0) if axis else (0, at + 1)), n * step)
    return step


# ---------------------------------------------------------------- the edge of the hair
def compare(drawn, who, hair_from):
    """Where drawing and model disagree. `drawn`: 1 hair, 2 skin, 3 paper, 0 anything else, which never counts; `who`:
    owner of every pixel, from `hair_from` on it is hair. Gives the overlap 0..1 and the masks (missing, too much)."""
    mine = who >= hair_from
    known = drawn > 0
    both = (drawn == 1) & mine
    missing, over = (drawn == 1) & ~mine, (drawn >= 2) & mine
    return float(both.sum() / max((known & (both | missing | over)).sum(), 1)), missing, over


def dump(views, colours=None):
    return json.dumps(
        {"views": {k: v.data() for k, v in views.items()}, "colours": colours}, ensure_ascii=False
    )


def load(text):
    raw = json.loads(text) if text else {"views": {}}
    return {k: View(**v) for k, v in raw["views"].items()}, raw.get("colours")
