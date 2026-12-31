# SPDX-License-Identifier: GPL-3.0-only
"""The numbers of a head (`head.build`) from lines traced on a front and a side view. No bpy.

Nothing here is pulled at after it is a mesh: the numbers move, and the head is built anew from them, so no fold and no
turned face can come of it. The built head is measured the same way as the drawing, and what is still off goes back into
the numbers.

Units are those of `head`: half the face width is 1, x to her left, y back, z up from the chin."""

from __future__ import annotations

import copy

import numpy as np

from . import head

WIDEST = 0.97  # half the width of the face in the numbers of a head
SIDES = {"L": 1, "R": -1}
NEEDS = ("eye", "mouth", "jaw")


def _resample(line, count, closed=False):
    p = np.asarray(line, float)
    if closed:
        p = np.vstack([p, p[:1]])
    far = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    at = np.linspace(0, far[-1], count + 1)[:-1] if closed else np.linspace(0, far[-1], count)
    return np.stack([np.interp(at, far, p[:, k]) for k in (0, 1)], 1)


def _steady(x, y):
    """A curve through (x, y) that never turns back where the points do not (Fritsch-Carlson)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    h, d = np.diff(x), np.diff(y) / np.diff(x)
    m = np.r_[d[0], np.where(d[:-1] * d[1:] > 0, 2 * d[:-1] * d[1:] / (d[:-1] + d[1:] + 1e-12), 0), d[-1]]

    def at(q):
        q = np.asarray(q, float)
        i = np.clip(np.searchsorted(x, q) - 1, 0, len(h) - 1)
        t = (q - x[i]) / h[i]
        inside = (
            (1 + 2 * t) * (1 - t) ** 2 * y[i]
            + t * (1 - t) ** 2 * h[i] * m[i]
            + t**2 * (3 - 2 * t) * y[i + 1]
            + t**2 * (t - 1) * h[i] * m[i + 1]
        )
        return np.where(
            q < x[0], y[0] + (q - x[0]) * m[0], np.where(q > x[-1], y[-1] + (q - x[-1]) * m[-1], inside)
        )

    return at


def _lids(ring):
    """(upper, lower) lid of a closed eye opening, both from the inner corner to the outer one."""
    ring = np.asarray(ring, float)
    ring = np.roll(ring, -int(ring[:, 0].argmin()), axis=0)
    end = int(ring[:, 0].argmax())
    one, two = ring[: end + 1], np.vstack([ring[end:], ring[:1]])[::-1]
    return (one, two) if one[:, -1].mean() > two[:, -1].mean() else (two, one)


class Drawn:
    """What the traced lines say, in units of the head. A line may be there for one eye or both: then their mean counts.

    `marks`: {"chin": row, "crown": row, "half": half the face width in pixels}."""

    def __init__(self, traced, marks):
        lines, views = traced["lines"], traced["views"]
        self.middle = float(views["front"])
        try:
            self.chin, self.crown, half = (float(marks[k]) for k in ("chin", "crown", "half"))
        except (KeyError, TypeError, ValueError):
            raise ValueError(
                'marks 写 {"chin": 下巴那行, "crown": 颅顶那行（不含头发）, "half": 脸的半宽（像素，不含耳朵）}'
            ) from None
        if not (self.crown < self.chin and half > 4):
            raise ValueError("marks 不对：crown 要在 chin 上面，half 是正的像素数")
        self.unit = WIDEST / half
        self.lines = lines
        if missing := [n for n in NEEDS if not self._names(n)]:
            raise ValueError(
                f"描线里没有 {'、'.join(missing)}：要 eye.L（闭合的眼裂）、mouth、jaw.L，左右给一边就行"
            )
        self.high = (self.chin - self.crown) * self.unit
        self.eye = self._eye()
        self.mouth = self._mouth()
        self.jaw = self._jaw()
        self.iris = self._oval("iris")
        self.brow = self._open("brow", 6)
        self.lash = self._open("lash", 24)
        self.crease = self._open("crease", 12)
        self.profile = self._profile(lines.get("profile"))

    def _names(self, name):
        return [n for n in (name, f"{name}.L", f"{name}.R") if n in self.lines]

    def flat(self, points):
        p = np.asarray(points, float)
        return np.stack([(p[:, 0] - self.middle) * self.unit, (self.chin - p[:, 1]) * self.unit], 1)

    def _sides(self, name):
        """Every drawing of a line, as if it were her left one."""
        for side, sign in SIDES.items():
            if (line := self.lines.get(f"{name}.{side}")) is not None:
                yield self.flat(line["points"]) * [sign, 1]

    def _eye(self, count=13):
        """The opening as its two lids, `count` points each."""
        found = [[_resample(lid, count) for lid in _lids(ring)] for ring in self._sides("eye")]
        return np.mean(found, axis=0)

    def _mouth(self):
        p = self.flat(self.lines[self._names("mouth")[0]]["points"])
        return float(np.median(p[:, 1])), float(np.ptp(p[:, 0]) / 2)

    def _jaw(self):
        """Half width of the face by height: [(z, x), ...] from the bottom up."""
        z, found = np.linspace(0, 1, 60) * self.high, []
        for p in self._sides("jaw"):
            p = p[np.argsort(p[:, 1])]
            found.append(np.where((z >= p[0, 1]) & (z <= p[-1, 1]), np.interp(z, p[:, 1], p[:, 0]), np.nan))
        good = ~np.isnan(found).all(0)
        return np.stack([z[good], np.nanmean(np.array(found)[:, good], axis=0)], 1)

    def _oval(self, name):
        """[x, z, half width, half height]; the lids may hide the top and the bottom, so the sides tell the size."""
        found = []
        for p in self._sides(name):
            wide = np.ptp(p[:, 0]) / 2
            seen = np.ptp(p[:, 1]) / 2
            tall = max(seen, wide)
            low = p[:, 1].min()
            found.append([(p[:, 0].min() + p[:, 0].max()) / 2, low + tall, wide, tall])
        return np.mean(found, axis=0) if found else None

    def _open(self, name, count):
        """A line that starts at the nose."""
        found = [_resample(p[np.argsort(p[:, 0])], count) for p in self._sides(name)]
        return np.mean(found, axis=0) if found else None

    def _profile(self, line):
        """[(z, y), ...] from the bottom up; how deep the whole lies is not known yet."""
        if line is None:
            return None
        ahead = {"right": -1, "left": 1}.get(line["view"])
        if ahead is None:
            raise ValueError("profile 要描在侧面图上，view 写 right（脸朝图左）或 left")
        p = np.asarray(line["points"], float)
        z, y = (self.chin - p[:, 1]) * self.unit, -ahead * p[:, 0] * self.unit
        steps = np.arange(np.ceil(z.min() / 0.03), np.floor(z.max() / 0.03) + 1) * 0.03
        front = []
        for a in steps:  # an outline may hang over: what stands farthest forward counts
            cross = np.flatnonzero((z[:-1] - a) * (z[1:] - a) <= 0)
            share = (a - z[cross]) / np.where(z[cross + 1] == z[cross], 1, z[cross + 1] - z[cross])
            front.append((y[cross] + share * (y[cross + 1] - y[cross])).min() if len(cross) else np.nan)
        front = np.array(front)
        good = np.isfinite(front)
        return np.stack([steps[good], front[good]], 1)


def silhouette(p, faces, z, skip=()):
    """Half width of a built half head at every height, without the points in `skip`."""
    edges = np.vstack([np.asarray(faces)[:, [k, (k + 1) % 4]] for k in range(4)])
    if len(skip):
        edges = edges[~np.isin(edges, skip).any(1)]
    a, b = p[edges[:, 0]], p[edges[:, 1]]
    out = []
    for h in z:
        on = (a[:, 2] - h) * (b[:, 2] - h) <= 0
        t = (h - a[on, 2]) / np.where(b[on, 2] == a[on, 2], 1, b[on, 2] - a[on, 2])
        out.append(np.max(a[on, 0] + (b[on, 0] - a[on, 0]) * t, initial=0.0))
    return np.array(out)


def midline(p, faces, z):
    """How far forward a built half head comes on its middle at every height."""
    edges = np.vstack([np.asarray(faces)[:, [k, (k + 1) % 4]] for k in range(4)])
    edges = edges[(p[edges][:, :, 0] < 1e-6).all(1)]
    a, b = p[edges[:, 0]], p[edges[:, 1]]
    out = []
    for h in z:
        on = (a[:, 2] - h) * (b[:, 2] - h) <= 0
        t = (h - a[on, 2]) / np.where(b[on, 2] == a[on, 2], 1, b[on, 2] - a[on, 2])
        out.append(np.min(a[on, 1] + (b[on, 1] - a[on, 1]) * t, initial=np.inf))
    return np.array(out)


def limit(p, faces):
    """Where the points of a half model end up once it is mirrored and subdivided: what is seen is the smooth surface,
    and it cuts every tip off."""
    p, faces = np.asarray(p, float), np.asarray(faces)
    on = p[:, 0] < 1e-6
    other = np.arange(len(p)) + len(p)
    other[on] = np.flatnonzero(on)
    whole = np.vstack([p, p * [-1, 1, 1]])
    quads = np.vstack([faces, other[faces][:, ::-1]])
    many = np.bincount(quads.ravel(), minlength=len(whole))
    corner = np.zeros_like(whole)
    for k in range(4):
        np.add.at(corner, quads[:, k], whole[quads[:, (k + 2) % 4]])
    pairs = np.vstack([quads[:, [k, (k + 1) % 4]] for k in range(4)])
    pairs, times = np.unique(np.sort(pairs, 1), axis=0, return_counts=True)
    edge, count = np.zeros_like(whole), np.zeros(len(whole))
    for a, b in (pairs.T, pairs.T[::-1]):
        np.add.at(edge, a, whole[b])
        np.add.at(count, a, 1)
    n = np.maximum(many, 1)[:, None]
    out = (n * n * whole + 4 * edge + corner) / (n * (n + 5))
    rim = np.zeros(len(whole), bool)
    rim[pairs[times == 1].ravel()] = True
    keep = rim | (many == 0) | (count != many)
    out[keep] = whole[keep]
    return out[: len(p)]


def _every(n, change):
    """`change` on every point of the numbers of a head that lies on its skin."""
    n = copy.deepcopy(n)
    put = lambda rows: change(np.array(rows, float)).tolist()  # noqa: E731
    n["surface"], n["eye"], n["lips"] = put(n["surface"]), put(n["eye"]), put(n["lips"])
    n["ear"]["outline"] = put(n["ear"]["outline"])
    n["edges"] = {k: put(v) for k, v in n["edges"].items()}
    n["features"]["brow"] = put(n["features"]["brow"])
    return n


def _pull(at, goes, reach):
    """A soft move of the plane that takes the points `at` by `goes` and ends at `reach`."""
    near = lambda q: np.maximum(1 - np.linalg.norm(q[:, None] - at[None], axis=2) / reach, 0)  # noqa: E731
    bell = lambda r: r**4 * (5 - 4 * r)  # noqa: E731  Wendland
    w = np.linalg.solve(bell(near(at)) + 1e-3 * np.eye(len(at)), goes)
    return lambda q: bell(near(q)) @ w


def _bell(x, wide):
    return np.exp(-((x / wide) ** 2))


def ears(n, p):
    """The points of a built head that are ear: they stand out from the face and are no part of its outline."""
    outline = np.array(n["ear"]["outline"], float)
    low, high = outline.min(0) - 0.12, outline.max(0) + 0.12
    return np.flatnonzero(((p > low) & (p < high)).all(1) & (p[:, 0] > 0.8 * WIDEST))


def _first(base, drawn):
    """Heights, eye and mouth put where they are drawn. Widths and depth follow from what comes out."""
    n = copy.deepcopy(base)
    upper, lower = _lids(np.array(base["eye"], float)[:, [0, 2]])
    eye_was = (upper[:, 1].max() + lower[:, 1].min()) / 2
    eye_is = (drawn.eye[0][:, 1].max() + drawn.eye[1][:, 1].min()) / 2
    lips = np.array(base["lips"], float)
    mouth_was = float(lips[:, 2].mean())
    top = float(np.array(base["surface"], float)[:, 2].max())
    was, now = [0, mouth_was, eye_was, top], [0, drawn.mouth[0], eye_is, drawn.high]
    if drawn.profile is not None:  # the tip of the nose has a height of its own
        mid = np.array([q for q in base["surface"] if q[0] == 0 and mouth_was < q[2] < eye_was])
        low, high = drawn.mouth[0] + 0.05, eye_is
        part = drawn.profile[(drawn.profile[:, 0] > low) & (drawn.profile[:, 0] < high)]
        if len(mid) and len(part):
            was.insert(2, float(mid[mid[:, 1].argmin(), 2]))
            now.insert(2, float(part[part[:, 1].argmin(), 0]))
    if (np.diff(now) <= 0.02).any():
        raise ValueError("五官的高低顺序不对：从下往上要是下巴、嘴、鼻尖、眼睛、颅顶；检查 marks 和描线")
    rise = _steady(was, now)

    def lift(q):
        q[:, 2] = rise(q[:, 2])
        return q

    n = _every(n, lift)
    centre = np.array(n["neck"]["centre"], float)
    n["neck"]["centre"] = [0, float(centre[1]), float(centre[2] + rise(0.2) - 0.2)]

    # the mouth: as wide as drawn, the skin beside it goes along
    lips = np.array(n["lips"], float)
    wide = drawn.mouth[1] / lips[:, 0].max()
    middle = lips[:, 2].mean()

    def widen(q):
        near = _bell(q[:, 0], 0.3) * _bell(q[:, 2] - middle, 0.12)
        q[:, 0] *= 1 + (wide - 1) * near
        return q

    n = _every(n, widen)
    lips[:, 0] *= wide
    lips[:, 2] = middle + (lips[:, 2] - middle)
    n["lips"] = lips.tolist()

    # the eye: lid by lid, the same share of the way from corner to corner
    ring = np.array(n["eye"], float)
    flat = ring[:, [0, 2]]
    old = [_resample(lid, len(drawn.eye[0])) for lid in _lids(flat)]
    at = np.vstack([old[0], old[1][1:-1]])
    goes = np.vstack([drawn.eye[0], drawn.eye[1][1:-1]]) - at
    pull = _pull(at, goes, 0.55)

    def follow(q):
        front = np.clip((1.0 - q[:, 1]) / 0.4, 0, 1)[:, None]
        move = pull(np.c_[np.abs(q[:, 0]), q[:, 2]]) * front
        move[:, 0] *= np.clip(np.abs(q[:, 0]) / 0.1, 0, 1)  # the middle stays the middle
        q[:, [0, 2]] += move
        return q

    deep = lambda q: np.interp(q[:, 0], *np.sort(ring[:, :2], axis=0).T)  # noqa: E731
    n = _every(n, follow)
    whole = np.vstack([drawn.eye[1], drawn.eye[0][::-1][1:-1]])[::2]
    n["eye"] = np.c_[whole[:, 0], deep(whole), whole[:, 1]].tolist()
    return _skull(n, eye_is, drawn.high)


def _skull(n, eye, high):
    """Above the brow a head is round. No drawing shows it under the hair, so it becomes an egg of the drawn height."""
    p = np.vstack([n["surface"], *n["edges"].values()]).astype(float)
    low = eye + 0.3 * (high - eye)
    near = p[(np.abs(p[:, 2] - low) < 0.25) & (np.abs(p[:, 0]) < WIDEST * 1.15)]
    front, back, wide = near[:, 1].min(), near[:, 1].max(), max(np.abs(near[:, 0]).max(), WIDEST * 1.03)
    centre = np.array([0, (front + back) / 2, low])
    size = np.array([wide, (back - front) / 2, high - low])

    def change(q):
        v = q - centre
        far = np.linalg.norm(v / size, axis=1)
        k = np.clip(v[:, 2] / (0.45 * size[2]), 0, 1)
        k = k * k * (3 - 2 * k)
        return centre + v * (1 + (1 / np.maximum(far, 1e-3) - 1) * k)[:, None]

    out = _every(n, change)
    out["eye"], out["lips"], out["ear"] = n["eye"], n["lips"], n["ear"]
    return out


def nape(n, y):
    """The same face on a neck that stands at depth `y`: the back of the head goes along, so the nape keeps its form."""
    was = n["neck"]["centre"][1]

    def change(q):
        k = np.clip((q[:, 1] - 0.55) / (was - 0.55), 0, 1)
        q[:, 1] += (y - was) * k * k * (3 - 2 * k)
        return q

    out = _every(n, change)
    out["eye"], out["lips"] = n["eye"], n["lips"]
    out["neck"]["centre"][1] = float(y)
    return out


def _widths(n, drawn, have, z):
    """Bring the outline of the face to the drawn one; above what is drawn it fades back to the full width."""
    want = np.interp(z, *drawn.jaw.T)
    share = np.clip(want / np.maximum(have, 1e-3), 0.75, 1.33)
    top = z[-1]

    def change(q):
        k = np.interp(q[:, 2], z, share)
        k = 1 + (k - 1) * np.clip(1 - (q[:, 2] - top) / 0.5, 0, 1)
        side = np.clip((np.abs(q[:, 0]) - 0.1) / 0.35, 0, 1)  # nose and mouth keep their width
        q[:, 0] *= 1 + (k - 1) * side
        return q

    out = _every(n, change)
    out["eye"], out["lips"], out["ear"] = n["eye"], n["lips"], n["ear"]
    return out


def _depths(n, drawn, have, z, want):
    """Bring the middle of the face to the drawn profile: the broad part with the cheeks, the nose by itself."""
    off = want - have
    k = np.exp(-(np.arange(-6, 7) ** 2) / 18)
    broad = np.convolve(np.pad(off, 6, mode="edge"), k / k.sum(), "valid")

    def change(q):
        front = np.clip((1.1 - q[:, 1]) / 0.6, 0, 1)
        past = np.clip(1 - np.maximum(q[:, 2] - z[-1], 0) / 0.4, 0, 1)
        q[:, 1] += np.interp(q[:, 2], z, broad) * past * front * _bell(q[:, 0], 0.6)
        q[:, 1] += np.interp(q[:, 2], z, off - broad) * past * front * _bell(q[:, 0], 0.12)
        return q

    return _every(n, change)


def solve(base, traced, marks, rounds=5):
    """(numbers of the head, what is still off in units of the head) for lines traced from a drawing."""
    drawn = Drawn(traced, marks)
    n = _first(base, drawn)
    low = max(0.12, drawn.jaw[0, 0])
    z = np.linspace(low, drawn.jaw[-1, 0], 24)
    best = None
    for turn in range(rounds + 1):
        p, faces, parts = head.build(n)
        seen = limit(p, faces)
        wide = silhouette(seen, faces, z, ears(n, p))
        off = {"jaw": float(np.abs(wide - np.interp(z, *drawn.jaw.T)).max())}
        if drawn.profile is not None:
            row = drawn.profile[(drawn.profile[:, 0] > 0.08)]
            deep = midline(seen, faces, row[:, 0])
            level = float(np.median(deep[-4:] - row[-4:, 1]))  # where the drawing ends above, the head stays
            want = row[:, 1] + level
            keep = np.isfinite(deep) & (np.abs(row[:, 0] - drawn.mouth[0]) > 0.03)  # not into the mouth
            off["profile"] = float(np.abs(want - deep)[keep].max())
        lid = p[parts["lid"]]
        off["eye"] = float(_gap(lid[:, [0, 2]], np.vstack([drawn.eye[0], drawn.eye[1]])).max())
        off["mouth"] = abs(float(p[parts["lips"]][:, 2].mean()) - drawn.mouth[0])
        if best is None or max(off.values()) < max(best[1].values()):
            best = n, off
        if turn == rounds:
            break
        n = _widths(n, drawn, wide, z)
        if drawn.profile is not None:
            n = _depths(n, drawn, deep[keep], row[keep, 0], want[keep])
    n, off = best
    n["high"] = drawn.high
    n = _ear(n, drawn)
    return _face(n, drawn, head.build(n)[0]), {k: round(v, 4) for k, v in off.items()}, drawn


def crisp(points, faces, drawn, rounds=30):
    """Move the front of a built head until its smooth surface runs along the drawn profile: a tip that is one row of
    points wide is flattened by smoothing, so its point has to stand further out than the drawing."""
    if drawn.profile is None:
        return points
    p = points.copy()
    row = drawn.profile[drawn.profile[:, 0] > 0.08]
    k = np.flatnonzero(
        (p[:, 0] < 1e-6) & (p[:, 2] > row[0, 0]) & (p[:, 2] < row[-1, 0] - 0.05) & (p[:, 1] < 0.55)
    )
    front = midline(limit(p, faces), faces, p[k, 2])
    k = k[np.abs(limit(p, faces)[k, 1] - front) < 0.02]  # the skin, not the mouth behind it
    k = k[np.abs(p[k, 2] - drawn.mouth[0]) > 0.05]
    k = k[np.argsort(p[k, 2])]
    start = p[k, 2].copy()
    seen = limit(p, faces)[k]
    level = np.median((seen[:, 1] - np.interp(seen[:, 2], *row.T))[-4:])
    pushed = np.zeros(len(k))
    narrow = _bell(points[:, 0], 0.1) * (points[:, 1] < 0.9)
    for _ in range(rounds):
        seen = limit(p, faces)[k]
        pushed += np.clip(np.interp(seen[:, 2], *row.T) + level - seen[:, 1], -0.03, 0.03)
        pushed = np.clip(pushed, -0.15, 0.15)
        fade = np.interp(points[:, 2], [start[0] - 0.06, start[0], start[-1], start[-1] + 0.1], [0, 1, 1, 0])
        p[:, 1] = points[:, 1] + np.interp(points[:, 2], start, pushed) * narrow * fade
    return p


def _edges(faces):
    """(pairs of points, how many faces each has)."""
    sides = np.vstack([np.asarray(faces)[:, [k, (k + 1) % 4]] for k in range(4)])
    return np.unique(np.sort(sides, 1), axis=0, return_counts=True)


def earless(n, points, faces):
    """The same head with its ears replaced by the skin that would be there: it goes on bending as it does around them."""
    edges = _edges(faces)[0]
    on = np.isin(np.arange(len(points)), ears(n, points))
    for _ in range(2):  # the root of the ear goes along
        near = np.zeros(len(points), bool)
        near[edges[on[edges].any(1)].ravel()] = True
        on = near
    bend = np.zeros((len(points), len(points)))
    bend[edges[:, 0], edges[:, 1]] = bend[edges[:, 1], edges[:, 0]] = 1
    bend = bend / np.maximum(bend.sum(1, keepdims=True), 1) - np.eye(len(points))
    p = points.copy()
    p[on] = np.linalg.lstsq(bend[:, on], -bend[:, ~on] @ points[~on], rcond=None)[0]
    return p


def _loop(pairs):
    """The points of a closed edge in order."""
    after = {}
    for a, b in pairs:
        after.setdefault(int(a), []).append(int(b))
        after.setdefault(int(b), []).append(int(a))
    if not after or any(len(v) != 2 for v in after.values()):
        raise ValueError("耳朵四周的边不是一个圈，接不上")
    ring, last = [min(after)], None
    while True:
        step = next(v for v in after[ring[-1]] if v != last)
        if step == ring[0]:
            break
        last = ring[-1]
        ring.append(step)
    if len(ring) != len(after):
        raise ValueError("耳朵四周的边不止一个圈，接不上")
    return ring


def _bowl(at, height):
    """The smooth skin (a quadric) through heights over a plane."""
    terms = lambda q: np.stack([np.ones(len(q)), *q.T, q[:, 0] ** 2, q[:, 0] * q[:, 1], q[:, 1] ** 2], 1)  # noqa: E731
    w = np.linalg.lstsq(terms(at), height, rcond=None)[0]
    return lambda q: terms(q) @ w


def graft(n, points, faces, ear, sides):
    """(which points of the head stay, all points, polygons): a finished ear sewn into the side of a
    head without ears. `ear`, `sides`: a patch of a finished head around its left ear, cut out with some skin.

    The patch is taken off the skin it grew on and laid on this one, so the ear stands out as it did before."""
    outline = np.array(n["ear"]["outline"], float)
    pairs, times = _edges(sides)
    rim = _loop(pairs[times == 1])

    def flat(out):
        """Coordinates (forwards, up, out) of a side of the head."""
        up = np.array([0, 0, 1.0]) - out[2] * out
        up /= np.linalg.norm(up)
        return np.stack([np.cross(up, out), up, out])

    e = ear - ear[rim].mean(0)
    out = np.linalg.svd(e[rim], full_matrices=False)[2][2]
    e = e @ flat(out * np.sign(out[0])).T
    e[:, 2] -= _bowl(e[rim, :2], e[rim, 2])(e[:, :2])
    # Its outer skin lies flat on the head; inwards the ear rises as it did.
    ways = _edges(sides)[0]
    steps = np.full(len(e), 9)
    steps[rim] = 0
    for k in range(1, 4):
        near = ways[(steps[ways] == k - 1).any(1)].ravel()
        steps[near] = np.minimum(steps[near], k)
    e[:, 2] *= np.array([0, 0.35, 0.8])[np.minimum(steps, 2)] * (steps < 3) + (steps >= 3)
    proud = e[:, 2] > 0.15 * e[:, 2].max()
    e *= np.ptp(outline[:, 2]) / np.ptp(e[proud, 1])
    e[:, :2] -= (e[proud, :2].max(0) + e[proud, :2].min(0)) / 2

    spot = np.array([0, outline[:, 1].mean(), outline[:, 2].mean()])
    wide = 1.3 * np.abs(e[:, :2]).max()
    side = points[:, 0] > 0.5 * WIDEST
    near = side & (np.linalg.norm((points - spot)[:, 1:], axis=1) < wide)
    spot[0] = points[near, 0].mean()
    out = np.linalg.svd(points[near] - points[near].mean(0), full_matrices=False)[2][2]
    turn = flat(out * np.sign(out[0]))
    q = (points - spot) @ turn.T
    skin = _bowl(q[near, :2], q[near, 2])
    rest = q[near, 2] - skin(q[near, :2])  # what the quadric leaves out
    w = 1 / (np.linalg.norm(e[:, None, :2] - q[None, near, :2], axis=2) ** 3 + 1e-5)
    e[:, 2] += skin(e[:, :2]) + (w * rest).sum(1) / w.sum(1)

    # The skin under the patch goes, and a little around it for the seam.
    ring = e[rim, :2]
    middle = ring.mean(0)
    under = np.zeros(len(points), bool)
    under[side] = _inside(q[side, :2], middle + 1.08 * (ring - middle))
    faces = np.asarray(faces)
    gone = under[faces].any(1)
    pairs, times = _edges(faces[~gone])
    old, was = _edges(faces)
    known = {tuple(v) for v in old[was == 1]}
    hole = _loop([v for v in pairs[times == 1] if tuple(v) not in known])

    def around(at):
        angle = np.unwrap(np.arctan2(*(at - middle).T[::-1]))
        return angle, angle[-1] > angle[0]

    keep = np.unique(faces[~gone])
    place = np.full(len(points), -1)
    place[keep] = np.arange(len(keep))
    outer, inner = np.array(hole), np.array(rim)
    if not around(q[outer, :2])[1]:
        outer = outer[::-1]
    if not around(e[inner, :2])[1]:
        inner = inner[::-1]
    start = np.argmin(np.linalg.norm(q[outer, :2] - e[inner[0], :2], axis=1))
    outer = np.roll(outer, -start)
    a, b = np.append(q[outer], q[outer[:1]], 0), np.append(e[inner], e[inner[:1]], 0)
    far = lambda i, j: np.linalg.norm(a[i] - b[j])  # noqa: E731
    outer, inner = place[outer], inner + len(keep)
    seam, i, j = [], 0, 0
    while i < len(outer) or j < len(inner):  # the shorter way across, step by step
        m, k = outer[i % len(outer)], inner[j % len(inner)]
        if j == len(inner) or (i < len(outer) and far(i + 1, j) < far(i, j + 1)):
            seam.append([m, outer[(i + 1) % len(outer)], k])
            i += 1
        else:
            seam.append([m, inner[(j + 1) % len(inner)], k])
            j += 1
    polygons = [*place[faces[~gone]].tolist(), *(np.asarray(sides) + len(keep)).tolist(), *seam]
    polygons = [[int(v) for v in f] for f in polygons]
    # Ease the two outer rows of the patch and the edge of the hole into each other.
    p = np.vstack([points[keep], e @ turn + spot])
    beside = [set() for _ in p]
    for f in polygons:
        for k, v in enumerate(f):
            beside[v] |= {f[k - 1], f[(k + 1) % len(f)]}
    loose = [*outer, *(np.flatnonzero(steps < 2) + len(keep))]
    for _ in range(12):
        p[loose] = [0.5 * p[v] + 0.5 * p[list(beside[v])].mean(0) for v in loose]
    return keep, p, polygons


def _ear(n, drawn):
    """An ear reaches from the brow down to the underside of the nose, whoever wears it."""
    n = copy.deepcopy(n)
    outline = np.array(n["ear"]["outline"], float)
    top = float(drawn.brow[:, 1].mean()) if drawn.brow is not None else float(drawn.eye[0][:, 1].max()) + 0.15
    low = float(drawn.eye[1][:, 1].min()) - 0.12
    if drawn.profile is not None:
        part = drawn.profile[
            (drawn.profile[:, 0] > drawn.mouth[0] + 0.1) & (drawn.profile[:, 0] < low + 0.12)
        ]
        low = float(part[np.argmin(part[:, 1]), 0]) - 0.04
    z = outline[:, 2]
    outline[:, 2] = low + (z - z.min()) * (top - low) / np.ptp(z)
    middle = outline[:, 1].mean()
    outline[:, 1] = middle + (outline[:, 1] - middle) * min(1.25, (top - low) / np.ptp(z) * 0.9)
    n["ear"]["outline"] = outline.tolist()
    return n


def _gap(points, line):
    """Distance of every point to a line given by points."""
    a, b = line[:-1], line[1:]
    d = b - a
    t = np.clip(((points[:, None] - a) * d).sum(2) / np.maximum((d**2).sum(1), 1e-12), 0, 1)
    return np.linalg.norm(points[:, None] - (a + t[..., None] * d), axis=2).min(1)


def _on(p, flat):
    """How deep the front of a built head lies at these places (x, z)."""
    front = p[p[:, 1] < 0.9]
    far = np.linalg.norm(flat[:, None] - front[None][..., [0, 2]], axis=2)
    out = []
    for row in far:
        near = np.argsort(row)[:12]
        near = near[front[near, 1] < front[near, 1].min() + 0.15]  # not into the socket
        w = 1 / (row[near] + 1e-3) ** 2
        out.append(float((front[near, 1] * w).sum() / w.sum()))
    return np.array(out)


def _face(n, drawn, p):
    """Iris, lash and brow as they are drawn."""
    f = n["features"]
    upper = drawn.eye[0]
    if drawn.iris is not None:
        x, z, wide, tall = drawn.iris
        f["iris"] = [float(q) for q in (x, z, wide, tall)]
        f["shine"] = [float(x - 0.3 * wide), float(z + 0.35 * tall), float(0.2 * wide)]
    if drawn.lash is not None:
        t = np.linspace(0, 1, len(upper))
        thick = np.interp(upper[:, 0], *drawn.lash.T) - upper[:, 1]
        thick = np.clip(thick, 0.01, 0.3)
        f["lash"] = [[float(a), float(b)] for a, b in zip(t * 0.88, thick, strict=True)] + [[1, 0.004]]
        tip = drawn.lash[-1] - upper[-1]
        if tip[0] > 0.02:
            deep = _on(p, np.array([upper[-1], drawn.lash[-1]]))
            f["wing"] = [float(tip[0]), float(min(deep[1] - deep[0], 0.7 * tip[0]) - 0.02), float(tip[1])]
    if drawn.brow is not None:
        f["brow"] = np.c_[drawn.brow[:, 0], _on(p, drawn.brow) - 0.015, drawn.brow[:, 1]].tolist()
    if drawn.crease is not None:
        f["crease"] = np.c_[drawn.crease[:, 0], _on(p, drawn.crease) - 0.006, drawn.crease[:, 1]].tolist()
    return n


# --- what the picture says about colour -------------------------------------------------------------------------------


def _inside(points, ring):
    """Which points lie in a closed outline."""
    a, b = ring, np.roll(ring, -1, axis=0)
    x, z = points[:, None, 0], points[:, None, 1]
    over = (a[None, :, 1] > z) != (b[None, :, 1] > z)
    rise = np.where(b[:, 1] == a[:, 1], 1e-12, b[:, 1] - a[:, 1])
    return (over & (x < (b[:, 0] - a[:, 0]) * (z - a[:, 1]) / rise + a[:, 0])).sum(1) % 2 == 1


def _blend(at, colours, want, wide):
    """Colours at the places `want`, each the mean of the seen ones near it; what nobody sees takes the nearest."""
    far = (((want[:, None] - at[None]) / wide) ** 2).sum(2)
    w = np.exp(-(far - far.min(1, keepdims=True)))
    return w @ colours / w.sum(1, keepdims=True)


def colours(rgb, drawn, size=48):
    """What is painted where, read off the front view: {"skin", "lash", "brow", "mouth": rgb, "iris", "white": pictures}.

    An iris is told by how far out and how high a place on it is. So it comes out clean and the same on both eyes, and
    the part under the lid is carried on from what can be seen; it is no cut-out of the drawing."""
    tall, wide = rgb.shape[:2]

    def pick(flat):
        x = np.clip(np.round(flat[:, 0] / drawn.unit + drawn.middle).astype(int), 0, wide - 1)
        y = np.clip(np.round(drawn.chin - flat[:, 1] / drawn.unit).astype(int), 0, tall - 1)
        return rgb[y, x]

    def patch(low, high, step=0.012):
        x, z = np.meshgrid(np.arange(low[0], high[0], step), np.arange(low[1], high[1], step))
        return np.stack([x.ravel(), z.ravel()], 1)

    def dark(flat, share=30):
        c = pick(flat)
        grey = c.mean(1)
        return np.median(c[grey <= np.percentile(grey, share)], axis=0)

    height, half = drawn.mouth
    out = {"skin": np.median(pick(patch((-half, 0.35 * height), (half, 0.8 * height))), axis=0)}
    out["mouth"] = dark(patch((-0.7 * half, height - 0.03), (0.7 * half, height + 0.03), 0.004), 12)
    upper, lower = drawn.eye
    ring = np.vstack([upper, lower[::-1][1:-1]])
    sides = [s for s, sign in SIDES.items() if f"eye.{s}" in drawn.lines]
    signs = [SIDES[s] for s in sides]
    if drawn.lash is not None:
        t = np.linspace(0.25, 0.75, 5)[:, None, None]
        top = np.c_[upper[:, 0], np.interp(upper[:, 0], *drawn.lash.T)]
        band = (upper[None] * (1 - t) + top[None] * t)[:, 2:-2].reshape(-1, 2)
        out["lash"] = dark(band * [signs[0], 1], 50)
    if drawn.brow is not None:
        line = _resample(drawn.brow, 40)
        band = np.vstack([line + np.array([0.0, d]) for d in np.linspace(-0.02, 0.02, 7)])
        out["brow"] = dark(band * [signs[0], 1], 15)
    if drawn.iris is None:
        return out
    x, z, rx, rz = drawn.iris
    cells = patch(ring.min(0), ring.max(0), 0.006)
    cells = cells[_inside(cells, ring)]
    seen = np.vstack([pick(cells * [s, 1]) for s in signs])
    uv = np.tile((cells - [x, z]) / [rx, rz], (len(signs), 1))
    far = np.linalg.norm(uv, axis=1)
    side = np.linspace(-1, 1, size)
    u, v = (q.ravel() for q in np.meshgrid(side, side))
    r = np.minimum(np.hypot(u, v), 1)
    on = far < 0.97
    if on.sum() > 20:
        found = _blend(np.c_[far, uv[:, 1]][on], seen[on], np.c_[r, v], (0.05, 0.12))
        out["iris"] = found.reshape(size, size, 3)
    off = far > 1.12
    if off.sum() > 8:  # white only changes from the shade under the lid down
        low, high = ring[:, 1].min(), ring[:, 1].max()
        rows = np.linspace(low, high, size)
        height = np.tile(cells[:, 1], len(signs))[off]
        line = _blend(height[:, None], seen[off], rows[:, None], ((high - low) * 0.08,))
        out["white"] = np.repeat(line[:, None], 4, axis=1)
        out["white_span"] = (float(low), float(high))
    return out
