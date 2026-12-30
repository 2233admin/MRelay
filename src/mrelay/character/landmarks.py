"""Where eyes, ears, mouth, nose and chin are in a drawing, against where the model has them, and the move that puts the
model where front and side say together.

Nothing here knows a certain drawing: all sizes are shares of the head. The model is measured the same way as the
drawing, on a picture of it, so both sides of a difference mean the same thing."""

import math

import numpy as np

from ..vision import pixels
from . import likeness

INK = 0.35  # darker is ink or a lash
OWN = 0.7  # but on dark skin and beside dark hair only what is darker than this share of theirs
TAIL = 4  # times its line width the thin end of a lash goes on at most
HIGH = 240  # pixels: so high was the head on which the misses of `turn_of` were set
LASH = 0.0055  # half as thick as the ink of a lash is at least, as a share of the head: an outline is thinner


def skin_of(part, two):
    """The skin of a drawing: paper and white cloth are nearest to it, but have no colour of their own."""
    low, high = likeness.span(part)
    return (likeness.kinds(part, two) == 2) & (high - low > 0.4 * np.ptp(two[0]))


def ink_of(two):
    """How bright ink is at most in a drawing with these colours of skin and hair."""
    return min(INK, OWN * float(np.mean(two[0])), OWN * float(np.mean(two[1])))


def box_of(patch):
    rows, columns = patch
    return [int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1]


def _to_ink(grey, x, y, dx, dy, most, ink=INK):
    """From the last skin outwards to the darkest place of the outline next to it: that is the edge the drawing means."""
    height, width = grey.shape
    line = [
        grey[y + dy * k, x + dx * k]
        for k in range(max(int(most), 2))
        if 0 <= y + dy * k < height and 0 <= x + dx * k < width
    ]
    return float(np.argmin(line)) if line and min(line) < 2 * ink else 0.0


def read(part, two, view, given=None):
    """{name: {"box": [x0, y0, x1, y1]} or {"at": [x, y]}} of one drawn head, in pixels of `part`. `view` is front, right
    or left; a side view that is "right" looks to the left of the picture. `given` {name: box} wins over what is found."""
    given, size = dict(given or {}), part.shape[0]
    grey, skin, ink = part.mean(-1), skin_of(part, two), ink_of(two)
    dark = grey < ink
    out, ahead = {}, {"right": -1, "left": 1}.get(view, 0)

    lashes = []
    reach = max(LASH * size, 1)
    for patch in pixels.parts(pixels.shrunk(dark, reach), 4):
        x0, y0, x1, y1 = box_of(patch)
        wide, tall = x1 - x0, y1 - y0
        if wide <= 1.6 * tall or not 0.08 * size < wide < 0.45 * size:
            continue
        far = math.ceil((TAIL + 1) * reach)  # nothing farther off is asked about
        top, left = max(y0 - far, 0), max(x0 - far, 0)
        here = slice(top, y1 + far), slice(left, x1 + far)
        lash = np.zeros(dark[here].shape, bool)
        lash[patch[0] - top, patch[1] - left] = True
        on = skin[here][pixels.grown(lash, 2.5 * reach) & ~pixels.grown(lash, 1.5 * reach)].mean()
        if on > 0.15:
            # Its thin ends went with the thin lines: take them back, along the ink and not far.
            for _ in range(TAIL):
                lash = pixels.grown(lash, reach) & dark[here]
            lash[: max(y0 - round(reach) - top, 0)] = lash[y1 + round(reach) - top :] = False
            x0, _, x1, _ = box_of(np.nonzero(lash))
            x0, x1 = x0 + left + round(reach), x1 + left - round(reach)  # as if thinned like the rest
            lashes.append((wide * on, [x0, y0, x1, y1]))
    lashes = [b for _, b in sorted(lashes, reverse=True)[: 2 if view == "front" else 1]]
    names = ["eye"]
    if view == "front":  # her right eye is on the left of the picture
        lashes.sort()
        names = ["eye.R", "eye.L"] if len(lashes) > 1 else []
    for name, (x0, y0, x1, y1) in zip(names, lashes, strict=False):
        low, wide = y1, x1 - x0
        inner = slice(x0 + wide // 4, x1 - wide // 4)
        for y in range(y1, min(int(y0 + 0.9 * wide), size)):
            if (~skin[y, inner]).mean() < 0.12:
                break
            low = y + 1
        grow = round(reach)
        out[name] = {"box": [x0 - grow, y0 - grow, x1 + grow, low]}
    for name, box in given.items():
        out[name] = {"box": [int(q) for q in box]}
    eyes = [out[n]["box"] for n in ("eye", "eye.R", "eye.L") if n in out]
    if not eyes:
        return out
    top, bottom = min(b[1] for b in eyes), max(b[3] for b in eyes)
    left, right = min(b[0] for b in eyes), max(b[2] for b in eyes)

    patches = pixels.parts(skin, max(int(0.0006 * size * size), 6))
    if not patches:
        return out
    span = right - left if ahead else (right - left) / 2.4  # one eye wide
    under = lambda p: (p[0] > bottom) & (p[0] < bottom + span) & (p[1] > left) & (p[1] < right)  # noqa: E731
    below = [int(under(p).sum()) for p in patches]  # close under the eyes: farther down may be a bare body
    face = patches[int(np.argmax(below))]
    whole = np.zeros(skin.shape, bool)
    whole[face] = True

    marks = []  # drawn on the open skin, with nothing but skin around
    for patch in pixels.parts(~whole, 2):
        x0, y0, x1, y1 = box_of(patch)
        if y0 > bottom and x0 > 0 and y1 < size and x1 < skin.shape[1] and x1 - x0 < 0.12 * size:
            marks.append([x0, y0, x1, y1])
    wide = [b for b in marks if b[2] - b[0] >= 0.012 * size]
    if "mouth" not in out and wide:
        out["mouth"] = {"box": max(wide, key=lambda b: b[1])}

    if ahead:
        rows = np.arange(bottom, face[0].max() + 1)
        tips = {}
        for y in rows:
            line = np.flatnonzero(whole[y])
            if len(line):
                tips[y] = line.min() if ahead < 0 else line.max()
        upper = {y: x for y, x in tips.items() if "mouth" not in out or y < out["mouth"]["box"][1]}
        if upper:
            far = max(x * ahead for x in upper.values())
            at = [y for y, x in upper.items() if x * ahead >= far - 0.5]
            y = int(np.median(at))
            out["nose"] = {
                "at": [upper[y] + ahead * _to_ink(grey, upper[y], y, ahead, 0, 0.02 * size, ink), y]
            }
        out |= _profile(part, grey, whole, ahead, top, ink)
        low = int(face[0].max())
        x = int(np.median(face[1][face[0] == low]))
        out["chin"] = {"at": [x, low + _to_ink(grey, x, low, 0, 1, 0.02 * size, ink)]}
    else:
        middle = (left + right) // 2
        on = whole[:, max(middle - 3, 0) : middle + 4].any(1)
        start = out["mouth"]["box"][3] + 1 if "mouth" in out else None
        if (
            start is not None and on[start:].any()
        ):  # down from the mouth to the first line: below it may be a bare neck
            start += int(np.argmax(on[start:]))
            on[start + int(np.argmin(np.r_[on[start:], False])) :] = False
        line = np.flatnonzero(on)
        if len(line):
            low = int(line.max())
            out["chin"] = {"at": [middle, low + _to_ink(grey, middle, low, 0, 1, 0.02 * size, ink)]}

    low = out["chin"]["at"][1] if "chin" in out else size
    for name in {-1: ["ear"], 1: ["ear"], 0: ["ear.R", "ear.L"]}[ahead]:
        if name in out:
            continue
        away = -ahead if ahead else (-1 if name == "ear.R" else 1)  # to which side of the eye it lies
        edge = right if away > 0 else left
        found = []
        for patch in patches:
            if patch is face:
                continue
            x0, y0, x1, y1 = box_of(patch)
            gap = (x0 - edge) if away > 0 else (edge - x1)
            tall = y1 - y0
            level = top - 0.4 * span < y0 and y1 < low + 0.1 * span
            if level and tall > 0.35 * span and tall > (x1 - x0) and -0.2 * span < gap < 1.6 * span:
                found.append((gap, [x0, y0, x1, y1]))
        if found:
            out[name] = {"box": min(found)[1]}
    return out


def agree(drawn, most):
    """Take the chin out of every side view that puts it more than `most` pixels higher or lower than the front view. A
    point has one height in all views; where a bare neck runs into the jaw without a line, its lower end is no chin."""
    front = drawn.get("front", {}).get("chin")
    for view, told in drawn.items():
        if (
            front
            and view != "front"
            and "chin" in told
            and abs(told["chin"]["at"][1] - front["at"][1]) > most
        ):
            del told["chin"]


def _profile(part, grey, whole, ahead, top, ink=INK):
    """{"profile": {"line": [x, y, x, y, ...]}}: the edge of the face from the nose to the chin in a side view, wherever
    it stands against the paper. It ends where it turns under the chin."""
    size, line = part.shape[0], []
    for y in np.flatnonzero(whole.any(1)):
        if y < top:
            continue
        row = np.flatnonzero(whole[y])
        x = row.min() if ahead < 0 else row.max()
        x = x + ahead * _to_ink(grey, x, y, ahead, 0, 0.02 * size, ink)
        beyond = [int(x + ahead * k * size) for k in (0.025, 0.04)]
        if all(0 <= b < part.shape[1] and grey[y, b] > 0.9 and np.ptp(part[y, b]) < 0.1 for b in beyond):
            line.append([x, y])
    line = np.array(line, float)
    if len(line) < 0.05 * size:
        return {}
    line = max(np.split(line, np.flatnonzero(np.diff(line[:, 1]) > 2) + 1), key=len)
    line[:, 0] = smooth(line[:, 0])
    under = np.flatnonzero(np.abs(np.gradient(line[:, 0])) > 1.2)
    under = under[under > len(line) // 2]
    line = line[: under[0]] if len(under) else line
    return {"profile": {"line": line.ravel().tolist()}} if len(line) > 0.05 * size else {}


def smooth(values, reach=2):
    """Every number the mean of its neighbours; the ends keep to what is there."""
    padded = np.pad(np.asarray(values, float), reach, mode="edge")
    return np.convolve(padded, np.ones(2 * reach + 1) / (2 * reach + 1), "valid")


# Which numbers of a landmark can be trusted in which view, and how much. A side view tells depth, the front width;
# an ear seen from the front is half behind hair, so only its outer rim counts there.
def _numbers(name, told, view):
    """[(what, value, weight)], what is u (across the picture) or z (down it)."""
    kind = name.split(".")[0]
    if "at" in told:
        x, y = told["at"]
        if kind == "nose":
            return [("u", x, 1.0), ("z", y, 0.4)]
        return [("z", y, 1.0)] if view == "front" else [("z", y, 0.6)]
    x0, y0, x1, y1 = told["box"]
    if kind == "ear" and view == "front":
        return [("rim", x1 if name.endswith("L") else x0, 1.0)]
    share = 1.0 if view == "front" else 0.6
    return [("u", (x0 + x1) / 2, 1.0), ("z", (y0 + y1) / 2, share)]


def compare(drawn, model, unit):
    """[{"name", "view", "off": [across, down], "drawn", "model"}] in pixels of the drawing: what is where in both."""
    out = []
    for view, marks in drawn.items():
        for name, told in marks.items():
            if name not in model.get(view, {}) or name == "profile":
                continue
            one = {w: x for w, x, _ in _numbers(name, told, view)}
            two = {w: x for w, x, _ in _numbers(name, model[view][name], view)}
            row = {"name": name, "view": view}
            row["off"] = {w: round(float(two[w] - one[w]), 1) for w in one if w in two}
            row["size"] = round(float(max(abs(x) for x in row["off"].values()) * unit), 3)
            if "box" in told and "box" in model[view][name] and not (view == "front" and "ear" in name):
                a, b = told["box"], model[view][name]["box"]
                row["scale"] = [round((b[k + 2] - b[k]) / max(a[k + 2] - a[k], 1), 2) for k in (0, 1)]
            out.append(row)
    return out


def turn_of(drawn, spots, unit, middle, most=35, size=HIGH):
    """(degrees, middle column) of a side view: how far the drawing is turned toward the face, by which eye, mouth and
    nose lie where the model has them. An ear has no say: every hand draws it in another place, while the eye cannot
    leave the front of the face. Small misses count by their square, large ones only by their size: what is small, and
    how far the middle may be off, goes by the `size` of the drawn head in pixels.

    `drawn` {name: column}, counted so that the face looks to smaller columns; `spots` {name: [x, y, z]} the same
    landmarks of the model, x counted toward the viewer, or [[x, y, z], ...]: then it is the middle of what they span."""
    names = [n for n in ("eye", "mouth", "nose") if n in drawn and n in spots]
    if "eye" not in names or len(names) < 2:
        return None
    want = np.array([drawn[n] for n in names], float)
    at = [np.atleast_2d(np.asarray(spots[n], float)) for n in names]
    best, grain = None, size / HIGH
    for turn in np.arange(0, most + 0.5, 0.5):
        by = np.radians(turn)
        across = [(p[:, 1] * np.cos(by) + p[:, 0] * np.sin(by)) / unit for p in at]
        seen = np.array([(x.min() + x.max()) / 2 for x in across])
        for shift in np.arange(-8, 8.5, 0.5):
            miss = np.abs(want - middle - shift * grain - seen) / grain
            cost = np.where(miss < 4, miss**2 / 8, miss - 2).sum() + 0.05 * abs(shift)
            if best is None or cost < best[0] - 1e-9:
                best = cost, float(turn), float(middle + shift * grain)
    return best[1:]


def solve(rows, turns, unit):
    """{landmark without its side: [dx, dy, dz]} for her left half: the one move that explains front and side together.
    `rows` as `compare` gives them, with "weight" {what: how much}. Both halves of a face count for one."""
    out = {}
    kinds = dict.fromkeys(r["name"].split(".")[0] for r in rows)
    for kind in kinds:
        lines, values = [], []
        for r in rows:
            if r["name"].split(".")[0] != kind:
                continue
            for what, off in r["off"].items():
                move, weight = -off * unit, r["weight"][what]
                if what == "z":
                    line = [0, 0, -1]
                elif r["view"] == "front":
                    line = [-1 if r["name"].endswith(".R") else 1, 0, 0]
                    if kind in ("mouth", "nose", "chin"):
                        continue  # these stay on the middle line
                else:
                    by = np.radians(turns.get(r["view"], 0))
                    sign = 1 if r["view"] == "right" else -1
                    line = [np.sin(by) * sign, np.cos(by) * sign, 0]
                lines.append(np.array(line, float) * weight)
                values.append(move * weight)
        if not lines:
            continue
        free = [1, 2] if kind in ("mouth", "nose", "chin") else [0, 1, 2]
        a, b = np.array(lines)[:, free], np.array(values)
        small = 0.02 * np.eye(len(free))  # what no view tells stays as it is
        found = np.linalg.lstsq(np.vstack([a, small]), np.r_[b, np.zeros(len(free))], rcond=None)[0]
        move = np.zeros(3)
        move[free] = found
        out[kind] = move
    return out


class Warp:
    """A smooth move of the whole head that takes every anchor where it belongs and leaves the pinned points alone.

    `anchors` (n, 3) and `moves` (n, 3) of her left half; the other half moves as its mirror image."""

    def __init__(self, anchors, moves, pinned, reach):
        at, move = np.vstack([anchors, pinned]), np.vstack([moves, np.zeros_like(pinned)])
        side = at[:, 0] > 1e-6
        self.at = np.vstack([at, at[side] * [-1, 1, 1]])
        move = np.vstack([move, move[side] * [-1, 1, 1]])
        self.reach = reach
        k = self._near(self.at) + 1e-4 * np.eye(len(self.at))
        self.w = np.linalg.solve(k, move)

    def _near(self, p):
        far = np.linalg.norm(p[:, None] - self.at[None], axis=2) / self.reach
        return np.where(
            far < 1, (1 - np.minimum(far, 1)) ** 4 * (4 * far + 1), 0
        )  # Wendland: smooth, ends at reach

    def __call__(self, p):
        p = np.asarray(p, float)
        return p + self._near(p) @ self.w


class Slide:
    """Takes the ears along the head without dragging the cheeks and the jaw with them: every point goes to another
    direction from `center` and keeps its height over the head there, so the head has the same form as before. `table`
    is how far the head reaches in every direction (rows from the top down, columns round), its ears left out."""

    def __init__(self, ear, move, reach, center, table):
        self.ear, self.move, self.reach = np.asarray(ear, float), np.asarray(move, float), reach
        self.center, self.table = np.asarray(center, float), np.asarray(table, float)

    def _height(self, off):
        size = np.maximum(np.linalg.norm(off, axis=1), 1e-9)
        h, w = self.table.shape
        a = np.clip(np.arccos(np.clip(off[:, 2] / size, -1, 1)) / np.pi * h - 0.5, 0, h - 1.001)
        b = np.arctan2(off[:, 1], off[:, 0]) / (2 * np.pi) * w
        i, j = np.floor(a).astype(int), np.floor(b).astype(int)
        s, t = a - i, b - j
        get = lambda di, dj: self.table[i + di, (j + dj) % w]  # noqa: E731
        return size, (1 - s) * ((1 - t) * get(0, 0) + t * get(0, 1)) + s * (
            (1 - t) * get(1, 0) + t * get(1, 1)
        )

    def __call__(self, p):
        p = np.asarray(p, float)
        side = np.where(p[:, :1] < 0, -1.0, 1.0) * [1, 0, 0] + [0, 1, 1]
        q = p * side  # both sides as her left one
        far = np.full(len(q), np.inf)
        for k in range(0, len(self.ear), 64):
            far = np.minimum(far, np.linalg.norm(q[:, None] - self.ear[None, k : k + 64], axis=2).min(1))
        near = np.clip(1 - far / self.reach, 0, 1)
        near = (near**3 * (near * (6 * near - 15) + 10))[:, None]
        size, ground = self._height(q - self.center)
        moved = q + near * self.move - self.center
        there, new = self._height(moved)
        # Where the head has no surface in some direction (the neck) nothing slides.
        rides = (ground > 1e-6) & (new > 1e-6)
        slid = np.where(rides[:, None], moved / there[:, None] * (new + size - ground)[:, None], moved)
        whole = np.clip(
            (near - 0.93) / 0.07, 0, 1
        )  # the ear itself goes as one; it may stand off farther, the skin may not
        return np.where(near > 0, self.center + whole * moved + (1 - whole) * slid, q) * side
