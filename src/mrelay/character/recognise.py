# SPDX-License-Identifier: GPL-3.0-only
"""From boxes to lines: whoever reads the drawing says where a feature is, the pixels say where its edge runs. No bpy.

Boxes are [left, top, right, bottom] in pixels of the sheet. What comes out has the form of a trace (`trace.run`), so
`portrait.solve` and the overlay take it as it is."""

from __future__ import annotations

import numpy as np

from .trace import _blur, edge

SIGN = {"L": 1, "R": -1}  # her left lies on the right of a front view
PARTS = ("eye", "corners", "iris", "lash", "brow", "crease")


def _norm(a):
    return a / max(float(np.percentile(a, 99)), 1e-6)


def ride(strength, guess, reach, slack=2, stiff=0.6, pull=0.5):
    """The strongest line through a picture, one row for every column, at most `reach` from the guess.

    `strength` has the columns of the guess; `stiff` is what a bend costs, `pull` what the whole way off costs."""
    guess = np.asarray(guess, float)
    reach = max(round(reach), 1)
    off = np.arange(-reach, reach + 1)
    n = len(guess)
    rows = np.clip(np.round(guess[None] + off[:, None]).astype(int), 0, strength.shape[0] - 1)
    cost = -strength[rows, np.arange(n)] + pull * (off[:, None] / reach) ** 2
    total, back = cost[:, 0].copy(), np.zeros((len(off), n), int)
    for x in range(1, n):
        best = np.full(len(off), np.inf)
        for d in range(-slack, slack + 1):
            came = np.full(len(off), np.inf)
            a, b = max(d, 0), len(off) + min(d, 0)
            came[a:b] = total[a - d : b - d] + stiff * abs(d) / slack
            better = came < best
            best[better] = came[better]
            back[better, x] = -d
        total = best + cost[:, x]
    at = [int(total.argmin())]
    for x in range(n - 1, 0, -1):
        at.append(at[-1] + back[at[-1], x])
    line = guess + off[np.array(at[::-1])]
    k = min(n // 2 * 2 - 1, 5)
    if k < 3:
        return line
    return np.convolve(np.pad(line, k // 2, mode="edge"), np.ones(k) / k, "valid")


def _near(rgb, colours, wide=0.09):
    """How much each pixel is one of these colours, 0..1."""
    far = np.min([np.linalg.norm(rgb - np.asarray(c), axis=-1) for c in colours], axis=0)
    return np.exp(-((far / wide) ** 2))


def _closer(rgb, one, two):
    """1 where a pixel is nearer to the first colours than to the second. White hair beside pale skin needs it."""
    far = [
        np.min([np.linalg.norm(rgb - c, axis=-1) for c in cs], axis=0) if len(cs) else 9 for cs in (one, two)
    ]
    return (far[0] < far[1]).astype(float)


def samples(rgb, spots, reach=3):
    """The colours at some places of the picture."""
    out = []
    for x, y in spots:
        x, y = int(x), int(y)
        out.append(
            np.median(rgb[max(y - reach, 0) : y + reach + 1, max(x - reach, 0) : x + reach + 1], axis=(0, 1))
        )
    return np.array(out)


def lids(strength, grey, box, corners):
    """The opening of an eye: upper and lower lid from corner to corner. Points of a closed line.

    A drawn lash has two edges. The one with the dark on the side of the eye is its outer edge, not the lid."""
    _x0, top, _x1, low = box
    (ax, ay), (bx, by) = sorted(corners)
    x = np.arange(round(ax), round(bx) + 1)
    u = (x - ax) / max(bx - ax, 1)
    level = ay + (by - ay) * u
    bell = np.sin(np.pi * u) ** 0.65
    out = []
    step = max(round(0.05 * (low - top)), 1)
    for goal, sign, least in ((top, 1, 0.1), (low, -1, 0.35)):
        outward, inward = np.roll(grey, sign * step, axis=0), np.roll(grey, -sign * step, axis=0)
        wrong = np.clip((outward - inward) / 0.2, 0, 1)
        guess = level + (goal - level) * bell
        line = ride((strength * (1 - (1 - least) * wrong))[:, x], guess, 0.2 * (low - top), stiff=0.35)
        k = max(len(x) // 24, 1) * 2 + 1
        line = np.convolve(np.pad(line, k // 2, mode="edge"), np.ones(k) / k, "valid")
        end = np.clip(np.minimum(u, 1 - u) / 0.12, 0, 1) ** 0.7  # both lids end in the corners
        out.append(np.stack([x, level * (1 - end) + line * end], 1))
    return np.vstack([out[0], out[1][::-1][1:-1]])


def oval(strength, box, open_line=None):
    """An iris: the ellipse near the box that has most edge under it, looked at only inside the eye."""
    x0, y0, x1, y1 = box
    cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    side = np.abs(np.cos(t)) > 0.45  # lids cover the top and often the bottom
    c, s = np.cos(t[side]), np.sin(t[side])
    best = None
    grid = np.linspace(-0.14, 0.14, 7)
    for dx in grid:
        for dr in grid:
            for dy in grid[1::2]:
                x, y = cx + rx * dx + rx * (1 + dr) * c, cy + ry * dy + ry * (1 + dr) * s
                rows = np.clip(np.round(y).astype(int), 0, strength.shape[0] - 1)
                cols = np.clip(np.round(x).astype(int), 0, strength.shape[1] - 1)
                score = strength[rows, cols].mean() - 0.6 * (abs(dx) + abs(dr) + abs(dy))
                if best is None or score > best[0]:
                    best = score, cx + rx * dx, cy + ry * dy, rx * (1 + dr), ry * (1 + dr)
    _, cx, cy, rx, ry = best
    return np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], 1)


def upper(other, box, most=0.5):
    """The upper outline of a dark shape in a box, column by column. A thin line above it is not the shape."""
    x0, y0, x1, y1 = (round(q) for q in box)
    part = other[y0:y1, x0:x1] > most
    deep = max(round(0.1 * (y1 - y0)), 2)
    for k in range(1, deep):
        part[: len(part) - k] &= other[y0 + k : y1, x0:x1] > most
    part[len(part) - deep :] = False
    has = part.any(0)
    if has.sum() < 4:
        return None
    x = np.flatnonzero(has)
    y = part.argmax(0)[x].astype(float)
    y = np.array([np.median(y[max(i - 2, 0) : i + 3]) for i in range(len(y))])
    return np.stack([x + x0, y + y0], 1)


def stroke(other, box, arch=0.0):
    """A thin drawn line in a box, from its left to its right end; None if there is hardly any."""
    x0, y0, x1, y1 = (round(q) for q in box)
    part = other[y0:y1, x0:x1]
    fine = np.clip(_blur(part, 1.0) - _blur(part, max((y1 - y0) / 5, 3)), 0, None)
    fine = fine / np.maximum(np.percentile(fine, 98), 0.02)
    u = np.linspace(-1, 1, x1 - x0)
    guess = (y1 - y0) * (0.5 + arch * (u**2 - 0.5))
    line = ride(np.minimum(fine, 1), guess, (y1 - y0) * 0.5, slack=1, stiff=0.2, pull=0.1)
    on = fine[np.clip(np.round(line).astype(int), 0, fine.shape[0] - 1), np.arange(x1 - x0)]
    seen = np.flatnonzero(on > 0.12)
    if len(seen) < 0.3 * (x1 - x0):
        return None
    x = np.arange(seen[0], seen[-1] + 1)
    u = np.linspace(-1, 1, len(x))
    curve = np.polynomial.Polynomial.fit(
        u, line[x], 4, w=0.1 + np.minimum(on[x], 1)
    )  # drawn in one pull of the pen
    return np.stack([x + x0, curve(u) + y0], 1)


def jaw(strength, fold, skin, box, middle, mouth):
    """One side after the other from the chin up to where hair hides the face: {"L": points, "R": points}.

    `fold` is where it is darker than around: under a chin without ink the shade is deepest right at the edge.
    Rays run from the middle of the face; along each the edge near the usual outline counts if skin lies inside it."""
    left, _top, right, chin = box
    out = {}
    heart = np.array([middle, mouth - 0.35 * (chin - mouth)])
    turn = np.linspace(0, np.radians(100), 120)
    for name, sign in SIGN.items():
        half = 0.87 * (right - middle if sign > 0 else middle - left)  # beside the mouth, not at the eyes
        way = np.stack([sign * np.sin(turn), np.cos(turn)], 1)
        deep = chin - heart[1]
        flat, up = np.abs(np.sin(turn)) / half, np.maximum(np.cos(turn), 0) / deep
        usual = (flat**1.35 + up**1.35) ** (-1 / 1.35)  # between a pointed chin and a round one
        far = np.arange(0, 1.4 * max(half, deep))
        spots = heart + way[None] * far[:, None, None]
        rows = np.clip(np.round(spots[..., 1]).astype(int), 0, strength.shape[0] - 1)
        cols = np.clip(np.round(spots[..., 0]).astype(int), 0, strength.shape[1] - 1)
        step = max(int(0.03 * half), 2)
        inner = skin[rows, cols]
        inside = np.vstack([inner[:1].repeat(step, 0), inner[:-step]])
        outside = np.vstack([inner[step:], inner[-1:].repeat(step, 0)])
        # Under the chin comes the neck, skin again: a collar or a ribbon there is no chin, however strong its edge.
        low = np.clip((np.radians(48) - turn) / np.radians(12), 0, 1)
        window = np.abs(far[:, None] - usual) < 0.2 * half
        even = lambda a, least, w=window: a / np.maximum((a * w).max(0), least)  # noqa: E731  no ink: soft shade counts
        real = (1 - low) * even(strength[rows, cols] * inside, 0.02)
        real = real + low * even(fold[rows, cols] * inside * outside, 0.002)
        line = ride(real, usual, 0.2 * half, stiff=0.5)
        in_there = np.clip(np.round(line).astype(int) - step, 0, len(far) - 1)
        k = np.arange(len(turn))
        bad = inner[in_there, k] < 0.4  # hair outside the edge may as well hang behind the face
        # A single lock over the edge is passed; where the hair stays, the outline ends.
        run = np.convolve(bad, np.ones(9), "same") >= 8
        end = int(run.argmax()) if run.any() else len(turn)
        points = heart + way * line[:, None]
        # A cheek only gets wider upwards; where the line turns back in, it has gone into the hair.
        end = min(end, int(np.abs(points[:, 0] - middle).argmax()) + 1)
        if end >= 12:
            out[name] = points[:end]
    return out


def profile(rgb, skin, box, ahead, paper):
    """The outline of a face seen from the side, from the forehead down: only rows where skin meets the empty paper."""
    x0, y0, x1, y1 = (round(q) for q in box)
    part, on = rgb[y0:y1, x0:x1], skin[y0:y1, x0:x1]
    full = np.linalg.norm(part - paper, axis=-1) > 0.06
    if ahead > 0:
        full, on = full[:, ::-1], on[:, ::-1]
    first = full.argmax(1)
    rows = np.arange(y1 - y0)
    step = max(int(0.02 * (x1 - x0)), 2)
    # Skin just behind the drawn line, however thick that line is.
    behind = [on[rows, np.minimum(first + k * step, on.shape[1] - 1)] for k in (1, 2, 3)]
    good = full.any(1) & (np.max(behind, 0) > 0.35)
    if good.sum() < 8:
        return None
    # The longest stretch without a gap of more than a few rows.
    at = np.flatnonzero(good)
    jump = (np.diff(at) > max(0.04 * (y1 - y0), 3)) | (np.abs(np.diff(first[at])) > 0.13 * (x1 - x0))
    parts = np.split(at, np.flatnonzero(jump) + 1)
    at = max(parts, key=len)
    x = first[at].astype(float)
    x = np.array([np.median(x[max(i - 1, 0) : i + 2]) for i in range(len(x))])
    x = x1 - 1 - x if ahead > 0 else x + x0
    return np.stack([x, at + y0], 1)


def tones(rgb, mask, count=5, turns=12):
    """`count` colours of the pixels in a mask, dark to light, and the share of each."""
    p = rgb[mask]
    if len(p) < count * 4:
        return []
    p = p[:: max(len(p) // 20000, 1)]
    grey = p.mean(1)
    middle = np.array(
        [
            p[np.abs(grey - q).argsort()[:50]].mean(0)
            for q in np.quantile(grey, (np.arange(count) + 0.5) / count)
        ]
    )
    for _ in range(turns):
        own = np.linalg.norm(p[:, None] - middle[None], axis=2).argmin(1)
        middle = np.array([p[own == k].mean(0) if (own == k).any() else middle[k] for k in range(count)])
    share = np.bincount(own, minlength=count) / len(p)
    order = middle.mean(1).argsort()
    return [
        {"rgb": [round(float(c), 4) for c in middle[k]], "share": round(float(share[k]), 3)} for k in order
    ]


def _settle(lines, strength, middle, most=0.12):
    """Where her two sides do not say the same, hair or a shadow led one of them astray: the smoother one stays.

    Returns {line: how far the sides were apart, in pixels}."""
    out = {}
    for name in ("eye", "iris", "lash", "brow", "crease"):
        pair = [f"{name}.{side}" for side in SIGN]
        if not all(n in lines for n in pair):
            continue
        a, b = (np.array(lines[n]["points"]) for n in pair)
        flipped = np.c_[2 * middle - b[:, 0], b[:, 1]]
        far = max(apart(a, flipped)[1], apart(flipped, a)[1])
        if far <= most * np.ptp(a[:, 0]):
            continue
        rough = [np.abs(np.diff(p[:, 1])).max() / np.ptp(p[:, 0]) ** 2 for p in (a, b)]
        out[name] = round(far, 1)
        del lines[pair[int(rough[0] < rough[1])]]
    return out


def read(rgb, told):
    """Everything the boxes in `told` lead to. {"lines", "views", "marks", "hair", "missing", "one_side"}.

    told: {"views": {"front": column of the middle, "right": column}, "skin": [[x, y]...], "hair": [[x, y]...],
    "front": {"face": box, "mouth": box, "crown": row, "L"/"R": {"eye": box, "corners": [[x, y], [x, y]], "iris": box,
    "lash": box, "brow": box, "crease": box}}, "right" or "left": {"face": box}}"""
    front, middle = told["front"], float(told["views"]["front"])
    skin_colours, hair_colours = samples(rgb, told["skin"]), samples(rgb, told.get("hair", []))
    skin = _near(rgb, skin_colours)
    hair = _near(rgb, hair_colours, 0.12) if len(hair_colours) else np.zeros(rgb.shape[:2])
    hair = hair * (hair > skin)
    strength = _norm(edge(rgb))
    other = np.clip(1 - _near(rgb, skin_colours, 0.14), 0, 1)
    dark = np.clip(np.median(skin_colours.mean(1)) - rgb.mean(-1), 0, 1)
    grey = _blur(rgb.mean(-1), 0.8)
    lines, missing = {}, []

    def put(name, points, view="front", closed=False):
        if points is None:
            missing.append(name)
        else:
            lines[name] = {"view": view, "closed": closed, "points": np.round(points, 2).tolist()}

    left, top, right, chin = front["face"]
    mouth = stroke(dark, front["mouth"])
    put("mouth", mouth)
    height = (
        float(np.median(mouth[:, 1])) if mouth is not None else (front["mouth"][1] + front["mouth"][3]) / 2
    )
    wide = 0.012 * (right - left)
    fold = np.clip(_blur(dark, wide / 3) - _blur(dark, wide), 0, None)
    broad = _near(rgb, skin_colours, 0.16)
    for side, points in jaw(strength, fold, broad, front["face"], middle, height).items():
        put(f"jaw.{side}", points)
    if not any(k.startswith("jaw") for k in lines):
        missing.append("jaw")
    for side in SIGN:
        if side not in front:
            continue
        eye = front[side]
        if unknown := set(eye) - set(PARTS):
            raise ValueError(f"front.{side} 里不认识 {sorted(unknown)}，可用 {'、'.join(PARTS)}")
        opening = lids(strength, grey, eye["eye"], eye["corners"])
        put(f"eye.{side}", opening, closed=True)
        if "iris" in eye:
            put(f"iris.{side}", oval(strength, eye["iris"]), closed=True)
        if "lash" in eye:
            put(f"lash.{side}", upper(dark, eye["lash"], 0.22))
        if "brow" in eye:
            put(f"brow.{side}", stroke(other, eye["brow"], 0.4))
        if "crease" in eye:
            free = other.copy()
            for x, y in lines.get(f"lash.{side}", {}).get("points", ()):  # the lash itself is no fold
                free[max(int(y) - 2, 0) :, int(x)] = 0
            put(f"crease.{side}", stroke(free, eye["crease"], 0.4))
    odd = _settle(lines, strength, middle)
    for view, ahead in (("right", -1), ("left", 1)):
        if view in told:
            box = told[view]["face"]
            x = int(box[0] if ahead < 0 else box[2] - 1)
            paper = np.median(rgb[int(box[1]) : int(box[3]), max(x - 2, 0) : x + 3].reshape(-1, 3), axis=0)
            put(
                "profile",
                profile(rgb, skin * _closer(rgb, skin_colours, hair_colours), box, ahead, paper),
                view,
            )
            break
    bottoms = [p["points"][0][1] for k, p in lines.items() if k.startswith("jaw")]
    marks = {
        "chin": round(float(np.mean(bottoms)), 1) if bottoms else chin,
        "crown": front.get("crown", top),
        "half": round((right - left) / 2, 1),
    }
    return {
        "views": told["views"], "lines": lines, "marks": marks, "missing": missing, "one_side": odd,
        "hair": tones(rgb, hair > 0.35), "skin": tones(rgb, skin > 0.6, 3),
    }  # fmt: skip


def apart(points, other):
    """How far the points of one line lie from another line: middle and most, in pixels."""
    a, b = np.asarray(points, float), np.asarray(other, float)
    d = b[1:] - b[:-1]
    t = np.clip(((a[:, None] - b[:-1]) * d).sum(2) / np.maximum((d**2).sum(1), 1e-9), 0, 1)
    far = np.linalg.norm(a[:, None] - (b[:-1] + t[..., None] * d), axis=2).min(1)
    return float(np.median(far)), float(far.max())


def locks(rgb, groups, reach=5):
    """Lay the hand-drawn lines between locks on the lines of the drawing. {name: group} with `cuts` moved, and
    {name: [(pixels moved, how clearly the drawing shows a line there, 1 = like its surroundings), ...]}."""
    grey = rgb.mean(-1)
    strength = _norm(edge(rgb)) + _norm(_blur(grey, 4) - _blur(grey, 0.7))  # colour borders, and dark strokes
    tall, wide = grey.shape
    out, seen = {}, {}
    for name, group in groups.items():
        lines, seen[name] = [], []
        for cut in group["cuts"]:
            way = np.asarray(cut, float)
            knots = np.r_[0, np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))]
            n = max(int(knots[-1]), 8)
            at = np.linspace(0, knots[-1], n)
            line = np.stack([np.interp(at, knots, way[:, k]) for k in (0, 1)], 1)
            run = np.gradient(line, axis=0)
            side = (
                np.stack([-run[:, 1], run[:, 0]], 1) / np.maximum(np.linalg.norm(run, axis=1), 1e-9)[:, None]
            )
            off = np.arange(-2 * reach, 2 * reach + 1)
            spots = line[None] + side[None] * off[:, None, None]
            x = np.clip(np.round(spots[..., 0]).astype(int), 0, wide - 1)
            y = np.clip(np.round(spots[..., 1]).astype(int), 0, tall - 1)
            flat = strength[y, x]
            row = ride(flat, np.full(n, 2.0 * reach), reach, slack=1, stiff=1.0) - 2 * reach
            row *= np.clip(np.minimum(np.arange(n), 6) / 6, 0, 1)  # all start from the root they share
            clear = flat[np.round(row + 2 * reach).astype(int), np.arange(n)].mean() / max(flat.mean(), 1e-9)
            keep = np.unique(np.round(np.interp(knots, at, np.arange(n))).astype(int))
            lines.append(np.round((line + side * row[:, None])[keep], 1).tolist())
            seen[name].append((round(float(np.abs(row).mean()), 1), round(float(clear), 2)))
        out[name] = group | {"cuts": lines}
    return out, seen
