# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Are these drawings fit to model from? A head is made from fixed views (front, 45 degrees, side, back) without
perspective, standing straight in a T or A pose. A picture of a turned or tilted head is a picture, not a view: depth
cannot be had from it, and it pulls the shape askew. So a sheet is measured before anything is built on it:

    roll   how far the head is tipped to a shoulder: put right here when small
    turn   how far a front view looks aside: cannot be put right in a picture
    level  whether crown and eyes are equally high in every view
    wide   whether the back is as wide as the front
    pose   T, A or neither, from the outline

Pictures are (rows, columns, rgb) from 0 to 1 on one plain background."""

from __future__ import annotations

import numpy as np

ROWS = 220  # a head is measured at this height
DEEP = (
    0.22  # from the middle of the skull forward to the eyes, in heights from crown to neck: a head turned by
)
# 1 to 15 degrees gave it. Read back, roll is right to 0.3 degrees and turn to 2.
NAMES = {3: ("front", "side", "back"), 4: ("front", "turn", "side", "back")}


def _swept(seed, where):
    """Along every row from left to right: what a seed reaches before it meets a wall."""
    at = np.arange(seed.shape[1])
    last = np.maximum.accumulate(np.where(seed, at, -1), 1)
    wall = np.maximum.accumulate(np.where(where, -1, at), 1)
    return where & (last > wall)


def _spread(seed, where):
    """All of `where` that hangs together with the seed."""
    now = seed & where
    while True:
        before = now.sum()
        for turn in (lambda a: a, lambda a: a[:, ::-1], lambda a: a.T, lambda a: a.T[:, ::-1]):
            turn(now)[:] = _swept(turn(now).copy(), turn(where))
        if now.sum() == before:
            return now


def figures(rgb, apart=0.06):
    """[(mask, box)] of what stands on the background, from left to right; box is top, bottom, left, right."""
    edge = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    ground = np.median(edge, 0)
    if (np.abs(edge - ground).max(1) > apart).mean() > 0.35:
        raise ValueError("背景不是一种颜色，或者人被画框切掉了：要整个头都在里面、底色干净的图")
    step = max(1, max(rgb.shape[:2]) // 700)
    small = np.abs(rgb[::step, ::step] - ground).max(2) > apart
    sides = np.zeros_like(small)
    sides[0], sides[-1], sides[:, 0], sides[:, -1] = ~small[0], ~small[-1], ~small[:, 0], ~small[:, -1]
    inked = np.abs(rgb - ground).max(2) > apart
    empty = _spread(sides, ~small)  # skin as pale as the paper is not a hole
    full = ~empty
    out, left = [], full.copy()
    while left.any():
        seed = np.zeros_like(left)
        seed[tuple(np.argwhere(left)[0])] = True
        one = _spread(seed, left)
        left &= ~one
        if np.ptp(np.flatnonzero(one.any(1))) < 0.25 * small.shape[0]:
            continue
        near, core = one.copy(), one.copy()
        for q in (1, -1):
            for axis in (0, 1):
                near |= np.roll(one, q, axis)
                core &= np.roll(one, q, axis)
        near, core = (
            np.kron(m, np.ones((step, step), bool))[: rgb.shape[0], : rgb.shape[1]] for m in (near, core)
        )
        gap = [(0, rgb.shape[q] - near.shape[q]) for q in (0, 1)]
        big = np.pad(core, gap) | (np.pad(near, gap) & inked)  # the edge itself at full size
        r, c = np.flatnonzero(big.any(1)), np.flatnonzero(big.any(0))
        out.append((big, (int(r[0]), int(r[-1]) + 1, int(c[0]), int(c[-1]) + 1)))
    return sorted(out, key=lambda q: q[1][2])


def neck(mask):
    """(crown, neck) rows: the neck is the narrowest place below the widest of the head."""
    rows = np.flatnonzero(mask.any(1))
    wide = np.array([np.ptp(np.flatnonzero(mask[r])) + 1 for r in rows], float)
    grown = 0
    for i, w in enumerate(wide):  # the head ends where it has become much narrower and widens again
        grown = max(grown, w)
        if w < 0.62 * grown:
            end = i
            while end + 1 < len(wide) and wide[end + 1] <= wide[end] + 0.01 * grown:
                end += 1
            return int(rows[0]), int(rows[end])
    raise ValueError("找不到脖子：要露出脖子的光头图，头发另出一张")


def _axis(image, angles):
    """(likeness, angle in degrees, column) of the line an image mirrors itself about best, about its middle row."""
    high, wide = image.shape
    y, x = np.mgrid[:high, :wide].astype(float)
    y, x = y - high / 2, x - wide / 2
    size = 2 * wide
    best = (-1.0, 0.0, 0.0)
    whole = (image**2).sum() + 1e-12
    for angle in angles:
        a = np.radians(angle)
        i = np.round(y * np.cos(a) + x * np.sin(a) + high / 2).astype(int)
        j = np.round(x * np.cos(a) - y * np.sin(a) + wide / 2).astype(int)
        there = (i >= 0) & (i < high) & (j >= 0) & (j < wide)
        turned = np.where(there, image[i.clip(0, high - 1), j.clip(0, wide - 1)], 0)
        alike = np.fft.irfft(np.fft.rfft(turned, size) ** 2, size).sum(0) / whole
        k = int(alike.argmax())
        if alike[k] > best[0]:
            best = (float(alike[k]), float(angle), k / 2 - wide / 2)
    return best


def _mirrored(image, most=24):
    small = image[: len(image) // 3 * 3, : image.shape[1] // 3 * 3]
    small = small.reshape(len(small) // 3, 3, -1, 3).mean((1, 3))
    _, rough, _ = _axis(small, np.arange(-most, most + 1, 2.0))
    return _axis(image, rough + np.arange(-2, 2.01, 0.25))


def _soft(image, r):
    """A little blurred, so that lines a pixel apart still meet."""
    for axis in (0, 1):
        image = sum(np.roll(image, k, axis) for k in range(-r, r + 1)) / (2 * r + 1)
    return image


def head(rgb, mask):
    """What is measured on one head: {roll, aside, eyes, crown, neck, wide, ink}. `aside`: how far the features lie
    beside the middle of the skull; `eyes`: how far below the crown; both in heights from crown to neck."""
    crown, low = neck(mask)
    tall = low - crown
    c = np.flatnonzero(mask[crown:low].any(0))
    pad = tall // 3
    rows = np.linspace(crown - pad, low, int(ROWS * (1 + pad / tall))).round().astype(int)
    middle = (c[0] + c[-1]) / 2
    half = int(0.8 * len(rows))
    cols = (middle + np.arange(-half, half) * tall / ROWS).round().astype(int)
    inside = (rows >= 0)[:, None] & (cols >= 0) & (cols < mask.shape[1])
    at = np.ix_(rows.clip(0), cols.clip(0, mask.shape[1] - 1))
    shape, paint = mask[at] & inside, rgb[at]
    deep = shape.copy()
    for _ in range(7):  # the outline is no feature
        deep[1:-1, 1:-1] &= deep[:-2, 1:-1] & deep[2:, 1:-1] & deep[1:-1, :-2] & deep[1:-1, 2:]
    skin = np.median(paint[deep], 0)
    ink = np.where(deep, np.abs(paint - skin).max(2), 0)
    ink = np.where(ink > 0.25, ink, 0)
    out = {"crown": crown, "neck": low, "ink": float((ink > 0).sum() / max(deep.sum(), 1))}
    ring = _soft(shape.astype(float), 1)
    _, tip, line = _mirrored(ring)
    out["outline_roll"] = tip
    out["wide"] = float(
        max(np.ptp(np.flatnonzero(r)) for r in shape[: int(0.55 * len(rows))] if r.any()) / ROWS
    )
    if not 0.002 < out["ink"] < 0.3:
        return out | {"roll": None, "aside": None, "eyes": None}
    alike, roll, column = _mirrored(_soft(ink, 2))
    bulk = _soft(ink, 4).sum(1)
    eyes, at = float(bulk.argmax()), np.arange(len(bulk))
    for _ in range(
        20
    ):  # the middle of all that is drawn there: lashes, iris and crease take turns in being darkest
        near = bulk * (np.abs(at - eyes) < 0.13 * ROWS)
        eyes = float((near * at).sum() / near.sum())
    off = eyes - len(rows) / 2
    a = np.radians(roll)
    # both axes at the height of the eyes
    here = column * np.cos(a) - off * np.tan(a)
    b = np.radians(tip)
    there = line * np.cos(b) - off * np.tan(b)
    lowest = np.flatnonzero(shape.any(1))[0]
    return out | {
        "roll": roll,
        "alike": alike,
        "aside": float((here - there) / ROWS),
        "eyes": float((eyes - lowest) / ROWS),
    }


def read(rgb):
    """[(name, mask, box, `head`)] of the views on a sheet; a single figure is taken for a front."""
    found = figures(rgb)
    if len(found) not in (1, 3, 4):
        raise ValueError(
            f"图上有 {len(found)} 个人；要正面、45 度、侧面、背面四个（或正、侧、背三个），从左到右，互相不碰"
        )
    names = NAMES.get(len(found), ("front",))
    return [(n, m, box, head(rgb, m)) for n, (m, box) in zip(names, found, strict=True)]


def pose(mask, low):
    """T, A or "" of a front view: where its arms are. `low` is the row of the neck."""
    rows = np.flatnonzero(mask.any(1))
    tall = low - rows[0]
    wide = np.array([np.ptp(np.flatnonzero(r)) + 1 for r in mask[low : rows[-1] + 1]], float)
    if not len(wide):
        return ""
    if wide.max() > 1.45 * tall and wide.argmax() < 0.9 * tall:
        return "T"
    apart = sum(
        (np.diff(np.flatnonzero(r)) > 0.04 * tall).sum() >= 2 for r in mask[low + tall // 2 : low + 3 * tall]
    )  # a gap on both sides of the body
    return "A" if apart > 0.3 * tall else ""


def measures(views):
    """{code: (value, which view)} for asset.checks; what cannot be read from a picture is left out."""
    by = {n: h for n, _, _, h in views}
    out = {}
    if "front" in by:
        h = by["front"]
        out["VIEW_ROLL"] = (abs(h["outline_roll"]), "正面")
        if h["aside"] is not None:
            turn = np.degrees(np.arcsin(np.clip(h["aside"] / DEEP, -1, 1)))
            out["VIEW_TURN"] = (abs(float(turn)), "正面")
        if "back" in by:
            out["VIEW_BACK"] = (abs(by["back"]["wide"] / h["wide"] - 1), "背面")
    tall = {n: h["neck"] - h["crown"] for n, h in by.items()}  # one ruler, the front's: necks are soft ends
    eyes = {
        n: h["eyes"] * tall[n] / tall.get("front", tall[n])
        for n, h in by.items()
        if n != "back" and h["eyes"] is not None
    }
    if len(eyes) > 1:
        out["VIEW_LEVEL"] = (float(np.ptp(list(eyes.values()))), "各视图")
    return out


def straight(rgb, views, size=1024):
    """{view: (size, size, 4)}: every view cut out, set upright and brought to one height of the head, so that one
    place has one height in all of them: the crown at a tenth, the neck at seven tenths of the picture."""
    out = {}
    first = views[0][3]
    tall = first["neck"] - first["crown"]
    unit = tall / (0.6 * size)
    for name, mask, _, h in views:
        a = np.radians(h["outline_roll"]) if name in ("front", "back") else 0.0
        # it turns about the middle of the skull, which stays where it is
        middle = h["crown"] + tall // 2
        skull = mask[h["crown"] : middle]
        c = np.flatnonzero(skull.any(0))
        y, x = np.mgrid[:size, :size]
        y, x = (y - 0.4 * size) * unit, (x - size / 2) * unit
        i = middle + y * np.cos(a) + x * np.sin(a)
        j = (c[0] + c[-1]) / 2 + x * np.cos(a) - y * np.sin(a)
        there = (i >= 0) & (i < len(mask) - 1) & (j >= 0) & (j < mask.shape[1] - 1)
        i, j = np.where(there, i, 0), np.where(there, j, 0)
        r, c = i.astype(int), j.astype(int)
        whole = np.dstack([rgb[..., :3], mask])
        p, q = (i - r)[..., None], (j - c)[..., None]
        got = (whole[r, c] * (1 - q) + whole[r, c + 1] * q) * (1 - p)
        got += (whole[r + 1, c] * (1 - q) + whole[r + 1, c + 1] * q) * p
        out[name] = np.where(there[..., None], got, 0)
    return out
