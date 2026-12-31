# SPDX-License-Identifier: GPL-3.0-only
"""The colour sheet of a character, as an animation studio makes one: for every part its paints, and for every
paint the colour itself, its shades, its light, and the colour of the line. The names are those that
`lookdev.cel_paint` takes. All colours are sRGB, measured on the part, never made up."""

from __future__ import annotations

import numpy as np

SAME = 0.045  # two colours this near in Oklab are one
LEAST = 0.015  # of the part: a smaller spot is no paint of its own
GREY = 0.035  # below this a colour has no hue to speak of
TURN = np.radians(38)  # tones of one paint keep their hue within this
FAR = 0.35  # and lie no further apart in lightness: a white frill is no light on a navy skirt
STEP = 0.10  # from top to bottom, that is a gradient
TONES = ("base", "shade", "deep", "light")
CALLED = {"base": "底色", "shade": "一号影", "deep": "二号影", "light": "高光", "line": "线"}


def lab(rgb):
    v = np.asarray(rgb, float)
    v = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    to_cone = [[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566]]
    to_cone += [[0.0883024619, 0.2817188376, 0.6299787005]]
    out = [[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099]]
    out += [[0.0259040371, 0.7827717662, -0.8086757660]]
    return np.cbrt(v @ np.array(to_cone).T) @ np.array(out).T


def hexed(rgb):
    return "#" + "".join(f"{round(float(np.clip(q, 0, 1)) * 255):02X}" for q in rgb)


def _inner(there, by):
    """`there` without its rim of `by` pixels."""
    out = np.pad(there, 1)
    for _ in range(by):
        q = out.copy()
        for axis in (0, 1):
            for way in (1, -1):
                q &= np.roll(out, way, axis)
        out = q
    return out[1:-1, 1:-1]


def clusters(rgb, most=10):
    """[(colour, share)] of these pixels, the largest first. The same pixels always give the same colours."""
    points = lab(rgb)
    seeds = [np.argmin(((points - np.median(points, 0)) ** 2).sum(1))]
    near = ((points - points[seeds[0]]) ** 2).sum(1)
    while len(seeds) < most:
        # the pixel that stands for the most others not yet spoken for, not a lone odd one
        far = np.argsort(near)[-max(1, len(near) // 60) :]
        if near[far[0]] < SAME**2:
            break
        seeds.append(far[0])
        near = np.minimum(near, ((points - points[seeds[-1]]) ** 2).sum(1))
    middles = points[seeds]
    for _ in range(12):
        mine = ((points[:, None] - middles[None]) ** 2).sum(2).argmin(1)
        middles = np.array(
            [points[mine == i].mean(0) if (mine == i).any() else q for i, q in enumerate(middles)]
        )
    out = [
        (np.median(rgb[mine == i], 0), float((mine == i).mean()))
        for i in range(len(middles))
        if (mine == i).any()
    ]
    out.sort(key=lambda q: -q[1])
    kept = []
    for colour, share in out:  # those that came to lie together are one
        for i, (other, own) in enumerate(kept):
            if np.linalg.norm(lab(colour) - lab(other)) < SAME:
                kept[i] = other, own + share
                break
        else:
            kept.append((colour, share))
    return kept


def _kin(a, b):
    """Two tones of one paint: the same hue, or both without one."""
    a, b = lab(a), lab(b)
    rich = np.hypot(*a[1:]), np.hypot(*b[1:])
    if abs(a[0] - b[0]) > FAR:
        return False
    if max(rich) < GREY or np.hypot(*(a - b)[1:]) < GREY:
        return True
    if min(rich) < GREY * 0.6:
        return False
    turn = np.arctan2(a[2], a[1]) - np.arctan2(b[2], b[1])
    return abs((turn + np.pi) % (2 * np.pi) - np.pi) < TURN


def _mixed(colour, base, bases):
    """What the soft edge between two paints gives, which is a colour of neither."""
    for other in bases:
        way = other - base
        long = way @ way
        if long > 0.01:
            t = (colour - base) @ way / long
            if 0.12 < t < 0.88 and np.linalg.norm(lab(base + t * way) - lab(colour)) < 0.04:
                return True
    return False


def read(layer):
    """{"paints": [{"share", "base", "shade"?, "deep"?, "light"?}], "line"?, "down"?} of an RGBA layer.
    `down` is there for a part whose colour runs from top to bottom: five colours, the topmost first."""
    there = layer[..., 3] > 0.9
    if not there.any():
        return {"paints": []}
    size = max(np.ptp(q) + 1 for q in np.nonzero(there))
    rim = max(1, round(size / 170))
    inner = _inner(there, rim * 2)
    body = inner if inner.sum() > 0.25 * there.sum() else there
    y, x = np.nonzero(body)
    pick = np.linspace(0, len(y) - 1, min(len(y), 24000)).astype(int)
    pixels = layer[y[pick], x[pick], :3]
    paints = []
    for colour, share in clusters(pixels):
        own = next((q for q in paints if _kin(q[0][0], colour)), None)
        if own:
            own.append((colour, share))
        elif share >= LEAST:
            paints.append([(colour, share)])
    bases = [q[0][0] for q in paints]
    for tones in paints:
        tones[1:] = [q for q in tones[1:] if q[1] > 0.1 or not _mixed(q[0], tones[0][0], bases)]
    out = {"paints": []}
    for tones in paints:
        base = tones[0][0]
        light = [q for q in tones[1:] if lab(q[0])[0] > lab(base)[0]]
        dark = sorted((q for q in tones[1:] if lab(q[0])[0] <= lab(base)[0]), key=lambda q: -lab(q[0])[0])
        paint = {"share": round(sum(q[1] for q in tones), 3), "base": hexed(base)}
        if dark:
            paint["shade"] = hexed(max(dark[: max(1, len(dark) - 1)], key=lambda q: q[1])[0])
        if len(dark) > 1:
            paint["deep"] = hexed(dark[-1][0])
        if light:
            paint["light"] = hexed(max(light, key=lambda q: q[1])[0])
        out["paints"].append(paint)
    edge = layer[there & ~_inner(there, rim), :3]
    if body is inner and len(edge) > 20:
        dark = lab(edge)[:, 0]
        line = np.median(edge[dark <= np.quantile(dark, 0.3)], 0)
        if lab(line)[0] < lab(np.median(pixels, 0))[0] - SAME:
            out["line"] = hexed(line)
    rows = np.array_split(np.argsort(y[pick], kind="stable"), 5)
    down = [np.median(pixels[q], 0) for q in rows if len(q)]
    steps = np.array([lab(q) for q in down])
    run = np.diff(steps[:, 0])
    one_way = np.all(run > -0.02) or np.all(run < 0.02)
    far = np.linalg.norm(steps[-1] - steps[0]) > STEP
    if len(down) == 5 and one_way and far and _kin(down[0], down[-1]):
        out["down"] = [hexed(q) for q in down]
    return out


def _rgb(text):
    return [int(text[i : i + 2], 16) / 255 for i in (1, 3, 5)]


def sheet(rows, across=3, wide=640, cell=74):
    """The colour sheet as a picture. `rows`: [(name, group, what `read` gave)]. (picture, [(text, y, x)])."""
    blocks = []
    for name, _, told in rows:
        for i, paint in enumerate(told["paints"][:4]):
            chips = [(q, paint[q]) for q in TONES if q in paint]
            if i == 0 and "line" in told:
                chips.append(("line", told["line"]))
            blocks.append((name if i == 0 else f"{name} {i + 1}", chips))
        if "down" in told:
            blocks.append((f"{name} DOWN", [("", q) for q in told["down"]]))
    high = cell + 36
    deep = -(-len(blocks) // across)
    out, texts = np.full((deep * high + 10, across * wide, 3), 0.94), []
    for i, (name, chips) in enumerate(blocks):
        top, left = (i % deep) * high + 10, (i // deep) * wide + 10
        texts.append((name, top, left))
        for j, (tone, colour) in enumerate(chips):
            x = left + j * 124
            out[top + 14 : top + 14 + cell - 16, x : x + 116] = _rgb(colour)
            texts.append((f"{tone} {colour[1:]}".strip(), top + cell + 2, x))
    return out, texts


def said(told):
    """The colours of a part in one cell of a table."""
    out = []
    for paint in told["paints"][:3]:
        out.append(" ".join(f"{CALLED[q]}{paint[q]}" for q in TONES if q in paint))
    if "line" in told:
        out.append(f"线{told['line']}")
    if "down" in told:
        out.append("从上到下 " + "→".join(told["down"]))
    return "；".join(out)
