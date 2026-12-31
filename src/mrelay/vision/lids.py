# SPDX-License-Identifier: GPL-3.0-only
"""What is drawn over an eye, as shapes one can build: the upper lash as a band with single points standing
off it, the crease of the lid, the brow. All of it in the enlarged, upright picture of one eye (see iris.py).

A band with separate tufts, each with a root, a length, a width and a direction, is how qinglong builds lashes
(https://github.com/sdbds/qinglong-CPP3Dmodeling-skills); there somebody types the numbers in, here they are
read off the picture. numpy only."""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from . import arcs, pixels
from .strokes import blur

STATIONS = 12  # places along a band


def _profile(mask, count=STATIONS):
    """(middle line, thickness) at places evenly spread over the columns of a band."""
    columns = np.flatnonzero(mask.any(0))
    first = mask.argmax(0)[columns]
    last = len(mask) - mask[::-1].argmax(0)[columns]
    at = np.linspace(columns[0], columns[-1], count)
    top, low = (
        np.interp(at, columns, _even(v.astype(float), len(columns) / count / 3)) for v in (first, last)
    )
    # a band that climbs is thinner than it is high
    lean = np.cos(np.arctan(np.gradient((top + low) / 2, at)))
    return np.stack([at, (top + low) / 2], 1), (low - top) * lean


def _even(v, wide):
    reach = max(int(3 * wide), 1)
    k = np.exp(-((np.arange(-reach, reach + 1) / max(wide, 0.5)) ** 2) / 2)
    return np.convolve(np.pad(v, reach, mode="edge"), k / k.sum(), "valid")


def _across(light, p, aside, wide):
    """How much darker it is at a place, or close beside it, than on both sides; and where exactly."""
    q = p + aside * np.linspace(-0.12, 0.12, 13)[:, None] * wide
    x, y = np.clip(np.round(q).astype(int), 0, np.array(light.shape[::-1]) - 1).T
    c = light[y, x]
    k = 3 + int(c[3:-3].argmin())
    return min(c[:k].max(), c[k + 1 :].max()) - c[k], q[k]


def _hair(light, start, tip, wide, slim):
    """Whether what looks like a point of the lashes is the outline of hair that comes down to the eye: that
    is long, or thin and not at its end where the ink seems to end."""
    far = np.hypot(*(tip - start))
    along = (tip - start) / far
    aside = along[::-1] * [-1, 1]
    on = sum(_across(light, tip + along * k * wide, aside, wide)[0] > 0.04 for k in (0.1, 0.16, 0.22)) >= 2
    return far > 0.42 * wide or slim > 6 or (on and slim > 2.75)


def _end(light, start, tip, wide):
    """The very end of a point: it fades out over its last pixels, where it is thinner than one."""
    along = (tip - start) / np.hypot(*(tip - start))
    aside = along[::-1] * [-1, 1]
    for _ in range(max(round(0.12 * wide), 1)):
        dark, at = _across(light, tip + along, aside, 0.6 * wide)
        if dark < 0.05 or np.hypot(*(at - tip)) > 2.5:
            break
        tip = tip + along + 0.5 * ((at - tip - along) @ aside) * aside
    return tip


def lash(mask, wide, body, ink, light):
    """The upper lash: {band: middle line and thickness, tufts, outline}, or None. `wide`: of the iris
    `body`; `ink`: the same before the outlines of
    hair that run into it were cut off, and with them the last of the points."""
    if mask.sum() < 0.02 * wide**2:
        return None
    # the band is what is still there when everything thin is gone; what is left over are the points
    columns = mask.sum(0)
    typical = np.percentile(columns[columns > 0], 60)
    reach = max(1.5, 0.3 * typical)
    core = pixels.shrunk(mask, reach)
    number = pixels.labels(core)[0]
    count = np.bincount(number[number > 0])
    if not len(count):
        return None
    big = [n for n in range(1, len(count)) if count[n] > 0.12 * count.max()]
    band = pixels.grown(np.isin(number, big), reach + 0.6) & mask
    for _ in range(3):  # a band runs out thin: what goes on from its end in its own direction belongs to it
        number = pixels.labels(mask & ~pixels.grown(band, 1.0))[0]
        have = np.flatnonzero(band.any(0))
        for n in range(1, int(number.max()) + 1):
            v, u = np.nonzero(number == n)
            beyond = max(have[0] - u.min(), u.max() - have[-1])
            if beyond > 0.12 * wide and beyond > 0.8 * np.ptp(v):
                band |= number == n
    band = pixels.solid(pixels.grown(band, 1.5) & mask)
    rest = ink & ~pixels.grown(band, 1.0)
    line, thickness = _profile(band)
    near = pixels.grown(band, 3.0)
    tufts = []
    number = pixels.labels(rest)[0]
    y, x = np.indices(mask.shape)
    rim = pixels.grown(body, 0.12 * wide)
    for n in range(1, int(number.max()) + 1):
        one = number == n
        root = pixels.grown(one, 2.5) & near
        if one.sum() < 0.0006 * wide**2 or not root.any():
            continue
        start = np.array([x[root].mean(), y[root].mean()])
        away = np.hypot(x[one] - start[0], y[one] - start[1])
        tip = np.array([x[one][away.argmax()], y[one][away.argmax()]], float)
        far = float(np.hypot(*(tip - start)))
        if far < 0.03 * wide or (tip[1] > start[1] and rim[int(start[1]), int(start[0])]):
            continue
        thick = 2 * one.sum() / far
        if _hair(light, start, tip, wide, far / thick):
            continue
        tip = _end(light, start, tip, wide)
        if np.hypot(*(tip - start)) < 0.08 * wide:  # judged by all of it, not by the thick part
            continue
        tufts.append(
            {"root": start, "tip": tip, "long": float(np.hypot(*(tip - start))), "wide": float(thick)}
        )
    ring = max(pixels.outlines(mask), key=len)
    return {"line": line, "thick": thickness, "tufts": tufts, "ring": np.asarray(ring, float)}


def opening(body, white, lash, line, lab, skin, wide):
    """The two edges of the open eye, corner to corner: above it runs along the roots of the lashes (`line`: a
    row per column), below it is hardly ever drawn and goes by where the white turns into skin."""
    if white.sum() < 0.01 * wide**2:
        return None
    pale = np.median(lab[pixels.shrunk(white, 1)] if pixels.shrunk(white, 1).any() else lab[white], 0)
    # the white is often in shade: what tells it from skin is the colour more than the light
    weigh = np.array([0.35, 1.0, 1.0])
    way = (skin - pale) * weigh
    size = np.linalg.norm(way)
    columns = np.flatnonzero(lash.any(0) & (line < len(lab)))
    under = body | white
    held = np.flatnonzero(under.any(0))
    columns = columns[(columns > held[0] - 0.12 * wide) & (columns < held[-1] + 0.12 * wide)]
    # the lowest ink over the eye: a point that stands off the lashes lies above it
    y = np.arange(len(lab))[:, None]
    over = lash & (y < np.flatnonzero(body.any(1)).mean())
    top = np.where(over.any(0), len(lab) - over[::-1].argmax(0), line)[columns].astype(float)
    low = np.full(len(columns), np.nan)
    share = blur(((lab - pale) * weigh @ way) / max(size, 1e-6) ** 2, 1.5)
    deep = np.flatnonzero(body.any(1))[-1] + 0.12 * wide  # no lid hangs far below the iris
    for i, c in enumerate(columns):
        iris = body[:, c].any()
        begin = len(body) - body[::-1, c].argmax() if iris else int(top[i]) + 1
        if size > 0.025:
            # below the lashes first something white, then skin; the iris curves up at its sides, and there
            # white shows under it
            at = share[begin : int(deep), c]
            first = np.flatnonzero(at[: int((0.15 if iris else 0.6) * wide)] < 0.4)
            after = np.flatnonzero(at[first[0] :] > 0.5) if len(first) else first
            if len(after):
                low[i] = begin + first[0] + after[0]
            elif not len(first):
                low[i] = begin if iris else top[i]
        elif white[:, c].any() or iris:
            low[i] = len(white) - (white | body)[::-1, c].argmax()
    # from the iris outwards the eye is open until there is no white under the lashes
    here = np.flatnonzero(body.any(0))
    middle = int(np.searchsorted(columns, (here[0] + here[-1]) / 2))
    known = ~np.isnan(low)
    if not known.any():
        return None
    low = np.interp(columns, columns[known], low[known])
    wideopen = low - top > 0.035 * wide
    shut = np.flatnonzero(~wideopen)
    first = shut[shut < middle].max(initial=-1) + 1
    last = shut[shut > middle].min(initial=len(columns))
    if last - first < 1.1 * wide:
        return None
    columns, top, low = columns[first:last], top[first:last], low[first:last]
    # the corners lie at the roots of the lashes
    corners = [[columns[i], top[i] + min((low[i] - top[i]) / 2, 0.06 * wide)] for i in (0, -1)]
    return [
        {"line": arcs.swing(*corners, np.stack([columns, y], 1), STATIONS, wide), "thick": np.zeros(STATIONS)}
        for y in (top, low)
    ]


def _level(light, wide):
    """How much every pixel looks like a dark line that runs more or less across."""
    out = np.zeros_like(light)
    for s in wide:
        soft = blur(light, s)
        k = max(round(1.6 * s), 1)
        pad = np.pad(soft, k, mode="edge")
        down = (pad[2 * k :, k:-k] + pad[: -2 * k, k:-k]) / 2 - soft
        side = (pad[k:-k, 2 * k :] + pad[k:-k, : -2 * k]) / 2 - soft
        out = np.maximum(out, down - 1.2 * np.maximum(side, 0))
    return np.maximum(out, 0)


def _path(gain, steep):
    """The line from the left to the right that gathers most, one place in every column."""
    tall, wide = gain.shape
    total, came = gain[:, 0].copy(), np.zeros((tall, wide), int)
    cost = 0.012 * np.abs(np.arange(-steep, steep + 1))
    for i in range(1, wide):
        pad = np.pad(total, steep, constant_values=-1e9)
        choice = np.stack([pad[j : j + tall] - cost[j] for j in range(2 * steep + 1)])
        came[:, i] = choice.argmax(0) - steep
        total = choice.max(0) + gain[:, i]
    at = np.zeros(wide, int)
    at[-1] = total.argmax()
    for i in range(wide - 1, 0, -1):
        at[i - 1] = np.clip(at[i] + came[at[i], i], 0, tall - 1)
    return at


def across(light, low, high, unit, wides, least, only=True):
    """The longest dark line that crosses between two borders given per column (nan: nothing there).
    `only`: where it may be at all.
    Hair may lie over it: gaps are bridged and counted. {line, thick, seen} or None. `unit`: iris width."""
    y = np.arange(len(light))[:, None]
    with np.errstate(invalid="ignore"):
        zone = (y > high[None]) & (y < low[None]) & only
    columns = np.flatnonzero(zone.any(0))
    if len(columns) < 0.4 * unit:
        return None
    left, right = columns[0], columns[-1] + 1
    form = _level(light, wides)
    gain = np.where(zone, np.minimum(form / least, 2.0), -0.5)[:, left:right]
    at = _path(gain - 0.15, 2)
    have = gain[at, np.arange(right - left)] > 0.9
    # the stretch that is worth most: a gap costs, a piece that was seen pays
    score = np.where(have, 1.0, -0.55)
    run = np.cumsum(score)
    before = np.minimum.accumulate(np.r_[0, run[:-1]])
    end = int((run - before).argmax())
    start = int(np.r_[0, run[:-1]][: end + 1].argmin())
    if end - start < 0.45 * unit:
        return None
    x = np.arange(start, end + 1)
    seen = have[start : end + 1]
    middle = _even(np.interp(x, x[seen], at[start : end + 1][seen].astype(float)), 0.05 * unit)
    # where it turns down steeply it has gone over to a strand of hair
    flat = np.abs(np.gradient(middle)) < 0.75
    bad = np.flatnonzero(~flat)
    centre = len(x) // 2 if flat[len(x) // 2] else int(np.flatnonzero(flat)[0]) if flat.any() else 0
    first = bad[bad < centre].max(initial=-1) + 1
    last = bad[bad > centre].min(initial=len(x))
    if last - first < 0.45 * unit:
        return None
    x, seen, middle = x[first:last], seen[first:last], middle[first:last]
    line = np.stack([x + left, middle], 1)
    # its thickness: as far up and down as it stays darker than half way to what is above and below
    thick = []
    for (u, v), ok in zip(line, seen, strict=True):
        if not ok:
            continue
        reach = int(0.22 * unit)
        c = light[max(int(v) - reach, 0) : int(v) + reach + 1, int(u)]
        mid = min(int(v), reach)
        inner = c[max(mid - 2, 0) : mid + 3].min()
        half = (inner + min(c[:mid].max(initial=inner), c[mid:].max(initial=inner))) / 2
        dark = np.flatnonzero(c <= half)
        if len(dark):  # the path may run along the rim of a broad or outlined stroke: step into it
            v, mid = v + dark[np.abs(dark - mid).argmin()] - mid, int(dark[np.abs(dark - mid).argmin()])
        up = np.flatnonzero(c[: mid + 1][::-1] > half)
        down = np.flatnonzero(c[mid:] > half)
        if len(up) and len(down) and up[0] + down[0] > 1:
            thick.append((u, up[0] + down[0] - 1, int(v) + (down[0] - up[0]) / 2))
    if len(thick) < 5:
        return None
    u, t, v = np.array(thick, float).T
    # the path runs anywhere inside a broad stroke: its middle is between the two edges
    off = v - np.interp(u, line[:, 0], line[:, 1])
    off = np.array([np.median(off[np.argsort(np.abs(u - at))[:9]]) for at in line[:, 0]])
    line[:, 1] += _even(off, 0.05 * unit)
    pick = np.linspace(0, len(line) - 1, STATIONS).round().astype(int)
    t = np.array([np.median(t[np.argsort(np.abs(u - line[i, 0]))[:7]]) for i in pick])
    reach = max(round(0.06 * unit), 1)
    clear = [bool(seen[max(i - reach, 0) : i + reach + 1].mean() > 0.6) for i in pick]
    return {"line": line[pick], "thick": t, "seen": float(seen.mean()), "clear": clear}


def read(up, far, lab, high, masks, skin, wide, middle):
    """(lash, crease, brow) in pixels of the enlarged eye `up`; the brow is looked for in `far`, a picture
    that reaches higher, with its lightness `high`."""
    lashes = lash(masks["lash"], wide, masks["iris"], masks["ink"], lab[..., 0])
    if lashes is None:
        return None, None, None
    x = np.arange(lab.shape[1])
    line, half = lashes["line"], lashes["thick"] / 2
    top = np.interp(x, line[:, 0], line[:, 1] - half, left=np.nan, right=np.nan)
    # a crease is drawn on skin, in the same curve as the lashes: seen from them it runs level
    ok = ~np.isnan(top)
    curve = np.polyval(np.polyfit(x[ok], top[ok], 3), np.clip(x, x[ok][0], x[ok][-1]))
    down = np.round(curve - curve.mean()).astype(int)
    rows = np.clip(np.arange(len(lab))[:, None] + down, 0, len(lab) - 1)
    near = pixels.grown(masks["lash"], 2)
    bare = blur((np.linalg.norm(lab - skin, axis=2) < 0.1).astype(float), 0.05 * wide) > 0.55
    light = np.where(near, skin[0], lab[..., 0])
    light, only = (np.take_along_axis(p, rows, 0) for p in (light, bare & ~near))
    flat = np.where(ok, curve.mean(), np.nan)
    wides = (0.018 * wide, 0.03 * wide)
    crease = across(light, flat - 0.05 * wide, flat - 0.5 * wide, wide, wides, 0.008, only)
    if crease and crease["seen"] < 0.7:
        crease = None
    if crease:
        crease["line"][:, 1] += np.interp(crease["line"][:, 0], x, curve - curve.mean())

    def there(p):
        return far.ahead(up.back(p))

    # the brow: over the crease, in the other picture
    k = far.k / up.k
    unit = wide * k
    edge = there(np.stack([line[:, 0], line[:, 1] - half], 1))
    x = np.arange(high.shape[1])
    centre = there(middle)[0]
    base = np.where(np.abs(x - centre) < 1.5 * unit, edge[:, 1].min(), np.nan)
    least = 0.75 * unit if crease else 0.45 * unit
    if crease:
        base = base + min(0.0, there(crease["line"])[:, 1].min() - edge[:, 1].min()) - 0.1 * unit
        least = 0.0
    brow = across(high, base - least, base - 2.1 * unit, unit, (0.035 * unit, 0.06 * unit), 0.02)
    return lashes, crease, brow


def told(shape, up, outer):
    """One of these shapes in pixels of the picture, from the nose outwards (`outer`: -1 when that is to the
    left, 1 to the right, 0 when nobody knows: then from the left)."""
    if shape is None:
        return None
    way = -1 if outer < 0 else 1
    out = {
        "line": up.back(shape["line"][::way]).round(2).tolist(),
        "thick": (shape["thick"][::way] / up.k).round(2).tolist(),
    }
    if "seen" in shape:
        out["seen"] = round(shape["seen"], 2)
        out["clear"] = shape["clear"][::way]  # at which places it was seen; elsewhere it is bridged
    if "tufts" in shape:
        out["tufts"] = [
            {
                "root": up.back(one["root"]).round(2).tolist(),
                "tip": up.back(one["tip"]).round(2).tolist(),
                "long": round(one["long"] / up.k, 2),
                "wide": round(one["wide"] / up.k, 2),
            }
            for one in sorted(shape["tufts"], key=lambda t: way * t["root"][0])
        ]
        ring = pixels.simple(shape["ring"], 1.2)
        out["ring"] = up.back(ring - 0.5).round(2).tolist()
    return out


def stroke(p, line, tint, reach=1):
    for a, b in pairwise(line):
        n = int(np.abs(b - a).max()) + 2
        q = np.round(a + (b - a) * np.linspace(0, 1, n)[:, None]).astype(int)
        for dx in range(reach + 1):
            for dy in range(reach + 1):
                x, y = q[:, 0] + dx, q[:, 1] + dy
                ok = (x >= 0) & (y >= 0) & (x < p.shape[1]) & (y < p.shape[0])
                p[y[ok], x[ok]] = tint


def shown(far, up, lashes, crease, brow):
    """The eye and what is over it, plain and with the shapes drawn in."""
    p = far.rgb.copy()

    def there(q):
        return far.ahead(up.back(q))

    def ribs(line, thick, tint):
        for (u, v), t in zip(line, thick, strict=True):
            stroke(p, np.array([[u, v - t / 2], [u, v + t / 2]]), tint, 0)

    if lashes:
        stroke(p, there(lashes["line"]), (1, 0, 0))
        ribs(there(lashes["line"]), lashes["thick"] * far.k / up.k, (1, 0, 0))
        for one in lashes["tufts"]:
            stroke(p, there([one["root"], one["tip"]]), (0, 0.85, 0))
    if crease:
        stroke(p, there(crease["line"]), (1, 0.6, 0))
    if brow:
        stroke(p, brow["line"], (1, 0, 1))
        ribs(brow["line"], brow["thick"], (1, 0, 1))
    return np.concatenate([far.rgb, p], 0)
