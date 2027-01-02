# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""A head looked at from all round, by measuring and not by eye: its polygons are cut height by height in eight
directions, and from above and below, and the outlines are held against the cleaned views of `views.straight`.

Lengths are in distances from eye to chin; height 0 is the chin. The face looks along -y. A turn of 0 shows the front,
45 and 90 the face looking to the left of the picture, 180 the back."""

from __future__ import annotations

import numpy as np

from ..vision import raster
from . import outline, push

EIGHT = tuple(range(0, 360, 45))
TILTS = (-40, 0, 40)  # from below, level, from above
UP = np.arange(-0.4, 3.2, 0.04)
DRAWN = {"front": 0, "turn": 45, "side": 90, "back": 180}
# stretches of the side of the outline where the face is, and of the one where the nape is
PARTS = {
    "脖子": (-0.3, 0.0),
    "下巴": (0.0, 0.3),
    "嘴和鼻子": (0.3, 0.85),
    "眼睛": (0.85, 1.3),
    "额头": (1.3, 2.3),
}


def view(turn, tilt=0.0):
    """The turn of space that brings a place to look from before the camera: x across, y away, z up."""
    a, b = np.radians(turn), np.radians(-tilt)
    c, s, d, e = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    return np.array([[1.0, 0, 0], [0, d, e], [0, -e, d]]) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])


def seen(shapes, turn, tilt=0.0):
    """Triangles (n, 3, xyz) as a level camera meets them: x across the picture, z up it."""
    return shapes @ view(turn, tilt).T


def edges(shapes, chin, far, turn, tilt=0.0, up=UP):
    """(2, heights): the left and right edge of the outline. `up` rises in even steps."""
    about = seen(shapes - np.array([0, 0, chin]), turn, tilt) / far
    step = (up[-1] - up[0]) / (len(up) - 1)
    one, two = about.reshape(-1, 3), about[:, (1, 2, 0)].reshape(-1, 3)
    a, b = (one[:, 2] - up[0]) / step, (two[:, 2] - up[0]) / step
    first = np.maximum(np.ceil(np.minimum(a, b)), 0).astype(int)
    many = np.minimum(np.ceil(np.maximum(a, b)), len(up)).astype(int) - first  # the heights each side crosses
    use = np.flatnonzero(many > 0)
    which = np.repeat(use, many[use])
    start = np.repeat(np.cumsum(many[use]) - many[use], many[use])
    level = first[which] + np.arange(len(which)) - start
    t = (level - a[which]) / (b[which] - a[which])
    x = one[which, 0] + t * (two[which, 0] - one[which, 0])
    low, high = np.full(len(up), np.inf), np.full(len(up), -np.inf)
    np.minimum.at(low, level, x)
    np.maximum.at(high, level, x)
    out = np.array([low, high])
    return np.where(np.isfinite(out), out, np.nan)


def drawn(mask, chin, far, up=UP):
    """The same of a cut-out drawing; its chin is at row `chin` and `far` pixels are one unit."""
    return outline.of_mask(mask, chin, far, mask.shape[1] / 2, up)[1:]


def _slid(one, two, where):
    """`one` moved sideways so that it lies on `two` at the heights `where`."""
    gap = np.nanmean((two - one)[:, where])
    return one + (0.0 if np.isnan(gap) else gap)


def placed(shapes, chin, far, masks):
    """(row of the chin, pixels for one unit) of the cleaned views: where front and side lie best on the polygons.
    The whole outline places them, not single points."""
    size = len(masks["front"])
    own = {n: edges(shapes, chin, far, DRAWN[n]) for n in ("front", "side") if n in masks}
    top = (shapes[..., 2].max() - chin) / far
    skull = (UP > 0.15) & (top - 0.1 > UP)

    def off(unit, row):
        gaps = []
        for n, e in own.items():
            d = drawn(masks[n], row, unit)
            gaps.append(np.abs(_slid(d, e, skull) - e)[:, skull])
        return np.nanmean(np.minimum(np.nan_to_num(np.concatenate(gaps, 1), nan=0.3), 0.3))

    crown = np.flatnonzero(masks["front"].any(1))[0]
    best = min(
        (off(unit, crown + grow * top * unit), crown + grow * top * unit, unit)
         for unit in np.linspace(0.12, 0.26, 29) * size for grow in np.linspace(0.94, 1.06, 7)
    )  # fmt: skip
    return best[1], best[2]


def against(shapes, chin, far, masks, place=None, turn=None):
    """{view: {"turn", "off": {part: how far apart, in units}, "nape", "own", "drawn"}} for the views given."""
    row, unit = place or placed(shapes, chin, far, masks)
    out = {}
    for name, mask in masks.items():
        want = drawn(mask, row, unit)
        skull = (UP > 1.3) & np.isfinite(want).all(0)
        best = None
        # nobody draws 45 degrees exactly: the angle is looked for
        for angle in ([turn] if turn else range(25, 61, 5)) if name == "turn" else (DRAWN[name],):
            own = edges(shapes, chin, far, angle)
            there = skull & np.isfinite(own).all(0)
            own = _slid(own, want, there)
            gap = np.abs(own - want)
            face = (UP > 0) & (UP < 2.3)
            score = np.nanmean(gap[0, face])
            if best is None or score < best[0]:
                best = score, angle, own, gap
        _, angle, own, gap = best
        off = {}
        for part, (a, b) in PARTS.items():
            at = (a <= UP) & (b > UP)
            side = gap[:1] if name in ("turn", "side") else gap
            if name in ("front", "back") and part in ("眼睛", "嘴和鼻子"):
                continue  # the ears are there
            if np.isfinite(side[:, at]).any():
                off[part] = float(np.nanmean(side[:, at]))
        at = (UP >= -0.3) & (UP < 0.0)
        nape = (
            float(np.nanmean(gap[1, at]))
            if name in ("turn", "side") and np.isfinite(gap[1, at]).any()
            else None
        )
        out[name] = {"turn": angle, "off": off, "nape": nape, "own": own, "drawn": want}
    return out


# nine places for the face: the other side is its mirror, see `uneven`, and the back has no face
PLACES = tuple((tilt, turn) for tilt in TILTS for turn in (0, 45, 90))
GRID, CELL = 64, 0.045


def relief(shapes, chin, far):
    """(places, GRID, GRID): how far away the nearest polygon is, seen from each place; nan where there is none. A
    hollow in a cheek is in no outline, so the whole surface is read and not its edge."""
    about = (shapes - np.array([0, shapes[..., 1].min() + 1.2 * far, chin])) / far
    out = []
    for tilt, turn in PLACES:
        q = seen(about, turn, tilt)
        flat = np.stack([(q[..., 0] + 1.5) / CELL, (2.3 - q[..., 2]) / CELL, q[..., 1]], 2)
        top, deep = raster.frontmost(flat, GRID, GRID)
        row, column = np.mgrid[:GRID, :GRID]
        met = np.stack([column * CELL - 1.5, deep, 2.3 - row * CELL], -1)
        met = np.where(top[..., None] >= 0, met, 0) @ view(turn, tilt)  # where on the head that is
        high, side = met[..., 2], np.abs(met[..., 0])
        # the eyes are holes on some heads and filled on others, and have checks of their own
        eye = (high > 0.7) & (high < 1.4) & (side > 0.1) & (side < 0.9) & (met[..., 1] < 0.2)
        out.append(np.where((top >= 0) & ~eye, deep, np.nan))
    return np.array(out)


def dented(shapes, chin, far, step=3):
    """(how far a cheek bends inwards over a short way, height, distance from the middle). Cheeks of finished heads
    bulge everywhere, so this needs no other heads to compare with. Both sides are looked at."""
    row, column = np.mgrid[:GRID, :GRID]
    c, best = slice(step, -step), (-1.0, 0.0, 0.0)
    for turn in (45, -45):
        about = (shapes - np.array([0, shapes[..., 1].min() + 1.2 * far, chin])) / far
        q = seen(about, turn)
        flat = np.stack([(q[..., 0] + 1.5) / CELL, (2.3 - q[..., 2]) / CELL, q[..., 1]], 2)
        top, deep = raster.frontmost(flat, GRID, GRID)
        met = np.stack([column * CELL - 1.5, np.where(top >= 0, deep, 0), 2.3 - row * CELL], -1) @ view(turn)
        side, high = np.abs(met[..., 0]), met[..., 2]
        cheek = (
            (top >= 0) & (high > 0.2) & (high < 0.62) & (side > 0.38) & (side < 0.8) & (met[..., 1] < -0.2)
        )
        z = np.where(cheek, deep, np.nan)
        for i, j in ((step, 0), (0, step), (step, step), (step, -step)):
            one, two = np.full_like(z, np.nan), np.full_like(z, np.nan)
            one[c, c] = z[step - i : GRID - step - i, step - j : GRID - step - j]
            two[c, c] = z[step + i : GRID - step + i, step + j : GRID - step + j]
            slope = (one - two) / (2 * np.hypot(i, j) * CELL)
            bend = (z - (one + two) / 2) / np.sqrt(1 + slope**2)
            if np.isfinite(bend).any():
                k = np.unravel_index(np.nanargmax(bend), bend.shape)
                best = max(best, (float(bend[k]), float(high[k]), float(met[k][0])))
    return best


def as_drawn(shapes, chin, far, masks):
    """{"front", "left"} of the cleaned views as `outline.of_mask` gives them, brought onto the polygons by the skull."""
    row, unit = placed(shapes, chin, far, masks)
    out = {}
    for name, called in (("front", "front"), ("side", "left")):
        middle = masks[name].shape[1] / 2
        skull = UP > 1.3
        own, want = edges(shapes, chin, far, DRAWN[name]), drawn(masks[name], row, unit)
        gap = np.nanmean((own - want)[:, skull & np.isfinite(own).all(0) & np.isfinite(want).all(0)])
        out[called] = outline.of_mask(masks[name], row, unit, middle - gap * unit)
    return out


def _odd(own, family, ways=8):
    """What of a relief the family's own ways of differing cannot make, smoothed over 5 cells."""
    known = np.isfinite(family).mean(0) > 0.9
    middle = family[:, known]
    there = np.isfinite(middle)
    middle = np.where(there, middle, 0).sum(0) / there.sum(0)
    spread = np.where(there, family[:, known] - middle, 0)
    power, mix = np.linalg.eigh(spread @ spread.T)
    ways = min(ways, int((power > power[-1] * 1e-9).sum()))
    power, mix = power[::-1][:ways], mix[:, ::-1][:, :ways]
    basis = (mix / np.sqrt(power)).T @ spread
    gap = own[known] - middle
    away = np.abs(np.nan_to_num(gap, nan=9.0)) > 0.45  # an ear or the skull stands before the face there
    gap = np.where(away, 0, gap)
    left = np.full(known.shape, np.nan)
    left[known] = np.where(away, np.nan, gap - (basis @ gap) @ basis)
    good = np.isfinite(left)
    total, count = np.where(good, left, 0), good * 1.0
    for axis in (1, 2):
        total = sum(np.roll(total, k, axis) for k in range(-2, 3))
        count = sum(np.roll(count, k, axis) for k in range(-2, 3))
    return np.where(count > 20, total / np.maximum(count, 1), np.nan)


def usual(family):
    """(places, GRID, GRID): how odd finished heads are to each other at every cell, each left out in turn."""
    own = np.array([_odd(one, np.delete(family, k, 0)) for k, one in enumerate(family)])
    good = np.isfinite(own)
    return np.maximum(np.sqrt((np.where(good, own, 0) ** 2).sum(0) / np.maximum(good.sum(0), 1)), 0.01)


def odd(own, family, often=None):
    """(how many times as odd as finished heads are, tilt, turn, height, across) at the oddest cell."""
    times = np.abs(_odd(own, family)) / (usual(family) if often is None else often)
    if not np.isfinite(times).any():
        return None
    k, row, column = np.unravel_index(np.nanargmax(times), times.shape)
    return float(times[k, row, column]), *PLACES[k], 2.3 - row * CELL, column * CELL - 1.5


def lower(shapes, chin, far):
    """How far the mouth lies behind the forehead, seen from the side."""
    e = edges(shapes, chin, far, 90, up=np.array([0.35, 1.6]))[0]
    return float(e[0] - e[1])


def uneven(shapes, chin, far):
    """(the most that the outline from one side differs from the one from the other, turn, tilt)."""
    worst = 0.0, 0, 0
    for tilt in TILTS:
        for turn in (0, 45, 90, 135, 180):
            one, two = edges(shapes, chin, far, turn, tilt), edges(shapes, chin, far, -turn, tilt)
            gap = np.abs(one + two[::-1])
            if np.isfinite(gap).any():
                worst = max(worst, (float(np.nanpercentile(gap, 98)), turn, tilt))
    return worst


NAMED = {"front": "正面", "turn": "45 度", "side": "侧面", "back": "背面"}


def measures(shapes, chin, far, masks, family=None, often=None, place=None, turn=None):
    """([(code, value, where)], what `against` gave) for asset.checks."""
    views = against(shapes, chin, far, masks, place, turn)
    out = []
    for name, seen_ in views.items():
        face = {q: x for q, x in seen_["off"].items() if q != "脖子"}
        if face:
            worst = max(face, key=face.get)
            out.append(("AROUND_FACE", face[worst], f"{NAMED[name]}的{worst}"))
        neck = [x for x in (seen_["off"].get("脖子"), seen_["nape"]) if x is not None]
        if neck:
            out.append(("AROUND_NECK", max(neck), NAMED[name]))
    out.append(("LOWER_FACE", lower(shapes, chin, far), "侧面"))
    if turn is None:  # a given turn is that of a try, which leaves both sides as they are
        bend, height, across = dented(shapes, chin, far)
        out.append(
            (
                "CHEEK_DENT",
                max(0.0, bend),
                f"{'左' if across > 0 else '右'}脸颊，高 {height:.1f}、离中线 {abs(across):.1f}",
            )
        )
        gap, angle, tilt = uneven(shapes, chin, far)
        out.append(("AROUND_EVEN", gap, f"转 {angle} 度、{_tilted(tilt)}"))
    if family is not None and (found := odd(relief(shapes, chin, far), family, often)):
        times, tilt, angle, height, across = found
        out.append(
            ("AROUND_ODD", times, f"转 {angle} 度、{_tilted(tilt)}，高 {height:.1f}、横 {across:+.1f}")
        )
    return [q for q in out if np.isfinite(q[1])], views


def _tilted(tilt):
    return "平视" if not tilt else f"俯拍 {tilt} 度" if tilt > 0 else f"仰拍 {-tilt} 度"


LOOKS = (
    (0, 0),
    (45, 0),
    (-45, 0),
    (180, 0),
    (90, 0),
    (-90, 0),
    (45, -30),
    (-45, -30),
)  # turn, tilt: two rows of four


WHOLE = (-0.5, 3.4, 0.0, 4.2)  # lowest, highest, middle, how wide
CLOSE = {45: (-0.08, 1.02, -0.1, 1.5), 90: (-0.08, 1.02, -0.55, 1.5)}  # one cheek


def clay(shapes, chin, far, turn, tilt=0.0, high=440, window=WHOLE, ear=None):
    """(high, wide, 3) the head as grey clay, lit low from the side that the face is turned to. Turned the other way the
    light is mirrored too, so that two like cheeks look alike. With `ear`, where the ears stand in y, the heights and the
    degrees round the head are painted on the skin: that is how a place on a cheek is told."""
    about = (shapes - np.array([0, 0, chin])) / far
    # one normal for all corners at one place, or every polygon would stand out
    spots, same = np.unique(np.round(about.reshape(-1, 3), 5), axis=0, return_inverse=True)
    same = same.reshape(-1, 3)
    flat = np.cross(about[:, 1] - about[:, 0], about[:, 2] - about[:, 0])
    smooth = np.zeros_like(spots)
    for k in range(3):
        np.add.at(smooth, same[:, k], flat)
    smooth = smooth @ view(turn, tilt).T
    smooth /= np.maximum(np.linalg.norm(smooth, axis=1, keepdims=True), 1e-12)
    low, top_, middle, broad = window
    scale = high / (top_ - low)
    wide = int(broad * scale)
    q = seen(about, turn, tilt)
    corners = np.stack(
        [(q[..., 0] - middle + broad / 2) * scale, high - 1 - (q[..., 2] - low) * scale, q[..., 1]], 2
    )
    top, _ = raster.frontmost(corners, high, wide)
    row, column = np.nonzero(top >= 0)
    hit = top[row, column]
    a, b, c = (corners[hit, k, :2] for k in range(3))
    x = np.stack([column, row], 1)

    def area(u, v, w):
        return (v[:, 0] - u[:, 0]) * (w[:, 1] - u[:, 1]) - (w[:, 0] - u[:, 0]) * (v[:, 1] - u[:, 1])

    share = np.stack([area(b, c, x), area(c, a, x), area(a, b, x)], 1) / area(a, b, c)[:, None]
    lean = (smooth[same[hit]] * share[..., None]).sum(1)
    lean /= np.maximum(np.linalg.norm(lean, axis=1, keepdims=True), 1e-12)
    lean = np.where(lean[:, 1:2] > 0, -lean, lean)  # towards the camera, whichever way the polygon is wound
    light = np.array([0.8 if turn < 0 else -0.8, -0.5, 0.35])
    page = np.ones((high, wide, 3))
    # never quite black: a dent in a flat shadow is not seen
    page[row, column] = 0.08 + 0.86 * (0.5 + 0.5 * lean @ light / np.linalg.norm(light))[:, None] ** 1.5
    if ear is not None:
        at = (about[hit] * share[..., None]).sum(1) - [0, ear / far, 0]
        up, round_ = (np.full((high, wide), np.nan) for _ in range(2))
        up[row, column], round_[row, column] = at[:, 2], np.degrees(np.arctan2(np.abs(at[:, 0]), -at[:, 1]))
        _ruled(page, up, round_)
    return page


SIGNS = {  # 3 by 5 dots each
    "0": "111101101101111",
    "1": "010110010010111",
    "2": "111001111100111",
    "3": "111001111001111",
    "4": "101101111001001",
    "5": "111100111001111",
    "6": "111100111101111",
    "7": "111001001001001",
    "8": "111101111101111",
    "9": "111101111001111",
    ".": "000000000000010",
}


def _write(page, row, column, text, colour, size=3):
    for sign in text:
        dots = np.array([int(d) for d in SIGNS[sign]], bool).reshape(5, 3)
        dots = dots.repeat(size, 0).repeat(size, 1)
        h, w = dots.shape
        if row >= 0 and column >= 0 and row + h <= page.shape[0] and column + w <= page.shape[1]:
            page[row : row + h, column : column + w][dots] = colour
        column += w + size


def _ruled(page, up, round_):
    """Heights in blue and degrees round the head in orange, painted on the skin and numbered."""
    lines = [(round_, v, 6, str(v), (0.9, 0.3, 0.1)) for v in range(15, 91, 15)]
    lines += [(up, v / 10, 0.06, f"{v / 10:.1f}", (0.1, 0.4, 0.95)) for v in range(1, 10)]
    shown = (up > 0.02) & (up < 0.95) & (round_ < 100)
    for field, value, jump, text, colour in lines:
        one, two = field[:-1, :-1], field[1:, 1:]
        on = np.zeros(field.shape, bool)
        on[:-1, :-1] = ((one - value) * (two - value) <= 0) & (np.abs(one - two) < jump)
        on &= shown
        page[on] = page[on] * 0.35 + np.array(colour) * 0.65
        row, column = np.nonzero(on)
        if not len(row):
            continue
        if field is up:
            k = column.argmin()
            _write(page, max(row[k] - 7, 0), max(column[k] - 42, 0), text, colour)
        else:
            k = row.argmax()
            _write(page, min(row[k] + 4, page.shape[0] - 16), max(column[k] - 10, 0), text, colour)


def cheek(shapes, chin, far, ear, high=520):
    """One cheek large, from 45 degrees and from the side; below the same with heights and degrees painted on it."""
    return np.concatenate(
        [
            np.concatenate(
                [clay(shapes, chin, far, t, 0.0, high, CLOSE[t], ear if ruled else None) for t in CLOSE], 1
            )
            for ruled in (False, True)
        ],
        0,
    )


def look(shapes, chin, far, views, high=440):
    """The page to judge by. Above: front, 45 degrees from both sides, back. Below: both sides, 45 degrees from both sides
    from below. Where there is a drawing its outline is over it in blue, the head's own in red."""
    drawn_at = {shown: name for name, shown in DRAWN.items()}
    made = []
    for turn, tilt in LOOKS:
        given = views.get(drawn_at.get(turn)) if not tilt else None
        angle = given.get("turn", turn) if given else turn
        page = clay(shapes, chin, far, angle, tilt, high)
        if given:  # `against` slid the outlines onto the drawing: back to where the clay is
            back = np.nanmean(edges(shapes, chin, far, angle) - given["own"])
            page = _lined(page, {k: given[k] + back for k in ("drawn", "own")})
        made.append(page)
    return np.concatenate([np.concatenate(made[:4], 1), np.concatenate(made[4:], 1)], 0)


def _lined(page, seen_):
    """The outlines over a page: blue as drawn, red as made."""
    scale = page.shape[0] / 3.9
    fine = np.arange(UP[0], UP[-1], 0.5 / scale)
    for key, colour in (("drawn", (0.1, 0.45, 1.0)), ("own", (1.0, 0.25, 0.15))):
        for edge in seen_[key]:
            good = np.isfinite(edge)
            if good.sum() < 2:
                continue
            x = np.interp(fine, UP[good], edge[good], left=np.nan, right=np.nan)
            row, column = page.shape[0] - 1 - (fine + 0.5) * scale, (x + 2.1) * scale
            there = np.isfinite(column) & (row >= 0) & (column >= 0) & (column < page.shape[1] - 2)
            r, c = row[there].astype(int), column[there].astype(int)
            page[r, c] = page[r, c + 1] = colour
    return page


def picture(views, high=480):
    """The outlines side by side: blue as drawn, red as made."""
    return np.concatenate([_lined(np.ones((high, int(4.2 * high / 3.9), 3)), q) for q in views.values()], 1)


UNPUSHED = ("AROUND_EVEN", "CHEEK_DENT")  # no push of a whole stretch mends these


def named(measured):
    """{name: (code, value)}: the same name however the place of what was found wanders."""
    wanders = (*UNPUSHED, "AROUND_ODD")
    return {code if code in wanders else f"{code} {of}": (code, value) for code, value, of in measured}


def _strain(made, gates):
    """One number for a head: how near it is to every gate, far ones counting most."""
    out = 0.0
    for code, value, _ in made:
        # the mouth of finished heads lies 0.09 behind the forehead; both ways from there are worse
        share = abs(value - 0.09) / 0.11 if code == "LOWER_FACE" else abs(value) / gates[code]
        out += share**4
    return out


def _wanted(views):
    """[(stretch, way, how much the drawing asks for)], read off the front and the side."""
    out = []
    side, front = views.get("side"), views.get("front")

    def middle(gap, low, high):
        here = gap[(low <= UP) & (high > UP)]
        return float(np.nanmean(here)) if np.isfinite(here).any() else 0.0

    if side:
        gap = side["own"] - side["drawn"]  # above 0: the head lies behind the drawing
        for stretch, low, high in (
            ("下半张脸", 0.0, 0.85),
            ("下巴", 0.0, 0.3),
            ("嘴和鼻子", 0.3, 0.85),
            ("额头", 1.3, 2.3),
        ):
            out.append((stretch, "前后", middle(gap[0], low, high)))
        out.append(("脖子", "前后", (middle(gap[0], -0.3, 0.0) + middle(gap[1], -0.3, 0.0)) / 2))
    if front:
        gap = (front["drawn"][1] - front["drawn"][0] - front["own"][1] + front["own"][0]) / 2
        for stretch, low, high in (("下巴", 0.0, 0.3), ("额头", 1.5, 2.3), ("脖子", -0.25, 0.0)):
            out.append((stretch, "宽窄", middle(gap, low, high)))
    return [(a, b, float(np.clip(c, -push.MOST, push.MOST))) for a, b, c in out if abs(c) > 0.02]


def advice(shapes, at, masks, gates, family=None, foot=None, most=3):
    """What to push, and by how much: [(stretch, way, amount)], and the measures after it. Each change the drawing asks
    for is tried at a quarter, a half, three quarters and the whole, and kept only if all the checks together are the
    better for it: a drawing that is wrong somewhere is then followed only as far as the rest allows."""
    chin, far = at["chin"], at["eye"][2] - at["chin"]
    often = None if family is None else usual(family)
    place = placed(shapes, chin, far, masks)
    done = []
    made, views = measures(shapes, chin, far, masks, family, often, place)
    best = _strain([q for q in made if q[0] not in UNPUSHED], gates)
    turn = views["turn"]["turn"] if "turn" in views else 45
    for _ in range(most):
        if all(abs(v) <= gates[c] for c, v, _ in made if c not in UNPUSHED):
            break
        tries = []
        for stretch, way, whole in _wanted(views):
            for share in (0.25, 0.5, 0.75, 1.0):
                amount = round(whole * share, 3)
                new = push.pushed(shapes.reshape(-1, 3), at, stretch, way, amount, foot).reshape(shapes.shape)
                after, seen_ = measures(new, chin, far, masks, family, often, place, turn)
                tries.append((_strain(after, gates), stretch, way, amount, new, after, seen_))
        if not tries:
            break
        found = min(tries, key=lambda t: t[0])
        if found[0] > 0.95 * best:
            break
        _, stretch, way, amount, shapes, _, _ = found
        made, views = measures(shapes, chin, far, masks, family, often, place)  # the angle looked for afresh
        made = [q for q in made if q[0] not in UNPUSHED]
        best, turn = _strain(made, gates), views["turn"]["turn"] if "turn" in views else 45
        done.append((stretch, way, amount))
    return done, made
