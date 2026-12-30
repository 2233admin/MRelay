# SPDX-License-Identifier: GPL-3.0-only
"""A pen that stamps: its tip is set down again and again along the stroke, as in a paint program.

Every mark is a short stroke of its own, so it can be long, slanted, split by grooves or thrown about, stays
sharp at any size and goes into an SVG like any other line. After the public manual of Pencil+ 4 Line (Brush
Detail); code our own.
"""

from __future__ import annotations

import math

import bpy
import numpy as np

from ..core.ops import Param

TIPS = ("不用", "一个点", "一簇点")
NAME = "MRelay · 笔头图"
MOST = 225  # points in one mark
STEP = 0.2  # pixels a mark goes to say which way its picture lies
RINGS = 8  # marks laid over each other where the rim of a tip fades


def _share(name, text, default=0.0, high=1.0):
    return Param(name, "float", text, default=default, min=0.0, max=high)


def _signed(name, text, high):
    return Param(name, "float", text, default=0.0, min=-high, max=high)


PARAMS = (
    Param("stamp", "enum", "盖印：笔头沿着线一下一下盖上去；不用就是连续的线", default="不用", choices=TIPS),
    Param("stamp_space", "float", "每隔多远盖一下，线宽的倍数", default=0.5, min=0.05, max=50.0),
    _share("stamp_space_vary", "间隔不一的程度"),
    _share("stamp_scatter", "往线两边散开多远，线宽的倍数", high=50.0),
    Param("stamp_size", "float", "笔头多大，线宽的倍数", default=1.0, min=0.01, max=50.0),
    _share("stamp_size_vary", "笔头大小不一的程度"),
    Param("stamp_stretch", "float", "笔头拉长几倍", default=1.0, min=1.0, max=50.0),
    _share("stamp_stretch_vary", "拉长多少不一的程度"),
    Param("stamp_angle", "float", "笔头转多少", default=0.0, min=-6.3, max=6.3, subtype="ANGLE"),
    Param("stamp_angle_vary", "float", "每一下角度差多少", default=0.0, min=0.0, max=6.3, subtype="ANGLE"),
    Param("stamp_follow", "bool", "笔头跟着线的方向转；关掉就一直朝一个方向", default=True),
    _share("stamp_opacity_vary", "每一下深浅不一的程度"),
    Param("stamp_points", "int", "一簇有几个点", default=8, min=1, max=60),
    _share("stamp_point_size", "一簇里每个点多大，笔头的倍数", 0.25),
    _share("stamp_point_vary", "一簇里的点大小不一的程度", 0.6),
    _share("stamp_gap_x", "一簇里的点横着隔多远，笔头的倍数；横竖都是 0 就乱撒 stamp_points 个"),
    _share("stamp_gap_y", "一簇里的点竖着隔多远，笔头的倍数"),
    _share("stamp_gap_x_vary", "横着的间距不一的程度"),
    _share("stamp_gap_y_vary", "竖着的间距不一的程度"),
    _share("stamp_fade_start", "笔头从哪里开始变淡，0 为中心，1 为边缘", 1.0),
    _share("stamp_fade_end", "笔头到哪里淡完；比 stamp_fade_start 小就是中间淡、边上深", 1.0),
    _share("stamp_groove", "笔头开槽，槽占多宽；0 为不开"),
    Param("stamp_grooves", "int", "笔头被槽分成几条", default=4, min=2, max=24),
    _share("stamp_groove_vary", "槽的宽窄和位置不一的程度"),
    Param("stamp_map", "path", "自己的笔头图，黑底白图；写了就盖这张图，簇点不起作用", default=""),
    _share("stamp_map_amount", "笔头图的强弱；0 为整块", 1.0),
)


def check(v):
    """Says so if the points of a cluster would be too many to draw."""
    across, along = _grid(v)
    if v["stamp"] == "一簇点" and across * along > MOST:
        raise ValueError(f"簇点排得太密，一下有 {across * along} 个点；stamp_gap_x、stamp_gap_y 写大一点")


def _gaps(v):
    """How far apart the points of a cluster are, both ways; one that is not given is as the other."""
    return v["stamp_gap_x"] or v["stamp_gap_y"], v["stamp_gap_y"] or v["stamp_gap_x"]


def _grid(v):
    return tuple(2 * int(0.5 / gap + 1e-6) + 1 if gap > 0 else 0 for gap in _gaps(v))


def _hollow(v):
    return v["stamp_fade_start"] > v["stamp_fade_end"]


def pictured(v):
    """Whether the tip is a picture: marks can be laid over each other for a soft rim, not for a hole."""
    return bool(v["stamp_map"]) or (v["stamp"] == "一个点" and _hollow(v))


def remade(key, make):
    """The picture called `key`, made of what `make` gives: how much ink lies where, rows from the bottom."""
    image = next((i for i in bpy.data.images if i.get(NAME) == key), None)
    if image is None:
        ink = make()
        pixels = np.ones((*ink.shape, 4), np.float32)
        pixels[..., 3] = ink
        image = bpy.data.images.new(NAME, ink.shape[1], ink.shape[0], alpha=True)
        image.pixels.foreach_set(pixels.ravel())
        image.pack()
        image[NAME] = key
    return image


def pixels_of(image):
    wide, high = image.size
    pixels = np.empty(wide * high * 4, np.float32)
    image.pixels.foreach_get(pixels)
    return pixels.reshape(high, wide, 4)


def _tip(v):
    """The ink of a tip in a square as wide as the tip is long."""
    long, source = v["stamp_stretch"], None
    if v["stamp_map"]:
        pixels = pixels_of(bpy.data.images.load(v["stamp_map"], check_existing=True))
        source = pixels[..., 3] * pixels[..., :3].mean(2)  # white is ink
        source = 1.0 - v["stamp_map_amount"] * (1.0 - source)
    size = 256 if source is None else max(source.shape)
    size = min(1024, max(64, math.ceil(size * long)))
    line = (np.arange(size) + 0.5) / size
    x, y = np.meshgrid(line, (line - 0.5) * long + 0.5)  # 0 to 1 over the tip; beyond it there is no ink
    away = 2 * np.hypot(x - 0.5, y - 0.5)
    if source is None:
        ink = np.clip((1.0 - away) * size / long / 2 + 0.5, 0, 1)
    else:
        rows, columns = source.shape
        i, j = (np.clip(t * n - 0.5, 0, n - 1) for t, n in ((y, rows), (x, columns)))
        i0, j0 = i.astype(int), j.astype(int)
        i1, j1 = np.minimum(i0 + 1, rows - 1), np.minimum(j0 + 1, columns - 1)
        s, t = i - i0, j - j0
        low = source[i0, j0] * (1 - t) + source[i0, j1] * t
        ink = low * (1 - s) + (source[i1, j0] * (1 - t) + source[i1, j1] * t) * s
    start, end = v["stamp_fade_start"], v["stamp_fade_end"]
    if start != end:
        ink = ink * np.clip((end - away) / (end - start), 0, 1)
    elif end < 1:
        ink = ink * (away <= end)
    if v["stamp_groove"] > 0:
        count, vary, rng = v["stamp_grooves"], v["stamp_groove_vary"], np.random.default_rng(v["seed"])
        strips = np.zeros_like(ink)
        for k in range(count):
            half = 0.5 * (1 - v["stamp_groove"]) * (1 - 0.9 * vary * rng.random())
            strips[np.abs(y * count - k - 0.5 - vary * (rng.random() - 0.5)) <= half] = 1.0
        ink = ink * strips
    return ink * ((y >= 0) & (y <= 1))


def ink(mat, v):
    """The tip as a picture that turns with the little way every mark goes."""
    shape = ("map", "map_amount", "stretch", "fade_start", "fade_end", "groove", "grooves", "groove_vary")
    key = repr([v["stamp_" + name] for name in shape] + [v["seed"]])
    pen = mat.grease_pencil
    pen.mode, pen.stroke_style, pen.stroke_image = "BOX", "TEXTURE", remade(key, lambda: _tip(v))
    pen.mix_stroke_factor, pen.alignment_mode = 1.0, "PATH"


def lay(g, v, ways, seed):
    """Strokes in the picture as rows of marks, each a stroke of its own."""
    size = g.math("MAXIMUM", g.times(g.each(g.named("px")), v["stamp_space"]), 0.5)
    node = g.node("GeometryNodeCurveToPoints", {0: ways, "Length": size}, None, mode="LENGTH")
    dots, tangent = node.outputs["Points"], node.outputs["Tangent"]
    index, place = g.node("GeometryNodeInputIndex"), g.node("GeometryNodeInputPosition")
    # A loop ends where it began, and there must not be two marks.
    dots = g.drop(dots, g.times(g.more(g.named("smooth"), 0.5), g.more(g.named("along"), 0.9999)))

    def dice(low, high, salt):
        return g.random(low, high, g.add(seed, float(salt)), index)

    def varied(value, much, salt):
        return g.times(value, dice(1.0 - much, 1.0, salt)) if much > 0 else value

    way = g.parts(tangent)
    lean = g.math("ARCTAN2", way[1], way[0]) if v["stamp_follow"] else 0.0
    lean = g.add(lean, v["stamp_angle"], dice(-v["stamp_angle_vary"], v["stamp_angle_vary"], 61))
    dots = g.store(dots, "lean", lean)
    along = g.times(dice(-0.5, 0.5, 62), size, v["stamp_space_vary"])
    across = g.times(dice(-1.0, 1.0, 63), g.named("wide"), v["stamp_scatter"])
    side = g.vec("CROSS_PRODUCT", (0.0, 0.0, 1.0), tangent)
    push = g.vec("ADD", g.vec("SCALE", tangent, along), g.vec("SCALE", side, across))
    dots = g.move(dots, g.vec("ADD", place, push))
    dots = g.store(dots, "wide", varied(g.times(g.named("wide"), v["stamp_size"]), v["stamp_size_vary"], 64))
    dots = g.store(dots, "alpha", varied(g.named("alpha"), v["stamp_opacity_vary"], 65))
    lean = g.named("lean")
    ahead = g.xyz(g.math("COSINE", lean), g.math("SINE", lean))
    if pictured(v):
        dots = g.store(dots, "wide", g.times(g.named("wide"), v["stamp_stretch"]))
        dots = g.store(dots, "mark", index, kind="INT")
        dots, end = _repeat(g, dots, 2)  # one mark: the last point of a stroke is not stamped
        dots = g.move(dots, g.vec("ADD", place, g.vec("SCALE", ahead, g.times(end, STEP))))
        return _strokes(g, dots, end)
    start, stop = v["stamp_fade_start"], v["stamp_fade_end"]
    if v["stamp"] == "一簇点":
        dots, spot = _cluster(g, v, dots, dice, ahead)
        dots = g.store(dots, "spot", spot, kind="FLOAT_VECTOR")
        spot = g.named("spot", "FLOAT_VECTOR")
        if start != stop:
            away = g.times(g.vec("LENGTH", spot), 2.0)
            dots = g.store(dots, "alpha", g.times(g.named("alpha"), g.between(away, stop, start)))
        elif stop < 1:
            dots = g.drop(dots, g.more(g.vec("LENGTH", spot), stop / 2))
        dots = g.move(dots, g.vec("ADD", place, g.vec("SCALE", spot, g.named("wide"))))
        size = g.times(g.named("wide"), v["stamp_point_size"])
        dots = g.store(dots, "wide", varied(size, v["stamp_point_vary"], 68))
    long = g.times(g.named("wide"), g.add(1.0, varied(v["stamp_stretch"] - 1.0, v["stamp_stretch_vary"], 69)))
    dots = g.store(dots, "long", long)
    part = 1.0  # how far out from the middle of the tip this mark reaches
    if v["stamp"] == "一个点" and min(start, stop) < 1:
        dots, part = _rings(g, dots, start, stop)
    if v["stamp_groove"] > 0:
        count, vary = v["stamp_grooves"], v["stamp_groove_vary"]
        dots, which = _repeat(g, dots, count)
        # A hair of the brush stays where it is from mark to mark, so it is thrown for by its number alone.
        stray = g.random(-vary / 2, vary / 2, g.add(seed, 70.0), which) if vary > 0 else 0.0
        off = g.math("SUBTRACT", g.math("DIVIDE", g.add(which, 0.5, stray), float(count)), 0.5)
        dots = g.store(dots, "off", off)
        off = g.named("off")
        beside = g.vec("CROSS_PRODUCT", (0.0, 0.0, 1.0), ahead)
        dots = g.move(dots, g.vec("ADD", place, g.vec("SCALE", beside, g.times(off, g.named("wide")))))
        # The tip is round: the strips at its sides are shorter.
        left = g.math("SUBTRACT", g.times(part, part), g.times(off, off, 4.0))
        dots = g.store(dots, "long", g.times(g.named("long"), g.math("SQRT", g.math("MAXIMUM", left, 0.0))))
        thin = g.random(1.0 - 0.9 * vary, 1.0, g.add(seed, 71.0), which) if vary > 0 else 1.0
        dots = g.store(dots, "wide", g.times(g.named("wide"), thin, (1.0 - v["stamp_groove"]) / count))
        dots = g.drop(dots, g.less(left, 1e-4))
    elif not isinstance(part, float):
        for name in ("long", "wide"):
            dots = g.store(dots, name, g.times(g.named(name), part))
    dots = g.store(dots, "mark", index, kind="INT")
    dots, end = _repeat(g, dots, 2)
    half = g.math("MAXIMUM", g.times(g.math("SUBTRACT", g.named("long"), g.named("wide")), 0.5), 0.01)
    half = g.times(half, g.math("SUBTRACT", g.times(end, 2.0), 1.0))
    dots = g.move(dots, g.vec("ADD", place, g.vec("SCALE", ahead, half)))
    return _strokes(g, dots, end)


def _cluster(g, v, dots, dice, ahead):
    """The points of every mark, and how far from its middle each lies, in widths of the tip."""
    across, along = _grid(v)
    if not across:
        dots, _ = _repeat(g, dots, v["stamp_points"])
        far, turn = g.times(g.math("SQRT", dice(0.0, 1.0, 66)), 0.5), dice(0.0, math.tau, 67)
        return dots, g.xyz(g.times(far, g.math("COSINE", turn)), g.times(far, g.math("SINE", turn)))
    dots, which = _repeat(g, dots, across * along)
    column = g.math("FLOORED_MODULO", which, float(across))
    row = g.math("FLOOR", g.math("DIVIDE", g.add(which, 0.5), float(across)))
    spot = []
    for number, count, gap, salt, key in (
        (column, across, _gaps(v)[0], 66, "stamp_gap_x_vary"),
        (row, along, _gaps(v)[1], 67, "stamp_gap_y_vary"),
    ):
        middle = g.math("SUBTRACT", number, (count - 1) / 2)
        spot.append((g.times(middle, gap), dice(-v[key] * gap / 2, v[key] * gap / 2, salt)))
    round_ = g.vec("LENGTH", g.xyz(spot[0][0], spot[1][0]))
    x, y = (g.add(at, stray) for at, stray in spot)
    beside = g.vec("CROSS_PRODUCT", (0.0, 0.0, 1.0), ahead)
    dots = g.store(
        dots,
        "spot",
        g.vec("ADD", g.vec("SCALE", ahead, x), g.vec("SCALE", beside, y)),
        "POINT",
        "FLOAT_VECTOR",
    )
    return g.drop(dots, g.more(round_, 0.5 + 1e-4)), g.named("spot", "FLOAT_VECTOR")


def _rings(g, dots, start, stop):
    """Marks over each other, ever smaller, that together fade from `start` out to `stop`."""
    count = RINGS if start < stop else 1
    dots, which = _repeat(g, dots, count)
    dots = g.store(dots, "part", g.math("SUBTRACT", stop, g.times(g.add(which, 0.5), (stop - start) / count)))
    if count > 1:  # so much of each that all together are as dark as one was
        one = g.math("DIVIDE", g.named("alpha"), float(count))
        dots = g.store(dots, "alpha", g.math("DIVIDE", one, g.no(g.times(one, which))))
    return dots, g.named("part")


def _strokes(g, dots, end):
    values = {0: dots, "Curve Group ID": g.named("mark", "INT"), "Weight": end}
    return g.node("GeometryNodePointsToCurves", values)


def _repeat(g, dots, count):
    """Every point so many times, and the number of each copy, which is kept: indices change later."""
    node = g.node("GeometryNodeDuplicateElements", {0: dots, "Amount": count}, None, domain="POINT")
    dots = g.store(node.outputs[0], "copy_of", node.outputs[1], kind="INT")
    return dots, g.named("copy_of", "INT")
