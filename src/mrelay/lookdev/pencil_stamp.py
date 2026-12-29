# SPDX-License-Identifier: GPL-3.0-only
"""A pen that stamps: its tip is set down again and again along the stroke, as in a paint program.

Every mark is a short stroke of its own, so it can be long, slanted, split by grooves or thrown about, stays
sharp at any size and goes into an SVG like any other line. After the public manual of Pencil+ 4 Line (Brush
Detail); code our own.
"""

from __future__ import annotations

import math

import bpy

from ..core.ops import Param

TIPS = ("不用", "一个点", "一簇点")
NAME = "MRelay · 笔头图"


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
    _share("stamp_groove", "笔头开槽，槽占多宽；0 为不开"),
    Param("stamp_grooves", "int", "笔头被槽分成几条", default=4, min=2, max=24),
    Param(
        "stamp_map", "path", "自己的笔头图，黑底白图；写了就盖这张图，拉长、簇点、开槽不起作用", default=""
    ),
)


def ink(mat, file):
    """The picture as what is stamped: white is ink."""
    source = bpy.data.images.load(file, check_existing=True)
    name = f"{NAME} · {source.name}"
    image = bpy.data.images.get(name)
    if image is None:
        import numpy as np

        wide, high = source.size
        pixels = np.empty(wide * high * 4, np.float32)
        source.pixels.foreach_get(pixels)
        pixels = pixels.reshape(-1, 4)
        pixels[:, 3] *= pixels[:, :3].mean(1)
        pixels[:, :3] = 1.0
        image = bpy.data.images.new(name, wide, high, alpha=True)
        image.pixels.foreach_set(pixels.ravel())
        image.pack()
    pen = mat.grease_pencil
    pen.mode, pen.stroke_style, pen.stroke_image = "BOX", "TEXTURE", image
    pen.mix_stroke_factor, pen.alignment_mode = 1.0, "FIXED"


def lay(g, v, ways, seed):
    """Strokes in the picture as rows of marks, each a stroke of its own."""
    size = g.math("MAXIMUM", g.times(g.each(g.named("px")), v["stamp_space"]), 0.5)
    node = g.node("GeometryNodeCurveToPoints", {0: ways, "Length": size}, None, mode="LENGTH")
    dots, tangent = node.outputs["Points"], node.outputs["Tangent"]
    index, place = g.node("GeometryNodeInputIndex"), g.node("GeometryNodeInputPosition")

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
    if v["stamp_map"]:
        # Clockwise there, and no further than a quarter either way: beyond, the picture is upside down.
        turn = g.math("FLOORED_MODULO", g.add(g.times(g.named("lean"), -1.0), math.pi / 2), math.pi)
        dots = g.store(dots, "rotation", g.math("SUBTRACT", turn, math.pi / 2))
        dots = g.store(dots, "mark", index, kind="INT")
        dots, end = _repeat(g, dots, 2)  # one mark: the last point of a stroke is not stamped
        dots = g.move(dots, g.vec("ADD", place, g.xyz(g.times(end, 0.02))))  # on one spot they have no way
        return _strokes(g, dots, end)
    if v["stamp"] == "一簇点":
        dots, _ = _repeat(g, dots, v["stamp_points"])
        far = g.times(g.math("SQRT", dice(0.0, 1.0, 66)), g.named("wide"), 0.5)
        turn = dice(0.0, math.tau, 67)
        spot = g.xyz(g.times(far, g.math("COSINE", turn)), g.times(far, g.math("SINE", turn)))
        dots = g.move(dots, g.vec("ADD", place, spot))
        dots = g.store(dots, "wide", varied(g.times(g.named("wide"), v["stamp_point_size"]), 0.6, 68))
    long = g.times(g.named("wide"), g.add(1.0, varied(v["stamp_stretch"] - 1.0, v["stamp_stretch_vary"], 69)))
    dots = g.store(dots, "long", long)
    lean = g.named("lean")
    ahead = g.xyz(g.math("COSINE", lean), g.math("SINE", lean))
    if v["stamp_groove"] > 0:
        count = v["stamp_grooves"]
        dots, which = _repeat(g, dots, count)
        off = g.math("SUBTRACT", g.math("DIVIDE", g.add(which, 0.5), float(count)), 0.5)
        beside = g.vec("CROSS_PRODUCT", (0.0, 0.0, 1.0), ahead)
        dots = g.move(dots, g.vec("ADD", place, g.vec("SCALE", beside, g.times(off, g.named("wide")))))
        # The tip is round: the strips at its sides are shorter.
        chord = g.math("SQRT", g.no(g.times(off, off, 4.0)))
        dots = g.store(dots, "long", g.times(g.named("long"), chord))
        dots = g.store(dots, "wide", g.times(g.named("wide"), (1.0 - v["stamp_groove"]) / count))
    dots = g.store(dots, "mark", index, kind="INT")
    dots, end = _repeat(g, dots, 2)
    half = g.math("MAXIMUM", g.times(g.math("SUBTRACT", g.named("long"), g.named("wide")), 0.5), 0.01)
    half = g.times(half, g.math("SUBTRACT", g.times(end, 2.0), 1.0))
    dots = g.move(dots, g.vec("ADD", place, g.vec("SCALE", ahead, half)))
    return _strokes(g, dots, end)


def _strokes(g, dots, end):
    values = {0: dots, "Curve Group ID": g.named("mark", "INT"), "Weight": end}
    return g.node("GeometryNodePointsToCurves", values)


def _repeat(g, dots, count):
    """Every point so many times, and the number of each copy, which is kept: indices change later."""
    node = g.node("GeometryNodeDuplicateElements", {0: dots, "Amount": count}, None, domain="POINT")
    dots = g.store(node.outputs[0], "copy_of", node.outputs[1], kind="INT")
    return dots, g.named("copy_of", "INT")
