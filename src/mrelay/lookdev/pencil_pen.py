# SPDX-License-Identifier: GPL-3.0-only
"""The pen: takes strokes in the picture, splits them at corners, and gives them weight, colour and a hand.

Works in pixels of the picture; only at the very end the strokes go back to where they came from in the world.
"""

from __future__ import annotations

import math

import bpy

from . import pencil_find, pencil_more, pencil_stamp, toon_nodes
from .pencil_graph import RELATIVE, Eye

SOFT = 0.12  # of Blender's softness; beyond that only a hair is left of a stroke
# How hard the pen is pressed from one end of a stroke to the other.
PRESSURES = {
    "平": ((0.0, 1.0), (1.0, 1.0)),
    "两头尖": ((0.0, 0.0), (0.12, 0.62), (0.35, 1.0), (0.65, 1.0), (0.88, 0.62), (1.0, 0.0)),
    "收笔": ((0.0, 1.0), (0.3, 0.95), (0.7, 0.55), (1.0, 0.0)),
    "起笔": ((0.0, 0.0), (0.3, 0.55), (0.7, 0.95), (1.0, 1.0)),
    "波浪": ((0.0, 0.3), (0.2, 1.0), (0.4, 0.45), (0.6, 1.0), (0.8, 0.45), (1.0, 0.3)),
}


def curve_of(text):
    """`0=0.2, 0.5=1, 1=0` as points of a curve, from one end of a stroke to the other."""
    try:
        parts = [p.split("=") for p in text.replace("，", ",").split(",") if p.strip()]
        points = tuple((float(at), float(value)) for at, value in parts)
    except ValueError:
        points = ((-1.0, 0.0),)
    places = [at for at, _ in points]
    if points and (
        len(points) < 2 or places != sorted(set(places)) or not all(0 <= x <= 1 for p in points for x in p)
    ):
        raise ValueError(f"笔压曲线要写成 0=0.2,0.5=1,1=0：位置从小到大，都在 0 到 1 之间；看不懂：{text}")
    return points


def _iron(g, v, ways):
    """Presses the zigzag of the mesh out of the strokes; ends and slight bends stay where they are."""
    if not v["smooth"]:
        return ways
    tip = g.node("GeometryNodeCurveEndpointSelection", {0: 1, 1: 1})
    still = g.times(g.no(tip), g.no(g.named("smooth")))
    if v["split_angle"] > 0:
        still = g.times(still, g.no(g.between(g.named("turn"), 0.25, 0.5)))
    flat = g.blur(g.node("GeometryNodeInputPosition"), v["smooth"] * 4, still, "FLOAT_VECTOR")
    return g.move(ways, flat)


def _surface(g, eye, mesh):
    """Asks the surface nearest to a stroke for a value."""
    here = eye.world(g.node("GeometryNodeInputPosition"), eye.depth())

    def ask(value, kind="FLOAT"):
        return g.typed(
            "GeometryNodeSampleNearestSurface",
            {"Mesh": mesh, "Value": value, "Sample Position": here},
            data_type=kind,
        )

    return ask, here


def _picture(g, ask, v, file, data):
    """What a picture shows on the surface nearest to the line."""
    image = next((i for i in bpy.data.images if i.filepath == file and i.get("mrelay_data") == data), None)
    if image is None:
        image = bpy.data.images.load(file)
        image["mrelay_data"] = data
        if data:
            image.colorspace_settings.name = "Non-Color"
    if v["uv"] == pencil_more.SCREEN:  # square, as high as the picture, whatever its shape
        flat = g.vec("SCALE", g.node("GeometryNodeInputPosition"), 1.0 / RELATIVE)
        where = g.vec("ADD", flat, (0.5, 0.5, 0.0))
    else:
        where = ask(g.named(v["uv"], "FLOAT_VECTOR"), "FLOAT_VECTOR")
    where = g.vec("MULTIPLY", where, (v["tile_x"], v["tile_y"], 1.0))
    where = g.vec("ADD", where, (v["tile_move_x"], v["tile_move_y"], 0.0))
    how = {
        "extension": pencil_more.WRAPS[v["tile_wrap"]],
        "interpolation": pencil_more.FILTERS[v["tile_filter"]],
    }
    return g.node("GeometryNodeImageTexture", {"Image": image, "Vector": where}, **how)


def _of_materials(g, eye, ways, mesh, only, without):
    """A line between two materials belongs to the set that names one of them."""
    _, here = _surface(g, eye, mesh)
    named = pencil_find._is_one_of(g, only or without)
    mine, _ = g.part(mesh, named, "FACE")

    def off(target):
        node = g.node(
            "GeometryNodeProximity", {0: target, "Sample Position": here}, None, target_element="FACES"
        )
        return node.outputs["Distance"], node.outputs["Is Valid"]

    (near, found), (nearest, _) = off(mine), off(mesh)
    near = g.times(g.less(near, g.add(nearest, eye.pixel(eye.depth()))), found)
    return pencil_find.cut(g, ways, g.no(near) if only else near)


def _color(g, v, ask, tints):
    base = toon_nodes.scene_color(v["rgb"])
    color = g.node("FunctionNodeInputColor", None, None)
    color.value = base
    color = color.outputs[0]
    if v["tint"] > 0 and tints:
        near = color
        for mat, shade in tints.items():
            near = g.either(g.node("GeometryNodeMaterialSelection", {0: mat}), near, shade, "RGBA")
        color = g.either(v["tint"], color, ask(near, "FLOAT_COLOR"), "RGBA")
    if v["color_map"]:
        found = ask(g.named(v["color_map"], "FLOAT_COLOR"), "FLOAT_COLOR")
        color = g.either(v["color_map_amount"], color, found, "RGBA")
    if v["color_image"]:
        color = g.either(v["color_map_amount"], color, _picture(g, ask, v, v["color_image"], False), "RGBA")
    if v["color_vary"] > 0:
        who = g.node("GeometryNodeCurveOfPoint")
        gain = g.random(1.0 - 0.8 * v["color_vary"], 1.0 + 1.2 * v["color_vary"], v["seed"] + 21, who)
        hue = g.random(-0.1 * v["color_vary"], 0.1 * v["color_vary"], v["seed"] + 22, who)
        parts = g.node("FunctionNodeSeparateColor", {0: color}, None, mode="HSV").outputs
        turned = g.math("FRACT", g.add(parts[0], hue, 1.0))
        color = g.node(
            "FunctionNodeCombineColor", {0: turned, 1: parts[1], 2: g.times(parts[2], gain)}, mode="HSV"
        )
    return color


def _many(v):
    return v["copies"] + v["copies_more"] > 1


def _copies(g, v, ways):
    """The strokes drawn over each other, and the seed that tells the copies and the redraws apart."""
    copy = 0
    if _many(v):
        many = float(v["copies"])
        if v["copies_more"] > 0:
            many = g.math("FLOOR", g.random(many, many + v["copies_more"] + 0.999, v["seed"] + 78))
        ways = g.store(ways, "many", many, "CURVE")
        node = g.node("GeometryNodeDuplicateElements", {0: ways}, None, domain="SPLINE")
        g.put(node.inputs["Amount"], g.named("many"))
        ways = g.store(node.outputs[0], "copy", node.outputs[1], "CURVE", "INT")
        copy = g.named("copy", "INT")
        if v["copies_vary"] > 0:  # the first is always there
            left = g.random(0.0, 1.0, v["seed"] + 71)
            ways = g.drop(ways, g.times(g.less(left, v["copies_vary"]), g.more(copy, 0.5)), "CURVE")
    seed = g.math("MULTIPLY_ADD", copy, 977.0, float(v["seed"]))
    if v["redraw"] > 0:  # as if every few frames were drawn by hand again
        frame = g.node("GeometryNodeInputSceneTime", out="Frame")
        turn = g.math("FLOOR", g.math("DIVIDE", frame, float(v["redraw"])))
        seed = g.math("MULTIPLY_ADD", turn, 131.0, seed)
    return ways, seed


def _hand(g, v, ways, seed, dice):
    """Ends that run on, a slow swing across the stroke, and copies of a stroke laid beside each other."""
    place, tangent = g.node("GeometryNodeInputPosition"), g.node("GeometryNodeInputTangent")
    way, run = (g.node("GeometryNodeSplineParameter", None, k) for k in (0, 1))
    if v["extend"] > 0:
        tip = g.times(g.node("GeometryNodeCurveEndpointSelection", {0: 1, 1: 1}), g.no(g.named("smooth")))
        out = g.math("SUBTRACT", g.times(g.more(way, 0.5), 2.0), 1.0)
        far = g.times(tip, out, v["extend"], dice(1.0 - v["extend_vary"], 1.0, 5))
        ways = g.move(ways, g.vec("ADD", place, g.vec("SCALE", tangent, far)))
    if v["shift"] or v["shift_vary"] > 0:
        # Outlines know their outer side; other lines go to one side, the same for all of a stroke.
        side = g.vec("CROSS_PRODUCT", tangent, (0.0, 0.0, 1.0))
        leans = g.vec("DOT_PRODUCT", side, g.named("aside", "FLOAT_VECTOR"))
        leans = g.count(leans, g.node("GeometryNodeCurveOfPoint"))[1]
        far = g.either(g.less(leans, 0.0), 1.0, -1.0)
        far = g.times(far, g.add(v["shift"], dice(-v["shift_vary"], v["shift_vary"], 72)))
        ways = g.move(ways, g.vec("ADD", place, g.vec("SCALE", g.vec("NORMALIZE", side), far)))
    if v["shift_x"] or v["shift_y"]:
        ways = g.move(ways, g.vec("ADD", place, (v["shift_x"], v["shift_y"], 0.0)))
    if v["shift_x_vary"] > 0 or v["shift_y_vary"] > 0:
        far = [dice(-v[key], v[key], salt) for key, salt in (("shift_x_vary", 73), ("shift_y_vary", 74))]
        ways = g.move(ways, g.vec("ADD", place, g.xyz(*far)))
    if v["wobble"] <= 0 and not _many(v) and not v["wobble_map"]:
        return ways
    across = g.vec("NORMALIZE", g.vec("CROSS_PRODUCT", tangent, (0.0, 0.0, 1.0)))
    whose = g.math("MULTIPLY_ADD", g.node("GeometryNodeCurveOfPoint"), 7.31, g.times(seed, 0.173))
    long = g.times(
        v["wobble_length"], dice(1.0 - 0.8 * v["wobble_length_vary"], 1.0 + v["wobble_length_vary"], 75)
    )
    turns = g.add(g.math("DIVIDE", run, long), v["wobble_phase"])
    if v["wobble_phase_vary"] < 1:  # all strokes swing alike, and each begins somewhere else in the swing
        same = g.math("MULTIPLY_ADD", g.named("copy", "INT"), -977.0, seed) if _many(v) else seed
        whose = g.times(same, 0.173)
        turns = g.add(turns, dice(0.0, 8.0 * v["wobble_phase_vary"], 77))
    swing = g.node(
        "ShaderNodeTexNoise",
        {"Vector": g.xyz(turns, whose), "Scale": 1.0, "Detail": 1.0},
    )
    swing = g.times(g.math("SUBTRACT", swing, 0.5), v["wobble"] * 2.0, dice(1.0 - v["wobble_vary"], 1.0, 76))
    # The two ends of a closed stroke have to meet again.
    ends = g.math("MINIMUM", g.times(g.math("MINIMUM", way, g.no(way)), 10.0), 1.0)
    swing = g.times(swing, g.either(g.named("smooth"), 1.0, ends))
    if _many(v):
        if v["copies_even"]:  # the teeth of a comb; a single one is in the middle
            last = g.math("SUBTRACT", g.named("many"), 1.0)
            tooth = g.math("DIVIDE", g.named("copy", "INT"), g.math("MAXIMUM", last, 1.0))
            tooth = g.either(g.more(last, 0.5), 0.5, tooth)
            swing = g.add(swing, g.times(g.math("SUBTRACT", tooth, 0.5), 2.0 * v["spread"]))
        else:
            swing = g.add(swing, dice(-v["spread"], v["spread"], 31))
    if v["wobble_map"]:
        pushed = g.math("SUBTRACT", g.named("pushed"), 0.5)
        swing = g.add(swing, g.times(pushed, 2.0 * v["wobble_map_amount"]))
    return g.move(ways, g.vec("ADD", place, g.vec("SCALE", across, swing)))


def _grown(g, v, ways, index):
    """As much of every stroke as has been drawn by this frame."""
    frame = g.node("GeometryNodeInputSceneTime", out="Frame")
    now = g.between(frame, float(v["grow_start"]), float(v["grow_end"]))
    count = g.node("GeometryNodeAttributeDomainSize", {0: ways}, "Spline Count", component="CURVE")
    # A stroke takes 1 of the time when all go at once, and its share when they go one by one.
    long = g.either(v["grow_apart"], 1.0, g.math("DIVIDE", 1.0, count))
    late = g.times(
        g.math("DIVIDE", index, g.math("MAXIMUM", g.math("SUBTRACT", count, 1.0), 1.0)), g.no(long)
    )
    done = g.math("DIVIDE", g.math("SUBTRACT", now, late), long)
    done = g.either(
        g.more(now, 0.9999), g.add(done, -1e-6), 2.0
    )  # rounding must not leave the last point out
    ways = g.store(ways, "done", done)
    done = g.named("done")
    # A loop is open until its end is there.
    ways = g.store(ways, "smooth", g.times(g.named("smooth"), g.more(done, 0.9999)))
    return pencil_find.cut(g, ways, g.more(g.named("along"), done))


def _far_off(g, v, eye, here):
    """How much of the width and of the opacity is left at this distance."""

    def left(near, far, measure, points, least):
        if far <= near or least >= 1.0:
            return 1.0
        goal, thing = eye.place, bpy.data.objects.get(measure)
        if thing is not None:  # it may be gone since the set was made: then it is the camera again
            goal = g.node("GeometryNodeObjectInfo", {0: thing}, "Location", transform_space="ORIGINAL")
        away = g.between(g.vec("DISTANCE", here, goal), near, far)
        if curve_of(points):
            return g.either(g.curve(away, curve_of(points)), least, 1.0)
        if v["far_curve"] != 1.0:
            away = g.math("POWER", away, v["far_curve"])
        return g.either(away, 1.0, least)

    span = (v["alpha_near"], v["alpha_far"]) if v["alpha_far"] > 0 else (v["near"], v["far"])
    return (
        left(v["near"], v["far"], v["measure"], v["far_points"], v["far_width"]),
        left(*span, v["alpha_measure"] or v["measure"], v["alpha_points"], v["far_opacity"]),
    )


def shape(g, v, ways):
    """Strokes without weight or colour yet: split at corners, ironed, crumbs gone."""
    ways = _iron(g, v, pencil_find.split(g, ways, v["split_angle"], v["start_angle"], v["smooth"] * 4))
    if v["direction"] != "不管":
        wrong = g.times(g.named("spin"), 1.0 if v["direction"] == "顺时针" else -1.0)
        ways = g.node("GeometryNodeReverseCurve", {0: ways, 1: g.more(g.each(wrong), 0.5)})
    if v["start_open"]:
        aim = (math.cos(v["start_angle"]), math.sin(v["start_angle"]), 0.0)
        out = g.vec("DOT_PRODUCT", g.node("GeometryNodeInputPosition"), aim)
        way = g.node("GeometryNodeSplineParameter")
        ends = g.count(
            g.times(out, g.math("SUBTRACT", g.more(way, 0.9999), g.less(way, 1e-4))),
            g.node("GeometryNodeCurveOfPoint"),
        )[1]
        loose = g.no(g.named("smooth"))
        if v["direction"] != "不管":  # parts of a loop go the way of the loop
            loose = g.times(loose, g.less(g.math("ABSOLUTE", g.named("spin")), 0.5))
        ways = g.node("GeometryNodeReverseCurve", {0: ways, 1: g.more(g.each(g.times(loose, ends)), 1e-6)})
    if v["shortest"] > 0:
        ways = g.drop(ways, g.less(g.node("GeometryNodeSplineLength"), v["shortest"]), "CURVE")
    return ways


def draw(g, v, camera, ways, mesh, ink, mats, tints, hidden, height):
    """Shaped strokes, as wide as their `px` says, as grease pencil in this pen's ink."""
    eye, only, without = Eye(g, camera), mats["only"], mats["without"]
    if only or without:
        ways = _of_materials(g, eye, ways, mesh, only, without)
    ask, here = _surface(g, eye, mesh)
    ways = g.store(ways, "along", g.node("GeometryNodeSplineParameter"))
    ways = g.store(ways, "ink", _color(g, v, ask, tints), "POINT", "FLOAT_COLOR")
    if v["width_map"]:
        ways = g.store(ways, "map", ask(g.named(v["width_map"])))
    if v["width_image"]:
        ways = g.store(ways, "picture", _picture(g, ask, v, v["width_image"], True))
    if v["wobble_map"]:
        ways = g.store(ways, "pushed", _picture(g, ask, v, v["wobble_map"], True))
    thin, fade = _far_off(g, v, eye, here)
    ways, seed = _copies(g, v, ways)
    index = g.node("GeometryNodeCurveOfPoint")

    def dice(low, high, salt):
        return g.random(low, high, g.add(seed, float(salt)), index)

    points = curve_of(v["pressure_curve"]) or PRESSURES[v["pressure"]]
    press = g.either(v["taper"], 1.0, g.curve(g.named("along"), points))
    if v["flat"] > 0:  # a broad nib: thin where it goes along its own edge
        way = g.parts(g.vec("NORMALIZE", g.node("GeometryNodeInputTangent")))
        edge = (math.cos(v["flat_angle"]), math.sin(v["flat_angle"]))
        broad = g.math("SUBTRACT", g.times(way[0], edge[1]), g.times(way[1], edge[0]))
        press = g.times(press, g.either(v["flat"], 1.0, g.math("ABSOLUTE", broad)))
    wide = g.times(g.named("px"), press, thin, dice(1.0 - 0.7 * v["uneven"], 1.0, 9))
    if v["width_map"]:
        wide = g.times(wide, g.either(v["width_map_amount"], 1.0, g.named("map")))
    if v["width_image"]:
        wide = g.times(wide, g.either(v["width_map_amount"], 1.0, g.named("picture")))
    if v["fixed"]:  # as many pixels in a large picture as in a small one
        wide = g.times(wide, RELATIVE / height)
    alpha = g.times(fade, v["opacity"])
    if curve_of(v["fade_curve"]):
        alpha = g.times(alpha, g.curve(g.named("along"), curve_of(v["fade_curve"])))
    if v["fade"] > 0:
        alpha = g.times(alpha, g.either(v["fade"], 1.0, g.curve(g.named("along"), PRESSURES["两头尖"])))
    ways = g.store(ways, "wide", g.times(wide, v["hidden"]) if hidden else wide)
    ways = g.store(ways, "alpha", alpha)
    ways = _hand(g, v, ways, seed, dice)
    if v["grow_end"] > v["grow_start"]:
        ways = _grown(g, v, ways, index)
    dash, blank = (v["hidden_dash"], v["hidden_dash"] * 0.7) if hidden else (v["dash"], v["dash_gap"])
    if dash > 0 and blank > 0:
        run = g.add(g.node("GeometryNodeSplineParameter", None, 1), 0.0 if hidden else v["dash_start"])
        if v["dash_vary"] > 0:  # no two strokes begin alike, and every dash is as long as it likes
            run = g.add(run, g.times(dice(0.0, 1.0, 41), v["dash_vary"] * (dash + blank)))
        each = g.math("FLOOR", g.math("DIVIDE", run, dash + blank))
        long = g.random(
            1.0 - v["dash_vary"],
            1.0 + v["dash_vary"] * blank / dash,
            g.add(seed, 43.0),
            g.add(each, g.times(index, 1013.0)),
        )
        here_in = g.math("FLOORED_MODULO", run, dash + blank)
        if v["dash_gap_vary"] > 0:  # a dash begins later or sooner in its own stretch
            late = g.random(0.0, v["dash_gap_vary"], g.add(seed, 44.0), g.add(each, g.times(index, 1013.0)))
            here_in = g.math("SUBTRACT", here_in, g.times(late, blank))
        out = g.math("MAXIMUM", g.more(here_in, g.times(long, dash)), g.less(here_in, 0.0))
        ways = pencil_find.cut(g, ways, out)
    ways = g.drop(ways, g.less(g.each(g.named("px")), 1e-4), "CURVE")
    if v["color_range"]:
        ways = g.store(
            ways,
            "ink",
            pencil_more.spread_color(g, v, g.named("ink", "FLOAT_COLOR"), dice),
            "POINT",
            "FLOAT_COLOR",
        )
    if v["stamp"] != "不用":
        ways = pencil_stamp.lay(g, v, ways, seed)
    if v["soft"] > 0 and dash <= 0 and v["stamp"] == "不用":  # or a soft end would lie on the soft beginning
        whole = {0: ways, 1: g.more(g.each(g.named("smooth")), 0.5), 2: True}
        ways = g.node("GeometryNodeSetSplineCyclic", whole)
    ways = g.move(ways, here)  # back into the world
    # A soft stroke loses most of its body: measured, it takes this much more width to hold as much ink.
    body = 1.0 + 2.3 * v["soft"]
    radius = g.times(g.named("wide"), 0.5 * body, eye.pixel(eye.depth()))
    ways = g.node("GeometryNodeSetCurveRadius", {0: ways, "Radius": radius})
    drawn = g.node("GeometryNodeCurvesToGreasePencil", {0: ways, "Instances as Layers": False})
    drawn = g.node(
        "GeometryNodeSetGreasePencilColor",
        {0: drawn, "Color": g.named("ink", "FLOAT_COLOR"), "Opacity": g.named("alpha")},
        mode="STROKE",
    )
    if v["soft"] > 0:
        drawn = g.node("GeometryNodeSetGreasePencilSoftness", {0: drawn, "Softness": SOFT * v["soft"]})
    return g.node("GeometryNodeSetMaterial", {0: drawn, "Material": ink})
