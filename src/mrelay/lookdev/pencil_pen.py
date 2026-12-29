# SPDX-License-Identifier: GPL-3.0-only
"""The pen: takes strokes in the picture, splits them at corners, and gives them weight, colour and a hand.

Works in pixels of the picture; only at the very end the strokes go back to where they came from in the world.
"""

from __future__ import annotations

import math

import bpy

from . import pencil_find, toon_nodes
from .pencil_graph import RELATIVE, Eye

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


def _picture(g, ask, file, uv, data):
    """What a picture shows on the surface nearest to the line."""
    image = next((i for i in bpy.data.images if i.filepath == file and i.get("mrelay_data") == data), None)
    if image is None:
        image = bpy.data.images.load(file)
        image["mrelay_data"] = data
        if data:
            image.colorspace_settings.name = "Non-Color"
    where = ask(g.named(uv, "FLOAT_VECTOR"), "FLOAT_VECTOR")
    return g.node("GeometryNodeImageTexture", {"Image": image, "Vector": where})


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
        color = ask(g.named(v["color_map"], "FLOAT_COLOR"), "FLOAT_COLOR")
    if v["color_image"]:
        color = _picture(g, ask, v["color_image"], v["uv"], False)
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


def _copies(g, v, ways):
    """The strokes drawn over each other, and the seed that tells the copies and the redraws apart."""
    copy = 0
    if v["copies"] > 1:
        node = g.node("GeometryNodeDuplicateElements", {0: ways}, None, domain="SPLINE")
        node.inputs["Amount"].default_value = v["copies"]
        ways = g.store(node.outputs[0], "copy", node.outputs[1], "CURVE", "INT")
        copy = g.named("copy", "INT")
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
    if v["shift"]:
        # Outlines know their outer side; other lines go to one side, the same for all of a stroke.
        side = g.vec("CROSS_PRODUCT", tangent, (0.0, 0.0, 1.0))
        leans = g.vec("DOT_PRODUCT", side, g.named("aside", "FLOAT_VECTOR"))
        leans = g.count(leans, g.node("GeometryNodeCurveOfPoint"))[1]
        far = g.either(g.less(leans, 0.0), v["shift"], -v["shift"])
        ways = g.move(ways, g.vec("ADD", place, g.vec("SCALE", g.vec("NORMALIZE", side), far)))
    if v["shift_x"] or v["shift_y"]:
        ways = g.move(ways, g.vec("ADD", place, (v["shift_x"], v["shift_y"], 0.0)))
    if v["wobble"] <= 0 and v["copies"] < 2:
        return ways
    across = g.vec("NORMALIZE", g.vec("CROSS_PRODUCT", tangent, (0.0, 0.0, 1.0)))
    whose = g.math("MULTIPLY_ADD", g.node("GeometryNodeCurveOfPoint"), 7.31, g.times(seed, 0.173))
    swing = g.node(
        "ShaderNodeTexNoise",
        {"Vector": g.xyz(g.math("DIVIDE", run, v["wobble_length"]), whose), "Scale": 1.0, "Detail": 1.0},
    )
    swing = g.times(g.math("SUBTRACT", swing, 0.5), v["wobble"] * 2.0)
    # The two ends of a closed stroke have to meet again.
    ends = g.math("MINIMUM", g.times(g.math("MINIMUM", way, g.no(way)), 10.0), 1.0)
    swing = g.times(swing, g.either(g.named("smooth"), 1.0, ends))
    if v["copies"] > 1:
        swing = g.add(swing, dice(-v["spread"], v["spread"], 31))
    return g.move(ways, g.vec("ADD", place, g.vec("SCALE", across, swing)))


def _far_off(g, v, eye, here):
    """How much of the width and of the opacity is left at this distance."""
    if v["far"] <= v["near"]:
        return 1.0, 1.0
    goal, thing = eye.place, bpy.data.objects.get(v["measure"])
    if thing is not None:  # it may be gone since the set was made: then it is the camera again
        goal = g.node("GeometryNodeObjectInfo", {0: thing}, "Location", transform_space="ORIGINAL")
    away = g.between(g.vec("DISTANCE", here, goal), v["near"], v["far"])
    if v["far_curve"] != 1.0:
        away = g.math("POWER", away, v["far_curve"])
    return g.either(away, 1.0, v["far_width"]), g.either(away, 1.0, v["far_opacity"])


def shape(g, v, ways):
    """Strokes without weight or colour yet: split at corners, ironed, crumbs gone."""
    ways = _iron(g, v, pencil_find.split(g, ways, v["split_angle"], v["start_angle"], v["smooth"] * 4))
    if v["direction"] != "不管":
        wrong = g.times(g.named("spin"), 1.0 if v["direction"] == "顺时针" else -1.0)
        ways = g.node("GeometryNodeReverseCurve", {0: ways, 1: g.more(g.each(wrong), 0.5)})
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
        ways = g.store(ways, "picture", _picture(g, ask, v["width_image"], v["uv"], True))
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
        wide = g.times(wide, g.named("map"))
    if v["width_image"]:
        wide = g.times(wide, g.named("picture"))
    if v["fixed"]:  # as many pixels in a large picture as in a small one
        wide = g.times(wide, RELATIVE / height)
    alpha = g.times(fade, v["opacity"])
    if v["fade"] > 0:
        alpha = g.times(alpha, g.either(v["fade"], 1.0, g.curve(g.named("along"), PRESSURES["两头尖"])))
    ways = g.store(ways, "wide", g.times(wide, v["hidden"]) if hidden else wide)
    ways = g.store(ways, "alpha", alpha)
    ways = _hand(g, v, ways, seed, dice)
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
        ways = pencil_find.cut(
            g, ways, g.more(g.math("FLOORED_MODULO", run, dash + blank), g.times(long, dash))
        )
    ways = g.drop(ways, g.less(g.each(g.named("px")), 1e-4), "CURVE")
    ways = g.move(ways, here)  # back into the world
    radius = g.times(g.named("wide"), 0.5, eye.pixel(eye.depth()))
    ways = g.node("GeometryNodeSetCurveRadius", {0: ways, "Radius": radius})
    drawn = g.node("GeometryNodeCurvesToGreasePencil", {0: ways, "Instances as Layers": False})
    drawn = g.node(
        "GeometryNodeSetGreasePencilColor",
        {0: drawn, "Color": g.named("ink", "FLOAT_COLOR"), "Opacity": g.named("alpha")},
        mode="STROKE",
    )
    return g.node("GeometryNodeSetMaterial", {0: drawn, "Material": ink})
