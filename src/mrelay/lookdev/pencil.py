# SPDX-License-Identifier: GPL-3.0-only
"""Line sets the way PSOFT Pencil+ 4 Line works with them, on what Blender itself ships.

Line Art finds the edges and what hides them; a Geometry Nodes group holds the pen: widths in pixels per kind
of edge, pressure along the stroke, thinning with distance, loose copies, dashes and colours taken from the
surface. The kinds of edges and the settings follow the public Pencil+ 4 manual (docs.psoft.co.jp); none of
its code is used. docs/线条对照.md says which of its features are here.
"""

from __future__ import annotations

import json
import math
import re

import bpy

from . import pencil_brush, toon_nodes

OWN = "mrelay_pencil"  # marks the objects and holds the settings of the set
NAME = "MRelay · 笔"
# Setting, layer, the Line Art switch that finds it, inside of the silhouette or not, further settings.
KINDS = (
    ("outline", "外轮廓", "use_contour", False, {}),
    ("inner", "内轮廓", "use_contour", True, {}),
    ("intersection", "相交", "use_intersection", None, {}),
    ("hard", "硬边", "use_crease", None, {"use_crease_on_sharp": True, "use_crease_on_smooth": False}),
    ("fold", "折角", "use_crease", None, {"use_crease_on_sharp": True, "use_crease_on_smooth": True}),
    ("material", "材质分界", "use_material", None, {}),
    ("marked", "选定边", "use_edge_mark", None, {}),
)
SWITCHES = ("use_contour", "use_loose", "use_crease", "use_material", "use_edge_mark", "use_intersection")
SWITCHES += ("use_light_contour", "use_shadow")
# How hard the pen is pressed from one end of a stroke to the other.
PRESSURES = {
    "平": ((0.0, 1.0), (1.0, 1.0)),
    "两头尖": ((0.0, 0.0), (0.12, 0.62), (0.35, 1.0), (0.65, 1.0), (0.88, 0.62), (1.0, 0.0)),
    "收笔": ((0.0, 1.0), (0.3, 0.95), (0.7, 0.55), (1.0, 0.0)),
    "起笔": ((0.0, 0.0), (0.3, 0.55), (0.7, 0.95), (1.0, 1.0)),
    "波浪": ((0.0, 0.3), (0.2, 1.0), (0.4, 0.45), (0.6, 1.0), (0.8, 0.45), (1.0, 0.3)),
}
RELATIVE = 480.0  # widths are pixels of a picture this high, as with Relative in Pencil+
HARD = 0.35  # flat faces that turn less than this stand for a round surface
FINE = 1.0  # pixels between two points of a stroke
ARM = 5  # points on either side that say which way a stroke runs


class _Graph:
    """Short hands for building a node group."""

    def __init__(self, name):
        self.tree = bpy.data.node_groups.new(name, "GeometryNodeTree")

    def node(self, kind, values=None, out=0, **props):
        node = self.tree.nodes.new(kind)
        for name, value in props.items():
            setattr(node, name, value)
        for key, value in (values or {}).items():
            self.put(node.inputs[key], value)
        return node if out is None else node.outputs[out]

    def put(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def math(self, how, *values):
        return self.node("ShaderNodeMath", dict(enumerate(values)), operation=how)

    def vec(self, how, a, b=None):
        node = self.node("ShaderNodeVectorMath", {0: a}, None, operation=how)
        if b is not None:
            self.put(node.inputs["Scale" if how == "SCALE" else 1], b)
        return node.outputs["Value" if how in ("LENGTH", "DISTANCE", "DOT_PRODUCT") else 0]

    def either(self, test, no, yes, kind="FLOAT"):
        node = self.node("ShaderNodeMix", {0: test}, None, data_type=kind, clamp_factor=True)
        first = [s for s in node.inputs if s.enabled and s.name in ("A", "B")]
        self.put(first[0], no)
        self.put(first[1], yes)
        return next(s for s in node.outputs if s.enabled)

    def between(self, value, low, high):
        """0 at low, 1 at high, straight in between."""
        return self.node("ShaderNodeMapRange", {0: value, 1: low, 2: high}, clamp=True)

    def each(self, value, domain="CURVE", kind="FLOAT"):
        return self.node("GeometryNodeFieldOnDomain", {0: value}, domain=domain, data_type=kind)

    def random(self, low, high, seed, who=None):
        node = self.node("FunctionNodeRandomValue", None, None, data_type="FLOAT")
        sockets = {s.name: s for s in node.inputs if s.enabled}
        self.put(sockets["Min"], low)
        self.put(sockets["Max"], high)
        self.put(sockets["Seed"], seed)
        if who is not None:
            self.put(sockets["ID"], who)
        return next(s for s in node.outputs if s.enabled)

    def store(self, geometry, name, value, domain, kind="FLOAT"):
        node = self.node(
            "GeometryNodeStoreNamedAttribute", {0: geometry}, None, domain=domain, data_type=kind
        )
        node.inputs["Name"].default_value = name
        self.put(next(s for s in node.inputs if s.name == "Value" and s.enabled), value)
        return node.outputs[0]

    def named(self, name, kind="FLOAT"):
        return self.node("GeometryNodeInputNamedAttribute", {"Name": name}, data_type=kind)


def _camera(g, camera):
    """What a point needs to know of the camera: its depth, a pixel there, and the picture's right and up."""
    place = g.node("GeometryNodeObjectInfo", {0: camera}, None, transform_space="ORIGINAL")
    matrix = place.outputs["Transform"]
    inverse = g.node("FunctionNodeInvertMatrix", {0: matrix})
    lens = g.node("GeometryNodeCameraInfo", {0: camera}, None)
    high = g.node("FunctionNodeSeparateMatrix", {0: lens.outputs["Projection Matrix"]}, "Column 2 Row 2")
    seen = g.node("FunctionNodeTransformPoint", {0: g.node("GeometryNodeInputPosition"), 1: inverse})
    depth = g.math("MULTIPLY", g.node("ShaderNodeSeparateXYZ", {0: seen}, 2), -1.0)
    reach = g.either(lens.outputs["Is Orthographic"], depth, 1.0)
    pixel = g.math("DIVIDE", g.math("MULTIPLY", reach, 2.0), g.math("MULTIPLY", high, RELATIVE))

    def axis(v):
        return g.node("FunctionNodeTransformDirection", {0: v, 1: matrix})

    return {
        "seen": seen,
        "place": place.outputs["Location"],
        "pixel": g.math("MAXIMUM", pixel, 1e-7),
        "right": axis((1.0, 0.0, 0.0)),
        "up": axis((0.0, 1.0, 0.0)),
        "back": axis((0.0, 0.0, 1.0)),
    }


def _pressure(g, value, points):
    node = g.node("ShaderNodeFloatCurve", {"Value": value}, None)
    curve = node.mapping.curves[0]
    curve.points[0].location, curve.points[-1].location = points[0], points[-1]
    for at in points[1:-1]:
        curve.points.new(*at)
    node.mapping.update()
    return node.outputs[0]


def _along(g, cam, angle):
    """How far along its stroke a point is, 0 to 1. A closed one starts where the picture's angle says."""
    place = g.node("GeometryNodeInputPosition")
    way = g.node("GeometryNodeSplineParameter", None, None)
    curve = g.node("GeometryNodeCurveOfPoint")
    ends = g.node("GeometryNodeFieldMinAndMax", {0: way.outputs["Index"], "Group ID": curve}, None)
    last = g.math("COMPARE", way.outputs["Index"], ends.outputs["Max"], 0.5)
    first = g.math("COMPARE", way.outputs["Index"], 0.0, 0.5)

    def total(value):
        # Accumulate Field holds one set of sockets per type; only the enabled ones count.
        node = g.node("GeometryNodeAccumulateField", None, None, data_type="FLOAT_VECTOR")
        sockets = [s for s in node.inputs if s.enabled]
        g.put(sockets[0], value)
        g.put(sockets[1], curve)
        return [s for s in node.outputs if s.enabled][2]

    gap = g.vec("SUBTRACT", total(g.vec("SCALE", place, first)), total(g.vec("SCALE", place, last)))
    closed = g.math("LESS_THAN", g.vec("LENGTH", gap), g.math("MULTIPLY", cam["pixel"], 1.5))
    count = g.math("ADD", ends.outputs["Max"], 1.0)
    middle = g.vec("SCALE", total(cam["seen"]), g.math("DIVIDE", 1.0, count))
    out = g.vec(
        "DOT_PRODUCT", g.vec("SUBTRACT", cam["seen"], middle), (math.cos(angle), math.sin(angle), 0.0)
    )
    most = g.node("GeometryNodeFieldMinAndMax", {0: out, "Group ID": curve}, 1)
    here = g.math("GREATER_THAN", out, g.math("SUBTRACT", most, 1e-6))
    mark = g.either(here, 2.0, way.outputs["Factor"])
    start = g.node("GeometryNodeFieldMinAndMax", {0: mark, "Group ID": curve}, 0)
    turned = g.math("FRACT", g.math("SUBTRACT", g.math("ADD", way.outputs["Factor"], 1.0), start))
    return g.either(closed, way.outputs["Factor"], turned), closed


def _split(g, cam, ways, angle):
    """Cuts strokes where they turn more than `angle` in the picture, so each side of a box is a stroke."""
    index = g.node("GeometryNodeInputIndex")
    curve = g.node("GeometryNodeCurveOfPoint")
    inside = g.node("GeometryNodeSplineParameter", None, "Index")
    ends = g.node("GeometryNodeFieldMinAndMax", {0: inside, "Group ID": curve}, None)
    last = ends.outputs["Max"]
    start = g.math("SUBTRACT", index, inside)
    parts = g.node("ShaderNodeSeparateXYZ", {0: cam["seen"]}, None).outputs
    # On the picture plane: divided by the pixel, which grows with depth, everything is in pixels.
    flat = g.node("ShaderNodeCombineXYZ", {0: parts[0], 1: parts[1]})
    flat = g.vec("SCALE", flat, g.math("DIVIDE", 1.0, cam["pixel"]))

    def at(value, where, kind="FLOAT"):
        node = g.node("GeometryNodeFieldAtIndex", None, None, domain="POINT", data_type=kind)
        sockets = [s for s in node.inputs if s.enabled]
        g.put(next(s for s in sockets if s.name == "Value"), value)
        g.put(next(s for s in sockets if s.name == "Index"), where)
        return next(s for s in node.outputs if s.enabled)

    begin = at(flat, start, "FLOAT_VECTOR")
    gap = g.vec("DISTANCE", begin, at(flat, g.math("ADD", start, last), "FLOAT_VECTOR"))
    closed = g.math("MULTIPLY", g.math("LESS_THAN", gap, 1.5), g.math("GREATER_THAN", last, 4.0 * ARM))
    ways = g.store(ways, "closed", closed, "POINT")
    closed = g.named("closed")

    def beside(value, by, kind="FLOAT"):
        """The value so many points on; round the seam where the stroke is closed, else up to its end."""
        goal = g.math("ADD", inside, float(by))
        # The last point of a closed stroke lies on its first, so one turn is `last` steps.
        round_ = g.math("FLOORED_MODULO", goal, g.math("MAXIMUM", last, 1.0))
        stop = g.math("MINIMUM", g.math("MAXIMUM", goal, 0.0), last)
        return at(value, g.math("ADD", start, g.either(closed, stop, round_)), kind)

    calm = g.node("GeometryNodeBlurAttribute", {"Iterations": 4}, None, data_type="FLOAT_VECTOR")
    g.put(next(s for s in calm.inputs if s.name == "Value" and s.enabled), flat)
    calm = next(s for s in calm.outputs if s.enabled)
    ways = g.store(ways, "flat", calm, "POINT", "FLOAT_VECTOR")
    calm = g.named("flat", "FLOAT_VECTOR")
    came = g.vec("NORMALIZE", g.vec("SUBTRACT", calm, beside(calm, -ARM, "FLOAT_VECTOR")))
    goes = g.vec("NORMALIZE", g.vec("SUBTRACT", beside(calm, ARM, "FLOAT_VECTOR"), calm))
    turn = g.math(
        "ARCCOSINE", g.math("MINIMUM", g.math("MAXIMUM", g.vec("DOT_PRODUCT", came, goes), -1.0), 1.0)
    )
    open_end = g.math("LESS_THAN", g.math("MINIMUM", inside, g.math("SUBTRACT", last, inside)), 3.0)
    turn = g.math(
        "MULTIPLY",
        turn,
        g.math("SUBTRACT", 1.0, g.math("MULTIPLY", open_end, g.math("SUBTRACT", 1.0, closed))),
    )
    ways = g.store(ways, "turn", turn, "POINT")
    turn = g.named("turn")
    corner = g.math("GREATER_THAN", turn, angle)
    for by in range(1, ARM + 1):  # only the sharpest point of a bend is the corner
        corner = g.math("MULTIPLY", corner, g.math("GREATER_THAN", turn, beside(turn, -by)))
        corner = g.math(
            "MULTIPLY", corner, g.math("SUBTRACT", 1.0, g.math("GREATER_THAN", beside(turn, by), turn))
        )
    # The seam is held by two points; the corner on it belongs to the first of them.
    corner = g.math("MULTIPLY", corner, g.math("LESS_THAN", inside, last))
    ways = g.store(ways, "corner", corner, "POINT")
    corner = g.named("corner")

    count = g.node("GeometryNodeAccumulateField", None, None, data_type="FLOAT", domain="POINT")
    sockets = [s for s in count.inputs if s.enabled]
    g.put(sockets[0], corner)
    g.put(sockets[1], curve)
    leading, _, total = [s for s in count.outputs if s.enabled]
    before = g.math("SUBTRACT", leading, corner)  # corners passed before this point
    # What a closed stroke draws before its first corner is the end of its last piece.
    seam = g.math("MULTIPLY", closed, g.math("LESS_THAN", before, 0.5))
    seam = g.math("MULTIPLY", seam, g.math("GREATER_THAN", total, 0.5))
    ways = g.store(ways, "before", before, "POINT")
    ways = g.store(ways, "whole", total, "POINT")
    ways = g.store(ways, "seam", seam, "POINT")
    ways = g.store(ways, "stroke", g.math("ADD", curve, 0.0), "POINT")
    ways = g.store(ways, "order", inside, "POINT")
    ways = g.store(ways, "round", last, "POINT")
    ways = g.store(ways, "px", g.named("px"), "POINT")
    ways = g.store(ways, "kind", g.named("kind"), "POINT")
    ways = g.node("GeometryNodeCurveToPoints", {0: ways}, mode="EVALUATED")
    twice = g.node("GeometryNodeDuplicateElements", {0: ways}, None, domain="POINT")
    g.put(twice.inputs["Amount"], g.math("ADD", 1.0, corner))
    second = twice.outputs[1]  # a corner ends one stroke and begins the next
    seam = g.math("MULTIPLY", g.named("seam"), g.math("SUBTRACT", 1.0, second))
    piece = g.math("ADD", g.named("before"), second)
    piece = g.either(seam, piece, g.named("whole"))
    order = g.math("ADD", g.named("order"), g.math("MULTIPLY", seam, g.named("round")))
    group = g.node(
        "FunctionNodeIntegerMath", {0: g.named("stroke"), 1: 4096, 2: piece}, operation="MULTIPLY_ADD"
    )
    return g.node(
        "GeometryNodePointsToCurves", {0: twice.outputs[0], "Curve Group ID": group, "Weight": order}
    )


def _keep(g, ways, drop):
    """Takes points out of strokes; what is left on either side becomes strokes of its own."""
    way = g.node("GeometryNodeSplineParameter", None, "Index")
    curve = g.node("GeometryNodeCurveOfPoint")
    ways = g.store(ways, "drop", drop, "POINT")
    count = g.node("GeometryNodeAccumulateField", None, None, data_type="FLOAT", domain="POINT")
    sockets = [s for s in count.inputs if s.enabled]
    g.put(sockets[0], g.named("drop"))
    g.put(sockets[1], curve)
    gone = next(s for s in count.outputs if s.enabled)
    # Between two dropped points the count stands still, so it names the piece.
    ways = g.store(ways, "piece", gone, "POINT")
    ways = g.store(ways, "stroke", g.math("ADD", curve, 0.0), "POINT")
    ways = g.store(ways, "order", way, "POINT")
    ways = g.node("GeometryNodeCurveToPoints", {0: ways}, mode="EVALUATED")
    gone = g.math("GREATER_THAN", g.named("drop"), 0.5)
    ways = g.node("GeometryNodeDeleteGeometry", {0: ways, 1: gone}, domain="POINT")
    # Whole numbers: a float would forget the last digits of a long scene.
    group = g.node(
        "FunctionNodeIntegerMath",
        {0: g.named("stroke"), 1: 4096, 2: g.named("piece")},
        operation="MULTIPLY_ADD",
    )
    return g.node(
        "GeometryNodePointsToCurves", {0: ways, "Curve Group ID": group, "Weight": g.named("order")}
    )


def _surface(g, source):
    """The traced surfaces as one mesh, to ask things of the one nearest to a stroke."""
    whole = g.node("GeometryNodeCollectionInfo", {0: source}, transform_space="ORIGINAL")
    mesh = g.node("GeometryNodeRealizeInstances", {0: whole})

    def ask(value, kind="FLOAT"):
        node = g.node("GeometryNodeSampleNearestSurface", {0: mesh}, None, data_type=kind)
        g.put(next(s for s in node.inputs if s.name == "Value" and s.enabled), value)
        return next(s for s in node.outputs if s.enabled)

    return ask, mesh


def _is_one_of(g, mats):
    test = None
    for mat in mats:
        here = g.node("GeometryNodeMaterialSelection", {0: mat})
        test = here if test is None else g.math("MAXIMUM", test, here)
    return 0.0 if test is None else test


def _by_kind(g, v, ways):
    """Width and kind of line, from the layer each kind is traced on."""
    size, tone = 0.0, 0
    for number, (key, layer, *_) in enumerate(KINDS):
        if v[key] > 0:
            here = g.node("GeometryNodeInputNamedLayerSelection", {0: layer})
            size = g.math("MULTIPLY_ADD", here, v[key], size)
            tone = g.math("MULTIPLY_ADD", here, float(number), tone)
    ways = g.store(ways, "px", size, "LAYER")
    return g.store(ways, "kind", tone, "LAYER")


def _iron(g, v, cam, ways, place, tip):
    """Points a pixel apart, cut at the corners; then the zigzag of the mesh is ironed out between them."""
    step = g.each(g.math("MULTIPLY", cam["pixel"], FINE))
    ways = g.node("GeometryNodeResampleCurve", {0: ways, "Mode": "Length", "Length": step})
    if v["split_angle"] > 0:
        ways = _split(g, cam, ways, v["split_angle"])
    if not v["smooth"]:
        return ways
    still = g.math("SUBTRACT", 1.0, tip)
    if v["split_angle"] > 0:  # a bend too slight to cut keeps its shape too
        still = g.math("MULTIPLY", still, g.math("SUBTRACT", 1.0, g.between(g.named("turn"), 0.25, 0.5)))
    flat = g.node(
        "GeometryNodeBlurAttribute",
        {"Iterations": v["smooth"], "Weight": still},
        None,
        data_type="FLOAT_VECTOR",
    )
    g.put(next(s for s in flat.inputs if s.name == "Value" and s.enabled), place)
    flat = next(s for s in flat.outputs if s.enabled)
    return g.node("GeometryNodeSetPosition", {0: ways, "Position": flat})


def _of_materials(g, cam, ways, mesh, only, without):
    """A line between two materials belongs to the set that names one of them."""
    mine = g.node("GeometryNodeSeparateGeometry", {0: mesh, 1: _is_one_of(g, only or without)}, domain="FACE")

    def off(target):
        node = g.node("GeometryNodeProximity", {0: target}, None, target_element="FACES")
        return node.outputs["Distance"], node.outputs["Is Valid"]

    (near, found), (nearest, _) = off(mine), off(mesh)
    near = g.math("LESS_THAN", near, g.math("ADD", nearest, cam["pixel"]))
    near = g.math("MULTIPLY", near, found)
    return _keep(g, ways, g.math("SUBTRACT", 1.0, near) if only else near)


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


def _overshoot(g, v, cam, ways, share, tip, tangent, dice):
    """Ends run on past the corner by up to `extend` pixels."""
    out = g.math("SUBTRACT", g.math("MULTIPLY", g.math("GREATER_THAN", share, 0.5), 2.0), 1.0)
    tip = g.math("MULTIPLY", tip, g.math("SUBTRACT", 1.0, g.named("closed")))
    far = g.math("MULTIPLY", g.math("MULTIPLY", tip, out), g.math("MULTIPLY", cam["pixel"], v["extend"]))
    far = g.math("MULTIPLY", far, dice(0.4, 1.0, 5))
    return g.node("GeometryNodeSetPosition", {0: ways, "Offset": g.vec("SCALE", tangent, far)})


def _far_off(g, v, cam, place):
    """How much of the width and of the opacity is left at this distance."""
    if v["far"] <= v["near"]:
        return 1.0, 1.0
    goal, thing = cam["place"], bpy.data.objects.get(v["measure"])
    if thing is not None:  # it may be gone since the set was made: then it is the camera again
        goal = g.node("GeometryNodeObjectInfo", {0: thing}, "Location", transform_space="ORIGINAL")
    away = g.between(g.vec("DISTANCE", place, goal), v["near"], v["far"])
    return g.either(away, 1.0, v["far_width"]), g.either(away, 1.0, v["far_opacity"])


def _radius(g, v, cam, thin, dice, scale, hidden):
    press = g.either(v["taper"], 1.0, _pressure(g, g.named("along"), PRESSURES[v["pressure"]]))
    wide = g.math("MULTIPLY", g.named("px"), g.math("MULTIPLY", press, thin))
    wide = g.math("MULTIPLY", wide, dice(1.0 - 0.7 * v["uneven"], 1.0, 9))
    if v["width_map"]:
        wide = g.math("MULTIPLY", wide, g.named("map"))
    radius = g.math("MULTIPLY", g.math("MULTIPLY", wide, 0.5), g.math("MULTIPLY", cam["pixel"], scale))
    return g.math("MULTIPLY", radius, v["hidden"]) if hidden else radius


def _dashes(g, v, cam, ways, hidden):
    dash, blank = (v["hidden_dash"], v["hidden_dash"] * 0.7) if hidden else (v["dash"], v["dash_gap"])
    if dash <= 0 or blank <= 0:
        return ways
    run = g.math("DIVIDE", g.node("GeometryNodeSplineParameter", None, 1), g.each(cam["pixel"]))
    return _keep(g, ways, g.math("GREATER_THAN", g.math("MODULO", run, dash + blank), dash))


def _ink(g, v, ways, ink, fade):
    """The curves as strokes of grease pencil, in their colour."""
    drawn = g.node("GeometryNodeCurvesToGreasePencil", {0: ways, "Instances as Layers": False})
    alpha = g.math("MULTIPLY", fade, v["opacity"])
    if v["fade"] > 0:
        ends = _pressure(g, g.named("along"), PRESSURES["两头尖"])
        alpha = g.math("MULTIPLY", alpha, g.either(v["fade"], 1.0, ends))
    drawn = g.node(
        "GeometryNodeSetGreasePencilColor",
        {0: drawn, "Color": g.named("ink", "FLOAT_COLOR"), "Opacity": alpha},
        mode="STROKE",
    )
    return g.node("GeometryNodeSetMaterial", {0: drawn, "Material": ink})


def _group(v, camera, source, ink, only, without, tints, hidden):
    """The pen of a line set. `only` and `without` are materials; `tints` maps a material to a line colour."""
    g = _Graph(f"{NAME} · {v['name']}" + (" · 隐藏线" if hidden else ""))
    g.tree.is_modifier = True
    face = g.tree.interface
    face.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    face.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    scale = face.new_socket("粗细", in_out="INPUT", socket_type="NodeSocketFloat")
    scale.default_value, scale.min_value, scale.max_value = 1.0, 0.0, 100.0
    into = g.node("NodeGroupInput", None, None)
    cam = _camera(g, camera)
    ways = g.node("GeometryNodeGreasePencilToCurves", {0: _by_kind(g, v, into.outputs[0])})
    ways = g.node("GeometryNodeRealizeInstances", {0: ways})
    place = g.node("GeometryNodeInputPosition")
    tip = g.node("GeometryNodeCurveEndpointSelection", {0: 1, 1: 1})
    ways = _iron(g, v, cam, ways, place, tip)

    length = g.math("DIVIDE", g.node("GeometryNodeSplineLength"), g.each(cam["pixel"]))
    if v["shortest"] > 0:
        short = g.math("LESS_THAN", length, v["shortest"])
        ways = g.node("GeometryNodeDeleteGeometry", {0: ways, 1: short}, domain="CURVE")
    ask, mesh = _surface(g, source)
    if only or without:
        ways = _of_materials(g, cam, ways, mesh, only, without)

    share, closed = _along(g, cam, v["start_angle"])
    ways = g.store(ways, "along", share, "POINT")
    ways = g.store(ways, "kind", g.named("kind"), "POINT")
    ways = g.store(ways, "closed", closed, "POINT")
    ways = g.store(ways, "ink", _color(g, v, ask, tints), "POINT", "FLOAT_COLOR")
    if v["width_map"]:
        ways = g.store(ways, "map", ask(g.named(v["width_map"])), "POINT")

    ways, seed = _copies(g, v, ways)
    index = g.node("GeometryNodeCurveOfPoint")

    def dice(low, high, salt):
        return g.random(low, high, g.math("ADD", seed, float(salt)), index)

    tangent = g.node("GeometryNodeInputTangent")
    if v["extend"] > 0:
        ways = _overshoot(g, v, cam, ways, share, tip, tangent, dice)
    if v["wobble"] > 0 or v["copies"] > 1:
        loose = _loose(g, v, cam, seed, index, dice, tangent)
        ways = g.node("GeometryNodeSetPosition", {0: ways, "Offset": loose})

    thin, fade = _far_off(g, v, cam, place)
    radius = _radius(g, v, cam, thin, dice, into.outputs["粗细"], hidden)
    ways = g.node("GeometryNodeSetCurveRadius", {0: ways, "Radius": radius})
    ways = _dashes(g, v, cam, ways, hidden)
    g.node("NodeGroupOutput", {0: _ink(g, v, ways, ink, fade)}, None)
    return g.tree


def _color(g, v, ask, tints):
    base = toon_nodes.scene_color(v["rgb"])
    color = g.node("FunctionNodeInputColor", None, None)
    color.value = base
    color = color.outputs[0]
    if v["tint"] > 0 and tints:
        near = color
        for mat, shade in tints.items():
            here = g.node("GeometryNodeMaterialSelection", {0: mat})
            near = g.either(here, near, shade, "RGBA")
        color = g.either(v["tint"], color, ask(near, "FLOAT_COLOR"), "RGBA")
    if v["color_map"]:
        color = ask(g.named(v["color_map"], "FLOAT_COLOR"), "FLOAT_COLOR")
    if v["color_vary"] > 0:
        who = g.node("GeometryNodeCurveOfPoint")
        gain = g.random(1.0 - 0.8 * v["color_vary"], 1.0 + 1.2 * v["color_vary"], v["seed"] + 21, who)
        hue = g.random(0.5 - 0.1 * v["color_vary"], 0.5 + 0.1 * v["color_vary"], v["seed"] + 22, who)
        parts = g.node("FunctionNodeSeparateColor", {0: color}, None, mode="HSV").outputs
        turned = g.math("FRACT", g.math("ADD", parts[0], g.math("SUBTRACT", hue, 0.5)))
        color = g.node(
            "FunctionNodeCombineColor",
            {0: turned, 1: parts[1], 2: g.math("MULTIPLY", parts[2], gain)},
            mode="HSV",
        )
    return color


def _loose(g, v, cam, seed, index, dice, tangent):
    """The hand: a slow swing across the stroke, and copies of a stroke laid beside each other."""
    across = g.vec("NORMALIZE", g.vec("CROSS_PRODUCT", tangent, cam["back"]))
    run = g.math("DIVIDE", g.node("GeometryNodeSplineParameter", None, 1), g.each(cam["pixel"]))
    whose = g.math("MULTIPLY_ADD", index, 7.31, g.math("MULTIPLY", seed, 0.173))
    at = g.node("ShaderNodeCombineXYZ", {0: g.math("DIVIDE", run, v["wobble_length"]), 1: whose})
    swing = g.node("ShaderNodeTexNoise", {"Vector": at, "Scale": 1.0, "Detail": 1.0})
    swing = g.math("MULTIPLY", g.math("SUBTRACT", swing, 0.5), v["wobble"] * 2.0)
    # The two ends of a closed stroke have to meet again.
    way = g.node("GeometryNodeSplineParameter")
    ends = g.math("MULTIPLY", g.math("MINIMUM", way, g.math("SUBTRACT", 1.0, way)), 10.0)
    swing = g.math("MULTIPLY", swing, g.either(g.named("closed"), 1.0, g.math("MINIMUM", ends, 1.0)))
    if v["copies"] > 1:
        swing = g.math("ADD", swing, dice(-v["spread"], v["spread"], 31))
    return g.vec("SCALE", across, g.math("MULTIPLY", swing, cam["pixel"]))


SEEN = OWN + "_camera"

# What a line set is made of, in the order it can be taken apart.
MADE = ("objects", "grease_pencils", "node_groups", "materials", "collections")


def owned(scene):
    """The line sets of this scene: name -> settings, in the order they were made."""
    out = {}
    for obj in scene.objects:
        if obj.type == "GREASEPENCIL" and OWN in obj and not obj.get(OWN + "_hidden"):
            v = json.loads(obj[OWN])
            out[v["name"]] = v
    return dict(sorted(out.items(), key=lambda item: item[1]["order"]))


def objects_of(scene, name=None):
    return [
        o
        for o in scene.objects
        if o.type == "GREASEPENCIL" and OWN in o and name in (None, json.loads(o[OWN])["name"])
    ]


def remove(scene, name=None):
    _delete(objects_of(scene, name))


def camera_of(scene):
    """The camera of the scene, or while it has none the one the lines were last drawn for."""
    kept = (obj.get(SEEN) for obj in objects_of(scene))
    return scene.camera or next((cam for cam in kept if cam and cam.name in scene.objects), None)


def _delete(objects):
    for obj in objects:
        data = obj.data
        inks = [m for m in data.materials if m]
        trees = {m.node_group for m in obj.modifiers if m.type == "NODES"} - {None}
        sources = {m.source_collection for m in obj.modifiers if m.type == "LINEART"} - {None}
        bpy.data.objects.remove(obj)
        if not data.users:
            bpy.data.grease_pencils.remove(data)
        for tree in trees:
            if not tree.users:
                bpy.data.node_groups.remove(tree)
        for ink in inks:
            if not ink.users:
                bpy.data.materials.remove(ink)
        for source in sources:
            if all(m.source_collection != source for m in _traces()):
                bpy.data.collections.remove(source)


def _traces():
    return [
        m for o in bpy.data.objects if o.type == "GREASEPENCIL" for m in o.modifiers if m.type == "LINEART"
    ]


def _draw(scene, camera, v, source, only, without, tints, hidden):
    name = f"{NAME} · {v['name']}" + (" · 隐藏线" if hidden else "")
    data = bpy.data.grease_pencils.new(name)
    ink = pencil_brush.ink(name, v["brush"], v["brush_map"], v["brush_length"])
    data.materials.append(ink)
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    # Line Art has worked out what is hidden, so nothing may cut into a stroke again.
    obj.show_in_front = True
    obj.pass_index = v["number"]
    for key, layer, switch, inside, more in KINDS:
        if v[key] <= 0:
            continue
        data.layers.new(layer).frames.new(scene.frame_start)
        mod = obj.modifiers.new(layer, "LINEART")
        mod.source_type, mod.source_collection = "COLLECTION", source
        mod.target_layer, mod.target_material = layer, ink
        for other in SWITCHES:
            setattr(mod, other, other == switch)
        for prop, value in more.items():
            setattr(mod, prop, value)
        mod.crease_threshold = math.pi - HARD if key == "hard" else v["fold_angle"]
        # Sharing one result gives every edge to the first kind that wants it, so none is drawn twice. The
        # settings of creases are shared too, so folds are looked for on their own.
        mod.use_cache = key != "fold"
        mod.split_angle = 0.0  # it leaves corners uncut where a chain closes; _split finds them all
        mod.radius, mod.stroke_depth_offset = 0.001, 0.0
        if inside is not None:
            mod.silhouette_filtering = "GROUP" if v["merge"] else "INDIVIDUAL"
            mod.use_invert_silhouette = inside
        if hidden:
            mod.use_multiple_levels, mod.level_start, mod.level_end = True, 1, 8
    pen = obj.modifiers.new("笔", "NODES")
    pen.node_group = _group(v, camera, source, ink, only, without, tints, hidden)
    obj[OWN] = json.dumps(v, ensure_ascii=False)
    obj[SEEN] = camera
    if hidden:
        obj[OWN + "_hidden"] = True
    return obj


def rebuild(scene, sets, targets, chosen, tints):
    """Draws all line sets again. `targets` and `chosen` map a set's name to its objects and materials.

    The old ones go only when all the new ones are there; if one fails, nothing has changed.
    """
    old = objects_of(scene)
    owners = [getattr(bpy.data, kind) for kind in MADE]
    before = [set(owner) for owner in owners]
    try:
        _draw_all(scene, sets, targets, chosen, tints)
    except Exception:
        for owner, had in zip(owners, before, strict=True):
            for item in set(owner) - had:
                owner.remove(item)
        raise
    fresh = [(owner, item) for owner, had in zip(owners, before, strict=True) for item in set(owner) - had]
    _delete(old)
    for owner, item in fresh:  # named beside the old ones, they had to take a number
        name = re.sub(r"\.\d{3}$", "", item.name)
        if name not in owner:
            item.name = name


def _draw_all(scene, sets, targets, chosen, tints):
    camera = camera_of(scene)
    named = {o for v in sets.values() if v["objects"] for o in targets[v["name"]]}
    taken = {m for mats in chosen.values() for m in mats}
    for v in sets.values():
        mine = [o for o in targets[v["name"]] if v["objects"] or o not in named]
        source = bpy.data.collections.new(f"{NAME} · {v['name']} · 来源")
        for obj in mine:
            source.objects.link(obj)
        only = chosen[v["name"]]
        without = [] if only else sorted(taken, key=lambda m: m.name)
        for hidden in (False, True) if v["hidden"] > 0 else (False,):
            _draw(scene, camera, v, source, only, without, tints, hidden)
