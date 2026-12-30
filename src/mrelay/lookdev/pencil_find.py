# SPDX-License-Identifier: GPL-3.0-only
"""Finds the edges worth a line, says which of them can be seen, and joins them into strokes.

All in Geometry Nodes, so it follows the animation and gives the same strokes every time. Only the lines where
surfaces cut through each other come from Line Art. Which edges count follows the public manual of PSOFT
Pencil+ 4 Line (docs.psoft.co.jp); the method is our own: edges are sorted on the mesh, laid out in the
picture as rows of points, and a ray from each point to the eye says whether something is in the way.
"""

from __future__ import annotations

import math

import bpy

from .pencil_graph import Eye, Graph
from .toon_nodes import SHELL_ATTR, THROUGH_ATTR

# Setting, name. The first kind that wants an edge gets it, so none is drawn twice.
KINDS = (
    ("outline", "外轮廓"),
    ("inner", "内轮廓"),
    ("intersection", "相交"),
    ("hard", "硬边"),
    ("fold", "折角"),
    ("material", "材质分界"),
    ("marked", "选定边"),
    ("wire", "线框"),
)
NUMBER = {key: k for k, (key, _) in enumerate(KINDS)}
ON_MESH = ("hard", "fold", "material", "marked", "wire")  # kinds the mesh itself decides
CUT = "相交"  # the layer Line Art puts intersections on
HARD = 0.35  # flat faces that turn less than this stand for a round surface
STEP = 0.5  # pixels between two points of a stroke
ASIDE = 1.0  # pixels beside a contour from where the eye is looked for: on the contour itself it is anyone's
BEYOND = 1.5  # pixels beside a contour where the thing behind it is looked for
ARM = 10  # points on either side that say which way a stroke runs
BEND = -0.5  # ends that turn more than 60 degrees into each other are not one line
MARGIN = 60.0  # pixels around the picture that are still worked out, so strokes do not end at its border


def _scene_mesh(g, eye, collection, culled, clear=()):
    """A collection as one mesh that knows group and object by number; faces nobody sees are gone."""
    whole = g.node(
        "GeometryNodeCollectionInfo", {0: collection, "Separate Children": True}, transform_space="ORIGINAL"
    )
    index = g.node("GeometryNodeInputIndex")
    whole = g.store(whole, "body", index, "INSTANCE")
    whole = g.node("GeometryNodeRealizeInstances", {0: whole, "Realize All": False, "Depth": 1})
    whole = g.store(whole, "object", index, "INSTANCE")
    mesh = g.node("GeometryNodeRealizeInstances", {0: whole})
    place, normal = (
        g.node("GeometryNodeInputPosition"),
        g.node("GeometryNodeInputNormal", None, "True Normal"),
    )
    front = g.more(g.vec("DOT_PRODUCT", normal, eye.to_eye(place)), 0.0)
    mesh = g.store(mesh, "front", front, "FACE")
    gone = _is_one_of(g, clear)
    if culled:  # Backface Culling of the material counts for lines as well
        gone = g.math("MAXIMUM", gone, g.times(_is_one_of(g, culled), g.no(g.named("front"))))
    # The eyes and brows moved in front of the bangs, and fur shells, are only for show: no line of
    # their own, and they hide none.
    for copy in (THROUGH_ATTR, SHELL_ATTR):
        gone = g.math("MAXIMUM", gone, g.more(g.named(copy), 0.0))
    return g.drop(mesh, gone, "FACE")


def _is_one_of(g, mats):
    test = 0.0
    for mat in mats:
        here = g.node("GeometryNodeMaterialSelection", {0: mat})
        test = here if test == 0.0 else g.math("MAXIMUM", test, here)
    return test


def _edge_tests(g, v):
    """(contour, open, {kind: test}) of the edges of a mesh, each 0 or 1."""
    beside = g.node("GeometryNodeInputMeshEdgeNeighbors")
    single, inside = g.same(beside, 1.0), g.more(beside, 1.5)
    front = g.named("front")  # on an edge: the mean of the faces beside it
    turned = g.times(g.more(front, 0.01), g.less(front, 0.99))
    contour = g.math("MAXIMUM", single, turned)
    angle = g.times(g.node("GeometryNodeInputMeshEdgeAngle"), inside)
    tests = {}
    if v["hard"] > 0:
        sharp = g.no(g.node("GeometryNodeInputEdgeSmooth"))
        flat = g.less(g.each(g.named("smooth"), "EDGE"), 0.99)
        tests["hard"] = g.times(inside, g.math("MAXIMUM", sharp, g.times(flat, g.more(angle, HARD))))
    if v["fold"] > 0:
        tests["fold"] = g.times(
            inside, g.more(angle, v["fold_min"] - 1e-4), g.less(angle, v["fold_max"] + 1e-4)
        )
    if (
        v["material"] > 0
    ):  # where the numbers of the faces differ, their squares are not the square of the mean
        spread = g.math("SUBTRACT", g.named("mat2"), g.times(g.named("mat"), g.named("mat")))
        tests["material"] = g.times(inside, g.more(spread, 0.01))
    if v["marked"] > 0:
        tests["marked"] = g.more(g.named("freestyle_edge"), 0.5)
    if v["wire"] > 0:
        # A mesh may say which edges it had before it was subdivided, under the name Pencil+ uses for that.
        own = g.node("GeometryNodeInputNamedAttribute", {"Name": "pencil_wire_edge"}, None, data_type="FLOAT")
        listed = next(s for s in own.outputs if s.name == "Attribute" and s.enabled)
        tests["wire"] = g.either(own.outputs["Exists"], 1.0, g.more(listed, 0.5))
    return contour, single, tests


def _edges(g, v, mesh):
    """The wanted edges as curves in the world. Each knows whether it is a contour, and its kind if not."""
    material = g.node("GeometryNodeInputMaterialIndex")
    mesh = g.store(mesh, "middle", g.node("GeometryNodeInputPosition"), "FACE", "FLOAT_VECTOR")
    mesh = g.store(mesh, "smooth", g.node("GeometryNodeInputShadeSmooth"), "FACE")
    mesh = g.store(mesh, "mat", material, "FACE")
    mesh = g.store(mesh, "mat2", g.times(material, material), "FACE")
    contour, single, tests = _edge_tests(g, v)
    kind = -1.0
    for key in reversed(tests):
        kind = g.either(tests[key], kind, float(NUMBER[key]))
    mesh = g.store(mesh, "contour", contour, "EDGE")
    mesh = g.store(mesh, "open", single, "EDGE")
    mesh = g.store(mesh, "spare", kind, "EDGE")
    # From the middle of the faces to the edge: the way out of the object, as seen from the edge.
    out = g.vec("SUBTRACT", g.node("GeometryNodeInputPosition"), g.named("middle", "FLOAT_VECTOR"))
    ends = g.node("GeometryNodeInputMeshEdgeVertices", None, None).outputs
    along = g.vec("NORMALIZE", g.vec("SUBTRACT", ends["Position 2"], ends["Position 1"]))
    out = g.vec("SUBTRACT", out, g.vec("SCALE", along, g.vec("DOT_PRODUCT", out, along)))
    mesh = g.store(mesh, "out", g.vec("NORMALIZE", out), "EDGE", "FLOAT_VECTOR")

    # A contour that is not wanted may still be a hard edge, so then the two are kept apart from the start.
    everything = v["outline"] > 0 and v["inner"] > 0 and v["open_outline"] and v["open_inner"]
    spares = [-1.0, *(float(NUMBER[key]) for key in tests)]
    rows = []
    is_contour, is_open, spare = g.named("contour"), g.named("open"), g.named("spare")
    if v["outline"] > 0 or v["inner"] > 0:
        rows += [(is_contour,)] if everything else []
        if not everything:
            rows += [
                (is_contour, side, g.same(spare, k)) for k in spares for side in (is_open, g.no(is_open))
            ]
        rows += [(g.no(is_contour), g.same(spare, k)) for k in spares[1:]]
    else:
        rows += [(g.same(spare, k),) for k in spares[1:]]
    # Edges, not points, are what is told apart: a point would take the mean of all edges that meet in it.
    curves = []
    for tests_ in rows:
        some, _ = g.part(mesh, g.times(1.0, *tests_), "EDGE")
        curves.append(g.node("GeometryNodeMeshToCurve", {0: some}))
    return g.join(curves), mesh


def _cuts(g, lines):
    """The intersections Line Art found, dressed as the edges of the mesh are."""
    ways = g.node("GeometryNodeGreasePencilToCurves", {0: lines})
    ways = g.node("GeometryNodeRealizeInstances", {0: ways})
    place = g.parts(g.node("GeometryNodeInputPosition"))
    # Line Art hands them over in any order, and dice are thrown by number.
    ways = g.node(
        "GeometryNodeSortElements",
        {0: ways, "Sort Weight": g.each(g.add(place[0], g.times(place[1], 7.3), g.times(place[2], 31.7)))},
        domain="CURVE",
    )
    for name, value in (("contour", 0.0), ("open", 0.0), ("spare", float(NUMBER["intersection"]))):
        ways = g.store(ways, name, value)
    return ways


def _lay_out(g, eye, ways, size):
    """The curves in the picture, a point every STEP pixels, without what lies behind or outside of it."""
    place = g.node("GeometryNodeInputPosition")
    _, depth = eye.seen(place)
    there = g.node("GeometryNodeOffsetPointInCurve", {"Offset": 1}, "Point Index")
    behind = g.less(depth, eye.near)
    ahead = g.at(behind, there)
    seen = eye.seen(place)[0]
    # The camera cuts through some edges, and a floor may run on for a hundred thousand pixels.
    long = g.more(g.vec("DISTANCE", seen, g.at(seen, there, "FLOAT_VECTOR")), 3000.0)
    cuts = g.times(g.math("MAXIMUM", long, g.math("ABSOLUTE", g.math("SUBTRACT", behind, ahead))), 200.0)
    ways = g.node("GeometryNodeSubdivideCurve", {0: ways, 1: cuts})
    seen, depth = eye.seen(place)
    parts = g.parts(seen)
    wide = g.more(g.math("ABSOLUTE", g.math("SUBTRACT", parts[0], size[2])), size[0] / 2 + MARGIN + 3000.0)
    high = g.more(g.math("ABSOLUTE", g.math("SUBTRACT", parts[1], size[3])), size[1] / 2 + MARGIN + 3000.0)
    ways = cut(g, ways, g.math("MAXIMUM", g.less(depth, eye.near), g.math("MAXIMUM", wide, high)))
    out = g.named("out", "FLOAT_VECTOR")
    tip = g.vec("ADD", place, g.vec("SCALE", g.vec("NORMALIZE", out), g.times(eye.pixel(depth), 0.5)))
    ways = g.store(ways, "aside", g.vec("SUBTRACT", eye.seen(tip)[0], seen), "POINT", "FLOAT_VECTOR")
    ways = g.store(ways, "deep", eye.keep(depth))
    ways = g.move(ways, seen)
    ways = g.node("GeometryNodeResampleCurve", {0: ways, "Mode": "Length", "Length": STEP})
    parts = g.parts(place)
    wide = g.more(g.math("ABSOLUTE", g.math("SUBTRACT", parts[0], size[2])), size[0] / 2 + MARGIN)
    high = g.more(g.math("ABSOLUTE", g.math("SUBTRACT", parts[1], size[3])), size[1] / 2 + MARGIN)
    return cut(g, ways, g.math("MAXIMUM", wide, high))


def cut(g, ways, drop, key=None):
    """Takes points out of curves; what is left on either side, or has another `key`, is a new curve."""
    way = g.node("GeometryNodeSplineParameter", None, "Index")
    curve = g.node("GeometryNodeCurveOfPoint")
    index = g.node("GeometryNodeInputIndex")
    ways = g.store(ways, "drop", drop)
    # Nothing to cut leaves a curve as it is, closed ones closed.
    change = g.named("drop")
    if key is not None:
        ways = g.store(ways, "key", key)
        key = g.named("key")
        before = g.at(key, g.math("SUBTRACT", index, g.more(way, 0.5)))
        change = g.math("MAXIMUM", change, g.no(g.same(key, before, 0.01)))
    ways = g.store(ways, "change", change)
    some, whole = g.part(ways, g.range(g.named("change"), curve)[1], "CURVE")
    piece, _ = g.count(g.named("change"), curve)
    some = g.store(some, "group", g.whole(curve, piece), "POINT", "INT")
    some = g.store(some, "order", way)
    points = g.node("GeometryNodeCurveToPoints", {0: some}, mode="EVALUATED")
    points = g.drop(points, g.named("drop"))
    some = g.node(
        "GeometryNodePointsToCurves",
        {0: points, "Curve Group ID": g.named("group", "INT"), "Weight": g.named("order")},
    )
    return g.join([some, whole])


def _ray(g, mesh, start, way, length=1e5, value=None):
    node = g.node(
        "GeometryNodeRaycast",
        {"Target Geometry": mesh, "Source Position": start, "Ray Direction": way, "Ray Length": length},
        None,
        data_type="FLOAT",
    )
    if value is not None:
        g.put(next(s for s in node.inputs if s.name == "Attribute" and s.enabled), value)
    return node.outputs["Is Hit"], next(s for s in node.outputs if s.name == "Attribute" and s.enabled)


def _in_the_way(g, eye, walls, spot, depth):
    """Whether something stands between a place in the picture, at this depth, and the eye."""
    here = eye.world(spot, g.times(depth, 1.0 - 2e-4))
    return _ray(g, walls, here, eye.to_eye(here))[0]


def _sort(g, v, eye, ways, own, walls):
    """Says of every point whether it is seen, and which kind of line it is on."""
    place, depth = g.node("GeometryNodeInputPosition"), eye.depth()
    contour = g.named("contour")
    # Square to the line in the picture, on the side away from the faces. Where that side is in doubt the
    # length is close to nothing, and the points beside it decide.
    across = g.vec("CROSS_PRODUCT", g.node("GeometryNodeInputTangent"), (0.0, 0.0, 1.0))
    out = g.vec("NORMALIZE", g.named("aside", "FLOAT_VECTOR"))
    aside = g.vec("SCALE", across, g.vec("DOT_PRODUCT", across, out))
    ways = g.store(ways, "aside", aside, "POINT", "FLOAT_VECTOR")
    aside = g.vec("NORMALIZE", g.blur(g.named("aside", "FLOAT_VECTOR"), 4, kind="FLOAT_VECTOR"))
    ways = g.store(ways, "aside", aside, "POINT", "FLOAT_VECTOR")
    aside = g.named("aside", "FLOAT_VECTOR")
    spot = g.vec("ADD", place, g.vec("SCALE", aside, g.times(contour, ASIDE)))
    blocked = _in_the_way(g, eye, walls, spot, depth)
    # An open edge of a surface is seen when either side of it is.
    single = g.times(contour, g.named("open"))
    blocked = g.times(blocked, g.either(single, 1.0, _in_the_way(g, eye, walls, place, depth)))
    ways = g.store(ways, "hidden", blocked)

    spot = eye.world(g.vec("ADD", place, g.vec("SCALE", aside, BEYOND)), depth)
    hit, group = _ray(g, own, spot, g.vec("SCALE", eye.to_eye(spot), -1.0), value=g.named("body"))
    # A curve keeps its own number: it runs along edges of one object.
    inner = g.times(hit, g.same(group, g.named("body")))
    ways = g.store(ways, "within", inner)
    # One stray ray must not cut a line in three.
    hidden = g.more(g.blur(g.named("hidden"), 4), 0.5)
    within = g.more(g.blur(g.named("within"), 4), 0.5)
    ways = g.store(ways, "hidden", hidden)
    ways = g.store(ways, "within", within)
    kind = g.named("spare")
    if v["outline"] > 0 or v["inner"] > 0:
        rim = kind
        for key, side in (("outline", g.no(g.named("within"))), ("inner", g.named("within"))):
            if v[key] > 0:
                may = side if v[f"open_{key}"] else g.times(side, g.no(g.named("open")))
                rim = g.either(may, rim, float(NUMBER[key]))
        kind = g.either(contour, kind, rim)
    return g.store(ways, "kind", kind)


def _between_objects(g, v, eye, ways, own, without):
    """Of intersections: 0 where a body cuts only itself, or where a material wants none."""
    if v["self_intersection"] and not without:
        return 1.0
    place, depth = g.node("GeometryNodeInputPosition"), eye.depth()
    here, reach = eye.world(place, depth), g.times(eye.pixel(depth), 1.0)
    low, high, barred = 1e9, -1e9, 0.0
    # Short rays from all around: between them they meet both surfaces that cross here.
    for k, way in enumerate(
        ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1), (1, 1, 1), (-1, -1, 1))
    ):
        shift = ((0.1, 0.13, -0.07), (-0.12, 0.08, 0.1))[k % 2]
        start = tuple(a - b for a, b in zip(way, shift, strict=True))
        start = g.vec("ADD", here, g.vec("SCALE", start, reach))
        back, length = tuple(-float(a) for a in way), g.times(reach, 4.0)
        hit, whose = _ray(g, own, start, back, length, g.named("object"))
        low = g.math("MINIMUM", low, g.either(hit, 1e9, whose))
        high = g.math("MAXIMUM", high, g.either(hit, -1e9, whose))
        if without:
            _, bar = _ray(g, own, start, back, length, g.each(_is_one_of(g, without), "FACE"))
            barred = g.math("MAXIMUM", barred, g.times(hit, bar))
    keep = g.no(g.more(barred, 0.5)) if without else 1.0
    return keep if v["self_intersection"] else g.times(keep, g.more(g.math("SUBTRACT", high, low), 0.5))


def split(g, ways, bend, start_angle=0.0, smooth=0):
    """Cuts curves where they turn more than `bend`, and opens closed ones at a corner.

    A closed one without corners begins on the side the picture's `start_angle` points to. It is smoothed,
    while it is still whole: afterwards its two ends would draw apart.
    """
    place, index = g.node("GeometryNodeInputPosition"), g.node("GeometryNodeInputIndex")
    curve, way = g.node("GeometryNodeCurveOfPoint"), g.node("GeometryNodeSplineParameter", None, "Index")
    last = g.range(way, curve)[1]
    count, start = g.add(last, 1.0), g.math("SUBTRACT", index, way)
    ways = g.store(ways, "closed", g.node("GeometryNodeInputSplineCyclic"))
    closed = g.named("closed")
    # Twice the area a loop goes round, above nought where it runs against the clock.
    here, there = (
        g.parts(place),
        g.parts(g.at(place, g.node("GeometryNodeOffsetPointInCurve", {"Offset": 1}, 1), "FLOAT_VECTOR")),
    )
    turned = g.math("SUBTRACT", g.times(here[0], there[1]), g.times(here[1], there[0]))
    ways = g.store(ways, "spin", g.times(closed, g.math("SIGN", g.count(turned, curve)[1])))

    def beside(value, by, kind="FLOAT"):
        """The value so many points on; round the seam where the curve is closed, else up to its end."""
        goal = g.add(way, float(by))
        stop = g.math("MINIMUM", g.math("MAXIMUM", goal, 0.0), last)
        return g.at(value, g.add(start, g.either(closed, stop, g.math("FLOORED_MODULO", goal, count))), kind)

    calm = g.blur(place, 6, kind="FLOAT_VECTOR")
    ways = g.store(ways, "calm", calm, "POINT", "FLOAT_VECTOR")
    calm = g.named("calm", "FLOAT_VECTOR")
    came = g.vec("NORMALIZE", g.vec("SUBTRACT", calm, beside(calm, -ARM, "FLOAT_VECTOR")))
    goes = g.vec("NORMALIZE", g.vec("SUBTRACT", beside(calm, ARM, "FLOAT_VECTOR"), calm))
    turn = g.math("MINIMUM", g.math("MAXIMUM", g.vec("DOT_PRODUCT", came, goes), -1.0), 1.0)
    to_end = g.math("MINIMUM", way, g.math("SUBTRACT", last, way))
    turn = g.times(g.math("ARCCOSINE", turn), g.math("MAXIMUM", closed, g.more(to_end, 4.5)))
    ways = g.store(ways, "turn", turn)
    turn = g.named("turn")
    corner = g.more(turn, bend) if bend > 0 else 0.0
    if bend > 0:
        for by in range(1, ARM + 1):  # only the sharpest point of a bend is the corner
            corner = g.times(corner, g.more(turn, beside(turn, -by)), g.no(g.more(beside(turn, by), turn)))
    ways = g.store(ways, "corner", corner)
    corner = g.named("corner")
    passed, total = g.count(corner, curve)
    aim = (math.cos(start_angle), math.sin(start_angle), 0.0)
    out = g.vec("DOT_PRODUCT", place, aim)
    out = g.add(out, g.times(corner, 1e4))  # any corner beats every other point
    here = g.more(
        out, g.math("SUBTRACT", g.range(out, curve)[1], 0.004)
    )  # finer than that a float cannot tell
    begin = g.range(g.either(here, 1e9, way), curve)[0]
    before = g.at(passed, g.add(start, begin))
    piece = g.either(closed, passed, g.math("SUBTRACT", passed, before))
    piece = g.either(g.times(closed, g.less(way, begin)), piece, g.add(piece, total))
    order = g.either(closed, way, g.math("FLOORED_MODULO", g.math("SUBTRACT", way, begin), count))
    seam = g.times(closed, g.same(way, begin))
    for name, value in (("piece", piece), ("order", order), ("seam", seam), ("round", count)):
        ways = g.store(ways, name, value)
    ways = g.store(ways, "whole", g.math("MAXIMUM", total, 1.0))
    ways = g.store(ways, "smooth", g.times(closed, g.less(total, 0.5)))
    ways = g.store(ways, "stroke", curve, "POINT", "INT")
    if smooth:
        ways = g.move(ways, g.blur(place, smooth, g.named("smooth"), "FLOAT_VECTOR"))
    points = g.node("GeometryNodeCurveToPoints", {0: ways}, mode="EVALUATED")
    twice = g.node("GeometryNodeDuplicateElements", {0: points}, None, domain="POINT")
    seam = g.named("seam")
    g.put(twice.inputs["Amount"], g.add(1.0, g.math("MAXIMUM", g.named("corner"), seam)))
    # A corner ends one stroke and begins the next; the seam ends the last one.
    ending = g.same(twice.outputs[1], 0.0)
    cornered = g.math("MAXIMUM", g.named("corner"), seam)
    ends = g.times(ending, cornered)
    piece = g.either(
        seam, g.math("SUBTRACT", g.named("piece"), 1.0), g.math("SUBTRACT", g.named("whole"), 1.0)
    )
    piece = g.either(ends, g.named("piece"), piece)
    order = g.either(g.times(ends, seam), g.named("order"), g.named("round"))
    points = g.store(twice.outputs[0], "group", g.whole(g.named("stroke", "INT"), piece), "POINT", "INT")
    points = g.store(points, "order", order)
    return g.node(
        "GeometryNodePointsToCurves",
        {0: points, "Curve Group ID": g.named("group", "INT"), "Weight": g.named("order")},
    )


def link(g, ways, reach, angle, apart):
    """Joins ends that lie within `reach` pixels and run on in the same direction.

    Every end looks for the one that best carries it on; two that choose each other become one point.
    `apart`: a number that has to be the same on both sides.
    """
    index = g.node("GeometryNodeInputIndex")
    place = g.node("GeometryNodeInputPosition")
    way = g.node("GeometryNodeSplineParameter", None, "Index")
    curve = g.node("GeometryNodeCurveOfPoint")
    last = g.range(way, curve)[1]
    loop = g.node("GeometryNodeInputSplineCyclic")
    first_end, last_end = g.less(way, 0.5), g.more(way, g.math("SUBTRACT", last, 0.5))
    tip = g.times(g.math("MAXIMUM", first_end, last_end), g.no(loop), g.more(last, 0.5))
    ways = g.store(ways, "tip", tip)
    tip = g.named("tip")
    into = g.math("MINIMUM", last, 5.0)
    into = g.at(place, g.add(index, g.times(into, g.math("SUBTRACT", first_end, last_end))), "FLOAT_VECTOR")
    ahead = g.vec("NORMALIZE", g.vec("SUBTRACT", place, into))
    ways = g.store(ways, "ahead", ahead, "POINT", "FLOAT_VECTOR")
    ways = g.store(ways, "apart", apart)
    ways = g.store(ways, "home", place, "POINT", "FLOAT_VECTOR")
    ahead, home = g.named("ahead", "FLOAT_VECTOR"), g.named("home", "FLOAT_VECTOR")
    # The direction an end runs in is laid over its place, so the nearest one is both close by and in line.
    level = g.xyz(0.0, 0.0, g.times(g.named("apart"), 1000.0))
    mark = g.vec("ADD", g.vec("ADD", home, level), g.vec("SCALE", ahead, reach * 1.5))
    aside = g.xyz(index, 1e6, 1e6)
    marks = g.node("GeometryNodeCurveToPoints", {0: ways}, mode="EVALUATED")
    marks = g.move(marks, g.either(tip, aside, mark, "VECTOR"))
    wish = g.vec("ADD", g.vec("ADD", home, level), g.vec("SCALE", ahead, reach * -1.5))
    mate = g.node("GeometryNodeSampleNearest", {0: marks, "Sample Position": wish}, domain="POINT")
    ways = g.store(ways, "mate", g.either(tip, -1.0, mate), "POINT", "INT")
    mate = g.named("mate", "INT")
    bend = g.vec("DOT_PRODUCT", ahead, g.at(ahead, mate, "FLOAT_VECTOR"))
    fits = g.times(
        tip,
        g.at(tip, mate),
        g.same(g.at(g.named("mate", "INT"), mate, "INT"), index),
        g.no(g.same(mate, index)),
        g.less(g.vec("DISTANCE", home, g.at(home, mate, "FLOAT_VECTOR")), reach),
        g.less(bend, angle),
        g.same(g.named("apart"), g.at(g.named("apart"), mate), 0.1),
        # A crumb may not bite its own tail.
        g.math("MAXIMUM", g.more(last, 12.0), g.no(g.same(curve, g.at(curve, mate)))),
    )
    ways = g.store(ways, "fits", fits)
    ways = g.store(ways, "number", g.math("MINIMUM", index, mate))
    wires = g.node("GeometryNodeCurveToMesh", {0: ways})
    wires = g.move(
        wires,
        g.either(g.named("fits"), place, g.xyz(g.times(g.named("number"), 2.0), -1e6, 0.0), "VECTOR"),
    )
    wires = g.node(
        "GeometryNodeMergeByDistance",
        {0: wires, "Selection": g.more(g.named("fits"), 0.5), "Distance": 0.5},
    )
    wires = g.move(wires, home)
    ways = g.node("GeometryNodeMeshToCurve", {0: wires})
    return g.node("GeometryNodeResampleCurve", {0: ways, "Mode": "Length", "Length": STEP})


def find(g, v, camera, lines, size, sources, mats, title):
    """The strokes of a line set in the picture, with `kind`, `hidden` and `deep` on every point.

    size: width and height of the picture in pixels, and where its middle lies.
    sources: collections `own` (what is drawn), `walls` (what hides) and
    `masks` (what hides even hidden lines). mats: lists of materials `culled`, `clear` (lines behind them
    count as seen), `uncut` (no intersections on them).
    """

    def meshes(g):
        eye = Eye(g, camera)
        own = _scene_mesh(g, eye, sources["own"], mats["culled"])
        return own, _scene_mesh(g, eye, sources["walls"], mats["culled"], mats["clear"])

    def edges(g, mesh, lines):
        ways, _ = _edges(g, v, mesh)
        return g.join([ways, _cuts(g, lines)]) if v["intersection"] > 0 else ways

    def lay_out(g, ways):
        return _lay_out(g, Eye(g, camera), ways, size)

    def sort(g, ways, own, walls):
        return _sort(g, v, Eye(g, camera), ways, own, walls)

    def join(g, ways, own):
        eye, kind, hidden = Eye(g, camera), g.named("kind"), g.named("hidden")
        drop = g.less(kind, -0.5)
        if v["intersection"] > 0:
            ways = g.store(ways, "keep", _between_objects(g, v, eye, ways, own, mats["uncut"]))
            crossing = g.same(kind, float(NUMBER["intersection"]))
            drop = g.math("MAXIMUM", drop, g.times(crossing, g.less(g.blur(g.named("keep"), 6), 0.5)))
        if not v["hidden"]:
            drop = g.math("MAXIMUM", drop, hidden)
        elif sources["masks"]:
            masks = _scene_mesh(g, eye, sources["masks"], mats["culled"])
            covered = _in_the_way(g, eye, masks, g.node("GeometryNodeInputPosition"), eye.depth())
            drop = g.math("MAXIMUM", drop, g.times(hidden, covered))
        ways = cut(g, ways, drop, g.add(kind, g.times(hidden, 16.0)))
        apart = g.add(kind, g.times(hidden, 16.0))
        if v["weld"]:  # the outline of a box is one loop; only its sides can be joined to those of the next
            ways = split(g, ways, 0.6)
        else:
            apart = g.add(apart, g.times(g.named("object"), 32.0))
        return link(g, ways, v["link"], BEND, apart)

    own, walls = g.nest(f"{title} · 网格", meshes)
    ways = g.nest(f"{title} · 找边", edges, own, lines)
    ways = g.nest(f"{title} · 摊平", lay_out, ways)
    ways = g.nest(f"{title} · 分种类和遮挡", sort, ways, own, walls)
    return g.nest(f"{title} · 接线", join, ways, own), own


def graph(name):
    g = Graph(name)
    g.tree.is_modifier = True
    face = g.tree.interface
    face.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    face.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    return g


def culled(objects):
    """The materials that do not show the back of a face."""
    mats = {s.material for o in objects for s in o.material_slots if s.material}
    return sorted((m for m in mats if m.use_backface_culling), key=lambda m: m.name)


def collection(name, groups):
    """A collection for the finder: a child per group of objects, so a group and an object have a number."""
    whole = bpy.data.collections.new(name)
    for k, objects in enumerate(groups):
        child = bpy.data.collections.new(f"{name} {k:04d}")
        whole.children.link(child)
        for obj in objects:
            child.objects.link(obj)
    return whole
