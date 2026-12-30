# SPDX-License-Identifier: GPL-3.0-only
"""A front that goes over things: ahead of it they are as they were, behind it they are gone or changed.

Burning away, teleporting, turning to gold or stone and freezing are all this one front with another edge and
another look behind it. It goes between any material and its output, so it does not ask what the material is.
Where the front is at each point is taken from how the thing stood at the start: a figure that walks keeps
its edge. One number on an empty drives it all, the sparks as well.
"""

import random

import bpy
import numpy as np
from mathutils import Vector

from ..core.ops import REGISTRY, Operation, Param, Result
from . import behind, eye_tears, material_post, real_size, thick, toon_nodes, toon_ops, weave

VERSION = 1
MARK = material_post.FRONT
REST, AMOUNT = "mrelay_rest", "amount"
KINDS = {  # pattern, how ragged, width of the edge (all mm); its colour, how bright; what flies off
    "燃烧消融": (45.0, 60.0, 5.0, "#FF6A1A", 14.0, "灰烬"),
    "花瓣消融": (30.0, 90.0, 6.0, "#FF9CC2", 3.0, "花瓣"),
    "传送": (14.0, 110.0, 7.0, "#35C8FF", 10.0, "方块"),
    "光点消融": (30.0, 14.0, 9.0, "#4CC4FF", 7.0, "光点"),
    "换装": (26.0, 34.0, 5.0, "#FFB3C8", 16.0, "星光"),
    "毒液": (55.0, 120.0, 5.0, "#FF1F3A", 0.0, "液片"),
    "金身": (40.0, 50.0, 7.0, "#FFC24A", 9.0, "金粉"),
    "石化": (35.0, 45.0, 2.0, "#6B655C", 0.0, ""),
    "结冰": (28.0, 70.0, 9.0, "#BFE9FF", 0.7, ""),
}
GONE = ("燃烧消融", "花瓣消融", "传送", "光点消融", "换装")
BITS = {  # size and how far they go up in mm, how many on a square decimetre
    "灰烬": (3.6, 240.0, 170),
    "花瓣": (13.0, 300.0, 70),
    "方块": (5.0, 380.0, 110),
    "光点": (2.0, 110.0, 160),
    "星光": (8.0, 150.0, 240),
    "液片": (13.0, 90.0, 90),
    "金粉": (1.8, 160.0, 200),
}
WAYS = {"往上": (0, 0, 1), "往下": (0, 0, -1), "往右": (1, 0, 0), "往左": (-1, 0, 0)}


def _place(t, i, m, vec):
    """(where at rest, how far along the way)"""
    rest = t.node("ShaderNodeAttribute", attribute_name=REST).outputs["Vector"]
    from_ = vec("SUBTRACT", rest, i["起点"])
    line, ball = vec("DOT_PRODUCT", from_, i["方向"]), vec("LENGTH", from_)
    along = m("ADD", m("MULTIPLY", line, m("SUBTRACT", 1.0, i["圆"])), m("MULTIPLY", ball, i["圆"]))
    return rest, along


def _noise(t, place, size, detail=3.0, warp=0.0):
    at = t.vec("SCALE", place, t.math("DIVIDE", 1.0, size))
    inputs = {"Vector": at, "Scale": 1.0, "Detail": detail, "Distortion": warp}
    return t.node("ShaderNodeTexNoise", inputs).outputs["Factor"]


def _cracks(t, place, size, wide):
    """1 on lines between cells that are not quite regular."""
    warp = t.node(
        "ShaderNodeTexNoise", {"Vector": t.vec("SCALE", place, t.math("DIVIDE", 2.2, size)), "Scale": 1.0}
    )
    bent = t.vec(
        "ADD",
        place,
        t.vec("SCALE", t.vec("SUBTRACT", warp.outputs["Color"], (0.5,) * 3), t.math("MULTIPLY", size, 0.5)),
    )
    at = t.vec("SCALE", bent, t.math("DIVIDE", 1.0, size))
    cells = t.node("ShaderNodeTexVoronoi", {"Vector": at, "Scale": 1.0}, feature="DISTANCE_TO_EDGE")
    return t.math("SUBTRACT", 1.0, t.step(cells.outputs["Distance"], 0.0, wide))


def _bump(t, height, far, much=1.0):
    return t.node("ShaderNodeBump", {"Height": height, "Distance": far, "Strength": much}).outputs[0]


def _flat(t, i, color, shade):
    """The drawn look: two tones by the key light."""
    normal = t.node("ShaderNodeNewGeometry").outputs["Normal"]
    lit = t.math("GREATER_THAN", t.vec("DOT_PRODUCT", normal, i["朝灯"]), 0.1)
    return t.node("ShaderNodeEmission", {0: t.mix(lit, shade, color), 1: 1.0}).outputs[0]


def _look(t, i, kind, rest, back):
    """What is behind the front."""
    m, mm = t.math, i["毫米"]
    solid = "ShaderNodeBsdfPrincipled"
    size = lambda x: m("MULTIPLY", mm, x)  # noqa: E731
    if kind == "金身":
        worn = _noise(t, rest, size(28.0), 5.0)
        tone = t.mix(worn, (0.92, 0.56, 0.13, 1), (1.0, 0.77, 0.33, 1))
        rough = m("MULTIPLY_ADD", worn, 0.28, 0.1)
        bump = _bump(t, _noise(t, rest, size(5.0)), size(0.25))
        real = t.node(
            solid, {"Base Color": tone, "Metallic": 1.0, "Roughness": rough, "Normal": bump}
        ).outputs[0]
        # With nothing round it to mirror gold is black: it brings a room with a bright ceiling and a window.
        geo = t.node("ShaderNodeNewGeometry").outputs
        back_ = t.vec("REFLECT", t.vec("SCALE", geo["Incoming"], -1.0), bump)
        seen = t.node("ShaderNodeSeparateXYZ", {0: back_}).outputs
        sky = t.step(m("ADD", seen[2], m("MULTIPLY", worn, 0.25)), 0.05, 0.75)
        floor = m("MULTIPLY", t.step(m("MULTIPLY", seen[2], -1.0), 0.15, 0.9), 0.22)
        window = m("MULTIPLY", t.step(seen[0], 0.55, 0.7), m("SUBTRACT", 1.0, t.step(seen[0], 0.8, 0.95)))
        room = m("ADD", m("MULTIPLY", sky, 0.75), m("ADD", floor, m("MULTIPLY_ADD", window, 0.35, 0.03)))
        real = t.node(
            "ShaderNodeAddShader", {0: real, 1: t.node("ShaderNodeEmission", {0: tone, 1: room}).outputs[0]}
        )
        real = real.outputs[0]
        half = t.vec(
            "NORMALIZE", t.vec("ADD", i["朝灯"], t.node("ShaderNodeNewGeometry").outputs["Incoming"])
        )
        shine = t.vec("DOT_PRODUCT", t.node("ShaderNodeNewGeometry").outputs["Normal"], half)
        light = t.mix(m("GREATER_THAN", shine, 0.93), (1.0, 0.66, 0.16, 1), (1.0, 0.95, 0.7, 1))
        drawn = _flat(t, i, light, (0.55, 0.24, 0.05, 1))
    elif kind == "毒液":
        # A black that runs: long swells up and down, a wet coat over it, red deep in the folds.
        long_ = t.vec("MULTIPLY", rest, (1.0, 1.0, 0.4))
        swell = _noise(t, long_, size(24.0), 3.0, 1.6)
        ridge = m("ABSOLUTE", m("MULTIPLY_ADD", _noise(t, long_, size(15.0), 2.0, 2.2), 2.0, -1.0))
        young = m("EXPONENT", m("DIVIDE", back, size(-45.0)))  # it lies smooth again behind the front
        high = m(
            "MULTIPLY",
            m("ADD", swell, m("MULTIPLY", m("SQRT", ridge), 0.8)),
            m("MULTIPLY_ADD", young, 0.9, 0.1),
        )
        bump = _bump(t, high, size(9.0))
        given = {"Base Color": (0.006, 0.006, 0.008, 1), "Roughness": 0.24, "Normal": bump}
        given |= {"Coat Weight": 1.0, "Coat Roughness": 0.04, "Coat Normal": bump}
        real = t.node(solid, given).outputs[0]
        deep = m(
            "MULTIPLY",
            m("SUBTRACT", 1.0, t.step(ridge, 0.0, 0.035)),
            m("MULTIPLY", m("MULTIPLY", young, young), 0.7),
        )
        vein = t.node("ShaderNodeEmission", {0: i["边的颜色"], 1: deep}).outputs[0]
        real = t.node("ShaderNodeAddShader", {0: real, 1: vein}).outputs[0]
        half = t.vec(
            "NORMALIZE", t.vec("ADD", i["朝灯"], t.node("ShaderNodeNewGeometry").outputs["Incoming"])
        )
        shine = m("GREATER_THAN", t.vec("DOT_PRODUCT", bump, half), 0.95)
        drawn = _flat(t, i, t.mix(shine, (0.05, 0.05, 0.08, 1), (0.8, 0.85, 1.0, 1)), (0.012, 0.01, 0.02, 1))
    elif kind == "石化":
        grain, veins = _noise(t, rest, size(9.0), 8.0), _noise(t, rest, size(70.0), 4.0, 1.5)
        split = _cracks(t, rest, size(48.0), 0.022)
        tone = t.mix(veins, (0.2, 0.19, 0.18, 1), (0.42, 0.4, 0.37, 1))
        tone = t.mix(m("MULTIPLY", grain, 0.5), tone, (0.5, 0.49, 0.46, 1))
        tone = t.mix(split, tone, (0.025, 0.022, 0.02, 1))
        high = m("SUBTRACT", m("MULTIPLY", grain, 0.8), m("MULTIPLY", split, 1.6))
        bump = _bump(t, high, size(1.1))
        real = t.node(solid, {"Base Color": tone, "Roughness": 0.88, "Normal": bump}).outputs[0]
        drawn = _flat(
            t,
            i,
            t.mix(split, (0.5, 0.49, 0.47, 1), (0.1, 0.09, 0.09, 1)),
            t.mix(split, (0.25, 0.24, 0.27, 1), (0.05, 0.04, 0.05, 1)),
        )
    else:
        # Clear ice over what was there, with cracks and trapped air, white with frost where it is new.
        split = m(
            "MAXIMUM",
            _cracks(t, rest, size(34.0), 0.03),
            m("MULTIPLY", _cracks(t, rest, size(11.0), 0.05), 0.35),
        )
        cloud = t.step(_noise(t, rest, size(26.0), 5.0, 1.0), 0.45, 0.75)
        young = m("EXPONENT", m("DIVIDE", back, m("MULTIPLY", size(-1.0), 22.0)))
        needles = t.step(_noise(t, rest, size(2.2), 4.0, 2.5), 0.38, 0.62)
        rime = m("MULTIPLY", young, m("MULTIPLY_ADD", needles, 0.6, 0.4))
        white = m(
            "MINIMUM", m("ADD", m("ADD", m("MULTIPLY", split, 0.75), m("MULTIPLY", cloud, 0.35)), rime), 1.0
        )
        about = t.node("ShaderNodeLayerWeight", {"Blend": 0.35}).outputs["Facing"]
        cover = m("MINIMUM", m("ADD", m("MULTIPLY_ADD", about, 0.35, 0.55), m("MULTIPLY", white, 0.6)), 0.96)
        high = m("ADD", m("MULTIPLY", _noise(t, rest, size(16.0), 2.0), 1.4), m("MULTIPLY", rime, 0.5))
        bump = _bump(t, m("SUBTRACT", high, m("MULTIPLY", split, 0.4)), size(1.6))
        tone = t.mix(white, (0.2, 0.47, 0.66, 1), (0.84, 0.93, 0.98, 1))
        given = {
            "Base Color": tone,
            "Roughness": m("MULTIPLY_ADD", rime, 0.6, 0.05),
            "Normal": bump,
            "IOR": 1.31,
        }
        ice = t.node(
            solid, given | {"Coat Weight": 1.0, "Coat Roughness": 0.03, "Coat IOR": 1.5, "Coat Normal": bump}
        ).outputs[0]
        real = t.node("ShaderNodeMixShader", {0: cover, 1: i["Shader"], 2: ice}).outputs[0]
        flat_white = m("GREATER_THAN", white, 0.55)
        ink = _flat(
            t,
            i,
            t.mix(flat_white, (0.45, 0.78, 0.95, 1), (0.95, 0.99, 1, 1)),
            t.mix(flat_white, (0.2, 0.48, 0.78, 1), (0.62, 0.82, 0.95, 1)),
        )
        drawn = t.node(
            "ShaderNodeMixShader", {0: m("MULTIPLY_ADD", flat_white, 0.25, 0.7), 1: i["Shader"], 2: ink}
        ).outputs[0]
    return t.node("ShaderNodeMixShader", {0: i["画出来"], 1: real, 2: drawn}).outputs[0]


def front_group(kind):
    group, new = toon_nodes._group(f"MRelay 前沿 {kind}", "ShaderNodeTree", VERSION)
    if not new:
        return group
    socket = toon_nodes._socket
    socket(group, "Shader", "NodeSocketShader")
    for name in ("起点", "方向", "朝灯", "盒里", "盒半", "盒缩"):
        socket(group, name, "NodeSocketVector")
    socket(group, "边的颜色", "NodeSocketColor", default=(1, 1, 1, 1))
    for name, value, high in (
        ("多少", 0.0, 1.0),
        ("圆", 0.0, 1.0),
        ("出现", 0.0, 1.0),
        ("画出来", 0.0, 1.0),
        ("盒", 0.0, 1.0),
        ("圆筒", 0.0, 1.0),
        ("封口", 0.0, 1.0),
        ("多长", 1.0, 1e6),
        ("花纹", 0.03, 1e6),
        ("参差", 0.03, 1e6),
        ("边宽", 0.005, 1e6),
        ("边多亮", 5.0, 1e4),
        ("毫米", 0.001, 1e6),
    ):
        socket(group, name, "NodeSocketFloat", default=value, low=0.0, high=high)
    socket(group, "Shader", "NodeSocketShader", "OUTPUT")
    t = toon_nodes._Tree(group)
    i, m, vec = t.node("NodeGroupInput").outputs, t.math, t.vec
    rest, along = _place(t, i, m, vec)
    wide = m("MAXIMUM", i["边宽"], 1e-9)
    if kind == "传送":  # it goes in blocks, tall ones and small ones
        steps = vec("SCALE", rest, m("DIVIDE", 1.0, i["花纹"]))
        block = vec("FLOOR", vec("MULTIPLY", steps, (1.0, 1.0, 0.3)))
        dice = t.node("ShaderNodeTexWhiteNoise", {"Vector": block}).outputs["Value"]
        small = t.node("ShaderNodeTexWhiteNoise", {"Vector": vec("FLOOR", vec("SCALE", steps, 2.0))}).outputs[
            "Value"
        ]
        rough = m("MULTIPLY_ADD", dice, 1.5, m("MULTIPLY_ADD", small, 0.5, -1.0))
    else:
        rough = m("MULTIPLY", m("SUBTRACT", _noise(t, rest, i["花纹"], 6.0, 0.4), 0.5), 3.0)
        if kind == "毒液":  # it reaches out in arms
            arms = vec("MULTIPLY", rest, (1.0, 1.0, 0.22))
            arms = m("ABSOLUTE", m("MULTIPLY_ADD", _noise(t, arms, i["花纹"], 3.0, 1.2), 2.0, -1.0))
            rough = m("SUBTRACT", m("MULTIPLY", m("SQRT", arms), 1.7), 1.0)
        if kind == "花瓣消融":  # bitten off in rounds
            at = {"Vector": vec("SCALE", rest, m("DIVIDE", 1.0, i["花纹"])), "Scale": 1.0}
            cells = t.node("ShaderNodeTexVoronoi", at, feature="SMOOTH_F1").outputs
            rough = m("ADD", m("MULTIPLY", rough, 0.4), m("MULTIPLY_ADD", cells["Distance"], -1.6, 0.8))
    rough = m("MAXIMUM", m("MINIMUM", rough, 1.0), -1.0)
    pad = m("ADD", i["参差"], m("MULTIPLY", wide, 4.0))
    reach = m("ADD", i["多长"], m("MULTIPLY", pad, 2.0))
    ahead = m(
        "SUBTRACT",
        m("MULTIPLY_ADD", rough, i["参差"], along),
        m("SUBTRACT", m("MULTIPLY", i["多少"], reach), pad),
    )
    # Within a box or a tube: how deep inside it, whatever way it is turned.
    deep = vec("MULTIPLY", vec("SUBTRACT", i["盒半"], vec("ABSOLUTE", i["盒里"])), i["盒缩"])
    deep = t.node("ShaderNodeSeparateXYZ", {0: deep}).outputs
    flat = t.node("ShaderNodeSeparateXYZ", {0: vec("MULTIPLY", i["盒里"], i["盒缩"])}).outputs
    round_ = m("SQRT", m("ADD", m("MULTIPLY", flat[0], flat[0]), m("MULTIPLY", flat[1], flat[1])))
    sizes = t.node("ShaderNodeSeparateXYZ", {0: vec("MULTIPLY", i["盒半"], i["盒缩"])}).outputs
    side = m("MINIMUM", deep[0], deep[1])
    side = t.node("ShaderNodeMix", {0: i["圆筒"], 2: side, 3: m("SUBTRACT", sizes[0], round_)}).outputs[0]
    inside = m("ADD", m("MINIMUM", side, deep[2]), m("MULTIPLY", rough, i["参差"]))
    ahead = t.node("ShaderNodeMix", {0: i["盒"], 2: ahead, 3: inside}).outputs[0]
    # What comes instead of what goes: the same front seen from the other side.
    ahead = m("MULTIPLY", ahead, m("MULTIPLY_ADD", i["出现"], -2.0, 1.0))
    back = m("MAXIMUM", m("MULTIPLY", ahead, -1.0), 0.0)
    passed = m("LESS_THAN", ahead, 0.0)
    was, glow = i["Shader"], i["边的颜色"]
    if kind in GONE:
        near = m("MAXIMUM", ahead, 0.0)
        rim = m("EXPONENT", m("DIVIDE", near, m("MULTIPLY", wide, -0.6)))
        if kind == "燃烧消融":
            char = m("SUBTRACT", 1.0, t.step(near, wide, m("MULTIPLY", wide, 5.0)))
            coal = t.node("ShaderNodeBsdfDiffuse", {0: (0.012, 0.009, 0.008, 1)}).outputs[0]
            was = t.node("ShaderNodeMixShader", {0: m("MULTIPLY", char, 0.96), 1: was, 2: coal}).outputs[0]
            live = t.step(_noise(t, rest, m("MULTIPLY", i["花纹"], 0.13), 3.0), 0.35, 0.65)
            rim = m("MULTIPLY", rim, m("MULTIPLY_ADD", live, 0.85, 0.15))
            glow = t.mix(m("POWER", rim, 3.0), glow, (1.0, 0.78, 0.35, 1))
        elif kind == "光点消融":  # a net of dots, large at the edge, gone some way in
            net = vec("SCALE", rest, m("DIVIDE", 1.0, m("MULTIPLY", i["毫米"], 5.0)))
            cell = vec("SUBTRACT", vec("FRACTION", net), (0.5, 0.5, 0.5))
            halo = m("EXPONENT", m("DIVIDE", near, m("MULTIPLY", wide, -4.0)))
            dot = m("LESS_THAN", vec("LENGTH", cell), m("MULTIPLY", halo, 0.62))
            rim = m("ADD", m("MULTIPLY", rim, 0.5), m("MULTIPLY", m("MULTIPLY", dot, halo), 0.9))
        elif kind == "传送":  # the blocks next to go light up, with lines running over them
            wait = m("EXPONENT", m("DIVIDE", near, m("MULTIPLY", i["参差"], -0.35)))
            rule = m("LESS_THAN", m("FRACT", m("DIVIDE", along, m("MULTIPLY", i["毫米"], 4.0))), 0.3)
            rim = m("ADD", rim, m("MULTIPLY", wait, m("MULTIPLY_ADD", rule, 0.09, 0.02)))
        behind_ = t.node("ShaderNodeBsdfTransparent").outputs[0]
    else:
        rim = m("EXPONENT", m("DIVIDE", m("ABSOLUTE", ahead), m("MULTIPLY", wide, -0.7)))
        behind_ = _look(t, i, kind, rest, back)
    flat_rim = m("GREATER_THAN", rim, 0.3)  # drawn: one clean band
    rim = m("ADD", m("MULTIPLY", rim, m("SUBTRACT", 1.0, i["画出来"])), m("MULTIPLY", flat_rim, i["画出来"]))
    bright = m("MULTIPLY", i["边多亮"], m("MULTIPLY_ADD", i["画出来"], -0.6, 1.0))
    light = t.node("ShaderNodeEmission", {0: glow, 1: m("MULTIPLY", rim, bright)}).outputs[0]
    if kind in GONE:
        was = t.node("ShaderNodeAddShader", {0: was, 1: light}).outputs[0]
        # Through the cut the inner side is seen: in one even colour it reads as the face of the cut.
        rear = m("MULTIPLY", t.node("ShaderNodeNewGeometry").outputs["Backfacing"], i["封口"])
        lid = t.node("ShaderNodeEmission", {0: i["边的颜色"], 1: 1.0}).outputs[0]
        was = t.node("ShaderNodeMixShader", {0: rear, 1: was, 2: lid}).outputs[0]
        out = t.node("ShaderNodeMixShader", {0: passed, 1: was, 2: behind_}).outputs[0]
    else:
        out = t.node("ShaderNodeMixShader", {0: passed, 1: was, 2: behind_}).outputs[0]
        out = t.node("ShaderNodeAddShader", {0: out, 1: light}).outputs[0]
    t.node("NodeGroupOutput", {0: out})
    return group


def bits_group():
    """The bits lie still until the front is there; then each lifts off, turns, drifts and shrinks."""
    group, new = toon_nodes._group("MRelay 飞屑", "GeometryNodeTree", VERSION)
    if not new:
        return group
    socket = toon_nodes._socket
    socket(group, "Geometry", "NodeSocketGeometry")
    for name in ("底下", "样子"):
        socket(group, name, "NodeSocketObject")
    socket(group, "飞向", "NodeSocketVector")
    for name, high in (
        ("多少", 1.0),
        ("多长", 1e6),
        ("垫", 1e6),
        ("飞多久", 1e6),
        ("乱", 1e6),
        ("出现", 1.0),
    ):
        socket(group, name, "NodeSocketFloat", default=0.0, low=0.0, high=high)
    socket(group, "Geometry", "NodeSocketGeometry", "OUTPUT")
    t = toon_nodes._Tree(group)
    i, m, vec = t.node("NodeGroupInput").outputs, t.math, t.vec

    def own(name, kind="FLOAT"):
        return t.node("GeometryNodeInputNamedAttribute", {0: name}, data_type=kind).outputs[0]

    where, normal = thick.seat(t, i["底下"])
    at = m("SUBTRACT", m("MULTIPLY", i["多少"], m("MULTIPLY_ADD", i["垫"], 2.0, i["多长"])), i["垫"])
    age = m("DIVIDE", m("SUBTRACT", at, own("s")), m("MULTIPLY", i["飞多久"], own("slow")))
    # Of what appears the bits come in: the same way, run backwards and ahead of the front.
    age = m("MULTIPLY", age, m("MULTIPLY_ADD", i["出现"], -2.0, 1.0))
    up = vec("SCALE", i["飞向"], m("MULTIPLY", m("POWER", m("MAXIMUM", age, 0.0), 1.4), own("slow")))
    stir = {
        "Vector": vec("ADD", vec("SCALE", own("luck", "FLOAT_VECTOR"), 40.0), vec("SCALE", up, 2.0)),
        "W": age,
    }
    stir = t.node("ShaderNodeTexNoise", stir | {"Scale": 1.0}, noise_dimensions="4D").outputs["Color"]
    drift = vec(
        "SCALE", vec("SUBTRACT", stir, (0.5, 0.5, 0.5)), m("MULTIPLY", m("MULTIPLY", age, i["乱"]), 2.0)
    )
    out = vec("SCALE", vec("NORMALIZE", normal), m("MULTIPLY", age, m("MULTIPLY", i["乱"], 0.35)))
    place = vec("ADD", vec("ADD", where, up), vec("ADD", drift, out))
    points = t.node("GeometryNodeMeshToPoints", {"Mesh": i["Geometry"], "Position": place}).outputs[0]
    off = m("MAXIMUM", m("LESS_THAN", age, 0.0), m("GREATER_THAN", age, 1.0))
    points = t.node("GeometryNodeDeleteGeometry", {0: points, 1: off}, domain="POINT").outputs[0]
    size = m(
        "MULTIPLY",
        own("size"),
        m("POWER", m("SUBTRACT", 1.0, m("MINIMUM", m("MAXIMUM", age, 0.0), 1.0)), 0.6),
    )
    spin = vec("SCALE", own("luck", "FLOAT_VECTOR"), m("MULTIPLY_ADD", age, 9.0, 6.0))
    spin = vec("MULTIPLY", spin, own("turns", "FLOAT_VECTOR"))
    turn = t.node("FunctionNodeEulerToRotation", {0: spin}).outputs[0]
    shape = t.node("GeometryNodeObjectInfo", {0: i["样子"]}).outputs["Geometry"]
    given = {
        "Points": points,
        "Instance": shape,
        "Rotation": turn,
        "Scale": t.node("ShaderNodeCombineXYZ", {k: size for k in range(3)}).outputs[0],
    }
    t.node("NodeGroupOutput", {0: t.node("GeometryNodeInstanceOnPoints", given).outputs[0]})
    return group


_NEEDLE = ((1, 0.045), (2, 0.045), (1, -0.045), (2, -0.045))


def _shape(ctx, what, color, bright):
    """One bit, a mesh of about one unit; kept out of the picture itself."""
    if what in ("方块", "光点"):
        corners = [(x, y, z) for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]
        faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    elif what == "星光":  # three thin needles through each other: a glint
        corners, faces = [], []
        for axis in range(3):
            first = len(corners)
            for k, far in ((axis, 0.5), (axis, -0.5), *(((axis + n) % 3, f) for n, f in _NEEDLE)):
                corners.append(tuple(far if j == k else 0.0 for j in range(3)))
            for end in (0, 1):
                faces += [(first + end, first + 2 + k, first + 2 + (k + 1) % 4) for k in range(4)]
    elif what == "花瓣":  # cupped, with a notch at its tip
        corners = [(0, 0, 0), (0.28, 0.3, 0.09), (0.36, 0.65, 0.12), (0.2, 0.98, 0.05), (0, 0.86, 0)]
        corners += [(-x, y, z) for x, y, z in corners[3:0:-1]] + [(0, 0.45, -0.03)]
        faces = [(k, (k + 1) % 8, 8) for k in range(8)]
    else:
        corners = [(0, 0, 0), (0.6, 0.12, 0.08), (0.45, 0.62, -0.05), (-0.18, 0.5, 0.1)]
        faces = [(0, 1, 2), (0, 2, 3)]
    mesh = bpy.data.meshes.new(what)
    mesh.from_pydata(corners, [], faces)
    if what == "花瓣":
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mat = bpy.data.materials.new(what)
    mat.node_tree.nodes.clear()
    t = toon_nodes._Tree(mat.node_tree)
    if what == "液片":
        given = {"Base Color": (0.006, 0.006, 0.008, 1), "Roughness": 0.15, "Coat Weight": 1.0}
        look = t.node("ShaderNodeBsdfPrincipled", given).outputs[0]
    elif what == "花瓣":
        face = t.node("ShaderNodeBsdfDiffuse", {0: color}).outputs[0]
        through = t.node("ShaderNodeBsdfTranslucent", {0: color}).outputs[0]
        look = t.node("ShaderNodeMixShader", {0: 0.4, 1: face, 2: through}).outputs[0]
        look = t.node(
            "ShaderNodeAddShader", {0: look, 1: t.node("ShaderNodeEmission", {0: color, 1: 0.12}).outputs[0]}
        ).outputs[0]
    else:
        look = t.node("ShaderNodeEmission", {0: color, 1: bright}).outputs[0]
    t.node("ShaderNodeOutputMaterial", {0: look})
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(f"{what}·一片", mesh)
    ctx.scene.collection.objects.link(obj)
    obj.hide_render = True
    obj.hide_set(True)
    return obj


def _strew(ctx, obj, what, how, mm, dice, along):
    """The bits of one object, each tied to its triangle and to when the front gets there."""
    size, _, many = BITS[what]
    ground, rows = thick._Ground(ctx, obj), []
    corners = [[ground.points[v] for v in t] for t in ground.tris]
    areas = np.cumsum([(b - a).cross(c - a).length / 2 for a, b, c in corners])
    count = int(min(many * areas[-1] / (100 * mm) ** 2 * how, 6000))
    for tri in np.searchsorted(areas, [dice.random() * areas[-1] for _ in range(count)]):
        u, v = dice.random(), dice.random()
        u, v = (1 - u, 1 - v) if u + v > 1 else (u, v)
        a, b, c = corners[tri]
        s = along(a * (1 - u - v) + b * u + c * v)
        big = size * mm * (dice.uniform(0.35, 1.0) if dice.random() < 0.8 else dice.uniform(1.0, 1.7))
        rows.append(
            (
                *ground.tris[tri],
                1 - u - v,
                u,
                v,
                s,
                dice.uniform(0.5, 1.4),
                big,
                *(dice.random() for _ in range(3)),
            )
        )
    data, mesh = np.array(rows).reshape(-1, 12), bpy.data.meshes.new("飞屑")
    mesh.vertices.add(len(data))
    for k in range(3):
        mesh.attributes.new(f"v{k}", "INT", "POINT").data.foreach_set("value", data[:, k].astype(np.int32))
    for k, key in enumerate(("w0", "w1", "w2", "s", "slow", "size")):
        mesh.attributes.new(key, "FLOAT", "POINT").data.foreach_set("value", data[:, 3 + k])
    mesh.attributes.new("luck", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", data[:, 9:12].ravel())
    turns = np.zeros((len(data), 3)) if what in ("方块", "光点") else np.ones((len(data), 3))
    mesh.attributes.new("turns", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", turns.ravel())
    made = bpy.data.objects.new(f"飞屑·{obj.name}", mesh)
    ctx.scene.collection.objects.link(made)
    return made


def follow(socket, control, key=AMOUNT):
    """Ties a value to the number on the empty."""
    socket.driver_remove("default_value" if hasattr(socket, "default_value") else "value")
    driver = socket.driver_add("default_value" if hasattr(socket, "default_value") else "value").driver
    driver.type = "AVERAGE"
    var = driver.variables.new()
    var.targets[0].id, var.targets[0].data_path = control, f'["{key}"]'


def controller(ctx, name, given, value, place):
    """The empty with the number: the one named, or a new one."""
    if given:
        found = bpy.data.objects.get(given)
        if found is None:
            raise ValueError(f"没有这个控制器：{given}")
        found.setdefault(AMOUNT, value) if hasattr(found, "setdefault") else None
        if AMOUNT not in found:
            found[AMOUNT] = value
        return found
    empty = bpy.data.objects.new(name, None)
    empty.empty_display_size, empty.location = 0.05, place
    empty[AMOUNT] = value
    empty.id_properties_ui(AMOUNT).update(min=0.0, max=1.0, description="前沿走到哪了；打关键帧用它")
    empty[MARK] = True
    ctx.scene.collection.objects.link(empty)
    return empty


def remember(objects):
    """Writes on the points where they stood, in the world."""
    for obj in objects:
        mesh, world = obj.data, np.array(obj.matrix_world)
        points = np.empty(3 * len(mesh.vertices))
        mesh.vertices.foreach_get("co", points)
        points = points.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
        old = mesh.attributes.get(REST)
        if old:
            mesh.attributes.remove(old)
        mesh.attributes.new(REST, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", points.ravel())


def _off(ctx, objects, mats):
    done, controls = 0, set()
    for mat in mats:
        for node in [n for n in mat.node_tree.nodes if n.get(MARK)]:
            socket = node.inputs["多少"]
            for curve in list(mat.node_tree.animation_data.drivers if mat.node_tree.animation_data else ()):
                if curve.data_path == socket.path_from_id("default_value"):
                    controls.add(curve.driver.variables[0].targets[0].id)
                    mat.node_tree.animation_data.drivers.remove(curve)
        with material_post.lifted(mat):
            done += behind.strip(mat, MARK)
        behind.together(objects, mat)
    behind.shared_ink(objects, MARK)
    for obj in objects:
        thick._clear(obj, MARK)
        if old := obj.data.attributes.get(REST):
            obj.data.attributes.remove(old)
    used = {
        t.id
        for tree in [m.node_tree for m in bpy.data.materials if m.node_tree]
        if tree.animation_data
        for c in tree.animation_data.drivers
        for v in c.driver.variables
        for t in v.targets
    }
    for control in controls - used - {None}:
        if control.get(MARK):
            bpy.data.objects.remove(control)
    return done


def _boxed(node, box):
    """Tells the node where a point is in the box, wherever the box goes.outputs"""
    if box:
        t = toon_nodes._Tree(node.id_data)
        t.put(node.inputs["盒里"], t.node("ShaderNodeTexCoord", object=box).outputs["Object"])


def _run(ctx, v):
    """One sweep, or two that share their number: the old goes where the new comes."""
    if not v["into"].strip():
        return _sweep(ctx, v)
    old = toon_ops._targets(ctx, v["objects"], ("MESH",))
    new = toon_ops._targets(ctx, v["into"], ("MESH",))
    if set(old) & set(new):
        raise ValueError("换上的和换下的不能是同一个物体")
    goes = _sweep(ctx, v, new)
    if v["remove"]:
        return _sweep(ctx, v | {"objects": v["into"]})
    comes = v | {"objects": v["into"], "materials": "", "appear": True, "bits": 0.35 * v["bits"]}
    comes = _sweep(ctx, comes | {"control": goes.outputs["control"]}, old)
    materials = goes.outputs["materials"] + comes.outputs["materials"]
    return Result(True, goes.message, goes.outputs | {"materials": materials})


def _sweep(ctx, v, also=()):
    ctx.view_layer.update()
    objects = toon_ops._targets(ctx, v["objects"], ("MESH",))
    mats = behind.chosen(objects, v["materials"], toon_ops._materials)
    if v["remove"]:
        done = _off(ctx, objects, mats)
        return Result(True, f"{done} 个材质去掉了前沿", {"removed": done})
    if not mats:
        raise ValueError("这些物体上没有材质，前沿没东西可接")
    kind = v["preset"]
    grain, ragged, wide, color, bright, what = KINDS[kind]
    _off(ctx, objects, mats)
    mm = real_size.mm(ctx, 1.0)
    remember(objects)
    spots = [Vector(p.vector) for o in objects for p in o.data.attributes[REST].data]
    spots += [o.matrix_world @ p.co for o in also for p in o.data.vertices]
    round_ = 0.0
    box = bpy.data.objects.get(v["inside"]) if v["inside"] else None
    if v["inside"] and box is None:
        raise ValueError(f"没有这个物体：{v['inside']}")
    if v["center"]:
        middle = bpy.data.objects.get(v["center"])
        if middle is None:
            raise ValueError(f"没有这个物体：{v['center']}")
        start, way, round_ = middle.matrix_world.translation.copy(), Vector((0, 0, 1)), 1.0
        far = [(p - start).length for p in spots]
    else:
        way = Vector(WAYS[v["way"]])
        far = [p.dot(way) for p in spots]
        start = way * min(far)
        far = [f - min(far) for f in far]
    long = max(max(far), mm)
    # A front rougher than the thing is long would eat it everywhere at once.
    fit = min(1.0, 0.45 * long / (ragged * mm)) * v["ragged"]
    color = eye_tears._linear(v["color"] or color)
    light = weave.key_light(ctx, v["light"])
    control = controller(
        ctx, f"前沿·{objects[0].name}", v["control"], v["amount"], sum(spots, Vector()) / len(spots)
    )
    how = {
        "起点": start,
        "方向": way,
        "圆": round_,
        "多长": long,
        "花纹": grain * mm * v["scale"],
        "参差": ragged * mm * fit,
        "边宽": wide * mm * v["edge"],
        "边的颜色": color,
        "边多亮": bright * v["glow"],
        "毫米": mm,
        "出现": float(v["appear"]),
        "画出来": float(v["drawn"]),
        "封口": float(v["cap"] and kind != "换装"),
        "盒": float(box is not None),
        "圆筒": float(v["tube"]),
    }
    if box:
        corner = (
            [abs(c) for c in np.abs(np.array(box.bound_box)).max(axis=0)] if box.type != "EMPTY" else None
        )
        how["盒半"] = corner or [box.empty_display_size] * 3
        how["盒缩"] = [abs(k) for k in box.matrix_world.to_scale()]
    for ink in behind.own_ink(objects, MARK) if kind in GONE else ():
        for node in behind.lay(ink, MARK, front_group(kind), kind, how | {"边多亮": 0.0, "封口": 0.0}):
            _boxed(node, box)
            follow(node.inputs["多少"], control)
    for mat in mats:
        for node in behind.lay(
            behind.apart(objects, mat, toon_ops._materials), MARK, front_group(kind), kind, how
        ):
            _boxed(node, box)
            follow(node.inputs["多少"], control)
            if light:
                t = toon_nodes._Tree(node.id_data)
                t.put(node.inputs["朝灯"], weave.towards(t, light))
    pad = ragged * mm * fit + 4 * wide * mm * v["edge"]
    if what and v["bits"] > 0 and not box:
        rise = BITS[what][1]
        shape, dice = _shape(ctx, what, color, bright * v["glow"] * 0.8), random.Random(v["seed"])

        def along(p):
            return (p - start).length if round_ else (p - start).dot(way)

        for obj in objects:
            made = _strew(ctx, obj, what, v["bits"], mm, dice, along)
            given = {
                "底下": obj,
                "样子": shape,
                "飞向": (0, 0, rise * mm),
                "多长": long,
                "垫": pad,
                "飞多久": max(0.35 * long, 60 * mm),
                "乱": 0.35 * rise * mm,
                "出现": float(v["appear"]),
            }
            thick.finish(ctx, obj, made, bits_group(), given, [], MARK)
            mod = made.modifiers[0]
            key = next(s.identifier for s in mod.node_group.interface.items_tree if s.name == "多少")
            follow(getattr(mod.properties.inputs, key), control)
        shape[MARK] = objects[0].name
    ctx.view_layer.update()
    return Result(
        True,
        f"{len(mats)} 个材质有了{kind}；给「{control.name}」的 {AMOUNT} 打关键帧"
        + real_size.note(ctx, objects),
        {"control": control.name, "materials": [m.name for m in mats]},
    )


REGISTRY.add(
    Operation(
        id="lookdev.front",
        label="消融、传送、变身",
        description="一条发光的边扫过物体：扫过的地方烧掉、散成花瓣、变成方块传走，或变成金、石头、冰。"
        "接在任何材质后面，不改原材质；走到哪只看控制器上的一个数，打关键帧用它",
        params=(
            Param("objects", "str", "物体名，逗号分隔；留空为选中的", default=""),
            Param("materials", "str", "只处理这些材质，逗号分隔；留空为全部", default=""),
            Param("preset", "enum", "哪种", default="燃烧消融", choices=tuple(KINDS)),
            Param("amount", "float", "走到哪了，0 没开始，1 走完", default=0.5, min=0.0, max=1.0),
            Param("way", "enum", "往哪边走", default="往上", choices=tuple(WAYS)),
            Param("center", "str", "从这个空物体往四周扩散；留空为按方向走", default=""),
            Param(
                "inside",
                "str",
                "只在这个盒子（方块、圆柱或空物体）里可见，移动它就显隐；留空不用",
                default="",
            ),
            Param("tube", "bool", "上面那个盒子当圆筒算", default=False),
            Param("cap", "bool", "切口封住，看上去是实心的", default=True),
            Param("appear", "bool", "反过来：扫过的地方才出现，用来切换成另一个东西", default=False),
            Param("into", "str", "换成什么：另一套衣服的物体名，逗号分隔；旧的退到哪新的长到哪", default=""),
            Param("control", "str", "跟别的物体共用这个控制器；留空为新建一个", default=""),
            Param("drawn", "bool", "赛璐璐画法：平涂两阶，边是一条干净的亮带", default=False),
            Param("color", "str", "边的颜色 #RRGGBB；留空为跟着 preset", default=""),
            Param("glow", "float", "边多亮", default=1.0, min=0.0, max=20.0),
            Param("edge", "float", "边多宽，倍数", default=1.0, min=0.0, max=20.0),
            Param("ragged", "float", "边多参差，倍数", default=1.0, min=0.0, max=20.0),
            Param("scale", "float", "花纹多大，倍数", default=1.0, min=0.01, max=100.0),
            Param("bits", "float", "飞出多少碎片，倍数；0 没有", default=1.0, min=0.0, max=10.0),
            Param("light", "str", "平涂时看哪盏灯；留空为最主要的", default=""),
            *thick._REST,
        ),
        run=_run,
    )
)
