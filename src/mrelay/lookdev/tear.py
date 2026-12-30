# SPDX-License-Identifier: GPL-3.0-only
"""Tights that tear: a hole with a rolled edge and a few threads across, and a ladder running from it.

Holes sit on the mesh at rest, so they go with the leg. How far each is torn is a dial that can be keyed.
"""

import math
import random

import bpy
from mathutils import Vector

from . import toon_nodes, wet

GROUP, VERSION = "MRelay 撕破", 1


def group():
    tree, new = toon_nodes._group(GROUP, "ShaderNodeTree", VERSION)
    if not new:
        return tree
    socket = toon_nodes._socket
    for name, value in (("中心", (0, 0, 0)), ("朝外", (0, -1, 0))):
        socket(tree, name, "NodeSocketVector", default=value)
    for name, value, high in (
        ("撕开", 1.0, 1.0),
        ("洞", 0.035, 1000.0),
        ("脱丝", 5.0, 50.0),
        ("毫米", 0.001, 1000.0),
    ):
        socket(tree, name, "NodeSocketFloat", default=value, low=0.0, high=high)
    for name in ("剩多少", "卷边", "高"):
        socket(tree, name, "NodeSocketFloat", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i, m, vec = t.node("NodeGroupInput").outputs, t.math, t.vec
    place = t.node("ShaderNodeAttribute", attribute_name=wet.PLACE).outputs["Vector"]
    off = vec("SUBTRACT", place, i["中心"])
    side = vec("NORMALIZE", vec("CROSS_PRODUCT", (0.0, 0.0, 1.0), i["朝外"]))
    across, out = vec("DOT_PRODUCT", off, side), vec("DOT_PRODUCT", off, i["朝外"])
    up = t.node("ShaderNodeSeparateXYZ", {0: off}).outputs[2]
    size = m("MAXIMUM", m("MULTIPLY", m("MULTIPLY", i["洞"], 0.5), i["撕开"]), 1e-9)
    here = m(
        "GREATER_THAN", m("MULTIPLY", i["撕开"], m("GREATER_THAN", out, m("MULTIPLY", i["洞"], -1.5))), 0.0
    )
    grain = vec("SCALE", place, m("DIVIDE", 1.0, m("MAXIMUM", i["洞"], 1e-9)))
    rag = t.node("ShaderNodeTexNoise", {"Vector": grain, "Scale": 2.2, "Detail": 3.0}).outputs["Factor"]
    # The hole: wider than tall, with a ragged line.
    a, b = m("DIVIDE", across, size), m("DIVIDE", up, m("MULTIPLY", size, 0.8))
    far = m("SQRT", m("ADD", m("MULTIPLY", a, a), m("MULTIPLY", b, b)))
    far = m("MULTIPLY_ADD", m("SUBTRACT", rag, 0.5), 1.3, far)
    gone = t.step(far, 1.0, 0.94)
    # Threads left across it: more near the edge than in the middle.
    row = m("DIVIDE", up, m("MULTIPLY", i["毫米"], 2.2))
    luck = t.node("ShaderNodeTexWhiteNoise", {"W": m("FLOOR", row)}, noise_dimensions="1D").outputs["Value"]
    wave = m("MULTIPLY", m("SINE", m("MULTIPLY_ADD", a, 2.5, m("MULTIPLY", luck, 20.0))), 0.25)
    line = m("ABSOLUTE", m("SUBTRACT", m("FRACT", m("ADD", row, wave)), 0.5))
    kept = m("MULTIPLY", m("LESS_THAN", line, 0.09), m("LESS_THAN", luck, m("MULTIPLY", far, 0.45)))
    gone = m("MULTIPLY", gone, m("SUBTRACT", 1.0, kept))
    # The ladder: a narrow lane up and down from the hole, only its rungs left.
    run = m("MULTIPLY", size, i["脱丝"])
    end = m("DIVIDE", m("ABSOLUTE", up), m("MAXIMUM", run, 1e-9))
    wide = m("MULTIPLY", m("MULTIPLY", i["毫米"], 4.5), m("SUBTRACT", 1.0, m("MULTIPLY", end, end)))
    lane = m("DIVIDE", m("ABSOLUTE", m("ADD", across, m("MULTIPLY", size, 0.25))), m("MAXIMUM", wide, 1e-9))
    lane_in = m("MULTIPLY", t.step(lane, 1.0, 0.85), m("LESS_THAN", end, 1.0))
    rung = m("ABSOLUTE", m("SUBTRACT", m("FRACT", m("DIVIDE", up, m("MULTIPLY", i["毫米"], 1.8))), 0.5))
    lane_gone = m("MULTIPLY", lane_in, m("GREATER_THAN", rung, 0.16))
    gone = m("MULTIPLY", m("MAXIMUM", gone, m("MULTIPLY", lane_gone, 0.92)), here)
    # What was in the hole is rolled up round it.
    roll = m("MULTIPLY", t.step(far, 0.94, 1.02), t.step(far, 1.22, 1.06))
    lips = m("MULTIPLY", t.step(lane, 0.85, 1.0), t.step(lane, 1.5, 1.1))
    roll = m("MAXIMUM", roll, m("MULTIPLY", m("MULTIPLY", lips, m("LESS_THAN", end, 1.0)), 0.6))
    roll = m("MULTIPLY", roll, here)
    t.node("NodeGroupOutput", {0: m("SUBTRACT", 1.0, gone), 1: m("MULTIPLY", roll, 0.35), 2: roll})
    return tree


def nodes(t, holes, unit):
    """{what is left of the cloth, how much thicker its edge is, its normal} for all the holes together."""
    m, left, edge, tall = t.math, 1.0, 0.0, 0.0
    for where, outward, size, ladder in holes:
        given = {"中心": where, "朝外": outward, "洞": size, "脱丝": ladder, "毫米": unit}
        node = t.node("ShaderNodeGroup", given, node_tree=group())
        node.label = "撕破"
        left = m("MULTIPLY", left, node.outputs[0])
        edge, tall = m("MAXIMUM", edge, node.outputs[1]), m("MAXIMUM", tall, node.outputs[2])
    bump = t.node(
        "ShaderNodeBump", {"Height": m("MULTIPLY", tall, 0.8 * unit), "Distance": 1.0, "Strength": 1.0}
    )
    return {"剩多少": left, "卷边": edge, "Normal": bump.outputs[0]}


def places(ctx, objects, count, size, names, seed):
    """[(where at rest, which way is out, how big, how long the ladder)] on the points of the meshes."""
    from . import real_size

    size, dice = real_size.mm(ctx, size), random.Random(seed)
    names = [n.strip() for n in names.replace("，", ",").split(",") if n.strip()]
    if missing := [n for n in names if n not in bpy.data.objects]:
        raise ValueError(f"没有这些物体：{'、'.join(missing)}")
    if not count and not names:
        return []
    ctx.view_layer.update()  # an empty that was only just put there still says it is at the origin
    points = []
    for obj in objects:
        turn = obj.matrix_world.to_3x3().inverted_safe().transposed()
        for point in obj.data.vertices:
            out = (turn @ point.normal).normalized()
            if abs(out.z) < 0.7:
                points.append((obj.matrix_world @ point.co, out))
    if not points:
        raise ValueError("没有竖着的面可以撕")
    chosen = []
    for name in names:
        spot = bpy.data.objects[name].matrix_world.translation
        chosen.append(min(points, key=lambda p: (p[0] - spot).length_squared))
    for _ in range(400):
        if len(chosen) >= max(count, len(names)):
            break
        one = dice.choice(points)
        if all((one[0] - other[0]).length > 2.5 * size for other in chosen):
            chosen.append(one)
    out = []
    for k, (where, way) in enumerate(chosen):
        flat = Vector((way.x, way.y, 0)).normalized()
        big = size * (1.0 if k == 0 else dice.uniform(0.35, 0.9))
        out.append((tuple(where), tuple(flat), big, dice.uniform(3.0, 7.0) if math.isfinite(big) else 0.0))
    return out
