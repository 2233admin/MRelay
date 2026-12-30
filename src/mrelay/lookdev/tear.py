# SPDX-License-Identifier: GPL-3.0-only
"""Tights that tear: a hole with a rolled edge and a few threads across, and a ladder running from it.

Holes sit on the mesh at rest, so they go with the leg. How far each is torn is a dial that can be keyed.
"""

import math
import random

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import toon_nodes, wet

GROUP, VERSION = "MRelay 撕破", 5
RIP = "mrelay_rip"  # how often a hand has torn the cloth so far, on the cloth itself; between, it is tearing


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
        ("细缝", 0.0, 1.0),
        ("半径", 1e3, 1e6),
    ):
        socket(tree, name, "NodeSocketFloat", default=value, low=0.0, high=high)
    for name in ("剩多少", "卷边", "高", "鼓起", "压着", "横线"):
        socket(tree, name, "NodeSocketFloat", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i, m, vec = t.node("NodeGroupInput").outputs, t.math, t.vec
    place = t.node("ShaderNodeAttribute", attribute_name=wet.PLACE).outputs["Vector"]
    off = vec("SUBTRACT", place, i["中心"])
    side = vec("NORMALIZE", vec("CROSS_PRODUCT", (0.0, 0.0, 1.0), i["朝外"]))
    across, out = vec("DOT_PRODUCT", off, side), vec("DOT_PRODUCT", off, i["朝外"])
    up = t.node("ShaderNodeSeparateXYZ", {0: off}).outputs[2]
    # A leg is round: measured along its skin, or a hole would smear out where it turns away.
    deep = m("ADD", out, i["半径"])
    away = m("SQRT", m("ADD", m("MULTIPLY", across, across), m("MULTIPLY", deep, deep)))
    across = m("MULTIPLY", m("ARCTAN2", across, deep), i["半径"])
    size = m("MAXIMUM", m("MULTIPLY", m("MULTIPLY", i["洞"], 0.5), i["撕开"]), 1e-9)
    here = m(
        "GREATER_THAN", m("MULTIPLY", i["撕开"], m("LESS_THAN", away, m("MULTIPLY", i["半径"], 1.7))), 0.0
    )
    grain = vec("SCALE", place, m("DIVIDE", 1.0, m("MAXIMUM", i["洞"], 1e-9)))
    rag = t.node("ShaderNodeTexNoise", {"Vector": grain, "Scale": 2.2, "Detail": 1.5}).outputs["Factor"]
    # The hole runs along the leg, for that way the stitches let go of each other. Smaller ones lie in line.
    # A fresh rip is only a slit: narrow, alone, without ladders.
    slit = i["细缝"]
    a = m("DIVIDE", m("DIVIDE", across, size), m("MULTIPLY_ADD", slit, -0.6, 1.0))
    b = m("DIVIDE", up, size)

    def oval(x, y, wide, tall):
        x, y = m("DIVIDE", m("SUBTRACT", a, x), wide), m("DIVIDE", m("SUBTRACT", b, y), tall)
        return m("SQRT", m("ADD", m("MULTIPLY", x, x), m("MULTIPLY", y, y)))

    far = oval(0.0, 0.0, 0.72, 1.15)
    for x, y, wide, tall in ((-0.18, 1.75, 0.3, 0.5), (0.1, -1.9, 0.36, 0.62), (0.22, 2.75, 0.17, 0.3)):
        far = m("SMOOTH_MIN", far, m("MULTIPLY_ADD", slit, 3.0, oval(x, y, wide, tall)), 0.12)
    far = m("MULTIPLY_ADD", m("SUBTRACT", rag, 0.5), 0.7, far)
    gone = t.step(far, 1.0, 0.96)
    # Threads left across it: they were pushed aside when it opened, so they bow round it from side to side.
    x = m("DIVIDE", a, 0.72)
    arch = m("SQRT", m("MAXIMUM", m("SUBTRACT", 1.0, m("MULTIPLY", m("MULTIPLY", x, x), 0.7)), 0.05))
    arc = m(
        "DIVIDE", m("ABSOLUTE", m("MULTIPLY_ADD", m("SUBTRACT", rag, 0.5), 0.25, m("DIVIDE", b, 1.15))), arch
    )
    arc = m("MULTIPLY", m("MULTIPLY", arc, arc), 12.0)
    own = m("MULTIPLY_ADD", m("SIGN", b), 37.0, m("FLOOR", arc))
    luck = t.node("ShaderNodeTexWhiteNoise", {"W": own}, noise_dimensions="1D").outputs["Value"]
    line = m("ABSOLUTE", m("SUBTRACT", m("FRACT", arc), 0.5))
    left_ = m("MULTIPLY_ADD", arc, 0.07, -0.08)
    kept = m(
        "MULTIPLY", m("LESS_THAN", line, m("MULTIPLY_ADD", luck, 0.12, 0.05)), m("LESS_THAN", luck, left_)
    )
    gone = m("MULTIPLY", gone, m("SUBTRACT", 1.0, m("MULTIPLY", kept, 0.8)))
    # Ladders: lanes side by side, each as long as its luck, narrow to a point.
    lane_at = m("DIVIDE", across, m("MULTIPLY", i["毫米"], 7.0))
    bend = m("MULTIPLY", m("SINE", m("DIVIDE", up, m("MULTIPLY", i["毫米"], 43.0))), 0.16)
    lane_at = m("ADD", lane_at, bend)
    which = m("MULTIPLY_ADD", m("SIGN", up), 57.0, m("FLOOR", lane_at))
    fate = t.node("ShaderNodeTexWhiteNoise", {"W": which}, noise_dimensions="1D").outputs["Value"]
    run = m("MULTIPLY", m("MULTIPLY", size, i["脱丝"]), m("MULTIPLY_ADD", fate, 1.5, 0.25))
    end = m("DIVIDE", m("ABSOLUTE", up), m("MAXIMUM", run, 1e-9))
    wide = m(
        "MULTIPLY", m("SQRT", m("MAXIMUM", m("SUBTRACT", 1.0, end), 0.0)), m("MULTIPLY_ADD", fate, 0.35, 0.6)
    )
    lane = m("MULTIPLY", m("ABSOLUTE", m("SUBTRACT", m("FRACT", lane_at), 0.5)), 2.0)
    lane = m("DIVIDE", lane, m("MAXIMUM", wide, 1e-6))
    under = m("LESS_THAN", m("ABSOLUTE", a), 1.8)  # they start from the hole and from its shoulders
    lane_in = m("MULTIPLY", t.step(lane, 1.0, 0.86), m("MULTIPLY", m("LESS_THAN", end, 1.0), under))
    # In a lane one gap follows another. The rungs between them are pushed together and bow round each gap.
    beat = m(
        "MULTIPLY_ADD",
        fate,
        9.0,
        m("DIVIDE", up, m("MULTIPLY", i["毫米"], m("MULTIPLY_ADD", fate, 7.0, 6.0))),
    )
    big = t.node(
        "ShaderNodeTexWhiteNoise",
        {"W": m("MULTIPLY_ADD", which, 31.0, m("FLOOR", beat))},
        noise_dimensions="1D",
    )
    big = big.outputs["Value"]
    # No thread lies quite as the next: they sway, and some have gone.
    loose = {"Vector": vec("SCALE", place, m("DIVIDE", 0.16, i["毫米"])), "Scale": 1.0, "Detail": 2.0}
    loose = m("SUBTRACT", t.node("ShaderNodeTexNoise", loose).outputs["Factor"], 0.5)
    q = m("MULTIPLY_ADD", m("SUBTRACT", m("FRACT", beat), 0.5), 2.0, m("MULTIPLY", loose, 0.45))
    bow = m("SQRT", m("MAXIMUM", m("SUBTRACT", 1.0, m("MULTIPLY", m("MULTIPLY", lane, lane), 0.8)), 0.05))
    s = m("DIVIDE", m("ABSOLUTE", q), bow)
    rung = m("MULTIPLY", s, 9.0)
    held = t.node(
        "ShaderNodeTexWhiteNoise",
        {"W": m("MULTIPLY_ADD", big, 91.0, m("FLOOR", rung))},
        noise_dimensions="1D",
    )
    line = m("ABSOLUTE", m("SUBTRACT", m("FRACT", rung), 0.5))
    # How wide open this gap is: some are bare, in others every rung still stands.
    stays = m(
        "MAXIMUM", m("GREATER_THAN", s, m("MULTIPLY", big, 0.85)), m("LESS_THAN", held.outputs["Value"], 0.12)
    )
    rungs = m("MULTIPLY", m("LESS_THAN", line, m("MULTIPLY_ADD", held.outputs["Value"], 0.13, 0.05)), stays)
    rungs = m("MULTIPLY", rungs, m("LESS_THAN", held.outputs["Value"], 0.72))
    lane_gone = m("MULTIPLY", lane_in, m("SUBTRACT", 1.0, m("MULTIPLY", rungs, 0.85)))
    # All round it the cloth is overstretched: whole columns stand, others are thin, in fine upright stripes.
    fine = t.node(
        "ShaderNodeCombineXYZ",
        {0: m("DIVIDE", across, i["毫米"]), 1: m("DIVIDE", up, m("MULTIPLY", i["毫米"], 70.0))},
    )
    stripe = t.node("ShaderNodeTexNoise", {"Vector": fine.outputs[0], "Scale": 0.9, "Detail": 2.0}).outputs[
        "Factor"
    ]
    reach = m(
        "DIVIDE", m("ABSOLUTE", up), m("MAXIMUM", m("MULTIPLY", m("MULTIPLY", size, i["脱丝"]), 0.75), 1e-9)
    )
    pulled = m("MULTIPLY", t.step(m("ABSOLUTE", a), 2.6, 1.2), t.step(reach, 1.0, 0.25))
    thin = m("MULTIPLY", m("MULTIPLY", pulled, t.step(stripe, 0.4, 0.6)), 0.8)
    gone = m("MAXIMUM", m("MAXIMUM", gone, m("MULTIPLY", lane_gone, 0.97)), thin)
    gone = m("MULTIPLY", gone, here)
    # What was in the hole is rolled up round it.
    roll = m("MULTIPLY", t.step(far, 0.965, 1.0), t.step(far, 1.035, 1.005))
    lips = m("MULTIPLY", t.step(lane, 0.85, 1.0), t.step(lane, 1.5, 1.1))
    roll = m(
        "MAXIMUM",
        roll,
        m("MULTIPLY", m("MULTIPLY", m("MULTIPLY", lips, under), m("LESS_THAN", end, 1.0)), 0.35),
    )
    # Rolled up thick in one place, a bare thread in the next.
    thick = t.node("ShaderNodeTexNoise", {"Vector": grain, "Scale": 3.1, "Detail": 2.0}).outputs["Factor"]
    roll = m("MULTIPLY", m("MULTIPLY", roll, here), m("MULTIPLY_ADD", t.step(thick, 0.35, 0.7), 0.85, 0.15))
    threads = m(
        "MULTIPLY",
        m(
            "MAXIMUM",
            m("MULTIPLY", m("MULTIPLY", rungs, lane_in), m("GREATER_THAN", far, 1.0)),
            m("MULTIPLY", kept, m("LESS_THAN", far, 1.0)),
        ),
        here,
    )
    # What sprang back lies in small creases round the leg, above the hole and below it.
    crease = t.node(
        "ShaderNodeTexNoise",
        {
            "Vector": t.node(
                "ShaderNodeCombineXYZ", {0: m("MULTIPLY", a, 0.35), 1: m("MULTIPLY", b, 5.0)}
            ).outputs[0],
            "Scale": 1.6,
            "Detail": 2.0,
        },
    ).outputs["Factor"]
    crease = m("SUBTRACT", 1.0, m("ABSOLUTE", m("MULTIPLY_ADD", crease, 6.0, -3.0)), clamp=True)
    past = m("SUBTRACT", m("ABSOLUTE", b), 1.1)
    past = m("MULTIPLY", t.step(past, -0.1, 0.1), t.step(past, 1.5, 0.3))
    crease = m(
        "MULTIPLY", m("MULTIPLY", crease, past), m("MULTIPLY", t.step(m("ABSOLUTE", a), 2.2, 0.8), here)
    )
    # The cloth pinches: what is bare swells out of the hole, steep at the rim, and lies in the shade of it.
    inner = m("MAXIMUM", m("SUBTRACT", 1.0, m("MULTIPLY", far, far)), 0.0)
    swell = m("MULTIPLY", m("POWER", inner, 0.4), here)
    hem = m("MULTIPLY", t.step(far, 0.84, 0.99), m("LESS_THAN", far, 1.05))
    lane_hem = m(
        "MULTIPLY",
        m("MULTIPLY", t.step(lane, 0.3, 1.0), lane_in),
        m("MULTIPLY", m("GREATER_THAN", far, 1.0), 0.5),
    )
    hem = m("MULTIPLY", m("MAXIMUM", hem, lane_hem), here)
    out_ = {
        0: m("SUBTRACT", 1.0, gone),
        1: m("MULTIPLY", roll, 0.24),
        2: m("MAXIMUM", roll, m("MULTIPLY", crease, 0.7)),
        3: swell,
        4: hem,
        5: m("MULTIPLY", threads, 0.8),
    }
    t.node("NodeGroupOutput", out_)
    return tree


def nodes(t, holes, unit, rip=None):
    """What is left of the cloth, how thick its edge is, its normal; the normal and shade of the skin."""
    m, left, edge, tall, swell, hem, lone = t.math, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0
    holes = [(*hole, None) for hole in holes]
    if rip:
        times = t.node("ShaderNodeAttribute", attribute_name=RIP).outputs["Factor"]
        more = m("MAXIMUM", m("SUBTRACT", times, 1.0), 0.0)
        # The first time it is a slit. Each time after that it gets larger and longer.
        slit = m("MAXIMUM", m("SUBTRACT", 1.0, more), 0.0)
        own = {"撕开": m("MULTIPLY_ADD", more, 0.5, m("MINIMUM", times, 1.0)), "细缝": slit}
        own["脱丝"] = m("MULTIPLY", rip[3], m("SUBTRACT", 1.0, m("MULTIPLY", slit, 0.9)))
        # So does a hole that was there before, if it is the edge of that one the hand has hold of.
        held = [
            math.exp(-(((Vector(hole[0]) - Vector(rip[0])).length / (1.2 * hole[2])) ** 2)) for hole in holes
        ]
        holes = [
            (*hole[:5], {"撕开": m("MULTIPLY_ADD", times, 0.5 * near, 1.0)} if near > 0.05 else None)
            for hole, near in zip(holes, held, strict=True)
        ]
        if max(held, default=0) < 0.3:
            holes.append((*rip, own))
    for where, outward, size, ladder, round_, extra in holes:
        given = {"中心": where, "朝外": outward, "洞": size, "脱丝": ladder, "毫米": unit, "半径": round_} | (
            extra or {}
        )
        node = t.node("ShaderNodeGroup", given, node_tree=group())
        node.label = "撕破"
        left = m("MULTIPLY", left, node.outputs[0])
        edge, tall = m("MAXIMUM", edge, node.outputs[1]), m("MAXIMUM", tall, node.outputs[2])
        swell = m("MAXIMUM", swell, m("MULTIPLY", node.outputs[3], min(0.09 * size, 3.5 * unit)))
        hem = m("MAXIMUM", hem, node.outputs[4])
        lone = m("MAXIMUM", lone, node.outputs[5])

    def bump(height):
        return t.node("ShaderNodeBump", {"Height": height, "Distance": 1.0, "Strength": 1.0}).outputs[0]

    shade, skin = m("SUBTRACT", 1.0, m("MULTIPLY", hem, 0.26)), bump(swell)
    roll = bump(m("MULTIPLY", tall, 0.8 * unit))
    return {
        "剩多少": left,
        "卷边": edge,
        "横线": lone,
        "Normal": roll,
        "皮肤": skin,
        "压影": shade,
    }


def girth(tree, where, out):
    """How round the limb is there: half the way through it to the other side; flat if there is none."""
    where, out = Vector(where), Vector(out)
    through = tree.ray_cast(where - out * 1e-4, -out)[3]
    return max(through / 2, 1e-4) if through else 1e3


def limb(objects):
    """The meshes as they are at rest in the world, to look through."""
    points, faces = [], []
    for obj in objects:
        first = len(points)
        points += [obj.matrix_world @ v.co for v in obj.data.vertices]
        faces += [[v + first for v in f.vertices] for f in obj.data.polygons]
    return BVHTree.FromPolygons(points, faces)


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
    out, body = [], limb(objects)
    for k, (where, way) in enumerate(chosen):
        flat = Vector((way.x, way.y, 0)).normalized()
        big = size * (1.0 if k == 0 else dice.uniform(0.35, 0.9))
        ladder = dice.uniform(3.0, 7.0) if math.isfinite(big) else 0.0
        out.append((tuple(where), tuple(flat), big, ladder, girth(body, where, flat)))
    return out
