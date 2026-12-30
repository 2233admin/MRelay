# SPDX-License-Identifier: GPL-3.0-only
"""Strands of something thick between two things: they stretch, sag, thin out and at last break.

Each end is tied to a triangle, so both things may move and bend. Nothing is simulated or remembered from
frame to frame: how a strand looks follows from how far apart its ends are now, so any frame can be rendered
by itself, and going back joins what was broken.
"""

import math
import random

import bpy
import numpy as np
from mathutils import Vector

from ..core.ops import REGISTRY, Operation, Param, Result
from . import real_size, stuff, thick, toon_nodes

GROUP, VERSION = "MRelay 拉丝", 2
STUFF = {  # how thick at the root, how far it goes before it breaks: mm; its sag; how thin in the middle
    "酸奶": (2.6, 60.0, 0.10, 0.30),
    "希腊酸奶": (3.2, 28.0, 0.06, 0.4),
    "稀酸奶": (1.8, 45.0, 0.08, 0.26),
    "蜂蜜": (2.2, 190.0, 0.04, 0.32),
    "粘液": (2.4, 150.0, 0.16, 0.22),
    "巧克力酱": (2.2, 80.0, 0.08, 0.30),
}
ALONG = 28


def group():
    tree, new = toon_nodes._group(GROUP, "GeometryNodeTree", VERSION)
    if not new:
        return tree
    socket = toon_nodes._socket
    socket(tree, "Geometry", "NodeSocketGeometry")
    for name in ("底下", "上面"):
        socket(tree, name, "NodeSocketObject")
    for name, value in (("多少", 1.0), ("拉多长断", 0.1), ("垂", 0.1), ("中间多细", 0.3)):
        socket(tree, name, "NodeSocketFloat", default=value, low=0.0, high=1e6)
    socket(tree, "料", "NodeSocketMaterial")
    socket(tree, "Geometry", "NodeSocketGeometry", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i, m, vec = t.node("NodeGroupInput").outputs, t.math, t.vec

    def own(name):
        return t.node("GeometryNodeInputNamedAttribute", {0: name}, data_type="FLOAT").outputs[0]

    low, out_low = thick.seat(t, i["底下"])
    high, out_high = thick.seat(t, i["上面"], "b")
    way = vec("SUBTRACT", high, low)
    far = vec("LENGTH", way)
    s, root = own("s"), own("radius")  # s: 0 below, 1 above
    limit = m("MAXIMUM", m("MULTIPLY", i["拉多长断"], own("tough")), 1e-9)
    drawn = m("DIVIDE", far, limit)
    broken = t.step(drawn, 1.0, 1.12)
    bow = m("MULTIPLY", m("MULTIPLY", s, m("SUBTRACT", 1.0, s)), 4.0)

    # Whole: from root to root, leaving each along its surface's own way out, sagging where it is slack.
    slack = m("MULTIPLY", m("MULTIPLY", far, i["垂"]), m("MAXIMUM", m("SUBTRACT", 1.2, drawn), 0.05))
    line = vec("ADD", low, vec("SCALE", way, s))
    line = vec(
        "ADD",
        line,
        t.node("ShaderNodeCombineXYZ", {2: m("MULTIPLY", m("MULTIPLY", bow, slack), -1.0)}).outputs[0],
    )
    lean = m("MULTIPLY", far, 0.18)
    near_low = m("MULTIPLY", s, m("POWER", m("SUBTRACT", 1.0, s), 3.0))
    near_high = m("MULTIPLY", m("SUBTRACT", 1.0, s), m("POWER", s, 3.0))
    line = vec("ADD", line, vec("SCALE", vec("NORMALIZE", out_low), m("MULTIPLY", near_low, lean)))
    line = vec("ADD", line, vec("SCALE", vec("NORMALIZE", out_high), m("MULTIPLY", near_high, lean)))
    # Broken: the upper part hangs straight down and draws back up, the lower one sinks into its root.
    upper = m("GREATER_THAN", s, 0.4)
    after = m("SUBTRACT", drawn, 1.0)
    hang = m("DIVIDE", m("MULTIPLY", limit, 0.42), m("MULTIPLY_ADD", after, 3.0, 1.0))
    part = m("DIVIDE", m("SUBTRACT", 1.0, s), 0.6)
    down = t.node("ShaderNodeCombineXYZ", {2: m("MULTIPLY", m("MULTIPLY", part, hang), -1.0)}).outputs[0]
    hung = vec("ADD", high, down)
    stump = m("MULTIPLY", m("DIVIDE", s, 0.4), m("MULTIPLY", root, 2.2))
    left = vec("ADD", low, vec("SCALE", vec("NORMALIZE", out_low), stump))
    place = t.either(broken, line, t.either(upper, left, hung))

    # The same stuff on a longer way is thinner; at its roots it spreads out.
    thin = m("DIVIDE", i["中间多细"], m("SQRT", m("MAXIMUM", drawn, 0.12)))
    thin = m(
        "MULTIPLY", m("MINIMUM", thin, 0.9), m("MULTIPLY_ADD", own("beads"), m("MULTIPLY", drawn, 0.8), 1.0)
    )
    end = m("MINIMUM", m("MULTIPLY", s, far), m("MULTIPLY", m("SUBTRACT", 1.0, s), far))
    flare = m("EXPONENT", m("DIVIDE", end, m("MULTIPLY", root, -1.6)))
    size = m("MULTIPLY", root, m("ADD", thin, m("MULTIPLY", flare, 1.5)))
    # A drop gathers at the end that hangs.
    tip = m("DIVIDE", m("SUBTRACT", part, 0.86), 0.11)
    drop = m("EXPONENT", m("MULTIPLY", m("MULTIPLY", tip, tip), -1.0))
    close = m("SQRT", m("MAXIMUM", m("MULTIPLY", m("SUBTRACT", 1.0, part), 12.0), 0.0))
    top = m("EXPONENT", m("DIVIDE", m("MULTIPLY", part, hang), m("MULTIPLY", root, -1.6)))
    hung = m("ADD", m("MULTIPLY_ADD", drop, 1.05, 0.2), m("MULTIPLY", top, 1.5))
    hung = m("MULTIPLY", hung, m("MINIMUM", close, 1.0))
    dome = m("MULTIPLY", m("SQRT", m("MAXIMUM", m("SUBTRACT", 1.0, m("DIVIDE", s, 0.4)), 0.0)), 2.2)
    kept = t.node("ShaderNodeMix", {0: upper, 2: dome, 3: hung}).outputs[0]
    size = t.node("ShaderNodeMix", {0: broken, 2: size, 3: m("MULTIPLY", root, kept)}).outputs[0]
    size = m("MULTIPLY", size, m("LESS_THAN", own("luck"), i["多少"]))

    points = t.node("GeometryNodeSetPosition", {"Geometry": i["Geometry"], "Position": place}).outputs[0]
    # Torn in two at one place, or a hair would still join them.
    cut = m("MULTIPLY", m("GREATER_THAN", broken, 0.5), m("COMPARE", s, 0.4, 0.75 / ALONG))
    gone = m("MAXIMUM", cut, m("LESS_THAN", own("luck"), 0.0))
    points = t.node("GeometryNodeDeleteGeometry", {0: points, 1: gone}, domain="EDGE").outputs[0]
    size = m("MAXIMUM", size, 0.0)
    kept = t.node(
        "GeometryNodeStoreNamedAttribute", {"Geometry": points, "Name": "fat", "Value": size}
    ).outputs[0]
    curve = t.node("GeometryNodeMeshToCurve", {0: kept}).outputs[0]
    ring = t.node("GeometryNodeCurvePrimitiveCircle", {"Resolution": 14, "Radius": 1.0}).outputs[0]
    given = {"Curve": curve, "Profile Curve": ring, "Scale": own("fat"), "Fill Caps": True}
    body = t.node("GeometryNodeCurveToMesh", given).outputs[0]
    deep = m("MULTIPLY", own("fat"), 2.0)
    given = {"Geometry": body, "Name": stuff.DEEP, "Value": deep}
    body = t.node("GeometryNodeStoreNamedAttribute", given).outputs[0]
    body = t.node("GeometryNodeMergeByDistance", {"Geometry": body, "Distance": 1e-7}).outputs[0]
    body = t.node("GeometryNodeSetShadeSmooth", {0: body}).outputs[0]
    t.node(
        "NodeGroupOutput", {0: t.node("GeometryNodeSetMaterial", {0: body, "Material": i["料"]}).outputs[0]}
    )
    return tree


def _between(below, above, spots, count, reach, dice):
    """Pairs of places, one on each thing, that lie near each other: there the stuff joins them."""
    pairs = []
    if spots:
        starts = [below.at(s)[0] for s in spots]
    else:
        middle = sum(above.points, Vector()) / len(above.points)
        near = [above.at(below.at(middle)[0])[0]]
        starts = [below.at(near[0])[0]]
    for _ in range(count * 20):
        if len(pairs) >= count:
            break
        far, turn = reach * math.sqrt(dice.random()), dice.uniform(0, math.tau)
        start = dice.choice(starts) + Vector((far * math.cos(turn), far * math.sin(turn), 0))
        low = below.at(start)
        high = above.at(low[0] + Vector([dice.gauss(0, 0.2 * reach) for _ in range(3)]))
        if all((low[0] - p[0][0]).length > 0.12 * reach for p in pairs):
            pairs.append((low, high))
    return pairs


def _run(ctx, v):
    objects, over = thick._start(ctx, v)
    if over:
        return over
    above = bpy.data.objects.get(v["to"])
    if above is None or above.type != "MESH":
        raise ValueError(f"没有这个网格物体：{v['to'] or '（to 是空的）'}")
    if len(objects) != 1 or above in objects:
        raise ValueError("一次连两样东西：objects 写下面那个，to 写上面那个")
    mm, dice, below = real_size.mm(ctx, 1.0), random.Random(v["seed"]), objects[0]
    root, long, sag, thin = STUFF[v["preset"]]
    names = [n.strip() for n in v["at"].replace("，", ",").split(",") if n.strip()]
    if missing := [n for n in names if n not in bpy.data.objects]:
        raise ValueError(f"没有这些物体：{'、'.join(missing)}")
    spots = [bpy.data.objects[n].matrix_world.translation.copy() for n in names]
    grounds = thick._Ground(ctx, below), thick._Ground(ctx, above)
    rows, edges = [], []
    for low, high in _between(*grounds, spots, v["count"], v["reach"] * mm, dice):
        ends = [(*g.tris[h[2]], *g.weights(h[0], h[2])) for g, h in zip(grounds, (low, high), strict=True)]
        radius = root * mm * dice.uniform(0.45, 1.2) * v["thick"]
        tough, luck, beat = dice.uniform(0.55, 1.15), dice.uniform(0.001, 0.999), dice.uniform(0, 9)
        for k in range(ALONG + 1):
            s = k / ALONG
            bead = 0.5 * math.sin(s * 17 + beat) * math.sin(s * 7.3 + 2 * beat) if 0.1 < s < 0.9 else 0.0
            if k:
                edges.append((len(rows) - 1, len(rows)))
            rows.append((*ends[0], *ends[1], s, radius, tough, luck, bead))
    data, mesh = np.array(rows), bpy.data.meshes.new("拉丝")
    mesh.from_pydata([(0, 0, 0)] * len(data), edges, [])
    names = ("v0", "v1", "v2", "w0", "w1", "w2")
    for k, key in enumerate((*names, *("b" + n for n in names), "s", "radius", "tough", "luck", "beads")):
        whole = key.lstrip("b").startswith("v") and key != "beads"
        layer = mesh.attributes.new(key, "INT" if whole else "FLOAT", "POINT").data
        layer.foreach_set("value", data[:, k].astype(np.int32) if whole else data[:, k])
    made = bpy.data.objects.new(f"{v['preset']}丝·{below.name}", mesh)
    ctx.scene.collection.objects.link(made)
    mat = stuff.of(ctx, v["preset"], v)
    given = {"底下": below, "上面": above, "多少": v["amount"], "垂": sag, "中间多细": thin, "料": mat}
    given["拉多长断"] = (v["long"] or long) * mm
    thick.finish(ctx, below, made, group(), given, [mat])
    return Result(True, f"{made.name}{real_size.note(ctx, objects)}", {"objects": [made.name]})


REGISTRY.add(
    Operation(
        id="lookdev.strands",
        label="拉丝",
        description="两样东西之间拉出酸奶、蜂蜜、粘液、巧克力酱的丝：离得越远越细，太远就断，断头缩成一滴挂着。"
        "给两样东西打动画就行，丝自己跟着变",
        params=(
            Param("objects", "str", "下面那样东西；留空为选中的", default=""),
            Param("to", "str", "上面那样东西，比如勺子", default=""),
            Param(
                "at", "str", "丝从这些空物体附近长出来，逗号分隔；留空为两样东西挨得最近的地方", default=""
            ),
            Param("preset", "enum", "什么料", default="酸奶", choices=tuple(STUFF)),
            Param("count", "int", "几根", default=9, min=1, max=300),
            Param("reach", "float", "丝散在多大一片里，毫米", default=18.0, min=0.1, max=10000.0),
            Param(
                "long", "float", "拉到多长就断，毫米；0 按这种料自己的", default=0.0, min=0.0, max=100000.0
            ),
            Param("thick", "float", "粗细，倍数", default=1.0, min=0.01, max=50.0),
            Param("amount", "float", "出来几分，0 没有，1 全有", default=1.0, min=0.0, max=1.0),
            *stuff.params(Param),
            *thick._REST,
        ),
        run=_run,
    )
)
