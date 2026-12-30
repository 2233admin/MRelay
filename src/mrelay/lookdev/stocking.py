# SPDX-License-Identifier: GPL-3.0-only
"""A stocking as a thing of its own, over a leg: it spans the gaps between toes and can be pulled off it.

Its points are tied to the triangles below, so it goes with the leg however that moves. What a hand pulls
stands up as a tent, steepest at the fingers, as a stretched skin does. Nothing is simulated: the tent
follows from where the hand is now. How far the cloth is drawn out is measured from its
shape, so there it turns clear.
"""

import math

import bpy
import numpy as np
from mathutils import Vector

from ..core.ops import REGISTRY, Operation, Param, Result
from . import real_size, slab, thick, toon_nodes, toon_ops

GROUP, VERSION, MARK = "MRelay 袜子", 2, "mrelay_stocking"


def group():
    tree, new = toon_nodes._group(GROUP, "GeometryNodeTree", VERSION)
    if not new:
        return tree
    socket = toon_nodes._socket
    socket(tree, "Geometry", "NodeSocketGeometry")
    socket(tree, "底下", "NodeSocketObject")
    socket(tree, "手", "NodeSocketObject")
    for name, value in (("拉起", 0.0), ("毫米", 0.001), ("褶", 1.0)):
        socket(tree, name, "NodeSocketFloat", default=value, low=0.0, high=1e6)
    socket(tree, "捏住", "NodeSocketInt")
    socket(tree, "Geometry", "NodeSocketGeometry", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i, m, vec = t.node("NodeGroupInput").outputs, t.math, t.vec

    def own(name):
        return t.node("GeometryNodeInputNamedAttribute", {0: name}, data_type="FLOAT").outputs[0]

    where, out = thick.seat(t, i["底下"])
    out = vec("NORMALIZE", out)
    lies = vec("ADD", where, vec("SCALE", out, own("lift")))
    body = t.node("GeometryNodeSetPosition", {"Geometry": i["Geometry"], "Position": lies}).outputs[0]
    held = t.node("GeometryNodeSampleIndex", data_type="FLOAT_VECTOR", domain="POINT")
    given = {"Geometry": body, "Value": t.node("GeometryNodeInputPosition").outputs[0], "Index": i["捏住"]}
    for key, value in given.items():
        t.put(next(s for s in held.inputs if s.name == key and s.enabled), value)
    held = next(s for s in held.outputs if s.enabled)
    hand = t.node("GeometryNodeObjectInfo", {0: i["手"]}, transform_space="RELATIVE").outputs["Location"]
    way = vec("SCALE", vec("SUBTRACT", hand, held), i["拉起"])
    # A skin drawn up at one point: high at the fingers, falling fast, flat into the leg.
    r = m("MAXIMUM", own("tug"), 0.03)
    rise = m("DIVIDE", m("LOGARITHM", m("MINIMUM", r, 1.0), math.e), math.log(0.03))
    rise = m("MULTIPLY", rise, m("SUBTRACT", 1.0, m("MULTIPLY", m("POWER", m("MINIMUM", r, 1.0), 2.0), 0.6)))
    way = vec("SCALE", way, rise)
    normal = t.node("GeometryNodeInputNormal").outputs[0]
    # It never goes into the leg: it slides over it instead.
    sunk = m("MINIMUM", vec("DOT_PRODUCT", way, normal), 0.0)
    way = vec("SUBTRACT", way, vec("SCALE", normal, sunk))
    # Folds run to the fingers like spokes.
    spoke = m(
        "SINE",
        m("MULTIPLY_ADD", own("turn"), 13.0, m("MULTIPLY", m("SINE", m("MULTIPLY", own("turn"), 5.0)), 1.4)),
    )
    much = m("MULTIPLY", m("MULTIPLY", rise, m("SUBTRACT", 1.0, rise)), vec("LENGTH", way))
    much = m("MINIMUM", m("MULTIPLY", much, 0.22), m("MULTIPLY", i["毫米"], 2.5))
    fold = m("MULTIPLY", m("MULTIPLY", m("MULTIPLY_ADD", spoke, 0.5, 0.5), much), i["褶"])
    way = vec("ADD", way, vec("SCALE", normal, fold))
    body = t.node("GeometryNodeSetPosition", {"Geometry": body, "Offset": way}).outputs[0]
    body = t.node("GeometryNodeSetShadeSmooth", {0: body}).outputs[0]
    # Tight cloth bridges the flats of a coarse leg: it takes the light as one round thing.
    soft = t.node("GeometryNodeBlurAttribute", data_type="FLOAT_VECTOR")
    t.put(next(s for s in soft.inputs if s.enabled), t.node("GeometryNodeInputNormal").outputs[0])
    soft.inputs["Iterations"].default_value = 10
    soft = vec("NORMALIZE", next(s for s in soft.outputs if s.enabled))
    given = {"Mesh": body, "Custom Normal": soft}
    body = t.node("GeometryNodeSetMeshNormal", given, mode="FREE", domain="POINT").outputs[0]
    t.node("NodeGroupOutput", {0: body})
    return tree


def _closed(ctx, obj, cell, span):
    """The skin with narrow gaps filled, as a new mesh in the world: what a tight cloth lies on."""
    tree = bpy.data.node_groups.new("袜子底", "GeometryNodeTree")
    toon_nodes._socket(tree, "Geometry", "NodeSocketGeometry")
    toon_nodes._socket(tree, "Geometry", "NodeSocketGeometry", "OUTPUT")
    t = toon_nodes._Tree(tree)
    grid = t.node(
        "GeometryNodeMeshToSDFGrid", {"Mesh": t.node("NodeGroupInput").outputs[0], "Voxel Size": cell}
    )
    grid.inputs["Band Width"].default_value = max(3, math.ceil(span / cell) + 2)
    grid = grid.outputs[0]
    for far in (span, -span):  # swell, so that gaps close, and shrink again
        grid = t.node("GeometryNodeSDFGridOffset", {"Grid": grid, "Distance": far}).outputs[0]
    body = t.node("GeometryNodeGridToMesh", {"Grid": grid, "Threshold": 0.0}).outputs[0]
    t.node("NodeGroupOutput", {0: body})
    copy = bpy.data.objects.new(
        "袜子底", bpy.data.meshes.new_from_object(obj.evaluated_get(ctx.evaluated_depsgraph_get()))
    )
    copy.data.transform(obj.matrix_world)
    ctx.scene.collection.objects.link(copy)
    copy.modifiers.new("底", "NODES").node_group = tree
    ctx.view_layer.update()
    mesh = bpy.data.meshes.new_from_object(copy.evaluated_get(ctx.evaluated_depsgraph_get()))
    old = copy.data
    bpy.data.objects.remove(copy)
    bpy.data.meshes.remove(old)
    bpy.data.node_groups.remove(tree)
    return mesh


def _cut(mesh, top, near):
    """Only what is below the top, in one piece with the place asked for."""
    points = np.empty(3 * len(mesh.vertices))
    mesh.vertices.foreach_get("co", points)
    points = points.reshape(-1, 3)
    keep = points[:, 2] <= top
    faces = [tuple(f.vertices) for f in mesh.polygons if keep[list(f.vertices)].all()]
    if not faces:
        raise ValueError("袜口以下没有东西，袜子没处穿")
    part = {}

    def find(a):
        while part.setdefault(a, a) != a:
            part[a] = a = part[part[a]]
        return a

    for face in faces:
        for v in face[1:]:
            part[find(face[0])] = find(v)
    if near is not None:
        used = np.array(sorted(part))
        mine = find(int(used[np.linalg.norm(points[used] - np.array(near), axis=1).argmin()]))
        faces = [f for f in faces if find(f[0]) == mine]
    used = sorted({v for f in faces for v in f})
    new = {v: k for k, v in enumerate(used)}
    return points[used], [tuple(new[v] for v in f) for f in faces]


def _named(name):
    obj = bpy.data.objects.get(name.strip()) if name.strip() else None
    if name.strip() and obj is None:
        raise ValueError(f"没有这个物体：{name}")
    return obj


def _run(ctx, v):
    ctx.view_layer.update()
    objects = toon_ops._targets(ctx, v["objects"], ("MESH",))
    if v["remove"]:
        done = sum(thick._clear(o, MARK) for o in objects)
        return Result(True, f"脱掉了 {done} 只", {"removed": done})
    mm, made = real_size.mm(ctx, 1.0), []
    hand, on = _named(v["hand"]), _named(v["on"])
    for obj in objects:
        thick._clear(obj, MARK)
        ground = thick._Ground(ctx, obj)
        low = min(p.z for p in ground.points)
        near = on.matrix_world.translation if on else None
        cell = v["fine"] * mm
        closed = _closed(ctx, obj, cell, v["span"] * mm)
        points, faces = _cut(closed, low + v["top"] * mm, near)
        bpy.data.meshes.remove(closed)
        mesh = bpy.data.meshes.new(f"{v['preset']}·{obj.name}")
        mesh.from_pydata(points.tolist(), [], faces)
        rows, gap = [], 0.5 * mm
        for p in points:
            place, out, tri = ground.at(Vector(p))
            rows.append(
                (*ground.tris[tri], *ground.weights(place, tri), max((Vector(p) - place).dot(out), 0.0) + gap)
            )
        data = np.array(rows)
        for k, key in enumerate(("v0", "v1", "v2", "w0", "w1", "w2", "lift")):
            layer = mesh.attributes.new(key, "INT" if k < 3 else "FLOAT", "POINT").data
            layer.foreach_set("value", data[:, k].astype(np.int32) if k < 3 else data[:, k])
        held, tug, turn = 0, np.ones(len(points)), np.zeros(len(points))
        if hand:
            pinch = _named(v["pinch"]) or hand
            held = int(np.linalg.norm(points - np.array(pinch.matrix_world.translation), axis=1).argmin())
            off = points - points[held]
            tug = np.clip(np.linalg.norm(off, axis=1) / (v["reach"] * mm), 0, 1)
            out = ground.at(Vector(points[held]))[1]
            side = out.orthogonal().normalized()
            turn = np.arctan2(off @ np.array(out.cross(side)), off @ np.array(side))
        for key, value in (("tug", tug), ("turn", turn)):
            mesh.attributes.new(key, "FLOAT", "POINT").data.foreach_set("value", value)
        sock = bpy.data.objects.new(mesh.name, mesh)
        ctx.scene.collection.objects.link(sock)
        given = {"底下": obj, "手": hand, "拉起": v["amount"] if hand else 0.0, "毫米": mm, "褶": v["folds"]}
        thick.finish(ctx, obj, sock, group(), given | {"捏住": held}, [], MARK)
        how = {p.name: p.default for p in REGISTRY.get("lookdev.layers").params} | {"objects": sock.name}
        how |= {k: v[k] for k in ("torn", "hole", "at", "seed", "pills", "folds", "pull", "color", "thread")}
        slab._run(ctx, how | {"preset": "黑丝袜", "gap": v["sheer"] or 1e-4})
        made.append(sock.name)
    return Result(True, f"{'、'.join(made)}{real_size.note(ctx, objects)}", {"objects": made})


REGISTRY.add(
    Operation(
        id="lookdev.stocking",
        label="穿丝袜",
        description="在腿上穿一只真的丝袜：脚趾之间兜平，跟着腿动；用一个空物体当手，能把布拉离开腿，"
        "拉紧的地方变透，挤紧的地方变厚起褶；能撕洞、脱丝、起球",
        params=(
            Param("objects", "str", "腿，逗号分隔；留空为选中的", default=""),
            Param("preset", "enum", "哪种袜子", default="丝袜", choices=("丝袜",)),
            Param("top", "float", "袜口离脚底多高，毫米", default=750.0, min=1.0, max=100000.0),
            Param("on", "str", "只穿离这个物体最近的那条腿；留空为都穿", default=""),
            Param("color", "str", "线的颜色 #RRGGBB；留空为黑", default=""),
            Param(
                "sheer", "float", "多透：0 是厚的，0.6 是薄的，0.8 几乎看不见", default=0.6, min=0.0, max=0.9
            ),
            Param("hand", "str", "拿这个物体当手拉布，它走到哪布拉到哪", default=""),
            Param("pinch", "str", "手捏住哪里：空物体；留空为离手最近的地方", default=""),
            Param("reach", "float", "拉的时候带起多大一片，毫米", default=110.0, min=1.0, max=10000.0),
            Param(
                "amount", "float", "拉起几分，0 贴着腿，1 到手里，能打关键帧", default=1.0, min=0.0, max=1.0
            ),
            Param("folds", "float", "起褶，几分", default=1.0, min=0.0, max=5.0),
            Param("pull", "float", "拉开变透、挤紧变厚，几分", default=1.0, min=0.0, max=3.0),
            Param("thread", "float", "一针多宽，毫米；0 按丝袜自己的", default=0.0, min=0.0, max=1000.0),
            Param("torn", "int", "撕几个洞", default=0, min=0, max=12),
            Param("hole", "float", "洞有多大，毫米", default=30.0, min=0.1, max=10000.0),
            Param("at", "str", "洞撕在哪：空物体的名字，逗号分隔；留空为随便挑", default=""),
            Param("pills", "float", "起球，几分", default=0.0, min=0.0, max=1.0),
            Param("span", "float", "多窄的缝会被兜平，毫米", default=7.0, min=0.0, max=1000.0),
            Param("fine", "float", "网格多细，毫米", default=3.0, min=0.2, max=100.0),
            Param("seed", "int", "换一种撕法", default=1, min=0, max=100000),
            Param("remove", "bool", "脱掉", default=False),
        ),
        run=_run,
    )
)
