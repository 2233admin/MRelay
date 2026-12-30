# SPDX-License-Identifier: GPL-3.0-only
"""Squirts or drips thick stuff onto a thing and keeps every frame of it, to be played and rendered as it is.

The running is in drops.py. Here it is put on the timeline: each frame is a set of places with their radii,
melted into one skin by nodes, and the threads, too thin for that, as round lines. What lies on the thing is
tied to its triangles, so it goes with the thing when that moves afterwards.
"""

import bpy
import numpy as np

from ..core.ops import REGISTRY, Operation, Param, Result
from . import drops, eye_tears, knit, real_size, stuff, suds, thick, toon_nodes

GROUP, VERSION, MARK, ON = "MRelay 喷滴", 4, "mrelay_squirt", "mrelay_squirt_on"
KINDS = {  # how fast it runs, m/s; how tough, Pa s
    "酸奶": (0.055, 7.0),
    "希腊酸奶": (0.022, 20.0),
    "稀酸奶": (0.10, 2.5),
    "蜂蜜": (0.05, 10.0),
    "粘液": (0.06, 9.0),
    "巧克力酱": (0.075, 4.0),
}
LOOKS = tuple(KINDS)


def group():
    tree, new = toon_nodes._group(GROUP, "GeometryNodeTree", VERSION)
    if not new:
        return tree
    socket = toon_nodes._socket
    socket(tree, "Geometry", "NodeSocketGeometry")
    socket(tree, "底下", "NodeSocketObject")
    socket(tree, "从第几帧", "NodeSocketFloat", default=1.0, low=-1e6, high=1e6)
    socket(tree, "共几帧", "NodeSocketFloat", default=100.0, low=1.0, high=1e6)
    socket(tree, "细", "NodeSocketFloat", default=0.00035, low=0.0, high=1e6)
    for name in ("料", "泡", "沫"):
        socket(tree, name, "NodeSocketMaterial")
    socket(tree, "Geometry", "NodeSocketGeometry", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i, m, vec = t.node("NodeGroupInput").outputs, t.math, t.vec

    def own(name, kind="FLOAT"):
        return t.node("GeometryNodeInputNamedAttribute", {0: name}, data_type=kind).outputs[0]

    # Only the places of this frame; after the last one it stays as it was then.
    now = m("SUBTRACT", t.node("GeometryNodeInputSceneTime").outputs["Frame"], i["从第几帧"])
    now = m("FLOOR", m("ADD", m("MINIMUM", now, m("SUBTRACT", i["共几帧"], 1.0)), 0.001))
    other = m("GREATER_THAN", m("ABSOLUTE", m("SUBTRACT", own("frame"), now)), 0.5)
    these = t.node("GeometryNodeDeleteGeometry", {0: i["Geometry"], 1: other}, domain="POINT").outputs[0]
    where, out = thick.seat(t, i["底下"])
    gone = vec(
        "SUBTRACT",
        vec("ADD", where, vec("SCALE", vec("NORMALIZE", out), own("lift"))),
        own("rest", "FLOAT_VECTOR"),
    )
    place = t.node("GeometryNodeInputPosition").outputs[0]
    place = vec("ADD", place, vec("SCALE", gone, own("hold")))
    given = {"Mesh": these, "Position": place, "Radius": own("size")}
    points = t.node("GeometryNodeMeshToPoints", given).outputs[0]
    # What stands on the thing turns with it: from how its triangle lay to how it lies now.
    ground = t.node("GeometryNodeObjectInfo", {0: i["底下"]}, transform_space="RELATIVE").outputs["Geometry"]
    ends = []
    for k in range(2):
        node = t.node("GeometryNodeSampleIndex", data_type="FLOAT_VECTOR", domain="POINT")
        spot = t.node("GeometryNodeInputPosition").outputs[0]
        for key, value in {"Geometry": ground, "Value": spot, "Index": own(f"v{k}", "INT")}.items():
            t.put(next(s for s in node.inputs if s.name == key and s.enabled), value)
        ends.append(next(s for s in node.outputs if s.enabled))

    def lies(up, along):
        given = {"Primary Axis": up, "Secondary Axis": along}
        return t.node("FunctionNodeAxesToRotation", given, primary_axis="Z", secondary_axis="X").outputs[0]

    was = lies(own("up", "FLOAT_VECTOR"), own("along", "FLOAT_VECTOR"))
    was = t.node("FunctionNodeInvertRotation", {0: was}).outputs[0]
    turned = lies(out, vec("SUBTRACT", ends[1], ends[0]))
    on_thread = m("GREATER_THAN", own("thread"), 0.5)
    apart = t.node("GeometryNodeSeparateGeometry", {0: points, 1: on_thread}, domain="POINT").outputs

    radius = t.node("GeometryNodeInputRadius").outputs[0]

    def split(points, below):
        """(the others, those whose number is below this)"""
        given = {0: points, 1: m("LESS_THAN", own("thread"), below)}
        return t.node("GeometryNodeSeparateGeometry", given, domain="POINT").outputs

    soap = split(apart[1], -0.5)
    froth, single = split(soap[0], -1.5)

    def melted(points):
        given = {"Points": points, "Radius": radius, "Voxel Size": i["细"]}
        body = t.node("GeometryNodePointsToVolume", given)
        for node_socket in body.inputs:
            if node_socket.name == "Resolution Mode":
                node_socket.default_value = "Size"
        return t.node("GeometryNodeVolumeToMesh", {"Volume": body.outputs[0], "Threshold": 0.1}).outputs[0]

    body = melted(soap[1])
    smooth = t.node("GeometryNodeBlurAttribute", data_type="FLOAT_VECTOR")
    t.put(next(s for s in smooth.inputs if s.enabled), t.node("GeometryNodeInputPosition").outputs[0])
    smooth.inputs["Iterations"].default_value = 10
    smoothed = next(s for s in smooth.outputs if s.enabled)
    body = t.node("GeometryNodeSetPosition", {"Geometry": body, "Position": smoothed}).outputs[0]

    froth = t.node("GeometryNodeSetShadeSmooth", {0: melted(froth)}).outputs[0]
    froth = t.node("GeometryNodeSetMaterial", {"Geometry": froth, "Material": i["沫"]}).outputs[0]
    ball = t.node("GeometryNodeMeshIcoSphere", {"Radius": 1.0, "Subdivisions": 5}).outputs[0]
    ball = t.node("GeometryNodeSetShadeSmooth", {0: ball}).outputs[0]
    ball = t.node("GeometryNodeSetMaterial", {"Geometry": ball, "Material": i["泡"]}).outputs[0]
    given = {"Geometry": single, "Name": "centre", "Value": t.node("GeometryNodeInputPosition").outputs[0]}
    keep = {"data_type": "FLOAT_VECTOR", "domain": "POINT"}
    single = t.node("GeometryNodeStoreNamedAttribute", given, **keep).outputs[0]
    for k in range(suds.WALLS):
        wall = own(f"wall{k}", "FLOAT_VECTOR")
        now = t.node("FunctionNodeRotateVector", {0: wall, 1: was}).outputs[0]
        now = t.node("FunctionNodeRotateVector", {0: now, 1: turned}).outputs[0]
        now = vec("ADD", wall, vec("SCALE", vec("SUBTRACT", now, wall), own("hold")))  # not those in the air
        given = {"Geometry": single, "Name": f"wall{k}", "Value": now}
        single = t.node("GeometryNodeStoreNamedAttribute", given, **keep).outputs[0]
    given = {"Points": single, "Instance": ball, "Scale": radius}
    balls = t.node("GeometryNodeInstanceOnPoints", given).outputs[0]
    balls = t.node("GeometryNodeRealizeInstances", {0: balls}).outputs[0]
    # Two that lean on each other share a flat wall: what stands over it is laid down on it.
    centre = own("centre", "FLOAT_VECTOR")
    place = vec("SUBTRACT", t.node("GeometryNodeInputPosition").outputs[0], centre)
    for k in (*range(suds.WALLS), *range(suds.WALLS)):  # twice, for the corners where three meet
        wall = own(f"wall{k}", "FLOAT_VECTOR")
        over = m("DIVIDE", vec("DOT_PRODUCT", place, wall), vec("DOT_PRODUCT", wall, wall))
        place = vec("SUBTRACT", place, vec("SCALE", wall, m("MAXIMUM", 0.0, m("SUBTRACT", over, 1.0))))
    balls = t.node("GeometryNodeSetPosition", {"Geometry": balls, "Position": vec("ADD", centre, place)})
    bend = t.node("GeometryNodeInputMeshEdgeAngle").outputs["Unsigned Angle"]
    given = {"Mesh": balls.outputs[0], "Shade Smooth": m("LESS_THAN", bend, 0.45)}
    balls = t.node("GeometryNodeSetShadeSmooth", given, domain="EDGE").outputs[0]

    lines = t.node(
        "GeometryNodePointsToCurves", {"Points": apart[0], "Curve Group ID": own("thread")}
    ).outputs[0]
    ring = t.node("GeometryNodeCurvePrimitiveCircle", {"Resolution": 12, "Radius": 1.0}).outputs[0]
    given = {"Curve": lines, "Profile Curve": ring, "Scale": radius, "Fill Caps": True}
    lines = t.node("GeometryNodeCurveToMesh", given).outputs[0]
    both = t.node("GeometryNodeJoinGeometry")
    tree.links.new(body, both.inputs[0])
    tree.links.new(lines, both.inputs[0])
    below = t.node("GeometryNodeObjectInfo", {0: i["底下"]}, transform_space="RELATIVE").outputs["Geometry"]
    skin = stuff.measured(t, both.outputs[0], below)
    skin = t.node("GeometryNodeSetMaterial", {"Geometry": skin, "Material": i["料"]}).outputs[0]
    skin = t.node("GeometryNodeSetShadeSmooth", {0: skin}).outputs[0]
    everything = t.node("GeometryNodeJoinGeometry")
    for part in (balls, froth, skin):
        tree.links.new(part, everything.inputs[0])
    t.node("NodeGroupOutput", {0: everything.outputs[0]})
    return tree


def _mine(obj):
    # By the thing it keeps, not by the name of it: a thing may be renamed.
    return [o for o in bpy.data.objects if MARK in o and o.get(ON) == obj]


def _clear(gone):
    for o in gone:
        data, mats = o.data, [k for k in o.data.materials if k]
        bpy.data.objects.remove(o)
        if data.users == 0:
            bpy.data.meshes.remove(data)
        for mat in mats:
            if mat.users == 0 and mat.asset_data is None:
                bpy.data.materials.remove(mat)
    return len(gone)


def _place(ctx, name, what):
    obj = ctx.scene.objects.get(name.strip())
    if obj is None:
        raise ValueError(f"找不到{what}：{name}")
    return np.array(obj.matrix_world.translation)


def _mesh(frames, points, normals, over, metre):
    """All frames in one mesh: each vertex knows its frame, its size and what it is tied to."""
    count = [len(f) for f in frames]
    rows = [row for f in frames for row in f]
    data = bpy.data.meshes.new("喷滴")
    data.vertices.add(len(rows))
    flat = np.array([row[:7] for row in rows], np.float64).reshape(-1, 7)
    tied = np.array([row[7] for row in rows], np.float64).reshape(-1, 6)
    ids, share = tied[:, :3].astype(np.int32), tied[:, 3:]
    lift = flat[:, 5] + over
    out = np.einsum("ij,ijk->ik", share, normals[ids])
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    rest = np.einsum("ij,ijk->ik", share, points[ids]) + out * lift[:, None]
    data.vertices.foreach_set("co", (flat[:, :3] * metre).astype(np.float32).ravel())

    def put(name, kind, field, values, as_=np.float32):
        layer = data.attributes.new(name, kind, "POINT")
        layer.data.foreach_set(field, np.ascontiguousarray(values, as_).ravel())

    put("frame", "FLOAT", "value", np.repeat(np.arange(len(frames)), count))
    put("size", "FLOAT", "value", flat[:, 3] * metre)
    put("hold", "FLOAT", "value", flat[:, 4])
    put("lift", "FLOAT", "value", lift * metre)
    put("thread", "INT", "value", flat[:, 6], np.int32)
    put("rest", "FLOAT_VECTOR", "vector", rest * metre)
    for k in range(3):
        put(f"v{k}", "INT", "value", ids[:, k], np.int32)
        put(f"w{k}", "FLOAT", "value", share[:, k])
    soap = [k for k, row in enumerate(rows) if len(row) > 8]
    if soap:
        walls = np.zeros((len(rows), suds.WALLS, 3), np.float32)
        walls[soap] = [rows[k][8] for k in soap]
        put("up", "FLOAT_VECTOR", "vector", out)
        put("along", "FLOAT_VECTOR", "vector", points[ids[:, 1]] - points[ids[:, 0]])
        for k in range(suds.WALLS):
            put(f"wall{k}", "FLOAT_VECTOR", "vector", walls[:, k] * metre)
    data.update()
    return data


def _run(ctx, v):
    ctx.view_layer.update()
    objects = thick.toon_ops._targets(ctx, v["objects"], ("MESH",))
    if v["remove"]:
        done = sum(_clear(_mine(o)) for o in objects)
        return Result(True, f"清掉了 {done} 处", {"removed": done})
    if v["way"] == "只要泡泡" and not v["suds"].strip():
        raise ValueError("只要泡泡时，suds 要写一个空物体的名字，泡泡堆在那里")
    if v["color"]:
        eye_tears._linear(v["color"])  # a wrong one stops here, before anything is made
    metre, jet = real_size.metre(ctx), v["way"] == "喷"
    fps = ctx.scene.render.fps / ctx.scene.render.fps_base
    speed, tough = KINDS[v["preset"]]
    begin = v["start"] if v["start"] >= 0 else ctx.scene.frame_start
    names, told = [], []
    for obj in objects:
        ground = thick._Ground(ctx, obj)
        points = np.array([tuple(p) for p in ground.points]) / metre
        normals = np.array([tuple(p) for p in ground.normals])
        tris = np.array(ground.tris)
        worn = [o.get(knit.HIGH, 0.0) for o in knit._mine(obj)]
        over = (v["over"] if v["over"] >= 0 else max(worn, default=0.0)) / 1000
        low, high = points.min(0), points.max(0)
        middle, wide = (low + high) / 2, high - low
        aim = _place(ctx, v["aim"], "瞄准的物体") / metre if v["aim"].strip() else middle
        if v["nozzle"].strip():
            nozzle = _place(ctx, v["nozzle"], "喷口") / metre
        elif jet:
            nozzle = aim + np.array([-0.05 - 0.2 * wide[0], -0.07 - wide[1] / 2, 0.05])
        else:
            nozzle = np.array([aim[0], aim[1], high[2] + 0.06])
        if jet and np.linalg.norm(aim - nozzle) < 0.01:
            raise ValueError("喷口离瞄准的地方不到 1 厘米，喷不出去：把喷口挪远一点")
        flow = drops.Flow(
            drops.Surface(points, normals, tris, over),
            nozzle,
            aim,
            min(v["floor"] / 1000, float(low[2])),
            jet=jet,
            seconds=v["frames"] / fps,
            seed=v["seed"],
            speed=speed * v["runny"],
            mu=tough / v["runny"],
            size=v["size"],
            power=v["power"],
            count=0 if v["way"] == "只要泡泡" else v["count"],
            spread=v["spread"] / 1000,
        )
        if v["suds"].strip():
            spot = _place(ctx, v["suds"], "放泡泡的地方") / metre
            heap = v["heap"] / 1000, v["bubbles"], flow.floor, v["seed"], v["bubble_size"], v["leave"]
            flow.suds = suds.Suds(flow.surface, spot, *heap)
        frames, done = [], 0
        for k in range(v["frames"]):
            # Counted from the beginning, so that no part of a step is lost or won on the way.
            due = round((k + 1) / fps / drops.DT)
            for _ in range(due - done):
                flow.step()
            done = due
            frames.append(flow.draw())
        mat = stuff.of(ctx, v["preset"], v)
        for node in mat.node_tree.nodes:
            if node.type == "GROUP" and "散射深" in node.inputs:
                # It lies half a millimetre thin: light that went deeper is lost and leaves it grey.
                node.inputs["散射深"].default_value = 0.35 * real_size.mm(ctx, 1.0)
        given = {"底下": obj, "从第几帧": float(begin), "共几帧": float(v["frames"]), "料": mat}
        given["细"] = v["fine"] * real_size.mm(ctx, 1.0)
        mats = [mat]
        if flow.suds:
            given |= {"泡": thick._bubble_material(), "沫": thick._foam_material(ctx, real_size.mm(ctx, 1.0))}
            mats += [given["泡"], given["沫"]]
        old = _mine(obj)
        made = bpy.data.objects.new(
            f"{v['way']}{v['preset']}·{obj.name}", _mesh(frames, points, normals, over, metre)
        )
        made[ON] = obj
        ctx.scene.collection.objects.link(made)
        try:
            thick.finish(ctx, obj, made, group(), given, mats, MARK)
        except Exception:
            _clear([made])
            raise
        # Only now: what cannot be done leaves the older one as it was.
        _clear(old)
        names.append(made.name)
        told.append(f"{made.name}：第 {begin} 到 {begin + v['frames'] - 1} 帧")
    return Result(True, "；".join(told) + real_size.note(ctx, objects), {"objects": names})


REGISTRY.add(
    Operation(
        id="lookdev.squirt",
        label="喷、滴",
        description="酸奶、蜂蜜这些稠的料，从瓶口一股股喷出来，或一滴滴落下来：在空中拉断，贴上去，往下滑、挂丝、落到桌上。"
        "能堆一堆活的肥皂泡，会挤、会滑、会破、会飘走，料撞上去能推开。"
        "没有固定的节奏和路线，换 seed 就换一遍。"
        "算好每一帧，直接播放、渲染；东西后来再动，贴着的料跟着动。出图前用 lookdev.showcase 打光",
        params=(
            Param("objects", "str", "喷在哪些物体上，逗号分隔；留空为选中的", default=""),
            Param(
                "way", "enum", "喷出来，滴下来，还是只要泡泡", default="喷", choices=("喷", "滴", "只要泡泡")
            ),
            Param("preset", "enum", "什么料", default="酸奶", choices=LOOKS),
            Param("nozzle", "str", "喷口：一个空物体的名字；留空自己找地方", default=""),
            Param("aim", "str", "瞄准哪：一个空物体的名字；留空为物体中间", default=""),
            Param("frames", "int", "算几帧", default=120, min=1, max=2000),
            Param("start", "int", "从第几帧开始；-1 为场景的第一帧", default=-1, min=-1, max=1000000),
            Param("power", "float", "喷多快，米每秒", default=1.5, min=0.2, max=20.0),
            Param("spread", "float", "喷口晃多大、滴落散多开，毫米", default=14.0, min=0.0, max=1000.0),
            Param("size", "float", "料多粗，倍数", default=1.0, min=0.3, max=5.0),
            Param("count", "int", "滴的时候一共几滴", default=20, min=1, max=300),
            Param("suds", "str", "在哪放一堆活的肥皂泡：一个空物体的名字；留空不放", default=""),
            Param("bubbles", "int", "多少个泡泡", default=450, min=1, max=4000),
            Param("bubble_size", "float", "泡泡多大，倍数", default=1.0, min=0.2, max=20.0),
            Param("leave", "float", "一秒大约飘走几个泡泡", default=1.6, min=0.0, max=20.0),
            Param("heap", "float", "那堆泡泡的半径，毫米", default=22.0, min=1.0, max=1000.0),
            Param("runny", "float", "多稀，倍数：大的流得快、丝断得快", default=1.0, min=0.1, max=10.0),
            Param(
                "floor",
                "float",
                "桌面、地面的高度，毫米；物体更低时按物体最低处",
                default=0.0,
                min=-1e6,
                max=1e6,
            ),
            Param(
                "over",
                "float",
                "表面上还穿着多厚的东西，毫米；-1 自己看有没有针织",
                default=-1.0,
                min=-1.0,
                max=100.0,
            ),
            Param("fine", "float", "网格多细，毫米", default=0.35, min=0.05, max=10.0),
            *stuff.params(Param),
            Param("seed", "int", "换一遍", default=1, min=0, max=100000),
            Param("remove", "bool", "清掉", default=False),
        ),
        run=_run,
    )
)
