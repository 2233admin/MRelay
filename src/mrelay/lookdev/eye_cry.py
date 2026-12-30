"""Tears that run down the cheek: a narrow strip that lies on the skin, and drops that run along it.

The way down is not drawn: from the lid a point goes where water would go, down along the skin, so it bends
round the cheek by itself. The strip lies still; the drops, the wet line behind them and their lights are in
the shader, moved by the Scene Time node or by one key-framed dial.
"""

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform

from ..core.ops import REGISTRY, Operation, Param, Result
from . import eye_tears, toon_nodes, toon_ops

MARK = "mrelay_tear_run"
NAME = "MRelay 流泪"
ALONG, ACROSS = 96, 7


class Skin:
    """The faces of one material of a mesh at rest, in the world."""

    def __init__(self, obj, near):
        mesh = obj.data
        mesh.calc_loop_triangles()
        points = [obj.matrix_world @ v.co for v in mesh.vertices]
        everything = [tuple(t.vertices) for t in mesh.loop_triangles]
        first = BVHTree.FromPolygons(points, everything).find_nearest(near)[2]
        slot = mesh.loop_triangles[first].material_index
        self.points = points
        self.corners = [tuple(t.vertices) for t in mesh.loop_triangles if t.material_index == slot]
        self.tree = BVHTree.FromPolygons(points, self.corners)

    def nearest(self, at):
        """(the spot on the skin, its normal)"""
        spot, normal, _, _ = self.tree.find_nearest(at)
        return spot, normal

    def bind(self, at):
        """(three vertices, how much of each): moves with the skin, not with one of its corners."""
        spot, _, index, _ = self.tree.find_nearest(at)
        ids = self.corners[index]
        a, b, c = (self.points[i] for i in ids)
        axes = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
        much = np.clip(barycentric_transform(spot, a, b, c, *axes), 0, 1)
        return ids, much / max(much.sum(), 1e-9)


def way(skin, start, up, wide, length):
    """The points a drop passes on the skin, evenly spaced; it ends where it would fall off."""
    step = wide / 40
    at, normal = skin.nearest(start)
    down, points = -up, [at]
    heading = down
    while len(points) * step < length:
        pull = down - normal * down.dot(normal)
        if pull.length < 0.35 or normal.dot(down) > 0.8:  # under the chin
            break
        heading = (heading * 0.75 + pull.normalized() * 0.25).normalized()  # facets do not turn it
        ahead = at + heading * step
        spot, turned = skin.nearest(ahead)
        if (spot - ahead).length > 2 * step or (spot - at).length < 0.3 * step:  # the skin ends here
            break
        at, normal = spot, (normal * 0.6 + turned * 0.4).normalized()
        points.append(at)
    if len(points) < 8:
        return None
    points = np.array(points)
    far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    even = np.linspace(0, far[-1], ALONG)
    points = np.stack([np.interp(even, far, points[:, k]) for k in range(3)], axis=1)
    soft = np.hanning(11)[1:-1]
    held = np.pad(points, ((4, 4), (0, 0)), mode="reflect", reflect_type="odd")
    return np.stack([np.convolve(held[:, k], soft / soft.sum(), "valid") for k in range(3)], axis=1), far[-1]


def strip(name, skin, points, width, lift, mat):
    """The strip on the skin, u across and v down."""
    ahead = np.gradient(points, axis=0)
    spots = []
    for at, go in zip(points, ahead, strict=True):
        at, go = Vector(at), Vector(go).normalized()
        _, normal = skin.nearest(at)
        side = go.cross(normal).normalized()
        for k in range(ACROSS):
            spot, out = skin.nearest(at + side * width * (k / (ACROSS - 1) - 0.5))
            spots.append(spot + (normal + out).normalized() * lift)
    faces = [
        (a * ACROSS + b, (a + 1) * ACROSS + b, (a + 1) * ACROSS + b + 1, a * ACROSS + b + 1)
        for a in range(ALONG - 1)
        for b in range(ACROSS - 1)
    ]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(spots, [], faces)
    layer = mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        a, b = divmod(loop.vertex_index, ACROSS)
        layer.data[loop.index].uv = b / (ACROSS - 1), a / (ALONG - 1)
    mesh.materials.append(mat)
    mesh.shade_smooth()
    return bpy.data.objects.new(name, mesh)


def running():
    """The material's group: a wet line, drops that swell at the lid and run down it."""
    old = bpy.data.node_groups.get(NAME)
    if old:
        return old
    tree = bpy.data.node_groups.new(NAME, "ShaderNodeTree")
    for name, value in (("颜色", (0.55, 0.77, 1.0, 1.0)), ("边线颜色", (0.16, 0.33, 0.58, 1.0))):
        socket = tree.interface.new_socket(name, in_out="INPUT", socket_type="NodeSocketColor")
        socket.default_value = value
    for name, value, low, high in (
        ("流到哪", 1.0, 0.0, 1.0),
        ("滴得多快", 0.012, 0.0, 1.0),
        ("泪珠大小", 0.8, 0.0, 1.0),
        ("泪痕粗细", 0.3, 0.0, 1.0),
        ("水的浓淡", 0.35, 0.0, 1.0),
        ("边线", 0.8, 0.0, 1.0),
        ("亮点", 1.0, 0.0, 1.0),
        ("长宽比", 10.0, 0.1, 1000.0),
        ("错开", 0.0, 0.0, 100.0),
    ):
        socket = tree.interface.new_socket(name, in_out="INPUT", socket_type="NodeSocketFloat")
        socket.default_value, socket.min_value, socket.max_value = value, low, high
    tree.interface.new_socket("Shader", in_out="OUTPUT", socket_type="NodeSocketShader")
    given = tree.nodes.new("NodeGroupInput").outputs
    t = toon_nodes._Tree(tree)
    m, step = t.math, lambda value, low, high: eye_tears._step(t, value, low, high)
    u, v, _ = t.node("ShaderNodeSeparateXYZ", {0: t.node("ShaderNodeTexCoord").outputs["UV"]}).outputs
    frame = t.node("GeometryNodeInputSceneTime").outputs["Frame"]
    clock = m("MULTIPLY_ADD", frame, given["滴得多快"], given["错开"])
    x = m("SUBTRACT", u, 0.5)  # in widths of the strip, as is y below
    down = m("MULTIPLY", v, given["长宽比"])
    front = given["流到哪"]
    end = m("SUBTRACT", 1.0, step(v, 0.9, 1.0))  # it dries towards the end

    # The wet line: it swings a little, and is thicker here and there.
    bend = m("MULTIPLY", m("SINE", m("MULTIPLY", down, 1.1)), 0.05)
    half = m("MULTIPLY_ADD", m("SINE", m("MULTIPLY_ADD", down, 2.3, 1.0)), 0.18, 0.85)
    half = m("MULTIPLY", m("MULTIPLY", half, given["泪痕粗细"]), 0.5)
    aside = m("DIVIDE", m("SUBTRACT", x, bend), m("MAXIMUM", half, 1e-4))
    there = m("MULTIPLY", m("LESS_THAN", v, front), end)
    line = m("MULTIPLY", m("SUBTRACT", 1.0, step(m("ABSOLUTE", aside), 0.8, 1.0)), there)
    edge = m("MULTIPLY", line, step(aside, 0.35, 0.75))
    gap = step(m("SINE", m("MULTIPLY_ADD", down, 0.9, m("MULTIPLY", clock, 9.0))), -0.5, 0.1)
    light = m("MULTIPLY", m("MULTIPLY", line, m("SUBTRACT", 1.0, step(aside, -0.65, -0.25))), gap)

    def drop(place, size):
        """Round below, drawn out above. -> (inside, dark edge, light)"""
        big = m("MAXIMUM", m("MULTIPLY", m("MULTIPLY", size, given["泪珠大小"]), 0.5), 1e-4)
        center = m("MULTIPLY", m("SINE", m("MULTIPLY", m("MULTIPLY", place, given["长宽比"]), 1.1)), 0.05)
        across = m("DIVIDE", m("SUBTRACT", x, center), big)
        along = m("DIVIDE", m("MULTIPLY", m("SUBTRACT", v, place), given["长宽比"]), big)
        above = m("MAXIMUM", m("MULTIPLY", along, -1.0), 0.0)
        below = m("MAXIMUM", along, 0.0)
        thin = m("MAXIMUM", m("SUBTRACT", 1.0, m("MULTIPLY", above, 0.36)), 0.02)
        tall = m("ADD", m("MULTIPLY", above, 0.36), below)
        wide = m("DIVIDE", across, m("POWER", thin, 1.3))
        away = m("SQRT", m("MULTIPLY_ADD", wide, wide, m("MULTIPLY", tall, tall)))
        inside = m("SUBTRACT", 1.0, step(away, 0.92, 1.0))
        dark = m("MULTIPLY", inside, step(m("MULTIPLY_ADD", across, 0.12, away), 0.76, 0.84))
        # One light above on the left, and the bright sickle that water has on the side away from it.
        a, b = m("ADD", across, 0.3), m("ADD", along, 0.15)
        spot = m("SQRT", m("MULTIPLY_ADD", a, a, m("MULTIPLY", m("MULTIPLY", b, b), 0.4)))
        spot = m("SUBTRACT", 1.0, step(spot, 0.2, 0.28))
        a, b = m("ADD", across, 0.25), m("ADD", along, 0.3)
        hollow = step(m("SQRT", m("MULTIPLY_ADD", a, a, m("MULTIPLY", b, b))), 0.82, 0.9)
        sickle = m("MULTIPLY", m("MULTIPLY", hollow, inside), m("SUBTRACT", 1.0, step(away, 0.66, 0.74)))
        return inside, dark, m("MAXIMUM", m("MULTIPLY", spot, inside), m("MULTIPLY", sickle, 0.7))

    # The first drop goes before the line; the others follow in it.
    first = m("MULTIPLY", step(front, 0.0, 0.05), m("SUBTRACT", 1.0, step(front, 0.93, 0.99)))
    drops = [drop(front, first)]
    for number in range(2):
        turn = m("FRACT", m("ADD", clock, number * 0.47))
        # It swells at the lid, lets go, and runs in jerks.
        run = m("MAXIMUM", m("DIVIDE", m("SUBTRACT", turn, 0.3), 0.7), 0.0)
        run = m("POWER", run, 1.5)
        place = m(
            "MULTIPLY_ADD", m("SINE", m("MULTIPLY", run, 18.85)), 0.022, m("MULTIPLY_ADD", run, 0.94, 0.03)
        )
        size = m("MULTIPLY", step(turn, 0.0, 0.3), m("SUBTRACT", 1.0, step(run, 0.85, 1.0)))
        size = m("MULTIPLY", size, 0.85 - 0.2 * number)
        runs = m("MULTIPLY", m("LESS_THAN", place, front), m("GREATER_THAN", given["滴得多快"], 0.0))
        drops.append(drop(place, m("MULTIPLY", size, runs)))
    for inside, dark, spark in drops:
        dry = m("SUBTRACT", 1.0, inside)  # a drop covers the line under it
        line = m("MAXIMUM", line, inside)
        edge = m("MAXIMUM", m("MULTIPLY", edge, dry), dark)
        light = m("MAXIMUM", m("MULTIPLY", light, dry), spark)
    edge, light = m("MULTIPLY", edge, given["边线"]), m("MULTIPLY", light, given["亮点"])
    cover = m("MAXIMUM", m("MAXIMUM", m("MULTIPLY", line, given["水的浓淡"]), edge), light)
    color = t.mix(edge, given["颜色"], given["边线颜色"])
    color = t.mix(light, color, (1.0, 1.0, 1.0, 1.0))
    glow = t.node("ShaderNodeEmission", {"Color": color}).outputs[0]
    clear = t.node("ShaderNodeBsdfTransparent").outputs[0]
    t.node(
        "NodeGroupOutput", {"Shader": t.node("ShaderNodeMixShader", {0: cover, 1: clear, 2: glow}).outputs[0]}
    )
    return tree


def _places(text):
    try:
        places = [float(x) for x in text.replace("，", ",").split(",") if x.strip()]
    except ValueError:
        places = []
    if not places or not all(0 <= x <= 1 for x in places):
        raise ValueError("places 写 0 到 1 的数，逗号分隔：0 是内眼角，1 是外眼角，例如 0.3,0.8")
    return places


def _run(ctx, v):
    objects = [
        o
        for o in toon_ops._targets(ctx, v["objects"], ("MESH",))
        if not o.get(MARK) and not o.get(eye_tears.MARK)
    ]
    places = _places(v["places"])
    slots = eye_tears.slots(objects, v["materials"])
    gone = eye_tears._clear(objects, MARK)
    if v["remove"]:
        return Result(True, f"去掉了 {gone} 道泪", {"removed": gone})
    made = []
    pools = [o for o in bpy.data.objects if o.get(eye_tears.MARK) and not o.hide_viewport]
    try:
        for pool in pools:  # water in the eye would be taken for the lid
            pool.hide_viewport = True
        with eye_tears.resting(ctx):
            for obj, own in zip(objects, slots, strict=True):
                found = eye_tears.eyes(obj, own)
                nose = np.mean([eye[0] for eye in found], axis=0) if found else 0
                for number, eye in enumerate(found):
                    rows = eye_tears.lid(ctx, eye, obj)
                    if rows is None:
                        continue
                    made += _streams(ctx, v, obj, eye, rows, nose, places, number)
    finally:
        for pool in pools:
            pool.hide_viewport = False
        ctx.view_layer.update()
    if not made:
        raise ValueError(
            "没找到下眼睑或脸颊：objects 写有虹膜的物体，materials 写虹膜的材质，脸要正着、眼睛要睁开"
        )
    return Result(True, f"流下 {len(made)} 道泪", {"objects": made})


def _streams(ctx, v, obj, eye, rows, nose, places, number):
    middle, wide, right, up, out = eye
    holder = eye_tears._holder(ctx, eye, rows)
    if holder is None:
        return []
    inner_first = (nose - middle) @ right <= 0
    made, skin = [], None
    for order, place in enumerate(places):
        row = rows[round((0.04 + 0.92 * (place if inner_first else 1 - place)) * (len(rows) - 1))]
        start = Vector(middle + out * (0.35 * wide - row[2]) + right * row[0] + up * (row[1] - 0.02 * wide))
        skin = skin or Skin(holder, start)
        found = way(skin, start, Vector(up), wide, v["length"] * wide)
        if found is None:
            continue
        points, long = found
        width = v["width"] * wide
        mat = bpy.data.materials.new(f"{obj.name} 流泪")
        mat.node_tree.nodes.clear()
        mat.surface_render_method = "BLENDED"
        t = toon_nodes._Tree(mat.node_tree)
        dials = {
            "颜色": eye_tears._linear(v["color"]),
            "边线颜色": eye_tears._linear(v["edge"]),
            "流到哪": v["flow"],
            "滴得多快": v["speed"],
            "长宽比": long / width,
            "错开": number * 0.31 + order * 0.63,
        }
        node = t.node("ShaderNodeGroup", dials, node_tree=running())
        node.label = "流泪"
        t.node("ShaderNodeOutputMaterial", {0: node.outputs[0]})
        tear = strip(f"{obj.name} 流泪{number + 1}-{order + 1}", skin, points, width, 0.012 * wide, mat)
        tear[MARK] = obj.name
        tear.visible_shadow = False
        eye_tears.home(ctx, holder).objects.link(tear)
        eye_tears._follow(tear, holder, [skin.bind(p.co) for p in tear.data.vertices])
        made.append(tear.name)
    return made


REGISTRY.add(
    Operation(
        id="lookdev.eye_cry",
        label="流泪",
        description="泪从下眼睑沿着脸颊往下流：路线按脸的起伏自己算，泪珠在眼眶边鼓起、松开、一顿一顿滑下去，"
        "留下泪痕。表情和骨骼动画会跟着走。眼眶里的水用 lookdev.eye_tears",
        params=(
            Param("objects", "str", "有虹膜的物体，逗号分隔；留空为选中的", default=""),
            Param("materials", "str", "虹膜的材质名，逗号分隔；留空为全部", default=""),
            Param("places", "str", "从哪里流下来：0 内眼角，1 外眼角，逗号分隔可以多道", default="0.3"),
            Param(
                "flow",
                "float",
                "流到哪了：0 还没流，1 流到底；材质上叫“流到哪”，能打关键帧",
                default=1.0,
                min=0.0,
                max=1.0,
            ),
            Param("speed", "float", "后面的泪珠每帧走多少圈；0 是不再滴", default=0.012, min=0.0, max=1.0),
            Param("width", "float", "泪珠最宽处，占虹膜宽的比例", default=0.28, min=0.02, max=1.0),
            Param(
                "length",
                "float",
                "最多流多长，占虹膜宽的倍数；到下巴会自己停",
                default=4.0,
                min=0.3,
                max=20.0,
            ),
            Param("color", "str", "水的颜色 #RRGGBB", default="#C4E0FF"),
            Param("edge", "str", "边线的颜色 #RRGGBB", default="#5F8FC4"),
            Param("remove", "bool", "去掉", default=False),
        ),
        run=_run,
    )
)
