"""Tears that stand in the eye: a strip of water along the lower lid.

The lid is found by looking at the face from the front: going up from the cheek, the first place where the
surface falls back is the edge of the lid. That works on any face, however it is split into meshes. The top
of the water, its bright rim and the glints move in the shader, by the Scene Time node; the strip lies still.
"""

import contextlib

import bpy
import numpy as np
from mathutils import Color, Matrix, Vector
from mathutils.kdtree import KDTree

from ..core.ops import REGISTRY, Operation, Param, Result
from . import eye_ops, toon_nodes, toon_ops

MARK = "mrelay_tears"
NAME = "MRelay 眼泪"
ALONG, UP = 64, 8


@contextlib.contextmanager
def resting(ctx):
    """Every rig at rest and every face without expression: what is made then follows both, once."""
    rigs = [(a, a.pose_position) for a in bpy.data.armatures if a.pose_position != "REST"]
    faces = [
        (o, o.show_only_shape_key, o.active_shape_key_index)
        for o in ctx.scene.objects
        if o.type == "MESH" and o.data.shape_keys
    ]
    try:
        for rig, _ in rigs:
            rig.pose_position = "REST"
        for obj, _, _ in faces:
            obj.active_shape_key_index, obj.show_only_shape_key = 0, True
        ctx.view_layer.update()
        yield
    finally:
        for rig, was in rigs:
            rig.pose_position = was
        for obj, only, index in faces:
            obj.show_only_shape_key, obj.active_shape_key_index = only, index
        ctx.view_layer.update()


def eyes(obj, indices):
    """[(middle, width, right, up, out)] in the world, one for each eye among the faces of these slots."""
    mesh, world = obj.data, obj.matrix_world
    faces = [p for p in mesh.polygons if p.material_index in indices]
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for face in faces:
        for vertex in face.vertices:
            parent[find(vertex)] = find(face.vertices[0])
    islands = {}
    for face in faces:
        islands.setdefault(find(face.vertices[0]), []).append(face)
    if not islands:
        return []
    area = {k: sum(p.area for p in v) for k, v in islands.items()}
    big = [islands[k] for k in islands if area[k] > 0.4 * max(area.values())]  # not the painted lights
    uv = mesh.uv_layers.active.data
    ups, spots, turn = [], [], world.to_3x3()
    out = np.zeros(3)
    for faces in big:
        at = np.array([world @ mesh.vertices[v].co for p in faces for v in p.vertices])
        flat = np.array([[*uv[k].uv, 1.0] for p in faces for k in p.loop_indices])
        ups.append(np.linalg.lstsq(flat, at, rcond=None)[0][1])
        out += np.sum([np.array(turn @ p.normal) * p.area for p in faces], axis=0)
        spots.append(at)
    # Both eyes look outwards a little; together they look where the face looks.
    out /= np.linalg.norm(out)
    up = np.sum([u / np.linalg.norm(u) for u in ups], axis=0)
    up -= out * (up @ out)
    up /= np.linalg.norm(up)
    right = np.cross(up, out)
    found = []
    for at in spots:
        side, lift, depth = at @ right, at @ up, at @ out
        middle = right * np.mean([side.min(), side.max()]) + up * np.mean([lift.min(), lift.max()])
        found.append((middle + out * depth.max(), np.ptp(side), right, up, out))
    return found


def _hit(ctx, start, back, far):
    """(how far down a ray the first face that is turned this way lies, the object it belongs to)"""
    graph, gone = ctx.evaluated_depsgraph_get(), 0.0
    for _ in range(12):
        hit, at, normal, _face, obj, _turn = ctx.scene.ray_cast(
            graph, start + back * gone, back, distance=far - gone
        )
        if not hit:
            break
        gone = (at - start).length
        if normal.dot(back) < 0:  # an outline hull shows its back
            return gone, obj.original
        gone += far * 1e-4
    return far, None


def lid(ctx, eye, obj):
    """The edge of the lower lid: rows of (sideways, height, depth of the lid, depth of the eye)."""
    middle, wide, right, up, out = eye
    middle, right, up, back = Vector(middle), Vector(right), Vector(up), -Vector(out)
    front, far, step = 0.35 * wide, 1.6 * wide, wide / 90
    heights = np.arange(-0.95 * wide, 0.2 * wide, step)
    # A cornea or the shadow of the lashes may lie before the iris.
    own = {obj, _hit(ctx, middle - back * front, back, far)[1]}

    def edges(x):
        start = middle - back * front + right * x
        hits = [_hit(ctx, start + up * z, back, far) for z in heights]
        depth = np.array([h[0] for h in hits])
        found = []
        for k in range(len(hits) - 1):
            below, above = hits[k][1], hits[k + 1][1]
            falls = depth[k + 1] - depth[k] > 0.035 * wide  # a lid that stands out from the eye
            enters = above in own and depth[k + 1] > depth[k] - 0.03 * wide  # one that lies on it
            if below is not None and below not in own and (falls or enters):
                inside = above in own
                over = depth[k + 1 : k + 22]  # the iris may lie well before the white
                deep = over[over > depth[k] - 0.03 * wide].min(initial=depth[k + 1])
                found.append((heights[k] + step / 2, depth[k], deep, inside))
        return found

    # Straight below the iris. A lash of the lower lid may stand there, so its neighbours are asked too.
    starts = [[e for e in edges(x * wide) if e[0] < -0.1 * wide] for x in (-0.09, 0.0, 0.09)]
    starts = [max(e, key=lambda e: e[0]) for e in starts if e]
    if not starts:
        return None
    start = min(starts, key=lambda e: e[0])
    # Where the white is a mesh of the eye as well, the water ends with it and not on the lashes behind.
    rows = [(0.0, *start[:3])]
    for way in (-1, 1):
        last, missed = start, 0
        for k in range(1, 50):
            x, reach = way * k * wide / 30, 0.08 * wide * (1 + missed)
            near = [e for e in edges(x) if abs(e[0] - last[0]) < reach and abs(e[1] - last[1]) < 1.5 * reach]
            if start[3]:
                near = [e for e in near if e[3]]
            if abs(x) > 0.4 * wide:  # past the corner of the eye it would go on along the lashes
                drop = (0.035 if start[3] else 0.012) * wide * (1 + missed)
                near = [e for e in near if e[0] > last[0] - drop]
            if not near:  # a strand of hair may hang there
                missed += 1
                if missed > 4:
                    break
                continue
            last, missed = near[0], 0  # the lowest: lashes point upwards
            rows.append((x, *last[:3]))
    rows = np.array(sorted(rows))
    if len(rows) < 8:
        return None
    side = np.linspace(rows[0, 0], rows[-1, 0], ALONG)
    smooth = [side]
    for column in rows.T[1:]:
        padded = np.pad(np.interp(side, rows[:, 0], column), 8, mode="reflect", reflect_type="odd")
        steady = np.median(np.lib.stride_tricks.sliding_window_view(padded, 7), axis=1)
        soft = np.hanning(13)[1:-1]
        smooth.append(np.convolve(steady, soft / soft.sum(), "valid"))
    return np.stack(smooth, axis=1)


def strip(name, eye, rows, height, mat):
    """The water: lies on the lid below and leans against the eye above."""
    middle, wide, right, up, out = eye
    along = np.linspace(0, 1, ALONG)
    tall = height * wide * np.sin(np.pi * np.clip(along, 0.004, 0.996)) ** 0.55
    rise = np.linspace(0, 1, UP)
    points = []
    front = middle + out * 0.35 * wide  # where depth is counted from
    for (x, z, near, deep), high in zip(rows, tall, strict=True):
        for r in rise:
            depth = deep + (near - deep) * (1 - r) ** 2 - 0.012 * wide
            points.append(front + right * x + up * (z - 0.012 * wide + r * high) - out * depth)
    faces = [
        (a * UP + b, (a + 1) * UP + b, (a + 1) * UP + b + 1, a * UP + b + 1)
        for a in range(ALONG - 1)
        for b in range(UP - 1)
    ]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([Vector(p) for p in points], [], faces)
    layer = mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        a, b = divmod(loop.vertex_index, UP)
        layer.data[loop.index].uv = along[a], rise[b]
    mesh.materials.append(mat)
    mesh.shade_smooth()
    return bpy.data.objects.new(name, mesh)


def water():
    """The material's group: water that trembles, a bright rim on it and lights in it."""
    old = bpy.data.node_groups.get(NAME)
    if old:
        return old
    tree = bpy.data.node_groups.new(NAME, "ShaderNodeTree")
    dials = (
        ("泪量", 0.7, 0.0, 1.0),
        ("晃动", 0.5, 0.0, 2.0),
        ("晃动快慢", 0.25, 0.0, 10.0),
        ("水的浓淡", 0.42, 0.0, 1.0),
        ("亮边", 1.0, 0.0, 1.0),
        ("亮点", 1.0, 0.0, 2.0),
        ("长宽比", 8.0, 0.1, 100.0),
        ("错开", 0.0, 0.0, 100.0),
    )
    color = tree.interface.new_socket("颜色", in_out="INPUT", socket_type="NodeSocketColor")
    color.default_value = (0.86, 0.94, 1.0, 1.0)
    for name, value, low, high in dials:
        socket = tree.interface.new_socket(name, in_out="INPUT", socket_type="NodeSocketFloat")
        socket.default_value, socket.min_value, socket.max_value = value, low, high
    tree.interface.new_socket("Shader", in_out="OUTPUT", socket_type="NodeSocketShader")
    given = tree.nodes.new("NodeGroupInput").outputs
    t = toon_nodes._Tree(tree)
    m = t.math
    u, v, _ = t.node("ShaderNodeSeparateXYZ", {0: t.node("ShaderNodeTexCoord").outputs["UV"]}).outputs
    frame = t.node("GeometryNodeInputSceneTime").outputs["Frame"]
    clock = m("MULTIPLY_ADD", frame, given["晃动快慢"], given["错开"])

    def wave(often, fast, much):
        return m("MULTIPLY", m("SINE", m("MULTIPLY_ADD", u, often, m("MULTIPLY", clock, fast))), much)

    # The top of the water: a slow swell with quick small ripples running the other way.
    swell = m("ADD", m("ADD", wave(7.0, 0.6, 0.12), wave(17.0, -1.0, 0.07)), wave(33.0, 1.7, 0.03))
    swell = m("MULTIPLY", swell, given["晃动"])
    top = m("MULTIPLY", given["泪量"], m("ADD", 0.9, swell))
    under = m("SUBTRACT", top, v)  # above 0 in the water
    inside = _step(t, under, 0.0, 0.05)
    # The rim: thin, thicker where the swell stands high, and broken here and there.
    thick = m("MULTIPLY_ADD", swell, 0.6, 0.12)
    rim = m("MULTIPLY", inside, m("SUBTRACT", 1.0, _step(t, under, m("MULTIPLY", thick, 0.6), thick)))
    gap = _step(t, m("ADD", wave(11.0, 0.35, 0.5), wave(23.0, -0.5, 0.35)), -0.55, -0.2)
    rim = m("MULTIPLY", m("MULTIPLY", rim, gap), given["亮边"])
    # Lights: drops of light that sit in the water and tremble, bigger at both ends.
    lights = 0.0
    for at, size, turn in ((0.17, 0.30, 0.0), (0.27, 0.13, 1.9), (0.74, 0.16, 3.1), (0.84, 0.36, 4.4)):
        beat = m("SINE", m("MULTIPLY_ADD", clock, 0.9, turn))
        x = m("SUBTRACT", u, m("MULTIPLY_ADD", m("MULTIPLY", beat, given["晃动"]), 0.008, at))
        y = m("SUBTRACT", v, m("MULTIPLY", top, 0.5))
        x = m("MULTIPLY", x, m("MULTIPLY", given["长宽比"], 0.62))
        away = m("SQRT", m("MULTIPLY_ADD", x, x, m("MULTIPLY", y, y)))
        big = m("MULTIPLY", m("MULTIPLY_ADD", m("MULTIPLY", beat, given["晃动"]), 0.18, 1.0), size)
        big = m("MULTIPLY", big, given["泪量"])
        spot = m("SUBTRACT", 1.0, _step(t, away, m("MULTIPLY", big, 0.8), big))
        lights = m("MAXIMUM", spot, lights)
    lights = m("MULTIPLY", m("MULTIPLY", lights, inside), given["亮点"])
    # The water itself: hardly there above, whiter towards the lid.
    body = m("MULTIPLY", inside, m("MULTIPLY", given["水的浓淡"], m("SUBTRACT", 1.3, v)))
    bright = m("MINIMUM", m("MAXIMUM", rim, lights), 1.0)
    cover = m("MINIMUM", m("MAXIMUM", body, bright), 1.0)
    color = t.mix(bright, given["颜色"], (1.0, 1.0, 1.0, 1.0))
    glow = t.node("ShaderNodeEmission", {"Color": color}).outputs[0]
    clear = t.node("ShaderNodeBsdfTransparent").outputs[0]
    out = t.node("ShaderNodeMixShader", {0: cover, 1: clear, 2: glow}).outputs[0]
    t.node("NodeGroupOutput", {"Shader": out})
    return tree


def _step(t, value, low, high):
    return t.node("ShaderNodeMapRange", {0: value, 1: low, 2: high}, interpolation_type="SMOOTHSTEP").outputs[
        0
    ]


def _follow(tear, holder, bound=None):
    """The water goes where the skin goes: bones and shape keys, a blink as well.

    bound: for each vertex of the water, vertices of the skin and how much of each; without it, the vertex
    of the lid that is nearest to the foot of the water.
    """
    inverse = holder.matrix_world.inverted()
    tear.data.transform(inverse @ tear.matrix_world)
    tear.matrix_world = Matrix.Identity(4)
    tear.parent = holder
    mesh = holder.data
    if bound is None:
        tree = KDTree(len(mesh.vertices))
        for vertex in mesh.vertices:
            tree.insert(vertex.co, vertex.index)
        tree.balance()
        feet = [tree.find(tear.data.vertices[k - k % UP].co)[1] for k in range(ALONG * UP)]
        bound = [((foot,), (1.0,)) for foot in feet]
    names = [g.name for g in holder.vertex_groups]
    for modifier in holder.modifiers:
        if modifier.type == "ARMATURE":
            groups = [tear.vertex_groups.new(name=n) for n in names]
            for k, (sources, much) in enumerate(bound):
                for source, part in zip(sources, much, strict=True):
                    for weight in mesh.vertices[source].groups:
                        groups[weight.group].add([k], weight.weight * part, "ADD")
            own = tear.modifiers.new(modifier.name, "ARMATURE")
            own.object, own.use_vertex_groups = modifier.object, True
            break
    keys = mesh.shape_keys
    if not keys:
        return
    for key in keys.key_blocks[1:]:
        shift = {n: key.data[n].co - key.relative_key.data[n].co for ids, _ in bound for n in ids}
        moved = [
            sum((shift[n] * float(a) for n, a in zip(ids, much, strict=True)), Vector())
            for ids, much in bound
        ]
        if max(m.length for m in moved) < 1e-6:
            continue
        if not tear.data.shape_keys:
            tear.shape_key_add(name="Basis")
        own = tear.shape_key_add(name=key.name)
        own.slider_min, own.slider_max = key.slider_min, key.slider_max
        own.value = key.value
        for k, much in enumerate(moved):
            own.data[k].co = tear.data.vertices[k].co + much
        driver = own.driver_add("value").driver
        driver.type = "AVERAGE"
        variable = driver.variables.new()
        variable.targets[0].id_type, variable.targets[0].id = "KEY", keys
        variable.targets[0].data_path = f'key_blocks["{bpy.utils.escape_identifier(key.name)}"].value'


def _holder(ctx, eye, rows):
    """The object the lid belongs to."""
    middle, wide, right, up, out = eye
    x, z = rows[ALONG // 2, :2]
    start = middle + out * 0.35 * wide + right * x + up * (z - 0.03 * wide)
    graph, at = ctx.evaluated_depsgraph_get(), Vector(start)
    for _ in range(12):
        hit, spot, normal, _, obj, _ = ctx.scene.ray_cast(graph, at, -Vector(out), distance=2 * wide)
        if not hit:
            return None
        if normal.dot(Vector(out)) > 0:
            return obj.original
        at = spot - Vector(out) * wide * 1e-4
    return None


def slots(objects, materials):
    """For each object the slots that hold the iris."""
    only = {n.strip() for n in materials.replace("，", ",").split(",") if n.strip()}
    known = {m.name for o in objects for m in o.data.materials if m}
    if only - known:
        raise ValueError(f"这些物体上没有材质 {'、'.join(sorted(only - known))}")
    for obj in objects:
        if not obj.data.uv_layers:
            raise ValueError(f"{obj.name} 没有 UV，分不出眼睛的上下")
    return [
        {k for k, m in enumerate(o.data.materials) if m and (not only or m.name in only)} or {0}
        for o in objects
    ]


def home(ctx, holder):
    """A collection of the holder that is in the scene."""
    shown = {ctx.scene.collection, *ctx.scene.collection.children_recursive}
    return next((c for c in holder.users_collection if c in shown), ctx.scene.collection)


def _clear(objects, mark=MARK):
    gone = [o for o in bpy.data.objects if o.get(mark) in {x.name for x in objects}]
    for obj in gone:
        mesh = obj.data
        bpy.data.objects.remove(obj)
        if not mesh.users:
            bpy.data.meshes.remove(mesh)
    return len(gone)


def _run(ctx, v):
    objects = [o for o in toon_ops._targets(ctx, v["objects"], ("MESH",)) if not o.get(MARK)]
    irises = slots(objects, v["materials"])
    gone = _clear(objects)
    if v["remove"]:
        return Result(True, f"去掉了 {gone} 条眼泪", {"removed": gone})
    made, missed = [], 0
    with resting(ctx):  # all are looked for first: water that is there would be taken for the lid
        looked = [
            [(eye, lid(ctx, eye, obj)) for eye in eyes(obj, own)]
            for obj, own in zip(objects, irises, strict=True)
        ]
        homes = [[r is not None and _holder(ctx, e, r) for e, r in found] for found in looked]
    for obj, found, holders in zip(objects, looked, homes, strict=True):
        for number, (eye, rows) in enumerate(found):
            if rows is None:
                missed += 1
                continue
            mat = bpy.data.materials.new(f"{obj.name} 眼泪")
            mat.node_tree.nodes.clear()
            mat.surface_render_method = "BLENDED"
            t = toon_nodes._Tree(mat.node_tree)
            long = rows[-1, 0] - rows[0, 0]
            dials = {
                "颜色": _linear(v["color"]),
                "泪量": v["amount"],
                "晃动": v["sway"],
                "晃动快慢": v["speed"],
                "长宽比": long / (v["height"] * eye[1]),
                "错开": number * 2.4,
            }
            node = t.node("ShaderNodeGroup", dials, node_tree=water())
            node.label = "眼泪"
            t.node("ShaderNodeOutputMaterial", {0: node.outputs[0]})
            tear = strip(f"{obj.name} 眼泪{number + 1}", eye, rows, v["height"], mat)
            tear[MARK] = obj.name
            tear.visible_shadow = False
            holder = holders[number] or obj
            home(ctx, holder).objects.link(tear)
            _follow(tear, holder)
            made.append(tear.name)
    if not made:
        raise ValueError("没找到下眼睑：objects 写有虹膜的物体，materials 写虹膜的材质，脸要正着、眼睛要睁开")
    note = f"；{missed} 只眼睛没找到下眼睑" if missed else ""
    return Result(True, f"{len(made)} 只眼睛含了泪{note}", {"objects": made})


def _linear(text):
    return (*Color(eye_ops._screen(text)).from_srgb_to_scene_linear(), 1.0)


REGISTRY.add(
    Operation(
        id="lookdev.eye_tears",
        label="眼里含泪",
        description="自动找到下眼睑，沿着它放一汪会晃的泪水：亮边、亮点都在动，眨眼和骨骼动画会跟着走。"
        "虹膜里的水光用 lookdev.eye_parallax 的 glitter",
        params=(
            Param("objects", "str", "有虹膜的物体，逗号分隔；留空为选中的", default=""),
            Param("materials", "str", "虹膜的材质名，逗号分隔；留空为全部", default=""),
            Param("height", "float", "泪水最高处，占虹膜宽的比例", default=0.2, min=0.02, max=0.6),
            Param("amount", "float", "含了多少泪；能在材质上打关键帧", default=0.8, min=0.0, max=1.0),
            Param("sway", "float", "水面晃得多厉害", default=0.6, min=0.0, max=2.0),
            Param("speed", "float", "晃得多快，每帧走多少弧度", default=0.25, min=0.0, max=10.0),
            Param("color", "str", "水的颜色 #RRGGBB", default="#C4E0FF"),
            Param("remove", "bool", "去掉", default=False),
        ),
        run=_run,
    )
)
