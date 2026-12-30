# SPDX-License-Identifier: GPL-3.0-only
"""Wet: beads, drops that run down and leave a trail, cloth that soaks dark, a film that shines.

Laid behind any material and before its paint. Where a drop sits is kept on the points of the mesh at rest, so
drops stay on the skin when it moves. A bead is a ball round a random point in space, cut by the surface: no
UV is needed. What a drop does to the paint under it is what a lens does: dark towards the light above, bright
at the far end.
"""

import math

from mathutils import Vector

from ..core.ops import REGISTRY, Operation, Param, Result
from . import behind, material_post, real_size, toon_nodes, toon_ops

SHINE, PAINT, VERSION = "MRelay 湿", "MRelay 湿 底色", 1
MARK, PLACE = material_post.WET, "mrelay_wet_place"
OPEN = "mrelay_wet_open"  # how much of the sky above is free: 1 all, 0 none
DIALS = (  # socket, value, highest
    ("淋湿多少", 1.0, 1.0),
    ("水珠大小", 0.01, 1000.0),
    ("水珠多少", 0.5, 1.0),
    ("小水珠", 0.5, 1.0),
    ("往下流的", 0.0, 1.0),
    ("流多快", 10.0, 10000.0),
    ("水膜", 0.0, 1.0),
    ("吸水变深", 0.0, 1.0),
    ("水光", 2.0, 20.0),
    ("鼓起", 0.6, 2.0),
    ("赛璐璐", 0.0, 1.0),
    ("要露天", 0.0, 1.0),
)
SIZE, SPEED = "mm", "mm/s"  # the widest drop, how fast it runs down: real ones
PRESETS = {
    "淋雨": {
        SIZE: 5,
        SPEED: 40,
        "水珠多少": 0.6,
        "小水珠": 0.7,
        "往下流的": 0.5,
        "水膜": 0.4,
        "吸水变深": 0.6,
    },
    "湿透": {
        SIZE: 5,
        SPEED: 60,
        "水珠多少": 0.2,
        "小水珠": 0.3,
        "往下流的": 0.5,
        "水膜": 1.0,
        "吸水变深": 1.0,
    },
    "冷凝": {SIZE: 3, SPEED: 15, "水珠多少": 0.8, "小水珠": 1.0, "往下流的": 0.12},
    "赛璐璐水珠": {SIZE: 14, SPEED: 60, "水珠多少": 0.35, "小水珠": 0.0, "往下流的": 0.35}
    | {"吸水变深": 0.4, "鼓起": 1.1, "赛璐璐": 1.0},
}
# Sweat is a layer of its own: fine beads out of the skin and a shine, on skin that may be rained on as well.
SWEAT = {
    "微汗": {SIZE: 1.2, SPEED: 5, "水珠多少": 0.1, "小水珠": 0.5, "水膜": 0.35, "水光": 2.5, "鼓起": 0.5},
    "出汗": {SIZE: 2, SPEED: 10, "水珠多少": 0.35, "小水珠": 0.7, "往下流的": 0.1, "水膜": 0.6, "水光": 3.0},
    "大汗": {SIZE: 3, SPEED: 20, "水珠多少": 0.5, "小水珠": 0.9, "往下流的": 0.35, "水膜": 0.9, "水光": 3.5},
    "赛璐璐汗": {
        SIZE: 12,
        SPEED: 20,
        "水珠多少": 0.3,
        "小水珠": 0.0,
        "往下流的": 0.2,
        "鼓起": 1.1,
        "赛璐璐": 1.0,
    },
}


def _cap(t, *parts):
    """Height of a round cap, 1 in the middle, 0 from where the squares of the parts add up to 1."""
    m, total = t.math, 0.0
    for part in parts:
        total = m("MULTIPLY_ADD", part, part, total)
    return m("SQRT", m("MAXIMUM", m("SUBTRACT", 1.0, total), 0.0))


def _water(t, i):
    """[drop 0..1, normal of the water, how soaked it is here]."""
    m, vec = t.math, t.vec
    place = t.node("ShaderNodeAttribute", attribute_name=PLACE).outputs["Vector"]
    place = vec(
        "SCALE", place, m("DIVIDE", 2.0, m("MAXIMUM", i["水珠大小"], 1e-9))
    )  # one is half the widest drop
    wobble = t.node("ShaderNodeTexNoise", {"Vector": place, "Scale": 0.35, "Detail": 1.0}).outputs["Color"]
    wobble = vec("SUBTRACT", wobble, (0.5, 0.5, 0.5))
    bent = vec("ADD", place, vec("SCALE", wobble, 0.9))

    def cells(at, scale, **how):
        found = t.node("ShaderNodeTexVoronoi", {"Vector": at, "Scale": scale}, **how).outputs
        return found["Distance"], t.node("ShaderNodeSeparateColor", {0: found["Color"]}).outputs

    # Rain comes from above: what lies under a sleeve or a skirt stays dry.
    free = t.node("ShaderNodeAttribute", attribute_name=OPEN).outputs["Factor"]
    wet = m(
        "MULTIPLY", i["淋湿多少"], m("SUBTRACT", 1.0, m("MULTIPLY", i["要露天"], m("SUBTRACT", 1.0, free)))
    )

    def there(chance, share):
        return m("LESS_THAN", chance, m("MULTIPLY", share, wet))

    deep, tall = 0.0, 0.0
    for scale, share in ((0.4, "水珠多少"), (1.3, "小水珠")):
        far, luck = cells(bent, scale)
        wide = m("MULTIPLY_ADD", luck[0], 0.28, 0.12)
        drop = m("MULTIPLY", _cap(t, m("DIVIDE", far, wide)), there(luck[1], i[share]))
        deep = m("MAXIMUM", deep, drop)
        tall = m("MAXIMUM", tall, m("MULTIPLY", m("MULTIPLY", drop, wide), 1 / scale))

    # Running drops: every upright line in space has its own; it falls, waits, falls, and a thin trail stays.
    about = t.node("ShaderNodeNewGeometry").outputs
    lean = t.node("ShaderNodeSeparateXYZ", {0: about["Normal"]}).outputs[2]
    steep = t.step(m("SUBTRACT", 1.0, m("MULTIPLY", lean, lean)), 0.1, 0.5)
    up = t.node("ShaderNodeSeparateXYZ", {0: place}).outputs[2]
    time = m("MULTIPLY", t.node("GeometryNodeInputSceneTime").outputs["Seconds"], i["流多快"])
    winding = vec("ADD", place, vec("SCALE", wobble, 1.8))
    for apart, scale, turn in ((0.0, 0.3, 24.0), (31.7, 0.36, 31.0)):
        far, luck = cells(vec("ADD", winding, (apart, apart, 0.0)), scale, voronoi_dimensions="2D")
        clock = m("MULTIPLY", m("MULTIPLY", time, 1 / turn), m("MULTIPLY_ADD", luck[1], 1.2, 0.4))
        clock = m("MULTIPLY_ADD", luck[2], 7.0, clock)
        clock = m("MULTIPLY_ADD", m("SINE", m("MULTIPLY", clock, 37.7)), 0.02, clock)
        along = m("FRACT", m("MULTIPLY_ADD", up, 1 / turn, clock))
        wide = m("MULTIPLY_ADD", luck[0], 0.1, 0.17)
        half = m("MULTIPLY", wide, 1.4 / scale / turn)
        head = _cap(t, m("DIVIDE", far, wide), m("DIVIDE", m("SUBTRACT", along, half), half))
        thin = m("MAXIMUM", m("MULTIPLY", m("MULTIPLY", wide, 0.7), m("SUBTRACT", 1.0, along)), 1e-4)
        trail = m("MULTIPLY", _cap(t, m("DIVIDE", far, thin)), m("GREATER_THAN", along, half))
        runs = m("MULTIPLY", there(luck[1], i["往下流的"]), steep)
        head, trail = m("MULTIPLY", head, runs), m("MULTIPLY", trail, runs)
        deep = m("MAXIMUM", deep, m("MAXIMUM", head, trail))
        run = m("MAXIMUM", head, m("MULTIPLY", trail, 0.6))
        tall = m("MAXIMUM", tall, m("MULTIPLY", m("MULTIPLY", run, wide), 1 / scale))

    tall = m("MULTIPLY", m("MULTIPLY", tall, i["鼓起"]), m("MULTIPLY", i["水珠大小"], 0.5))
    normal = t.node("ShaderNodeBump", {"Height": tall, "Distance": 1.0, "Strength": 1.0}).outputs[0]
    # Soaking goes from patches to all of it.
    blot = t.node("ShaderNodeTexNoise", {"Vector": place, "Scale": 0.05, "Detail": 5.0}).outputs["Factor"]
    line = m("MULTIPLY_ADD", wet, -0.8, 0.9)
    soaked = t.step(blot, m("SUBTRACT", line, 0.06), m("ADD", line, 0.06))
    return deep, normal, soaked, about


def _group(name, kind):
    group, new = toon_nodes._group(name, "ShaderNodeTree", VERSION)
    if not new:
        return group, None, None
    for key, value, high in DIALS:
        toon_nodes._socket(group, key, "NodeSocketFloat", default=value, low=0.0, high=high)
    toon_nodes._socket(group, kind, f"NodeSocket{kind}", "OUTPUT")
    t = toon_nodes._Tree(group)
    return group, t, t.node("NodeGroupInput")


def shine_group():
    """What the water sends back, on top of the material."""
    group, t, given = _group(SHINE, "Shader")
    if t is None:
        return group
    toon_nodes._socket(group, "Shader", "NodeSocketShader")
    toon_nodes._socket(group, "Alpha", "NodeSocketFloat", default=1.0, low=0.0, high=1.0)
    i, m = given.outputs, t.math
    deep, normal, soaked, _ = _water(t, i)
    there = behind.solid(t, i["Alpha"])
    drop = t.step(deep, 0.0, 0.3)
    film = m("MULTIPLY", i["水膜"], soaked)
    back = t.node("ShaderNodeFresnel", {"IOR": 1.33, "Normal": normal}).outputs[0]
    back = m("MULTIPLY", m("MULTIPLY", back, i["水光"]), m("MAXIMUM", drop, film))
    back = m("MULTIPLY", back, m("MULTIPLY", there, m("SUBTRACT", 1.0, i["赛璐璐"])), clamp=True)
    rough = m("MULTIPLY_ADD", drop, -0.15, 0.18)
    gloss = {"Color": (1, 1, 1, 1), "Roughness": rough, "Normal": normal}
    gloss = t.node("ShaderNodeBsdfAnisotropic", gloss).outputs[0]
    out = t.node("ShaderNodeMixShader", {0: back, 1: i["Shader"], 2: gloss}).outputs[0]
    # Drawn by hand a drop has one white spot, up and to the left as it is seen
    # (in this space the camera looks along +Z).
    lit = t.vec("DOT_PRODUCT", normal, t.turn((-0.38, 0.5, -0.78), "NORMAL", "CAMERA", "WORLD"))
    spot = m("MULTIPLY", m("GREATER_THAN", lit, 0.93), m("GREATER_THAN", deep, 0.25))
    white = t.node("ShaderNodeEmission", {0: (1, 1, 1, 1), 1: 1.0}).outputs[0]
    spot = m("MULTIPLY", spot, m("MULTIPLY", there, i["赛璐璐"]))
    t.node("NodeGroupOutput", {0: t.node("ShaderNodeMixShader", {0: spot, 1: out, 2: white}).outputs[0]})
    return group


def paint_group():
    """The paint as it looks through the water."""
    group, t, given = _group(PAINT, "Color")
    if t is None:
        return group
    toon_nodes._socket(group, "底色", "NodeSocketColor", default=(0.8, 0.8, 0.8, 1))
    i, m = given.outputs, t.math
    deep, normal, soaked, about = _water(t, i)
    soak = m("MULTIPLY", m("MULTIPLY", soaked, i["吸水变深"]), 0.9)
    color = t.node("ShaderNodeGamma", {"Color": i["底色"], "Gamma": m("ADD", 1.0, soak)}).outputs[0]
    color = t.vec("SCALE", color, m("MULTIPLY_ADD", soak, -0.2, 1.0))
    drop = t.step(deep, 0.0, 0.15)
    tilt = t.vec("DOT_PRODUCT", t.vec("SUBTRACT", normal, about["Normal"]), (0.0, 0.0, 1.0))
    soft = m("MULTIPLY_ADD", m("MULTIPLY", tilt, drop), -0.7, 1.0)
    # By hand: a dark line round the drop, one lighter tone in the lower half.
    ring = m("MULTIPLY", m("GREATER_THAN", deep, 0.02), m("LESS_THAN", deep, 0.5))
    flat = m("MULTIPLY_ADD", m("MULTIPLY", m("LESS_THAN", tilt, -0.12), drop), 0.35, 1.0)
    flat = m("MULTIPLY", flat, m("MULTIPLY_ADD", ring, -0.6, 1.0))
    light = t.node("ShaderNodeMix", {0: i["赛璐璐"], 2: soft, 3: flat}).outputs[0]
    t.node("NodeGroupOutput", {0: t.vec("SCALE", color, m("MAXIMUM", light, 0.05))})
    return group


def settle(ctx, obj, on, sky=True):
    """Keeps where every point is at rest and how open the sky is over it; or forgets both."""
    mesh = obj.data
    sky = sky or (on and OPEN in mesh.attributes)  # the rain may need it still
    for name in (PLACE, OPEN):
        if old := mesh.attributes.get(name):
            mesh.attributes.remove(old)
    if not on:
        return
    basis = mesh.shape_keys.reference_key.data if mesh.shape_keys else mesh.vertices
    world, flat = obj.matrix_world, [0.0] * (3 * len(mesh.vertices))
    for k, point in enumerate(basis):
        flat[3 * k : 3 * k + 3] = world @ point.co
    mesh.attributes.new(PLACE, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", flat)
    if sky:
        mesh.attributes.new(OPEN, "FLOAT", "POINT").data.foreach_set("value", _sky(ctx, obj))
    mesh.update()


def forget(ctx, obj):
    """Drops what settle kept, unless a layer on the mesh still reads it."""
    marks = (MARK, material_post.SWEAT, material_post.SKIN, "mrelay_layers")
    if obj.type == "MESH" and not any(k in m for m in toon_ops._materials(obj) if m for k in marks):
        settle(ctx, obj, False)


def _sky(ctx, obj):
    """Looks up from every point as it stands now, away from the body, for something in the way.

    Rain slants: an upright leg gets wet, and under a skirt it does so again further down.
    """
    graph, far, off = ctx.evaluated_depsgraph_get(), real_size.mm(ctx, 20000), real_size.mm(ctx, 2)
    shown = obj.evaluated_get(graph).data
    points = shown.vertices if len(shown.vertices) == len(obj.data.vertices) else obj.data.vertices
    world, turn = obj.matrix_world, obj.matrix_world.to_3x3().inverted_safe().transposed()
    around = [k * math.tau / 6 + 0.2 for k in range(6)]
    rays = [Vector((0, 0, 1))]
    rays += [Vector((math.cos(a) * w, math.sin(a) * w, 1)).normalized() for w in (0.35, 0.8) for a in around]

    def seen(at, normal):
        out = [ray for ray in rays if ray.dot(normal) > -0.2]
        clear = sum(not ctx.scene.ray_cast(graph, at + normal * off, ray, distance=far)[0] for ray in out)
        return min(1.0, 1.5 * clear / len(out)) if out else 0.0

    free = []
    for point in points:
        at, normal = world @ point.co, (turn @ point.normal).normalized()
        # A sheet of cloth may face either way; inside a body the other way sees nothing.
        free.append(seen(at, normal) or seen(at, -normal))
    return free


def _strip(mat, mark):
    if done := behind.strip(mat, mark):
        behind.unpaint(mat, mark)
    return done


def _run(ctx, v, mark, presets):
    objects = toon_ops._targets(ctx, v["objects"], ("MESH",))
    mats = behind.chosen(objects, v["materials"], toon_ops._materials)
    if v["remove"]:
        done = 0
        for mat in mats:
            with material_post.lifted(mat):
                done += _strip(mat, mark)
            behind.together(objects, mat)
        for obj in objects:
            forget(ctx, obj)
        return Result(True, f"{done} 个材质擦干了", {"removed": done})
    if not mats:
        raise ValueError("这些物体上没有材质")
    given = dict(presets[v["preset"]])
    drop, speed = v["size"] or given.pop(SIZE), v["speed"] if v["speed"] >= 0 else given.pop(SPEED)
    how = {name: value for name, value, _ in DIALS} | {
        k: x for k, x in given.items() if k not in (SIZE, SPEED)
    }
    how |= {"淋湿多少": v["amount"], "水珠大小": real_size.mm(ctx, drop), "流多快": 2 * speed / drop}
    how["要露天"] = float(v.get("shelter", False))
    for key, name in (("beads", "水珠多少"), ("running", "往下流的"), ("soak", "吸水变深")):
        if v.get(key, -1) >= 0:
            how[name] = v[key]
    plain, label = [], "湿" if mark == MARK else "汗"
    for mat in [behind.apart(objects, m, toon_ops._materials) for m in mats]:
        with material_post.lifted(mat):
            _strip(mat, mark)
            if sockets := behind.colors(mat.node_tree):
                behind.paint(mat, mark, paint_group(), f"{label}底色", how, sockets)
            else:
                plain.append(mat.name)
            behind.lay(mat, mark, shine_group(), label, how)
    for obj in objects:
        settle(ctx, obj, True)
    note = real_size.note(ctx, objects)
    note += f"；{'、'.join(plain)} 没认出底色入口，只有反光" if plain else ""
    return Result(
        True,
        f"{len(mats)} 个材质有了{v['preset']}{note}",
        {"mm": drop, "size": how["水珠大小"], "plain": plain},
    )


def _dial(name, text, high=1.0):
    return Param(name, "float", f"{text}；-1 为跟着 preset", default=-1.0, min=-1.0, max=high)


def _params(presets, first):
    return (
        Param("objects", "str", "物体名，逗号分隔；留空为选中的", default=""),
        Param("materials", "str", "只处理这些材质，逗号分隔；留空为全部", default=""),
        Param("preset", "enum", "哪一种", default=first, choices=tuple(presets)),
        Param("amount", "float", "有多湿，0 是干的；节点上能打关键帧", default=1.0, min=0.0, max=1.0),
        Param("size", "float", "最大的水珠直径，毫米；0 为跟着 preset", default=0.0, min=0.0, max=1000.0),
        _dial("beads", "停着的水珠多少"),
        _dial("running", "往下流的多少"),
        _dial("speed", "流多快，每秒几毫米", 10000.0),
    )


SHELTER = Param("shelter", "bool", "上面有东西挡着的地方不淋湿", default=True)
GONE = Param("remove", "bool", "去掉", default=False)

REGISTRY.add(
    Operation(
        id="lookdev.wet",
        label="水滴湿润",
        description="雨水、往下流的水痕、布吸水变深、湿亮的水光。接在任何材质后面，写实和卡通都行，"
        "水珠跟着物体走，能单独去掉",
        params=(*_params(PRESETS, "淋雨"), _dial("soak", "布吸水后变深多少；皮肤用 0"), SHELTER, GONE),
        run=lambda ctx, v: _run(ctx, v, MARK, PRESETS),
    )
)
REGISTRY.add(
    Operation(
        id="lookdev.sweat",
        label="汗水",
        description="皮肤上的细汗珠、往下淌的汗、油亮的反光。和雨水、皮肤散射各是一层，能叠着用，能单独去掉",
        params=(*_params(SWEAT, "出汗"), GONE),
        run=lambda ctx, v: _run(ctx, v, material_post.SWEAT, SWEAT),
    )
)
