"""A stage for a picture: lights, backdrop, world and camera, all sized to the thing they show.

The two sets are the ones our own films were shot on, around a ball of 9 cm; everything scales from that.
"""

from __future__ import annotations

from math import cos, pi, radians, sin

import bpy
from mathutils import Matrix, Vector

from ..core.ops import REGISTRY, Operation, Param, Result
from . import squirt, toon_ops

STAGE = "摆拍台"
KEPT = "mrelay_showcase_kept"  # what the scene had before, on the scene
HID = "mrelay_showcase_hid"  # on a light that was put out
SHAPES = ("MESH", "CURVES", "CURVE", "SURFACE", "FONT", "META", "POINTCLOUD", "VOLUME")
BALL = 0.045  # half the size of the thing the sets were lit for, scene units

# where (from the middle of the thing), size, watts, colour
DARK = (
    ((-0.45, -0.35, 0.37), (0.18, 0.45), 2.6, (1, 0.93, 0.88)),
    ((0.5, 0.25, 0.27), (0.15, 0.5), 7, (0.75, 0.85, 1)),
    ((-0.4, 0.4, 0.22), (0.12, 0.4), 6, (1, 0.6, 0.8)),
    ((0.1, -0.1, 0.67), (0.5, 0.3), 1.2, (1, 1, 1)),
)
BRIGHT = (
    ((-0.6, -0.5, 0.63), (0.22, 0.22), 8.5, (1, 0.95, 0.9)),
    ((0.7, 0.35, 0.43), (0.25, 0.25), 9, (0.92, 0.95, 1)),
    ((0, -0.1, 1.03), (0.6, 0.6), 4, (1, 1, 1)),
    ((0.25, -1.1, 0.28), (0.5, 0.5), 5, (1, 1, 1)),
)
# lights, world, how bright the world is, backdrop
LOOKS = {
    "暗场": (DARK, (0.030, 0.016, 0.045), 1.0, None),
    "粉棚": (BRIGHT, (0.4, 0.34, 0.36), 0.45, (0.62, 0.34, 0.36)),
    "白棚": (BRIGHT, (0.4, 0.4, 0.4), 0.45, (0.62, 0.62, 0.62)),
}
ENGINES = ("快", "好", "不改")
CONTRAST = "AgX - Medium High Contrast"


def _corners(ctx, objects):
    deps, found = ctx.evaluated_depsgraph_get(), []
    for obj in objects:
        evaluated = obj.evaluated_get(deps)
        box = [Vector(c) for c in evaluated.bound_box]
        if len({tuple(c) for c in box}) > 1:  # nothing in it yet otherwise
            found += [evaluated.matrix_world @ c for c in box]
    return found


def _box(points):
    low = Vector([min(p[k] for p in points) for k in range(3)])
    high = Vector([max(p[k] for p in points) for k in range(3)])
    return low, high


def _subjects(ctx, names):
    stage = ctx.scene.collection.children.get(STAGE)
    ours = {o.name for o in stage.objects} if stage else set()
    if names.strip():
        found = [o for o in toon_ops._targets(ctx, names, SHAPES) if o.name not in ours]
    else:
        # What was squirted lands all over the table: it is not what the picture is of.
        found = [
            o
            for o in ctx.scene.objects
            if o.type in SHAPES
            and o.name not in ours
            and squirt.ON not in o
            and not o.hide_render
            and o.visible_get()
        ]
    if not found:
        raise ValueError("场景里没有能拍的东西；先做一个，或在 objects 里写物体名")
    return found


def _strike(scene):
    """Take the stage down and give the scene back what it had."""
    stage = scene.collection.children.get(STAGE)
    kept = scene.get(KEPT)
    if kept is None and stage is None:
        return False
    if stage:
        for obj in list(stage.objects):
            data, kind = obj.data, obj.type
            mats = [m for m in data.materials if m] if kind == "MESH" else []
            bpy.data.objects.remove(obj)
            {"LIGHT": bpy.data.lights, "CAMERA": bpy.data.cameras, "MESH": bpy.data.meshes}[kind].remove(data)
            for mat in mats:
                if not mat.users:
                    bpy.data.materials.remove(mat)
        bpy.data.collections.remove(stage)
    for obj in scene.objects:
        if obj.pop(HID, None):
            obj.hide_render = False
    if kept is not None:
        ours = scene.world
        scene.camera = kept.get("camera")
        scene.world = kept.get("world")
        if ours and ours.get(KEPT) and not ours.users:
            bpy.data.worlds.remove(ours)
        scene.render.engine = kept["engine"]
        scene.eevee.use_raytracing = bool(kept["raytracing"])
        scene.cycles.samples, scene.cycles.use_denoising = kept["samples"], bool(kept["denoise"])
        scene.view_settings.view_transform = kept["view"]
        scene.view_settings.look = kept["look"]
        del scene[KEPT]
    return True


def _keep(scene):
    kept = {
        "engine": scene.render.engine,
        "raytracing": scene.eevee.use_raytracing,
        "samples": scene.cycles.samples,
        "denoise": scene.cycles.use_denoising,
        "view": scene.view_settings.view_transform,
        "look": scene.view_settings.look,
    }
    if scene.camera:
        kept["camera"] = scene.camera
    if scene.world:
        kept["world"] = scene.world
    scene[KEPT] = kept


def _backdrop(stage, place, scale, floor, color):
    """A floor that bends up into the wall, so no line shows where they meet."""
    side = [(-1.5, 0.0), (0.55, 0.0)]
    side += [(0.55 + 0.5 * sin(a), 0.5 - 0.5 * cos(a)) for a in (pi / 48 * k for k in range(1, 25))]
    side.append((1.05, 2.5))
    verts = [(x, y, z) for x in (-3, 3) for y, z in side]
    n = len(side)
    data = bpy.data.meshes.new("背景纸")
    data.from_pydata(verts, [], [(i, i + n, i + n + 1, i + 1) for i in range(n - 1)])
    data.shade_smooth()
    mat = bpy.data.materials.new("背景纸")
    shader = next(k for k in mat.node_tree.nodes if k.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = 0.35
    data.materials.append(mat)
    obj = bpy.data.objects.new("背景纸", data)
    down = Matrix.Translation((0, 0, floor - place.translation.z))
    obj.matrix_world = down @ place @ Matrix.Scale(scale, 4)
    stage.objects.link(obj)


def _run(ctx, v):
    scene = ctx.scene
    if v["remove"]:
        return Result(True, "拆掉了，灯、镜头和背景都还原" if _strike(scene) else "没有搭过摆拍台")
    objects = _subjects(ctx, v["objects"])
    points = _corners(ctx, objects)
    if not points:
        raise ValueError("这些东西还没有形状，量不出大小")
    low, high = _box(points)
    half = max(high - low) / 2
    if half < 1e-6:
        raise ValueError("这些东西太小了，量不出大小")
    middle, scale = (low + high) / 2, half / BALL
    lights, sky, bright, paper = LOOKS[v["look"]]
    _strike(scene)
    _keep(scene)
    stage = bpy.data.collections.new(STAGE)
    scene.collection.children.link(stage)
    for obj in scene.objects:
        if obj.type == "LIGHT" and not obj.hide_render:
            obj.hide_render = obj[HID] = True
    turn = Matrix.Rotation(radians(v["angle"]), 4, "Z")
    place = Matrix.Translation(middle) @ turn

    for k, (at, size, watts, color) in enumerate(lights):
        data = bpy.data.lights.new(f"摆拍灯{k + 1}", "AREA")
        data.shape = "RECTANGLE"
        data.size, data.size_y = (s * scale for s in size)
        data.energy, data.color = watts * scale * scale * v["bright"], color
        obj = bpy.data.objects.new(data.name, data)
        where = place @ (Vector(at) * scale)
        aim = (middle - where).to_track_quat("-Z", "Y").to_matrix().to_4x4()
        obj.matrix_world = Matrix.Translation(where) @ aim
        stage.objects.link(obj)
    if paper:
        _backdrop(stage, place, scale, low.z, toon_ops._hex(v["color"]) if v["color"] else paper)
    world = bpy.data.worlds.new(STAGE)
    world[KEPT] = True
    back = next(k for k in world.node_tree.nodes if k.type == "BACKGROUND")
    if v["color"] and not paper:
        sky = toon_ops._hex(v["color"])
    back.inputs["Color"].default_value = (*sky[:3], 1)
    back.inputs["Strength"].default_value = bright
    scene.world = world

    data = bpy.data.cameras.new("摆拍镜头")
    data.lens = v["lens"]
    cam = bpy.data.objects.new(data.name, data)
    stage.objects.link(cam)
    scene.camera = cam
    rise = radians(v["rise"])
    away = turn @ Vector((0, -cos(rise), sin(rise)))
    facing = (-away).to_track_quat("-Z", "Y")
    to = middle + Vector((0, 0, v["higher"] * (high.z - low.z) / 2))
    wide, tall = scene.render.resolution_x, scene.render.resolution_y
    fit = data.sensor_width / 2 / data.lens
    fits = (fit * min(1, wide / tall), fit * min(1, tall / wide))
    back_off = 0.0
    for p in points:
        x, y, z = facing.inverted() @ (p - middle)
        back_off = max(back_off, abs(x) / fits[0] + z, abs(y) / fits[1] + z)
    back_off = back_off * 1.15 / v["close"]
    where = to + away * back_off
    if paper:
        where.z = max(where.z, low.z + half * 0.05)
        facing = (to - where).to_track_quat("-Z", "Y")
    cam.matrix_world = Matrix.Translation(where) @ facing.to_matrix().to_4x4()
    data.clip_start = back_off / 100
    data.clip_end = max(1000.0, back_off * 100)
    ctx.view_layer.update()
    if v["engine"] != "不改":
        scene.render.engine = "BLENDER_EEVEE" if v["engine"] == "快" else "CYCLES"
        scene.eevee.use_raytracing = True
        scene.cycles.samples, scene.cycles.use_denoising = 64, True
    # Eevee blurs a bubble by how far off the wall behind it is, so there everything stays sharp.
    if v["blur"] and scene.render.engine == "CYCLES":
        look = (to - where).normalized()
        hit = scene.ray_cast(ctx.evaluated_depsgraph_get(), where + look * data.clip_start, look)
        data.dof.use_dof = True
        data.dof.focus_distance = (hit[1] - where).length if hit[0] else back_off
        data.dof.aperture_fstop = 16.0

    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = CONTRAST
    except TypeError:
        pass  # another colour set-up: its own picture is left alone
    names = "、".join(o.name for o in objects[:3]) + ("等" if len(objects) > 3 else "")
    told = f"搭好了：{v['look']}，拍 {names}"
    inside = []
    for obj in scene.objects:
        if obj.name in stage.objects:
            continue
        if obj in objects or obj.type != "MESH" or obj.hide_render or squirt.ON in obj:
            continue
        if box := _corners(ctx, [obj]):
            a, b = _box(box)
            if any(all(a[k] < p[k] < b[k] for k in range(3)) for p in (where, middle)):
                inside.append(obj.name)
    if inside:
        told += f"。{'、'.join(inside)} 把主角或镜头包在里面了，会挡住，删掉或藏起来再拍"
    return Result(True, told, {"camera": cam.name, "in_the_way": inside})


REGISTRY.add(
    Operation(
        id="lookdev.showcase",
        label="摆拍台",
        description="出图前用：按东西的大小一次配好灯光、背景、环境和镜头，直接渲染就好看。"
        "泡泡、玻璃、水用暗场，衣服、酸奶、针织用粉棚或白棚。原来的灯先关掉，拆掉时全部还原",
        params=(
            Param("objects", "str", "主角，逗号分隔；留空为场景里看得见的全部", default=""),
            Param("look", "enum", "哪种棚", default="暗场", choices=tuple(LOOKS)),
            Param("color", "str", "背景颜色 #RRGGBB；留空按这种棚自己的", default=""),
            Param("angle", "float", "绕着主角转几度，0 为正面", default=0.0, min=-360, max=360),
            Param("rise", "float", "镜头俯视几度", default=8.0, min=-30, max=80),
            Param("close", "float", "拍多近：1 刚好装下，2 近一倍", default=1.0, min=0.2, max=10),
            Param("higher", "float", "对准哪：0 正中，1 最高处，-1 最低处", default=0.0, min=-1, max=1.5),
            Param("lens", "float", "焦距，毫米", default=75.0, min=10, max=300),
            Param("bright", "float", "灯多亮，倍数", default=1.0, min=0.01, max=100),
            Param("blur", "bool", "前后虚化，只在 Cycles 里有", default=True),
            Param(
                "engine",
                "enum",
                "快是 Eevee，出视频、试看用；好是 Cycles，泡泡和丝袜更真，出成图用",
                default="快",
                choices=ENGINES,
            ),
            Param("remove", "bool", "拆掉，还原成原来的样子", default=False),
        ),
        run=_run,
    )
)
