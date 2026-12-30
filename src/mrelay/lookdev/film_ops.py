# SPDX-License-Identifier: GPL-3.0-only
"""One step from a plain scene to a frame of an animated film, and back."""

from __future__ import annotations

import json

import bpy
from mathutils import Matrix, Vector

from ..core.ops import REGISTRY, Operation, Param, Result
from . import film, toon_ops

OWN_SKY = "mrelay_film_sky"
KEPT = "mrelay_film_kept"  # what the scene, the camera or a material had before
VALUES = (
    "Rim",
    "Shadow Fringe",
    "Shadow Rough",
    "Shade Wash",
    "Thin",
    "Film Shade",
    "Fringe Color",
    "Film Bounce",
)
PASSES = ("use_pass_z", "use_pass_normal", "use_pass_position")
AMOUNTS = tuple(film.MOODS["sunset"]["values"])


def _color(text):
    return list(toon_ops._hex(text))[:3]


def plain(mat):
    """Gives a material the values it had before the film look, which are for one camera and one mood."""
    if KEPT not in mat:
        return
    core = toon_ops.npr_node(mat)
    if core:
        for name, value in json.loads(mat[KEPT]).items():
            core.inputs[name].default_value = value
    del mat[KEPT]


def _put_back(ctx):
    """Undoes the last run: materials, camera, light, dust. The picture chain goes with toon_ops."""
    scene = ctx.scene
    film.clear_dust(scene)
    for mat in bpy.data.materials:
        plain(mat)
    for cam in bpy.data.cameras:
        if KEPT in cam:
            kept = json.loads(cam[KEPT])
            focus = bpy.data.objects.get(kept.pop("focus_object") or "")
            cam.dof.focus_object = focus
            for name, value in kept.items():
                setattr(cam.dof, name, value)
            del cam[KEPT]
    if KEPT in scene:
        kept, sun = json.loads(scene[KEPT]), scene.objects.get(toon_ops.SUN)
        if sun and kept["sun"]:
            sun.matrix_world = Matrix([kept["sun"][k : k + 4] for k in range(0, 16, 4)])
            sun.data.color = kept["color"]
        ours, scene.world = scene.world, bpy.data.worlds.get(kept["world"])
        if ours and OWN_SKY in ours and not ours.users:
            bpy.data.worlds.remove(ours)
        for name, value in kept["view"].items():
            setattr(scene.view_settings, name, value)
        scene.eevee.use_raytracing = kept["mirrors"]
        for layer in scene.view_layers:
            for name, value in zip(PASSES, kept["passes"].get(layer.name, ()), strict=False):
                setattr(layer, name, value)
        del scene[KEPT]


def _film(ctx, v):
    scene = ctx.scene
    if v["mood"] == "remove":
        known = KEPT in scene
        _put_back(ctx)
        if known:
            toon_ops._drop_post(scene)
        film.forget()
        return Result(True, "已拿掉画面效果" if known else "这个场景没有加过画面效果", {"mood": ""})
    camera = scene.camera
    if camera is None or camera.type != "CAMERA":
        raise ValueError("场景里没有相机：先摆好相机，画面效果是按镜头算的")
    target = scene.objects.get(v["focus"].strip()) if v["focus"].strip() else None
    if v["focus"].strip() and target is None:
        raise ValueError(f"场景里没有 {v['focus']}")
    mood = film.MOODS[v["mood"]]
    amounts = {k: mood["values"][k] if v[k] < 0 else v[k] for k in AMOUNTS}
    if not v["overlay"]:  # one asked for by name still comes
        amounts |= {k: max(v[k], 0.0) for k in film.OVERLAY}
    amounts = {k: a * v["strength"] for k, a in amounts.items()}
    _put_back(ctx)

    plain = [
        o.name
        for o in scene.objects
        if o.type == "MESH" and o.visible_get() and not any(map(toon_ops.npr_node, toon_ops._materials(o)))
    ]
    if plain and v["convert"]:
        style = toon_ops._with_defaults("lookdev.toon_apply", objects=",".join(plain), outline=v["outline"])
        toon_ops._apply(ctx, style | {"style": v["style"]})
    toon_ops._ensure_light(ctx)
    sun = scene.objects[toon_ops.SUN]
    ctx.view_layer.update()
    scene[KEPT] = json.dumps(
        {
            "sun": [x for row in sun.matrix_world for x in row],
            "color": list(sun.data.color),
            "passes": {layer.name: [getattr(layer, n) for n in PASSES] for layer in scene.view_layers},
            "world": scene.world.name if scene.world else "",
            "view": {n: getattr(scene.view_settings, n) for n in ("view_transform", "look")},
            "mirrors": scene.eevee.use_raytracing,
        }
    )
    if v["light"]:
        sun.matrix_world = film.turned(camera, *mood["sun"])
        sun.data.color = _color(mood["sun_color"])
    ctx.view_layer.update()
    if v["sky"]:
        world = bpy.data.worlds.new("MRelay Film Sky")
        world[OWN_SKY] = True
        toward = sun.matrix_world.to_quaternion() @ Vector((0, 0, 1))
        top, low = map(_color, mood["sky"])
        film.sky(world, toward, top, low, [x * 0.12 for x in _color(mood["haze"])], _color(mood["warm"]))
        scene.world = world
    if toon_ops.VIEW not in scene:  # toon_color has chosen another
        scene.view_settings.view_transform, scene.view_settings.look = "Standard", "None"
    scene.eevee.use_raytracing = True  # metal shows its surroundings

    place = camera.matrix_world.translation
    ahead = camera.matrix_world.to_quaternion() @ Vector((0, 0, -1))
    if target:
        middle = sum((target.matrix_world @ Vector(c) for c in target.bound_box), Vector()) / 8
        distance = max((middle - place).dot(ahead), 0.01)
    else:
        distance = _looked_at(ctx, place, ahead)
    tall = distance * camera.data.sensor_width / camera.data.lens * 0.5  # about half the width seen there

    shade = _mix((1.0, 1.0, 1.0), _color(mood["shade"]), amounts["shade"])
    wanted = {
        "Shadow Fringe": tall * 0.14 * amounts["fringe"],
        "Shadow Rough": amounts["rough"],
        "Shade Wash": 0.6 * amounts["shade"],
        "Film Shade": (*shade, 1.0),
        "Fringe Color": (*_color(mood["edge"]), 1.0),
        "Film Bounce": (*_mix((1.0, 1.0, 1.0), _color(mood["bounce"]), amounts["shade"]), 1.0),
    }
    thin = toon_ops._targets(ctx, v["thin"], toon_ops.SHAPES) if v["thin"].strip() else []
    thin = {m for o in thin for m in toon_ops._materials(o)}
    mats = {m for o in toon_ops._all_toon(scene, toon_ops.SHAPES) for m in toon_ops._materials(o)}
    locked = 0
    for mat in filter(toon_ops.npr_node, mats):
        core = toon_ops.npr_node(mat)
        if not mat.is_editable or any(n not in core.inputs for n in VALUES):
            locked += 1
            continue
        old = {n: core.inputs[n].default_value for n in VALUES}
        mat[KEPT] = json.dumps({n: x if isinstance(x, float) else list(x) for n, x in old.items()})
        rim = {"Rim": max(old["Rim"], amounts["rim"])} if old["Rim"] > 0 else {}
        for name, value in (wanted | rim | ({"Thin": 1.0} if mat in thin else {})).items():
            core.inputs[name].default_value = value

    dof = camera.data.dof
    if amounts["blur"]:
        camera.data[KEPT] = json.dumps(
            {
                "use_dof": dof.use_dof,
                "focus_object": dof.focus_object.name if dof.focus_object else "",
                "focus_distance": dof.focus_distance,
                "aperture_fstop": dof.aperture_fstop,
            }
        )
        dof.use_dof, dof.focus_object, dof.focus_distance = True, None, distance
        # A lens as wide as keeps the same blur whatever the size of the scene.
        opening = 0.022 * amounts["blur"] * distance
        dof.aperture_fstop = max(camera.data.lens * 0.001 / opening, 0.01)
    for layer in scene.view_layers:
        for name in PASSES:
            setattr(layer, name, True)

    wide, high = (n * scene.render.resolution_percentage / 100 for n in _size(scene))
    chain = {
        **{
            k: amounts[k]
            for k in (
                "beams",
                "star",
                "glow",
                "air",
                "grade",
                "paint",
                "leaks",
                "edges",
                "brush",
                "gleam",
                "wear",
                "wet",
                "sink",
            )
        },
        "haze": _color(mood["haze"]),
        "warm": _color(mood["warm"]),
        "cool": _color(mood["cool"]),
        "beam": _color(mood["beam"]),
        "sun": film.sun_on_screen(scene, camera, sun),
        "leak": [_color(c) for c in mood["leak"]],
        **_view(camera, sun, place + ahead * distance, place),
        "size": tall,
        "near": distance * 1.25,
        "far": distance * 3.0,
        "aspect": wide / high,
        "height": high,
        "bright": 1.0,
    }
    toon_ops._post(ctx, {"bloom": 0.2 * amounts["glow"], "exposure": 0.0, "saturation": 1.0, "vignette": 0.0,
                         "tone": 0.35 * amounts["grade"], "film": chain})  # fmt: skip
    side = 1.0 if chain["sun"][0] < 0.5 else -1.0
    film.dust(scene, camera, distance, amounts["dust"], [_color(c) for c in mood["dust"]], side)
    note = f"；{locked} 个材质改不了或版本太旧，先运行 lookdev.toon_apply" if locked else ""
    return Result(
        True,
        f"画面已调成“{mood['label']}”{note}。想轻一点调 strength，单项觉得过了把那一项写小",
        {
            "mood": v["mood"],
            "amounts": amounts,
            "converted": plain if v["convert"] else [],
            "focus": distance,
        },
    )


def _view(camera, sun, middle, place):
    """Directions the surface paint needs: the camera's own, the light, and where flat things mirror to."""
    turn = camera.matrix_world.to_quaternion()
    across, high = turn @ Vector((1, 0, 0)), turn @ Vector((0, 1, 0))
    facing = (middle - place).normalized().reflect(Vector((0, 0, 1)))
    lamp = sun.matrix_world.to_quaternion() @ Vector((0, 0, 1))
    given = {"eye": place, "lamp": lamp, "facing": facing, "across": across, "high": high, "middle": middle}
    # Which side of the frame the light is on.
    return {name: list(way) for name, way in given.items()} | {"aim": 1.0 if lamp.dot(across) < 0 else -1.0}


def _mix(a, b, amount):
    return [x + (y - x) * amount for x, y in zip(a, b, strict=True)]


def _size(scene):
    return scene.render.resolution_x, scene.render.resolution_y


def _looked_at(ctx, place, ahead):
    hit, spot, *_ = ctx.scene.ray_cast(ctx.evaluated_depsgraph_get(), place, ahead)
    if hit:
        return max((spot - place).dot(ahead), 0.01)
    away = [(o.matrix_world.translation - place).dot(ahead) for o in ctx.scene.objects if o.type == "MESH"]
    return max(min((d for d in away if d > 0.01), default=5.0), 0.01)


def _amount(name, text):
    return Param(name, "float", f"{text}；-1 用这种气氛自带的", default=-1.0, min=-1.0, max=1.0)


REGISTRY.add(
    Operation(
        id="lookdev.toon_film",
        label="动画电影画面",
        description="一步把当前镜头做成动画电影的画面：没换过材质的先换成卡通材质，再按气氛布光、压深阴影、"
        "给投影加暖边，加光束、星芒、柔光、远处的空气、冷暖分色、景深和飘落的光点。"
        "写 mood=remove 全部拿掉",
        params=(
            Param(
                "mood",
                "enum",
                "气氛：" + "；".join(f"{k} {m['label']}" for k, m in film.MOODS.items()) + "；remove 拿掉",
                default="sunset",
                choices=(*film.MOODS, "remove"),
            ),
            Param("strength", "float", "总强度", default=1.0, min=0.0, max=1.0),
            Param("focus", "str", "对焦的物体；留空对画面正中的东西", default=""),
            Param("thin", "str", "透光的薄东西，逗号分隔：花瓣、树叶、纸、窗帘", default=""),
            Param("light", "bool", "按气氛摆主光；关掉就用现在的主光", default=True),
            Param(
                "overlay",
                "bool",
                "叠加层：光束、星芒、漏光、光点、空气、分色、柔光。默认关，先把物体本身的质感看准",
                default=False,
            ),
            Param("sky", "bool", "空着的背景画成天空", default=True),
            Param("convert", "bool", "没有卡通材质的物体先换上", default=True),
            Param("style", "enum", "换材质时用的风格", default="pbr", choices=toon_ops.toon.STYLES),
            Param("outline", "float", "换材质时的描边粗细，0 不描", default=0.0, min=0.0, max=10.0),
            _amount("beams", "光束"),
            _amount("star", "高光的星芒"),
            _amount("glow", "柔光"),
            _amount("air", "远处的空气"),
            _amount("grade", "冷暖分色"),
            _amount("paint", "远处的手绘感"),
            _amount("fringe", "投影边缘的暖色宽度"),
            _amount("rough", "投影边缘的毛糙"),
            _amount("shade", "阴影压深"),
            _amount("rim", "逆光的轮廓光"),
            _amount("dust", "飘落的光点"),
            _amount("blur", "景深"),
            _amount("leaks", "彩色漏光"),
            _amount("edges", "凸边上断续的亮线"),
            _amount("brush", "表面手绘的色块"),
            _amount("gleam", "平滑表面上灯和窗的倒影"),
            _amount("wear", "磕痕和划痕，石头、铸铁用"),
            _amount("wet", "雨后积水：平地上的水洼映出天空，深色的东西最明显"),
            _amount("sink", "离镜头近的地面沉进冷色"),
        ),
        run=_film,
    )
)
