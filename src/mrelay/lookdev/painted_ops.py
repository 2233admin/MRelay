# SPDX-License-Identifier: GPL-3.0-only
"""Operations for painted backgrounds: surfaces, and grass with flowers."""

from __future__ import annotations

import math

import bpy

from ..core.ops import REGISTRY, Operation, Param, Result
from . import painted, painted_meadow, pencil_ops, toon, toon_ops


def _colors(text, kind):
    names = [part.strip() for part in text.split(",") if part.strip()] or painted.KINDS[kind]
    if len(names) != 4:
        raise ValueError("colors 要写 4 个颜色：亮、中、暗、阴影里乘的颜色")
    return [toon.linear(name) for name in names]


def _spots(text):
    out = []
    for part in (p.strip() for p in text.split(";") if p.strip()):
        try:
            spot = tuple(float(n) for n in part.split(","))
        except ValueError:
            spot = ()
        if len(spot) != 5 or min(spot[2:4]) <= 0:
            raise ValueError("shades 每块写 5 个数：x,y,半长,半宽,转角；半长和半宽大于 0")
        out.append(spot)
    return out


def _bare(objects):
    """Gives back what was there before the paint: how many slots, {name of the paint: of what it covered}."""
    count, gone = 0, {}
    for obj in objects:
        for index, mat in enumerate(toon_ops._materials(obj)):
            if mat and mat.get(painted.KIND):
                source = mat.get(painted.SOURCE)
                if source:
                    gone[mat.name] = source.name
                toon_ops._put_back(obj, index, source)
                count += 1
    return count, gone


def _dress(objects, mat):
    """Puts the paint in every slot, in a copy of its own for each material it covers.

    Returns the older paint this took off, as `_bare` does.
    """
    gone = {}
    made = {}  # what was there before, an empty slot included -> what is there now
    for obj in objects:
        if not obj.data.materials:
            obj.data.materials.append(None)
        for index, current in enumerate(toon_ops._materials(obj)):
            source = current.get(painted.SOURCE) if current and current.get(painted.KIND) else current
            if source and source != current:
                gone[current.name] = source.name
            if source not in made:
                made[source] = mine = mat.copy() if made else mat
                mine.pop(painted.SOURCE, None)
                if source is not None:
                    mine[painted.SOURCE] = source
            toon_ops._show(obj, index, made[source])
    return gone


def _surface(ctx, v):
    scene = ctx.scene
    objects = toon_ops._targets(ctx, v["objects"], toon_ops.SHAPES)
    if v["remove"]:
        count, gone = _bare(objects)
        pencil_ops.refresh(ctx, gone)
        return Result(True, f"已还原 {count} 个材质槽", {"slots": count})
    toon_ops.check_slots(objects)
    if painted.sun_of(scene) is None:
        raise ValueError("场景里要先有一盏日光，明暗和云影都按它算")
    colors = _colors(v["colors"], v["kind"])
    painted.cloud_shadow(
        scene, v["cloud_size"], v["cloud_cover"], v["clouds"], v["seed"], _spots(v["shades"])
    )
    if v["kind"] == "草地" or painted.FIELD not in bpy.data.node_groups:
        field = colors if v["kind"] == "草地" else _colors("", "草地")
        painted.field_colors(field[:3], v["wash"])
    style = {key: v[key] for key in ("age", "edges", "brush", "snow", "seed", "far")} | {"colors": colors}
    if v["haze"] > 0:
        style["haze"] = (toon.linear(v["haze_color"]), v["haze"])
    mat = painted.material(f"{v['kind']} · 手绘", v["kind"], scene, style)
    mat[painted.KIND] = v["kind"]
    pencil_ops.refresh(ctx, _dress(objects, mat))
    return Result(True, f"{len(objects)} 个物体画成{v['kind']}", {"material": mat.name})


def _meadow(ctx, v):
    scene = ctx.scene
    objects = toon_ops._targets(ctx, v["objects"], {"MESH"})
    if v["remove"]:
        count = sum(painted_meadow.remove(obj) for obj in objects)
        return Result(True, f"已去掉 {count} 块草地上的草和花", {"removed": count})
    if scene.camera is None:
        raise ValueError("草的疏密按离相机的远近算，场景里要先有相机")
    if painted.sun_of(scene) is None:
        raise ValueError("场景里要先有一盏日光")
    if painted.FIELD not in bpy.data.node_groups:
        raise ValueError("先用 painted_surface 把地面画成草地，草的颜色从地面取")
    data = scene.camera.data
    aspect = scene.render.resolution_y / scene.render.resolution_x
    half = data.angle / 2 if data.type == "PERSP" else math.pi / 2
    corner = math.atan(math.tan(half) * math.hypot(1.0, aspect)) if half < 1.5 else half
    style = {key: v[key] for key in ("grass", "flowers", "height", "near", "seed", "follow")}
    style |= {"shade": toon.linear(painted.KINDS["草地"][3]), "cone": math.cos(min(corner + 0.06, math.pi))}
    for obj in objects:
        painted_meadow.grow(scene, obj, style)
    return Result(True, f"{len(objects)} 块地面铺上草和花", {"objects": [o.name for o in objects]})


for _op in (
    Operation(
        id="lookdev.painted_surface",
        label="手绘背景材质",
        description="把物体画成动画背景的样子：大块的颜色变化、长在接缝和边上的暗线亮边、水渍、苔藓、裂缝，暗部换色相而不是只变黑，"
        "上面有云影飘过。不勾线，不分色阶。地面可以画一个名叫“土路”的权重或属性，那里露出土",
        params=(
            Param("objects", "str", "物体名，逗号分开；空着用选中的", default=""),
            Param("kind", "enum", "画成什么", default="草地", choices=tuple(painted.KINDS)),
            Param("colors", "str", "亮、中、暗、阴影里乘的颜色，逗号分开；空着用这一种的默认", default=""),
            Param("age", "float", "旧的程度：水渍、苔藓、裂缝、剥落", default=1.0, min=0.0, max=1.5),
            Param("edges", "float", "结构线：接缝和檐下的暗线、磨亮的边", default=1.0, min=0.0, max=1.0),
            Param("brush", "float", "暗线和亮边毛糙的程度", default=1.0, min=0.0, max=3.0),
            Param("wash", "float", "草地大块颜色变化的强弱", default=1.0, min=0.0, max=1.0),
            Param("clouds", "float", "云影的深浅，所有手绘材质共用", default=0.9, min=0.0, max=1.0),
            Param("cloud_size", "float", "云影的大小，米", default=16.0, min=0.5, max=1000.0),
            Param("cloud_cover", "float", "云影遮住的多少", default=0.45, min=0.0, max=1.0),
            Param("shades", "str", "指定云影的位置：x,y,半长,半宽,转角; …，空着就随机铺", default=""),
            Param("far", "float", "多远以外花直接画在地面上，米", default=70.0, min=1.0, max=100000.0),
            Param("snow", "float", "岩石上的雪", default=0.4, min=0.0, max=1.0),
            Param("haze", "float", "远处的空气，0 为没有", default=0.0, min=0.0, max=1.0),
            Param("haze_color", "str", "空气的颜色", default="#B9C9D2"),
            Param("seed", "int", "云影的随机种子", default=0, min=0, max=10000),
            Param("remove", "bool", "换回原来的材质", default=False),
        ),
        run=_surface,
    ),
    Operation(
        id="lookdev.painted_meadow",
        label="铺草和花",
        description="在地面上铺草叶和成片的花。草叶用地面的法线受光、从地面取颜色，远处变稀变大，所以看上去是一片而不是一根根。"
        "先用 painted_surface 把地面画成草地",
        params=(
            Param("objects", "str", "地面网格，逗号分开；空着用选中的", default=""),
            Param("grass", "float", "草的多少", default=1.0, min=0.0, max=10.0),
            Param("flowers", "float", "花的多少", default=1.0, min=0.0, max=10.0),
            Param("height", "float", "草和花的高矮", default=1.0, min=0.05, max=20.0),
            Param("near", "float", "从多远开始变稀变大，米", default=20.0, min=0.1, max=1000.0),
            Param("follow", "bool", "草叶用地面的法线受光", default=True),
            Param("seed", "int", "随机种子", default=0, min=0, max=10000),
            Param("remove", "bool", "去掉铺上的草和花", default=False),
        ),
        run=_meadow,
    ),
):
    REGISTRY.add(_op)
