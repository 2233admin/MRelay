# SPDX-License-Identifier: GPL-3.0-only
"""Lighting operations on core.ops.REGISTRY: placed lights, three-point rig, world strength and listing."""

from __future__ import annotations

from math import radians

import bpy
from mathutils import Vector

from ..core.ops import REGISTRY, Operation, Param, Result
from ..shots import logic as shot_logic
from . import logic

COLLECTION = "MRelay Lights"
ROLE_NAMES = {"key": "Key", "fill": "Fill", "rim": "Rim"}
MESH_TYPES = {"EMPTY", "LIGHT", "CAMERA", "SPEAKER", "ARMATURE"}


def _collection(scene):
    col = bpy.data.collections.get(COLLECTION) or bpy.data.collections.new(COLLECTION)
    if COLLECTION not in scene.collection.children:
        scene.collection.children.link(col)
    return col


def _camera(scene, name: str):
    cam = scene.camera if not name else scene.objects.get(name)
    if cam is None or cam.type != "CAMERA":
        raise ValueError("请选择当前场景中的相机")
    return cam


def _points(ctx, objects) -> list[Vector]:
    deps = ctx.evaluated_depsgraph_get()
    points = []
    for obj in objects:
        if obj.type in MESH_TYPES:
            continue
        evaluated = obj.evaluated_get(deps)
        if all(tuple(v) == (-1, -1, -1) for v in evaluated.bound_box):
            continue
        points.extend(evaluated.matrix_world @ Vector(v) for v in evaluated.bound_box)
    return points


def _subject(ctx, name: str) -> tuple[Vector, float]:
    if name:
        obj = ctx.scene.objects.get(name)
        if obj is None:
            raise ValueError("场景中没有这个主体物体")
        objects = [obj]
    else:
        objects = list(ctx.selected_objects)
    points = _points(ctx, objects)
    if not points:
        raise ValueError("请先选择有几何边界的主体，或填写主体名称")
    center = Vector([(min(c) + max(c)) / 2 for c in zip(*points, strict=True)])
    radius = max((p - center).length for p in points)
    shot_logic.check_radius(radius)
    return center, radius


def _orient(obj, direction) -> None:
    obj.rotation_euler = Vector(direction).normalized().to_track_quat("-Z", "Y").to_euler()


def _make(collection, name: str, light_type: str, power: float, rgb, soft: float, size: float | None = None):
    data = bpy.data.lights.new(name, type=light_type)
    data.energy = power
    data.color = logic.linear(rgb)
    if light_type != "SUN":
        data.shadow_soft_size = soft
    if light_type == "AREA" and size is not None:
        data.size = size
    obj = bpy.data.objects.new(name, data)
    collection.objects.link(obj)
    return obj


def _add_light(ctx, v):
    scene = ctx.scene
    collection = _collection(scene)
    target = None
    if v["aim_at"]:
        aim = scene.objects.get(v["aim_at"])
        if aim is None:
            raise ValueError("场景中没有要朝向的物体")
        target = Vector(aim.matrix_world.translation)
    obj = _make(
        collection,
        v["name"] or "Light",
        v["type"],
        v["power"],
        logic.parse_hex(v["color"]),
        v["shadow_soft_size"],
        size=v["size"],
    )
    if v["type"] == "SPOT":
        obj.data.spot_size = radians(v["spot_size"])
        obj.data.spot_blend = v["blend"]
    obj.location = (v["x"], v["y"], v["z"])
    if target is not None:
        direction = target - obj.location
        if direction.length < 1e-9:
            raise ValueError("灯光位置与朝向物体重合")
        _orient(obj, direction)
    ctx.view_layer.update()
    return Result(True, f"灯光：{obj.name}", {"object": obj.name})


def _remove_rig(collection, names: list[str]) -> None:
    for name in names:
        obj = collection.objects.get(name)
        if obj is None:
            continue
        data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if data is not None and data.users == 0:
            bpy.data.lights.remove(data)


def _three_point(ctx, v):
    scene = ctx.scene
    prefix = v["name_prefix"].strip()
    if not prefix:
        raise ValueError("名称前缀不能为空")
    center, radius = _subject(ctx, v["subject"])
    cam = _camera(scene, v["camera"])
    sun = v["light_type"] == "SUN"
    params = logic.RigParams(
        key_angle=v["key_angle"],
        key_elevation=v["key_elevation"],
        key_to_fill_ratio=v["key_to_fill_ratio"],
        rim_angle=v["rim_angle"],
        rim_elevation=v["rim_elevation"],
        distance_factor=v["distance_factor"],
        key_power=(v["key_power"] or logic.SUN_STRENGTH) if sun else (v["key_power"] or None),
    )
    lights = logic.rig(tuple(center), radius, tuple(cam.matrix_world.translation), params)
    rgb = logic.kelvin_to_rgb(v["color_temperature"])
    collection = _collection(scene)
    names = [f"{prefix} {ROLE_NAMES[light.role]}" for light in lights]
    _remove_rig(collection, names)
    rows = []
    for light, name in zip(lights, names, strict=True):
        obj = _make(
            collection,
            name,
            v["light_type"],
            light.power,
            rgb,
            radius,
            size=radius,
        )
        obj.location = light.location
        _orient(obj, light.direction)
        rows.append(
            {
                "name": obj.name,
                "role": light.role,
                "location": [round(c, 6) for c in obj.location],
                "power": round(light.power, 4),
            }
        )
    ctx.view_layer.update()
    return Result(
        True,
        "三点布光：" + "、".join(row["name"] for row in rows),
        {"collection": COLLECTION, "objects": [row["name"] for row in rows], "lights": rows},
    )


def _set_world(ctx, v):
    world = ctx.scene.world
    tree = getattr(world, "node_tree", None) if world else None
    backgrounds = [node for node in tree.nodes if node.type == "BACKGROUND"] if tree else []
    if not backgrounds:
        raise ValueError("场景环境没有背景节点，请先设置环境图")
    for node in backgrounds:
        node.inputs["Strength"].default_value = v["strength"]
    return Result(
        True,
        f"环境亮度 {v['strength']:g}",
        {"world": world.name, "strength": v["strength"], "nodes": len(backgrounds)},
    )


def _list(ctx, v):
    rows = []
    for obj in ctx.scene.objects:
        if obj.type != "LIGHT":
            continue
        data = obj.data
        rows.append(
            {
                "name": obj.name,
                "type": data.type,
                "power": round(data.energy, 4),
                "color": logic.hex_of(logic.gamma(tuple(data.color))),
            }
        )
    return Result(True, f"{len(rows)} 盏灯", {"lights": rows})


REGISTRY.add(
    Operation(
        id="lighting.add_light",
        label="添加灯光",
        description="在指定位置添加点光、平行光、聚光或面光；aim_at 填物体名则朝向其中心；平行光功率为强度",
        params=(
            Param("type", "enum", "类型", default="POINT", choices=logic.LIGHT_TYPES),
            Param("name", "str", "名称", default=""),
            Param("x", "float", "X", default=0.0),
            Param("y", "float", "Y", default=0.0),
            Param("z", "float", "Z", default=3.0),
            Param("aim_at", "str", "朝向物体", default=""),
            Param("power", "float", "功率 W（平行光为强度）", default=1000.0, min=0),
            Param("color", "str", "颜色 #RRGGBB", default="#ffffff"),
            Param("size", "float", "面光尺寸 m", default=1.0, min=0.001),
            Param("spot_size", "float", "聚光角度 度", default=45.0, min=1, max=179),
            Param("blend", "float", "聚光过渡", default=0.15, min=0, max=1),
            Param("shadow_soft_size", "float", "柔化半径 m", default=0.25, min=0),
        ),
        run=_add_light,
    )
)

REGISTRY.add(
    Operation(
        id="lighting.three_point",
        label="三点布光",
        description=(
            "按主体与相机生成主光、补光、轮廓光，放入 MRelay Lights 集合并朝向主体中心；"
            "同前缀的旧布光先替换。主体留空用所选物体"
        ),
        params=(
            Param("subject", "str", "主体物体（留空为所选）", default=""),
            Param("camera", "str", "相机（留空为当前相机）", default=""),
            Param("key_angle", "float", "主光水平角 度", default=45.0, min=-180, max=180),
            Param("key_elevation", "float", "主光仰角 度", default=35.0, min=-89, max=89),
            Param("key_to_fill_ratio", "float", "主补光比", default=2.0, min=1),
            Param("rim_angle", "float", "轮廓光方位偏移 度（91–180）", default=160.0, min=91, max=180),
            Param("rim_elevation", "float", "轮廓光仰角 度", default=30.0, min=0, max=80),
            Param("distance_factor", "float", "距离（主体半径的倍数）", default=2.5, min=1, max=10),
            Param("key_power", "float", "主光功率 W（0 为自动）", default=0.0, min=0),
            Param("light_type", "enum", "灯光类型", default="AREA", choices=logic.LIGHT_TYPES),
            Param("color_temperature", "float", "色温 K", default=5600.0, min=2000, max=10000),
            Param("name_prefix", "str", "名称前缀", default="Lighting"),
        ),
        run=_three_point,
    )
)

REGISTRY.add(
    Operation(
        id="lighting.set_world_strength",
        label="环境亮度",
        description="设置场景世界环境背景节点的强度",
        params=(Param("strength", "float", "强度", default=1.0, min=0, max=100),),
        run=_set_world,
    )
)

REGISTRY.add(
    Operation(
        id="lighting.list",
        label="列出灯光",
        description="列出场景中的灯光：名称、类型、功率（平行光为强度）、颜色",
        run=_list,
        undo=False,
    )
)
