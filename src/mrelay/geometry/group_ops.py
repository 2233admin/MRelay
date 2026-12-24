# Ported from InfHeartOS src/transform_tool/object_group.py, src/transform_tool/object_lock.py, src/ops/whiteboard.py, src/config/whiteboard_presets.py, src/transform_tool/op.py
# SPDX-License-Identifier: GPL-3.0-only
"""Lock, group, whiteboard and mesh clean-up as registry operations.

A group is an Empty marked ``mrelay_group`` holding its parts: grouping places it at the parts'
bottom centre and keeps every part where it stands; ungrouping hangs the parts back on the
group's parent and removes the Empty. Locking is Blender's "Disable Selection" on whole assets.
"""

from __future__ import annotations

import bpy
from mathutils import Matrix, Vector

from ..core.ops import REGISTRY, Operation, Param, Result
from . import grouping

LOCK_ACTIONS = ("LOCK", "UNLOCK", "UNLOCK_ALL")
_GEOMETRY = frozenset(
    {"MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "POINTCLOUD", "VOLUME", "GREASEPENCIL"}
)
WHITEBOARD_PRESETS = {
    "21_9": {"name": "21:9", "pixel_size": (2520, 1080), "physical_size": (88.9, 38.1)},
    "16_9": {"name": "16:9", "pixel_size": (2560, 1440), "physical_size": (90.31, 50.8)},
    "9_16": {"name": "9:16", "pixel_size": (1440, 2560), "physical_size": (50.8, 90.31)},
    "4_3": {"name": "4:3", "pixel_size": (2304, 1728), "physical_size": (81.28, 60.96)},
    "3_4": {"name": "3:4", "pixel_size": (1728, 2304), "physical_size": (60.96, 81.28)},
    "1_1": {"name": "1:1", "pixel_size": (2048, 2048), "physical_size": (72.25, 72.25)},
}


def _object_mode(context) -> None:
    if context.mode != "OBJECT" or context.view_layer is None:
        raise ValueError("请在物体模式下使用")


def _lock(context, values):
    _object_mode(context)
    view_layer = context.view_layer
    action = values["action"]
    names = [n for n in values["names"].split("\n") if n]
    if action == "UNLOCK_ALL":
        targets = grouping.locked_roots(view_layer.objects, view_layer)
    elif names:
        targets = tuple(obj for obj in (view_layer.objects.get(n) for n in names) if obj is not None)
    elif action == "LOCK":
        targets = tuple(context.selected_objects)
    else:
        targets = ()
    locking = action == "LOCK"
    changed = grouping.set_locked(targets, locking, view_layer)
    if not changed:
        raise ValueError("没有可锁定的物体" if locking else "没有可解锁的物体")
    verb = "锁定" if locking else "解锁"
    message = f"已{verb}「{changed[0].name}」" if len(changed) == 1 else f"已{verb} {len(changed)} 个物体"
    return Result(True, message, {"objects": [obj.name for obj in changed]})


def bottom_centre(objects) -> tuple[Vector, float]:
    """The bottom centre of the objects' world box, and the box's largest side."""
    parts = [obj for unit in objects for obj in grouping.unit_members(unit) if obj.type in _GEOMETRY]
    if parts:
        points = [obj.matrix_world @ Vector(corner) for obj in parts for corner in obj.bound_box]
    else:
        points = [obj.matrix_world.translation for obj in objects]
    low = Vector((min(p.x for p in points), min(p.y for p in points), min(p.z for p in points)))
    high = Vector((max(p.x for p in points), max(p.y for p in points), max(p.z for p in points)))
    return Vector(((low.x + high.x) * 0.5, (low.y + high.y) * 0.5, low.z)), max((high - low).to_tuple())


def _reparent(obj, parent) -> None:
    """Hang ``obj`` on ``parent`` where it stands in the world."""
    world = obj.matrix_world.copy()
    obj.parent = parent
    obj.matrix_parent_inverse = Matrix.Identity(4)
    obj.matrix_world = world


def group_objects(context, units, name: str = "") -> bpy.types.Object:
    parents = {unit.parent for unit in units}
    parent = parents.pop() if len(parents) == 1 else None
    anchor = context.view_layer.objects.active
    if anchor is None or (anchor not in units and not any(grouping.inside(anchor, u) for u in units)):
        anchor = units[0]
    collection = anchor.users_collection[0] if anchor.users_collection else context.collection
    location, size = bottom_centre(units)
    group = bpy.data.objects.new(name or "组", None)
    group.empty_display_type = "PLAIN_AXES"
    group.empty_display_size = max(0.1, size * 0.1)
    group[grouping.GROUP_PROP] = 1
    collection.objects.link(group)
    if parent is not None:
        group.parent = parent
    group.matrix_world = Matrix.Translation(location)
    context.view_layer.update()
    for unit in units:
        _reparent(unit, group)
    context.view_layer.update()
    return group


def groupable(context) -> list:
    if context.mode != "OBJECT" or context.view_layer is None:
        return []
    units = grouping.selection_units(context.selected_objects)
    if len(units) >= 2 or (len(units) == 1 and not grouping.is_group(units[0])):
        return units
    return []


def ungroupable(context) -> list:
    if context.mode != "OBJECT" or context.view_layer is None:
        return []
    return [u for u in grouping.selection_units(context.selected_objects) if grouping.is_group(u)]


def renameable(context):
    if context.mode != "OBJECT" or context.view_layer is None:
        return None
    units = grouping.selection_units(context.selected_objects)
    return units[0] if len(units) == 1 and grouping.is_group(units[0]) else None


def _group(context, values):
    _object_mode(context)
    units = groupable(context)
    if not units:
        raise ValueError("已经是一个组" if context.selected_objects else "先选中要打组的物体")
    active = context.view_layer.objects.active
    group = group_objects(context, units, values["name"].strip())
    grouping.select_unit(group)
    if active is None or not active.select_get():
        context.view_layer.objects.active = group
    return Result(True, f"已打组：{len(units)} 项", {"group": group.name})


def _ungroup(context, values):
    _object_mode(context)
    groups = ungroupable(context)
    if not groups:
        raise ValueError("没有选中组")
    entered = grouping.entered_group(context.view_layer.objects)
    if entered is not None and entered in groups:
        grouping.leave_group()
    active = context.view_layer.objects.active
    parts_all = []
    for group in groups:
        parts = list(group.children)
        for part in parts:
            _reparent(part, group.parent)
        bpy.data.objects.remove(group, do_unlink=True)
        context.view_layer.update()
        for part in parts:
            grouping.select_unit(part)
        parts_all += parts
    try:
        alive = active is not None and active.name in context.view_layer.objects
    except ReferenceError:
        alive = False
    if not alive:
        selected = context.selected_objects
        context.view_layer.objects.active = selected[0] if selected else None
    return Result(True, f"已解组 {len(groups)} 个", {"parts": [p.name for p in parts_all]})


def _group_exit(context, values):
    _object_mode(context)
    entered = grouping.entered_group(context.view_layer.objects)
    if entered is None:
        raise ValueError("当前不在组内")
    chain = grouping.group_chain(entered)
    outer = chain[-2] if len(chain) > 1 else None
    grouping.enter_group(outer)
    for obj in context.selected_objects:
        obj.select_set(False)
    grouping.select_unit(entered)
    grouping.expand_selection((entered,), outer)
    return Result(True, "已退出组", {"group": entered.name})


def _group_rename(context, values):
    group = renameable(context)
    name = values["name"].strip()
    if group is None:
        raise ValueError("先选中一个组")
    if not name:
        raise ValueError("名称不能为空")
    group.name = name
    return Result(True, f"组已命名为「{group.name}」", {"group": group.name})


def whiteboard_mesh(name: str, width: float, height: float) -> bpy.types.Mesh:
    """An upright quad facing -Y with its origin on the bottom edge's midpoint, as an adjusted image plane."""
    mesh = bpy.data.meshes.new(name)
    half = width * 0.5
    mesh.from_pydata(
        [(-half, 0.0, 0.0), (half, 0.0, 0.0), (half, 0.0, height), (-half, 0.0, height)], [], [(0, 1, 2, 3)]
    )
    uv = mesh.uv_layers.new(name="UVMap")
    coords = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    for index, loop in enumerate(mesh.loops):
        uv.data[index].uv = coords[loop.vertex_index]
    mesh.update()
    return mesh


def whiteboard_material(name: str, image) -> bpy.types.Material:
    material = bpy.data.materials.new(name)
    tree = material.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    surface = tree.nodes.new("ShaderNodeBsdfPrincipled")
    texture = tree.nodes.new("ShaderNodeTexImage")
    uv = tree.nodes.new("ShaderNodeUVMap")
    texture.image, texture.interpolation, texture.extension = image, "Closest", "CLIP"
    uv.uv_map = "UVMap"
    surface.inputs["Emission Strength"].default_value = 1.0
    tree.links.new(uv.outputs["UV"], texture.inputs["Vector"])
    tree.links.new(texture.outputs["Color"], surface.inputs["Emission Color"])
    tree.links.new(texture.outputs["Alpha"], surface.inputs["Alpha"])
    tree.links.new(surface.outputs["BSDF"], out.inputs["Surface"])
    uv.location, texture.location, surface.location, out.location = (-900, 0), (-650, 0), (-350, 0), (180, 0)
    return material


def _whiteboard(context, values):
    _object_mode(context)
    preset = WHITEBOARD_PRESETS[values["preset"]]
    label = preset["name"].replace(":", "_")
    width, height = (size / 100.0 for size in preset["physical_size"])
    pixels = preset["pixel_size"]
    image = bpy.data.images.new(f"MRelay 白板 {label} {pixels[0]}x{pixels[1]}", *pixels, alpha=True)
    image.generated_color = (0.0, 0.0, 0.0, 0.0)
    mesh = whiteboard_mesh(f"MRelay 白板 {label}", width, height)
    mesh.materials.append(whiteboard_material(f"MRelay 白板 {label}", image))
    obj = bpy.data.objects.new(f"白板 {label}", mesh)
    (context.collection or context.scene.collection).objects.link(obj)
    obj.show_bounds = True
    obj.display_bounds_type = "BOX"
    obj["mrelay_whiteboard"] = True
    obj.location = context.scene.cursor.location
    for other in context.selected_objects:
        other.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj
    context.view_layer.update()
    return Result(True, f"已添加白板 {preset['name']}", {"object": obj.name, "image": image.name})


def _clear_mesh(context, values):
    if context.mode != "EDIT_MESH":
        raise ValueError("请在网格编辑模式下使用")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.intersect(mode="SELECT", separate_mode="CUT", solver="EXACT")
    return Result(True, "已用精确布尔切分自相交", {})


for op in (
    Operation(
        id="geometry.lock",
        label="锁定物体",
        description="锁定的物体点不中、选不中、拖不动、删不掉；拖入和放置仍会落在它上面。锁定覆盖整个资产（顶层父级及其所有部件）",
        params=(
            Param("action", "enum", "动作", default="LOCK", choices=LOCK_ACTIONS),
            Param("names", "str", "物体名（换行分隔，留空用选中）", default=""),
        ),
        run=_lock,
    ),
    Operation(
        id="geometry.group",
        label="打组",
        description="把选中物体组为一个空物体（放在底部中心）：单击选中整组，双击进组",
        params=(Param("name", "str", "组名（留空为“组”）", default=""),),
        run=_group,
    ),
    Operation(
        id="geometry.ungroup",
        label="解组",
        description="解组：部件留在原位，可单独选中",
        run=_ungroup,
    ),
    Operation(
        id="geometry.group_exit",
        label="退出组",
        description="退出双击进入的组，重新选中整组",
        run=_group_exit,
    ),
    Operation(
        id="geometry.group_rename",
        label="重命名组",
        description="重命名选中的组",
        params=(Param("name", "str", "名称", required=True),),
        run=_group_rename,
    ),
    Operation(
        id="geometry.add_whiteboard",
        label="添加白板",
        description="在游标处加入预设比例的透明白板平面（竖立、朝向 -Y），可在其上纹理绘制",
        params=(Param("preset", "enum", "比例", default="16_9", choices=tuple(WHITEBOARD_PRESETS)),),
        run=_whiteboard,
    ),
    Operation(
        id="geometry.clear_mesh",
        label="清除自相交",
        description="编辑模式下对网格做精确布尔切分，清除自相交",
        run=_clear_mesh,
    ),
):
    REGISTRY.add(op)
