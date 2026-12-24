# Ported from InfHeartOS src/place_tool/op.py, src/place_tool/stretch.py, src/place_tool/tool.py, src/transform_tool/op.py
# SPDX-License-Identifier: GPL-3.0-only
"""The transform tool's actions as registry operations: move, rotate, scale, stretch, up axis.

The interactive tool (``modal.py``) drags the same transforms these apply in one step, so an
Agent gets what a person gets: the same pivots, snapping and duplicate rules.
"""

from __future__ import annotations

import math

import bpy
from mathutils import Matrix, Vector

from ..core.ops import REGISTRY, Operation, Param, Result
from . import handles, placement, scene

DUPLICATES = ("NONE", "INSTANCE", "COPY")


def require_selection(context) -> list[bpy.types.Object]:
    if context.mode != "OBJECT":
        raise ValueError("请在物体模式下使用")
    movers = scene.rigid_movers(context)
    if not movers:
        raise ValueError("请先选中物体")
    for obj in movers:
        if not obj.is_editable:
            raise ValueError(f"{obj.name} 是只读数据")
    return movers


def maybe_duplicate(context, mode: str) -> None:
    if mode == "NONE":
        return
    copies = scene.duplicate(context, list(context.selected_objects), mode)
    scene.swap_selection_to_copies(context, copies)
    context.view_layer.update()


def rotate_pivot(context, axis: str, invert: bool) -> tuple[Vector, Vector]:
    """Where a turn pivots and about which direction: one object about its box centre and own up axis,
    several about their shared bottom centre and world Z."""
    boxes = [scene.AlignObject(o) for o in context.selected_objects if o.type in scene.HAS_BBOX]
    if len(context.selected_objects) == 1 and boxes:
        box = boxes[0]
        pivot = box.center()
        direction = pivot - box.axis_center(axis, invert)
        if direction.length < 1e-9:
            # A flat box (a plane) along the axis: the normal of its face, as the original measured it.
            index = scene.AXIS_INDEX[axis]
            first, second = (i for i in range(3) if i != index)
            p0, p1, p2 = Vector(box.low), Vector(box.low), Vector(box.low)
            p1[second] = box.high[second]
            p2[first], p2[second] = box.high[first], box.high[second]
            for p in (p0, p1, p2):
                p[index] = 0.0
            p0, p1, p2 = (box.mx @ p for p in (p0, p1, p2))
            direction = -((p1 - p0).cross(p2 - p0))
        return pivot, direction.normalized() if direction.length > 1e-12 else Vector((0, 0, 1))
    if boxes:
        return scene.AlignObjects(boxes).axis_center(axis, invert), Vector((0.0, 0.0, 1.0))
    return context.object.matrix_world.translation.copy(), Vector((0.0, 0.0, 1.0))


def scale_pivot(context, axis: str, invert: bool) -> Vector:
    """A scale keeps the bottom centre still."""
    boxes = [scene.AlignObject(o) for o in context.selected_objects if o.type in scene.HAS_BBOX]
    if len(context.selected_objects) == 1 and boxes:
        return boxes[0].axis_center(axis, invert)
    if boxes:
        return scene.AlignObjects(boxes).axis_center(axis, invert)
    return context.object.matrix_world.translation.copy()


def about(pivot: Vector, linear: Matrix) -> Matrix:
    return Matrix.Translation(pivot) @ linear.to_4x4() @ Matrix.Translation(-pivot)


def apply_turn(movers, pivot: Vector, direction: Vector, angle: float) -> None:
    transform = about(pivot, Matrix.Rotation(angle, 3, direction))
    for obj in movers:
        obj.matrix_world = transform @ obj.matrix_world


def apply_scale(movers, pivot: Vector, factor: float) -> None:
    transform = about(pivot, Matrix.Diagonal((factor, factor, factor)))
    for obj in movers:
        obj.matrix_world = transform @ obj.matrix_world
        obj.scale = [placement.quantize_object_scale(s, 3) for s in obj.scale]


def _move(context, values):
    movers = require_selection(context)
    maybe_duplicate(context, values["duplicate"])
    movers = scene.rigid_movers(context)
    shift = Matrix.Translation((values["dx"], values["dy"], values["dz"]))
    for obj in movers:
        obj.matrix_world = shift @ obj.matrix_world
    lift = scene.clamp_to_ground(context, movers) if values["ground"] else 0.0
    context.view_layer.update()
    return Result(True, f"已移动 {len(movers)} 个物体", {"count": len(movers), "lift": lift})


def _rotate(context, values):
    require_selection(context)
    maybe_duplicate(context, values["duplicate"])
    axis, invert = scene.resolve_axis(context)
    snapper = placement.Snapper(0.0)
    step = math.radians(values["snap"]) if values["snap"] > 0 else 1.0
    angle = snapper.step(math.radians(values["angle"]), snap=values["snap"] > 0, step=step, scale=False)
    pivot, direction = rotate_pivot(context, axis, invert)
    movers = scene.rigid_movers(context)
    apply_turn(movers, pivot, direction, angle)
    context.view_layer.update()
    return Result(True, placement.turn_caption(angle), {"count": len(movers), "angle": math.degrees(angle)})


def _scale(context, values):
    require_selection(context)
    maybe_duplicate(context, values["duplicate"])
    axis, invert = scene.resolve_axis(context)
    snapper = placement.Snapper(1.0)
    factor = snapper.step(values["factor"], snap=values["snap"], step=0.1, scale=True)
    movers = scene.rigid_movers(context)
    apply_scale(movers, scale_pivot(context, axis, invert), factor)
    context.view_layer.update()
    return Result(True, placement.scale_caption(factor), {"count": len(movers), "factor": factor})


def stretchable(context) -> list[bpy.types.Object]:
    """The selected objects a stretch carries: those with a box, minus children of another selected one."""
    from . import grouping

    selected = context.selected_objects
    kinds = scene.HAS_BBOX - {"LIGHT"}
    groups = [
        u
        for u in grouping.selection_units(selected)
        if grouping.is_group(u) and grouping.group_parts(u, kinds)
    ]
    held = set(groups)
    objects = [o for o in selected if o.type in kinds and not any(p in held for p in _parents(o))]
    chosen = set(objects)
    return [*groups, *(o for o in objects if not any(p in chosen for p in _parents(o)))]


def _parents(obj):
    parent = obj.parent
    while parent is not None:
        yield parent
        parent = parent.parent


def _world_points(obj) -> list[Vector]:
    from . import grouping

    kinds = scene.HAS_BBOX - {"LIGHT"}
    parts = grouping.group_parts(obj, kinds) if grouping.is_group(obj) else [obj]
    return [p for part in parts for p in scene.AlignObject(part).corners()]


def selection_box(objects) -> handles.SelectionBox | None:
    """One object (or group) stretches in its own axes; several in their shared world box."""
    from . import grouping

    if not objects:
        return None
    if len(objects) == 1:
        obj = objects[0]
        rotation = obj.matrix_world.to_quaternion().to_matrix()
        axes = tuple(tuple(rotation.col[a].normalized()) for a in range(3))
        if grouping.is_group(obj):
            return handles.box_from_points([tuple(p) for p in _world_points(obj)], axes)
        box = scene.AlignObject(obj)
        scale = obj.matrix_world.to_scale()
        extents = tuple(abs((box.high[a] - box.low[a]) * scale[a]) for a in range(3))
        return handles.SelectionBox(tuple(obj.matrix_world @ box.low), axes, extents)
    points = [tuple(p) for obj in objects for p in _world_points(obj)]
    return handles.box_from_points(points, handles.WORLD_AXES)


def apply_stretch(starts: dict, stretch) -> None:
    for obj, start in starts.items():
        location, rotation, scale = start.decompose()
        rot = rotation.to_matrix()
        cols = tuple(tuple(rot.col[a]) for a in range(3))
        new_loc, _cols, new_scale = handles.decompose_stretch(tuple(location), cols, tuple(scale), stretch)
        obj.matrix_world = Matrix.LocRotScale(Vector(new_loc), rotation, Vector(new_scale))


def _stretch(context, values):
    if context.mode != "OBJECT":
        raise ValueError("请在物体模式下使用")
    objects = stretchable(context)
    box = selection_box(objects)
    if box is None:
        raise ValueError("请先选中有包围盒的物体")
    sides = tuple(0 if box.flat[a] else values[f"side_{n}"] for a, n in enumerate("xyz"))
    if not any(sides):
        raise ValueError("至少一个可拉伸的方向")
    factors = tuple(values[f"factor_{n}"] if sides[a] else 1.0 for a, n in enumerate("xyz"))
    if values["even"]:
        factors = handles.even_factors(factors, sides, box.flat)
    handle = handles.StretchHandle("face", sides)
    anchor = box.point((0.5, 0.5, 0.5)) if values["centred"] else box.anchor(handle)
    stretch = handles.stretch_matrix(box, anchor, factors)
    apply_stretch({obj: obj.matrix_world.copy() for obj in objects}, stretch)
    context.view_layer.update()
    title, detail = handles.stretch_caption(factors, sides, even=values["even"], centred=values["centred"])
    return Result(True, f"{title}（{detail}）", {"count": len(objects), "factors": list(factors)})


def _set_axis(context, values):
    settings = context.scene.mrelay_place
    obj = context.object
    if settings.use_object_axis and obj is not None:
        obj.mrelay_place_axis = values["axis"]
        obj.mrelay_place_invert_axis = values["invert_axis"]
        where = obj.name
    else:
        settings.axis = values["axis"]
        settings.invert_axis = values["invert_axis"]
        where = "场景"
    settings.setting_axis = False
    sign = "-" if values["invert_axis"] else "+"
    return Result(True, f"{where} 的放置轴设为 {sign}{values['axis']}", {"axis": values["axis"]})


_DUP = Param("duplicate", "enum", "先复制（实例或副本）", default="NONE", choices=DUPLICATES)
_DIST = dict(min=-1e6, max=1e6, subtype="DISTANCE")

for op in (
    Operation(
        id="geometry.move",
        label="移动所选",
        description="按偏移平移选中物体（子物体随父级），可先复制为实例或副本，可限制不低于地面 Z=0",
        params=(
            Param("dx", "float", "X 偏移", default=0.0, **_DIST),
            Param("dy", "float", "Y 偏移", default=0.0, **_DIST),
            Param("dz", "float", "Z 偏移", default=0.0, **_DIST),
            _DUP,
            Param("ground", "bool", "不低于地面", default=False),
        ),
        run=_move,
    ),
    Operation(
        id="geometry.rotate",
        label="旋转所选",
        description="单个物体绕包围盒中心和自身上轴旋转，多个物体绕共同底部中心和世界 Z 旋转；可按步长吸附",
        params=(
            Param("angle", "float", "角度（度）", default=15.0, min=-3600.0, max=3600.0),
            Param("snap", "float", "吸附步长（度），0 为不吸附", default=0.0, min=0.0, max=180.0),
            _DUP,
        ),
        run=_rotate,
    ),
    Operation(
        id="geometry.scale",
        label="缩放所选",
        description="以底部中心为基点等比缩放选中物体；吸附时取整到 0.1",
        params=(
            Param("factor", "float", "倍数", default=1.0, min=0.001, max=1000.0),
            Param("snap", "bool", "吸附到 0.1", default=False),
            _DUP,
        ),
        run=_scale,
    ),
    Operation(
        id="geometry.stretch",
        label="拉伸所选",
        description="沿包围盒的轴拉伸：side 为 -1/0/+1 选择所拉的面、边或角，对面不动；centred 时以中心缩放；even 时等比",
        params=(
            Param("side_x", "int", "X 侧", default=0, min=-1, max=1),
            Param("side_y", "int", "Y 侧", default=0, min=-1, max=1),
            Param("side_z", "int", "Z 侧", default=1, min=-1, max=1),
            Param("factor_x", "float", "X 倍数", default=1.0, min=handles.MIN_FACTOR, max=1000.0),
            Param("factor_y", "float", "Y 倍数", default=1.0, min=handles.MIN_FACTOR, max=1000.0),
            Param("factor_z", "float", "Z 倍数", default=1.0, min=handles.MIN_FACTOR, max=1000.0),
            Param("even", "bool", "等比", default=False),
            Param("centred", "bool", "以中心缩放", default=False),
        ),
        run=_stretch,
    ),
    Operation(
        id="geometry.set_place_axis",
        label="设置放置轴",
        description="设置放置时朝上的轴：开启“按物体轴对齐”时写到活动物体，否则写到场景",
        params=(
            Param("axis", "enum", "轴", default="Z", choices=placement.AXES),
            Param("invert_axis", "bool", "反向", default=False),
        ),
        run=_set_axis,
    ),
):
    REGISTRY.add(op)
