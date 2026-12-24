# Ported from InfHeartOS src/align_object/align_internal.py, src/align_object/align_object_by_view.py, src/align_object/pack_by_view.py, src/align_object/match_size.py, src/align_object/view_axis.py
# SPDX-License-Identifier: GPL-3.0-only
"""Align, distribute, pack by view and match size as registry operations.

A selected group moves as one unit (``grouping.selection_units``). The by-view operations read the
3D view the call comes from, or the first 3D view on screen when an Agent calls them.
"""

from __future__ import annotations

from mathutils import Euler, Matrix, Vector

from ..core.ops import REGISTRY, Operation, Param, Result
from . import arrange, grouping, scene


def _units(context, minimum: int = 1):
    if context.mode != "OBJECT":
        raise ValueError("请在物体模式下使用")
    units = scene.units(context.selected_objects)
    if len(units) < minimum:
        raise ValueError(f"请至少选中 {minimum} 个物体")
    for unit in units:
        if not unit.is_editable:
            raise ValueError(f"{unit.name} 是只读数据")
    return units


def _measures(context, units):
    context.view_layer.update()
    graph = context.evaluated_depsgraph_get()
    return [scene.measure(unit, graph) for unit in units]


def _apply_moves(context, units, moves) -> None:
    for unit in units:
        delta = moves.get(unit.name, (0.0, 0.0, 0.0))
        if any(abs(d) > 0 for d in delta):
            scene.translate(unit, delta)
    context.view_layer.update()


def _active_unit(context, units):
    return grouping.containing_unit(units, context.active_object) or units[0]


def _axes(values, prefix: str) -> set[str]:
    return {name for name in arrange.AXIS_NAMES if values[f"{prefix}_{name.lower()}"]}


def _decompose(matrix: Matrix):
    location, rotation, scale = matrix.decompose()
    return tuple(location), tuple(rotation.to_euler("XYZ")), tuple(scale)


def _align(context, values):
    mode = values["mode"]
    units = _units(context, 2 if mode == "DISTRIBUTION" else 1)
    if mode in ("ALIGN", "DISTRIBUTION"):
        measures = _measures(context, units)
        axes = _axes(values, "location")
        if mode == "ALIGN":
            methods = [values["method_x"], values["method_y"], values["method_z"]]
            moves = arrange.align_moves(measures, methods, axes)
        else:
            moves = arrange.distribute_moves(
                measures,
                sort_axis=arrange.AXIS_NAMES.index(values["sort_axis"]),
                axes=axes,
                mode=values["distribution"],
                spacing=values["spacing"],
                active=_active_unit(context, units).name,
            )
        _apply_moves(context, units, moves)
        return Result(
            True, f"已{'对齐' if mode == 'ALIGN' else '分布'} {len(units)} 个物体", {"count": len(units)}
        )
    if mode == "ORIGINAL":
        target = Matrix.Identity(4)
    elif mode == "ACTIVE":
        target = _active_unit(context, units).matrix_world.copy()
    else:
        target = context.scene.cursor.matrix.copy()
    goal = _decompose(target)
    for unit in units:
        location, rotation, scale = arrange.mix_transform(
            _decompose(unit.matrix_world),
            goal,
            location=_axes(values, "location") if values["location"] else None,
            rotation=_axes(values, "rotation") if values["rotation"] else None,
            scale=_axes(values, "scale") if values["scale"] else None,
        )
        unit.matrix_world = Matrix.LocRotScale(Vector(location), Euler(rotation, "XYZ"), Vector(scale))
        context.view_layer.update()
    return Result(True, f"已对齐 {len(units)} 个物体", {"count": len(units)})


def view_of(context):
    """The 3D view's region data and pixel size: the calling view, else the first one on screen."""
    if getattr(context, "region_data", None) is not None and context.region is not None:
        return context.region_data, (context.region.width, context.region.height)
    screen = getattr(context, "screen", None)
    for area in screen.areas if screen else ():
        if area.type == "VIEW_3D":
            region = next((r for r in area.regions if r.type == "WINDOW"), None)
            size = (region.width, region.height) if region else (1000, 1000)
            return area.spaces.active.region_3d, size
    raise ValueError("需要一个 3D 视图来判断屏幕方向")


def _project(rv3d, size, point: Vector) -> tuple[float, float]:
    clip = rv3d.perspective_matrix @ Vector((*point, 1.0))
    w = clip.w if abs(clip.w) > 1e-9 else 1e-9
    return (clip.x / w * 0.5 + 0.5) * size[0], (clip.y / w * 0.5 + 0.5) * size[1]


def view_axes(context):
    """((right, left), (up, down)) as signed world axis names, read off the view."""
    rv3d, size = view_of(context)
    exact = arrange.orthogonal_view(tuple(rv3d.view_rotation))
    if exact is not None:
        return exact
    origin = rv3d.view_location.copy()
    offset = rv3d.view_distance * 0.2
    base = _project(rv3d, size, origin)
    projected = {}
    for index, name in enumerate(arrange.AXIS_NAMES):
        for positive in (True, False):
            point = origin.copy()
            point[index] += offset if positive else -offset
            there = _project(rv3d, size, point)
            projected[(name, positive)] = (there[0] - base[0], there[1] - base[1])
    return arrange.screen_axes(projected)


def _align_view(context, values):
    units = _units(context, 1)
    x_axes, y_axes = view_axes(context)
    methods, axes = arrange.align_by_view_args(values["mode"], x_axes, y_axes)
    _apply_moves(context, units, arrange.align_moves(_measures(context, units), methods, axes))
    return Result(True, f"已按视图{arrange.VIEW_ALIGN_LABELS[values['mode']]}对齐", {"count": len(units)})


def _center_view(context, values):
    units = _units(context, 1)
    x_axes, y_axes = view_axes(context)
    axes = arrange.center_by_view_axes(x_axes, y_axes, values["horizontal"])
    _apply_moves(context, units, arrange.align_moves(_measures(context, units), ["CENTER"] * 3, axes))
    return Result(True, "已按视图居中", {"count": len(units)})


def _distribute_view(context, values):
    units = _units(context, 2)
    x_axes, y_axes = view_axes(context)
    axis = arrange.distribute_by_view_axis(x_axes, y_axes, values["horizontal"])
    moves = arrange.distribute_moves(
        _measures(context, units), sort_axis=axis, axes={arrange.AXIS_NAMES[axis]}
    )
    _apply_moves(context, units, moves)
    return Result(True, "已按视图等距分布", {"count": len(units)})


def _pack(context, values):
    units = _units(context, 2)
    (x, _), (y, _) = view_axes(context)
    moves = arrange.pack_moves(
        _measures(context, units),
        mode=values["mode"],
        x_axis=x,
        y_axis=y,
        cross_align=values["cross_align"],
        active=_active_unit(context, units).name,
    )
    _apply_moves(context, units, moves)
    return Result(True, f"已紧凑排布 {len(units)} 个物体", {"count": len(units)})


def _match_size(context, values):
    units = _units(context, 2)
    active = context.active_object
    if active is None or not active.select_get():
        raise ValueError("先点选尺寸作为参照的资产（活动物体）")
    reference = grouping.containing_unit(units, active)
    if reference is None:
        raise ValueError("先点选尺寸作为参照的资产（活动物体）")
    for unit in units:
        if unit is not reference and (any(unit.lock_scale) or unit.animation_data):
            raise ValueError(f"{unit.name} 锁定了缩放或带变换动画")
    graph = context.evaluated_depsgraph_get()
    ref = arrange.bounds_of([tuple(p) for p in scene.unit_points(reference, graph)])
    extent = arrange.measured_extent(*ref, values["axis"]) if ref else 0.0
    if arrange.match_factor(extent, extent) is None:
        raise ValueError("参照资产没有可测量的尺寸")
    matched = skipped = 0
    for unit in units:
        if unit is reference:
            continue
        bounds = arrange.bounds_of([tuple(p) for p in scene.unit_points(unit, graph)])
        factor = (
            None
            if bounds is None
            else arrange.match_factor(extent, arrange.measured_extent(*bounds, values["axis"]))
        )
        if factor is None:
            skipped += 1
            continue
        pivot = Vector(arrange.floor_pivot(*bounds))
        if abs(factor - 1.0) > 1e-9:
            unit.matrix_world = (
                Matrix.Translation(pivot)
                @ Matrix.Scale(factor, 4)
                @ Matrix.Translation(-pivot)
                @ unit.matrix_world
            )
        matched += 1
    context.view_layer.update()
    if not matched:
        raise ValueError("所选资产都没有可测量的尺寸")
    note = f"，跳过 {skipped} 个无法测量的" if skipped else ""
    return Result(True, f"已按「{reference.name}」匹配 {matched} 个资产的尺寸{note}", {"count": matched})


def _bool(name, label, default=True):
    return Param(name, "bool", label, default=default)


_METHOD = {"choices": arrange.METHODS, "default": "CENTER"}

for op in (
    Operation(
        id="geometry.align",
        label="物体对齐",
        description="按包围盒对齐（逐轴最小/居中/最大）、等距分布，或把位置/旋转/缩放对齐到世界原点、活动物体或游标",
        params=(
            Param("mode", "enum", "方式", default="ALIGN", choices=arrange.ALIGN_MODES),
            _bool("location", "位置"),
            _bool("rotation", "旋转"),
            _bool("scale", "缩放", False),
            _bool("location_x", "位置 X"),
            _bool("location_y", "位置 Y"),
            _bool("location_z", "位置 Z"),
            _bool("rotation_x", "旋转 X"),
            _bool("rotation_y", "旋转 Y"),
            _bool("rotation_z", "旋转 Z"),
            _bool("scale_x", "缩放 X"),
            _bool("scale_y", "缩放 Y"),
            _bool("scale_z", "缩放 Z"),
            Param("method_x", "enum", "X 对齐点", **_METHOD),
            Param("method_y", "enum", "Y 对齐点", **_METHOD),
            Param("method_z", "enum", "Z 对齐点", **_METHOD),
            Param("sort_axis", "enum", "分布排序轴", default="X", choices=arrange.AXIS_NAMES),
            Param("distribution", "enum", "分布方式", default="FIXED", choices=arrange.DISTRIBUTION_MODES),
            Param("spacing", "float", "调整模式间距", default=1.0, min=0.0001, max=1e6, subtype="DISTANCE"),
        ),
        run=_align,
    ),
    Operation(
        id="geometry.align_view",
        label="按视图对齐",
        description="按屏幕方向对齐选中物体的包围盒：左上、上、右上、左、居中、右、左下、下、右下",
        params=(Param("mode", "enum", "对齐", default="Align_Center", choices=arrange.VIEW_ALIGN_MODES),),
        run=_align_view,
    ),
    Operation(
        id="geometry.center_view",
        label="按视图居中",
        description="沿屏幕水平或竖直方向把选中物体居中对齐",
        params=(_bool("horizontal", "水平居中"),),
        run=_center_view,
    ),
    Operation(
        id="geometry.distribute_view",
        label="按视图分布",
        description="沿屏幕水平或竖直方向等距分布选中物体（至少两个）",
        params=(_bool("horizontal", "水平分布"),),
        run=_distribute_view,
    ),
    Operation(
        id="geometry.pack",
        label="按视图紧凑排布",
        description="按屏幕水平、竖直或网格无间隔排布选中物体，可设跨轴对齐；深度与活动物体对齐",
        params=(
            Param("mode", "enum", "排布", default="ROW", choices=arrange.PACK_MODES),
            Param("cross_align", "enum", "跨轴对齐", default="TOP_LEFT", choices=arrange.CROSS_AXIS_ALIGN),
        ),
        run=_pack,
    ),
    Operation(
        id="geometry.match_size",
        label="同尺寸匹配",
        description="把选中资产以底部中心等比缩放到活动资产的长（X）、宽（Y）或整体尺寸",
        params=(Param("axis", "enum", "按", default="OVERALL", choices=arrange.MATCH_SIZE_AXES),),
        run=_match_size,
    ),
):
    REGISTRY.add(op)
