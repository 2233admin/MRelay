# SPDX-License-Identifier: GPL-3.0-only
# Adapted from InfHeartOS by Tripo, src/utils/asset_arrangement_layout.py
# (lines 1–62 and 102–222). Modified for MRelay on 2026-12-14.
# Renamed symbols, omitted unused layout modes/helpers, added a Blender
# adapter, alignment, seeded scatter, selection safeguards and local UI.
"""Pure, deterministic placement of bounds in an XY layout coordinate system."""
import random
import bpy
from mathutils import Vector

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, isqrt
from numbers import Real


_MIN_OCCUPANCY = 1e-4


@dataclass(frozen=True)
class RelayBounds:
    """Axis-aligned bounds already projected into the caller's layout frame."""

    key: str
    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]


def _finite_float(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    return result


def _point(value: Sequence[float], label: str) -> tuple[float, float, float]:
    try:
        length = len(value)
    except TypeError as exc:
        raise ValueError(f"{label} must contain three coordinates") from exc
    if length != 3:
        raise ValueError(f"{label} must contain three coordinates")
    return (
        _finite_float(value[0], label),
        _finite_float(value[1], label),
        _finite_float(value[2], label),
    )


def _midpoint(low: float, high: float) -> float:
    return low * 0.5 + high * 0.5


def _cell_centers(sizes: Sequence[float], gap: float) -> list[float]:
    centers: list[float] = []
    edge = 0.0
    for index, size in enumerate(sizes):
        centers.append(_finite_float(edge + size * 0.5, "Layout extent"))
        edge = _finite_float(edge + size, "Layout extent")
        if index + 1 < len(sizes):
            edge = _finite_float(edge + gap, "Layout extent")
    return centers


def plan_offsets(
    bounds: Sequence[RelayBounds],
    *,
    mode: str = "GRID",
    columns: int = 0,
    gap: float = 0.2,
    anchor: tuple[float, float, float] | None = None,
    depth_align: str = "MIN",
    cell_align: str = "CENTER",
) -> dict[str, tuple[float, float, float]]:
    """Return translations for bounds without changing their sizes or orientation.

    GRID follows input order, left to right and then top to bottom (+Y to -Y).
    A zero column count uses ceil(sqrt(count)); ROW and COLUMN ignore the
    validated column count. Cells use each column's maximum X extent and each
    row's maximum Y extent, separated by ``gap``. Z extents never affect cells.
    CENTER centers each item in its cell; TOP_LEFT aligns left and top edges.
    Zero-width or zero-height bounds reserve a 1e-4 slot on that axis, so point
    objects remain distinct even with a zero gap.

    The actual combined XY bounds are centered on ``anchor[:2]``. MIN aligns
    every lower Z boundary with ``anchor[2]``; CENTER aligns every Z midpoint.
    If anchor is omitted, use the input's overall XY midpoint and its lowest Z
    (MIN) or overall Z midpoint (CENTER). Coordinates and returned translations
    are all in the same layout frame; callers own projection and world updates.

    Invalid options, duplicate/non-string keys, inverted or non-finite bounds,
    and unrepresentable layout extents/translations raise ValueError. Options
    are validated for empty input as well; valid empty input returns {}.
    """
    if mode not in ("GRID", "ROW", "COLUMN"):
        raise ValueError("mode must be GRID, ROW or COLUMN")
    if depth_align not in ("MIN", "CENTER"):
        raise ValueError("depth_align must be MIN or CENTER")
    if cell_align not in ("CENTER", "TOP_LEFT"):
        raise ValueError("cell_align must be CENTER or TOP_LEFT")
    if isinstance(columns, bool) or not isinstance(columns, int) or columns < 0:
        raise ValueError("columns must be a nonnegative integer")
    gap = _finite_float(gap, "gap")
    if gap < 0:
        raise ValueError("gap must be nonnegative")
    target_anchor = None if anchor is None else _point(anchor, "anchor")

    checked: list[RelayBounds] = []
    dimensions: list[tuple[float, float, float]] = []
    seen: set[str] = set()
    for item in bounds:
        if not isinstance(item, RelayBounds):
            raise ValueError("bounds must contain RelayBounds instances")
        if not isinstance(item.key, str):
            raise ValueError("Each bounds key must be a string")
        if item.key in seen:
            raise ValueError(f"Duplicate bounds key: {item.key}")
        seen.add(item.key)
        low = _point(item.minimum, "minimum")
        high = _point(item.maximum, "maximum")
        if any(low[axis] > high[axis] for axis in range(3)):
            raise ValueError("minimum must not exceed maximum")
        size = (
            _finite_float(high[0] - low[0], "Bounds extent"),
            _finite_float(high[1] - low[1], "Bounds extent"),
            _finite_float(high[2] - low[2], "Bounds extent"),
        )
        checked.append(RelayBounds(item.key, low, high))
        dimensions.append(size)
    if not checked:
        return {}

    if target_anchor is None:
        low = tuple(min(item.minimum[axis] for item in checked) for axis in range(3))
        high = tuple(max(item.maximum[axis] for item in checked) for axis in range(3))
        target_anchor = (
            _midpoint(low[0], high[0]),
            _midpoint(low[1], high[1]),
            low[2] if depth_align == "MIN" else _midpoint(low[2], high[2]),
        )

    count = len(checked)
    if mode == "ROW":
        column_count = count
    elif mode == "COLUMN":
        column_count = 1
    else:
        column_count = min(columns, count) if columns else isqrt(count - 1) + 1
    row_count = (count + column_count - 1) // column_count
    widths = [0.0] * column_count
    heights = [0.0] * row_count
    for index, size in enumerate(dimensions):
        row, column = divmod(index, column_count)
        widths[column] = max(widths[column], size[0] or _MIN_OCCUPANCY)
        heights[row] = max(heights[row], size[1] or _MIN_OCCUPANCY)
    x_centers = _cell_centers(widths, gap)
    y_centers = _cell_centers(heights, gap)
    destinations: list[tuple[float, float]] = []
    for index, size in enumerate(dimensions):
        row, column = divmod(index, column_count)
        x, y = x_centers[column], -y_centers[row]
        if cell_align == "TOP_LEFT":
            x -= (widths[column] - size[0]) * .5
            y += (heights[row] - size[1]) * .5
        destinations.append((x, y))
    # Center the real union, including asymmetric arrangements of degenerate bounds.
    layout_center = tuple(
        _midpoint(
            min(destination[axis] - size[axis] * 0.5 for destination, size in zip(destinations, dimensions)),
            max(destination[axis] + size[axis] * 0.5 for destination, size in zip(destinations, dimensions)),
        )
        for axis in range(2)
    )

    offsets: dict[str, tuple[float, float, float]] = {}
    for item, destination in zip(checked, destinations):
        center_x = _midpoint(item.minimum[0], item.maximum[0])
        center_y = _midpoint(item.minimum[1], item.maximum[1])
        source_z = item.minimum[2] if depth_align == "MIN" else _midpoint(item.minimum[2], item.maximum[2])
        offsets[item.key] = (
            _finite_float(target_anchor[0] + (destination[0] - layout_center[0]) - center_x, "X translation"),
            _finite_float(target_anchor[1] + (destination[1] - layout_center[1]) - center_y, "Y translation"),
            _finite_float(target_anchor[2] - source_z, "Z translation"),
        )
    return offsets


def _bounds(obj, graph):
    item = obj.evaluated_get(graph)
    if item.type not in {"MESH", "CURVE", "FONT", "SURFACE"} or not item.data:
        raise ValueError(f"{obj.name} 不是支持的几何物体")
    if all(tuple(point) == (-1, -1, -1) for point in item.bound_box):
        raise ValueError(f"{obj.name} 缺少有效包围盒")
    corners = [item.matrix_world @ Vector(point) for point in item.bound_box]
    return RelayBounds(obj.name, tuple(map(min, zip(*corners))), tuple(map(max, zip(*corners))))


def _moves(items, active, mode, settings):
    if mode == "GROUND":
        return {b.key: (0, 0, -b.minimum[2]) for b in items}
    if mode in {"X", "Y", "Z"}:
        axis = "XYZ".index(mode)
        centers = {b.key: _midpoint(b.minimum[axis], b.maximum[axis]) for b in items}
        if not active or active.name not in centers:
            raise ValueError("请将参照物设为活动物体并选中")
        return {key: tuple(centers[active.name] - center if i == axis else 0 for i in range(3))
                for key, center in centers.items()}
    if mode == "SCATTER":
        rng = random.Random(settings.seed)
        rng.shuffle(items)
        # Reserve the full jitter envelope to preserve a minimum gap.
        radius = settings.jitter
        plan = plan_offsets(items, columns=settings.columns, gap=settings.gap + 2 * radius)
        return {key: (x + rng.uniform(-radius, radius), y + rng.uniform(-radius, radius), z)
                for key, (x, y, z) in plan.items()}
    return plan_offsets(items, mode=mode, columns=settings.columns, gap=settings.gap)


class MRELAY_PG_layout(bpy.types.PropertyGroup):
    columns: bpy.props.IntProperty(name="列数", default=0, min=0, description="0 表示自动计算")
    gap: bpy.props.FloatProperty(name="间距", default=0.2, min=0, subtype="DISTANCE")
    jitter: bpy.props.FloatProperty(name="偏移范围", default=0.5, min=0, subtype="DISTANCE")
    seed: bpy.props.IntProperty(name="随机种子", default=1, min=0)


class MRELAY_OT_layout(bpy.types.Operator):
    bl_idname = "mrelay.layout"
    bl_label = "排列与散布"
    bl_options = {"REGISTER", "UNDO"}
    mode: bpy.props.EnumProperty(name="方式", items=[
        ("GRID", "网格", "按名称排列，底面齐平"),
        ("ROW", "横排", "沿世界 X 轴排列"),
        ("COLUMN", "纵排", "沿世界 Y 轴排列"),
        ("SCATTER", "散布", "随机打乱网格并按范围偏移，保留最小间距"),
        ("GROUND", "落地", "将各物体包围盒底面移至世界 Z = 0"),
        *((axis, axis, f"将包围盒中心的 {axis} 坐标对齐至活动物体") for axis in "XYZ"),
    ])

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and bool(context.selected_objects)

    def execute(self, context):
        objects = sorted(context.selected_objects, key=lambda item: item.name)
        if len(objects) < 2 and self.mode != "GROUND":
            self.report({"WARNING"}, "请至少选中两个物体")
            return {"CANCELLED"}
        graph = context.evaluated_depsgraph_get()
        before = {}
        try:
            for ob in objects:
                if (not ob.is_editable or ob.parent or ob.children or any(ob.lock_location)
                        or ob.constraints or ob.animation_data or ob.rigid_body):
                    raise ValueError(f"{ob.name} 含父子关系、锁定、约束、动画、刚体或只读数据，请改选独立静态物体")
            items = [_bounds(ob, graph) for ob in objects]
            moves = _moves(items, context.active_object, self.mode, context.scene.mrelay_layout)
            for ob in objects:
                before[ob] = ob.location.copy()
                ob.location += Vector(moves[ob.name])
        except (ValueError, TypeError, RuntimeError, AttributeError, OverflowError) as exc:
            for ob, value in before.items():
                ob.location = value
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class MRELAY_PT_layout(bpy.types.Panel):
    bl_label = "排列与散布"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MRelay"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        settings = context.scene.mrelay_layout
        layout.label(text=f"已选 {len(context.selected_objects)} 个 · 按名称排序")
        row = layout.row(align=True)
        row.prop(settings, "columns", text="列数" if settings.columns else "自动列")
        row.prop(settings, "gap")
        row = layout.row(align=True)
        for mode, title in (("GRID", "网格"), ("ROW", "横排"), ("COLUMN", "纵排")):
            row.operator("mrelay.layout", text=title).mode = mode
        layout.separator()
        row = layout.row(align=True)
        row.prop(settings, "jitter")
        row.prop(settings, "seed")
        layout.operator("mrelay.layout", text="随机散布", icon="MOD_PARTICLES").mode = "SCATTER"
        layout.separator()
        layout.label(text="中心对齐至活动物体")
        row = layout.row(align=True)
        for axis in "XYZ":
            row.operator("mrelay.layout", text=axis).mode = axis
        layout.operator("mrelay.layout", text="底面落地 · Z = 0", icon="TRIA_DOWN").mode = "GROUND"
        layout.separator()
        layout.label(text="表面散布")
        row=layout.row(align=True)
        row.operator("wm.tool_set_by_id",text="散布笔刷",icon="BRUSH_DATA").name="mrelay.scatter_tool"
        row.operator("wm.tool_set_by_id",text="退出").name="builtin.select_box"
        prop=context.scene.mrelay_scatter_tool
        layout.prop(prop,"radius")
        layout.prop(prop,"density")
        layout.popover(panel="MRELAY_PT_ScatterTool",text="笔刷、随机与遮罩")
        row=layout.row(align=True)
        row.operator_context='INVOKE_DEFAULT'
        row.operator("mrelay.scatter_apply",text="应用散布")
        row.operator("mrelay.scatter_clear",text="清空散布")


_CLASSES = (MRELAY_PG_layout, MRELAY_OT_layout, MRELAY_PT_layout)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mrelay_layout = bpy.props.PointerProperty(type=MRELAY_PG_layout)


def unregister():
    del bpy.types.Scene.mrelay_layout
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
