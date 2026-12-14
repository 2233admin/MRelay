# SPDX-License-Identifier: GPL-3.0-only
from __future__ import annotations

import math

import bmesh
import bpy
from mathutils import Matrix, Vector

from ..core.ops import REGISTRY, Operation, Param, Result
from . import logic

_NAMES = {"box": "长方体", "sphere": "球体", "cylinder": "圆柱", "cone": "圆锥", "torus": "圆环"}
_MODIFIER_LABELS = {
    "MIRROR": "镜像",
    "BEVEL": "倒角",
    "ARRAY": "阵列",
    "SOLIDIFY": "实体化",
    "BOOLEAN": "布尔",
}


def _require_object_mode(context):
    if context.mode != "OBJECT" or context.scene.library:
        raise ValueError("请使用可编辑场景的物体模式")


def _build(mesh, shape: str, size) -> None:
    bm = bmesh.new()
    try:
        if shape == "box":
            bmesh.ops.create_cube(bm, size=1)
        elif shape == "sphere":
            bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=0.5)
        elif shape in {"cylinder", "cone"}:
            bmesh.ops.create_cone(
                bm,
                segments=32,
                cap_ends=True,
                cap_tris=False,
                radius1=0.5,
                radius2=0.5 if shape == "cylinder" else 0,
                depth=1,
            )
        else:
            vertices, faces = logic.torus_mesh()
            verts = [bm.verts.new(v) for v in vertices]
            for face in faces:
                bm.faces.new([verts[i] for i in face])
        bm.transform(Matrix.Diagonal((*size, 1.0)))
        if shape in {"sphere", "torus", "cylinder"}:
            for face in bm.faces:
                face.smooth = len(face.verts) == 4
        bm.normal_update()
        bm.to_mesh(mesh)
        mesh.update()
    finally:
        bm.free()


def _add_primitive(context, values):
    _require_object_mode(context)
    part = logic.check_primitive(
        values["shape"],
        (values["size_x"], values["size_y"], values["size_z"]),
        (values["pos_x"], values["pos_y"], values["pos_z"]),
        (values["rot_x"], values["rot_y"], values["rot_z"]),
        (values["color_r"], values["color_g"], values["color_b"]),
    )
    name = _NAMES[part.shape]
    selection, active = list(context.selected_objects), context.view_layer.objects.active
    mesh = bpy.data.meshes.new(name)
    material = bpy.data.materials.new("MRelay · RGB")
    obj = None
    try:
        _build(mesh, part.shape, part.size)
        material.diffuse_color = (*part.color, 1)
        material.use_nodes = True
        shader = next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        shader.inputs["Base Color"].default_value = (*part.color, 1)
        mesh.materials.append(material)
        obj = bpy.data.objects.new(name, mesh)
        obj.location = context.scene.cursor.location + Vector(part.position)
        obj.rotation_euler = tuple(math.radians(v) for v in part.rotation_deg)
        context.scene.collection.objects.link(obj)
        if context.area and context.area.type == "VIEW_3D" and context.space_data.local_view:
            obj.local_view_set(context.space_data, True)
        context.view_layer.update()
        for old in selection:
            old.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
    except Exception:
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
        if not mesh.users:
            bpy.data.meshes.remove(mesh)
        if not material.users:
            bpy.data.materials.remove(material)
        for old in selection:
            old.select_set(True)
        context.view_layer.objects.active = active
        raise
    return Result(True, f"已添加 {obj.name}", {"object": obj.name})


def _add_modifier(context, values):
    ob = context.active_object
    if (
        context.mode != "OBJECT"
        or ob is None
        or ob.type != "MESH"
        or not ob.is_editable
        or not ob.select_get()
    ):
        raise ValueError("请先选中一个可编辑网格作为活动物体")
    kind = values["kind"]
    cutter = None
    if kind == "BOOLEAN":
        tools = [item for item in context.selected_objects if item != ob]
        if len(tools) != 1 or tools[0].type != "MESH" or not tools[0].is_editable:
            raise ValueError("先选一个可编辑网格作刀具，再选目标网格为活动物体")
        cutter = tools[0]
    mod = ob.modifiers.new("MRelay · " + _MODIFIER_LABELS[kind], kind)
    if kind == "MIRROR":
        mod.use_axis = logic.mirror_mask(values["axis"])
        mod.use_clip = True
    elif kind == "BEVEL":
        mod.width, mod.segments, mod.limit_method = values["bevel"], 3, "ANGLE"
        mod.harden_normals = True
    elif kind == "SOLIDIFY":
        mod.thickness = values["shell"]
        mod.use_even_offset = True
    elif kind == "ARRAY":
        mod.count = values["copies"]
        mod.relative_offset_displace = logic.array_offset(values["axis"], values["offset"])
    elif kind == "BOOLEAN":
        mod.operation, mod.solver, mod.object = values["boolean"], "EXACT", cutter
        cutter.display_type = "WIRE"
        cutter.hide_render = True
    return Result(True, f"已添加 {mod.name}", {"modifier": mod.name})


def _bounds(obj, graph) -> logic.RelayBounds:
    item = obj.evaluated_get(graph)
    if item.type not in {"MESH", "CURVE", "FONT", "SURFACE"} or not item.data:
        raise ValueError(f"{obj.name} 不是支持的几何物体")
    if all(tuple(point) == (-1, -1, -1) for point in item.bound_box):
        raise ValueError(f"{obj.name} 缺少有效包围盒")
    corners = [item.matrix_world @ Vector(point) for point in item.bound_box]
    return logic.RelayBounds(
        obj.name, tuple(map(min, zip(*corners, strict=True))), tuple(map(max, zip(*corners, strict=True)))
    )


def _layout(context, values):
    _require_object_mode(context)
    objects = sorted(context.selected_objects, key=lambda item: item.name)
    if len(objects) < 2 and values["mode"] != "GROUND":
        raise ValueError("请至少选中两个物体")
    graph = context.evaluated_depsgraph_get()
    before = {}
    try:
        for ob in objects:
            if (
                not ob.is_editable
                or ob.parent
                or ob.children
                or any(ob.lock_location)
                or ob.constraints
                or ob.animation_data
                or ob.rigid_body
            ):
                raise ValueError(
                    f"{ob.name} 含父子关系、锁定、约束、动画、刚体或只读数据，请改选独立静态物体"
                )
        items = [_bounds(ob, graph) for ob in objects]
        active = context.active_object.name if context.active_object else None
        moves = logic.layout_moves(
            items,
            mode=values["mode"],
            columns=values["columns"],
            gap=values["gap"],
            jitter=values["jitter"],
            seed=values["seed"],
            active=active,
        )
        for ob in objects:
            before[ob] = ob.location.copy()
            ob.location += Vector(moves[ob.name])
    except (ValueError, TypeError, RuntimeError, AttributeError, OverflowError):
        for ob, value in before.items():
            ob.location = value
        raise
    return Result(True, f"已排列 {len(objects)} 个物体", {"count": len(objects)})


_SIZE = dict(subtype="DISTANCE", min=1e-4, max=1e6)
_COORD = dict(min=-1e6, max=1e6)
_COLOR = dict(min=0.0, max=1.0)

REGISTRY.add(
    Operation(
        id="geometry.add_primitive",
        label="添加基础几何体",
        description="在游标处添加一个长方体、球体、圆柱、圆锥或圆环，旋转以度为单位",
        params=(
            Param("shape", "enum", "形状", default="box", choices=tuple(_NAMES)),
            Param("size_x", "float", "尺寸 X", default=1.0, **_SIZE),
            Param("size_y", "float", "尺寸 Y", default=1.0, **_SIZE),
            Param("size_z", "float", "尺寸 Z", default=1.0, **_SIZE),
            Param("pos_x", "float", "游标偏移 X", default=0.0, **_COORD),
            Param("pos_y", "float", "游标偏移 Y", default=0.0, **_COORD),
            Param("pos_z", "float", "游标偏移 Z", default=0.0, **_COORD),
            Param("rot_x", "float", "旋转 X（度）", default=0.0, **_COORD),
            Param("rot_y", "float", "旋转 Y（度）", default=0.0, **_COORD),
            Param("rot_z", "float", "旋转 Z（度）", default=0.0, **_COORD),
            Param("color_r", "float", "颜色 R", default=0.5, **_COLOR),
            Param("color_g", "float", "颜色 G", default=0.5, **_COLOR),
            Param("color_b", "float", "颜色 B", default=0.5, **_COLOR),
        ),
        run=_add_primitive,
    )
)

REGISTRY.add(
    Operation(
        id="geometry.add_modifier",
        label="添加可编辑修改器",
        description="为活动网格添加镜像、实体化、倒角、线性阵列或布尔修改器；布尔需先选刀具",
        params=(
            Param("kind", "enum", "修改器", default="MIRROR", choices=logic.MODIFIERS),
            Param("axis", "enum", "轴向", default="X", choices=logic.AXES),
            Param("bevel", "float", "倒角宽度", default=0.025, min=1e-4, max=1e3, subtype="DISTANCE"),
            Param("shell", "float", "实体化厚度", default=0.04, min=-1e3, max=1e3, subtype="DISTANCE"),
            Param("copies", "int", "阵列数量", default=3, min=2, max=256),
            Param("offset", "float", "阵列相对偏移", default=1.18, min=-100, max=100),
            Param(
                "boolean",
                "enum",
                "布尔运算",
                default="DIFFERENCE",
                choices=("DIFFERENCE", "UNION", "INTERSECT"),
            ),
        ),
        run=_add_modifier,
    )
)

REGISTRY.add(
    Operation(
        id="geometry.layout",
        label="排列与散布",
        description="按名称排列、沿轴排列、随机散布、落地或对齐到活动物体（选中两个以上）",
        params=(
            Param("mode", "enum", "方式", default="GRID", choices=logic.LAYOUT_MODES),
            Param("columns", "int", "列数，0 为自动", default=0, min=0, max=256),
            Param("gap", "float", "间距", default=0.2, min=0, max=1e6, subtype="DISTANCE"),
            Param("jitter", "float", "偏移范围", default=0.5, min=0, max=1e6, subtype="DISTANCE"),
            Param("seed", "int", "随机种子", default=1, min=0, max=2**31 - 1),
        ),
        run=_layout,
    )
)
