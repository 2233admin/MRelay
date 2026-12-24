# SPDX-License-Identifier: GPL-3.0-only
from __future__ import annotations

import shutil
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result, inside
from ..geometry import logic as geometry
from ..geometry.ops import surface_hit, world_points
from . import logic


def _set_root(context, values):
    path = Path(bpy.path.abspath(values["root"])).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    prefs.get().project_root = str(path)
    return Result(True, f"项目目录：{path}", {"root": str(path)})


def _list_jobs(context, values):
    jobs = logic.list_jobs(prefs.project_root())
    return Result(True, f"{len(jobs)} 个任务", {"jobs": jobs})


def _guard(root: Path):
    return lambda folder: inside(folder, root)


def _import_file(context, values):
    root = prefs.project_root()
    source = Path(bpy.path.abspath(values["source"])).expanduser().resolve()
    record = logic.store_asset(root, source, _guard(root))
    return Result(True, f"已入库 {source.name}", {"job": record["id"], "result": record["result"]})


def _ingest(context, values):
    root = prefs.project_root()
    added = logic.ingest_inbox(root, _guard(root))
    return Result(True, f"已从 inbox 收取 {len(added)} 份素材", {"jobs": [job["id"] for job in added]})


def _snapshot(context, values):
    root = prefs.project_root()
    scene = context.scene
    name = bpy.path.clean_name(scene.name) or "Scene"
    ident, folder = logic.new_asset_folder(root, _guard(root))
    try:
        if values["mode"] == "RENDER":
            if not scene.camera:
                raise ValueError("当前场景没有活动相机")
            path = folder / (name + ".png")
            if "FINISHED" not in bpy.ops.render.render(write_still=False):
                raise RuntimeError("渲染已取消")
            options = scene.render.image_settings
            previous = options.file_format, options.color_mode, options.color_depth
            try:
                options.file_format = "PNG"
                bpy.data.images["Render Result"].save_render(str(path), scene=scene)
            finally:
                options.file_format, options.color_mode, options.color_depth = previous
        else:
            if not context.selected_objects:
                raise ValueError("请先选中要导出的物体")
            path = folder / (name + ".glb")
            status = bpy.ops.export_scene.gltf(
                filepath=str(path),
                use_selection=True,
                use_active_scene=True,
                export_format="GLB",
                check_existing=False,
            )
            if "FINISHED" not in status:
                raise RuntimeError("导出已取消")
        logic.record_asset(folder, ident, path)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return Result(True, f"已保存 {ident}", {"job": ident, "result": str(path)})


_LOADERS = {
    ".glb": lambda path: bpy.ops.import_scene.gltf(filepath=path),
    ".obj": lambda path: bpy.ops.wm.obj_import(filepath=path),
    ".fbx": lambda path: bpy.ops.import_scene.fbx(filepath=path),
    ".stl": lambda path: bpy.ops.wm.stl_import(filepath=path),
}


def _current_scene(context):
    """The window's scene; in background runs without a window, the context scene."""
    return context.window.scene if context.window else context.scene


def _import_result(context, values):
    path = logic.importable_result(prefs.project_root(), values["job"])
    suffix = path.suffix.lower()
    original = _current_scene(context)
    before = set(bpy.data.objects)
    if values["separate"]:
        if context.window is None:
            raise ValueError("另建场景需要一个窗口")
        context.window.scene = bpy.data.scenes.new("Relay · " + path.stem)
    try:
        if suffix in logic.IMAGES:
            image = bpy.data.images.load(str(path), check_existing=True)
            obj = bpy.data.objects.new(path.stem, None)
            obj.empty_display_type = "IMAGE"
            obj.data = image
            _current_scene(context).collection.objects.link(obj)
        elif "FINISHED" not in _LOADERS[suffix](str(path)):
            raise RuntimeError("导入已取消")
        _current_scene(context)["mrelay_last_source"] = f"{values['job']} · {path.name}"
    except Exception:
        if values["separate"]:
            failed = _current_scene(context)
            context.window.scene = original
            bpy.data.scenes.remove(failed)
        raise
    message = f"已导入 {path.name}"
    imported = [obj for obj in bpy.data.objects if obj not in before and obj.type == "MESH"]
    if values["drop_in"] and imported:
        for obj in context.view_layer.objects:
            obj.select_set(False)
        for obj in imported:
            obj.select_set(True)
        context.view_layer.objects.active = imported[0]
        dropped = REGISTRY.invoke("interaction.drop_in", {}, context, actor="human")
        if not dropped.ok:
            message += f"（落下未完成：{dropped.message}）"
    return Result(True, message, {"path": str(path)})


PLACEABLE = frozenset({".glb", ".obj", ".fbx", ".stl"})


def _bbox_center(points):
    low = [min(p[i] for p in points) for i in range(3)]
    high = [max(p[i] for p in points) for i in range(3)]
    return Vector([(low[i] + high[i]) * 0.5 for i in range(3)])


def _settle(context, roots, created, location, normal, align):
    """Stands the created objects on the surface point (location, normal), bounding-box centre over it."""
    graph = context.evaluated_depsgraph_get()
    points = [p for ob in created if ob.type == "MESH" for p in world_points(ob, graph)]
    center = _bbox_center(points)
    rotation, move = geometry.place_on_surface(
        points, tuple(center), tuple(location), tuple(normal), align=align
    )
    rot4 = Matrix(rotation).to_4x4()
    pivot = Vector(center)
    lateral = geometry.footprint_offset(center, location, normal)
    transform = Matrix.Translation(pivot + Vector(move) + Vector(lateral)) @ rot4 @ Matrix.Translation(-pivot)
    for ob in roots:
        ob.matrix_world = transform @ ob.matrix_world
    context.view_layer.update()


def place_mesh_at(context, path: Path, location, normal, *, align: bool = False) -> list[str]:
    """Imports a mesh file and stands it on the given surface point. Returns the new root object names.

    The caller casts its ray before the import, so the new objects cannot block the hit.
    """
    if path.suffix.lower() not in PLACEABLE or not path.is_file():
        raise ValueError("只能放置 glb、obj、fbx 或 stl 网格素材")
    before = set(bpy.data.objects)
    try:
        if "FINISHED" not in _LOADERS[path.suffix.lower()](str(path)):
            raise RuntimeError("导入已取消")
        created = [ob for ob in bpy.data.objects if ob not in before]
        roots = [ob for ob in created if ob.parent is None or ob.parent not in created]
        if not any(ob.type == "MESH" for ob in created):
            raise ValueError("素材中没有网格")
        _settle(context, roots, created, location, normal, align)
    except Exception:
        for ob in [ob for ob in bpy.data.objects if ob not in before]:
            bpy.data.objects.remove(ob, do_unlink=True)
        raise
    return [ob.name for ob in roots]


def _place_asset(context, values):
    root = prefs.project_root()
    if bool(values["job"]) == bool(values["source"]):
        raise ValueError("请给出任务编号或文件，二选一")
    if values["job"]:
        path = logic.importable_result(root, values["job"])
    else:
        path = Path(bpy.path.abspath(values["source"])).expanduser().resolve()
    if path.suffix.lower() not in PLACEABLE or not path.is_file():
        raise ValueError("只能放置 glb、obj、fbx 或 stl 网格素材")
    before = set(bpy.data.objects)
    try:
        status = _LOADERS[path.suffix.lower()](str(path))
        if "FINISHED" not in status:
            raise RuntimeError("导入已取消")
        created = [ob for ob in bpy.data.objects if ob not in before]
        roots = [ob for ob in created if ob.parent is None or ob.parent not in created]
        if not any(ob.type == "MESH" for ob in created):
            raise ValueError("素材中没有网格")
        graph = context.evaluated_depsgraph_get()
        cursor = context.scene.cursor.location
        points = [p for ob in created if ob.type == "MESH" for p in world_points(ob, graph)]
        center = _bbox_center(points)
        shift = Vector((cursor.x - center.x, cursor.y - center.y, 0.0))
        for ob in roots:
            ob.matrix_world = Matrix.Translation(shift) @ ob.matrix_world
        context.view_layer.update()
        points = [p for ob in created if ob.type == "MESH" for p in world_points(ob, graph)]
        center = _bbox_center(points)
        top = max(p[2] for p in points) + 1e-3
        found = surface_hit(context, (cursor.x, cursor.y, top), (0.0, 0.0, -1.0), created)
        if found is None:
            raise ValueError("光标下方没有表面")
        location, normal = found
        _settle(context, roots, created, location, normal, values["align"])
    except Exception:
        for ob in [ob for ob in bpy.data.objects if ob not in before]:
            bpy.data.objects.remove(ob, do_unlink=True)
        raise
    names = [ob.name for ob in roots]
    message = f"已放到光标下表面：{path.name}"
    if values["drop_in"]:
        bpy.ops.object.select_all(action="DESELECT")
        for ob in roots:
            ob.select_set(True)
        context.view_layer.objects.active = roots[0]
        dropped = REGISTRY.invoke("interaction.drop_in", {"focus": False}, context, actor="human")
        message += " · 已加落地动画" if dropped.ok else f" · 落地动画未加：{dropped.message}"
    return Result(True, message, {"objects": names})


REGISTRY.add(
    Operation(
        id="project.place_asset",
        label="放入场景并贴到表面",
        description="把台账中的网格素材或选定文件导入场景，中心对齐光标并贴到光标下的表面；可选接入交互落地",
        params=(
            Param("job", "str", "台账任务编号（与文件二选一）", default=""),
            Param(
                "source",
                "path",
                "网格文件（与任务二选一；Agent 只能选项目内文件）",
                default="",
                subtype="FILE_PATH",
            ),
            Param("align", "bool", "对齐到表面法线", default=False),
            Param("drop_in", "bool", "放入后调用 interaction.drop_in", default=False),
        ),
        run=_place_asset,
    )
)

REGISTRY.add(
    Operation(
        id="project.set_root",
        label="设置项目目录",
        description="选择 MRelay 保存素材、记录和交付文件的目录",
        params=(Param("root", "path", "目录", required=True, subtype="DIR_PATH"),),
        run=_set_root,
        undo=False,
        agent=False,
    )
)

REGISTRY.add(
    Operation(
        id="project.list_jobs",
        label="列出任务",
        description="按创建时间倒序列出项目台账中的任务记录",
        run=_list_jobs,
        undo=False,
    )
)

REGISTRY.add(
    Operation(
        id="project.import_file",
        label="导入文件",
        description="把一个素材文件复制进项目台账；人可选任意位置，Agent 只能选项目内的文件",
        params=(Param("source", "path", "素材文件", required=True),),
        run=_import_file,
    )
)

REGISTRY.add(
    Operation(
        id="project.ingest_inbox",
        label="收取 inbox 素材",
        description="把项目 inbox 目录中的新素材登记为资产任务，已登记的按名称与哈希跳过",
        run=_ingest,
        undo=False,
    )
)

REGISTRY.add(
    Operation(
        id="project.snapshot",
        label="保存快照",
        description="把当前场景渲染或导出为资产，写入项目台账",
        params=(Param("mode", "enum", "方式", default="RENDER", choices=("RENDER", "EXPORT_GLB")),),
        run=_snapshot,
    )
)

REGISTRY.add(
    Operation(
        id="project.import_result",
        label="导回任务结果",
        description="把台账中某个任务的结果文件导入 Blender，可选另建场景",
        params=(
            Param("job", "str", "任务编号", required=True),
            Param("separate", "bool", "另建场景", default=False),
            Param("drop_in", "bool", "网格落下入场", default=True),
        ),
        run=_import_result,
    )
)
