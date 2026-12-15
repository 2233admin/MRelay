# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/agent/scene_context.py,
# src/studio/agent/tools/blender_scene/inspect_tools.py
"""Scene context and scene tools (section 六): reads, settings, collections, modifiers, file summary.

bpy lives here; the pure rules are in logic.py. Every operation is registered on core.ops.REGISTRY."""

from __future__ import annotations

import os
import platform
from dataclasses import asdict
from typing import Any

import addon_utils
import bpy

from ...core.ops import REGISTRY, Operation, Param, Result
from ..observe import ops as observe
from . import logic

_OBJECT = Param("object", "str", "物体名", required=True)
_OBJECTS = Param("objects", "str", "物体（逗号分隔，空为选区）", default="")
_COLLECTION = Param("collection", "str", "集合名", required=True)
_OFFSET = Param("offset", "int", "起始条目", default=0, min=0, max=1_000_000)
_LIMIT = Param("limit", "int", "最多条目", default=100, min=1, max=500)


def _objects_named(scene: bpy.types.Scene, text: str) -> list[bpy.types.Object]:
    names = [n.strip() for n in text.split(",") if n.strip()]
    if not names:
        layer = scene.view_layers[0]
        return [o for o in scene.objects if o.select_get(view_layer=layer)]
    missing = [n for n in names if n not in scene.objects]
    if missing:
        raise ValueError(f"没有物体：{', '.join(missing)}")
    return [scene.objects[n] for n in names]


def _tree(collection: bpy.types.Collection) -> dict[str, Any]:
    return {
        "name": collection.name,
        "objects": [o.name for o in collection.objects],
        "children": [_tree(child) for child in collection.children],
    }


def _snapshot(scene: bpy.types.Scene) -> logic.SceneSnapshot:
    view_layer = bpy.context.view_layer or scene.view_layers[0]
    active = view_layer.objects.active
    selected = view_layer.objects.selected
    version = ".".join(str(part) for part in bpy.app.version[:3])
    return logic.SceneSnapshot(
        blender_version=version,
        platform=platform.system() or "unknown",
        file_path=str(bpy.data.filepath or ""),
        file_dirty=bool(bpy.data.is_dirty),
        scene_name=str(scene.name),
        object_count=len(scene.objects),
        collection_count=len(bpy.data.collections),
        frame_current=int(scene.frame_current),
        frame_start=int(scene.frame_start),
        frame_end=int(scene.frame_end),
        fps=float(scene.render.fps) / float(scene.render.fps_base or 1.0),
        render_engine=str(scene.render.engine),
        unit_system=str(scene.unit_settings.system),
        mode=str(active.mode) if active is not None else "OBJECT",
        active_object=str(active.name) if active is not None else "",
        active_type=str(active.type) if active is not None else "",
        selected_count=len(selected),
        selected=tuple(str(o.name) for o in selected[: logic.MAX_SELECTED_NAMES]),
    )


def prompt_for(scene: bpy.types.Scene) -> str:
    """The header a run starts with: file, scene, frame and selection. Read on the main thread."""
    return logic.render_scene_prompt(_snapshot(scene))


def _context_op(ctx, v):
    scene = observe.agent_scene(ctx.scene)
    snap = _snapshot(scene)
    fields = asdict(snap)
    fields["selected"] = list(snap.selected)
    return Result(True, "场景上下文", {"prompt": logic.render_scene_prompt(snap), "fields": fields})


def _objects_op(ctx, v):
    rows = logic.flatten_tree(_tree(ctx.scene.collection))
    page, nxt = logic.page(rows, v["offset"], v["limit"])
    return Result(
        True, f"{len(page)} / {len(rows)} 条", {"rows": page, "total": len(rows), "next_offset": nxt}
    )


def _detail_op(ctx, v):
    obj = _objects_named(ctx.scene, v["object"])[0]
    mods = []
    for mod in obj.modifiers:
        values = {}
        for field in logic.MODIFIER_FIELDS.get(mod.type, ()):
            if field in mod.bl_rna.properties:
                values[field] = getattr(mod, field)
        mods.append({"name": mod.name, "type": mod.type, "summary": logic.modifier_summary(mod.type, values)})
    children = [c.name for c in obj.children]
    detail = {
        "name": obj.name,
        "type": obj.type,
        "data": obj.data.name if obj.data else "",
        "parent": obj.parent.name if obj.parent else "",
        "location": [float(x) for x in obj.location],
        "rotation": [float(x) for x in obj.rotation_euler],
        "scale": [float(x) for x in obj.scale],
        "materials": [s.material.name for s in obj.material_slots if s.material],
        "modifiers": mods,
        "constraints": [{"name": c.name, "type": c.type} for c in obj.constraints],
        "children": children[: logic.MAX_CHILDREN_LISTED],
        "children_count": len(children),
    }
    return Result(True, f"物体 {obj.name}", detail)


def _window_layout_op(ctx, v):
    windows = list(bpy.context.window_manager.windows)
    areas = []
    for window in windows:
        for area in window.screen.areas:
            areas.append(
                {"type": area.type, "ui_type": area.ui_type, "width": area.width, "height": area.height}
            )
    note = "" if areas else "后台运行没有窗口布局"
    return Result(True, note or f"{len(areas)} 个区域", {"areas": areas, "windows": len(windows)})


def _settings_op(ctx, v):
    scene = ctx.scene
    render = scene.render
    data = {
        "frame_start": scene.frame_start,
        "frame_end": scene.frame_end,
        "frame_current": scene.frame_current,
        "fps": float(render.fps) / float(render.fps_base or 1.0),
        "render_engine": render.engine,
        "unit_system": scene.unit_settings.system,
        "unit_scale": float(scene.unit_settings.scale_length),
        "resolution": [render.resolution_x, render.resolution_y],
    }
    return Result(True, "场景设置", data)


def _engines() -> tuple[str, ...]:
    return tuple(bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items.keys())


def _set_settings_op(ctx, v):
    scene = ctx.scene
    start = v.get("frame_start", scene.frame_start)
    end = v.get("frame_end", scene.frame_end)
    reason = logic.check_frame_range(start, end)
    if reason:
        raise ValueError(reason)
    if "render_engine" in v and v["render_engine"] not in _engines():
        raise ValueError(f"render_engine: 不支持 {v['render_engine']}")
    scene.frame_start = start
    scene.frame_end = end
    if "fps" in v:
        scene.render.fps = round(v["fps"])
        scene.render.fps_base = 1.0
    if "render_engine" in v:
        scene.render.engine = v["render_engine"]
    if "unit_system" in v:
        scene.unit_settings.system = v["unit_system"]
    if "unit_scale" in v:
        scene.unit_settings.scale_length = v["unit_scale"]
    return Result(True, f"已更新场景设置：{start}–{end}", {"frame_start": start, "frame_end": end})


def _collection_new_op(ctx, v):
    scene = ctx.scene
    name = v["name"].strip()
    if not name or name in bpy.data.collections:
        raise ValueError("集合名为空或已存在")
    parent = bpy.data.collections.get(v["parent"]) if v["parent"] else scene.collection
    if parent is None:
        raise ValueError(f"没有集合：{v['parent']}")
    coll = bpy.data.collections.new(name)
    parent.children.link(coll)
    return Result(True, f"已新建集合：{name}", {"collection": name})


def _collection_move_op(ctx, v):
    scene = ctx.scene
    target = bpy.data.collections.get(v["collection"]) or (
        scene.collection if v["collection"] == scene.collection.name else None
    )
    if target is None:
        raise ValueError(f"没有集合：{v['collection']}")
    objs = _objects_named(scene, v["objects"])
    for obj in objs:
        for coll in list(obj.users_collection):
            coll.objects.unlink(obj)
        target.objects.link(obj)
    return Result(True, f"已移入 {target.name}：{len(objs)} 个物体", {"moved": [o.name for o in objs]})


def _collection_remove_op(ctx, v):
    scene = ctx.scene
    coll = bpy.data.collections.get(v["name"])
    if coll is None:
        raise ValueError(f"没有集合：{v['name']}")
    if coll.name == scene.collection.name:
        raise ValueError("不能删除场景根集合")
    orphans = [o for o in coll.objects if len(o.users_collection) == 1]
    for obj in orphans:
        scene.collection.objects.link(obj)
    for parent in (scene.collection, *bpy.data.collections):
        if parent is not coll and coll.name in parent.children:
            parent.children.unlink(coll)
    for child in list(coll.children):
        coll.children.unlink(child)
    bpy.data.collections.remove(coll)
    return Result(True, f"已删除集合：{v['name']}（{len(orphans)} 个物体移到根集合）", {"removed": v["name"]})


def _find_op(ctx, v):
    rows = [(o.name, o.type) for o in ctx.scene.objects]
    names = logic.match_objects(rows, v["query"], v["type"])
    found = [{"name": n, "type": next(t for m, t in rows if m == n)} for n in names]
    return Result(True, f"{len(found)} 个匹配", {"matches": found})


def _apply_modifier_op(ctx, v):
    obj = _objects_named(ctx.scene, v["object"])[0]
    if v["modifier"] not in obj.modifiers:
        raise ValueError(f"没有修改器：{v['modifier']}")
    view_layer = ctx.scene.view_layers[0]
    with bpy.context.temp_override(
        scene=ctx.scene, view_layer=view_layer, object=obj, active_object=obj, selected_objects=[obj]
    ):
        bpy.ops.object.modifier_apply(modifier=v["modifier"])
    return Result(True, f"已应用修改器：{v['modifier']}", {"object": obj.name})


def _blend_summary_op(ctx, v):
    counts = {
        "objects": len(bpy.data.objects),
        "meshes": len(bpy.data.meshes),
        "materials": len(bpy.data.materials),
        "images": len(bpy.data.images),
        "collections": len(bpy.data.collections),
        "scenes": len(bpy.data.scenes),
        "libraries": len(bpy.data.libraries),
    }
    missing = []
    for img in bpy.data.images:
        if img.packed_file or img.source == "GENERATED" or not img.filepath:
            continue
        if not os.path.exists(bpy.path.abspath(img.filepath)):
            missing.append({"kind": "image", "name": img.name, "path": img.filepath})
    for lib in bpy.data.libraries:
        if not os.path.exists(bpy.path.abspath(lib.filepath)):
            missing.append({"kind": "library", "name": lib.name, "path": lib.filepath})
    links = [{"name": lib.name, "path": lib.filepath} for lib in bpy.data.libraries]
    return Result(
        True,
        f"{len(missing)} 个缺失文件",
        {"counts": counts, "missing": missing, "libraries": links, "file": bpy.data.filepath},
    )


def _addons_op(ctx, v):
    rows = []
    for module in addon_utils.modules():
        name = module.__name__
        _default, loaded = addon_utils.check(name)
        if v["enabled_only"] and not loaded:
            continue
        info = addon_utils.module_bl_info(module) or {}
        version = ".".join(str(part) for part in info.get("version", ()))
        rows.append(
            {"module": name, "name": info.get("name", name), "version": version, "enabled": bool(loaded)}
        )
    return Result(True, f"{len(rows)} 个插件", {"addons": rows})


_OPS = [
    Operation(
        id="scene.context",
        label="场景上下文",
        description="运行开始时注入的场景头：文件、场景、帧、选择",
        run=_context_op,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="observe.objects",
        label="对象树",
        description="集合与对象树（深度优先，分页）",
        params=(_OFFSET, _LIMIT),
        run=_objects_op,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="observe.object_detail",
        label="对象详情",
        description="单个物体的变换、材质、修改器（关键参数）、约束与子物体数量",
        params=(_OBJECT,),
        run=_detail_op,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="observe.window_layout",
        label="窗口布局",
        description="窗口中的编辑区类型与尺寸（后台运行为空）",
        run=_window_layout_op,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="scene.settings",
        label="场景设置",
        description="帧范围、帧率、渲染引擎、单位、分辨率",
        run=_settings_op,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="scene.set_settings",
        label="修改场景设置",
        description="帧范围、帧率、渲染引擎、单位，可撤销",
        params=(
            Param("frame_start", "int", "起始帧", min=-logic.MAX_FRAME, max=logic.MAX_FRAME),
            Param("frame_end", "int", "结束帧", min=-logic.MAX_FRAME, max=logic.MAX_FRAME),
            Param("fps", "float", "帧率", min=1.0, max=240.0),
            Param("render_engine", "str", "渲染引擎"),
            Param("unit_system", "enum", "单位制", choices=logic.UNIT_SYSTEMS),
            Param("unit_scale", "float", "单位比例", min=0.0001, max=10000.0),
        ),
        run=_set_settings_op,
        effect="undoable",
    ),
    Operation(
        id="scene.collection_new",
        label="新建集合",
        description="在父集合下新建集合（空为场景根）",
        params=(Param("name", "str", "集合名", required=True), Param("parent", "str", "父集合", default="")),
        run=_collection_new_op,
        effect="undoable",
    ),
    Operation(
        id="scene.collection_move",
        label="移入集合",
        description="把物体移入指定集合（从原集合移出）",
        params=(_OBJECTS, _COLLECTION),
        run=_collection_move_op,
        effect="undoable",
    ),
    Operation(
        id="scene.collection_remove",
        label="删除集合",
        description="删除集合；只属于它的物体移到场景根集合",
        params=(Param("name", "str", "集合名", required=True),),
        run=_collection_remove_op,
        effect="destructive",
    ),
    Operation(
        id="scene.find",
        label="查找物体",
        description="按名称子串（不区分大小写）与类型查找物体",
        params=(
            Param("query", "str", "名称子串", default=""),
            Param("type", "str", "物体类型（如 MESH、LIGHT）", default=""),
        ),
        run=_find_op,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="geometry.apply_modifier",
        label="应用修改器",
        description="应用物体上的一个修改器，改变网格数据",
        params=(_OBJECT, Param("modifier", "str", "修改器名", required=True)),
        run=_apply_modifier_op,
        effect="undoable",
    ),
    Operation(
        id="scene.addons",
        label="插件列表",
        description="已安装插件的模块名、名称、版本与启用状态（只读，不重载）",
        params=(Param("enabled_only", "bool", "只列出已启用的插件", default=False),),
        run=_addons_op,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="project.blend_summary",
        label="文件摘要",
        description="数据块计数、缺失的图片与链接库",
        run=_blend_summary_op,
        undo=False,
        effect="readonly",
    ),
]

for _op in _OPS:
    REGISTRY.add(_op)
