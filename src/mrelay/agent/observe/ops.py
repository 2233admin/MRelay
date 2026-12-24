# SPDX-License-Identifier: GPL-3.0-only
"""observe.*, verify.*, checkpoint.* and sandbox.* operations. bpy lives here; the math is in logic.py."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import bpy
from mathutils import Vector

from ...blender import prefs
from ...core.ops import REGISTRY, Operation, Param, Result, project_path
from . import logic

ACTIVE = "mrelay_active_sandbox"
SANDBOX = "mrelay_sandbox"
ORIGIN = "mrelay_origin"
SOURCE = "mrelay_src"
_DATA_COLLECTIONS = {
    "Mesh": "meshes",
    "Camera": "cameras",
    "Light": "lights",
    "Curve": "curves",
    "Material": "materials",
}
RENDER_ENGINE = "BLENDER_WORKBENCH"


def _root() -> Path:
    return prefs.project_root()


def _rounded(values) -> list[float]:
    return [round(float(v), 6) for v in values]


def agent_scene(scene: bpy.types.Scene) -> bpy.types.Scene:
    """The scene agent operations run in: the active sandbox of the working scene, else the working scene."""
    active = scene.get(ACTIVE)
    found = bpy.data.scenes.get(active) if active else None
    return found or scene


def _fresh(scene: bpy.types.Scene) -> None:
    """Evaluate transforms: matrix_world is stale after a location change until the layer updates."""
    scene.view_layers[0].update()


def _selected(scene: bpy.types.Scene) -> list[bpy.types.Object]:
    layer = scene.view_layers[0]
    return [o for o in scene.objects if o.select_get(view_layer=layer)]


def _scoped(scene: bpy.types.Scene, scope: str, collection: str) -> list[bpy.types.Object]:
    if scope == "SELECTED":
        return _selected(scene)
    if scope == "COLLECTION":
        found = bpy.data.collections.get(collection)
        if found is None:
            raise ValueError(f"没有集合：{collection}")
        return list(found.all_objects)
    return list(scene.objects)


def _named(scene: bpy.types.Scene, text: str) -> list[bpy.types.Object]:
    names = logic.names_of(text)
    _fresh(scene)
    if not names:
        return _selected(scene)
    missing = [n for n in names if n not in scene.objects]
    if missing:
        raise ValueError(f"没有物体：{', '.join(missing)}")
    return [scene.objects[n] for n in names]


def _record(obj: bpy.types.Object, scene: bpy.types.Scene) -> dict[str, Any]:
    matrix = obj.matrix_world
    try:
        corners = [matrix @ Vector(c) for c in obj.bound_box]
    except (AttributeError, TypeError):
        corners = [matrix.translation] * 8
    lo = [min(c[i] for c in corners) for i in range(3)]
    hi = [max(c[i] for c in corners) for i in range(3)]
    return {
        "name": obj.name,
        "type": obj.type,
        "parent": obj.parent.name if obj.parent else "",
        "location": _rounded(obj.location),
        "rotation": _rounded(obj.rotation_euler),
        "scale": _rounded(obj.scale),
        "bbox_min": _rounded(lo),
        "bbox_max": _rounded(hi),
        "materials": [slot.material.name for slot in obj.material_slots if slot.material],
        "visible": obj.visible_get(view_layer=scene.view_layers[0]),
    }


def _camera(obj: bpy.types.Object) -> dict[str, Any]:
    data = obj.data
    return {
        "name": obj.name,
        "type": data.type,
        "lens": float(data.lens),
        "sensor_width": float(data.sensor_width),
        "sensor_height": float(data.sensor_height),
        "sensor_fit": data.sensor_fit,
        "shift_x": float(data.shift_x),
        "shift_y": float(data.shift_y),
        "ortho_scale": float(data.ortho_scale),
        "matrix_world": [list(map(float, row)) for row in obj.matrix_world],
    }


def _aspect(scene: bpy.types.Scene) -> float:
    r = scene.render
    return (r.resolution_x * r.pixel_aspect_x) / (r.resolution_y * r.pixel_aspect_y)


def snapshot(scene: bpy.types.Scene, scope: str = "ALL", collection: str = "") -> dict[str, Any]:
    _fresh(scene)
    objs = _scoped(scene, scope, collection)
    return {
        "objects": [_record(o, scene) for o in objs],
        "cameras": [_camera(o) for o in objs if o.type == "CAMERA"],
        "lights": [
            {"name": o.name, "type": o.data.type, "energy": round(float(o.data.energy), 6)}
            for o in objs
            if o.type == "LIGHT"
        ],
        "frame_range": [scene.frame_start, scene.frame_end],
        "unit_scale": float(scene.unit_settings.scale_length),
    }


def _checkpoint_dir() -> Path:
    folder = _root() / ".mrelay" / "checkpoints"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _checkpoint_id(value: str) -> str:
    if not logic.checkpoint_id_ok(value):
        raise ValueError("checkpoint 不是有效的检查点编号")
    return value


def _used_by(objects) -> set:
    """Object data and the materials on it, so that orphans can go once the objects do."""
    found = set()
    for obj in objects:
        if obj.data is not None:
            found.add(obj.data)
            found.update(getattr(obj.data, "materials", ()) or ())
        found.update(slot.material for slot in obj.material_slots if slot.material)
    return {d for d in found if d is not None}


def _drop_unused(datas) -> None:
    """Remove datablocks left with no users; materials last, after the meshes that referenced them."""
    for data in sorted(datas, key=lambda d: type(d).__name__ == "Material"):
        collection = getattr(bpy.data, _DATA_COLLECTIONS.get(type(data).__name__, ""), None)
        if collection is not None and data.users == 0 and data.name in collection:
            collection.remove(data)


def _clear(scene: bpy.types.Scene) -> None:
    objects = list(scene.objects)
    datas = _used_by(objects)
    for obj in objects:
        bpy.data.objects.remove(obj, do_unlink=True)
    for name in [c.name for c in scene.collection.children_recursive]:
        if name in bpy.data.collections:
            bpy.data.collections.remove(bpy.data.collections[name])
    _drop_unused(datas)


def _hierarchy(scene: bpy.types.Scene) -> dict[str, Any]:
    """Child collections (parent first; "" is the scene's master collection) and the master's own objects."""
    links: list[dict[str, str]] = []

    def walk(parent: str, collection: bpy.types.Collection) -> None:
        for child in collection.children:
            links.append({"parent": parent, "name": child.name})
            walk(child.name, child)

    walk("", scene.collection)
    return {"links": links, "master_objects": [o.name for o in scene.collection.objects]}


def _relink(scene: bpy.types.Scene, hierarchy: dict[str, Any]) -> None:
    for link in hierarchy["links"]:
        parent = scene.collection if not link["parent"] else bpy.data.collections[link["parent"]]
        if link["name"] not in parent.children:
            parent.children.link(bpy.data.collections[link["name"]])
    for name in hierarchy["master_objects"]:
        if name not in scene.collection.objects:
            scene.collection.objects.link(bpy.data.objects[name])


# ---- observe ---------------------------------------------------------------


def _scene_op(ctx, v):
    data = snapshot(ctx.scene, v["scope"], v["collection"])
    return Result(True, f"{len(data['objects'])} 个物体", data)


def _diff_op(ctx, v):
    path = _checkpoint_dir() / f"{_checkpoint_id(v['checkpoint'])}.json"
    if not path.is_file():
        raise ValueError("没有这个检查点")
    old = json.loads(path.read_text(encoding="utf-8"))["objects"]
    out = logic.diff(old, snapshot(ctx.scene)["objects"])
    text = f"新增 {len(out['added'])}，删除 {len(out['removed'])}，改动 {len(out['changed'])}"
    return Result(True, text, out)


def _render_op(ctx, v):
    scene = ctx.scene
    camera = scene.objects[v["camera"]] if v["camera"] else scene.camera
    if camera is None or camera.type != "CAMERA":
        raise ValueError("需要一台相机")
    root = _root()
    folder = root / ".mrelay" / "renders"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{os.urandom(6).hex()}.png"
    render = scene.render
    image = render.image_settings
    saved = (
        render.engine,
        render.resolution_x,
        render.resolution_y,
        render.resolution_percentage,
        render.filepath,
        image.file_format,
        image.color_mode,
        scene.camera,
    )
    scale = v["size"] / max(render.resolution_x, render.resolution_y)
    try:
        render.engine = RENDER_ENGINE
        render.resolution_x = max(1, round(saved[1] * scale))
        render.resolution_y = max(1, round(saved[2] * scale))
        render.resolution_percentage = 100
        image.file_format = "PNG"
        image.color_mode = "RGB"
        render.filepath = str(target)
        scene.camera = camera
        with bpy.context.temp_override(scene=scene):
            bpy.ops.render.render(write_still=True)
    finally:
        (
            render.engine,
            render.resolution_x,
            render.resolution_y,
            render.resolution_percentage,
            render.filepath,
            image.file_format,
            image.color_mode,
            scene.camera,
        ) = saved
    if not target.is_file():
        raise RuntimeError("渲染没有输出文件")
    return Result(True, "已渲染预览", {"path": target.relative_to(root).as_posix()})


# ---- verify ----------------------------------------------------------------


def _verdict(out: dict, failing: str) -> Result:
    count = len(out.get(failing, []))
    return Result(out["ok"], "通过" if out["ok"] else f"{count} 项不满足", out)


def _grounded_op(ctx, v):
    records = [_record(o, ctx.scene) for o in _named(ctx.scene, v["objects"])]
    return _verdict(logic.grounded(records, v["tolerance"]), "failures")


def _camera_for(scene: bpy.types.Scene, name: str) -> bpy.types.Object:
    camera = scene.objects[name] if name else scene.camera
    if camera is None or camera.type != "CAMERA":
        raise ValueError("需要一台相机")
    return camera


def _in_frame_op(ctx, v):
    scene = ctx.scene
    camera = _camera_for(scene, v["camera"])
    records = [_record(o, scene) for o in _named(scene, v["objects"])]
    out = logic.in_frame(records, _camera(camera), _aspect(scene), v["margin"])
    return _verdict(out, "failures")


def _no_overlap_op(ctx, v):
    records = [_record(o, ctx.scene) for o in _named(ctx.scene, v["objects"])]
    return _verdict(logic.no_overlap(records), "pairs")


def _exposure_op(ctx, v):
    source = project_path(v["path"], _root())
    if not source.is_file():
        raise ValueError("没有这张图片")
    image = bpy.data.images.load(str(source), check_existing=False)
    try:
        pixels = list(image.pixels)
    finally:
        bpy.data.images.remove(image)
    out = logic.exposure(logic.luma(pixels), v["low"], v["high"], v["max_clipped"])
    return Result(out["ok"], "曝光在范围内" if out["ok"] else "高光或暗部裁切超出预算", out)


def _naming_op(ctx, v):
    out = logic.naming([o.name for o in ctx.scene.objects], v["pattern"])
    return _verdict(out, "bad")


# ---- checkpoint ------------------------------------------------------------


def _create_op(ctx, v):
    scene = ctx.scene
    cid = os.urandom(8).hex()
    folder = _checkpoint_dir()
    bpy.data.libraries.write(str(folder / f"{cid}.blend"), {scene}, fake_user=True)
    meta = {
        "checkpoint": cid,
        "label": v["label"],
        "scene": scene.name,
        "hierarchy": _hierarchy(scene),
        **snapshot(scene),
    }
    temp = folder / f"{cid}.json.tmp"
    temp.write_text(json.dumps(meta, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    os.replace(temp, folder / f"{cid}.json")
    return Result(True, f"检查点 {cid}", {"checkpoint": cid})


def _restore_op(ctx, v):
    cid = _checkpoint_id(v["checkpoint"])
    blend = _checkpoint_dir() / f"{cid}.blend"
    if not blend.is_file():
        raise ValueError("没有这个检查点")
    meta = json.loads((_checkpoint_dir() / f"{cid}.json").read_text(encoding="utf-8"))
    scene = ctx.scene
    hierarchy = meta.get("hierarchy") or {"links": [], "master_objects": [o["name"] for o in meta["objects"]]}
    _clear(scene)
    for link in hierarchy["links"]:
        if link["name"] in bpy.data.collections:
            bpy.data.collections.remove(bpy.data.collections[link["name"]])
    for obj in meta["objects"]:
        if obj["name"] in bpy.data.objects:
            stale = bpy.data.objects[obj["name"]]
            datas = _used_by([stale])
            bpy.data.objects.remove(stale, do_unlink=True)
            _drop_unused(datas)
    with bpy.data.libraries.load(str(blend), link=False) as (src, dst):
        dst.collections = list(src.collections)
        dst.objects = list(src.objects)
    _relink(scene, hierarchy)
    _fresh(scene)
    return Result(True, f"已恢复检查点 {cid}", {"restored": cid})


# ---- sandbox ---------------------------------------------------------------


def _sandbox_for(ctx, name: str) -> bpy.types.Scene:
    if name:
        found = bpy.data.scenes.get(name)
        if found is None or not found.get(SANDBOX):
            raise ValueError(f"没有沙盒：{name}")
        return found
    if ctx.scene.get(SANDBOX):
        return ctx.scene
    active = ctx.scene.get(ACTIVE)
    if not active:
        raise ValueError("没有进行中的沙盒")
    return bpy.data.scenes[active]


def _origin_of(sandbox: bpy.types.Scene) -> bpy.types.Scene:
    origin = bpy.data.scenes.get(sandbox.get(ORIGIN, ""))
    if origin is None:
        raise ValueError("沙盒的来源场景已不存在")
    return origin


def _remove_scene(sandbox: bpy.types.Scene) -> None:
    children = list(sandbox.collection.children_recursive)
    bpy.data.scenes.remove(sandbox)
    for coll in children:
        if coll.users == 0 and coll.name in bpy.data.collections:
            bpy.data.collections.remove(coll)


def copy_scene(origin: bpy.types.Scene, name: str, window=None) -> bpy.types.Scene:
    """A full copy of origin named name, marked as a sandbox of origin. Shared by sandbox.open and squads."""
    if not name or bpy.data.scenes.get(name):
        raise ValueError("沙盒名为空或已存在")
    if origin.get(SANDBOX):
        raise ValueError("当前场景本身是沙盒")
    originals = list(origin.objects)
    for obj in originals:
        obj[SOURCE] = obj.name
    before = {s.name for s in bpy.data.scenes}
    # The copy operator reads the window's scene, so pin the window to the origin for the copy.
    win = window or bpy.context.window
    try:
        with bpy.context.temp_override(scene=origin, **({"window": win} if win else {})):
            bpy.ops.scene.new(type="FULL_COPY")
    finally:
        for obj in originals:
            if SOURCE in obj:
                del obj[SOURCE]
        if win is not None:
            win.scene = origin
    copy = next(s for s in bpy.data.scenes if s.name not in before)
    copy.name = name
    copy[SANDBOX] = True
    copy[ORIGIN] = origin.name
    if ACTIVE in copy:
        del copy[ACTIVE]
    return copy


def _open_op(ctx, v):
    origin = ctx.scene
    name = v["name"].strip()
    if origin.get(ACTIVE) and bpy.data.scenes.get(origin[ACTIVE]):
        raise ValueError("已有进行中的沙盒")
    copy = copy_scene(origin, name, getattr(ctx, "window", None))
    origin[ACTIVE] = copy.name
    return Result(True, f"沙盒已打开：{copy.name}", {"scene": copy.name})


def _merge_op(ctx, v):
    sandbox = _sandbox_for(ctx, v["name"])
    origin = _origin_of(sandbox)
    incoming = list(sandbox.objects)
    originals = list(origin.objects)
    datas = _used_by(originals)
    for obj in originals:
        bpy.data.objects.remove(obj, do_unlink=True)
    _drop_unused(datas)
    for obj in incoming:
        for coll in list(obj.users_collection):
            coll.objects.unlink(obj)
        origin.collection.objects.link(obj)
        source = obj.get(SOURCE)
        if source and source not in bpy.data.objects:
            obj.name = source
        if SOURCE in obj:
            del obj[SOURCE]
    _remove_scene(sandbox)
    if ACTIVE in origin:
        del origin[ACTIVE]
    _fresh(origin)
    return Result(True, f"已合并进 {origin.name}", {"scene": origin.name})


def _discard_op(ctx, v):
    sandbox = _sandbox_for(ctx, v["name"])
    origin = bpy.data.scenes.get(sandbox.get(ORIGIN, ""))
    name = sandbox.name
    objects = list(sandbox.objects)
    datas = _used_by(objects)
    for obj in objects:
        bpy.data.objects.remove(obj, do_unlink=True)
    _drop_unused(datas)
    _remove_scene(sandbox)
    if origin is not None and ACTIVE in origin and origin[ACTIVE] == name:
        del origin[ACTIVE]
    return Result(True, f"已丢弃沙盒：{name}", {"scene": name})


# ---- registration ----------------------------------------------------------

_SCOPE = Param("scope", "enum", "范围", default="ALL", choices=("ALL", "SELECTED", "COLLECTION"))
_COLLECTION = Param("collection", "str", "集合名", default="")
_OBJECTS = Param("objects", "str", "物体（逗号分隔，空为选区）", default="")
_NAME = Param("name", "str", "沙盒名（空为当前沙盒）", default="")
_OPS = [
    Operation(
        id="observe.scene",
        label="观察场景",
        description="结构化场景图：物体、变换、世界包围盒、材质、灯光、相机、帧范围、单位",
        params=(_SCOPE, _COLLECTION),
        run=_scene_op,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="observe.diff",
        label="对比检查点",
        description="相对某个检查点的增、删、改",
        params=(Param("checkpoint", "str", "检查点编号", required=True),),
        run=_diff_op,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="observe.render",
        label="渲染预览",
        description="低分辨率预览图，按相机出图，结果存入项目 .mrelay/renders",
        params=(
            Param("camera", "str", "相机（空为当前相机）", default=""),
            Param("size", "int", "最长边像素", default=512, min=128, max=1024),
        ),
        run=_render_op,
        undo=False,
        effect="writes_files",
    ),
    Operation(
        id="verify.grounded",
        label="检查落地",
        description="最低点与地面（z=0）的差不超过容差",
        params=(_OBJECTS, Param("tolerance", "float", "容差（米）", default=0.001, min=0.0, max=1.0)),
        run=_grounded_op,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="verify.in_frame",
        label="检查画框内",
        description="物体包围盒的八个角都落在相机画框内，留出边距",
        params=(
            Param("camera", "str", "相机（空为当前相机）", default=""),
            _OBJECTS,
            Param("margin", "float", "边距（占画幅比例）", default=0.0, min=0.0, max=0.45),
        ),
        run=_in_frame_op,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="verify.no_overlap",
        label="检查不重叠",
        description="两两检查包围盒是否相交",
        params=(_OBJECTS,),
        run=_no_overlap_op,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="verify.exposure",
        label="检查曝光",
        description="按亮度统计暗部与高光的裁切比例",
        params=(
            Param("path", "path", "图片（项目内）", required=True),
            Param("low", "float", "暗部阈值", default=0.02, min=0.0, max=1.0),
            Param("high", "float", "高光阈值", default=0.98, min=0.0, max=1.0),
            Param("max_clipped", "float", "允许的裁切比例", default=0.02, min=0.0, max=1.0),
        ),
        run=_exposure_op,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="verify.naming",
        label="检查命名",
        description="所有物体名称须整体匹配正则",
        params=(Param("pattern", "str", "正则", required=True),),
        run=_naming_op,
        undo=False,
        effect="readonly",
    ),
    Operation(
        id="checkpoint.create",
        label="创建检查点",
        description="保存当前场景的副本与快照，供对比和恢复",
        params=(Param("label", "str", "说明", default=""),),
        run=_create_op,
        undo=False,
        effect="writes_files",
    ),
    Operation(
        id="checkpoint.restore",
        label="恢复检查点",
        description="用检查点替换当前场景的物体",
        params=(Param("checkpoint", "str", "检查点编号", required=True),),
        run=_restore_op,
        undo=False,
        effect="destructive",
    ),
    Operation(
        id="sandbox.open",
        label="打开沙盒",
        description="复制当前场景为沙盒，Agent 在沙盒中工作",
        params=(Param("name", "str", "沙盒名", required=True),),
        run=_open_op,
        undo=False,
        agent=False,
        effect="writes_files",
    ),
    Operation(
        id="sandbox.merge",
        label="合并沙盒",
        description="用沙盒的物体替换工作场景的物体，并关闭沙盒",
        params=(_NAME,),
        run=_merge_op,
        undo=False,
        effect="merges",
    ),
    Operation(
        id="sandbox.discard",
        label="丢弃沙盒",
        description="删除沙盒，工作场景不变",
        params=(_NAME,),
        run=_discard_op,
        undo=False,
        effect="destructive",
    ),
]

for _op in _OPS:
    REGISTRY.add(_op)
