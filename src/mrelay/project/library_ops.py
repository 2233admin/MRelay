# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/assets/service.py (library service), src/studio/assets/export.py,
# src/studio/assets/lifecycle.py, src/ops/history.py (retry and reuse), src/ops/asset_drop.py (drop placement)
# and src/studio/theme_collections/blender_scene.py (parametric modules). Registered on the registry.
"""Operations for the asset library. Logic lives in project/library, naming, versions, exchange, theme."""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import bpy
from mathutils import Vector

from ..blender import prefs
from ..core import procenv
from ..core.ops import REGISTRY, Operation, Param, Result, inside
from ..geometry import logic as geometry
from ..geometry.ops import surface_hit
from . import autosave, exchange, library, logic, naming, theme, tokens, versions
from . import ops as project_ops

_LAST_RECOVERY: list[float] = []
_SCHEDULE: list[autosave.AutosaveSchedule] = []
_IMAGE_SUFFIXES = logic.IMAGES
_MESH_SUFFIXES = frozenset({".glb", ".obj", ".fbx", ".stl"})


def _root() -> Path:
    return prefs.project_root()


def _guard(root: Path):
    return lambda folder: inside(folder, root)


def _names(text: str) -> list[str]:
    return [part.strip() for part in text.replace("，", ",").split(",") if part.strip()]


def _thumb_path(root: Path, ident: str) -> Path:
    return inside(root / library.thumb_relpath(ident), root)


def _image_thumbnail(source: Path, target: Path, max_side: int) -> None:
    image = bpy.data.images.load(str(source), check_existing=False)
    try:
        width, height = image.size[:]
        fitted = library.fit(int(width), int(height), max_side)
        image.scale(*fitted)
        target.parent.mkdir(parents=True, exist_ok=True)
        image.filepath_raw = str(target)
        image.file_format = "PNG"
        image.save()
    finally:
        bpy.data.images.remove(image)


def _model_thumbnail(source: Path, target: Path, max_side: int) -> None:
    """Renders a Workbench still of the model in a throw-away scene, so no GPU shader setup is needed."""
    before_objects = set(bpy.data.objects)
    before_meshes = set(bpy.data.meshes)
    scene = bpy.data.scenes.new("MRelay thumbnail")
    try:
        with bpy.context.temp_override(scene=scene):
            importer = {
                ".glb": lambda: bpy.ops.import_scene.gltf(filepath=str(source)),
                ".obj": lambda: bpy.ops.wm.obj_import(filepath=str(source)),
                ".fbx": lambda: bpy.ops.import_scene.fbx(filepath=str(source)),
                ".stl": lambda: bpy.ops.wm.stl_import(filepath=str(source)),
            }[source.suffix.lower()]
            if "FINISHED" not in importer():
                raise RuntimeError("模型导入已取消")
            meshes = [o for o in scene.objects if o.type == "MESH"]
            if not meshes:
                raise ValueError("模型中没有网格，无法生成缩略图")
            corners = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
            low = Vector([min(p[i] for p in corners) for i in range(3)])
            high = Vector([max(p[i] for p in corners) for i in range(3)])
            centre = (low + high) * 0.5
            radius = max((high - low).length * 0.5, 0.01)
            camera_data = bpy.data.cameras.new("MRelay thumbnail camera")
            camera = bpy.data.objects.new("MRelay thumbnail camera", camera_data)
            scene.collection.objects.link(camera)
            offset = Vector((radius * 2.2, -radius * 2.2, radius * 1.4))
            camera.location = centre + offset
            camera.rotation_euler = (centre - camera.location).to_track_quat("-Z", "Y").to_euler()
            scene.camera = camera
            light_data = bpy.data.lights.new("MRelay thumbnail light", "SUN")
            light = bpy.data.objects.new("MRelay thumbnail light", light_data)
            scene.collection.objects.link(light)
            scene.render.engine = "BLENDER_WORKBENCH"
            scene.render.resolution_x = scene.render.resolution_y = max_side
            scene.render.image_settings.file_format = "PNG"
            target.parent.mkdir(parents=True, exist_ok=True)
            scene.render.filepath = str(target)
            if "FINISHED" not in bpy.ops.render.render(write_still=True):
                raise RuntimeError("缩略图渲染已取消")
    finally:
        for obj in [o for o in bpy.data.objects if o not in before_objects]:
            bpy.data.objects.remove(obj, do_unlink=True)
        for mesh in [m for m in bpy.data.meshes if m not in before_meshes and m.users == 0]:
            bpy.data.meshes.remove(mesh)
        bpy.data.scenes.remove(scene)


def _video_thumbnail(source: Path, target: Path, max_side: int) -> None:
    """A poster frame from a registered ffmpeg (Blender's build has no video encoder)."""
    policy = prefs.process_policy()
    ffmpeg = next((p for p in sorted(policy.programs) if p.stem.lower() == "ffmpeg"), None)
    if ffmpeg is None:
        raise RuntimeError("生成视频封面需要在偏好设置的可启动程序中登记 ffmpeg")
    target.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        str(ffmpeg),
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-frames:v",
        "1",
        "-vf",
        f"scale='min({max_side},iw)':-2",
        str(target),
    ]
    proc = procenv.spawn(policy, argv, feature="library.poster", cwd=target.parent, quiet=True)
    try:
        code = proc.wait(timeout=120)
    finally:
        procenv.stop(proc)
    if code != 0 or not target.is_file():
        raise RuntimeError("视频封面生成失败")


def _thumbnail(root: Path, record: dict[str, Any], max_side: int) -> str:
    source = Path(str(record["result"]))
    target = _thumb_path(root, record["id"])
    suffix = source.suffix.lower()
    if suffix in _IMAGE_SUFFIXES:
        _image_thumbnail(source, target, max_side)
    elif suffix in _MESH_SUFFIXES:
        _model_thumbnail(source, target, max_side)
    elif suffix in library.VIDEO_SUFFIXES:
        _video_thumbnail(source, target, max_side)
    else:
        raise ValueError("这种格式没有缩略图")
    library.update(root, record["id"], {"thumb": library.thumb_relpath(record["id"])})
    return str(target)


# Operations -----------------------------------------------------------------------------------


def _list(context, values):
    removed = {"live": False, "removed": True, "all": None}[values["scope"]]
    rows = []
    for record in library.records(_root(), removed=removed):
        rows.append(
            {k: record[k] for k in ("id", "name", "media", "favorite", "tags", "removed_at", "version")}
        )
    return Result(True, f"{len(rows)} 个资产", {"assets": rows})


def _favorite(context, values):
    ids = library.ids_from(values["ids"])
    library.set_favorite(_root(), ids, values["favorite"])
    state = "收藏" if values["favorite"] else "取消收藏"
    return Result(True, f"已{state} {len(ids)} 个资产", {"ids": ids})


def _tag(context, values):
    ids = library.ids_from(values["ids"])
    tags = _names(values["tags"])
    changed = library.change_tags(_root(), ids, tags, values["mode"])
    return Result(True, f"已更新 {len(changed)} 个资产的标签", {"tags": changed})


def _remove(context, values):
    ids = library.remove(_root(), library.ids_from(values["ids"]))
    return Result(True, f"已移入最近移除 {len(ids)} 个", {"ids": ids})


def _restore(context, values):
    ids = library.restore(_root(), library.ids_from(values["ids"]))
    return Result(True, f"已恢复 {len(ids)} 个", {"ids": ids})


def _purge(context, values):
    if not values["confirm"]:
        raise ValueError("彻底删除不可撤销，请勾选确认")
    gone = library.purge(_root(), library.ids_from(values["ids"]))
    return Result(True, f"已彻底删除 {len(gone)} 个", {"ids": gone})


def _collection_create(context, values):
    entry = library.create_collection(_root(), values["name"], kind=values["kind"], query=values["query"])
    return Result(True, f"已建集合：{entry['name']}", {"collection": entry["id"]})


def _collection_add(context, values):
    root = _root()
    ids = library.ids_from(values["ids"])
    library.change_members(root, values["collection"], ids, remove_from=values["remove"])
    verb = "移出" if values["remove"] else "加入"
    return Result(True, f"已{verb}集合 {len(ids)} 个资产", {"ids": ids})


def _collection_rename(context, values):
    library.rename_collection(_root(), values["collection"], values["name"])
    return Result(True, "已改集合名", {})


def _collection_delete(context, values):
    library.delete_collection(_root(), values["collection"])
    return Result(True, "已删除集合（资产保留）", {})


def _rename(context, values):
    root = _root()
    wanted = library.ids_from(values["ids"]) if values["ids"] else None
    live = library.records(root)
    pool = [r for r in live if wanted is None or r["id"] in wanted]
    changes, reasons = naming.plan(pool, values["pattern"], values["find"], values["replace"])
    if reasons:
        first = next(iter(reasons.values()))
        return Result(False, f"{len(reasons)} 个名称冲突：{first}", {"conflicts": reasons})
    if not changes:
        return Result(False, "名称没有变化", {})
    batch = naming.apply(root, changes)
    return Result(True, f"已改名 {len(changes)} 个资产", {"batch": batch})


def _rename_undo(context, values):
    root = _root()
    batch = values["batch"] or naming.latest_batch(root)
    if not batch:
        raise ValueError("没有可撤销的改名")
    skipped = naming.undo(root, batch)
    message = "已撤销改名" if not skipped else f"已撤销，{len(skipped)} 个资产因后来又改动而跳过"
    return Result(True, message, {"skipped": skipped})


def _thumbnail_op(context, values):
    root = _root()
    records = {r["id"]: r for r in library.records(root, removed=None)}
    done, failed = [], {}
    for ident in library.ids_from(values["ids"]):
        if ident not in records:
            failed[ident] = "找不到资产"
            continue
        try:
            _thumbnail(root, records[ident], values["size"])
            done.append(ident)
        except (RuntimeError, ValueError, OSError, KeyError) as error:
            failed[ident] = str(error)
    message = f"已生成 {len(done)} 个缩略图"
    if failed:
        message += f"；{len(failed)} 个失败：{next(iter(failed.values()))}"
    return Result(bool(done), message, {"done": done, "failed": failed})


def _export(context, values):
    root = _root()
    wanted = set(library.ids_from(values["ids"]))
    records = [r for r in library.records(root) if r["id"] in wanted]
    if not records:
        raise ValueError("所选资产不在资产库中")
    stamp = time.strftime("%Y%m%d-%H%M%S")

    def cancelled() -> bool:
        return False

    if values["mode"] == "ZIP":
        target, count = exchange.export_zip(
            root, records, root / "exports" / f"{stamp}.zip", cancelled=cancelled
        )
        return Result(True, f"已打包 {count} 个资产", {"path": str(target)})
    folder = root / "exports" / stamp
    written, stopped = exchange.export_folder(root, records, folder, cancelled=cancelled)
    if stopped:
        return Result(False, "导出已取消", {})
    return Result(True, f"已导出 {len(written)} 个文件", {"path": str(folder)})


def _bundle_import(context, values):
    root = _root()
    source = Path(bpy.path.abspath(values["source"])).expanduser().resolve()
    if source.suffix.lower() != ".zip" or not source.is_file():
        raise ValueError("请选择资产包（zip）")
    staging = root / "staging" / uuid.uuid4().hex
    try:
        entries = exchange.read_bundle(source, staging, _guard(root))
        added = [logic.store_asset(root, Path(e["staged"]), _guard(root)) for e in entries]
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    applied = exchange.apply_bundle_metadata(root, entries, added)
    return Result(
        True, f"已导入 {len(added)} 个资产，恢复 {applied} 份标签与参数", {"jobs": [j["id"] for j in added]}
    )


def _relink(context, values):
    root = _root()
    search = Path(bpy.path.abspath(values["search"])).expanduser().resolve()
    missing = exchange.missing(library.records(root, removed=None))
    if not missing:
        return Result(True, "没有丢失的文件", {})
    matches = exchange.relink_matches(missing, search)
    done = exchange.relink(root, matches)
    return Result(True, f"已重新连接 {len(done)} 个，仍缺 {len(missing) - len(done)} 个", {"relinked": done})


def _save_version(context, values):
    root = _root()
    params = json.loads(values["params"] or "{}")
    if not isinstance(params, dict):
        raise ValueError("参数须为 JSON 对象")
    source = Path(bpy.path.abspath(values["file"])).expanduser().resolve()
    record = versions.save_as_version(
        root, values["source"], source, params=params, op=values["op"], guard=_guard(root)
    )
    return Result(True, f"已保存为版本 v{record['version']}", {"version": record["id"]})


def _history(context, values):
    chain = versions.history(_root(), values["source"])
    return Result(True, f"{len(chain)} 个版本", {"versions": [r["id"] for r in chain]})


def _reuse(context, values):
    params = versions.reuse_params(_root(), values["source"])
    return Result(True, f"{len(params)} 项参数", {"params": params})


def _compare(context, values):
    diff = versions.compare(_root(), values["first"], values["second"])
    return Result(True, "已比较" + ("（同一文件）" if diff["same_file"] else ""), diff)


def _retry(context, values):
    root = _root()
    record = library.get(root, values["source"])
    if not record["op"]:
        raise ValueError("这个资产没有记录生成操作，无法重试")
    result = REGISTRY.invoke(
        record["op"], dict(record["params"]), context, actor="human", log_path=prefs.log_dir() / "runs.jsonl"
    )
    return Result(result.ok, result.message, result.outputs)


def _prompt_refs(context, values):
    refs, unknown = tokens.resolve(values["text"], library.records(_root()))
    state = tokens.check_limit(len(refs), values["limit"] or None)
    message = f"{len(refs)} 个参考" + (f"，{len(unknown)} 个名称未找到" if unknown else "")
    return Result(True, message, {"refs": refs, "unresolved": unknown, "limit": state})


def _inbox(context, values):
    pending = library.pending_inbox(_root())
    return Result(True, f"收件箱中有 {len(pending)} 个待收取文件", {"pending": [p.name for p in pending]})


def _pointer_target(context, origin, direction):
    """Where a dropped file lands: the surface under the pointer ray, else the z = 0 ground under it."""
    hit = surface_hit(context, origin, direction, [])
    if hit is not None:
        return hit
    ground = geometry.ray_plane_hit(origin, direction, 0.0)
    if ground is None:
        raise ValueError("指针下方没有可放置的表面")
    return Vector(ground), Vector((0.0, 0.0, 1.0))


def _drop_target(context, values):
    """Pointer ray in a 3D view; the 3D cursor only where there is no 3D view."""
    if values["has_ray"]:
        origin = (values["ox"], values["oy"], values["oz"])
        direction = (values["dx"], values["dy"], values["dz"])
        return _pointer_target(context, origin, direction)
    if context.region_data is not None:
        raise ValueError("拖入 3D 视图时缺少指针位置")
    return Vector(context.scene.cursor.location), Vector((0.0, 0.0, 1.0))


def _drop(context, values):
    """Brings a file dropped into the viewport into the library and places it where the pointer is."""
    root = _root()
    source = Path(bpy.path.abspath(values["source"])).expanduser().resolve()
    if not source.is_file() or source.suffix.lower() not in logic.MEDIA:
        raise ValueError("只能拖入图像、模型或视频文件")
    record = logic.store_asset(root, source, _guard(root))
    suffix = source.suffix.lower()
    if suffix in _MESH_SUFFIXES:
        location, normal = _drop_target(context, values)
        names = project_ops.place_mesh_at(context, Path(record["result"]), location, normal)
        return Result(True, f"已放到表面：{source.name}", {"job": record["id"], "objects": names})
    if suffix in _IMAGE_SUFFIXES:
        location, _normal = _drop_target(context, values)
        before = set(bpy.data.objects)
        shown = REGISTRY.invoke(
            "project.import_result",
            {"job": record["id"], "separate": False, "drop_in": False},
            context,
            actor="human",
        )
        if not shown.ok:
            return Result(False, shown.message, {"job": record["id"]})
        for obj in [o for o in bpy.data.objects if o not in before]:
            obj.location = location
        return Result(True, shown.message, {"job": record["id"]})
    return Result(True, f"已入库 {source.name}（视频不直接放入视口）", {"job": record["id"]})


def write_recovery(root: Path, context) -> str:
    """Writes a recovery copy into the project's autosave folder. The open file keeps its name and state."""
    target = Path(autosave.autosave_location(str(root), bpy.data.filepath, os.getpid()))
    inside(target, root).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(target), copy=True)
    _LAST_RECOVERY[:] = [time.monotonic()]
    return str(target)


def _autosave(context, values):
    path = write_recovery(_root(), context)
    return Result(True, "已写入恢复副本", {"path": path})


def _theme_create(context, values):
    plan = theme.parse_plan(json.loads(values["plan"]))
    entry = library.create_collection(_root(), values["name"], kind="theme", plan=plan)
    return Result(
        True, f"已建主题集合：{entry['name']}（{len(plan['slots'])} 个计划资产）", {"collection": entry["id"]}
    )


def _theme_assemble(context, values):
    root = _root()
    store = library.read_store(root)
    entry = store["collections"].get(values["collection"])
    if entry is None or entry["kind"] != "theme":
        raise ValueError("请选择主题集合")
    slot = next((s for s in entry["plan"]["slots"] if s["id"] == values["slot"]), None)
    if slot is None:
        raise ValueError("计划中没有这个资产")
    if slot["route"] != "parametric":
        raise ValueError("只能装配参数化路线的资产；其它路线经生成模块提交")
    verts, faces = theme.recipe_mesh(slot["recipe"], tuple(slot["size"]))
    mesh = bpy.data.meshes.new(slot["name"])
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(slot["name"], mesh)
    context.collection.objects.link(obj)
    obj.location = context.scene.cursor.location
    return Result(True, f"已装配 {slot['name']}", {"object": obj.name})


def _op(
    ident: str,
    label: str,
    description: str,
    run,
    *,
    params: tuple[Param, ...] = (),
    undo: bool = True,
    agent: bool = True,
    effect: str = "undoable",
) -> None:
    REGISTRY.add(
        Operation(
            id=ident,
            label=label,
            description=description,
            run=run,
            params=params,
            undo=undo,
            agent=agent,
            effect=effect,
        )
    )


_IDS = Param("ids", "str", "资产编号，逗号分隔（16 位十六进制）", default="")
_BUNDLE = Param("source", "path", "资产包 zip 路径（人可选任意位置；Agent 只能选项目内）", default="")

_op(
    "library.list",
    "列出资产",
    "按范围列出资产库中的资产：live 为正常资产，removed 为最近移除，all 为全部",
    _list,
    params=(Param("scope", "enum", "范围", default="live", choices=("live", "removed", "all")),),
    undo=False,
    effect="readonly",
)
_op(
    "library.favorite",
    "收藏",
    "设置或取消资产收藏",
    _favorite,
    params=(_IDS, Param("favorite", "bool", "收藏", default=True)),
)
_op(
    "library.tag",
    "编辑标签",
    "为资产添加、移除或整体替换标签（逗号分隔）",
    _tag,
    params=(
        _IDS,
        Param("tags", "str", "标签，逗号分隔", default=""),
        Param("mode", "enum", "方式", default="add", choices=("add", "remove", "set")),
    ),
    undo=False,
)
_op("library.remove", "移入最近移除", "把资产移入最近移除，可恢复；不删除文件", _remove, params=(_IDS,))
_op("library.restore", "恢复", "从最近移除中恢复资产", _restore, params=(_IDS,))
_op(
    "library.purge",
    "彻底删除",
    "从最近移除中彻底删除资产及其文件，不可撤销",
    _purge,
    params=(_IDS, Param("confirm", "bool", "确认彻底删除（不可撤销）", default=False)),
    undo=False,
    agent=False,
    effect="destructive",
)
_op(
    "library.collection_create",
    "新建集合",
    "新建普通集合或智能集合（条件形如 media=image;favorite=1）",
    _collection_create,
    params=(
        Param("name", "str", "集合名称", required=True),
        Param("kind", "enum", "类型", default="folder", choices=("folder", "smart")),
        Param("query", "str", "智能集合条件", default=""),
    ),
)
_op(
    "library.collection_add",
    "加入集合",
    "把资产加入普通集合，或移出",
    _collection_add,
    params=(
        _IDS,
        Param("collection", "str", "集合编号", required=True),
        Param("remove", "bool", "移出而非加入", default=False),
    ),
)
_op(
    "library.collection_rename",
    "重命名集合",
    "重命名集合",
    _collection_rename,
    params=(
        Param("collection", "str", "集合编号", required=True),
        Param("name", "str", "名称", required=True),
    ),
)
_op(
    "library.collection_delete",
    "删除集合",
    "删除集合分组，资产保留",
    _collection_delete,
    params=(Param("collection", "str", "集合编号", required=True),),
    undo=False,
    agent=False,
    effect="destructive",
)
_op(
    "library.rename",
    "批量改名",
    "按模板（{name} 与 {n:03d}）或查找替换批量改名；冲突时不改，可整批撤销",
    _rename,
    params=(
        Param("pattern", "str", "命名模板", default=""),
        Param("find", "str", "查找", default=""),
        Param("replace", "str", "替换为", default=""),
        Param("ids", "str", "范围，留空为全部正常资产", default=""),
    ),
    undo=False,
)
_op(
    "library.rename_undo",
    "撤销改名",
    "撤销一次批量改名",
    _rename_undo,
    params=(Param("batch", "str", "改名批次编号，留空为最近一次", default=""),),
)
_op(
    "library.thumbnail",
    "生成缩略图",
    "本地渲染缩略图：图像缩放，模型用 Workbench 渲染，视频取封面（需 ffmpeg）",
    _thumbnail_op,
    params=(_IDS, Param("size", "int", "长边像素", default=256, min=8, max=4096)),
    undo=False,
    effect="writes_files",
)
_op(
    "library.export",
    "导出",
    "把资产导出到项目 exports 文件夹，或打包为带清单的 zip",
    _export,
    params=(_IDS, Param("mode", "enum", "方式", default="FOLDER", choices=("FOLDER", "ZIP"))),
    undo=False,
    effect="writes_files",
)
_op(
    "library.bundle_import",
    "从资产包导入",
    "导入 library.export 生成的 zip，校验哈希并恢复标签与参数",
    _bundle_import,
    params=(_BUNDLE,),
    undo=False,
    effect="writes_files",
)
_op(
    "library.relink",
    "重新连接丢失文件",
    "在所选文件夹内按名称与哈希寻找丢失的文件，找到后复制回资产目录",
    _relink,
    params=(Param("search", "path", "搜索文件夹", required=True, subtype="DIR_PATH"),),
    undo=False,
    effect="writes_files",
)
_op(
    "library.save_version",
    "另存为新版本",
    "把文件保存为资产所在组的新版本，并记录生成参数",
    _save_version,
    params=(
        Param("source", "str", "基础资产编号", required=True),
        Param("file", "path", "新版本文件", required=True, subtype="FILE_PATH"),
        Param("params", "str", "参数（JSON 对象）", default="{}"),
        Param("op", "str", "生成操作编号", default=""),
    ),
    undo=False,
    effect="writes_files",
)
_op(
    "library.history",
    "版本历史",
    "列出资产所在组的全部版本",
    _history,
    params=(Param("source", "str", "资产编号", required=True),),
    undo=False,
    effect="readonly",
)
_op(
    "library.reuse_params",
    "复用参数",
    "读取资产的生成参数，供新的运行使用",
    _reuse,
    params=(Param("source", "str", "资产编号", required=True),),
    undo=False,
    effect="readonly",
)
_op(
    "library.compare",
    "比较版本",
    "比较两个资产的文件、名称、标签、收藏与参数",
    _compare,
    params=(
        Param("first", "str", "资产编号", required=True),
        Param("second", "str", "资产编号", required=True),
    ),
    undo=False,
    effect="readonly",
)
_op(
    "library.retry",
    "重新生成",
    "用资产记录的操作与参数重新运行一次（经该操作自身的确认与权限）",
    _retry,
    params=(Param("source", "str", "资产编号", required=True),),
    undo=False,
    agent=False,
    effect="undoable",
)
_op(
    "library.prompt_refs",
    "解析提示词引用",
    "解析提示词中的 @名称 引用；limit 为 0 时不限制数量",
    _prompt_refs,
    params=(
        Param("text", "str", "提示词", default=""),
        Param("limit", "int", "参考数量上限，0 为不限", default=0, min=0, max=64),
    ),
    undo=False,
    effect="readonly",
)
_op(
    "library.inbox_pending",
    "收件箱待收取",
    "列出项目 inbox 中尚未入库的文件",
    _inbox,
    undo=False,
    effect="readonly",
)
_op(
    "library.autosave",
    "写入恢复副本",
    "立即把当前场景写入项目 .mrelay/autosave",
    _autosave,
    undo=False,
    agent=False,
    effect="writes_files",
)
_op(
    "library.theme_create",
    "新建主题集合",
    "用生产计划（JSON）新建主题集合",
    _theme_create,
    params=(
        Param("name", "str", "名称", required=True),
        Param("plan", "str", "生产计划 JSON", required=True),
    ),
    undo=False,
    agent=False,
    effect="writes_files",
)
_op(
    "library.theme_assemble",
    "装配参数化资产",
    "把主题计划中一个参数化路线的资产装配到场景",
    _theme_assemble,
    params=(
        Param("collection", "str", "主题集合编号", required=True),
        Param("slot", "str", "计划条目编号", required=True),
    ),
    agent=False,
)
_op(
    "library.drop",
    "拖入视口",
    "把拖入视口的文件入库，并放到指针下的表面（网格、图像）",
    _drop,
    params=(
        Param("source", "path", "文件", required=True, subtype="FILE_PATH"),
        Param("has_ray", "bool", "是否给出指针射线", default=False),
        Param("ox", "float", "射线起点 X", default=0.0),
        Param("oy", "float", "射线起点 Y", default=0.0),
        Param("oz", "float", "射线起点 Z", default=0.0),
        Param("dx", "float", "射线方向 X", default=0.0),
        Param("dy", "float", "射线方向 Y", default=0.0),
        Param("dz", "float", "射线方向 Z", default=0.0),
    ),
    undo=False,
    agent=False,
    effect="undoable",
)


def _tick() -> float:
    """Polled once a second. Writes a recovery copy when the autosave rules allow it."""
    if not _SCHEDULE:
        _SCHEDULE.append(autosave.AutosaveSchedule(time.monotonic()))
    enabled, interval = prefs.autosave_settings()
    context = bpy.context

    def observe() -> autosave.SessionState:
        modes = {obj.mode for obj in context.scene.objects}
        age = time.monotonic() - _LAST_RECOVERY[0] if _LAST_RECOVERY else None
        return autosave.SessionState(
            studio_modal=True,
            other_modal=False,
            transaction=False,
            dirty=bool(bpy.data.is_dirty),
            compatible=autosave.modes_allow_autosave(modes, global_undo=True, image_steps=True),
            last_write_age=age,
        )

    try:
        if _SCHEDULE[0].poll(time.monotonic(), autosave.AutosaveSettings(enabled, interval), observe):
            write_recovery(prefs.project_root(), context)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"MRelay autosave: {error}")
    return 1.0


def register_timers() -> None:
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=1.0, persistent=True)


def unregister_timers() -> None:
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    _SCHEDULE.clear()
