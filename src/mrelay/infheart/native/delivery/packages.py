# SPDX-License-Identifier: GPL-3.0-only
"""Project-local selection and receipts for the InfHeartOS export backend."""

import json
from datetime import datetime
from .asset_models import ManagedAsset
from uuid import uuid4
from pathlib import Path
from tempfile import mkdtemp
import bpy
import bpy.utils.previews
from .. import relay, project
from .asset_export import ExportItem, export_to_folder, export_to_zip
from .browser_model import BrowserAsset, BrowserState

_icons = None
FIELDS = (
    "search",
    "section",
    "kind",
    "format",
    "tags",
    "rating",
    "sort",
    "sort_reverse",
    "date_after",
    "date_before",
)
_types = {
    "image": ("图片", "IMAGE_DATA"),
    "model": ("模型", "MESH_DATA"),
    "video": ("视频", "FILE_MOVIE"),
    "audio": ("音频", "SOUND"),
}


def library(root):
    path = root / "asset_library.json"
    if path.resolve() != path:
        raise ValueError("资产索引不能为链接")
    if not path.exists():
        return {"version": 1, "assets": {}, "collections": {}}
    if path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("资产索引过大")
    data = json.loads(path.read_text(encoding="utf8"))
    if (
        data.get("version") != 1
        or not isinstance(data.get("assets"), dict)
        or not isinstance(data.get("collections"), dict)
    ):
        raise ValueError("资产索引格式错误")
    return data


def _state(cfg):
    for field in ("date_after", "date_before"):
        value = getattr(cfg, field)
        if value:
            datetime.strptime(value, "%Y-%m-%d")
    return BrowserState(**{key: getattr(cfg, key) for key in FIELDS})


def update_library(ctx, action, key=""):
    wm = ctx.window_manager
    root = project(wm.mrelay)
    cfg = wm.mr_packages
    if cfg.root != str(root):
        raise ValueError("请先刷新当前项目")
    data = library(root)
    collections = data["collections"]
    if action == "metadata":
        if not 0 <= cfg.index < len(cfg.items):
            raise ValueError("请先选择素材")
        row = cfg.items[cfg.index]
        tags = list(
            dict.fromkeys(t.strip() for t in row.tags.replace("，", ",").split(",") if t.strip())
        )
        data["assets"][row.key] = dict(
            tags=tags, favorite=row.favorite, rating=row.rating, note=row.note
        )
    elif action == "save":
        key = cfg.collection_name.strip()
        if not key or key in collections:
            raise ValueError("请填写未使用的集合名称")
        state = _state(cfg)
        collections[key] = dict(**state.query(), section=state.section)
    elif action == "delete":
        del collections[key]
    elif action in {"load", "reset"}:
        state = BrowserState()
        if action == "load":
            query = collections[key]
            state.use_query(query)
            state.section = BrowserState.decode(json.dumps(dict(query, version=1))).section
        for field in FIELDS:
            setattr(cfg, field, getattr(state, field))
        refresh(ctx)
        return
    else:
        raise ValueError("未知资产操作")
    temp = root / (uuid4().hex + ".tmp")
    with temp.open("x", encoding="utf8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
    temp.replace(root / "asset_library.json")
    cfg.collections = json.dumps(list(collections), ensure_ascii=False)
    cfg.status = "资产信息已保存" if action == "metadata" else "智能集合已更新"
    if action == "save":
        cfg.collection_name = ""


def _asset(root, job, meta):
    path = source(root, job)
    suffix = path.suffix.lower()
    kind = (
        "image"
        if suffix in relay.IMAGES | {".exr"}
        else "audio"
        if suffix == ".wav"
        else "video"
        if suffix in {".mp4", ".mov", ".webm"}
        else "model"
    )
    size = path.stat().st_size if path.is_file() else 0
    managed = ManagedAsset(
        tags=meta.get("tags", []),
        favorite=bool(meta.get("favorite")),
        rating=int(meta.get("rating", 0)),
        note=meta.get("note", ""),
        source_url="",
        hidden=False,
        category="",
        collection_ids=[],
        media_info={"size": size},
    )
    generations = (
        ()
        if job["kind"] == "asset"
        else (dict(task_id=job["id"], spec={"params": {"prompt": job.get("prompt", "")}}),)
    )
    return BrowserAsset(
        job["id"],
        job.get("name") or path.name,
        kind,
        str(path),
        datetime.fromisoformat(job["created"]).timestamp(),
        managed,
        generations,
    )


class MR_PG_delivery_item(bpy.types.PropertyGroup):
    selected: bpy.props.BoolProperty()
    name: bpy.props.StringProperty(name="交付名", maxlen=96)
    key: bpy.props.StringProperty()
    size: bpy.props.IntProperty()
    favorite: bpy.props.BoolProperty(name="收藏")
    rating: bpy.props.IntProperty(name="评分", min=0, max=5)
    tags: bpy.props.StringProperty(name="标签", maxlen=256)
    note: bpy.props.StringProperty(name="备注", maxlen=512)
    kind: bpy.props.StringProperty()
    suffix: bpy.props.StringProperty()
    created: bpy.props.StringProperty()


class MR_PG_delivery(bpy.types.PropertyGroup):
    items: bpy.props.CollectionProperty(type=MR_PG_delivery_item)
    index: bpy.props.IntProperty()
    root: bpy.props.StringProperty()
    target: bpy.props.StringProperty()
    status: bpy.props.StringProperty()
    collections: bpy.props.StringProperty(default="[]")
    collection_name: bpy.props.StringProperty(name="集合名称", maxlen=64)
    search: bpy.props.StringProperty(name="搜索")
    section: bpy.props.EnumProperty(
        name="范围",
        items=[
            ("all", "全部", ""),
            ("favorites", "收藏", ""),
            ("imported", "导入", ""),
            ("generated", "生成", ""),
        ],
    )
    kind: bpy.props.EnumProperty(
        name="类型", items=[("all", "全部", "")] + [(k, v[0], "") for k, v in _types.items()]
    )
    sort: bpy.props.EnumProperty(
        name="排序",
        items=[
            ("newest", "最新", ""),
            ("oldest", "最早", ""),
            ("name", "文件名", ""),
            ("size", "大小", ""),
            ("rating", "评分", ""),
        ],
    )
    sort_reverse: bpy.props.BoolProperty(name="反序")
    rating: bpy.props.IntProperty(name="最低评分", min=0, max=5)
    format: bpy.props.StringProperty(name="格式")
    tags: bpy.props.StringProperty(name="含全部标签")
    date_after: bpy.props.StringProperty(name="起始日")
    date_before: bpy.props.StringProperty(name="截止日")
    advanced: bpy.props.BoolProperty(name="更多筛选")
    preview_key: bpy.props.StringProperty()


class MR_UL_delivery(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "selected", text="")
        row.label(text=item.name, icon="SOLO_ON" if item.favorite else _types[item.kind][1])
        row.label(text=f"{item.size / 1024:.1f} MB" if item.size >= 1024 else f"{item.size} KB")


def source(root, job):
    directory = relay.location(root, job["id"])
    path = Path(job["result"])
    if (
        not path.is_absolute()
        or path.parent != directory
        or path.resolve() != path
        or path.suffix.lower() not in relay.MEDIA
        or path.is_symlink()
        or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1))
    ):
        raise ValueError("只支持项目任务目录内的普通媒体文件")
    return path


def refresh(ctx):
    wm = ctx.window_manager
    root = project(wm.mrelay)
    cfg = wm.mr_packages
    data = library(root)
    cfg.collections = json.dumps(list(data["collections"]), ensure_ascii=False)
    state = _state(cfg)
    checked = {i.key: i.name for i in cfg.items if i.selected and cfg.root == str(root)}
    rows = []
    for job in relay.jobs(root):
        if job.get("status") != "done" or not job.get("result"):
            continue
        try:
            rows.append(_asset(root, job, data["assets"].get(job["id"], {})))
        except (ValueError, OSError):
            continue
    matched = state.filter(rows)
    cfg.items.clear()
    cfg.index = 0
    cfg.root = str(root)
    cfg.target = ""
    cfg.preview_key = ""
    if _icons is not None:
        _icons.clear()
    for asset in matched:
        row = cfg.items.add()
        row.key = asset.key
        row.selected = row.key in checked
        row.name = checked.get(row.key) or asset.name
        row.size = (asset.managed.media_info["size"] + 1023) // 1024
        row.tags = ",".join(asset.managed.tags)
        row.note = asset.managed.note
        row.favorite = asset.favorite
        row.rating = asset.managed.rating
        row.kind = asset.kind
        row.suffix = Path(asset.path).suffix.lower()
        row.created = datetime.fromtimestamp(asset.created_at).strftime("%Y-%m-%d %H:%M")
    cfg.status = f"匹配 {len(cfg.items)} / {len(rows)} 项"


def export(ctx, archive):
    wm = ctx.window_manager
    cfg = wm.mr_packages
    root = project(wm.mrelay)
    if str(root) != cfg.root:
        raise ValueError("项目已切换，请刷新")
    items = []
    for row in cfg.items:
        if not row.selected:
            continue
        job = relay.get(root, row.key)
        if job["id"] != row.key or job["status"] != "done":
            raise ValueError("任务状态已变，请刷新")
        path = source(root, job)
        if path.exists() and job["kind"] == "asset" and relay.digest(path) != job["sha256"]:
            raise ValueError("原始素材校验失败 · " + row.name)
        items.append(ExportItem(row.name or path.name, path))
    if not items:
        raise ValueError("请勾选至少一份素材")
    parent = root / "deliveries"
    if parent.resolve() != parent:
        raise ValueError("交付目录不能是链接")
    parent.mkdir(exist_ok=True)
    batch = Path(mkdtemp(dir=parent, prefix="assets-"))
    result = (
        export_to_zip(items, batch / "assets.zip")
        if archive
        else export_to_folder(items, batch / "assets")
    )
    receipt = dict(
        exported=result.exported,
        missing=result.missing,
        items=[dict(id=row.key, name=row.name) for row in cfg.items if row.selected],
    )
    (batch / "receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf8"
    )
    cfg.target = str(batch)
    cfg.status = f"已导出 {result.exported} 项 · 缺失 {len(result.missing)} 项"
    return result


class MR_OT_packages(bpy.types.Operator):
    bl_idname = "mrelay.packages"
    bl_label = "素材交付"
    action: bpy.props.StringProperty()
    key: bpy.props.StringProperty()

    def invoke(self, context, event):
        if self.action == "delete":
            return context.window_manager.invoke_confirm(self, event, title="仅移除这个筛选集合？")
        return self.execute(context)

    def execute(self, context):
        cfg = context.window_manager.mr_packages
        try:
            if self.action == "refresh":
                refresh(context)
            elif self.action in {"save", "metadata", "load", "delete", "reset"}:
                update_library(context, self.action, self.key)
            elif self.action in {"preview", "import", "locate"}:
                wm = context.window_manager
                root = project(wm.mrelay)
                if cfg.root != str(root):
                    raise ValueError("请先刷新当前项目")
                row = cfg.items[cfg.index]
                path = source(root, relay.get(root, row.key))
                if not path.is_file():
                    raise ValueError("源文件缺失")
                if self.action == "preview":
                    if row.kind != "image" or _icons is None:
                        raise ValueError("仅图形界面支持图片预览")
                    _icons.clear()
                    _icons.load(row.key, str(path), "IMAGE")
                    cfg.preview_key = row.key
                elif self.action == "locate":
                    return bpy.ops.wm.path_open(filepath=str(path.parent))
                else:
                    from .. import refresh as sync, import_result

                    sync(wm.mrelay)
                    wm.mrelay.index = next(
                        i for i, item in enumerate(wm.mrelay.history) if item.key == row.key
                    )
                    import_result(context, wm.mrelay, False)
            elif self.action in {"all", "none"}:
                for item in cfg.items:
                    item.selected = self.action == "all"
            elif self.action in {"zip", "folder"}:
                result = export(context, self.action == "zip")
                self.report({"WARNING"} if result.missing else {"INFO"}, cfg.status)
            else:
                raise ValueError("未知操作")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class MR_PT_packages(bpy.types.Panel):
    bl_label = "资产浏览与批量交付"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MRelay"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        ui = self.layout
        wm = context.window_manager
        cfg = wm.mr_packages
        ui.prop(wm.mrelay, "root")
        ui.prop(cfg, "search", text="", icon="VIEWZOOM")
        ui.prop(cfg, "section", expand=True)
        row = ui.row(align=True)
        row.prop(cfg, "kind", text="")
        row.prop(cfg, "sort", text="")
        row.prop(cfg, "sort_reverse", text="", icon="SORT_DESC")
        ui.prop(cfg, "advanced")
        if cfg.advanced:
            ui.prop(cfg, "format")
            ui.prop(cfg, "tags")
            ui.label(text="格式、标签用英文逗号分隔")
            ui.prop(cfg, "rating")
            ui.label(text="日期格式 YYYY-MM-DD")
            ui.prop(cfg, "date_after")
            ui.prop(cfg, "date_before")
        row = ui.row(align=True)
        row.operator("mrelay.packages", text="刷新并筛选").action = "refresh"
        row.operator("mrelay.packages", text="重置").action = "reset"
        box = ui.box()
        box.label(text="智能集合 · 按筛选条件动态更新")
        row = box.row(align=True)
        row.prop(cfg, "collection_name", text="")
        row.operator("mrelay.packages", text="保存筛选").action = "save"
        for key in json.loads(cfg.collections):
            row = box.row(align=True)
            op = row.operator("mrelay.packages", text=key)
            op.action, op.key = "load", key
            op = row.operator("mrelay.packages", text="", icon="X")
            op.action, op.key = "delete", key
        row = ui.row(align=True)
        for cmd, label in [("all", "全选当前结果"), ("none", "全不选")]:
            row.operator("mrelay.packages", text=label).action = cmd
        if cfg.items:
            ui.template_list("MR_UL_delivery", "", cfg, "items", cfg, "index", rows=5)
            if 0 <= cfg.index < len(cfg.items):
                from .. import IMPORTABLE

                item = cfg.items[cfg.index]
                item_ui = ui.box()
                item_ui.label(text=f"{item.suffix}  ·  {item.created}")
                if _icons is not None and cfg.preview_key == item.key and item.key in _icons:
                    item_ui.template_icon(icon_value=_icons[item.key].icon_id, scale=7)
                row = item_ui.row(align=True)
                if item.kind == "image":
                    row.operator("mrelay.packages", text="预览").action = "preview"
                if item.suffix in IMPORTABLE:
                    row.operator("mrelay.packages", text="导入场景").action = "import"
                row.operator("mrelay.packages", text="定位文件").action = "locate"
                row = item_ui.row(align=True)
                row.prop(item, "favorite")
                row.prop(item, "rating")
                item_ui.prop(item, "tags")
                item_ui.prop(item, "note")
                item_ui.operator("mrelay.packages", text="保存收藏、评分和标签备注").action = "metadata"
                ui.prop(item, "name")
            ui.label(text=f"已选 {sum(item.selected for item in cfg.items)} 项 · 同名文件自动编号")
            row = ui.row(align=True)
            row.operator("mrelay.packages", text="导出文件夹").action = "folder"
            row.operator("mrelay.packages", text="导出 ZIP").action = "zip"
            ui.label(text="仅交付所选文件，不收集外部依赖")
        if cfg.status:
            ui.label(text=cfg.status)
        if cfg.target:
            ui.operator("wm.path_open", text="打开交付目录和清单").filepath = cfg.target


classes = (MR_PG_delivery_item, MR_PG_delivery, MR_UL_delivery, MR_OT_packages, MR_PT_packages)


def register():
    global _icons
    if not bpy.app.background:
        _icons = bpy.utils.previews.new()
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.mr_packages = bpy.props.PointerProperty(
        type=MR_PG_delivery, options={"SKIP_SAVE"}
    )


def unregister():
    global _icons
    if _icons is not None:
        bpy.utils.previews.remove(_icons)
    _icons = None
    del bpy.types.WindowManager.mr_packages
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
