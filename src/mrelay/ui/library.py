# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/component/asset_browser.py and src/studio/assets/ui.py (browsing, filters,
# recently removed). Drawn with Blender's own UIList and previews: no custom drawing, no gpu.
"""Asset library panel: filtered UIList with thumbnail previews, collections, and the library's buttons."""

from __future__ import annotations

from pathlib import Path

import bpy
import bpy.utils.previews

from ..blender import operators, prefs
from ..project import library
from .common import Sidebar, op, result_line

_ICONS = {"image": "IMAGE_DATA", "model": "MESH_CUBE", "video": "FILE_MOVIE", "other": "FILE"}
_previews: list = []


def _preview_collection():
    if not _previews:
        _previews.append(bpy.utils.previews.new())
    return _previews[0]


def _icon_for(record: dict, root: Path) -> int:
    """Thumbnail preview when one has been rendered; otherwise 0 and the media icon is used."""
    relpath = record.get("thumb") or ""
    if not relpath:
        return 0
    path = root / relpath
    if not path.is_file():
        return 0
    collection = _preview_collection()
    key = record["id"]
    if key not in collection:
        collection.load(key, str(path), "IMAGE")
    return collection[key].icon_id


class MRELAY_PG_asset(bpy.types.PropertyGroup):
    ident: bpy.props.StringProperty()
    name: bpy.props.StringProperty()
    media: bpy.props.StringProperty()
    tags: bpy.props.StringProperty()
    favorite: bpy.props.BoolProperty()
    removed: bpy.props.BoolProperty()
    version: bpy.props.IntProperty()
    icon_id: bpy.props.IntProperty()


class MRELAY_PG_collection(bpy.types.PropertyGroup):
    ident: bpy.props.StringProperty()
    name: bpy.props.StringProperty()
    kind: bpy.props.StringProperty()


def _filter_changed(self, context):
    refresh(self)


class MRELAY_PG_library(bpy.types.PropertyGroup):
    rows: bpy.props.CollectionProperty(type=MRELAY_PG_asset)
    index: bpy.props.IntProperty()
    collections: bpy.props.CollectionProperty(type=MRELAY_PG_collection)
    collection_index: bpy.props.IntProperty()
    search: bpy.props.StringProperty(name="搜索", description="按名称筛选", update=_filter_changed)
    scope: bpy.props.EnumProperty(
        name="范围",
        items=[("live", "资产", "正常资产"), ("removed", "最近移除", "可恢复的已移除资产")],
        default="live",
        update=_filter_changed,
    )
    media: bpy.props.EnumProperty(
        name="类型",
        items=[
            ("all", "全部", ""),
            ("image", "图像", ""),
            ("model", "模型", ""),
            ("video", "视频", ""),
            ("other", "其它", ""),
        ],
        default="all",
        update=_filter_changed,
    )
    loaded: bpy.props.StringProperty()


class MRELAY_UL_asset(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type == "GRID":
            layout.label(text="", icon_value=item.icon_id or 0, icon=_ICONS.get(item.media, "FILE"))
            return
        row = layout.row(align=True)
        row.label(text="", icon_value=item.icon_id or 0, icon=_ICONS.get(item.media, "FILE"))
        row.label(text=item.name)
        if item.favorite:
            row.label(text="", icon="SOLO_ON")
        if item.version > 1:
            row.label(text=f"v{item.version}")


class MRELAY_UL_collection(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        layout.label(
            text=item.name, icon={"smart": "VIEWZOOM", "theme": "MATERIAL"}.get(item.kind, "FILE_FOLDER")
        )


def refresh(state) -> None:
    """Rebuilds the visible rows from the ledger, applying the scope, media type and search filters."""
    root = prefs.project_root()
    removed = state.scope == "removed"
    needle = state.search.casefold().strip()
    state.rows.clear()
    for record in library.records(root, removed=removed):
        if state.media != "all" and record["media"] != state.media:
            continue
        if needle and needle not in record["name"].casefold():
            continue
        row = state.rows.add()
        row.ident, row.name, row.media = record["id"], record["name"], record["media"]
        row.tags, row.favorite = ", ".join(record["tags"]), bool(record["favorite"])
        row.removed, row.version = bool(record["removed_at"]), int(record["version"])
        row.icon_id = _icon_for(record, root)
    if state.index >= len(state.rows):
        state.index = max(0, len(state.rows) - 1)
    state.collections.clear()
    for entry in library.read_store(root)["collections"].values():
        item = state.collections.add()
        item.ident, item.name, item.kind = entry["id"], entry["name"], entry["kind"]
    if state.collection_index >= len(state.collections):
        state.collection_index = max(0, len(state.collections) - 1)
    state.loaded = "ok"


def _after_run(context) -> None:
    state = getattr(context.window_manager, "mrelay_library", None)
    if state is not None:
        refresh(state)


class MRELAY_PT_library(Sidebar, bpy.types.Panel):
    bl_label = "资产库"
    bl_parent_id = "MRELAY_PT_project"

    def draw(self, context):
        layout = self.layout
        state = context.window_manager.mrelay_library
        if not state.loaded:
            layout.label(text="正在读取资产库…", icon="SORTTIME")
            return
        row = layout.row(align=True)
        row.prop(state, "search", text="", icon="VIEWZOOM")
        row.prop(state, "media", text="")
        layout.row().prop(state, "scope", expand=True)
        layout.template_list("MRELAY_UL_asset", "", state, "rows", state, "index", rows=5)
        visible = ",".join(r.ident for r in state.rows)
        selected = state.rows[state.index] if 0 <= state.index < len(state.rows) else None
        ids = selected.ident if selected else ""
        if state.scope == "removed":
            row = layout.row(align=True)
            sub = row.row(align=True)
            sub.enabled = bool(ids)
            op(sub, "library.restore", ids=ids)
            op(row, "library.purge", ids=ids)
        else:
            row = layout.row(align=True)
            row.enabled = bool(ids)
            op(row, "library.favorite#on", ids=ids)
            op(row, "library.favorite#off", ids=ids)
            op(row, "library.tag", ids=ids)
            op(row, "library.thumbnail", ids=ids)
            row = layout.row(align=True)
            row.enabled = bool(ids)
            op(row, "library.remove", ids=ids)
            op(row, "library.save_version", source=ids)
            op(row, "library.history", source=ids)
            op(row, "library.reuse_params", source=ids)
            op(row, "library.retry", source=ids)
        row = layout.row(align=True)
        row.enabled = bool(visible)
        op(row, "library.rename", ids=visible)
        op(row, "library.rename_undo")
        row = layout.row(align=True)
        row.enabled = bool(visible)
        op(row, "library.export#folder", ids=visible)
        op(row, "library.export#zip", ids=visible)
        op(layout, "library.bundle_import")
        op(layout, "library.relink")
        op(layout, "library.autosave")
        result_line(layout, "library")
        _draw_collections(layout, state)


def _draw_collections(layout, state):
    box = layout.box()
    box.label(text="集合", icon="FILE_FOLDER")
    box.template_list("MRELAY_UL_collection", "", state, "collections", state, "collection_index", rows=3)
    chosen = state.collections[state.collection_index] if state.collections else None
    cid = chosen.ident if chosen else ""
    selected = state.rows[state.index] if 0 <= state.index < len(state.rows) else None
    ident = selected.ident if selected else ""
    row = box.row(align=True)
    op(row, "library.collection_create")
    row = box.row(align=True)
    row.enabled = bool(cid) and bool(ident)
    op(row, "library.collection_add", ids=ident, collection=cid)
    op(row, "library.collection_add#remove", ids=ident, collection=cid)
    row = box.row(align=True)
    row.enabled = bool(cid)
    op(row, "library.collection_delete", collection=cid)
    if chosen is not None and chosen.kind == "theme":
        op(box, "library.theme_assemble", collection=cid)
    op(box, "library.theme_create")


def _first_load():
    context = bpy.context
    state = getattr(context.window_manager, "mrelay_library", None)
    if state is not None:
        refresh(state)


def _register_extras():
    _preview_collection()
    operators.after_run.append(_after_run)
    bpy.app.timers.register(_first_load, first_interval=0.1)


def _unregister_extras():
    if bpy.app.timers.is_registered(_first_load):
        bpy.app.timers.unregister(_first_load)
    if _after_run in operators.after_run:
        operators.after_run.remove(_after_run)
    while _previews:
        bpy.utils.previews.remove(_previews.pop())


classes = (
    MRELAY_PG_asset,
    MRELAY_PG_collection,
    MRELAY_PG_library,
    MRELAY_UL_asset,
    MRELAY_UL_collection,
)
# Drawn through ui.panels() with the other panels, after their parent project panel.
PANELS = (MRELAY_PT_library,)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.mrelay_library = bpy.props.PointerProperty(type=MRELAY_PG_library)
    _register_extras()


def unregister():
    _unregister_extras()
    del bpy.types.WindowManager.mrelay_library
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
