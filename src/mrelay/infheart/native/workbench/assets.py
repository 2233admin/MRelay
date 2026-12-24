# SPDX-License-Identifier: GPL-3.0-only
"""Asset bench for the viewport. Only commands and a deferred UI callback access files.

The history/library split and media filtering follow InfHeartOS's HistoryPanel.
MRelay's project ledger and delivery library are the authoritative data sources.
"""

from dataclasses import dataclass, field
from pathlib import Path

import bpy
import gpu
import numpy as np

from .. import IMPORTABLE, palette as p, project, refresh, relay
from ..delivery import packages


TYPES = {"all": "全部", "image": "图片", "video": "视频", "model": "模型", "audio": "音频"}
STATUS = {
    "done": "完成",
    "queued": "待执行",
    "running": "执行中",
    "remote": "处理中",
    "failed": "失败",
    "uncertain": "待核对",
    "submitting": "提交中",
}
MAX_CARDS = 24


@dataclass(frozen=True)
class Item:
    key: str
    title: str
    category: str
    status: str
    suffix: str
    path: Path | None
    generated: bool
    favorite: bool
    error: str


@dataclass
class Bench:
    scope: tuple = ()
    items: list = field(default_factory=list)
    filtered: list = field(default_factory=list)
    thumbs: dict = field(default_factory=dict)
    stamps: dict = field(default_factory=dict)
    tab: str = "records"
    category: str = "all"
    page: int = 0
    capacity: int = 9
    selected: str = ""
    notice: str = ""
    signature: tuple = ()

    def pages(self):
        return max(1, (len(self.filtered) + self.capacity - 1) // self.capacity)

    def cards(self):
        offset = self.page * self.capacity
        return self.filtered[offset : offset + self.capacity]

    def filter(self, *, keep_selection=False):
        self.filtered = [
            item
            for item in self.items
            if (item.generated if self.tab == "records" else item.status == "done")
            and (self.category == "all" or item.category == self.category)
        ]
        if keep_selection and self.selected:
            for index, item in enumerate(self.filtered):
                if item.key == self.selected:
                    self.page = index // self.capacity
                    break
        self.page = min(max(self.page, 0), self.pages() - 1)
        if not any(i.key == self.selected for i in self.cards()):
            self.selected = ""


_bench = Bench()
_revision = 0


def invalidate():
    """Called after a history rebuild. The next visible bench requests the update."""
    global _revision
    _revision += 1


def _schedule():
    # No contexts, areas or gizmos survive beyond the draw that requested the update.
    if not bpy.app.timers.is_registered(_deferred):
        bpy.app.timers.register(_deferred, first_interval=0.08)


def _deferred():
    ctx = bpy.context
    wm = ctx.window_manager
    if not wm or not hasattr(wm, "mrelay"):
        return None
    settings = wm.mrelay
    if _bench.scope != _scope(settings) or _bench.signature != _history_signature(settings):
        press(ctx, None, "asset:update")
    else:
        _prepare()
    for window in wm.windows:
        if window.screen:
            for area in window.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()
    return None


def clear():
    global _bench, _revision
    if bpy.app.timers.is_registered(_deferred):
        bpy.app.timers.unregister(_deferred)
    _revision = 0
    _bench.thumbs.clear()
    _bench = Bench()


def _scope(settings):
    # Keep the draw path independent of filesystem state and symlinks.
    return (settings.root, bpy.data.filepath if settings.root.startswith("//") else "")


def _history_signature(settings):
    # Adapted from src/studio/panels/history_panel.py: membership_revision gates
    # rebuilding the filtered list. Blender also exposes the count and first job.
    rows = settings.history
    return (_revision, len(rows), rows[0].key, rows[0].status) if rows else (_revision, 0)


def _category(suffix):
    if suffix in relay.IMAGES or suffix == ".exr":
        return "image"
    if suffix in {".mp4", ".mov", ".webm"}:
        return "video"
    if suffix == ".wav":
        return "audio"
    return "model"


def _item(root, job, metadata):
    path = None
    status = job["status"]
    reason = job.get("error") or ""
    name = job.get("name") or ""
    suffix = Path(job.get("result") or "").suffix.lower()
    if status == "done" and job.get("result"):
        try:
            candidate = packages.source(root, job)
            if candidate.is_file():
                path = candidate
            else:
                reason = "结果文件缺失"
        except (OSError, ValueError):
            reason = "结果路径不可用"
    prompt = job.get("prompt") or ""
    # Local render and image-edit jobs use kind=asset and carry the action label.
    generated = job["kind"] != "asset" or bool(prompt.strip())
    return Item(
        job["id"],
        prompt or name or job["id"],
        _category(suffix),
        status,
        suffix,
        path,
        generated,
        bool(metadata.get("favorite")),
        reason,
    )


def _read(ctx):
    global _bench
    settings = ctx.window_manager.mrelay
    scope = _scope(settings)
    first = _bench.scope != scope
    empty = first or not _bench.items
    if first:
        _bench = Bench(capacity=_bench.capacity)
    _bench.scope = scope
    # Record the attempted revision even on errors. A broken manifest should not
    # result in repeated disk reads until a change or an explicit retry.
    _bench.signature = _history_signature(settings)
    _bench.items.clear()
    _bench.filtered.clear()
    _bench.notice = ""
    if not settings.root.strip():
        return
    if settings.root.startswith("\\\\"):
        raise ValueError("请选择本机项目目录")
    root = project(settings)
    # relay.jobs() creates the project skeleton. An empty bench must not do so.
    if not (root / "jobs").is_dir():
        _bench.selected = ""
        return
    records = relay.jobs(root)
    library = packages.library(root)["assets"]
    _bench.items = [_item(root, j, library.get(j["id"], {})) for j in records]
    if empty and records and not any(item.generated for item in _bench.items):
        _bench.tab = "resources"


def _pixels(path):
    """Decode one frame to bounded display-space pixels; retain no Blender image ID."""
    if path.stat().st_size > 128 * 1024 * 1024:
        return None
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = image.size
        if min(w, h) < 1 or w * h > 64000000:
            return None
        scale = min(1, 192 / max(w, h))
        width, height = max(1, round(w * scale)), max(1, round(h * scale))
        if (width, height) != (w, h):
            image.scale(width, height)
        rgba = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(rgba)
        rgb = rgba.reshape(-1, 4)[:, :3]
        np.clip(rgb, 0, 1, out=rgb)
        rgb[:] = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)
        return width, height, rgba
    finally:
        bpy.data.images.remove(image)


def _prepare(*, retry=False):
    batch = [item for item in _bench.cards() if item.path and item.category in {"image", "video"}]
    keys = {item.key for item in batch}
    for key in list(_bench.thumbs):
        if key not in keys:
            del _bench.thumbs[key]
            _bench.stamps.pop(key, None)
    for item in batch:
        try:
            info = item.path.stat()
            stamp = (item.path, info.st_size, info.st_mtime_ns)
            if stamp == _bench.stamps.get(item.key) and (not retry or _bench.thumbs.get(item.key)):
                continue
            _bench.stamps[item.key] = stamp
            _bench.thumbs[item.key] = None
            if bpy.app.background:
                continue
            decoded = _pixels(item.path)
            if decoded is None:
                continue
            w, h, pixels = decoded
            data = gpu.types.Buffer("FLOAT", len(pixels), pixels)
            tex = gpu.types.GPUTexture((w, h), format="RGBA8", data=data)
            _bench.thumbs[item.key] = (w, h, tex)
        except (OSError, RuntimeError, TypeError, ValueError, BufferError):
            # Unsupported codecs and missing GPU contexts retain the real type label.
            _bench.thumbs[item.key] = None


def _select(ctx, item):
    settings = ctx.window_manager.mrelay
    root = project(settings)
    if not (root / "jobs").is_dir():
        raise ValueError("项目目录已改变，请刷新")
    if not any(row.key == item.key for row in settings.history):
        refresh(settings)
    index = next((i for i, row in enumerate(settings.history) if row.key == item.key), None)
    if index is None:
        raise ValueError("记录已变更，请刷新")
    settings.index = index
    _bench.selected = item.key


def _act(ctx, action):
    item = next((i for i in _bench.cards() if i.key == _bench.selected), None)
    if not item:
        raise ValueError("请先选择资产")
    _select(ctx, item)
    if action == "copy_id":
        ctx.window_manager.clipboard = item.key
        _bench.notice = "已复制任务 ID"
        return
    if not item.path:
        raise ValueError(item.error or "当前记录没有可用文件")
    root = project(ctx.window_manager.mrelay)
    job = relay.get(root, item.key)
    path = packages.source(root, job)
    if path != item.path or not path.is_file():
        raise ValueError("结果文件已改变，请刷新")
    if action == "locate":
        bpy.ops.wm.path_open(filepath=str(path.parent))
    elif action == "copy_path":
        ctx.window_manager.clipboard = path.as_posix()
        _bench.notice = "已复制文件路径"
    elif action in {"import", "separate"}:
        if item.suffix not in IMPORTABLE:
            raise ValueError("此类型请使用专用导入工具")
        if "FINISHED" in bpy.ops.mrelay.action(action=action):
            _bench.notice = "已导入 · " + item.title
    elif action == "board":
        if item.category not in {"image", "video"}:
            raise ValueError("请选择图片或视频")
        ctx.scene.mr_native_board.file = str(path)
        if "FINISHED" in bpy.ops.mrelay.board(action="new"):
            _bench.notice = "已新建画板"
    else:
        raise ValueError("未知资产操作")


def press(ctx, state, key):
    """Handle a click or one initial refresh. No area, region or gizmo required."""
    if not key.startswith("asset:"):
        return False
    action, _, value = key[6:].partition(":")
    try:
        _bench.notice = ""
        reload = action in {"refresh", "update"} or _bench.scope != _scope(ctx.window_manager.mrelay)
        if reload:
            _read(ctx)
        if action in {"refresh", "update"}:
            pass
        elif action == "tab" and value in {"records", "resources"}:
            _bench.tab = value
            _bench.page = 0
        elif action == "type" and value in TYPES:
            _bench.category = value
            _bench.page = 0
        elif action == "next":
            _bench.page += 1
        elif action == "prev":
            _bench.page -= 1
        elif action == "select":
            item = next((i for i in _bench.cards() if i.key == value), None)
            if item:
                _select(ctx, item)
        elif action == "more":
            if (project(ctx.window_manager.mrelay) / "jobs").is_dir():
                packages.refresh(ctx)
            if not bpy.app.background:
                bpy.ops.wm.call_panel("INVOKE_DEFAULT", name="MR_PT_packages", keep_open=True)
        else:
            _act(ctx, action)
        _bench.filter(keep_selection=action in {"refresh", "update"})
        if reload or action in {"next", "prev", "tab", "type"}:
            _prepare(retry=action == "refresh")
    except (
        ValueError,
        TypeError,
        OSError,
        RuntimeError,
        KeyError,
        ReferenceError,
        AttributeError,
    ) as exc:
        _bench.notice = str(exc).splitlines()[0][:120] if str(exc) else "操作失败，请刷新"
    if ctx.area:
        ctx.area.tag_redraw()
    return True


def draw(ctx, state, x, y, width, height, box, text, btn, texture):
    """Paint only cached data. Coordinates are logical pixels measured from the top."""
    settings = ctx.window_manager.mrelay
    cache = _bench
    loaded = cache.scope == _scope(settings)
    updating = not loaded or cache.signature != _history_signature(settings)
    if updating:
        _schedule()
    inner = width - 24
    left = x + 12
    gap = 6
    tile = (inner - 2 * gap) / 3
    grid_top = y + 125
    row_height = min(tile + 19, max(82, (height - 246) / 3))
    rows = max(1, min(MAX_CARDS // 3, int((height - 238) / row_height)))
    if cache.capacity != rows * 3:
        old = cache.page * cache.capacity
        cache.capacity = rows * 3
        cache.page = old // cache.capacity
        cache.filter(keep_selection=True)
        if loaded and any(item.path and item.category in {"image", "video"}
                          and item.key not in cache.thumbs for item in cache.cards()):
            _schedule()
    items = cache.cards() if loaded else []
    selected = next((item for item in items if item.key == cache.selected), None)
    box(x, y, width, height, p.BG, 6)
    box(x, y, width, 42, p.SURFACE, 6)
    text(left, y + 26, "资产建造台", 16, p.TEXT, inner - 126)
    btn(x + width - 120, y + 7, 50, "刷新", "asset:refresh", d=28)
    btn(x + width - 65, y + 7, 53, "更多", "asset:more", d=28)
    half = (inner - gap) / 2
    for i, (tab, title) in enumerate((("records", "生成记录"), ("resources", "资源"))):
        btn(left + i * (half + gap), y + 50, half, title, "asset:tab:" + tab, on=tab == cache.tab, d=31)
    segment = inner / len(TYPES)
    for i, (cat, title) in enumerate(TYPES.items()):
        a = left + i * segment
        key = "asset:type:" + cat
        hot = getattr(state, "hover", "") == key
        box(a, y + 86, segment, 29, p.HOVER if hot else p.BG, key=key)
        text(
            a + segment / 2,
            y + 105,
            title,
            13,
            p.TEXT if cat == cache.category else p.MUTED,
            segment - 4,
            True,
        )
        if cat == cache.category:
            box(a + 6, y + 113, segment - 12, 2, p.ACCENT)
    box(left, y + 115, inner, 1, p.LINE)
    bottom = y + height
    if not items:
        center = x + width / 2
        mid = (grid_top + bottom - 118) / 2
        title = (
            ("暂无生成记录" if cache.tab == "records" else "暂无资源")
            if cache.category == "all"
            else "未找到此类资产"
        )
        text(center, mid, "正在读取资产" if updating else title, 15, p.TEXT, inner, True)
        note = "生成结果会显示在这里" if cache.tab == "records" else "从项目目录载入已完成的资源"
        if not updating:
            text(center, mid + 24, note, 13, p.MUTED, inner, True)
    for n, item in enumerate(items):
        a = left + (n % 3) * (tile + gap)
        b = grid_top + (n // 3) * row_height
        key = "asset:select:" + item.key
        active = item == selected
        color = p.ACCENT if active else p.LINE if getattr(state, "hover", "") == key else p.SURFACE
        box(a, b, tile, row_height - gap, color, r=4, key=key)
        box(a + 1, b + 1, tile - 2, row_height - gap - 2, p.RAISED if active else p.SURFACE, r=3)
        top_height = row_height - gap - 26
        thumb = cache.thumbs.get(item.key)
        if thumb:
            tw, th, tex = thumb
            scale = min((tile - 4) / tw, (top_height - 2) / th)
            texture(
                a + (tile - tw * scale) / 2,
                b + 1 + (top_height - th * scale) / 2,
                tw * scale,
                th * scale,
                tex,
            )
        else:
            status = STATUS.get(item.status, item.status)
            kind = TYPES[item.category] if item.path else "缺失" if item.status == "done" else status
            text(a + tile / 2, b + top_height * 0.5, kind, 13, p.TEXT, tile - 6, True)
            text(
                a + tile / 2,
                b + top_height * 0.5 + 16,
                item.suffix[1:].upper() or TYPES[item.category],
                11,
                p.MUTED,
                tile - 6,
                True,
            )
        text(a + 6, b + row_height - gap - 8, item.title, 12, p.TEXT, tile - 12)
        if item.favorite:
            box(a + 4, b + 4, 7, 7, p.ACCENT)
    box(left, bottom - 110, inner, 1, p.LINE)
    pages = cache.pages() if loaded else 1
    page = cache.page if loaded else 0
    count = len(cache.filtered) if loaded else 0
    btn(left, bottom - 103, 63, "上一页", "asset:prev", d=26)
    btn(left + inner - 63, bottom - 103, 63, "下一页", "asset:next", d=26)
    text(
        x + width / 2,
        bottom - 85,
        f"{page + 1} / {pages}   ·   {count} 项",
        12,
        p.MUTED,
        inner - 130,
        True,
    )
    note = (cache.notice if loaded else "") or (
        "正在更新资产" if loaded and updating else ""
    )
    if selected:
        note = note or selected.error or selected.title
        actions = []
        if selected.path and selected.suffix in IMPORTABLE:
            actions.extend([("导入场景", "import"), ("新场景", "separate")])
        if selected.path and selected.category in {"image", "video"}:
            actions.append(("画板", "board"))
        if selected.path:
            actions.append(("复制路径", "copy_path"))
            if len(actions) < 4:
                actions.append(("定位", "locate"))
        else:
            actions.append(("复制任务 ID", "copy_id"))
        size = (inner - gap * (len(actions) - 1)) / len(actions)
        for i, (label, action) in enumerate(actions):
            btn(
                left + i * (size + gap),
                bottom - 42,
                size,
                label,
                "asset:" + action,
                strong=i == 0,
                d=30,
            )
    else:
        btn(left, bottom - 42, inner, "浏览、筛选与批量交付", "asset:more", d=30)
    if note:
        text(left, bottom - 54, note, 12, p.MUTED, inner)
