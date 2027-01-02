# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Opens and closes the live playback page; what the page asks for is done on Blender's main thread."""

from __future__ import annotations

import bpy

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result
from . import live, moments, moments_ops
from .ops import _folder

_service = None
_url = ""
_by = "human"  # who holds the key of the page: once an agent has been given the address, no longer a person alone


def _opening(op, actor, values):
    if op.id == "asset.watch" and actor == "human" != _by:
        stop()  # a new key, that only the person has


def _opened(op, actor, values, result):
    global _by
    if op.id == "asset.watch" and actor != "human" and result.ok:
        _by = actor


def _back(name, home, number, parts):
    """Called by the page, so not on the main thread."""
    from ..agent import mcp_ops  # its queue is the one that a Blender without a window works off, too

    def run():
        if _folder(name) != home:
            return False, "Blender 里换了项目，重新打开回放页"
        done = REGISTRY.invoke(
            "asset.back",
            {"name": name, "number": number, "parts": parts},
            bpy.context,
            actor=_by,
            log_path=prefs.log_dir() / "runs.jsonl",
            project_root=prefs.project_root(),
            tier=prefs.permission_tier(),
        )
        if done.outputs.get("pending"):
            return (
                False,
                "这一页是 AI 打开的，它还没有退回的权限。从 Blender 侧栏的“建模回放”打开，就能自己退",
            )
        if done.ok:
            bpy.ops.ed.undo_push(message="回到时间轴上的一步")
        return done.ok, done.message

    return mcp_ops.on_main(run)


def stop():
    global _service, _url, _by
    _by = "human"
    service, _service, _url = _service, None, ""
    if service is not None:
        service.stop()


@bpy.app.handlers.persistent
def _on_load(*_):
    stop()  # another file, another figure


def _watch(ctx, v):
    global _service, _url
    home = _folder(v["name"])
    if not (home / "walk.json").is_file():
        raise ValueError("先用 asset.cover 把整个人罩出来")
    if not (_service and _service.running and _service.gateway.home == home):
        stop()
        moments_ops.drawing(home)
        page = live.Playback(home, v["name"], moments_ops.PANE, lambda n, p: _back(v["name"], home, n, p))
        _service, _url = live.serve(page)
        if _on_load not in bpy.app.handlers.load_pre:
            bpy.app.handlers.load_pre.append(_on_load)
    if v["browser"]:
        bpy.ops.wm.url_open(url=_url)
    count = len(moments.read(home))
    return Result(True, f"回放页开着，现有 {count} 步，新的一步会自己出现", {"url": _url, "moments": count})


def _unwatch(ctx, v):
    was = _service is not None
    stop()
    return Result(True, "回放页关了" if was else "回放页本来就没开")


def unregister():
    stop()
    if _on_load in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_on_load)


REGISTRY.add_before(_opening)
REGISTRY.add_observer(_opened)
for operation in (
    Operation(
        id="asset.watch",
        label="打开回放页",
        description="Serves the playback of a figure as a live page on this computer only and gives its address, to be opened "
        "in the pane beside the chat. New moments appear by themselves; a person can go back from there. It stays open until "
        "asset.unwatch or until another file is loaded.",
        params=(
            Param("name", "str", "资产名", required=True),
            Param("browser", "bool", "同时在浏览器里打开", default=False),
        ),
        run=_watch,
        undo=False,
        effect="writes_files",
    ),
    Operation(
        id="asset.unwatch",
        label="关掉回放页",
        description="Stops serving the live playback page.",
        run=_unwatch,
        undo=False,
        effect="readonly",
    ),
):
    REGISTRY.add(operation)
