# SPDX-License-Identifier: GPL-3.0-only
"""Optional, read-only sidebar review. Never start a service call on panel draw."""

from dataclasses import dataclass, field
from hashlib import blake2b
from itertools import islice
from queue import Empty, SimpleQueue
from threading import Event, Thread
from time import monotonic
from uuid import uuid4

import bpy
import numpy as np

from . import vision

_NAMES = {"hair": "头发", "skirt": "裙摆", "other": "其他"}
_SIZE = 5
_snapshot = None
_pending = None


@dataclass
class _Snapshot:
    identity: tuple
    digest: bytes
    report: dict
    labels: dict
    route: tuple
    token: str = field(default_factory=lambda: uuid4().hex)
    message: str = ""
    lines: list = field(default_factory=list)
    page: int = 0
    closed: bool = False


@dataclass
class _Pending:
    job: object
    cancel: Event = field(default_factory=Event)
    results: SimpleQueue = field(default_factory=SimpleQueue)
    started: float = field(default_factory=monotonic)


def _identity(root):
    return bpy.context.scene.session_uid, root.session_uid


def _digest(arm, meshes, rec):
    # Compare every vertex influence, including edits leaving group counts intact.
    stamp = blake2b(digest_size=16)

    def feed(value):
        stamp.update(repr(value).encode("utf8"))

    feed((arm.session_uid, arm.data.session_uid, rec.labels, sorted(rec.blocked)))
    for b in arm.data.bones:
        feed((b.name, b.parent.name if b.parent else None, b.use_deform, b.head_local[:], b.tail_local[:]))
    for obj in meshes:
        feed((obj.session_uid, obj.data.session_uid, [g.name for g in obj.vertex_groups]))
        points, edges = vision._mesh_data(obj, arm)
        stamp.update(points.tobytes())
        stamp.update(edges.tobytes())
        influences = ((v.index, g.group, g.weight) for v in obj.data.vertices for g in v.groups)
        while batch := list(islice(influences, 16384)):
            stamp.update(np.asarray(batch, dtype=np.float64).tobytes())
    return stamp.digest()


def _route_info():
    try:
        return vision.route_info()
    except Exception:
        return ()


def _active():
    from . import assistant

    if bpy.context.mode == "EDIT_ARMATURE" or bpy.context.mode == "EDIT_MESH":
        raise ValueError("请退出编辑模式后检查")
    return assistant.resolve()


def _local():
    global _snapshot
    from . import assistant

    root = _active()
    arm, meshes, rec = assistant.scan(root)
    report = vision.diagnose(arm, meshes, rec.labels, recognition=rec)
    snap = _Snapshot(
        _identity(root),
        _digest(arm, meshes, rec),
        report,
        rec.labels.copy(),
        _route_info() if report["regions"] else (),
    )
    for r in report["regions"]:
        if r["uncertain"]:
            snap.lines.append("待核对 · " + r["bones"][0])
    if snap.lines:
        snap.message = f"本机有 {len(snap.lines)} 处分区待核对"
    elif not report["regions"]:
        snap.message = "没有可复核的加权分区"
    else:
        snap.message = "本机未发现分区冲突"
    _snapshot = snap
    if _before_load not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(_before_load)


def _scan_unchanged():
    from . import assistant

    root = _active()
    if _identity(root) != _snapshot.identity:
        raise ValueError("角色已切换")
    arm, meshes, rec = assistant.scan(root)
    if _digest(arm, meshes, rec) != _snapshot.digest:
        raise ValueError("模型已变化")
    return arm, meshes, rec


def _work(pending):
    # Only frozen service options, PNG bytes, region names and plain Python data.
    try:
        result = pending.job.run(pending.cancel, with_confidence=True)
    except Exception:
        result = None
    pending.results.put(result)


def _redraw():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _stop(message):
    global _pending
    if _pending is not None:
        _pending.cancel.set()
        _pending = None
    if _snapshot is not None:
        _snapshot.message = message
        _snapshot.route = ()
        _snapshot.closed = True
        _snapshot.page = 0
        _snapshot.lines.clear()
    _redraw()


def _finish(result):
    snap = _snapshot
    _scan_unchanged()
    if not _pending.job.current() or snap.route != _route_info():
        raise ValueError("视觉服务已切换")
    _stop("未返回可信度达标的分区建议")
    if result is None:
        snap.message = "复核失败，已保留本机分析"
    elif result:
        checked = 0
        for row in snap.report["regions"]:
            changed = [n for n in row["bones"] if n in result and result[n][0] != snap.labels[n]]
            if any(n in result for n in row["bones"]):
                checked += 1
            if changed:
                kind, score = result[changed[0]]
                snap.lines.append(
                    f"{score:.0%} · {_NAMES[kind]} · {changed[0]}"
                    + (f" 等 {len(changed)} 根" if len(changed) > 1 else "")
                )
        snap.message = f"AI 复核 {checked} 区 · {len(snap.lines)} 处建议"


def _poll():
    if _pending is None:
        return None
    try:
        if _identity(_active()) != _snapshot.identity:
            raise ValueError("角色已切换")
        if monotonic() - _pending.started > 100:
            _stop("请求超时，已保留本机分析")
            return None
        try:
            result = _pending.results.get_nowait()
        except Empty:
            return 0.25
        _finish(result)
    except Exception:
        _stop("角色或服务已变化，请重新分析")
    return None


def _start(token):
    global _pending
    snap = _snapshot
    if not bpy.app.online_access or _pending or not snap or token != snap.token or not snap.route:
        return False
    try:
        arm, meshes, rec = _scan_unchanged()
        if snap.route != _route_info():
            raise ValueError("服务已变化")
        job = vision.prepare(arm, meshes, rec.labels, recognition=rec)
        if not job.current() or snap.route != _route_info():
            raise ValueError("服务已变化")
        _pending = _Pending(job)
        snap.message = "正在请求 AI 建议…"
        if not bpy.app.timers.is_registered(_poll):
            bpy.app.timers.register(_poll, first_interval=0.25)
        Thread(target=_work, args=(_pending,), name="MRelay-MMD-review", daemon=True).start()
        return True
    except Exception:
        _stop("角色或服务不可用，请重新分析")
        return False


class MRELAY_OT_mmd_review(bpy.types.Operator):
    bl_idname = "mrelay.mmd_review"
    bl_label = "本机分区分析"
    bl_description = "检查静止姿态的头发与裙摆，仅在本机分析，不更改模型"
    bl_options = {"INTERNAL"}

    action: bpy.props.EnumProperty(
        items=[
            ("LOCAL", "本机分析", ""),
            ("STOP", "取消", ""),
            ("NEXT", "下一页", ""),
            ("PREV", "上一页", ""),
        ],
        options={"SKIP_SAVE"},
    )

    def execute(self, context):
        if self.action == "STOP":
            _stop("已取消，已发送的请求可能计费")
        elif self.action == "LOCAL" and _pending is None:
            try:
                _local()
            except Exception:
                self.report({"WARNING"}, "请在物体模式选中可用的 MMD 角色和网格")
                return {"CANCELLED"}
        elif _snapshot and self.action in ("NEXT", "PREV"):
            count = max(1, (len(_snapshot.lines) + _SIZE - 1) // _SIZE)
            _snapshot.page = (_snapshot.page + (1 if self.action == "NEXT" else -1)) % count
        return {"FINISHED"}


class MRELAY_OT_mmd_request_review(bpy.types.Operator):
    bl_idname = "mrelay.mmd_request_review"
    bl_label = "发送匿名分区图并请求 AI 建议"
    bl_description = "向所选视觉服务发送匿名骨骼与网格示意图，可能计费。只显示建议，不修改模型"
    bl_options = {"INTERNAL"}
    token: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context, event):
        if (
            bpy.app.background
            or not context.area
            or context.area.type != "VIEW_3D"
            or event.type not in {"LEFTMOUSE", "RET", "NUMPAD_ENTER", "SPACE", "PEN"}
        ):
            return {"CANCELLED"}
        return {"FINISHED"} if _start(self.token) else {"CANCELLED"}


def panel(layout, root):
    box = layout.box()
    box.label(text="头发与裙摆 · 只读复核", icon="VIEWZOOM")
    if _pending:
        box.label(text="正在请求 AI 建议…")
        box.operator("mrelay.mmd_review", text="取消复核", icon="CANCEL").action = "STOP"
        return
    box.operator("mrelay.mmd_review", text="本机分析 · 不外发").action = "LOCAL"
    snap = _snapshot
    if not snap or _identity(root) != snap.identity:
        return
    rows = snap.report["regions"]
    zooms = sum(r["needs_zoom"] for r in rows)
    box.label(text=f"{snap.report['backend']} · {len(rows)} 区 · {zooms} 处需放大")
    box.label(text=snap.message)
    first = snap.page * _SIZE
    for text in snap.lines[first : first + _SIZE]:
        box.label(text=text)
    if len(snap.lines) > _SIZE:
        row = box.row(align=True)
        for action, text in [("PREV", "上一页"), ("NEXT", "下一页")]:
            row.operator("mrelay.mmd_review", text=text).action = action
    if rows:
        box.label(text="AI 自评 ≥ 93% 才显示，仅供参考")
        if not bpy.app.online_access:
            box.label(text="Blender 离线模式 · 仅本机")
        elif snap.route:
            box.label(text="视觉模型 · " + snap.route[0])
            box.label(text="将外发匿名分区图，可能计费", icon="INFO")
            row = box.row()
            row.operator_context = "INVOKE_DEFAULT"
            row.operator("mrelay.mmd_request_review", text="发送匿名图并获取建议").token = snap.token
        elif not snap.closed:
            box.label(text="仅本机 · 请配置 MRelay 视觉模型")


def _before_load(*_):
    global _snapshot, _pending
    if _pending:
        _pending.cancel.set()
    _pending = _snapshot = None
    if bpy.app.timers.is_registered(_poll):
        bpy.app.timers.unregister(_poll)


def cleanup():
    _before_load()
    if _before_load in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_before_load)


classes = (MRELAY_OT_mmd_review, MRELAY_OT_mmd_request_review)
