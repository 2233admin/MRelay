# SPDX-License-Identifier: GPL-3.0-only
"""Viewport workbench. The host owns redraws, input and the scene."""

import json

import bpy
import gpu

from .. import automation, crew, palette as p
from ..production.display_scale import resolve_display_scale
from . import assets, canvas, layout, menus, skill_menu, transcript
from .composer_layout import composer_layout

_LEFT = (
    ("plan", "规划", "tab:PLAN"),
    ("chat", "对话", "tab:CHAT"),
    ("skills", "技能", "tab:SKILLS"),
    ("timer", "定时", "tab:TIMER"),
    ("image", "生成", "panel:4"),
    ("model", "建模", "panel:0"),
    ("camera", "镜头", "panel:1"),
    ("layers", "USD", "panel:6"),
)
_RIGHT = (
    ("model", "图生", "panel:2"),
    ("align", "对齐", "panel:9"),
    ("grid", "散布", "panel:10"),
    ("image", "画板", "panel:3"),
    ("stage", "贴图", "panel:12"),
    ("layers", "分层", "panel:5"),
    ("tools", "交付", "panel:11"),
)


def _rail(c, x, y, items, step, section=None):
    h = step - 2
    for glyph, label, key in items:
        active = section and key == "tab:" + section
        hot = c.state.hover == key
        c.box(x, y, 46, h, p.HOVER if hot or active else p.SURFACE, 4, key)
        if active:
            c.box(x, y + 5, 2, h - 10, p.ACCENT)
        color = p.TEXT if active or hot else p.MUTED
        c.symbol(x + 14, y + h / 2 - 17, glyph, color)
        c.text(x + 23, y + h / 2 + 16, label, 12, color, 43, True)
        y += step


def _timer(wm, c, x, y, width, height):
    from ..scheduling import when

    c.text(x + 8, y + 22, "定时规划", 16)
    c.btn(x + width - 126, y, 126, "管理定时任务", "timer", strong=True)
    try:
        jobs = json.loads(wm.mr_schedule.snapshot or "[]")
    except ValueError:
        c.text(x + 8, y + 74, "任务列表读取失败", 14, p.MUTED)
        return
    if not jobs:
        c.text(x + width / 2, y + height / 2, "暂无定时任务", 15, p.MUTED, width, True)
    for i, job in enumerate(jobs[: int((height - 86) // 56)]):
        top = y + 46 + i * 56
        c.box(x, top, width, 1, p.LINE)
        c.text(x + 8, top + 22, job["brief"], 15, p.TEXT, width - 16)
        c.text(x + 8, top + 43, when(job["due"]) if job["enabled"] else "已暂停或结束", 13, p.MUTED)
    c.text(x + 8, y + height - 15, "到时生成计划，审批后执行", 13, p.MUTED)


def _status(wm, *, brief=False):
    st = wm.mr_studio
    job = automation.active
    if job:
        label = "等待修订" if job["awaiting"] else "已暂停" if job["paused"] else "制作中"
        return label if brief else f"{label}    {automation.stage.progress_text(job)}"
    if st.busy:
        return st.status or "规划中"
    if st.proposal:
        return "等待审批"
    if wm.mr_chat.busy:
        return "正在回复"
    if wm.mr_run.status.startswith('制作完成'):
        return '制作完成'
    return "就绪"


def _composer(ctx, c, x, y, width):
    wm = ctx.window_manager
    st, chat, run = wm.mr_studio, wm.mr_chat, wm.mr_run
    plan = st.section == "PLAN"
    revision = plan and bool(st.proposal or automation.active or st.busy)
    ly = composer_layout(width, 30, 218, 99, 90, padding=0, gap=5, side_buttons=2)
    current = skill_menu.draft_skill(chat.question) if not plan else None
    loaded = st.skill if plan else current[0] if current else ""
    c.box(x, y - 40, width, 1, p.LINE)
    if loaded:
        title = next((i.name for i in wm.mrelay_skills.catalog if i.key == loaded), loaded)
        c.text(x + 6, y - 15, title, 13, p.TEXT, width - 156)
        c.btn(x + width - 147, y - 33, 23, "×", "unpick", d=23)
    else:
        c.text(x + 6, y - 15, "Agent" if not st.team else "Agent    /    小队协作", 13, p.MUTED, 181)
    c.text(x + width - 59, y - 15, _status(wm, brief=True), 13, p.TEXT, 116, True)
    if plan:
        rate = "逐步" if st.speed == "STEP" else st.speed + "×"
        label = "执行" + ("  ·  组队" if st.team else "  ·  单人")
        label += ("  ·  演示 " + rate) if st.demo else ""
        c.btn(
            x,
            y,
            width - ly.permission_width - ly.gap,
            label + "   ▾",
            "modes",
            wm.mrelay_menu == "MODES",
        )
        c.btn(x + width - ly.permission_width, y, ly.permission_width, "审批设置", "details")
        draft = run.change if revision else st.brief
        prompt = "补充或修改计划" if revision else "描述你的目标"
        action = "加入队列" if st.busy else "提交修改" if revision else "生成计划"
    else:
        c.btn(x, y, 135, "附场景摘要", "scene", chat.scene_info)
        c.btn(x + width - 102, y, 102, "新对话", "new")
        draft, prompt, action = chat.question, "输入消息", "发送"
    c.box(x, y + 36, width, 78, p.LINE if c.state.hover == "input" else p.RAISED, 5, "input")
    c.box(x + 1, y + 37, width - 2, 76, p.SURFACE, 4)
    if draft:
        c.lines(x + 11, y + 58, draft, 3, width - 24)
    else:
        c.text(x + 11, y + 61, prompt, 15, p.MUTED)
    c.btn(x, y + 120, 30, "+", "toolbox")
    c.btn(x + 35, y + 120, 63, "/  技能", "tab:SKILLS" if revision else "picker", bool(loaded))
    c.btn(
        x + 103,
        y + 120,
        width - ly.send_width - 108,
        "发给   " + crew.NAMES.get(st.recipient, "全部") + "   ▾",
        "recipient",
    )
    c.btn(x + width - ly.send_width, y + 120, ly.send_width, action, "send", strong=True)


def _left(ctx, c):
    f, state = c.frame, c.state
    wm = ctx.window_manager
    st = wm.mr_studio
    w, h = f.panel, f.height
    if not w:
        return
    c.box(0, 0, w, 45 if state.small else h, p.BG, 6, "noop")
    c.box(0, 0, w, 45, p.SURFACE, 6, "drag")
    c.box(12, 9, 28, 27, p.TEXT, 3)
    c.text(26, 29, "M", 19, p.BG, 26, True)
    c.text(62, 29, "MRelay", 17)
    c.btn(w - 36, 8, 28, "×", "close", d=28)
    c.btn(w - 68, 8, 28, "+" if state.small else "−", "min", d=28)
    if state.small:
        return
    c.text(135, 29, "0.1", 13, p.MUTED)
    c.btn(w - 133, 8, 60, f"{st.panel_zoom}%", "zoom", d=28)
    c.box(0, 38, 54, h - 38, p.SURFACE, 6)
    c.box(53, 45, 1, h - 45, p.LINE)
    step = min(56, (h - 64) / (len(_LEFT) + 2))
    _rail(c, 4, 53, _LEFT, step, st.section)
    _rail(
        c, 4, h - step * 2 - 5, (("tools", "工具", "toolbox"), ("settings", "设置", "panel:19")), step
    )
    x, width = 64, w - 74
    title = {"PLAN": "任务规划", "CHAT": "对话", "SKILLS": "技能", "TIMER": "定时任务"}[st.section]
    c.text(x + 6, 73, title, 16, p.TEXT, width - 210)
    if st.section in ("PLAN", "CHAT"):
        c.btn(x + width - 196, 52, 62, "历史", "history", d=28)
    c.btn(x + width - 128, 52, 61, "团队", "library", d=28)
    c.btn(x + width - 62, 52, 62, "详情", "details", d=28)
    c.box(x, 85, width, 1, p.LINE)
    if st.section == "SKILLS":
        menus.draw_skills(ctx, state, c, x, 92, width, h - 102)
    elif st.section == "TIMER":
        _timer(wm, c, x, 95, width, h - 105)
    else:
        transcript.draw(
            ctx,
            state,
            x,
            92,
            width,
            h - 294,
            c.box,
            c.text,
            c.btn,
            c.lines,
            role_rail=_has_role_rail(st, c),
        )
        _composer(ctx, c, x, h - 162, width)
        if wm.mrelay_menu:
            menus.draw_popover(ctx, state, c, x, h - 162, width)


def _has_role_rail(st, c):
    f = c.frame
    return st.team and not c.state.small and bool(f.panel) and f.scene_right - f.scene_left >= 435


def _header(ctx, c):
    f = c.frame
    st = ctx.window_manager.mr_studio
    slots = layout.top_slots(f)
    if slots["spaces"]:
        x, _, w, _ = slots["spaces"]
        c.box(x, 0, w, 45, p.SURFACE, 5, "panel:14")
        c.symbol(x + 14, 13, "layers", p.TEXT)
        c.text(x + 44, 28, ctx.scene.name, 15, p.TEXT, w - 54)
    if slots["activity"]:
        x, _, w, _ = slots["activity"]
        job = automation.active
        label = _status(ctx.window_manager)
        if not job and w > 208:
            label += f"     /     第 {ctx.scene.frame_current} 帧"
        c.box(x, 0, w, 45, p.SURFACE, 5, "details")
        c.text(x + w / 2, 28, label, 14, p.TEXT, w - 10, True)
        if job and job["steps"]:
            c.box(x, 42, w, 3, p.LINE)
            c.box(x, 42, w * (job["stage"].progress(job) if job.get("stage") else job["index"] / len(job["steps"])), 3, p.ACCENT)
    if slots["controls"]:
        x, _, w, _ = slots["controls"]
        if slots["overflow"]:
            c.btn(x, 0, w, "资产" if f.panel else "规划", "bench", d=45)
        else:
            entries = (
                ("工作台", "min", f.panel and not c.state.small),
                ("场景", "panel:14", False),
                ("建造台", "bench", f.assets),
            )
            cell = (w - 4) / 3
            for i, (label, key, on) in enumerate(entries):
                if cell < 55:
                    label = ("工作", "场景", "资产")[i]
                c.btn(x + i * (cell + 2), 0, cell, label, key, on, d=45)
    if _has_role_rail(st, c):
        # Leave the entire top lane to the active demonstration and its own role controls.
        if automation.active and st.demo:
            return
        for i, (key, name) in enumerate((k, n) for k, n in crew.NAMES.items() if k != "all"):
            x, y = f.scene_left + 4, 63 + 41 * i
            c.btn(x, y, 52, name, "role:" + key, st.recipient == key, d=36)


def _right(ctx, c):
    f = c.frame
    if not f.assets:
        return
    x = f.width - f.assets
    c.hit(x, 57, f.assets, f.height - 57, "noop")
    assets.draw(ctx, c.state, x, 57, f.assets, f.height - 57, c.box, c.text, c.btn, c.texture)
    if x - f.scene_right >= 55:
        _rail(c, x - 51, 57, _RIGHT, 53)


def draw(state):
    ctx = bpy.context
    if ctx.area != state.area or ctx.region != state.region:
        return
    state.hits = []
    state.bounds = None
    st = ctx.window_manager.mr_studio
    scale = min(1.8, max(0.7, resolve_display_scale(ctx.preferences, None) * 2 * st.panel_zoom / 100))

    def side(kind):
        return max((r.width for r in ctx.area.regions if r.type == kind), default=0)

    # Native navigation gizmos are painted after our gizmo group.
    navigation = 82 * ctx.preferences.system.ui_scale if ctx.space_data.show_gizmo_navigate else 0
    right = ctx.region.width - side("UI") - navigation
    f = layout.resolve(
        side("TOOLS"),
        right,
        ctx.region.height,
        scale,
        small=state.small,
        show_assets=state.show_assets,
        drawer=state.drawer,
        drag=state.pos[0] if state.pos else None,
    )
    if f is None:
        return
    state.compact = f.compact
    state.origin = (f.left, f.top - f.height * f.scale)
    state.bounds = (
        f.left + f.scene_left * f.scale,
        8,
        f.left + f.scene_right * f.scale,
        f.top - 57 * f.scale,
    )
    c = canvas.Canvas(state, f)
    old = gpu.state.blend_get()
    gpu.state.blend_set("ALPHA")
    try:
        _left(ctx, c)
        _header(ctx, c)
        _right(ctx, c)
    finally:
        gpu.state.blend_set(old)
