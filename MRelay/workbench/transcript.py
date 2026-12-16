# SPDX-License-Identifier: GPL-3.0-only
"""The workbench reads Blender's current turn. Only explicit navigation loads another turn."""

from functools import lru_cache
import json
import unicodedata

import bpy

from .. import automation, palette as p
from ..production import crew, shots


@lru_cache(maxsize=2)
def _plan(raw):
    return json.loads(raw)


@lru_cache(maxsize=16)
def _wrap(value, width):
    # Conservative glyph widths avoid measuring an entire conversation with BLF on redraw.
    out = []
    for part in value.expandtabs(4).splitlines():
        start = used = 0
        for i, char in enumerate(part):
            size = (
                14
                if unicodedata.east_asian_width(char) in ("W", "F")
                else (12 if char in "WM@%#&QO" else 9)
            )
            if used + size > width and char not in "，。！？：、；）】》」”’":
                out.append(part[start:i])
                start, used = i, 0
            used += size
        out.append(part[start:])
    return tuple(out)


def _question(value):
    head, sep, body = value.partition("\n")
    if sep and head.startswith("请以") and "角色单独回答" in head:
        role = head[2 : head.index("角色单独回答")]
        if role in crew.NAMES.values():
            return role, body
    return "Agent", value


def _chat(chat, add):
    actions = [("对话与引用", "details")]
    if chat.busy:
        actions.append(("取消", "cancel"))
    elif chat.reply:
        actions.append(("转到规划", "brief"))
    waiting = list(chat.waiting)[int(bool(chat.active_entry)) :]
    if waiting:
        if not chat.busy:
            actions.append(("继续队列", "log:resume"))
        if not chat.question and not chat.reference:
            actions.append(("撤回末条", "log:withdraw"))
    if chat.pending:
        role, question = _question(chat.pending)
        add("title", role + "  ·  " + (chat.status or "等待回复"))
        add("user", question)
    elif chat.status:
        add("muted", chat.status)
    if waiting:
        add("title", f"排队中    {len(waiting)} 条")
        for i, item in enumerate(waiting, 1):
            add("muted", f"{i}   {item.name}")
    if chat.prompt or chat.reply:
        role, question = _question(chat.prompt)
        add("title", f"你    /    第 {chat.index + 1} 轮" if chat.total else "你")
        add("user", question)
        if chat.attachment:
            add("muted", "附有引用或场景信息")
        if chat.reply:
            add("title", role)
            add("body", chat.reply)
    return actions


def _proposal(raw, run, job, add):
    plan = automation.effective(_plan(raw))
    model = plan["model"]
    camera = plan["camera"]
    subject = {"selection": "沿用选区", "create": f"新建 {len(model.get('parts', []))} 个部件"}.get(
        model["source"], "需要修改目标"
    )
    done = job["steps"][: job["index"]] if job else []
    steps = automation.schedule(
        plan,
        job.get("usd", run.usd) if job else run.usd,
        job.get("preview", run.preview) if job else run.preview,
        done,
    )
    add(
        "title",
        "需要修改目标" if model["source"] == "unsupported" else "修订待审批" if job else "计划待审批",
    )
    add("body", "主体    " + subject)
    for row in plan.get("object_work",[]):
        add("title",row["agent_name"]+"    /    "+"、".join(automation.handoff.LABELS[t] for t in row["tools"]))
        add("body","、".join(row["objects"]))
    for row in plan.get("assignments", []):
        add("title", f"{row['agent_name']}    /    {row['end'] - row['start']} 件")
        add("body", row["task_name"])
        add("muted", row["result"])
    motion = shots.MODES.get(camera["motion"], "沿用相机")
    add(
        "body", "镜头    " + motion + (f"    {camera['lens']} mm" if camera["motion"] != "keep" else "")
    )
    add("muted", "   ›   ".join(steps))
    for role, opinion in plan.get("opinions", {}).items():
        if role != "review" and isinstance(opinion, str) and opinion:
            add("title", crew.NAMES.get(role, role))
            add("body", opinion)
    add("title", "复核提醒" if plan["review"]["decision"] == "check" else "复核意见")
    add("body", plan["review"]["reason"])
    return model["source"] != "unsupported"


def _production(st, run, job, add):
    actions = []
    if job:
        current, steps = job["index"], job["steps"]
        label = "等待修订" if job["awaiting"] else "已暂停" if job["paused"] else "正在制作"
        add("title", f"{label}    {automation.stage.progress_text(job)}")
        entry=job.get('render_entry',{})
        if entry.get('status')=='running':
            fraction=(entry.get('progress') or {}).get('fraction',0)
            phase=f'{fraction:.0%}' if fraction else '准备中'
            add('body',f"后台渲染 · {phase} · {entry.get('elapsed_s',0):.1f} 秒")
        plan = job.get("plan", {})
        members = {r["agent_name"]: r for key in ("assignments", "object_work") for r in plan.get(key, ())}
        for role in dict.fromkeys([*members, *steps]):
            i = steps.index(role)
            member = members.get(role)
            title = role
            if member:
                if "objects" in member:
                    title += f"    /    {len(member['objects'])} 个对象"
                else:
                    total = member["end"] - member["start"]
                    n = total if i < current else job.get("partial", {}).get(role, 0)
                    title += f"   {n}/{total} 件"
                stage = job.get("stage")
                paused = stage and role in stage.tracks and stage.get(role).paused
                title += "    已完成" if i < current else "    已暂停" if paused else "    当前步骤" if i == current else "    等待"
            add("done" if i < current else "now" if i == current else "todo", title)
            if member and i == current:
                if "objects" in member:
                    add("body", "、".join(member["objects"]))
                    add("muted", "、".join(automation.handoff.LABELS[t] for t in member["tools"]))
                else:
                    add("body", member["task_name"])
                    add("muted", member["result"])
        if not job.get("events"):
            add("muted", run.status)
        if not job["awaiting"]:
            actions.append(("继续" if job["paused"] else "暂停", "pause"))
    if st.busy or (job and job["awaiting"] and st.status.startswith("失败")):
        add("title", st.status or "处理中")
    if run.queued:
        add("title", "已排队的修改")
        add("user", run.queued)
    pending = st.proposal and not st.busy and not run.queued and (not job or job["awaiting"])
    approvable = False
    if pending:
        try:
            approvable = _proposal(st.proposal, run, job, add)
        except (KeyError, TypeError, ValueError, AttributeError):
            add("title", "计划格式有误，请修改目标")
        if not job:
            actions.append(("放弃计划", "discard"))
    elif job:
        for event in job.get("events", ())[-6:]:
            add("muted", event.get("message", ""))
    if job or st.proposal or st.busy:
        if st.brief:
            add("title", "你的目标")
            add("user", st.brief)
        actions.append(("补充指令" if job or st.busy else "请求修改", "input"))
        actions.append(("检查与审批" if approvable else "步骤控制" if job else "详情", "details"))
        if job:
            actions.append(("停止", "stop"))
    else:
        if st.status:
            add("body", st.status)
        if run.status and run.status != st.status:
            if run.status.startswith('制作完成') and getattr(run,'receipt',''):
                add('title',run.status)
                for line in run.receipt.splitlines():
                    add('done',line)
            else:
                add("muted", run.status)
        actions = [("协作内容", "library"), ("制作工具", "toolbox")]
        if run.destination:
            actions.append(("打开目录", "delivery:open"))
    return actions


# One short-lived cursor per visible gizmo. No messages or Blender RNA references here.
_pages = {}


def _id(state):
    return state.as_pointer() if hasattr(state, "as_pointer") else id(state)


def press(ctx, state, key):
    if key in ("log:prev", "log:next", "log:resume", "log:withdraw"):
        result = bpy.ops.mrelay.chat(mode=key[4:])
        if "FINISHED" in result:
            _pages.pop(_id(state), None)
    elif key in ("log:up", "log:down") and _id(state) in _pages:
        signature, page, count = _pages[_id(state)]
        page = max(0, min(count - 1, page + (1 if key == "log:down" else -1)))
        _pages[_id(state)] = signature, page, count
    else:
        return False
    if ctx.area:
        ctx.area.tag_redraw()
    return True


def draw(ctx, state, x, y, width, height, box, text, btn, lines, *, role_rail=False):
    wm = ctx.window_manager
    st, run, chat = wm.mr_studio, wm.mr_run, wm.mr_chat
    if st.section not in ("CHAT", "PLAN") or width < 300 or height < 210:
        return False
    chatting = st.section == "CHAT"
    blocks = []

    def add(kind, value):
        if value:
            blocks.append((kind, _wrap(str(value), int(width - 44))))

    actions = _chat(chat, add) if chatting else _production(st, run, automation.active, add)
    box(x, y, width, height, p.BG, 0)
    bottom = y + height - 36

    def buttons(items, top):
        w = (width - 16 - 4 * (len(items) - 1)) / len(items)
        for i, (label, key) in enumerate(items):
            btn(
                x + 8 + i * (w + 4),
                top,
                w,
                label,
                key,
                strong=label == "检查与审批",
                on=key == "role:" + st.recipient,
                d=28,
            )

    buttons(actions, bottom)
    if not blocks:
        _pages.pop(_id(state), None)
        if not chatting and st.team and not role_rail:
            bottom -= 33
            buttons([(v, "role:" + k) for k, v in crew.NAMES.items() if k != "all"], bottom)
        middle = (bottom + y) / 2
        text(x + width / 2, middle - 4, ctx.scene.name, 16, p.TEXT, width - 30, True)
        detail = f"对象 {len(ctx.scene.objects)}    /    已选 {len(ctx.selected_objects)}    /    第 {ctx.scene.frame_current} 帧"
        text(x + width / 2, middle + 20, detail, 13, p.MUTED, width - 26, True)
        return True

    turns = chatting and chat.total > 1 and not chat.busy
    total = sum(len(part) for _, part in blocks)
    footer = turns or total * 21 > bottom - y - 16
    if footer:
        bottom -= 34
    per = max(1, int((bottom - y - 16) // 21))
    count = max(1, (total + per - 1) // per)
    identity = _id(state)
    signature = (
        (st.section, chat.ident, chat.index, chat.busy, chat.total)
        if chatting
        else (st.section, st.session_id, st.busy, bool(automation.active), bool(st.proposal))
    )
    old, page, _ = _pages.get(identity, (None, 0, 1))
    page = min(page, count - 1) if old == signature else 0
    if len(_pages) >= 16 and identity not in _pages:
        _pages.pop(next(iter(_pages)))
    _pages[identity] = signature, page, count
    if turns:
        if chat.index:
            btn(x + 8, bottom, 53, "上轮", "log:prev", d=27)
        text(x + 91, bottom + 18, f"{chat.index + 1}/{chat.total}", 12, p.MUTED, 54, True)
        if chat.index + 1 < chat.total:
            btn(x + 121, bottom, 53, "下轮", "log:next", d=27)
    if count > 1:
        if page:
            btn(x + width - 115, bottom, 29, "‹", "log:up", d=27)
        text(x + width - 62, bottom + 18, f"{page + 1}/{count}", 12, p.MUTED, 48, True)
        if page + 1 < count:
            btn(x + width - 37, bottom, 29, "›", "log:down", d=27)
        track = bottom - y - 16
        box(x + width - 5, y + 8, 2, track, p.LINE, 0)
        thumb = max(8, track / count)
        box(x + width - 5, y + 8 + (track - thumb) * page / (count - 1), 2, thumb, p.MUTED, 0)
    skip, rows = page * per, []
    for kind, part in blocks:
        if skip >= len(part):
            skip -= len(part)
            continue
        rows.extend((kind, line) for line in part[skip : skip + per - len(rows)])
        skip = 0
        if len(rows) == per:
            break
    for i, (kind, line) in enumerate(rows):
        top = y + 7 + i * 21
        if kind == "user":
            box(x + 12, top, width - 24, 21, p.RAISED, 0)
        if kind in ("done", "now", "todo"):
            box(x + 14, top + 6, 10, 10, p.LINE if kind == "todo" else p.ACCENT, 0)
            if kind != "done":
                box(x + 16, top + 8, 6, 6, p.BG, 0)
            text(x + 34, top + 16, line, 14, p.TEXT if kind == "now" else p.MUTED, width - 49)
        else:
            color = p.MUTED if kind in ("muted", "title") else p.TEXT
            text(
                x + (20 if kind == "user" else 14),
                top + 16,
                line,
                13 if kind in ("title", "muted") else 14,
                color,
                width - 34,
            )
    return True
