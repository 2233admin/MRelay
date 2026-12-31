from __future__ import annotations

import bpy

from ..agent import approvals, instructions, questions
from ..blender.operators import redraw_sidebars
from ..conversation import logic as conv_logic
from ..conversation import ops as conv_ops
from ..loop import logic as loop_logic
from ..memory import logic as memory_logic
from ..notify import logic as notify_logic
from . import logic
from .common import Sidebar, log_dir, op, op_label, pending, result_line, runs, runs_in_order

MAX_STEPS = 12
STEP_ICONS = {"done": "CHECKMARK", "running": "PLAY", "failed": "ERROR"}
STATE_TEXT = {
    "review": "待审阅",
    "running": "执行中",
    "paused": "已暂停",
    "human": "已接管",
    "done": "已完成",
    "failed": "失败",
    "rejected": "已放弃",
}
ACTIVE = ("review", "running", "paused", "human")


def step_label(step: dict) -> str:
    return op_label(str(step.get("op", ""))) or "未知步骤"


def draw_plan(layout, plan: dict):
    steps = plan["steps"]
    done = sum(1 for s in steps if s["status"] == "done")
    state = plan["state"]
    layout.label(text=f"{STATE_TEXT.get(state, state)} · {done} / {len(steps)} 步", icon="PRESET")
    if plan["title"]:
        layout.label_multiline(text=str(plan["title"]), max_lines=3)
    if state in ("running", "paused", "human") and steps:
        layout.progress(factor=done / len(steps), text=f"{done} / {len(steps)}")
    col = layout.column(align=True)
    for i, step in enumerate(steps[:MAX_STEPS], 1):
        col.label(text=f"{i}. {step_label(step)}", icon=STEP_ICONS.get(step["status"], "DOT"))
    if len(steps) > MAX_STEPS:
        col.label(text=f"另有 {len(steps) - MAX_STEPS} 步")
    pid = {"plan_id": plan["plan_id"]}
    if state == "review":
        row = layout.row(align=True)
        op(row, "plan.approve", **pid)
        op(row, "plan.revise", **pid)
        op(layout, "plan.reject", **pid)
    elif state in ("running", "paused"):
        op(layout, "plan.run_next" if state == "running" else "plan.resume", **pid)
        row = layout.row(align=True)
        if state == "running":
            op(row, "plan.pause", **pid)
        op(row, "plan.takeover", **pid)
        op(row, "plan.revise", **pid)


MAX_QUESTIONS = 4


def draw_questions(layout, root) -> None:
    """Open clarifying questions. A plan that has one open waits until it is answered or skipped."""
    for row in questions.open_questions(root)[:MAX_QUESTIONS]:
        box = layout.box()
        box.label_multiline(text=row["text"], max_lines=4)
        if row["options"]:
            col = box.column(align=True)
            for choice in row["options"]:
                op(col, "question.answer", text=choice, question=row["id"], answer=choice)
        else:
            op(box, "question.answer", text="回答…", question=row["id"])
        op(box, "question.skip", question=row["id"])


class MRELAY_PT_agent(Sidebar, bpy.types.Panel):
    bl_label = "Agent"
    bl_order = 2

    def draw_header(self, context):
        self.layout.label(icon="COMMUNITY")

    def draw(self, context):
        layout = self.layout
        if pending(layout, "plan"):
            return
        draw_questions(layout, log_dir().parent)
        plan = logic.latest_plan(runs_in_order())
        if plan and plan["state"] in ACTIVE:
            draw_plan(layout, plan)
            if plan["state"] != "human":
                result_line(layout, "plan")
                return
        if plan and plan["state"] not in ACTIVE:
            layout.label(text=f"上次计划{STATE_TEXT[plan['state']]}", icon="INFO")
        op(layout, "plan.draft")
        if plan and plan["state"] in ("done", "failed", "human"):
            op(layout, "plan.replay", plan_id=plan["plan_id"])
            op(layout, "plan.export_markdown", plan_id=plan["plan_id"])
        result_line(layout, "plan")


class Child(Sidebar):
    bl_parent_id = "MRELAY_PT_agent"
    bl_options = {"DEFAULT_CLOSED"}


STREAM_INTERVAL = 0.25


def _stream_tick():
    """Redraws the chat panel while a reply is arriving. It stops on its own once nothing is busy."""
    redraw_sidebars(bpy.context)
    return STREAM_INTERVAL if conv_ops.any_busy() else None


def ensure_stream() -> None:
    if conv_ops.any_busy() and not bpy.app.timers.is_registered(_stream_tick):
        bpy.app.timers.register(_stream_tick, first_interval=STREAM_INTERVAL)


class MRELAY_PT_agent_chat(Child, bpy.types.Panel):
    bl_label = "对话"

    def draw(self, context):
        layout = self.layout
        if pending(layout, "chat"):
            return
        root = log_dir().parent
        ident = conv_logic.current_id(root)
        record = None
        if ident:
            try:
                record = conv_logic.load(root, ident)
            except ValueError as error:
                layout.label(text=str(error), icon="ERROR")
        state = conv_ops.progress(ident)
        row = layout.row(align=True)
        op(row, "conversation.new")
        op(row, "conversation.search")
        op(row, "conversation.resume")
        if record is not None:
            op(layout, "conversation.rename")
            row = layout.row(align=True)
            op(row, "conversation.pin#on")
            op(row, "conversation.pin#off")
            op(row, "conversation.archive#on")
            op(row, "conversation.archive#off")
        if state["busy"]:
            ensure_stream()
            box = layout.box()
            box.label(text="回复中…", icon="SORTTIME")
            if state["partial"]:
                box.label_multiline(text=state["partial"], max_lines=12)
        else:
            if record and record["turns"]:
                layout.box().label_multiline(text=record["turns"][-1]["answer"], max_lines=12)
            elif not record and (reply := logic.latest_reply(runs())):
                layout.box().label_multiline(text=reply, max_lines=12)
            if state["error"]:
                layout.label(text=state["error"], icon="ERROR")
        if record and record["pending"]:
            layout.label(text=f"排队 {len(record['pending'])} 条", icon="TIME")
        row = layout.row(align=True)
        op(row, "conversation.send")
        op(row, "conversation.cancel")
        row.enabled = state["busy"]
        if record is not None and record["pending"]:
            op(layout, "conversation.withdraw")
        if record is not None:
            for item in record.get("attachments", []):
                row = layout.row(align=True)
                row.label(text=item["name"], icon="FILE")
                op(row, "conversation.detach", attachment=item["id"])
            op(layout, "conversation.attach")
        last = len(record["turns"]) - 1 if record else -1
        if last >= 0:
            row = layout.row(align=True)
            op(row, "conversation.regenerate", index=last)
            op(row, "conversation.edit_resend", index=last)
            op(row, "conversation.delete_turn", index=last)
        row = layout.row(align=True)
        op(row, "conversation.draft")
        op(row, "conversation.to_plan")
        row = layout.row(align=True)
        op(row, "conversation.set_reply")
        op(row, "conversation.save_input")
        if record is not None:
            op(layout, "conversation.delete")
        result_line(layout, "chat")


class MRELAY_PT_agent_skills(Child, bpy.types.Panel):
    bl_label = "技能"

    def draw(self, context):
        layout = self.layout
        if pending(layout, "skills"):
            return
        row = layout.row(align=True)
        op(row, "skills.run")
        op(row, "skills.reload", text="")
        row = layout.row(align=True)
        op(row, "skills.use_for_plan")
        op(row, "skills.fill_chat")
        op(layout, "skills.export_claude")
        result_line(layout, "skills")


class MRELAY_PT_agent_schedule(Child, bpy.types.Panel):
    bl_label = "定时"

    def draw(self, context):
        layout = self.layout
        if pending(layout, "schedule"):
            return
        hint = layout.row()
        hint.active = False
        hint.label(text="到点只生成计划，批准后才执行")
        row = layout.row(align=True)
        op(row, "scheduling.add")
        op(row, "scheduling.toggle")
        row = layout.row(align=True)
        op(row, "scheduling.run_now")
        op(row, "scheduling.remove")
        result_line(layout, "schedule")


class MRELAY_PT_agent_notify(Child, bpy.types.Panel):
    bl_label = "通知"

    ICONS = {"info": "INFO", "success": "CHECKMARK", "warning": "ERROR", "error": "CANCEL"}

    def draw(self, context):
        layout = self.layout
        rows = notify_logic.latest(log_dir() / "notifications.jsonl", 8)
        if not rows:
            hint = layout.row()
            hint.active = False
            hint.label(text="暂无通知；定时错过与 Agent 通知会显示在这里")
        for row in rows:
            line = layout.row()
            line.label(text=str(row.get("title", "")), icon=self.ICONS.get(row.get("severity"), "INFO"))
        op(layout, "notify.clear")


class MRELAY_PT_agent_mcp(Child, bpy.types.Panel):
    bl_label = "MCP"

    def draw(self, context):
        layout = self.layout
        if pending(layout, "mcp"):
            return
        op(layout, "mcp.export_report")
        row = layout.row(align=True)
        op(row, "mcp.read_proposal")
        op(row, "mcp.apply_proposal")
        result_line(layout, "mcp")


class MRELAY_PT_agent_demo(Child, bpy.types.Panel):
    bl_label = "演示与标注"

    def draw(self, context):
        layout = self.layout
        if pending(layout, "demo"):
            return
        row = layout.row(align=True)
        op(row, "interaction.set_recording#on")
        op(row, "interaction.set_recording#off")
        op(layout, "interaction.snapshot_selection")
        row = layout.row(align=True)
        active = context.active_object
        op(row, "interaction.cue_object", **({"object": active.name} if active else {}))
        op(row, "interaction.cue_point")
        op(layout, "interaction.drop_in")
        row = layout.row(align=True)
        op(row, "interaction.play")
        op(row, "interaction.pause")
        op(row, "interaction.resume")
        op(row, "interaction.stop")
        row = layout.row(align=True)
        op(row, "interaction.step#previous")
        op(row, "interaction.step#next")
        op(row, "interaction.clear_steps")
        result_line(layout, "demo")


class MRELAY_PT_agent_cards(Child, bpy.types.Panel):
    bl_label = "卡牌"

    def draw(self, context):
        layout = self.layout
        if pending(layout, "cards"):
            return
        state = context.window_manager.mrelay_ui
        op(layout, "cards.save")
        if not state.cards:
            layout.label(text="还没有卡牌")
            return
        layout.template_list(
            "MRELAY_UL_log",
            "cards",
            state,
            "cards",
            state,
            "cards_index",
            item_dyntip_propname="detail",
            rows=4,
        )
        if 0 <= state.cards_index < len(state.cards):
            card = state.cards[state.cards_index].key
            row = layout.row(align=True)
            op(row, "cards.send", card=card)
            op(row, "cards.remove", card=card)
        result_line(layout, "cards")


class MRELAY_PT_agent_notes(Child, bpy.types.Panel):
    bl_label = "项目说明"

    def draw(self, context):
        layout = self.layout
        if pending(layout, "instructions"):
            return
        root = log_dir().parent
        target = instructions.path(root)
        op(layout, "agent.instructions_open")
        row = layout.row()
        row.enabled = target.is_file()
        row.operator("wm.path_open", text="打开说明文件", icon="FILEBROWSER").filepath = str(target)
        text = instructions.read(root)
        if text:
            layout.box().label_multiline(text=text, max_lines=6)
        result_line(layout, "instructions")


MAX_CARDS = 6
MAX_MEMORY = 12


class MRELAY_PT_agent_memory(Child, bpy.types.Panel):
    bl_label = "记忆"

    def draw(self, context):
        layout = self.layout
        if pending(layout, "memory"):
            return
        root = log_dir().parent
        try:
            data = memory_logic.load(root)
        except ValueError as error:
            layout.label(text=str(error), icon="ERROR")
            return
        op(layout, "memory.add")
        for row in data["entries"][:MAX_MEMORY]:
            line = layout.row(align=True)
            line.label(text=f"[{memory_logic.KIND_LABELS.get(row['kind'], row['kind'])}] {row['content']}")
            op(line, "memory.edit", entry=row["id"])
            op(line, "memory.delete", entry=row["id"])
        if not data["entries"]:
            layout.label(text="还没有项目记忆")
        if data["pending"]:
            layout.label(text="模型提议（待批准）", icon="QUESTION")
            for row in data["pending"][:MAX_MEMORY]:
                box = layout.box()
                box.label_multiline(text=row["content"], max_lines=3)
                line = box.row(align=True)
                op(line, "memory.approve", entry=row["id"])
                op(line, "memory.reject", entry=row["id"])
        op(layout, "memory.export")
        result_line(layout, "memory")


class MRELAY_PT_agent_loop(Child, bpy.types.Panel):
    """Rounds the ruler calls better and rules agents proposed, waiting for a yes or a no."""

    bl_label = "迭代"

    def draw(self, context):
        layout = self.layout
        if pending(layout, "loop"):
            return
        root = log_dir().parent
        goals = loop_logic.names(root)
        if not goals:
            layout.label(text="还没有定目标")
        for goal in goals[:MAX_CARDS]:
            try:
                book = loop_logic.load(root, goal)
                now = loop_logic.state(book)
            except (ValueError, KeyError) as error:
                layout.label(text=f"{goal}：{error}", icon="ERROR")
                continue
            box = layout.box()
            box.label(text=f"{goal}  {now['whole']:.0%}")
            for name, part in now["systems"].items():
                far = "还没量" if part["score"] is None else format(part["score"], ".0%")
                text = f"{name}：{far}  {part['next']}"
                box.label(text=text, icon="CHECKMARK" if part["accepted"] else "NONE")
            for one in [r for r in book["rounds"] if r["n"] in now["waiting"]["rounds"]][-MAX_CARDS:]:
                box.label_multiline(text=f"第 {one['n']} 轮 {one['system']}：{one['changed']}", max_lines=3)
                line = box.row(align=True)
                if one["picture"]:
                    line.operator("wm.path_open", text="看图", icon="IMAGE_DATA").filepath = one["picture"]
                op(line, "loop.judge", text="可以", goal=goal, round=one["n"], said="可以")
                op(line, "loop.judge", text="不行…", icon="X", goal=goal, round=one["n"], said="不行")
            for rule in [r for r in book["rules"] if r["id"] in now["waiting"]["rules"]][:MAX_CARDS]:
                box.label_multiline(text=f"规则：{rule['text']}", max_lines=3)
                line = box.row(align=True)
                op(line, "loop.judge_rule", text="要", goal=goal, rule=rule["id"], said="可以")
                op(line, "loop.judge_rule", text="不要", icon="X", goal=goal, rule=rule["id"], said="不行")
        result_line(layout, "loop")


class MRELAY_PT_agent_approvals(Child, bpy.types.Panel):
    bl_label = "审批"

    def draw(self, context):
        layout = self.layout
        if pending(layout, "approvals"):
            return
        cards = approvals.pending(runs_in_order())
        if not cards:
            layout.label(text="没有待审批的操作", icon="CHECKMARK")
        for card in cards[:MAX_CARDS]:
            box = layout.box()
            box.label(text=f"{op_label(card['op'])} · {card['tier']}", icon="INFO")
            note = ", ".join(f"{k}={v}" for k, v in sorted(card["params"].items()))[:120]
            if note:
                box.label(text=note)
            row = box.row(align=True)
            op(row, "approval.approve", ref=card["ref"])
            op(row, "approval.reject", ref=card["ref"])
        result_line(layout, "approvals")


class MRELAY_PT_agent_sandbox(Child, bpy.types.Panel):
    bl_label = "沙盒与检查点"

    def draw(self, context):
        layout = self.layout
        if pending(layout, "sandbox"):
            return
        row = layout.row(align=True)
        op(row, "sandbox.open")
        op(row, "sandbox.merge")
        op(row, "sandbox.discard")
        row = layout.row(align=True)
        op(row, "checkpoint.create")
        op(row, "checkpoint.restore")
        result_line(layout, "sandbox")


classes = (
    MRELAY_PT_agent,
    MRELAY_PT_agent_chat,
    MRELAY_PT_agent_skills,
    MRELAY_PT_agent_schedule,
    MRELAY_PT_agent_notify,
    MRELAY_PT_agent_mcp,
    MRELAY_PT_agent_sandbox,
    MRELAY_PT_agent_demo,
    MRELAY_PT_agent_cards,
    MRELAY_PT_agent_notes,
    MRELAY_PT_agent_approvals,
    MRELAY_PT_agent_memory,
    MRELAY_PT_agent_loop,
)
