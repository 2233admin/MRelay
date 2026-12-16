# SPDX-License-Identifier: GPL-3.0-only
"""Manual adapter for trusted library stages. Never evaluates document text."""

import hashlib
import json
import uuid

import bpy
from bpy.props import StringProperty, IntProperty
from .. import automation, project
from . import content

_sealed = {}


def _digest(raw):
    return hashlib.sha256(raw.encode("utf8")).digest()


_LIGHT = {"soft": "柔光", "rim": "轮廓光", "day": "日光"}
_REVIEW = {"scene-review", "render-review", "replica-review", "review"}
_SKIP = {
    "shot-brief": "需人工确定镜头目标",
    "understand": "需人工明确目标",
    "execute": "未指定可执行的制作动作",
    "product-lookdev": "需人工选择材质和参数",
    "scene-brief": "需人工定义验收标准",
    "reference-design": "需提供参考图",
    "asset-production": "不自动生成资产",
    "world-assembly": "未指定布局和资产",
    "recreation-brief": "需人工核对重建目标",
    "scene-image": "不自动调用图像模型",
    "element-images": "不自动调用图像模型",
    "model-assets": "不自动调用模型服务",
    "asset-import": "需选择资产文件",
    "reference-placement": "需手动匹配参考构图",
}


def resolve(key, stage):
    if not key.startswith("builtin/"):
        raise ValueError("项目自定义内容仅可用于规划或对话")
    doc = content.read(None, key)
    if doc["kind"] == "team":
        flow = next((d for d in content.library() if d.get("default_team_id") == doc["id"]), None)
        if not flow:
            raise ValueError("该团队没有关联工作流")
        return doc, flow["stages"]
    if doc["kind"] != "workflow" or not 1 <= stage <= len(doc["stages"]):
        raise ValueError("请先选择团队或有效阶段")
    return content.read(None, "builtin/" + doc["default_team_id"]), [doc["stages"][stage - 1]]


def _build(ctx):
    wm = ctx.window_manager
    ui = wm.mrelay_skills
    if not 0 <= ui.item < len(ui.items):
        raise ValueError("请先选择团队或工作流")
    item = ui.items[ui.item]
    team, stages = resolve(item.key, ui.stage)
    title = team["name"] if item.kind == "team" else stages[0]["name"]
    actions = {}
    skipped = []
    for stage in stages:
        sid = stage["id"]
        names = [
            content.read(None, "builtin/" + m["role_id"])["name"]
            for m in team["members"]
            if sid in m.get("stage_ids", [])
        ]
        source = stage["name"] + " · " + "、".join(names)
        if not names:
            skipped.append(source + " · 无明确负责人")
            continue
        if sid == "product-prep":
            actions["建模"] = source
            skipped.append("模型修复与命名 · 仅检查选区范围")
        elif sid in ("light-and-frame", "scene-lookdev"):
            if ui.queue_light != "keep":
                actions["灯光"] = source
            else:
                skipped.append("布光 · 选择了沿用灯光")
            if sid == "light-and-frame":
                if ui.queue_camera:
                    actions["摄影"] = source
                else:
                    skipped.append("取景 · 选择了沿用相机")
            else:
                skipped.append("材质和世界环境 · 需人工配置")
        elif sid == "product-render":
            if ui.queue_preview:
                actions["预览"] = source
            else:
                skipped.append("产品预览 · 未选择渲染")
        elif sid in _REVIEW:
            actions["复核"] = source
            skipped.append("视觉及需求验收 · 需人工判断")
        else:
            skipped.append(source + " · " + _SKIP.get(sid, "无受支持的工具"))
    result = dict(title=title, skipped=skipped, index=0, rows=[], token=uuid.uuid4().hex)
    if not actions:
        return result
    if ctx.mode != "OBJECT" or not ctx.selected_objects:
        raise ValueError("请在物体模式选择主体")
    if "预览" in actions and "摄影" not in actions and not ctx.scene.camera:
        actions.pop("预览")
        skipped.append("预览 · 缺少活动相机")
        if not actions:
            return result
    style = ui.queue_light if "灯光" in actions else "keep"
    ca = ctx.scene.mrelay_shots
    if "摄影" in actions and ca.frames > 36000:
        raise ValueError("制作队列支持 2 至 36000 帧，请先调整镜头时长")
    lens = round(ca.lens)
    plan = dict(
        model=dict(source="selection", parts=[]),
        camera=dict(
            motion="static" if "摄影" in actions else "keep",
            lens=lens,
            frames=min(36000, ca.frames),
            direction="forward",
        ),
        light=dict(lighting=style),
        review=dict(decision="check", reason="仅检查选区、空网格及新建机位，视觉效果需人工验收"),
    )
    automation.validate(plan)
    labels = {
        "建模": "读取选区范围并聚焦视图",
        "复核": "核对对象、空网格及新建机位",
        "灯光": "新增三盏区域灯 · " + _LIGHT.get(style, ""),
        "摄影": f"新增并切换固定相机 · {lens} mm · {ca.frames} 帧",
        "预览": "渲染当前帧并写入项目 PNG",
    }
    for role in automation.schedule(plan, False, "预览" in actions):
        if role not in labels:
            raise ValueError("制作队列出现未知步骤")
        result["rows"].append(
            dict(role=role, label=labels[role], owner=actions.get(role, "制作队列 · 必要检查"))
        )
    result.update(
        plan=plan,
        preview="预览" in actions,
        scene=ctx.scene.session_uid,
        root=str(project(wm.mrelay)),
        frame=ctx.scene.frame_current,
        selection=sorted(o.session_uid for o in ctx.selected_objects),
        targets=automation.current_names(ctx),
    )
    return result


def _start(ctx, q):
    wm = ctx.window_manager
    cfg, st = wm.mr_run, wm.mr_studio
    if (
        automation.active
        or st.busy
        or cfg.queued
        or st.proposal
        or bpy.app.timers.is_registered(automation.tick)
    ):
        raise ValueError("请先结束其他制作任务或处理待审计划")
    # Manual confirmation must never register a timer, replay or pointer driver.
    previous = cfg.usd, cfg.preview, cfg.isolated, st.demo, st.brief, st.status
    try:
        cfg.usd, cfg.preview, cfg.isolated, st.demo, st.brief = (
            False,
            q["preview"],
            False,
            False,
            q["title"],
        )
        job = automation.start(ctx, q["plan"], animate=False)
        job["library_token"] = q["token"]
    finally:
        cfg.usd, cfg.preview, cfg.isolated, st.demo, st.brief, st.status = previous


def _owned(q):
    return automation.active and automation.active.get("library_token") == q["token"]


def _advance(ctx, q):
    if q["index"] >= len(q["rows"]):
        raise ValueError("没有待执行步骤")
    if (
        ctx.scene.session_uid != q["scene"]
        or str(project(ctx.window_manager.mrelay)) != q["root"]
        or ctx.mode != "OBJECT"
        or ctx.scene.frame_current != q["frame"]
        or sorted(o.session_uid for o in ctx.selected_objects) != q["selection"]
        or automation.current_names(ctx) != q["targets"]
    ):
        raise ValueError("项目、场景、帧或选区已变，请恢复后继续")
    if not q["index"]:
        _start(ctx, q)
    job = automation.active
    if (
        not _owned(q)
        or job["index"] != q["index"]
        or job["plan"] != q["plan"]
        or job["revision"] != 1
        or job["steps"] != [r["role"] for r in q["rows"]]
        or job["awaiting"]
        or job["paused"]
        or bpy.app.timers.is_registered(automation.tick)
    ):
        raise ValueError("任务已变更、暂停或停止，请核对制作状态")
    row = q["rows"][q["index"]]
    automation.log(job, row["owner"] + " · 已确认 " + row["label"])
    try:
        automation.step(ctx)
    except Exception as exc:
        if _owned(q):
            automation.stop(ctx, "协作步骤中止 · " + str(exc)[:100])
        q["failed"] = str(exc)[:160]
        raise
    q["index"] = job["index"]
    row["result"] = next(
        (e["message"] for e in reversed(job["events"]) if e["message"].startswith(row["role"] + " · ")),
        row["label"],
    )
    if job["files"]:
        row["path"] = job["files"][-1]


class MR_OT_library_queue(bpy.types.Operator):
    bl_idname = "mrelay.library_queue"
    bl_label = "协作制作队列"
    action: StringProperty()
    index: IntProperty(default=-1)
    token: StringProperty()

    def execute(self, ctx):
        ui = ctx.window_manager.mrelay_skills
        key = ctx.window_manager.as_pointer()
        if ui.queue and _sealed.get(key) != _digest(ui.queue):
            self.report({"WARNING"}, "队列内容已变化，请重新准备")
            ui.queue = ""
            _sealed.pop(key, None)
            return {"CANCELLED"}
        q = json.loads(ui.queue) if ui.queue else None
        try:
            if self.action == "PREPARE" and not q:
                q = _build(ctx)
            elif not q or q["token"] != self.token:
                raise ValueError("队列已变化，请重新选择")
            elif self.action == "CLEAR":
                if _owned(q):
                    automation.stop(ctx, "协作队列已停止，保留已完成的操作")
                q = None
            elif self.action == "STEP" and self.index == q["index"] and not q.get("failed"):
                _advance(ctx, q)
            else:
                raise ValueError("步骤已变化，请重新确认")
            ui.status = ""
            return {"FINISHED"}
        except Exception as exc:
            ui.status = str(exc)[:180]
            self.report({"WARNING"}, ui.status)
            return {"CANCELLED"}
        finally:
            ui.queue = json.dumps(q, ensure_ascii=False) if q else ""
            if q:
                _sealed[key] = _digest(ui.queue)
            else:
                _sealed.pop(key, None)


def draw(layout, ctx):
    from .ui import _labels

    ui = ctx.window_manager.mrelay_skills
    width = max(12, int((ctx.region.width / max(0.5, ctx.preferences.system.ui_scale) - 70) / 7.7))
    box = layout
    if not ui.queue:
        if not 0 <= ui.item < len(ui.items):
            return
        item = ui.items[ui.item]
        if item.kind not in {"team", "workflow"}:
            return
        if not item.key.startswith("builtin/"):
            _labels(box, "项目定义可用于文本规划，未绑定制作工具。", width)
            return
        try:
            team, stages = resolve(item.key, ui.stage)
        except ValueError:
            return
        ids = {s["id"] for s in stages}
        if ids & {"light-and-frame", "scene-lookdev"}:
            box.prop(ui, "queue_light")
        if "light-and-frame" in ids:
            box.prop(ui, "queue_camera")
        if "product-render" in ids:
            box.prop(ui, "queue_preview")
        label = "团队全部阶段" if item.kind == "team" else "所选阶段"
        box.operator("mrelay.library_queue", text="准备队列 · " + label).action = "PREPARE"
        return
    if _sealed.get(ctx.window_manager.as_pointer()) != _digest(ui.queue):
        box.operator("mrelay.library_queue", text="清除失效队列").action = "CLEAR"
        return
    q = json.loads(ui.queue)
    box = box.box()
    box.label(text=q["title"] + " · " + str(q["index"]) + "/" + str(len(q["rows"])))
    if q.get("targets"):
        _labels(
            box, "当前场景 · " + "、".join(q["targets"][:4]) + f"（共 {len(q['targets'])} 个）", width
        )
    for i, row in enumerate(q["rows"]):
        state = (
            "已执行"
            if i < q["index"]
            else ("失败" if q.get("failed") and i == q["index"] else "待确认")
        )
        _labels(box, f"{i + 1}. {state} · " + row["label"], width)
        _labels(box, row["owner"], width)
        if row.get("result"):
            _labels(box, row["result"], width)
        if row.get("path"):
            _labels(box, row["path"], width)
    for msg in q["skipped"]:
        _labels(box, "跳过 · " + msg, width)
    if q["index"] and q["index"] < len(q["rows"]) and not _owned(q) and not q.get("failed"):
        _labels(box, "制作任务已在其他入口结束，请关闭队列。", width)
    elif q.get("failed"):
        _labels(box, q["failed"], width)
    elif q["index"] < len(q["rows"]):
        op = box.operator("mrelay.library_queue", text="确认 · " + q["rows"][q["index"]]["label"])
        op.action, op.token, op.index = "STEP", q["token"], q["index"]
    op = box.operator("mrelay.library_queue", text="关闭队列 · 保留已执行操作")
    op.action, op.token = "CLEAR", q["token"]
