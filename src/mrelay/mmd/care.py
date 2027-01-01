# SPDX-License-Identifier: GPL-3.0-only
"""UI for the same local tools exposed to the MRelay chat."""

import json
import textwrap
import traceback
from functools import lru_cache

import bpy

from . import arp, assistant, diagnostics, latebind, staging, visual_review
from .progress import Meter


@lru_cache(maxsize=4)
def _parsed(value):
    try:
        data = json.loads(value)
        return data if isinstance(data, dict) else {}
    except (TypeError, ValueError, RecursionError):
        return {}


def _read(obj):
    value = obj.get("mr_last_check", "{}")
    return _parsed(value) if isinstance(value, str) else {}


def _wrap(box, value, chars):
    for line in textwrap.wrap(str(value), max(12, chars)):
        box.label(text=line)


def _button(layout, cmd, title, icon="NONE"):
    layout.operator("mrelay.mmd_care", text=title, icon=icon).command = cmd


class MRELAY_OT_mmd_care(bpy.types.Operator):
    bl_idname = "mrelay.mmd_care"
    bl_label = "MRelay • 角色检查与纠错"
    bl_description = "仅使用本机工具。切换物理会重建未烘焙模拟"
    bl_options = {"REGISTER", "UNDO"}
    command: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and context.active_object is not None and not staging.active

    def execute(self, context):
        command = self.command
        try:
            with Meter(context) as progress:
                if command == "BIND":
                    items = [o for o in context.selected_objects if o.type == "MESH"]
                    if context.active_object not in items:
                        raise ValueError("请选择要绑定的静态网格")
                    report = diagnostics.bind(objects=items, progress=progress)
                    quality = report.get("stress", {}).get("quality", {})
                    self.report({"INFO"}, "已生成副本 · " + (quality.get("summary") or report["result"]))
                    return {"FINISHED"}
                owner, meshes, is_mmd = diagnostics.target()
                if command.startswith("KAWAII_"):
                    from . import sway

                    if not is_mmd:
                        raise ValueError("请选择已绑定的 MRelay 角色")
                    option = command[7:]
                    if option in ("TOGGLE", "REMOVE"):
                        message = sway.control(owner, option)
                    else:
                        part, level, *support = option.split("_")
                        if len(support) > 1:
                            raise ValueError("不支持的裙撑选项")
                        message = sway.bake(owner, progress, part, level, *support)["summary"]
                    self.report({"INFO"}, message)
                    return {"FINISHED"}
                if command in ("SECONDARY", "TOGGLE_SWING", "CLIP_CHECK"):
                    from . import secondary

                    if not is_mmd:
                        raise ValueError("请选择已绑定的 MRelay 角色")
                    if command == "CLIP_CHECK":
                        progress(0.05, "抽检真实动作中的网格变形")
                        report = assistant.clip_check(owner)
                        owner["mr_clip_check"] = json.dumps(report, ensure_ascii=False)
                        message = report["summary"]
                    elif command == "SECONDARY":
                        message = secondary.bake(owner, progress)["summary"]
                    else:
                        message = secondary.toggle(owner)
                    if command != "CLIP_CHECK" and "mr_clip_check" in owner:
                        del owner["mr_clip_check"]
                    self.report({"INFO"}, message)
                    return {"FINISHED"}
                if command in ("HARD_FIXED", "HARD_REVIEW") and is_mmd:
                    from . import part_review

                    report = _read(owner).get("initial_fit", {}).get("rigid_parts", {})
                    count = part_review.show_parts(
                        owner, report, "corrected" if command == "HARD_FIXED" else "review"
                    )
                    self.report({"INFO"}, f"硬质部件 · {count} 个顶点")
                    return {"FINISHED"}
                if command.startswith("COMBO_"):
                    from . import part_review

                    index = int(command[6:])
                    text = part_review.locate_pose(owner, meshes, is_mmd, _read(owner), "combo", index)
                    self.report({"INFO"}, text)
                    return {"FINISHED"}
                if command.startswith("MESH_"):
                    message = diagnostics.locate_category(_read(owner), command[5:])
                    self.report({"INFO"}, message)
                    return {"FINISHED"}
                if command == "MOUTH":
                    progress(0.1, "确认嘴唇与口腔结构")
                    report = assistant.create_mouth(owner.name)
                    progress(1.0, "已生成嘴部形态键")
                    self.report({"INFO"}, report["notes"][0])
                    return {"FINISHED"}
                if command in ("REGION_HAIR", "REGION_SLEEVE", "REGION_SKIRT", "POSE_LOCATE"):
                    from . import part_review

                    if command == "POSE_LOCATE":
                        message = part_review.locate_pose(owner, meshes, is_mmd, _read(owner))
                    else:
                        kind = command.split("_")[1].lower()
                        count = part_review.show_region(owner, is_mmd, kind)
                        message = part_review.LABELS[kind] + " · " + str(count) + " 个候选顶点"
                    self.report({"INFO"}, message)
                    return {"FINISHED"}
                if command in ("GARMENT", "GARMENT_UNDO"):
                    from . import garment_fit

                    obj = context.active_object
                    if not is_mmd or not obj or obj.type != "MESH":
                        raise ValueError("选择已导入的 MMD 角色网格")
                    assistant.allow_edit(owner)
                    model = assistant.backend.Model(owner)
                    if obj not in list(model.meshes()):
                        raise ValueError("请选择角色的蒙皮网格")
                    if command == "GARMENT_UNDO":
                        outcome = garment_fit.undo(obj)
                    else:
                        progress(0.12, "核对裙摆与上腿内层")
                        outcome = garment_fit.repair(obj, model.armature())
                    message = outcome["reason"]
                    if outcome["applied"]:
                        message += f" · 相交面配对 {outcome['before']} → {outcome['after']}"
                    obj["mr_garment_note"] = message
                    self.report({"INFO"} if outcome["inspected"] else {"WARNING"}, message)
                    return {"FINISHED"}
                if command == "SOURCE":
                    latebind.toggle(owner)
                    return {"FINISHED"}
                if command == "ANIMATE" and is_mmd:
                    from . import animate, local_script

                    options = local_script.parse(owner.mrmd_settings.script_text)
                    result = animate.create(owner, progress=progress, **options)
                    self.report({"INFO"} if result["completed"] else {"WARNING"}, result["summary"])
                    return {"FINISHED"}
                if command in ("MORPH_FIX", "MORPH_UNDO"):
                    report = assistant.expression(owner.name, restore=command == "MORPH_UNDO")
                    self.report({"INFO"}, report["notes"][0])
                    return {"FINISHED"}
                if command == "WELD":
                    from . import seam_weld, seams

                    obj = context.active_object
                    if obj.type != "MESH":
                        raise ValueError("选择要连接的角色网格")
                    if seam_weld.active(obj):
                        message = seam_weld.toggle(obj)
                    else:
                        arm = assistant.backend.Model(owner).armature() if is_mmd else owner
                        if arm.type != "ARMATURE" or obj.find_armature() != arm:
                            raise ValueError("请选中已绑定的角色网格")
                        if is_mmd:
                            assistant.allow_edit(owner)
                            if obj not in list(assistant.backend.Model(owner).meshes()):
                                raise ValueError("请选择角色的蒙皮网格")
                        else:
                            diagnostics.allow_generic(owner, [obj])
                        message = seam_weld.toggle(obj, seams.weld_candidates(obj, arm))
                    self.report({"INFO"}, message)
                    return {"FINISHED"}
                if command in ("LOCATE", "STRESS", "WEIGHTS", "GAPS", "MORPH_LOCATE"):
                    report = _read(owner)
                    if command == "GAPS":
                        row = next(
                            (
                                r
                                for r in report.get("seams", {}).get("details", [])
                                if r.get("vertices_to_check")
                            ),
                            None,
                        )
                        if not row:
                            raise ValueError("没有检测到接缝分离")
                        item = next(
                            (x for x in report["geometry"]["details"] if x["name"] == row["name"]), {}
                        )
                        report = {"geometry": {"details": [dict(row, signature=item.get("signature"))]}}
                    if command in ("WEIGHTS", "MORPH_LOCATE"):
                        entries = report.get(
                            "expressions" if command == "MORPH_LOCATE" else "health", {}
                        ).get("details", [])
                        if not entries:
                            raise ValueError("请重新检查绑定")
                        row = entries[0]
                        mesh = next(
                            (item for item in report["geometry"]["details"] if item["name"] == row["mesh"]),
                            {},
                        )
                        report = {
                            "geometry": {
                                "details": [
                                    {
                                        "name": row["mesh"],
                                        "vertices_to_check": row["vertices"],
                                        "signature": mesh.get("signature"),
                                    }
                                ]
                            }
                        }
                    diagnostics.locate(report, command != "STRESS")
                    return {"FINISHED"}
                if command == "CHECK":
                    if not owner.is_editable:
                        raise ValueError("无法将检查结果记录到只读角色")
                    if not is_mmd and owner.type == "MESH" and owner.select_get():
                        from . import part_review

                        report = diagnostics.generic(owner, part_review.selection(owner), progress=progress)
                    else:
                        report = diagnostics.check(owner.name, detailed=True, progress=progress)
                elif command == "FINISH":
                    report = assistant.finish(owner.name, progress=progress)
                elif not is_mmd and command in ("FIX", "SEAMS"):
                    report = diagnostics.generic_fix(
                        owner, meshes, repair=command == "FIX", seams=command == "SEAMS"
                    )
                elif command == "COMPARE":
                    applied = assistant.compare_weights(owner)
                    try:
                        report = diagnostics.check(owner.name, detailed=True, progress=progress)
                    except Exception as exc:
                        report = assistant.incomplete(owner, exc)
                    report["notes"] = ["已切换至修复后" if applied else "已切换至修复前"]
                elif is_mmd and command in ("FIX", "PHYSICS", "OPTIMIZE", "SEAMS"):
                    effects = command in ("OPTIMIZE", "PHYSICS")
                    report = assistant.apply(
                        owner,
                        repair=command in ("FIX", "OPTIMIZE"),
                        seams=command in ("OPTIMIZE", "SEAMS"),
                        skirt="PROXY" if effects else "KEEP",
                        hair="SPRING" if effects else "KEEP",
                        progress=progress,
                    )
                else:
                    raise ValueError("请选中已导入的 MMD 角色")
                if is_mmd:
                    assistant.record(owner, report)
                else:
                    owner["mr_assessment"] = report["summary"]
                    owner["mr_last_check"] = json.dumps(report, ensure_ascii=False)
                progress(1.0, "已更新角色报告")
                self.report(
                    {"INFO"}, report["result"] + " · " + (report["issues"] or report["recommendations"])[0]
                )
                return {"FINISHED"}
        except Exception as exc:
            traceback.print_exc()
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}


def panel(layout, context, root):
    if staging.active:
        state = staging.active.job.state
        layout.progress(factor=state["progress"], type="BAR", text=state["label"])
        return
    active = context.active_object
    if not active:
        return
    if not root and active.type not in ("MESH", "ARMATURE"):
        return
    owner = root or (active.find_armature() if active.type == "MESH" else active) or active
    if root and "mr_settings" in root:
        clip = layout.box()
        clip.label(text="一句话动画 · 本机", icon="ACTION")
        clip.prop(root.mrmd_settings, "script_text", text="")
        _wrap(clip, "转头、眨眼、点头、摇头、歪头、鞠躬、停顿", 22)
        _button(clip, "ANIMATE", "先检查模型，再生成动作", "PLAY")
        if root.get("mr_clip_summary"):
            _wrap(clip, root["mr_clip_summary"], 21)
    box = layout.box()
    row = box.row(align=True)
    _button(row, "CHECK", "本机诊断", "VIEWZOOM")
    if root and "mr_settings" in root:
        _button(row, "FIX", "修复权重", "MOD_VERTEX_WEIGHT")
        sub = box.row(align=True)
        _button(sub, "PHYSICS", "优化裙摆和头发", "PHYSICS")
        if root.get("mr_patch"):
            _button(
                box,
                "COMPARE",
                "看修复前" if root.get("mr_patch_applied") else "回到修复后",
                "ARROW_LEFTRIGHT",
            )
        if root.get("mr_late_count"):
            _button(
                box, "SOURCE", "回到绑定副本" if root.get("mr_late_original") else "查看原件", "DUPLICATE"
            )
    elif owner.type == "MESH" and not any(m.type == "ARMATURE" for m in owner.modifiers):
        _button(box, "BIND", "选中网格 · 绑定副本", "ARMATURE_DATA")
    elif not root and owner.type == "ARMATURE":
        _button(box, "FIX", "修复少量异常权重", "MOD_VERTEX_WEIGHT")
        if owner.get("mr_patch"):
            _button(
                box,
                "COMPARE",
                "看修复前" if owner.get("mr_patch_applied") else "回到修复后",
                "ARROW_LEFTRIGHT",
            )
    if owner.type == "ARMATURE" or (root and "mr_settings" in root):
        _button(box, "FINISH", "一键整理 · 修复并复核", "CHECKMARK")
        from . import seam_weld

        if active.type == "MESH" and seam_weld.active(active):
            _button(box, "WELD", "撤回接缝连接", "LOOP_BACK")
            box.label(text="请勿单独删除接缝保护组", icon="INFO")
        elif owner.get("mr_assessment"):
            last = _read(owner)
            if last.get("weights", {}).get("seam_repairable"):
                _button(box, "SEAMS", "只修接缝权重", "MOD_VERTEX_WEIGHT")
            if active.type == "MESH" and any(
                d.get("pairs") and d["name"] == active.name for d in last.get("seams", {}).get("details", [])
            ):
                _button(box, "WELD", "连接安全断边 · 可撤回", "AUTOMERGE_ON")
    if owner.get("mr_assessment"):
        report = _read(owner)
        chars = max(
            13, min(46, int(context.region.width / (15 * max(0.65, context.preferences.system.ui_scale))) - 4)
        )
        box.label(text="上次检查  /  " + report.get("result", "已检查"), icon="INFO")
        col = box.column(align=True)
        for line in owner["mr_assessment"].splitlines():
            _wrap(col, line, chars)
        for value in report.get("issues", [])[:3] + report.get("recommendations", [])[:3]:
            _wrap(col, "· " + value, chars)
        if report.get("stress", {}).get("quality", {}).get("details"):
            _button(box, "POSE_LOCATE", "定位试姿风险面", "FACESEL")
        if report.get("stress", {}).get("combo", {}).get("details"):
            _button(box, "COMBO_0", "定位组合动作风险面", "FACESEL")
        if any(
            d.get("vertices_to_check") or d.get("faces_to_check")
            for d in report.get("geometry", {}).get("details", [])
        ):
            _button(box, "LOCATE", "定位可疑网格", "EDITMODE_HLT")
        if report.get("stress", {}).get("worst") and report["stress"]["bad_edges"]:
            _button(box, "STRESS", "定位拉伸最大的边", "EDGESEL")
        if report.get("expressions", {}).get("repairable"):
            _button(box, "MORPH_LOCATE", "定位表情误动点", "VERTEXSEL")
        arm = (
            assistant.backend.Model(owner).armature()
            if root
            else (owner if owner.type == "ARMATURE" else None)
        )
        if arm and arm.get("mr_morph_patch"):
            try:
                applied = json.loads(arm["mr_morph_patch"]).get("applied")
            except (ValueError, AttributeError, TypeError):
                applied = None
            if applied is not None:
                _button(
                    box,
                    "MORPH_UNDO" if applied else "MORPH_FIX",
                    "恢复原始表情" if applied else "重新应用表情修复",
                    "ARROW_LEFTRIGHT",
                )
        elif report.get("expressions", {}).get("repairable"):
            _button(box, "MORPH_FIX", "修复孤立表情误动点", "CHECKMARK")
        if any(d.get("vertices_to_check") for d in report.get("seams", {}).get("details", [])):
            _button(box, "GAPS", "定位分离的接缝", "VERTEXSEL")
        if report.get("health", {}).get("details"):
            _button(box, "WEIGHTS", "定位疑似串权重点", "VERTEXSEL")
    if root:
        visual_review.panel(layout, root)
    else:
        arp.panel(layout, context)
