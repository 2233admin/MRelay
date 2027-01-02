# SPDX-License-Identifier: GPL-3.0-only
"""MRelay's character workspace. Draw only, dispatch mutations on the Studio timer."""

import bpy
from slimgui import imgui as ui

from ..infheart.src.studio.gui import ime_text_input
from ..infheart.src.studio.gui.app.themes import get_theme
from . import care, motion, staging, workbench, workflow


class CharacterPage:
    def __init__(self, app):
        self.app = app
        self.tab = "character"
        self.rects = {}
        self.notice = ""
        self._draft = {}
        self._current = None
        self._part = "BOTH"
        self._level = "NORMAL"
        self._support = "AUTO"

    def dynamics(self, root, width):
        self.caption("Kawaii 动力学   /   本机骨链", True)
        info = care._parsed(root.get("mr_kawaii", "{}"))
        if "mr_kawaii" in root:
            from . import sway_action
            from .backend import Model

            try:
                enabled = not sway_action.owned(Model(root).armature(), info).mute
                counts = info["counts"]
                self.caption(
                    f"发链 {counts['hair']}  ·  裙链 {counts['skirt']}  ·  碰撞体 {info['metrics']['colliders']}"
                )
                amount = f"{info['influence']:.0%}"
                if info.get("influence_max", 0) > info["influence"] + 0.005:
                    amount += f"–{info['influence_max']:.0%}"
                self.caption(f"{info['start']}–{info['end']} 帧  ·  轨道影响 {amount}")
            except (KeyError, TypeError, ValueError, ReferenceError, AttributeError):
                self.caption("请核对骨架与 Kawaii 轨道，已保留现有数据。")
                return
            for line in info.get("notes", []):
                self.caption(line)
            self.action("KAWAII_TOGGLE", "暂停回摆 · 看原动作" if enabled else "恢复骨链回摆", True)
            if ui.tree_node("调整或撤下回摆##mmd_kawaii_reset"):
                try:
                    self.caption("改动原动作后需撤下并重新烘焙。")
                    if info.get("generated"):
                        self.caption("撤下时将恢复自动分配前的权重。")
                    self.action("KAWAII_REMOVE", "撤下 Kawaii 轨道")
                finally:
                    ui.tree_pop()
            return
        for attr, choices in (
            ("_part", [("BOTH", "全部"), ("HAIR", "仅发束"), ("SKIRT", "仅裙摆")]),
            ("_level", [("GENTLE", "轻柔"), ("NORMAL", "自然"), ("STRONG", "明显")]),
        ):
            for i, (value, label) in enumerate(choices):
                if i:
                    ui.same_line()
                if self.button("kawaii_" + value, label, getattr(self, attr) == value, width):
                    setattr(self, attr, value)
        support = "AUTO"
        if self._part != "HAIR" and root.get("mr_autobind"):
            for i, (value, label) in enumerate(
                (("AUTO", "自动判断"), ("HOOP", "虚拟裙撑"), ("BASIC", "普通裙摆"))
            ):
                if i:
                    ui.same_line()
                if self.button("kawaii_support_" + value, label, self._support == value, width):
                    self._support = value
            support = self._support
            if support != "BASIC":
                self.caption("蓬裙可使用隐形支撑，分开处理裙布与硬饰。")
        self.action("KAWAII_" + self._part + "_" + self._level + "_" + support, "烘焙回摆与身体碰撞", True)
        self.caption("优先使用预览范围，最多 720 帧。保留原动作，可暂停对比。")
        if root.get("mr_autobind") and ui.tree_node("旧版惯性回摆##mmd_legacy_swing"):
            try:
                bake = care._parsed(root.get("mr_secondary_bake", "{}"))
                if bake:
                    self.action("TOGGLE_SWING", "暂停旧版回摆" if bake["enabled"] else "恢复旧版回摆")
                    self.caption(bake["summary"])
                else:
                    self.action("SECONDARY", "仅烘焙惯性")
            finally:
                ui.tree_pop()

    def _rect(self, key):
        self.rects[key] = (ui.get_item_rect_min(), ui.get_item_rect_max())

    def button(self, key, label, primary=False, width=None, enabled=True):
        p = self.p
        # Keep a clear edge against the shell on both near-black and light themes.
        bg = p.accent if primary else tuple(0.90 * c + 0.10 * t for c, t in zip(p.surface, p.text))
        ink = (
            (0.025, 0.033, 0.047, 1)
            if primary and sum(bg[:3]) > 1.48
            else ((1, 1, 1, 1) if primary else p.text)
        )
        if not enabled:
            ink = p.text_disabled
        ui.push_style_color(ui.Col.BUTTON, bg if enabled else p.bg_base)
        ui.push_style_color(
            ui.Col.BUTTON_HOVERED,
            (p.accent_hovered if primary else p.surface_hovered) if enabled else p.bg_base,
        )
        ui.push_style_color(ui.Col.BUTTON_ACTIVE, p.accent_active if enabled else p.bg_base)
        ui.push_style_color(ui.Col.TEXT, ink)
        try:
            clicked = ui.button(
                label + "##mmd_" + key, (max(1.0, width or ui.get_content_region_avail()[0]), self.h)
            )
            self._rect(key)
        finally:
            ui.pop_style_color(4)
        return enabled and clicked

    def action(self, key, label, primary=False, enabled=True, script=None):
        if self.button(key, label, primary, enabled=enabled):
            self.notice = ""
            workbench._launch(self, key, self.uid, inline=True, script=script)

    def caption(self, value, accent=False):
        ui.push_style_color(ui.Col.TEXT, self.p.accent if accent else self.p.text_muted)
        try:
            ui.text_wrapped(str(value))
        finally:
            ui.pop_style_color()

    def report(self, last):
        from .part_review import LABELS, PREVIEW

        section = last.get("recognition", {})
        quality = last.get("stress", {}).get("quality", {})
        if not (section or quality):
            return
        ui.separator()
        self.caption("上次识别   /   " + str(last.get("result", "已检查")), True)
        parts = section.get("parts", {})
        if parts:
            keys = [k for k in PREVIEW if parts.get(k)]
        else:
            keys = [
                k
                for k in ("hair", "skirt")
                if section.get("bones", {}).get(k) or (k == "skirt" and last.get("skirt_vertices"))
            ]
        if not parts or not keys:
            if section.get("summary"):
                self.caption(section["summary"])
        if keys:
            width = (ui.get_content_region_avail()[0] - 8 * (len(keys) - 1)) / len(keys)
            for n, k in enumerate(keys):
                if n:
                    ui.same_line()
                cmd = "REGION_" + k.upper()
                label = "看" + LABELS[k]
                if self.button(cmd, label, width=width):
                    workbench._launch(self, cmd, self.uid, inline=True)
                if ui.is_item_hovered():
                    amount = f" · {parts[k]:,} 个点" if parts else ""
                    ui.set_tooltip("查看" + LABELS[k] + "候选顶点" + amount)
        fit = last.get("initial_fit", {})
        hands = fit.get("fingers", {})
        if hands.get("applied"):
            self.caption(f"手指 {hands['fingers']} 根  ·  控制骨 {hands['controls']} 根")
        elif hands.get("reason"):
            self.caption(hands["reason"])
        collar = fit.get("collar", {})
        if collar.get("corrected"):
            self.caption(collar["summary"])
        follow = fit.get("hair_follow", {})
        if follow.get("applied"):
            self.caption(f"转头估算  ·  发束相交面 {follow['before']} → {follow['after']}")
        if quality:
            self.caption(quality["summary"], True)
            if quality.get("warnings"):
                self.caption(quality["warnings"][0])
            if quality.get("details"):
                self.action("POSE_LOCATE", "定位试姿风险面")
            if quality.get("skipped"):
                self.caption(quality["skipped"][0])
        combo = last.get("stress", {}).get("combo", {})
        if combo:
            self.caption(combo["summary"], True)
            rows = combo.get("details", [])
            if rows:
                self.action("COMBO_0", "定位  ·  " + rows[0]["pose"])
                if ui.tree_node("复测建议与其他部位##mmd_combo"):
                    try:
                        for line in combo.get("tips", [])[:2]:
                            self.caption(line)
                        for n, row in enumerate(rows[:6]):
                            self.caption(f"{row['region']}  ·  {row['count']} 个三角面")
                            if n:
                                self.action("COMBO_" + str(n), "定位  ·  " + row["pose"])
                        self.caption(combo["scope"])
                    finally:
                        ui.tree_pop()
            elif combo.get("skipped"):
                self.caption(combo["skipped"][0])
        hard = fit.get("rigid_parts", {})
        if hard.get("candidates"):
            self.caption(f"硬质件  ·  已修 {hard['corrected']}  /  待查 {hard['review']}")
        sim = last.get("simulation") or last.get("import_simulation") or {}
        if sim.get("tips"):
            self.caption("导入试播  ·  " + sim["tips"][0])
        if last.get("issues") and last["issues"][0] not in quality.get("warnings", []) + combo.get(
            "warnings", []
        ):
            self.caption(last["issues"][0][:110])
        visual = last.get("visual", {})
        if (
            section.get("protected")
            or section.get("sections")
            or quality.get("warnings")
            or visual.get("regions")
            or sim.get("tips")
        ):
            if ui.tree_node("查看识别依据##mmd_evidence"):
                try:
                    regions = visual.get("regions", [])
                    if regions:
                        self.caption(
                            f"{visual.get('backend', '本机')} · {len(regions)} 区 · {sum(bool(v.get('needs_zoom')) for v in regions)} 处建议放大"
                        )
                    if parts:
                        self.caption(
                            "  ·  ".join(f"{LABELS[k]} {parts[k]:,}" for k in LABELS if parts.get(k))
                        )
                    if hands.get("applied"):
                        self.caption("姿态模式选择手指控制骨，按 R X X 沿局部 X 轴弯曲。")
                    for line in sim.get("tips", [])[1:]:
                        self.caption(line)
                    for line in last.get("physics", {}).get("tips", [])[:2]:
                        self.caption(line)
                    for item in section.get("samples", [])[:3]:
                        self.caption(item["bone"] + " · " + item["reason"])
                    sections = section.get("sections", {})
                    if sections:
                        self.caption("关节截面穿过的边数，可能包含服装")
                        self.caption("  ·  ".join(k + " " + str(v["edges"]) for k, v in sections.items()))
                    for line in quality.get("warnings", [])[1:]:
                        self.caption(line)
                    for line in quality.get("tips", [])[:2]:
                        self.caption(line)
                    if quality.get("scope"):
                        self.caption(quality["scope"])
                finally:
                    ui.tree_pop()

    def draw(self):
        theme = get_theme()
        self.rects.clear()
        self.p = theme.palette
        self.h = max(38.0, ui.get_text_line_height() + 17.0)
        ui.push_style_var(ui.StyleVar.FRAME_ROUNDING, theme.radius.control)
        ui.push_style_var(ui.StyleVar.ITEM_SPACING, (8.0, 9.0))
        ui.push_style_var(ui.StyleVar.FRAME_PADDING, (9.0, 7.0))
        ui.push_style_var(ui.StyleVar.FRAME_BORDER_SIZE, 1.0)
        ui.push_style_color(ui.Col.BORDER, self.p.border)
        ui.push_style_color(ui.Col.FRAME_BG, self.p.input_area_bg)
        try:
            ui.begin_child("##MRelayCharacter", (0.0, 0.0), ui.ChildFlags.NONE)
            try:
                self._contents()
            finally:
                ui.end_child()
        finally:
            ui.pop_style_color(2)
            ui.pop_style_var(4)

    def _contents(self):
        ui.dummy((0.0, 4.0))
        width = ui.get_content_region_avail()[0]
        self.caption("MMD  角色工作台", True)
        ui.same_line(max(130.0, width - 84.0))
        if ui.small_button("设置##mmd_open"):
            self.app.settings_panel.open_unified("mmd")
        self._rect("settings")
        ctx = bpy.context
        obj = ctx.active_object
        root = motion.find_root(obj)
        self.uid = root.session_uid if root else None
        mesh = obj if obj and obj.type == "MESH" else None
        arm = mesh.find_armature() if mesh else obj if obj and obj.type == "ARMATURE" else None
        owner = root or arm or mesh
        ready = root is not None and "mr_settings" in root
        static = mesh and not root and not arm and not any(m.type == "ARMATURE" for m in mesh.modifiers)
        key = owner.session_uid if owner else None
        if self._current != key:
            self._current = key
            self.notice = ""
            if not owner or static:
                self.tab = "character"
        if staging.active:
            state = staging.active.job.state
            self.caption("本机预处理")
            ui.progress_bar(
                max(0.0, min(1.0, float(state.get("progress", 0.0)))),
                (-1.0, self.h),
                str(state.get("label", "")),
            )
            return
        if not owner:
            ui.text("选择角色，或拖入文件")
            self.caption("PMX / PMD    ·    VMD / VPD")
            self.caption("FBX / GLB / glTF / OBJ")
        else:
            ui.text_wrapped(str(owner.name)[:55])
            mode = (
                workflow.PRESETS.get(root.get("mr_mode", "MMD"), "MMD")
                if root
                else ("已有绑定" if arm else "静态网格")
            )
            self.caption(mode + (f"   /   {len(mesh.data.vertices):,} 个顶点" if mesh else ""))
        if ctx.mode != "OBJECT":
            if ctx.mode == "EDIT_MESH":
                self.caption("已进入网格编辑，核对选中位置后返回。")
            self.action("OBJECT", "回到物体模式", True)
            return
        self.action("IMPORT", "导入模型或动作", not owner)
        if not owner:
            self.caption("先在本机预处理，保留角色原有的权重和表情。")
            return
        ui.separator()
        unit = (ui.get_content_region_avail()[0] - 16.0) / 3.0
        for n, (name, label) in enumerate((("character", "角色"), ("repair", "纠错"), ("animation", "动画"))):
            if n:
                ui.same_line()
            if self.button(name, label, self.tab == name, unit):
                self.tab = name
        ui.dummy((0.0, 1.0))
        last = care._read(owner)
        if self.tab == "animation":
            if not ready:
                self.caption("请先选中 MRelay 导入或绑定的角色。")
                return
            self.caption("一句话动画   /   本机执行", True)
            value = self._draft.get(key, root.mrmd_settings.script_text)
            changed, text = ime_text_input.input_text_multiline(
                "##mmd_script_" + str(key), value, (-1.0, self.h * 2.35), ui.InputTextFlags.WORD_WRAP
            )
            self._rect("input")
            if changed:
                if len(self._draft) > 24:
                    self._draft.clear()
                self._draft[key] = text
            valid = bool(text.strip()) and len(text) <= 419
            self.caption(
                "转头、眨眼、点头、摇头、歪头、鞠躬和镜头移动"
                if len(text) <= 419
                else "本地短句最多 419 个字符"
            )
            self.action("ANIMATE", "先检查模型，再生成动作", True, valid, text)
            if root.get("mr_clip_summary"):
                self.caption(root["mr_clip_summary"], True)
            ui.separator()
            if not root.get("mr_late_original"):
                self.dynamics(root, unit)
                ui.separator()
            self.caption("当前动画   /   本机复核", True)
            self.action("CLIP_CHECK", "抽检当前动作的穿模与拉伸")
            review = care._parsed(root.get("mr_clip_check", "{}"))
            if review:
                self.caption("上次抽检   /   " + review["summary"])
                if review.get("skipped"):
                    self.caption(review["skipped"][0])
                for item in review.get("details", [])[:2]:
                    self.caption(f"第 {item['frame']} 帧  ·  {item['region']}  ·  {item['count']} 处")
            ui.separator()
            self.caption("复杂动作可交给智能体。先创建草稿，由你确认发送。")
            self.action("SCRIPT", "写入智能体草稿", False, valid, text)
        elif self.tab == "repair":
            self.action("CHECK", "本机诊断", True)
            expr = last.get("expressions", {})
            if expr.get("summary"):
                self.caption(expr["summary"])
            if root and ready:
                from . import backend

                if root.get("mr_autobind") and not root.get("mr_late_original"):
                    seed = last.get("mouth", {})
                    if seed.get("candidates"):
                        self.action("MOUTH", "创建嘴部形态键", True)
                        self.caption("微笑、嘴角下垂、轻嘟嘴。保持眼区不变。")
                    elif seed.get("summary"):
                        self.caption(seed["summary"])
                    if last.get("created_keys"):
                        self.caption("已生成  ·  " + "、".join(last["created_keys"]), True)
                        self.caption("选中脸部网格，在数据属性的形态键中调节。")
                deform = backend.Model(root).armature()
                patch = care._parsed(deform.get("mr_morph_patch", "{}")) if deform else {}
                if expr.get("repairable"):
                    self.action("MORPH_LOCATE", "定位表情误动点")
                if patch.get("applied"):
                    self.action("MORPH_UNDO", "恢复原始表情")
                elif expr.get("repairable") or "applied" in patch:
                    self.action("MORPH_FIX", "修复孤立表情误动点", True)
                if mesh:
                    if "mr_garment_fit" in mesh:
                        self.action("GARMENT_UNDO", "撤回裙摆修正")
                    else:
                        self.action("GARMENT", "检查并修正裙内层穿插")
                    if mesh.get("mr_garment_note"):
                        self.caption(mesh["mr_garment_note"])
            if arm or ready:
                self.action("FIX", "修复权重")
                if owner.get("mr_patch"):
                    self.action("COMPARE", "对比修复前后")
            hard = last.get("initial_fit", {}).get("rigid_parts", {})
            if hard.get("corrected"):
                self.action("HARD_FIXED", "查看已修正的硬质件")
            if hard.get("review"):
                self.action("HARD_REVIEW", "定位待查硬质件")
            if any(
                d.get("vertices_to_check") or d.get("faces_to_check")
                for d in last.get("geometry", {}).get("details", [])
            ):
                self.action("LOCATE", "定位可疑网格")
                if ui.tree_node("按问题查看样本##mmd_topology"):
                    try:
                        from . import mesh_health

                        totals = last["geometry"]["totals"]
                        for category in mesh_health._WARNINGS + mesh_health._REVIEW:
                            if totals.get(category):
                                self.action(
                                    "MESH_" + category,
                                    mesh_health._LABELS[category] + "  ·  " + str(totals[category]),
                                )
                    finally:
                        ui.tree_pop()
            if last.get("health", {}).get("details"):
                self.action("WEIGHTS", "定位疑似串权重点")
            if last.get("stress", {}).get("bad_edges"):
                self.action("STRESS", "定位拉伸最大的边")
            if any(d.get("vertices_to_check") for d in last.get("seams", {}).get("details", [])):
                self.action("GAPS", "定位分离的接缝")
            if mesh and (arm or ready):
                from . import seam_weld

                if seam_weld.active(mesh):
                    self.action("WELD", "撤回接缝连接")
                elif any(
                    d.get("pairs") and d["name"] == mesh.name
                    for d in last.get("seams", {}).get("details", [])
                ):
                    self.action("WELD", "连接安全断边 · 可撤回")
            if last.get("issues"):
                self.caption(str(last["issues"][0])[:120])
        else:
            if static:
                self.caption("选中同一角色的全部网格，再识别或绑定。")
                self.action("BIND", "生成 Rigify 绑定副本", True, obj.select_get())
                self.caption("适合直立的 A / T 姿势。自动创建骨架和蒙皮，保留未绑定原件。")
            self.action("CHECK", "识别部位与检查模型" if static else "本机诊断", not static)
            self.action("PREP_DRAFT", "让智能体整理角色  ·  创建草稿")
            if ready or arm:
                self.action("FINISH", "一键整理与复核")
            if ready and root.get("mr_late_count"):
                self.action("SOURCE", "查看绑定副本" if root.get("mr_late_original") else "查看未绑定原件")
            if ready and not root.get("mr_late_count") and "mr_kawaii" not in root:
                self.action("PHYSICS", "优化裙摆和头发")
                self.caption("物理重建会清除未烘焙的模拟缓存。")
            self.report(last)
            if owner.get("mr_assessment") and not last.get("recognition"):
                ui.separator()
                self.caption("上次检查   /   " + str(last.get("result", "已完成")), True)
                for line in owner["mr_assessment"].splitlines()[:3]:
                    self.caption(line[:120])
            elif last.get("weights"):
                w = last["weights"]
                self.caption(f"漏绑 {w.get('unweighted', 0)}  ·  权重和异常 {w.get('unnormalized', 0)}")
            self.action("ADVICE", "向智能体提问   ·   创建草稿")
        if self.notice:
            self.caption(self.notice)
