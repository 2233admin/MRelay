# SPDX-License-Identifier: GPL-3.0-only
"""MMD in Studio's native settings surface. Scene edits always run outside ImGui draw."""

import json
from functools import lru_cache

import bpy

from . import motion, workflow

_cache = None


def invalidate():
    global _cache
    _cache = None
    _summary.cache_clear()


def _read():
    global _cache
    if _cache is None:
        from . import prefs

        _cache = prefs()
    return _cache.copy()


def _set(name, value):
    from . import save

    current = _read()
    if name == "mode":
        current["wait_ai"] = value == "PREP"
        if value != "PREP":
            workflow.preset(current, value)
    else:
        current[name] = value
    save(current)


def _view(ctx):
    if not ctx or not ctx.window or not ctx.area or ctx.area.type != "VIEW_3D":
        return None
    if not ctx.region or ctx.region.type != "WINDOW":
        return None
    return ctx.window.as_pointer(), ctx.area.as_pointer(), ctx.region.as_pointer()


def _target(ctx, kind):
    scene = (ctx.scene.session_uid, ctx.view_layer.as_pointer(), ctx.mode)
    if kind == "IMPORT":
        return scene
    obj = ctx.active_object
    if not obj:
        return None
    root = motion.find_root(obj)
    selected = tuple(sorted(o.session_uid for o in ctx.selected_objects))
    arm = obj.find_armature() if obj.type == "MESH" else None
    if kind == "BIND" and (obj.session_uid not in selected or arm or obj.type != "MESH"):
        return None
    return (
        scene,
        obj.session_uid,
        getattr(root, "session_uid", None),
        getattr(arm, "session_uid", None),
        selected,
    )


def _launch(panel, kind, uid=None, *, inline=False, script=None):
    from slimgui import imgui

    from . import staging

    app = panel.app
    view = _view(bpy.context)
    target = _target(bpy.context, kind)
    if not view or not target or staging.active:
        return

    def start(context):
        try:
            if (
                not context
                or app.should_exit()
                or app.is_closed()
                or staging.active
                or not app.is_owned_context(context)
                or _view(context) != view
            ):
                return
            window, area, region = context.window, context.area, context.region
        except (AttributeError, ReferenceError, RuntimeError):
            return
        # The scheduled TIMER may arrive over another editor. Pin all three
        # pointers, then validate the live selection before dispatching.
        with bpy.context.temp_override(window=window, area=area, region=region):
            if _target(bpy.context, kind) != target:
                return
            root = motion.find_root(bpy.context.active_object)
            if uid is not None and (not root or root.session_uid != uid):
                return
            if inline and app.active_panel.value != "mmd_character":
                return
            if kind == "ADVICE":
                from .diagnostics import prompt

                app.agent_panel.open_scene_draft(prompt(), ())
            elif kind == "PREP_DRAFT":
                app.agent_panel.open_scene_draft(
                    "请加载 mmd-character，先详细检查当前选中的单个角色，再调用 prepare_mmd_character 整理到可做动画。"
                    "无骨人形生成绑定副本，已有绑定仅做保守修复。报告手指、硬质件、组合试姿和遗留风险。"
                    "保留表情、动作和物理。不要上传素材或调用付费生成工具。",
                    (),
                )
            elif kind == "SCRIPT":
                goal = (
                    (script or "制作一段 5 秒的可编辑动画。角色向左看，点头两次，镜头缓慢推进")
                    .strip()
                    .rstrip("。")
                )
                app.agent_panel.open_scene_draft(
                    "请加载 mmd-character，先检查并整理选中的角色，保留已有动画和表情。"
                    + goal
                    + "。检查动作和取景，不上传素材，不调用付费服务。",
                    (),
                )
            elif kind == "IMPORT":
                bpy.ops.mrelay.mmd_import("INVOKE_DEFAULT", ask=True)
            elif kind == "OBJECT":
                if bpy.ops.object.mode_set.poll():
                    bpy.ops.object.mode_set(mode="OBJECT")
            elif kind == "ARP":
                if bpy.ops.mrelay.arp_skin.poll():
                    bpy.ops.mrelay.arp_skin(repair=False)
            elif bpy.ops.mrelay.mmd_care.poll():
                if kind == "ANIMATE" and script is not None:
                    if not root or not script.strip() or len(script) > 419:
                        return
                    root.mrmd_settings.script_text = script
                result = bpy.ops.mrelay.mmd_care(command=kind)
                if inline:
                    panel.notice = "" if "FINISHED" in result else "未执行，请查看 Blender 状态栏提示"

    if not inline:
        panel._unified_open = False
        imgui.close_current_popup()
    app.schedule_action(start)


@lru_cache(maxsize=2)
def _summary(raw):
    """Keep expensive report parsing out of repeated ImGui frames."""
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            return ()
        rows = []

        def row(title, description, value=""):
            text = " ".join(str(description).split())
            if text:
                rows.append((title, text[:160], str(value)[:48]))

        def first(items):
            return items[0] if isinstance(items, list) and items else None

        issue = first(data.get("issues"))
        advice = first(data.get("recommendations"))
        health = first(data.get("health", {}).get("details"))
        stress = data.get("stress", {})
        edge = stress.get("worst") if stress.get("bad_edges") else None
        geometry = data.get("geometry", {})
        mesh = next((d for d in geometry.get("details", []) if d.get("priority_label")), None)
        if issue:
            row("上次检查", issue, data.get("result", "需复核"))
        elif data.get("result"):
            row("上次检查", geometry.get("summary") or "诊断记录仅对应上次检查时的模型", data["result"])
        if health:
            row("疑似串权重", f"「{health['bone']}」影响了 {health['count']} 个点", health["region"])
        if edge:
            from .diagnostics import joint

            row("拉伸最大", f"{edge['mesh']} · 第 {edge['edge']} 号边", joint(edge["joint"]))
        if data.get("seams", {}).get("pairs"):
            row("接缝", data["seams"]["summary"])
        if data.get("comparison"):
            row("修复对比", data["comparison"]["summary"])
        if mesh:
            row("网格部位", mesh["name"], mesh["priority_label"])
        if advice:
            row("建议", advice)
        return tuple(rows)
    except (ValueError, TypeError, AttributeError, KeyError, RecursionError):
        return ()


def _assessment(info, owner):
    if not hasattr(owner, "get"):
        return
    raw = owner.get("mr_last_check", "")
    rows = _summary(raw) if isinstance(raw, str) and raw else ()
    lines = str(owner.get("mr_assessment", "")).splitlines()
    if lines:
        info("mmd_overview", "模型概况", lines[0][:160], "")
    if not rows:
        rows = [("上次检查", line[:160], "") for line in lines[1:3]]
    for i, (title, text, value) in enumerate(rows):
        info("mmd_stat_" + str(i), title, text, value)


def draw_settings(panel):
    from . import arp, staging

    cur = _read()
    heading = panel._draw_settings_heading
    action = panel._draw_action_row
    info = panel._draw_readonly_row
    root = motion.find_root(bpy.context.active_object)
    heading("MMD 角色", "本地预处理与自动纠错")
    if staging.active:
        state = staging.active.job.state
        info(
            "mmd_status", "后台任务", state.get("label", ""), str(round(100 * state.get("progress", 0))) + "%"
        )
    else:
        action(
            "mmd_import",
            "导入角色",
            "PMX、PMD、OBJ、FBX、GLB、glTF 及 VMD、VPD",
            "选择文件",
            lambda: _launch(panel, "IMPORT"),
        )
    obj = bpy.context.active_object
    if not staging.active and (root or getattr(obj, "type", None) in ("MESH", "ARMATURE")):
        action(
            "mmd_advice",
            "让智能体给建议",
            "生成可编辑的诊断请求。由你确认发送，不附带模型或图片。",
            "写入聊天草稿",
            lambda: _launch(panel, "ADVICE"),
        )
    if root and root.mmd_type == "ROOT":
        uid = root.session_uid
        mode = workflow.PRESETS.get(root.get("mr_mode", "MMD"), "MMD")
        info("mmd_current", "当前角色", root.name, mode)
        _assessment(info, root)
        if not staging.active:
            action(
                "mmd_check",
                "角色诊断",
                "本机分析头发、裙摆、表情和蒙皮，不发送模型。",
                "重新检查",
                lambda: _launch(panel, "CHECK", uid),
            )
            if "mr_settings" in root:
                action(
                    "mmd_script",
                    "一句话动画",
                    "写好动作和镜头要求后由你发送。短句也能在 MMD Studio 直接本机执行。",
                    "写入聊天草稿",
                    lambda: _launch(panel, "SCRIPT", uid),
                )
                action(
                    "mmd_finish",
                    "整理角色",
                    "本机检查、修复权重和安全接缝、试姿复核。保持已有动作、材质和物理。",
                    "一键整理",
                    lambda: _launch(panel, "FINISH", uid),
                )
                action(
                    "mmd_care",
                    "保守纠错",
                    "只处理有可靠依据的漏绑点与权重和偏差。",
                    "修复权重",
                    lambda: _launch(panel, "FIX", uid),
                )
                action(
                    "mmd_dynamics",
                    "裙摆和头发",
                    "识别到的裙摆使用贴合代理，发束使用弹簧。重置未烘焙模拟。",
                    "优化物理",
                    lambda: _launch(panel, "PHYSICS", uid),
                )
    elif not staging.active and arp.find_targets(bpy.context):
        _assessment(info, obj.find_armature() if getattr(obj, "type", None) == "MESH" else obj)
        action(
            "mmd_arp",
            "Auto-Rig Pro",
            "检查现有 ARP 绑定，保留作者的控制器。",
            "检查蒙皮",
            lambda: _launch(panel, "ARP"),
        )
    elif getattr(obj, "type", None) in ("ARMATURE", "MESH") and not staging.active:
        arm = obj.find_armature() if obj.type == "MESH" else obj
        _assessment(info, arm or obj)
        action(
            "mmd_geometry",
            "网格与绑定",
            "检查建模质量、权重和关节风险。",
            "本机诊断",
            lambda: _launch(panel, "CHECK"),
        )
        if obj.type == "MESH" and not arm and not any(m.type == "ARMATURE" for m in obj.modifiers):
            action(
                "mmd_bind",
                "创建绑定副本",
                "处理选中的静态网格，绑定成功后隐藏原件。",
                "本地绑定",
                lambda: _launch(panel, "BIND"),
            )
    elif not staging.active:
        info(
            "mmd_start",
            "任务交接",
            "导入后向智能体描述想改的部位，或在 MMD Studio 中直接操作。",
            "等待选择角色",
        )
    heading("拖入与绑定", "只在本机处理。保留形态键和已有角色绑定。")

    def choice(key, title, description, choices, value, fn):
        panel._draw_compact_choice_row(
            "mrmd_" + key,
            title,
            description,
            choices,
            current=value,
            on_change=fn,
            control_width=355,
            wrap_when_crowded=True,
        )

    def toggle(key, title, description, no="关闭", yes="开启"):
        choice(
            key,
            title,
            description,
            [("off", no, ""), ("on", yes, "")],
            "on" if cur[key] else "off",
            lambda v: _set(key, v == "on"),
        )

    choice(
        "mode",
        "MMD 默认方案",
        "预处理后即可向智能体提需求。Blender 和混合模式使用 Rigify。",
        [("PREP", "预处理", ""), ("MMD", "原生", ""), ("HYBRID", "混合", ""), ("BLENDER", "Blender", "")],
        "PREP" if cur["wait_ai"] else cur["mode"],
        lambda v: _set("mode", v),
    )
    toggle("remember", "拖入时的选择", "也可随时从侧栏重新选方案。", "每次询问", "沿用设置")
    toggle(
        "seam_fix",
        "接缝修复",
        "直接导入 Blender 或混合绑定并保留原权重时，自动对齐可信接缝的小偏差。预处理与 MMD 原生只检查。",
    )
    toggle("detail", "精细检查", "运行本机轮廓分析和数值试姿。关闭后仍执行基础检查。")
    toggle("trial", "试播物理", "新建裙摆或弹簧后，用隔离副本检查静置、移动与回稳。")
    heading("任务显示", "进度与视口配色跟随当前 MRelay 主题。")
    toggle("compact", "进度卡", "工作时可随时折叠或展开。", "展开", "精简")
    toggle("motion_fx", "扫描动效", "关闭后使用静态轮廓与实时进度。")
    info(
        "mmd_offline",
        "视觉复核",
        "只有在 MMD Studio 中主动发送分区图才会请求视觉服务，可能计费。",
        "默认仅本机",
    )
