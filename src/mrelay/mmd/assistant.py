# SPDX-License-Identifier: GPL-3.0-only
"""Shared local character actions. No language model or network required."""

import json
from collections import Counter

import bpy

from . import backend, motion, physics, retarget, rig, studio, workflow
from .recognition import Recognition

MODES = ("KEEP", "MMD", "BLENDER", "HYBRID")
SKIRTS = ("KEEP", "PROXY", "CLOTH", "MMD", "OFF")
HAIRS = ("KEEP", "SPRING", "MMD", "DAMPED", "OFF")
KAWAII_PARTS = ("BOTH", "HAIR", "SKIRT")
KAWAII_LEVELS = ("GENTLE", "NORMAL", "STRONG")
KAWAII_SUPPORT = ("AUTO", "HOOP", "BASIC")


def resolve(name=""):
    ctx = bpy.context
    obj = ctx.view_layer.objects.get(name) if name else ctx.active_object
    root = motion.find_root(obj)
    if not root or root.name not in ctx.view_layer.objects or root.mmd_type != "ROOT":
        raise ValueError("请选中目标 MMD 角色、网格或控制器")
    if not backend.Model(root).armature():
        raise ValueError("角色缺少骨架")
    return root


def scan(root):
    model = backend.Model(root)
    arm = model.armature()
    meshes = list(model.meshes())
    opts = workflow.DEFAULTS.copy()
    opts.update(skirt="PROXY", hair="SPRING", _inspection=True)
    rec = Recognition(arm, meshes, list(model.rigidBodies()), opts)
    return arm, meshes, rec


def overview(root, arm, meshes, rec):
    weighted = rec.influenced
    if weighted is None:
        weighted = set()
        for obj in meshes:
            groups = {g.index: g.name for g in obj.vertex_groups}
            weighted.update(
                groups[g.group]
                for v in obj.data.vertices
                for g in v.groups
                if g.weight >= 0.12 and g.group in groups
            )
    counts = Counter(rec.labels.get(k) for k in weighted)
    return dict(
        name=root.name,
        mode=root.get("mr_mode", "MMD"),
        rigify=bool(root.get("mr_rig")),
        meshes=len(meshes),
        bones=len(arm.data.bones),
        vertices=sum(len(m.data.vertices) for m in meshes),
        shape_keys=sum(max(0, len(m.data.shape_keys.key_blocks) - 1) for m in meshes if m.data.shape_keys),
        hair=counts["hair"],
        skirt=counts["skirt"],
        skirt_vertices=sum(map(len, rec.extra.values())),
        rigids=sum(1 for _ in backend.Model(root).rigidBodies()),
    )


def _bake_status(root, arm, report):
    """Summarize saved passes without returning weight snapshots or changing playback."""
    for key, tag in (("kawaii", "mr_kawaii"), ("secondary", "mr_secondary_bake")):
        if tag not in root:
            continue
        try:
            saved = json.loads(root[tag])
            if not isinstance(saved, dict):
                raise ValueError
            status = {
                k: saved[k]
                for k in ("part", "level", "support", "start", "end", "enabled", "summary", "influence")
                if isinstance(saved.get(k), (str, int, float))
            }
            if key == "kawaii":
                from . import sway_action

                track = sway_action.owned(arm, saved)
                status["enabled"] = not track.mute
            report[key] = status
        except (TypeError, ValueError):
            report[key] = dict(enabled=None, summary="回摆数据或轨道已变化，请先在动画页核对")


def inspect(root, detailed=False, progress=None, *, gpu=False, snapshot=None):
    notify = progress or (lambda *_: None)
    notify(0.08, "识别网格、骨链和表情")
    arm, meshes, rec = snapshot or scan(root)
    report = overview(root, arm, meshes, rec)
    from . import seams, weight_audit

    probe = seams.Probe(arm, meshes) if detailed else None
    report["weights"] = weight_audit.inspect_weights(
        root, lambda x, s: notify(0.25 + 0.38 * x, s), seam_plans=probe.plans if probe else None
    )
    notify(0.67, "检查碰撞体与模拟缓存")
    report["physics"] = physics.diagnose(root)
    _bake_status(root, arm, report["physics"])
    if detailed:
        notify(0.75, "测量正侧面轮廓与小部件")
        from . import vision

        try:
            report["visual"] = vision.diagnose(arm, meshes, rec.labels, recognition=rec, index=rec.influenced)
        except (ValueError, ArithmeticError) as exc:
            report["visual"] = dict(regions=[], warnings=["轮廓未能测量 · " + str(exc)[:96]], backend="跳过")
    if not detailed:
        from . import diagnostics

        report["connections"] = diagnostics.connections(arm, meshes, report["weights"])
    if root.get("mr_skin_report"):
        trial = json.loads(root["mr_skin_report"])
        report["initial_fit"] = {
            k: trial.get(k)
            for k in ("pose_count", "stress_before", "stress_after", "max_influences", "needs_review")
        }
        if trial.get("parts"):
            report["initial_fit"]["parts"] = trial["parts"]
        if trial.get("hair_follow"):
            report["initial_fit"]["hair_follow"] = trial["hair_follow"]
        for section in ("fingers", "rigid_parts", "collar"):
            if trial.get(section):
                report["initial_fit"][section] = trial[section]
    if detailed:
        notify(0.88, "检查建模质量和绑定风险")
        from . import diagnostics

        diagnostics.analyze(report, arm, meshes, rec, gpu, probe)
        if root.get("mr_autobind") and not report["shape_keys"] and report["vertices"] <= 250000:
            from . import face_seed

            report["mouth"] = face_seed.inspect(meshes)
    notify(0.99, "完成本地检查")
    return report


def brief(report):
    if "physics" not in report:
        return report.get("summary", report["name"])
    w = report["weights"]
    p = report["physics"]
    passes = []
    for key, label in (("kawaii", "Kawaii 骨链"), ("secondary", "形态键回摆")):
        if key in p:
            state = {True: "启用", False: "暂停"}.get(p[key].get("enabled"), "待核对")
            passes.append(f"\n{label} · {state} · {p[key].get('summary', '')}")
    return (
        f"{report['vertices']:,} 点 · 发骨 {report['hair']} · 裙骨 {report['skirt']} · 表情键 {report['shape_keys']}"
        + f"\n漏绑 {w['unweighted']} · 权重和异常 {w['unnormalized']} · 可修 {w.get('repairable', 0)}"
        + f"\n代理 {p['proxies']} · 弹簧 {p['springs']} · 碰撞体 {p['colliders']}"
        + "".join(passes)
    )


def allow_edit(root):
    if bpy.context.mode != "OBJECT":
        raise ValueError("请先切换到物体模式")
    model = backend.Model(root)
    if "mr_settings" not in root:
        raise ValueError("该角色尚未通过 MRelay 初始化，仅支持检查")
    for obj in (root, model.armature(), *model.meshes(), root.get("mr_rig")):
        if obj and (
            not obj.is_editable
            or obj.library
            or obj.override_library
            or obj.hide_select
            or (obj.data and (obj.data.library or not obj.data.is_editable))
        ):
            raise ValueError("已保留锁定或链接对象 " + obj.name)


def _protect_kawaii(root):
    if "mr_kawaii" in root or "mr_sway_chains" in root:
        raise ValueError("已有 Kawaii 数据，不能叠加其他物理，请先在动画页核对")


def fix_weights(root, notify, *, repair=True, seams=False):
    from .weight_audit import inspect_weights

    allow_edit(root)
    changes = {}
    from .seams import Probe

    model = backend.Model(root)
    plans = Probe(model.armature(), list(model.meshes())).plans if seams else None
    result = inspect_weights(
        root, notify, write=True, capture=changes, seam_plans=plans, seams_only=not repair
    )
    if changes:
        root["mr_patch"] = json.dumps(changes, ensure_ascii=False)
        root["mr_patch_applied"] = True
    return result


def compare_weights(root):
    if root.type == "ARMATURE":
        from . import diagnostics

        _, targets, _ = diagnostics.target(root.name)
        diagnostics.allow_generic(root, targets)
    else:
        allow_edit(root)
        targets = backend.Model(root).meshes()
    applied = root.get("mr_patch_applied", True)
    patches = json.loads(root["mr_patch"])
    from .weight_audit import toggle_patch

    arm = root if root.type == "ARMATURE" else backend.Model(root).armature()
    value = toggle_patch(arm, list(targets), patches, applied)
    root["mr_patch_applied"] = value
    return value


def apply(root, *, mode="KEEP", skirt="KEEP", hair="KEEP", repair=False, seams=False, progress=None):
    notify = progress or (lambda *_: None)
    if (
        mode not in MODES
        or skirt not in SKIRTS
        or hair not in HAIRS
        or type(repair) != bool
        or type(seams) != bool
    ):
        raise ValueError("不支持的角色选项")
    allow_edit(root)
    notes = []
    notify(0.05, "检查角色与原有设置")
    settings = root.mrmd_settings
    old = json.loads(root["mr_settings"])
    requested = {k: v for k, v in (("skirt", skirt), ("hair", hair)) if v != "KEEP"}
    changes = {k: v for k, v in requested.items() if old.get(k) != v}
    if changes:
        _protect_kawaii(root)
        physics.require_rebuild_safe(root)
        if any(getattr(settings, k) != old.get(k, workflow.DEFAULTS[k]) for k in studio.PHYS + studio.FLAGS):
            raise ValueError("有未应用的物理设置，请先应用或还原")
        arm, meshes, rec = scan(root)
        for kind in list(changes):
            if changes[kind] in ("SPRING", "CLOTH", "PROXY") and not any(
                rec.mask(obj, kind) for obj in meshes
            ):
                notes.append(("裙摆" if kind == "skirt" else "头发") + "缺少可信区域，保留原状态")
                del changes[kind]
    start_mode = root.get("mr_mode", "MMD")
    fixed = 0
    previous = {k: getattr(settings, k) for k in studio.PHYS + studio.FLAGS}
    guard = None
    try:
        if mode != "KEEP" and mode != start_mode:
            from .control_guard import Controls

            guard = Controls(root)
            notify(0.18, "生成或切换本地控制器")
            if root.get("mr_rig"):
                rig.modes(root, mode)
            else:
                rig.controls(root, mode, notes)
                if root.get("mr_rig"):
                    root["mr_mode"] = mode
            if (
                mode == "BLENDER"
                and root.get("mr_rig")
                and not getattr(root["mr_rig"].animation_data, "action", None)
            ):
                retarget.transfer(root)
            guard.checkpoint()
        if changes:
            notify(0.43, "按角色范围调整碰撞与物理")
            for k, v in changes.items():
                setattr(settings, k, v)
            if changes.get("skirt") in ("PROXY", "CLOTH"):
                settings.collision = True
            notes.extend(studio.rebuild(root))
    except Exception:
        for k, v in previous.items():
            setattr(settings, k, v)
        if guard:
            guard.revert()
        raise
    seam_count = 0
    if repair or seams:
        notify(0.60, "保护原权重并定位问题")
        try:
            change = fix_weights(root, lambda x, s: notify(0.61 + 0.21 * x, s), repair=repair, seams=seams)
            fixed = change["repaired"]
            seam_count = change["seam_repaired"]
            if seams:
                notes.append(
                    f"接缝权重已对齐 {seam_count} 个顶点" if seam_count else "没有可安全对齐的接缝权重"
                )
        except Exception as exc:
            if not changes and start_mode == root.get("mr_mode"):
                raise
            notes.append("权重未更改 · " + str(exc))
    try:
        result = inspect(root, detailed=True, progress=lambda x, s: notify(0.83 + 0.16 * x, s))
    except Exception as exc:
        return incomplete(root, exc, fixed, notes)
    result.update(repaired=fixed, seam_repaired=seam_count, notes=notes)
    return result


def incomplete(root, exc, fixed=0, notes=()):
    msg = "处理已提交，复验未完成 · " + str(exc)[:140]
    return dict(
        name=root.name,
        mode=root.get("mr_mode", "ARMATURE"),
        summary=msg,
        result="需复核",
        issues=[msg],
        recommendations=["请重新运行本机诊断或撤销上次操作。"],
        notes=list(notes),
        repaired=fixed,
        incomplete=True,
    )


def record(root, report):
    status = brief(report)
    if report.get("incomplete"):
        root["mr_assessment"] = status
        root["mr_last_check"] = json.dumps(report, ensure_ascii=False)
        return status
    if report.get("comparison"):
        status += "\n" + report["comparison"]["summary"]
    if "repaired" in report:
        status += "\n本次修复 " + str(report["repaired"]) + " 个顶点"
    if report.get("initial_fit"):
        fit = report["initial_fit"]
        status += f"\n初绑 {fit['pose_count']} 姿势 · 异常边 {fit['stress_before']} → {fit['stress_after']}"
    if report.get("stress"):
        check = report["stress"]
        if check.get("quality"):
            status += "\n" + check["quality"]["summary"]
        if check.get("combo"):
            status += "\n" + check["combo"]["summary"]
        if check.get("poses"):
            status += f"\n本次 {check['backend']} · {check['poses']} 姿势 · 待查边 {check['bad_edges']}"
        if check.get("reason"):
            status += "\n" + check["reason"]
    if report.get("simulation"):
        status += "\n静置与横移 · " + report["simulation"]["summary"]
    if report.get("visual"):
        regions = report["visual"]["regions"]
        status += f"\n{report['visual'].get('backend', '本地')} · {len(regions)} 区 · 小区域 {sum(int(i['needs_zoom']) for i in regions)}"
    status += "".join(
        "\n" + str(s) for s in report.get("notes", []) + list(report["physics"].get("warnings", []))
    )
    if "geometry" in report:
        status += "\n" + report["geometry"]["summary"]
    if "expressions" in report:
        status += "\n" + report["expressions"]["summary"]
    if "seams" in report:
        status += "\n" + report["seams"]["summary"]
    if "health" in report:
        status += "\n" + report["health"]["summary"]
    from . import diagnostics

    diagnostics.suggest(report)
    root["mr_assessment"] = status
    root["mr_last_check"] = json.dumps(report, ensure_ascii=False)
    return status


def create_mouth(name):
    """Only edit the auto-rigged object, never the static source or existing keys."""
    from . import diagnostics, face_seed

    root = resolve(name)
    allow_edit(root)
    if not root.get("mr_autobind") or root.get("mr_late_original"):
        raise ValueError("请切换到 MRelay 自动绑定的角色副本")
    meshes = list(backend.Model(root).meshes())
    if any(
        o.data.shape_keys
        or not o.visible_get()
        or o.data.users != 1
        or o.data.override_library
        or len(o.users_scene) != 1
        or o.data.animation_data
        for o in meshes
    ):
        raise ValueError("请使用独立可见、没有形态键和网格动画的绑定副本")
    if sum(len(o.data.vertices) for o in meshes) > 250000:
        raise ValueError("网格过大，暂不生成嘴部表情")
    notes = []
    keys = face_seed.build(meshes, notes)
    if not keys:
        raise ValueError(notes[0] if notes else "缺少明确的嘴部结构")
    try:
        report = diagnostics.check(root.name)
        if report["shape_keys"] != len(keys):
            raise ValueError("形态键数量不符")
    except Exception:
        for o in meshes:
            if o.data.shape_keys:
                o.shape_key_clear()
        raise
    report.update(created_keys=keys, notes=notes)
    record(root, report)
    return report


def clip_check(root, frames=None):
    from . import clip_review

    scene = bpy.context.scene
    if frames is None:
        a, b = (
            (scene.frame_preview_start, scene.frame_preview_end)
            if scene.use_preview_range
            else (scene.frame_start, scene.frame_end)
        )
        frames = range(a, b + 1)
    data = clip_review.inspect(root, frames)
    data["name"] = root.name
    data["completed"] = bool(data["frames"])
    data["sample_count"] = len(data["frames"])
    data.pop("by_frame", None)
    data.pop("frames", None)
    for item in data["details"]:
        item.pop("vertices", None)
    data["details"] = data["details"][:8]
    return data


def _dispatch(name="", *, action="inspect", **kwargs):
    if action == "kawaii":
        from . import sway
        from .progress import Meter

        root = resolve(name)
        with Meter(bpy.context) as meter:
            return sway.bake(
                root,
                meter,
                kwargs.get("part", "BOTH"),
                kwargs.get("level", "NORMAL"),
                kwargs.get("support", "AUTO"),
            )
    if action == "secondary":
        from . import secondary
        from .progress import Meter

        root = resolve(name)
        _protect_kawaii(root)
        with Meter(bpy.context) as meter:
            return secondary.bake(root, meter)
    if action == "prepare":
        from . import prepare_role
        from .progress import Meter

        with Meter(bpy.context) as meter:
            return prepare_role.run(name, meter)
    if action == "mouth":
        return create_mouth(name)
    if action == "expression":
        return expression(name, **kwargs)
    if action == "animate":
        from . import animate
        from .progress import Meter

        with Meter(bpy.context) as meter:
            return animate.create(resolve(name), progress=meter, **kwargs)
    if action == "finish":
        from .progress import Meter

        with Meter(bpy.context) as meter:
            return finish(name, progress=meter, **kwargs)
    if action == "bind":
        from .diagnostics import bind

        return bind(name)
    if action == "inspect":
        from . import diagnostics

        return diagnostics.check(name, **kwargs)
    if not name:
        raise ValueError("调整前请指定检查结果中的角色名")
    if (
        action == "apply"
        and (kwargs.get("repair") or kwargs.get("seams"))
        and all(v == "KEEP" for k, v in kwargs.items() if k not in ("repair", "seams"))
    ):
        from . import diagnostics

        target, meshes, is_mmd = diagnostics.target(name)
        if not is_mmd:
            return diagnostics.generic_fix(
                target, meshes, repair=kwargs.get("repair", False), seams=kwargs.get("seams", False)
            )
    root = resolve(name)
    if action != "apply":
        raise ValueError("未知角色操作")
    if not any(v not in ("KEEP", False) for v in kwargs.values()):
        raise ValueError("请指定要调整的部位")
    from .progress import Meter

    with Meter(bpy.context) as progress:
        report = apply(root, progress=progress, **kwargs)
        record(root, report)
        progress(1.0, "角色处理完成")
    return report


# Carry Python values through an opaque, single-use handle. Blender owns the undo entry.
_pending = {}


class MRELAY_OT_mmd_agent_task(bpy.types.Operator):
    bl_idname = "mrelay.mmd_agent_task"
    bl_label = "MRelay • 角色调整"
    bl_options = {"INTERNAL", "UNDO"}
    ticket: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        slot = _pending.pop(self.ticket, None)
        if not slot:
            return {"CANCELLED"}
        try:
            slot["report"] = _dispatch(slot["name"], action=slot["action"], **slot["kwargs"])
        except Exception as exc:
            slot["error"] = exc
            return {"CANCELLED"}
        return {"FINISHED"}


def _for_chat(report):
    # Keep actionable locations and counts, without sending vertex lists or diagnostic overlays.
    def small(value, key=""):
        if isinstance(value, dict):
            return {
                k: small(v, k)
                for k, v in value.items()
                if k
                not in {
                    "vertices_to_check",
                    "faces_to_check",
                    "samples",
                    "triangles",
                    "signature",
                    "dots",
                    "pixels",
                    "image",
                    "mask",
                    "thumbnail",
                }
            }
        if isinstance(value, (list, tuple)):
            if key == "vertices":
                return []
            return [small(v) for v in value[: 12 if key == "beats" else 5]]
        return value

    return small(report)


def dispatch(name="", *, action="inspect", **kwargs):
    from . import staging

    if action == "inspect":
        if set(kwargs) - {"detailed"}:
            raise ValueError("不支持的诊断选项")
        return _for_chat(_dispatch(name, action=action, **kwargs))
    if (
        not isinstance(name, str)
        or not name.strip()
        or action
        not in (
            "apply",
            "bind",
            "finish",
            "animate",
            "expression",
            "mouth",
            "prepare",
            "secondary",
            "clip_check",
            "kawaii",
        )
    ):
        raise ValueError("请指定角色和操作")
    if staging.active or bpy.context.mode != "OBJECT":
        raise ValueError("请等导入完成并切回物体模式")
    fields = {
        "mouth": set(),
        "expression": {"restore"},
        "animate": {"beats", "seconds", "camera", "repair"},
        "finish": {"mode", "dynamics"},
        "bind": set(),
        "apply": {"mode", "skirt", "hair", "repair", "seams"},
    }
    fields["prepare"] = set()
    fields["secondary"] = fields["clip_check"] = set()
    fields["kawaii"] = {"part", "level", "support"}
    if set(kwargs) - fields[action]:
        raise ValueError("不支持的角色参数")
    if action == "kawaii" and (
        kwargs.get("part", "BOTH") not in KAWAII_PARTS
        or kwargs.get("level", "NORMAL") not in KAWAII_LEVELS
        or kwargs.get("support", "AUTO") not in KAWAII_SUPPORT
    ):
        raise ValueError("不支持的回摆范围、力度或裙撑选项")
    if action == "clip_check":
        return _for_chat(clip_check(resolve(name)))
    if any(type(kwargs.get(key, False)) != bool for key in ("repair", "seams")):
        raise ValueError("修复选项必须为布尔值")
    import uuid

    ticket = uuid.uuid4().hex
    slot = _pending[ticket] = dict(name=name, action=action, kwargs=kwargs)
    try:
        outcome = bpy.ops.mrelay.mmd_agent_task(ticket=ticket)
        if "error" in slot:
            raise slot["error"]
        if "FINISHED" not in outcome:
            raise RuntimeError("角色处理已取消")
        return _for_chat(slot["report"])
    finally:
        _pending.pop(ticket, None)


def _quality(r):
    w = r.get("weights", {})
    quality = r.get("stress", {}).get("quality", {})
    counts = quality.get("counts", {})
    return dict(
        missing=w.get("unweighted", 0),
        drift=w.get("unnormalized", 0),
        contacts=counts.get("contact", 0),
        collapsed=counts.get("collapse", 0),
        expanded=counts.get("stretch", 0),
        surface_poses=quality.get("poses", 0),
        contact_tests=quality.get("contact_tests", 0),
        gaps=r.get("seams", {}).get("pose_gaps", 0),
        stretch=r.get("stress", {}).get("bad_edges", 0),
        poses=r.get("stress", {}).get("poses", 0),
        shapes=r.get("shape_keys", 0),
        risk=sum(x.get("count", 0) for x in r.get("health", {}).get("details", [])),
    )


def _combo_regressed(before, after):
    # A reduction in left-side contacts must not hide new right-side defects.
    old = before.get("stress", {}).get("combo", {}).get("by_pose", {})
    new = after.get("stress", {}).get("combo", {}).get("by_pose", {})
    for key, ref in old.items():
        row = new.get(key)
        if not row or (ref.get("contact_tested") and not row.get("contact_tested")):
            return True
        for metric in ("contact", "stretch", "collapse", "novel_contact"):
            if ref.get(metric) is not None and (row.get(metric) is None or row[metric] > ref[metric]):
                return True
    return False


def finish(name, *, dynamics=False, mode="KEEP", progress=None):
    """One inspected role. Retest the same poses and reject a worse weight pass."""
    from . import diagnostics

    if mode not in MODES or type(dynamics) != bool:
        raise ValueError("整理参数无效")
    notify = progress or (lambda *_: None)
    owner, meshes, is_mmd = diagnostics.target(name)
    if not is_mmd and owner.type == "MESH":
        raise ValueError("未绑定的网格请先用「创建绑定副本」")
    if not is_mmd and (dynamics or mode != "KEEP"):
        raise ValueError("普通绑定保持原控制器，仅支持网格与蒙皮检查修复")
    before = diagnostics.check(name, detailed=True, progress=lambda v, s: notify(0.31 * v, s))
    if is_mmd:
        allow_edit(owner)
    else:
        diagnostics.allow_generic(owner, meshes)
    why = []
    if before.get("connections", {}).get("warnings"):
        why.append("请先检查骨架连接")
    if before["geometry"]["totals"]["invalid_vertices"]:
        why.append("网格坐标无效")
    if before["weights"].get("invalid"):
        why.append("权重含有无效数值")
    blocked = bool(why)
    if dynamics and (
        before["geometry"]["totals"]["degenerate_faces"] or before["geometry"]["totals"]["multi_face_edges"]
    ):
        dynamics = False
        why.append("网格有退化面或多面共边，保留现有物理")
    old_patch = {k: owner.get(k) for k in ("mr_patch", "mr_patch_applied")}
    fixed = bool(before["weights"]["repairable"])
    if blocked or not (fixed or dynamics or mode != "KEEP"):
        after = before.copy()
        after["repaired"] = 0
        if not why:
            why.append("未发现可安全自动修复的权重点，保留现状")
    elif is_mmd:
        after = apply(
            owner,
            repair=fixed,
            seams=fixed,
            mode=mode,
            skirt="PROXY" if dynamics else "KEEP",
            hair="SPRING" if dynamics else "KEEP",
            progress=lambda v, s: notify(0.32 + 0.64 * v, s),
        )
    else:
        notify(0.5, "修复受支持的蒙皮与接缝")
        after = diagnostics.generic_fix(owner, meshes, repair=True, seams=True)
    proposed = _quality(after)
    baseline = _quality(before)
    rollback = False
    if after.get("repaired") and (
        after.get("incomplete")
        or proposed["poses"] < baseline["poses"]
        or _combo_regressed(before, after)
        or proposed["shapes"] != baseline["shapes"]
        or any(proposed[k] < baseline[k] for k in ("surface_poses", "contact_tests"))
        or any(
            proposed[k] > baseline[k]
            for k in ("missing", "drift", "gaps", "stretch", "risk", "contacts", "collapsed", "expanded")
        )
    ):
        notify(0.96, "复核发现退化，回退本次权重")
        try:
            compare_weights(owner)
            rollback = True
            for k, v in old_patch.items():
                if v is None:
                    owner.pop(k, None)
                else:
                    owner[k] = v
            notes = after.get("notes", [])
            after = diagnostics.check(owner.name, detailed=True)
            after.update(repaired=0, seam_repaired=0, notes=notes)
            why.append("复核未通过，已退回本次权重变更")
        except Exception as exc:
            after = incomplete(owner, exc)
            why.append("回退后请检查角色，必要时撤销本次整理" if rollback else "无法回退权重，请撤销本次整理")
    end = _quality(after)
    summary = (
        f"漏绑 {baseline['missing']} → {end['missing']} · 分离 {baseline['gaps']} → {end['gaps']}"
        f" · 待查边 {baseline['stretch']} → {end['stretch']}"
    )
    if after.get("incomplete"):
        summary = "未完成复核，请检查本次变更"
    elif not end["poses"]:
        summary = f"漏绑 {baseline['missing']} → {end['missing']} · 未覆盖试姿"
    after["comparison"] = dict(
        before=baseline, proposed=proposed, after=end, rollback=rollback, summary=summary
    )
    after["notes"] = list(after.get("notes", [])) + why
    if is_mmd:
        record(owner, after)
    else:
        after["summary"] += "\n" + summary + "".join("\n" + s for s in why)
        owner["mr_assessment"] = after["summary"]
        owner["mr_last_check"] = json.dumps(after, ensure_ascii=False)
    notify(1.0, "整理完成，查看修复对比")
    return after


def expression(name, *, restore=False):
    from . import diagnostics, morph_health, seam_weld

    if type(restore) != bool:
        raise ValueError("无效的恢复选项")
    owner, meshes, is_mmd = diagnostics.target(name)
    if is_mmd:
        allow_edit(owner)
        model = backend.Model(owner)
        arm = model.armature()
        meshes = list(model.meshes())
    else:
        diagnostics.allow_generic(owner, meshes)
        arm = owner
    if any(seam_weld.active(obj) for obj in meshes):
        raise ValueError("请先撤回接缝连接，以便独立校验表情位移")
    applied = morph_health.has_patch(arm) and json.loads(arm["mr_morph_patch"]).get("applied")
    if bool(applied) != restore:
        raise ValueError("当前已是目标状态，未重复修改表情")
    note = morph_health.toggle(arm, meshes)
    try:
        result = diagnostics.check(name)
    except Exception as exc:
        result = incomplete(owner, exc)
    result["notes"] = [note]
    if is_mmd:
        record(owner, result)
    else:
        result["summary"] += "\n" + note
        owner["mr_assessment"] = result["summary"]
        owner["mr_last_check"] = json.dumps(result, ensure_ascii=False)
    return result
