# SPDX-License-Identifier: GPL-3.0-only
"""A shared, local triage report for existing armatures, unrigged meshes and MMD."""

import json

import bpy

from . import arp, motion, strain, weight_audit
from . import assistant as api

JOINTS = {"upper_arm": "抬臂", "forearm": "屈肘", "thigh": "抬腿", "shin": "屈膝"}


def joint(key):
    role, _, side = key.partition(".")
    return ("左侧" if side == "L" else "右侧" if side == "R" else "") + JOINTS.get(role, role)


def connections(arm, meshes, weights):
    """A weight map can look clean even when the rig cannot use it."""
    warnings = []
    tips = []

    def alert(message, advice):
        warnings.append(message)
        if advice not in tips:
            tips.append(advice)

    if arm and not meshes:
        alert("没有找到由此骨架驱动的网格", "先核对骨架修改器的目标和网格所属视图层。不要直接再建一套骨架。")
    if arm and arm.data.pose_position == "REST":
        alert("骨架正在显示静止姿势", "若动作没有变化，请先检查是否需要切换为姿态位置。")
    by_name = {d["name"]: d for d in weights.get("details", [])}
    for mesh in meshes:
        mods = [m for m in mesh.modifiers if m.type == "ARMATURE"]
        if any(m.object is None for m in mods):
            alert(mesh.name + " · 骨架修改器缺少目标", "找回原骨架并检查顶点组名称，避免丢弃原有蒙皮。")
        if not arm:
            continue
        if mesh.parent_type == "BONE":
            continue
        if not mods:
            alert(
                mesh.name + " · 只有父子关系，未找到蒙皮修改器", "检查该部件是否应跟随单根骨骼或随身体变形。"
            )
            continue
        if len({m.object for m in mods if m.object}) > 1:
            alert(mesh.name + " · 同时关联多个骨架", "核对每个修改器的用途和影响范围，暂时保留原绑定。")
        own = [m for m in mods if m.object == arm]
        if not own:
            continue
        if not any(m.show_viewport for m in own):
            alert(mesh.name + " · 视图中未启用骨架变形", "先检查修改器的显示状态和渲染开关，再判断权重。")
        elif not any(m.show_render for m in own):
            alert(mesh.name + " · 渲染时未启用骨架变形", "核对视图与渲染的修改器开关。")
        row = by_name.get(mesh.name, {})
        if (
            row.get("vertices")
            and row["unweighted"] == row["vertices"]
            and not any(m.use_bone_envelopes for m in own)
        ):
            alert(
                mesh.name + " · 没有有效变形权重",
                "先核对骨骼名称、变形开关和顶点组映射。整片缺失时不要局部补点。",
            )
        if not any(m.use_vertex_groups or m.use_bone_envelopes for m in own):
            alert(mesh.name + " · 骨架修改器没有启用变形方式", "检查顶点组或骨骼封套开关。")
    return dict(warnings=warnings, tips=tips)


def analyze(report, arm, meshes, rec=None, gpu=False, probe=None):
    from . import mesh_health, part_review

    report["connections"] = connections(arm, meshes, report.get("weights", {}))
    report["geometry"] = mesh_health.inspect(meshes)
    if arm:
        from . import bind_health, morph_health

        report["expressions"] = morph_health.inspect(arm, meshes)
        report["health"] = bind_health.inspect(arm, meshes, rec)
        report["stress"] = strain.evaluate(arm, meshes, accelerate=gpu, probe=probe, recognition=rec)
        if rec is not None:
            region = report["recognition"] = part_review.mapped(rec)
            region["sections"] = part_review.joint_sections(arm, meshes, rec.body)
            parts = report.get("initial_fit", {}).get("parts")
            if parts:
                region.update(
                    parts=parts, source="autobind", summary=part_review.describe(parts) or "已识别身体分区"
                )
    elif not report["geometry"]["totals"].get("invalid_vertices"):
        report["recognition"] = part_review.unbound(meshes)
    if probe is not None:
        report["seams"] = probe.summary()
    suggest(report)


def suggest(report):
    tips = []
    flags = []
    w = report.get("weights", {})
    if w.get("repairable", 0):
        tips.append(f"可安全尝试修复 {w['repairable']} 个点，完成后对比原权重。")
    if w.get("unweighted", 0) + w.get("unnormalized", 0) > w.get("repairable", 0):
        tips.append("有缺失或异常权重无法安全补齐，先检查锁定组和独立配件。")
    if w.get("invalid"):
        flags.append("存在无效权重，请检查变形组")
    if w.get("over_limit"):
        tips.append("部分点受四根以上骨骼影响，导出前核对目标格式。")
    for key in (
        "connections",
        "recognition",
        "health",
        "seams",
        "physics",
        "simulation",
        "geometry",
        "visual",
        "expressions",
    ):
        section = report.get(key, {})
        flags.extend(section.get("warnings", []))
        if key != "expressions" or section.get("repairable"):
            tips.extend(section.get("tips", []))
    stress = report.get("stress", {})
    quality = stress.get("quality", {})
    combo = stress.get("combo", {})
    flags.extend(combo.get("warnings", []))
    tips.extend(combo.get("tips", []))
    parts = report.get("initial_fit", {}).get("rigid_parts", {})
    if parts.get("review"):
        flags.append(parts["summary"])
    tips.extend(parts.get("tips", []))
    flags.extend(quality.get("warnings", []))
    tips.extend(quality.get("tips", []))
    if quality.get("skipped"):
        tips.append("试姿范围有限 · " + quality["skipped"][0])
    if stress.get("reason"):
        tips.append(stress["reason"] + "，未完成全部试姿。")
    worst = stress.get("worst", {})
    if stress.get("bad_edges") and worst and worst["strain"] > 0.55:
        label = joint(worst["joint"])
        tips.insert(0, label + f"时拉伸变化最大，先看第 {worst['edge']} 号边及周围的权重过渡。")
    if report.get("initial_fit", {}).get("needs_review"):
        flags.append("初绑后仍存在较明显拉伸，需要检查肘膝和衣物")
    if w.get("needs_review"):
        flags.append("蒙皮有待复核项")
    if (
        report.get("mode") == "STATIC"
        and report.get("recognition", {}).get("ready")
        and not report.get("connections", {}).get("warnings")
    ):
        tips.append("确认是单个直立人形后，可以在副本上生成 Rigify。")
    geometry = report.get("geometry", {}).get("totals", {})
    if (
        geometry.get("duplicate_faces")
        or geometry.get("degenerate_faces")
        or geometry.get("zero_length_edges")
    ):
        tips.insert(0, "定位重复面、退化面和零长度边。它们可能影响布料求解，请在副本中核对形态键后再清理。")
    if report.get("health", {}).get("tips") and report["health"].get("details"):
        tips.insert(0, report["health"]["tips"][0])
    if report.get("expressions", {}).get("repairable"):
        tips.insert(0, report["expressions"]["tips"][0])
    if w.get("seam_repairable"):
        tips.insert(0, f"可对齐 {w['seam_repairable']} 个接缝顶点的权重，保留 UV 与形态键。")
    if report.get("connections", {}).get("tips"):
        tips.insert(0, report["connections"]["tips"][0])
    if geometry.get("invalid_vertices"):
        tips.insert(0, "存在无效坐标，建议先检查源文件和导出设置，再进行绑定或模拟。")
    if report.get("simulation"):
        report["simulation"]["scope"] = "仅在导入副本上静置和横移，未测试屈膝或舞蹈穿插。"
        if report.get("physics", {}).get("cloth"):
            tips.append("试播只测静置与横移。深屈膝或大步动作需单独检查裙摆和大腿是否穿插。")
    if any("暂停" in str(m) for m in report.get("notes", [])):
        flags.append("场景刚体世界已暂停，原生刚体不会播放。")
    if report.get("skirt") and not report.get("physics", {}).get("cloth"):
        tips.append("如需布料效果，可先用贴合裙面的代理试播。")
    if report.get("simulation", {}).get("status") == "review":
        flags.append(report["simulation"]["summary"])

    if "geometry" not in report:
        tips.append("当前只做了基础检查，建模质量和关节拉伸需要精细检查。")
    if not flags and not tips:
        tips.append("当前检查未发现明显异常，建议保留现状。")
    report["issues"] = list(dict.fromkeys(flags))
    report["recommendations"] = list(dict.fromkeys(tips))
    if not tips:
        report["recommendations"] = ["先定位报告中的异常，再决定是否修改。"]
    report["result"] = (
        "需复核" if flags else ("建议检查" if w.get("repairable") or stress.get("bad_edges") else "已检查")
    )
    return report


def target(name=""):
    ctx = bpy.context
    active = ctx.view_layer.objects.get(name) if name else ctx.active_object
    if not active:
        raise ValueError("请先选中网格或角色骨架")
    root = motion.find_root(active)
    if root and root.mmd_type == "ROOT":
        return root, [], True
    if active.type not in ("MESH", "ARMATURE"):
        raise ValueError("请选择网格或骨架")
    arm = active if active.type == "ARMATURE" else active.find_armature()
    if not arm:
        return active, [active], False
    meshes = [
        o
        for o in ctx.view_layer.objects
        if o.type == "MESH" and o.find_armature() == arm and not o.get("mr_owner")
    ]
    return arm, meshes, False


def generic(owner, meshes, *, detailed=True, progress=None, gpu=False):
    cb = progress or (lambda *_: None)
    arm = owner if owner.type == "ARMATURE" else None
    report = {
        "name": owner.name,
        "mode": "STATIC" if not arm else "ARP" if arp.inspect_rig(arm)["is_arp"] else "ARMATURE",
        "meshes": len(meshes),
        "vertices": sum(len(m.data.vertices) for m in meshes),
    }
    cb(0.18, "检查模型结构")
    from .seams import Probe

    probe = Probe(arm, meshes) if detailed else None
    summary = f"{report['meshes']} 个网格 · {report['vertices']:,} 个点"
    if arm:
        report["weights"] = w = weight_audit.inspect_armature(
            arm, meshes, seam_plans=probe.plans if probe else None
        )
        summary += f"\n漏绑 {w['unweighted']} · 权重和异常 {w['unnormalized']}"
    if not detailed:
        report["connections"] = connections(arm, meshes, report.get("weights", {}))
    if detailed:
        cb(0.49, "检查网格、对侧牵拉与关节过渡")
        analyze(report, arm, meshes, gpu=gpu, probe=probe)
        stats = report.get("stress", {})
        if report.get("recognition"):
            summary += "\n" + report["recognition"]["summary"]
        if stats.get("quality"):
            summary += "\n" + stats["quality"]["summary"]
        if stats.get("combo"):
            summary += "\n" + stats["combo"]["summary"]
        if stats.get("poses"):
            summary += f"\n本次 {stats['poses']} 姿势 · 待查边 {stats['bad_edges']}"
        if stats.get("reason"):
            summary += "\n" + stats["reason"]
        for k in ("geometry", "health", "seams", "expressions"):
            if report.get(k):
                summary += "\n" + report[k]["summary"]
    report["summary"] = summary
    cb(1.0, "检查完成")
    return suggest(report)


def check(name="", detailed=True, progress=None):
    obj, meshes, is_mmd = target(name)
    if bpy.context.mode != "OBJECT":
        raise ValueError("请先返回物体模式")
    if is_mmd:
        report = api.inspect(obj, detailed, progress)
        if obj.get("mr_preflight"):
            initial = json.loads(obj["mr_preflight"])
            if "simulation" in initial:
                report["import_simulation"] = initial["simulation"]
        return suggest(report)
    return generic(obj, meshes, detailed=detailed, progress=progress)


def bind(name="", objects=None, progress=None):
    from . import latebind

    if objects is None:
        if not name:
            raise ValueError("请指定要复制并绑定的静态网格名")
        objects = [bpy.context.view_layer.objects.get(name)]
    if not objects or any(not o or o.hide_select for o in objects):
        raise ValueError("请选择未锁定的网格")
    notify = progress or (lambda *_: None)
    root = latebind.bind(
        bpy.context, objects, lambda x, s: notify(0.8 * x, s if x < 1 else "复核绑定副本与衣物")
    )
    try:
        report = api.inspect(root, detailed=True, progress=lambda x, s: notify(0.8 + 0.19 * x, s))
    except Exception as exc:
        report = api.incomplete(root, exc)
    api.record(root, report)
    notify(1.0, "已生成副本 · " + report.get("result", "已检查"))
    return report


def allow_generic(owner, meshes):
    if owner.type != "ARMATURE" or bpy.context.mode != "OBJECT":
        raise ValueError("请在物体模式选择已绑定角色")
    if not meshes or any(
        o.hide_select
        or not o.is_editable
        or o.library
        or o.override_library
        or o.data.library
        or not o.data.is_editable
        for o in (owner, *meshes)
    ):
        raise ValueError("角色包含锁定或链接数据，未修改")


def generic_fix(owner, meshes, *, repair=True, seams=False):
    allow_generic(owner, meshes)
    patch = {}
    from .seams import Probe

    plans = Probe(owner, meshes).plans if seams else None
    changes = weight_audit.inspect_armature(
        owner, meshes, write=True, capture=patch, seam_plans=plans, seams_only=not repair
    )
    if patch:
        owner["mr_patch"] = json.dumps(patch, ensure_ascii=False)
        owner["mr_patch_applied"] = True
    try:
        report = generic(owner, meshes)
    except Exception as exc:
        report = api.incomplete(owner, exc, changes["repaired"])
    report["repaired"] = changes["repaired"]
    report["seam_repaired"] = changes.get("seam_repaired", 0)
    report["summary"] += "\n本次修复 " + str(changes["repaired"]) + " 个顶点"
    owner["mr_last_check"] = json.dumps(report, ensure_ascii=False)
    owner["mr_assessment"] = report["summary"]
    return report


def prompt():
    return (
        "请加载 mmd-character，先检查当前选中的角色，使用详细检查。"
        "根据建模、接缝分离、绑定、表情和物理的实际结果，按影响大小告诉我哪些地方需要修、哪些建议保留，"
        "给出对应部位、动作和原因，区分试姿估算、已验证结果和未覆盖项。先不要修改，不要上传图片或调用其他付费工具。"
    )


def locate_category(report, key):
    """Re-read signed rest data on demand, including defects below the first priority."""
    from . import mesh_health

    if key not in mesh_health._WARNINGS + mesh_health._REVIEW:
        raise ValueError("未知网格检查项")
    for item in report.get("geometry", {}).get("details", []):
        sample = item.get("samples", {}).get(key, {})
        if not item.get("signature") or not (sample.get("vertices") or sample.get("faces")):
            continue
        row = dict(
            name=item["name"],
            signature=item["signature"],
            vertices_to_check=sample["vertices"],
            faces_to_check=sample["faces"],
        )
        locate({"geometry": {"details": [row]}}, True)
        return mesh_health._LABELS[key] + " · 已选中首个相关网格的样本"
    raise ValueError("请先重新检查当前网格")


def locate(report, geometry):
    if bpy.context.mode != "OBJECT":
        raise ValueError("请切回物体模式")
    from . import rig

    if geometry:
        candidates = [
            d
            for d in report.get("geometry", {}).get("details", [])
            if d.get("vertices_to_check") or d.get("faces_to_check")
        ]
        if not candidates:
            raise ValueError("没有可定位的网格问题")
        row = candidates[0]
        name = row["name"]
        vi, fi = row.get("vertices_to_check", []), row.get("faces_to_check", [])
        ei = []
    else:
        row = report.get("stress", {}).get("worst", {})
        name = row.get("mesh")
        if not name:
            raise ValueError("没有可定位的边")
        vi, fi, ei = [], [], [row["edge"]]
    obj = bpy.context.view_layer.objects.get(name)
    owner, meshes, is_mmd = target()
    if is_mmd:
        meshes = list(api.backend.Model(owner).meshes())
    elif owner.type == "MESH" and owner.select_get():
        meshes = [m for m in bpy.context.selected_objects if m.type == "MESH" and not m.find_armature()]
    if (
        obj not in meshes
        or obj.hide_select
        or not obj.is_editable
        or not obj.data.is_editable
        or not obj.visible_get()
    ):
        raise ValueError("网格已变化或锁定，请重新检查")
    data = obj.data
    reference = next(
        (item for item in report.get("geometry", {}).get("details", []) if item.get("name") == name), {}
    )
    if reference.get("signature"):
        from . import mesh_health

        if reference["signature"] != mesh_health.signature(mesh_health._arrays(data)):
            raise ValueError("检查后网格已经改变，请重新运行本机诊断")
    for seq, indices in ((data.vertices, vi), (data.edges, ei), (data.polygons, fi)):
        if any(i < 0 or i >= len(seq) for i in indices):
            raise ValueError("索引已变化，请重新检查")
    rig.activate(obj)
    for seq, indices in ((data.vertices, vi), (data.edges, ei), (data.polygons, fi)):
        seq.foreach_set("select", [False] * len(seq))
        for i in indices:
            seq[i].select = True
    if ei:
        for i in data.edges[ei[0]].vertices:
            data.vertices[i].select = True
    if fi:
        for i in fi:
            for v in data.polygons[i].vertices:
                data.vertices[v].select = True
    bpy.context.tool_settings.mesh_select_mode = (not fi and not ei, bool(ei), bool(fi))
    bpy.ops.object.mode_set(mode="EDIT")
