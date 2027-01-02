# SPDX-License-Identifier: GPL-3.0-only
"""Inspect existing Auto-Rig Pro characters without invoking third-party operators."""

import bpy

_last = None


def _is_arp(arm):
    if not arm or arm.type != "ARMATURE":
        return False
    bones = arm.data.bones
    # Control and reference names come from the human armature preset.
    # rig_id alone is also found on Rigify armatures.
    return all(name in bones for name in ("c_pos", "c_traj", "c_root_master.x")) and (
        "arp_updated" in arm.data
        or "arp_rig_type" in arm
        or all(name in bones for name in ("root_ref.x", "arm_ref.l", "thigh_ref.r"))
    )


def inspect_rig(arm):
    """Map primary deform bones only. Twist, face and custom groups stay untouched."""
    result = dict(is_arp=_is_arp(arm), name=arm.name if arm else "", roles={}, missing=[], controls={}, ik={})
    if not result["is_arp"]:
        return result
    pairs = {
        "spine": "root.x",
        "spine.001": "spine_01.x",
        "spine.003": "spine_02.x",
        "spine.004": "neck.x",
        "spine.006": "head.x",
    }
    controls = {role: "c_" + name for role, name in pairs.items()}
    controls["root"] = "c_traj"
    controls["master"] = "c_root_master.x"
    for side in ("l", "r"):
        for role, stem in (
            ("shoulder", "shoulder"),
            ("upper_arm", "arm_stretch"),
            ("forearm", "forearm_stretch"),
            ("hand", "hand"),
            ("thigh", "thigh_stretch"),
            ("shin", "leg_stretch"),
            ("foot", "foot"),
            ("toe", "toes_01"),
        ):
            pairs[role + "." + side.upper()] = stem + "." + side
        for role, stem in (
            ("shoulder", "shoulder"),
            ("upper_arm", "arm_fk"),
            ("forearm", "forearm_fk"),
            ("hand", "hand_fk"),
            ("thigh", "thigh_fk"),
            ("shin", "leg_fk"),
            ("foot", "foot_fk"),
            ("toe", "toes_fk"),
        ):
            controls[role + "." + side.upper()] = "c_" + stem + "." + side
        for stem in ("hand", "foot", "toes"):
            name = "c_" + stem + "_ik." + side
            if name in arm.data.bones:
                result["ik"][("toe" if stem == "toes" else stem) + "." + side.upper()] = name
    result["controls"] = {k: v for k, v in controls.items() if v in arm.data.bones}
    for role, name in pairs.items():
        bone = arm.data.bones.get(name)
        if bone and bone.use_deform:
            result["roles"][role] = name
        else:
            result["missing"].append(role)
    return result


def find_targets(context):
    """Only selected armatures or the actual armature modifiers of selected meshes."""
    found = {}
    for obj in getattr(context, "selected_objects", ()) or ():
        if _is_arp(obj):
            found[obj] = None
        elif obj.type == "MESH":
            for mod in obj.modifiers:
                if mod.type == "ARMATURE" and _is_arp(mod.object):
                    found[mod.object] = None
    return list(found)


def _selected(context, progress=None, *, write):
    from .weight_audit import inspect_armature

    arms = find_targets(context)
    if len(arms) != 1:
        raise ValueError("请选择一个 Auto-Rig Pro 骨架或其已绑定网格")
    arm = arms[0]
    if write and context.mode != "OBJECT":
        raise ValueError("请切换至物体模式再修复权重")
    selected = context.selected_objects
    scope = context.scene.objects if arm in selected else selected
    meshes = [
        o
        for o in scope
        if o.type == "MESH" and any(m.type == "ARMATURE" and m.object == arm for m in o.modifiers)
    ]
    if not meshes:
        raise ValueError("所选 Auto-Rig Pro 骨架未关联蒙皮网格")
    rig = inspect_rig(arm)
    report = inspect_armature(arm, meshes, progress, write=write)
    report["rig"] = rig
    report["read_only"] = not write
    return report


def audit_selected(context, progress=None):
    return _selected(context, progress, write=False)


def repair_selected(context, progress=None):
    return _selected(context, progress, write=True)


def _signature(context, arm):
    # Cache only a summary for display. Recompute the full plan before any edit.
    selected = context.selected_objects
    return (arm.session_uid, None if arm in selected else tuple(sorted(o.session_uid for o in selected)))


class MRELAY_OT_arp_skin(bpy.types.Operator):
    bl_idname = "mrelay.arp_skin"
    bl_label = "Auto-Rig Pro 蒙皮检查"
    bl_description = "检查选中网格，选中骨架时检查整个角色。只修复孤立漏绑点和轻微归一化偏差"
    bl_options = {"UNDO", "INTERNAL"}
    repair: bpy.props.BoolProperty(name="保守修复", default=False, options={"SKIP_SAVE"})

    def execute(self, context):
        global _last
        wm = context.window_manager
        wm.progress_begin(0, 100)
        try:
            report = _selected(context, lambda f, _: wm.progress_update(f * 100), write=self.repair)
            arm = find_targets(context)[0]
            _last = (_signature(context, arm), report)
        except Exception as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}
        finally:
            wm.progress_end()
        self.report(
            {"INFO"},
            "ARP 已检查 %d 个网格，漏绑 %d，修复 %d"
            % (report["meshes"], report["unweighted"], report["repaired"]),
        )
        return {"FINISHED"}


classes = (MRELAY_OT_arp_skin,)


def panel(layout, context):
    arms = find_targets(context)
    if not arms:
        return
    box = layout.box()
    box.label(text="Auto-Rig Pro", icon="ARMATURE_DATA")
    if len(arms) != 1:
        box.label(text="请只选一个角色")
        return
    arm = arms[0]
    box.label(text=("整个角色" if arm in context.selected_objects else "所选网格") + " · " + arm.name)
    row = box.row(align=True)
    row.operator("mrelay.arp_skin", text="检查蒙皮", icon="VIEWZOOM").repair = False
    sub = row.row(align=True)
    sub.enabled = context.mode == "OBJECT"
    sub.operator("mrelay.arp_skin", text="保守修复", icon="MOD_VERTEX_WEIGHT").repair = True
    if _last is None or _last[0] != _signature(context, arm):
        return
    result = _last[1]
    rig = result["rig"]
    box.label(text="上次检查 · %d 网格 · %d 顶点" % (result["meshes"], result["vertices"]))
    box.label(
        text="已识别 %d 个主变形骨 · %d 个控制器" % (len(rig["roles"]), len(rig["controls"]) + len(rig["ik"]))
    )
    box.label(
        text="漏绑 %d · 未归一 %d · 超过四骨 %d"
        % (result["unweighted"], result["unnormalized"], result["over_limit"])
    )
    if result["invalid"]:
        box.label(text="无效权重 %d" % result["invalid"], icon="ERROR")
    box.label(
        text="可修 %d · 已修 %d · 保护 %d" % (result["repairable"], result["repaired"], result["protected"])
    )
    for item in result["details"]:
        if item["skip_reason"]:
            box.label(text=item["name"] + " · " + item["skip_reason"])
