# SPDX-License-Identifier: GPL-3.0-only
"""Create a reversible, independently skinned copy of an existing static character."""

import json

import bpy
import numpy as np
from mathutils import Matrix

from . import autobind, rig, skinning, studio, workflow
from .backend import Model


def sources(root):
    return [root.get("mr_late_src_%d" % i) for i in range(root.get("mr_late_count", 0))]


def _validate(context, meshes):
    if context.mode != "OBJECT" or not meshes:
        raise ValueError("请在物体模式下指定同一角色的静态网格")
    for obj in meshes:
        if not obj or obj.type != "MESH" or not obj.data.polygons:
            raise ValueError("只能绑定含面的静态网格")
        if (
            not obj.is_editable
            or len(obj.users_scene) != 1
            or not obj.visible_get(view_layer=context.view_layer)
        ):
            raise ValueError("请使用当前场景可见且可编辑的网格")
        if obj.find_armature() or any(m.type == "ARMATURE" for m in obj.modifiers):
            raise ValueError("已有骨架，请使用蒙皮检查")
        parent = obj.parent
        while parent:
            if parent.type == "ARMATURE" or getattr(parent, "mmd_type", "") == "ROOT":
                raise ValueError("网格属于已有角色，已保留原绑定")
            parent = parent.parent
        if (
            obj.constraints
            or obj.animation_data
            or obj.rigid_body
            or obj.instance_type != "NONE"
            or obj.data.animation_data
            or (obj.data.shape_keys and obj.data.shape_keys.animation_data)
        ):
            raise ValueError("请使用无动画、约束或实例的静态网格")
        if any(
            m.type
            not in {
                "SUBSURF",
                "TRIANGULATE",
                "WEIGHTED_NORMAL",
                "NORMAL_EDIT",
                "EDGE_SPLIT",
                "SMOOTH_BY_ANGLE",
                "BEVEL",
            }
            for m in obj.modifiers
        ):
            raise ValueError("存在改变基础外形或模拟的修改器，请先完成预处理")
        if abs(obj.matrix_world.to_3x3().determinant()) < 1.0e-15:
            raise ValueError("网格缩放无效")
    used = set(meshes)
    if any(used.intersection(sources(o)) for o in context.scene.objects if o.get("mr_late_count")):
        raise ValueError("该原件已有绑定副本，请直接切换显示")
    basis = autobind.frame(meshes)
    if basis is None:
        raise ValueError("未确认直立 A/T 姿势人形")
    coords = [autobind.points(o, basis.inverted_safe()) for o in meshes]
    all_co = np.concatenate(coords)
    layout = autobind.landmarks(all_co)
    if not layout:
        raise ValueError("无法确定肩、肘、髋和膝，请只指定一个直立角色")
    # Check separate near-full-height pieces as well as disconnected bodies
    # already joined into one object. Wide hair below the crown is ignored.
    height = 1.65
    soles = all_co[all_co[:, 2] < 0.06 * height]
    if len(soles) < 6 or np.median(np.abs(soles[:, 0])) > 0.18 * height:
        raise ValueError("未识别到稳定的双脚支撑，请检查角色朝向或是否混入多个角色")
    centers = []
    for co in coords:
        if np.ptp(co[:, 2]) > 0.76 * height:
            top = co[co[:, 2] > 0.83 * height, :2]
            if len(top) > 10:
                centers.append(np.median(top, axis=0))
    crown = all_co[all_co[:, 2] > 0.865 * height, :2]
    if len(crown) < 6 or (centers and np.ptp(centers, axis=0).max() > 0.16 * height):
        raise ValueError("检测到多个身形或缺少头部，请只处理一个角色")
    for axis in crown.T:
        # Two substantial crowns separated by empty space do not form one head.
        ordered = np.sort(axis)
        margin = max(1, len(ordered) // 5)
        if (
            np.ptp(ordered[margin:-margin]) > 0.24 * height
            and np.diff(ordered[margin:-margin]).max() > 0.052 * height
        ):
            raise ValueError("检测到分离的头部，请分开绑定")
    return basis


def _show(root, original, context):
    if context.mode != "OBJECT" or not root.get("mr_late_count"):
        raise ValueError("请在物体模式下指定已创建绑定副本的角色")
    entries = []
    for i, src in enumerate(sources(root)):
        dup = root.get("mr_late_mesh_%d" % i)
        render = bool(root["mr_late_render_%d" % i])
        entries.extend(((src, not original, render or not original), (dup, original, render or original)))
    ctrl = root.get("mr_rig") or Model(root).armature()
    entries.append((ctrl, original, ctrl.hide_render))
    layer = context.view_layer
    if any(not o or layer.objects.get(o.name) != o or not o.is_editable for o, _, _ in entries):
        raise ValueError("原件或副本已移除、只读或不在当前视图层，未切换")
    backup = [(o, o.hide_get(view_layer=layer), o.hide_render, o.hide_viewport) for o, _, _ in entries]
    try:
        for o, hidden, render in entries:
            if not hidden:
                o.hide_viewport = False
            o.hide_set(hidden, view_layer=layer)
            o.hide_viewport = hidden
            o.hide_render = render
        root["mr_late_original"] = original
    except Exception:
        for o, hidden, render, viewport in backup:
            o.hide_viewport = False
            o.hide_set(hidden, view_layer=layer)
            o.hide_viewport = viewport
            o.hide_render = render
        raise
    return original


def toggle(root):
    """Return True when the source meshes are visible."""
    context = bpy.context
    active = context.view_layer.objects.active
    original = _show(root, not root.get("mr_late_original", False), context)
    context.view_layer.update()
    # Keep a visible owner active, so the same panel can switch back.
    if (
        active
        and active.hide_viewport
        and (active in sources(root) or active == root.get("mr_rig") or active in Model(root).meshes())
    ):
        target = root if original else (root.get("mr_rig") or root)
        if target.visible_get():
            target.select_set(True)
            context.view_layer.objects.active = target
    return original


def bind(context, objects, progress=None):
    notify = progress or (lambda *_: None)
    meshes = list(dict.fromkeys(objects))
    notify(0.0, "确认单人静态网格")
    context.view_layer.update()
    basis = _validate(context, meshes)
    notify(0.05, "复制原件与形态键")
    # Only newly generated data can be removed on failure. Keep even orphaned
    # preexisting user objects, collections and meshes intact.
    stores = (bpy.data.objects, bpy.data.meshes, bpy.data.armatures, bpy.data.collections, bpy.data.texts)

    def snapshot():
        return {item for store in stores for item in store}

    before = snapshot()
    if progress:
        # An integration may itself create a progress indicator. Do not remove
        # such objects if the bind later fails, even if the callback raises.
        def notify(fraction, label):
            external = snapshot()
            try:
                progress(fraction, label)
            finally:
                before.update(snapshot() - external)

    selected = list(context.selected_objects)
    active = context.view_layer.objects.active
    previous = [(o, o.hide_get(), o.hide_render, o.hide_viewport) for o in meshes]
    owner = context.view_layer.active_layer_collection
    notes = []
    success = False
    try:
        model = Model.create(meshes[0].name + " • 绑定", scale=0.08)
        root, arm = model.rootObject(), model.armature()
        root.matrix_world = basis
        root["mr_late_count"] = len(meshes)
        context.view_layer.update()
        inv = arm.matrix_world.inverted()
        for i, src in enumerate(meshes):
            obj = src.copy()
            obj.data = src.data.copy()
            obj.name = src.name + " • 绑定"
            context.collection.objects.link(obj)
            # Keep the actual mesh and shape key coordinates in their source
            # space. The armature modifier handles this bind-space transform.
            obj.parent = arm
            obj.parent_type = "OBJECT"
            obj.matrix_basis = Matrix.Identity(4)
            obj.matrix_parent_inverse = inv @ src.matrix_world
            root["mr_late_src_%d" % i] = src
            root["mr_late_mesh_%d" % i] = obj
            root["mr_late_render_%d" % i] = src.hide_render
        context.view_layer.update()
        if not autobind.fit(root, notes, notify, static=True):
            raise ValueError("无法生成完整骨架")
        notify(0.75, "复核绑定副本")
        report = skinning.audit(root)
        if report["meshes"] != len(meshes) or report["needs_review"]:
            raise ValueError("副本权重核对失败")
        opts = dict(workflow.DEFAULTS, mode="BLENDER", weight="KEEP", face="KEYS", simulate=False)
        notify(0.82, "生成 Rigify 控制器")
        rig.controls(root, "BLENDER", notes)
        if not root.get("mr_rig"):
            opts["mode"] = "MMD"
        root["mr_mode"] = opts["mode"]
        root["mr_settings"] = json.dumps(opts)
        from . import bind_review

        notify(0.91, "识别手指分叉并复核权重")
        bind_review.add_hands(root)
        root["mr_late_notes"] = json.dumps(notes, ensure_ascii=False)
        studio.init(root, opts)
        notify(0.96, "切换至可动画副本")
        _show(root, False, context)
        context.view_layer.update()
        notify(1.0, "绑定副本已完成")
        success = True
        return root
    finally:
        if not success:
            if context.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            context.view_layer.active_layer_collection = owner
            created = [o for store in stores for o in store if o not in before]
            if created:
                bpy.data.batch_remove(ids=created)
            for obj, hidden, render, viewport in previous:
                obj.hide_viewport = viewport
                obj.hide_set(hidden)
                obj.hide_render = render
        context.view_layer.active_layer_collection = owner
        context.view_layer.update()
        for obj in context.selected_objects:
            if obj not in selected:
                obj.select_set(False)
        for obj in selected:
            if not success or obj not in meshes:
                obj.select_set(True)
        target = (root.get("mr_rig") or root) if success and active in meshes else active
        if target and target != active:
            target.select_set(True)
        context.view_layer.objects.active = target
