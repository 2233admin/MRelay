# SPDX-License-Identifier: GPL-3.0-only
"""Editable front shots and read-only visibility checks for one character."""

import math

import bpy
import numpy as np
from mathutils import Vector

from .rig import map_body

_NAMES = {"MID_PUSH": "半身缓推", "FULL": "全身", "MID": "半身", "PUSH": "缓推", "PULL": "拉远"}


def _transform(matrix, points):
    m = np.asarray(matrix)
    return points @ m[:3, :3].T + m[:3, 3]


def _visible(layer):
    if layer.exclude or layer.collection.hide_render:
        return
    yield layer.collection
    for child in layer.children:
        yield from _visible(child)


def _subject(scene, arm, meshes, mid):
    if scene != bpy.context.scene or not arm or arm.type != "ARMATURE":
        raise ValueError("请在当前场景选择角色骨架")
    graph = bpy.context.evaluated_depsgraph_get()
    view = bpy.context.view_layer
    visible = set(_visible(view.layer_collection))
    rig = arm.evaluated_get(graph)
    # Blender removes scale from the camera when projecting.
    axes = rig.matrix_world.normalized()
    inv = axes.inverted()
    local = rig.matrix_world.inverted() @ axes
    arrays = []
    for obj in meshes:
        if (
            not obj
            or obj.type != "MESH"
            or obj.hide_render
            or obj.get("mr_proxy")
            or not obj.visible_get(view_layer=view)
            or visible.isdisjoint(obj.users_collection)
        ):
            continue
        ev = obj.evaluated_get(graph)
        verts = ev.data.vertices
        if len(verts):
            xyz = np.empty(len(verts) * 3, dtype=np.float32)
            verts.foreach_get("co", xyz)
            arrays.append(_transform(inv @ ev.matrix_world, xyz.reshape(-1, 3)))
    if not arrays:
        raise ValueError("找不到可见的角色网格")
    points = np.concatenate(arrays)
    height = float(np.ptp(points[:, 2]))
    if height < 1e-6 or not np.isfinite(points).all():
        raise ValueError("角色网格尺寸异常")
    roles = map_body(arm)
    head = roles.get("spine.006")
    pelvis = roles.get("spine")
    pose = rig.pose.bones
    hip = pose[pelvis.name] if pelvis else None
    anchor = (hip.name, hip.head.copy()) if hip else None
    if head:
        face = np.asarray(inv @ rig.matrix_world @ pose[head.name].head)
    else:
        # Without a known bone use the upper silhouette, never the feet.
        upper = points[points[:, 2] >= points[:, 2].max() - 0.18 * height]
        face = (upper.max(axis=0) + upper.min(axis=0)) * 0.5
    if not np.isfinite(face).all() or (anchor and not np.isfinite(anchor[1]).all()):
        raise ValueError("头部或骨盆姿态异常")
    if mid:
        # Extended arms can leave the frame in a portrait. Keep the torso,
        # crown and face in the shot even if the feet are deliberately cut.
        torso = (points[:, 2] >= points[:, 2].min() + 0.48 * height) & (
            np.abs(points[:, 0] - face[0]) <= 0.22 * height
        )
        if not torso.any():
            raise ValueError("无法定位角色上半身")
        points = points[torso]
    return axes, local, np.vstack((face, points)), height, anchor


def _frame(scene, data, margin):
    if data.type not in {"PERSP", "ORTHO"}:
        raise ValueError("只支持透视或正交相机")
    frame = np.asarray(data.view_frame(scene=scene))
    xy = frame[:, :2]
    if data.type == "PERSP":
        xy = xy / -frame[:, 2:3]
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    r = scene.render
    if r.use_border:
        size = hi - lo
        hi = lo + size * (r.border_max_x, r.border_max_y)
        lo = lo + size * (r.border_min_x, r.border_min_y)
    if np.any(hi <= lo):
        raise ValueError("渲染区域为空")
    pad = margin * (hi - lo)
    return lo + pad, hi - pad


def _place(scene, camera, points, height, local, anchor, kind, start, end):
    data = camera.data
    data.lens = 55
    data.clip_start = max(0.001, height * 0.002)
    lo, hi = _frame(scene, data, 0.095 if kind in ("MID", "MID_PUSH") else 0.075)
    if kind not in ("MID", "MID_PUSH"):
        # Long hair behind the shoulders can swing out past the arms in a
        # portrait shot. Reserve its horizontal sweep during turns and tilts.
        head = points[0]
        upper = points[points[:, 2] > points[:, 2].min() + 0.48 * height] - head
        reach = (np.hypot(upper[:, 0], upper[:, 1]) + np.abs(upper[:, 2]) * math.sin(math.radians(13))).max()
        points = np.vstack((points, head + (reach, 0, 0), head - (reach, 0, 0)))
    # In local -Y front view each point imposes two linear bounds per axis
    # on camera position. Intersect them at the closest feasible distance.
    near = points[:, 1].min()
    depth = points[:, 1:2] - near
    plane = points[:, (0, 2)]
    lower = (plane - depth * hi).max(axis=0)
    upper = (plane - depth * lo).min(axis=0)
    distance = max(float(((lower - upper) / (hi - lo)).max()), 0.4 * height, data.clip_start * 2)
    data.clip_end = max(100.0, (distance + float(depth.max()) + height) * 3.0)
    camera.rotation_euler = (math.pi / 2, 0, 0)
    offset = Vector((0.0, 0.0, 0.0))
    if anchor:
        name, offset = anchor
        follow = camera.constraints.new("COPY_LOCATION")
        follow.name = "MR · 跟随角色位移"
        follow.target = camera.parent
        follow.subtarget = name
        follow.target_space = "POSE"
        follow.owner_space = "LOCAL"
        follow.use_offset = True

    def location(d):
        x, z = (lower + upper - (hi + lo) * d) * 0.5
        return local @ Vector((x, near - d, z)) - offset

    camera.location = location(distance)
    if kind in {"PUSH", "PULL", "MID_PUSH"}:
        from bpy_extras.anim_utils import action_get_channelbag_for_slot

        seconds = (end - start) * scene.render.fps_base / scene.render.fps
        far = distance * (1.0 + min(0.3, seconds * 0.075))
        first, last = (far, distance) if kind in ("PUSH", "MID_PUSH") else (distance, far)
        for frame, d in ((start, first), (end, last)):
            camera.location = location(d)
            if not camera.keyframe_insert("location", frame=frame, group="镜头移动"):
                raise RuntimeError("镜头关键帧创建失败")
        anim = camera.animation_data
        bag = action_get_channelbag_for_slot(anim.action, anim.action_slot)
        if not bag or len(bag.fcurves) != 3:
            raise RuntimeError("镜头移动曲线写入不完整")
        for curve in bag.fcurves:
            for key in curve.keyframe_points:
                key.interpolation = "BEZIER"
                key.handle_left_type = key.handle_right_type = "AUTO_CLAMPED"
            curve.update()
            camera.location[curve.array_index] = curve.evaluate(scene.frame_current_final)


def add(scene, arm, meshes, kind, start, end):
    """Create a new camera without selecting it or changing the active shot."""
    if kind not in _NAMES or (kind in {"PUSH", "PULL", "MID_PUSH"} and end <= start):
        raise ValueError("镜头类型或时间范围无效")
    _, local, points, height, anchor = _subject(scene, arm, meshes, kind in ("MID", "MID_PUSH"))
    data = bpy.data.cameras.new("MR · " + _NAMES[kind])
    camera = None
    try:
        camera = bpy.data.objects.new(data.name, data)
        scene.collection.objects.link(camera)
        camera.parent = arm
        camera["mr_shot_kind"] = kind
        _place(scene, camera, points, height, local, anchor, kind, start, end)
        bpy.context.view_layer.update()
        return camera
    except Exception:
        action = None
        if camera:
            action = camera.animation_data.action if camera.animation_data else None
            bpy.data.objects.remove(camera, do_unlink=True)
        if not data.users:
            bpy.data.cameras.remove(data)
        if action and not action.users:
            bpy.data.actions.remove(action)
        raise


def check(scene, camera, arm, meshes):
    """Inspect only the current frame, without moving the camera or playhead."""
    try:
        if not camera or camera.type != "CAMERA" or camera.name not in scene.objects:
            raise ValueError("当前场景没有可用相机")
        mid = camera.get("mr_shot_kind") in ("MID", "MID_PUSH")
        axes, _, points, _, _ = _subject(scene, arm, meshes, mid)
        cam = camera.evaluated_get(bpy.context.evaluated_depsgraph_get())
        data = cam.data
        lo, hi = _frame(scene, data, 0.02)
        coords = _transform(cam.matrix_world.normalized().inverted() @ axes, points)
        depth = -coords[:, 2:3]
        xy = coords[:, :2]
        if data.type == "PERSP":
            xy = xy / np.maximum(depth, 1e-12)
        inside = (
            (depth[:, 0] >= data.clip_start)
            & (depth[:, 0] <= data.clip_end)
            & ((xy >= lo) & (xy <= hi)).all(axis=1)
        )
        if not inside[0]:
            return dict(inspected=True, ok=False, reason="头部出画或过于靠近边缘")
        if not inside.all():
            region = "上半身" if mid else "角色"
            return dict(inspected=True, ok=False, reason=region + "出画、接近边缘或被裁切")
        return dict(inspected=True, ok=True, reason="上半身取景正常" if mid else "全身取景正常")
    except (ValueError, RuntimeError, ReferenceError, KeyError) as exc:
        return dict(inspected=False, ok=False, reason=str(exc))
