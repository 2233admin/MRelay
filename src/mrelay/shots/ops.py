# SPDX-License-Identifier: GPL-3.0-only. Migrated from MRelay/production/shots.py.
"""Shot operations on core.ops.REGISTRY: framing, lens, DOF, moves, cuts, stills and MP4."""

from __future__ import annotations

from math import pi, radians
from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4

import bpy
from mathutils import Vector

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result, inside
from . import logic


def _camera(scene, name: str):
    cam = scene.camera if not name else scene.objects.get(name)
    if cam is None or cam.type != "CAMERA":
        raise ValueError("请选择当前场景中的相机")
    return cam


def _bounds(ctx):
    deps = ctx.evaluated_depsgraph_get()
    points = []
    for obj in ctx.selected_objects:
        if obj.type in {"EMPTY", "LIGHT", "CAMERA", "SPEAKER", "ARMATURE"}:
            continue
        evaluated = obj.evaluated_get(deps)
        if all(tuple(v) == (-1, -1, -1) for v in evaluated.bound_box):
            continue
        points.extend(evaluated.matrix_world @ Vector(v) for v in evaluated.bound_box)
    if not points:
        raise ValueError("请先选择有几何边界的主体")
    center = Vector([(min(c) + max(c)) / 2 for c in zip(*points, strict=True)])
    radius = max((p - center).length for p in points)
    logic.check_radius(radius)
    return center, radius


def _animate(obj, track: logic.Track) -> None:
    value = getattr(obj, track.prop)
    for frame, number in track.keys:
        value[track.axis] = number
        obj.keyframe_insert(data_path=track.prop, index=track.axis, frame=frame)
    value[track.axis] = track.keys[0][1]


def _create_shot(ctx, v):
    scene = ctx.scene
    if scene.library:
        raise ValueError("请在本地可编辑场景中创建镜头")
    start, end = logic.shot_range(scene.frame_current, v["frames"])
    center, radius = _bounds(ctx)
    title = logic.shot_title(v["mode"], start)
    data = bpy.data.cameras.new(title)
    data.lens = v["lens"]
    frame = data.view_frame(scene=scene)[0]
    slope = logic.half_slope(frame.x, frame.y, frame.z)
    distance = logic.move_distance(v["mode"], logic.clearance(radius, slope, v["margin"]), v["travel"])
    data.clip_start, data.clip_end = logic.clip_planes(radius, distance, v["travel"])
    pivot = bpy.data.objects.new("构图中心 · " + title, None)
    pivot.empty_display_type = "PLAIN_AXES"
    pivot.empty_display_size = radius * 0.15
    pivot.location = center
    pivot.rotation_euler = (-v["elevation"], 0, v["azimuth"])
    scene.collection.objects.link(pivot)
    cam = bpy.data.objects.new(title, data)
    scene.collection.objects.link(cam)
    cam.parent = pivot
    cam.location = (0, -distance, 0)
    cam.rotation_euler = (pi / 2, 0, 0)
    data.dof.focus_object = pivot
    data.dof.use_dof = v["focus"]
    data.dof.aperture_fstop = v["fstop"]
    cam["mrelay_shot"] = v["mode"]
    cam["mrelay_start"], cam["mrelay_end"] = start, end
    owners = {"pivot": pivot, "camera": cam}
    for track in logic.move_tracks(
        v["mode"],
        start,
        end,
        distance=distance,
        radius=radius,
        azimuth=v["azimuth"],
        arc=v["arc"],
        travel=v["travel"],
        reverse=v["reverse"],
    ):
        _animate(owners[track.target], track)
    scene.camera = cam
    ctx.view_layer.update()
    return Result(True, f"镜头：{title}  {start}–{end}", {"camera": cam.name, "start": start, "end": end})


def _set_lens(ctx, v):
    cam = _camera(ctx.scene, v["camera"])
    cam.data.lens = v["lens"]
    return Result(True, f"焦距 {v['lens']:g} mm", {"camera": cam.name})


def _set_dof(ctx, v):
    cam = _camera(ctx.scene, v["camera"])
    cam.data.dof.use_dof = v["enabled"]
    cam.data.dof.aperture_fstop = v["fstop"]
    return Result(True, f"景深 {'开' if v['enabled'] else '关'}", {"camera": cam.name})


def _activate(ctx, v):
    cam = _camera(ctx.scene, v["camera"])
    ctx.scene.camera = cam
    return Result(True, f"当前相机：{cam.name}", {"camera": cam.name})


def _cut(ctx, v):
    scene = ctx.scene
    cam = _camera(scene, v["camera"])
    existing = {m.frame: m.camera.name for m in scene.timeline_markers if m.camera}
    if logic.cut_needed(existing, scene.frame_current, cam.name):
        marker = scene.timeline_markers.new(cam.name, frame=scene.frame_current)
        marker.camera = cam
    return Result(
        True, f"{scene.frame_current} 帧切镜 → {cam.name}", {"frame": scene.frame_current, "camera": cam.name}
    )


def _preview_range(ctx, v):
    scene = ctx.scene
    cam = _camera(scene, v["camera"])
    if "mrelay_start" not in cam:
        raise ValueError("该相机不是镜头制作生成的")
    start, end = cam["mrelay_start"], cam["mrelay_end"]
    scene.use_preview_range = True
    scene.frame_preview_start, scene.frame_preview_end = start, end
    scene.frame_set(start)
    scene.camera = cam
    return Result(True, f"预览区间 {start}–{end}", {"start": start, "end": end})


def _jump(ctx, v):
    ctx.scene.frame_set(v["frame"])
    return Result(True, f"第 {v['frame']} 帧", {"frame": v["frame"]})


def _isolate(temp, samples: int) -> None:
    for marker in list(temp.timeline_markers):
        temp.timeline_markers.remove(marker)
    render = temp.render
    render.use_compositing = render.use_sequencer = False
    render.use_border = False
    render.use_multiview = False
    render.resolution_percentage = logic.still_percentage(
        render.resolution_x, render.resolution_y, render.resolution_percentage
    )
    if render.engine == "CYCLES":
        temp.cycles.samples = min(temp.cycles.samples, samples)


def _still(ctx, v):
    scene = ctx.scene
    if not scene.camera:
        raise ValueError("当前场景没有活动相机")
    root = prefs.project_root()
    folder = inside(root / "shots", root)
    folder.mkdir(parents=True, exist_ok=True)
    temp = scene.copy()
    try:
        temp.camera = scene.camera
        _isolate(temp, v["samples"])
        temp.render.image_settings.file_format = "PNG"
        temp.render.image_settings.color_mode = "RGB"
        temp.render.image_settings.color_depth = "8"
        if "FINISHED" not in bpy.ops.render.render(scene=temp.name, write_still=False):
            raise RuntimeError("渲染已取消")
        take = Path(mkdtemp(prefix=f"{scene.frame_current:04d}-", dir=folder))
        path = inside(take / (bpy.path.clean_name(scene.camera.name) + ".png"), root)
        bpy.data.images["Render Result"].save_render(str(path), scene=temp)
    finally:
        bpy.data.scenes.remove(temp)
    return Result(True, str(path), {"path": str(path)})


def _mp4(ctx, v):
    logic.even_size(v["width"], v["height"])
    scene = ctx.scene
    if not scene.camera:
        raise ValueError("当前场景没有活动相机")
    cam = scene.camera
    start, end = (
        (cam["mrelay_start"], cam["mrelay_end"])
        if "mrelay_start" in cam
        else (scene.frame_start, scene.frame_end)
    )
    root = prefs.project_root()
    folder = inside(root / "shots", root)
    folder.mkdir(parents=True, exist_ok=True)
    path = inside(folder / f"{bpy.path.clean_name(scene.name)}-{uuid4().hex[:8]}.mp4", root)
    temp = scene.copy()
    try:
        for marker in list(temp.timeline_markers):
            temp.timeline_markers.remove(marker)
        temp.camera = cam
        temp.frame_start, temp.frame_end = start, end
        render = temp.render
        render.use_compositing = render.use_sequencer = False
        render.resolution_x, render.resolution_y = v["width"], v["height"]
        render.resolution_percentage = 100
        render.fps, render.fps_base = v["fps"], 1
        render.image_settings.media_type = "VIDEO"
        render.image_settings.file_format = "FFMPEG"
        render.ffmpeg.format = "MPEG4"
        render.ffmpeg.codec = "H264"
        render.ffmpeg.audio_codec = "NONE"
        render.ffmpeg.use_autosplit = False
        render.filepath = str(path)
        if render.engine == "CYCLES":
            temp.cycles.samples = min(temp.cycles.samples, v["samples"])
        if "FINISHED" not in bpy.ops.render.render(animation=True, scene=temp.name):
            raise RuntimeError("渲染已取消")
    finally:
        bpy.data.scenes.remove(temp)
    return Result(True, str(path), {"path": str(path), "frames": end - start + 1})


def _lens():
    return Param("lens", "float", "焦距 (mm)", default=50.0, min=5, max=1200)


def _camera_param():
    return Param("camera", "str", "相机名（留空为当前相机）", default="")


_FLOAT_ANGLE = {"subtype": "ANGLE"}

REGISTRY.add(
    Operation(
        id="shots.create_shot",
        label="新建镜头",
        description="以当前帧起，框住选中主体新建相机；可选定机、环绕、推拉、横移",
        params=(
            Param("mode", "enum", "运镜", default="static", choices=tuple(logic.MODES)),
            _lens(),
            Param("frames", "int", "时长（帧）", default=96, min=2, max=100000),
            Param("azimuth", "float", "水平角", default=radians(30), **_FLOAT_ANGLE),
            Param(
                "elevation",
                "float",
                "俯角",
                default=radians(12),
                min=radians(-89),
                max=radians(89),
                **_FLOAT_ANGLE,
            ),
            Param("arc", "float", "环绕角度", default=radians(100), min=-4 * pi, max=4 * pi, **_FLOAT_ANGLE),
            Param("margin", "float", "留白 %", default=12, min=0, max=80, subtype="PERCENTAGE"),
            Param("travel", "float", "推拉 / 横移幅度 %", default=40, min=1, max=200, subtype="PERCENTAGE"),
            Param("reverse", "bool", "拉远 / 向左", default=False),
            Param("focus", "bool", "对焦主体中心", default=True),
            Param("fstop", "float", "光圈 f/", default=5.6, min=0.1, max=128),
        ),
        run=_create_shot,
    )
)

REGISTRY.add(
    Operation(
        id="shots.set_lens",
        label="设置焦距",
        description="修改相机焦距（毫米）",
        params=(_camera_param(), _lens()),
        run=_set_lens,
    )
)

REGISTRY.add(
    Operation(
        id="shots.set_dof",
        label="设置景深",
        description="开关相机景深并设置光圈",
        params=(
            _camera_param(),
            Param("enabled", "bool", "景深", default=True),
            Param("fstop", "float", "光圈 f/", default=5.6, min=0.1, max=128),
        ),
        run=_set_dof,
    )
)

REGISTRY.add(
    Operation(
        id="shots.activate_camera",
        label="切换当前相机",
        description="把指定相机设为场景的活动相机",
        params=(Param("camera", "str", "相机名", required=True),),
        run=_activate,
    )
)

REGISTRY.add(
    Operation(
        id="shots.cut",
        label="在当前帧绑定切镜",
        description="在时间线当前帧绑定切镜标记；同帧已有其他相机时拒绝",
        params=(_camera_param(),),
        run=_cut,
    )
)

REGISTRY.add(
    Operation(
        id="shots.preview_range",
        label="设置镜头预览区间",
        description="把预览区间设为镜头的起止帧并跳到起点",
        params=(Param("camera", "str", "镜头相机名", required=True),),
        run=_preview_range,
    )
)

REGISTRY.add(
    Operation(
        id="shots.jump_to_frame",
        label="跳到帧",
        description="设置当前帧",
        params=(Param("frame", "int", "帧", default=1, min=0, max=1048574),),
        run=_jump,
    )
)

REGISTRY.add(
    Operation(
        id="shots.still",
        label="渲染当前帧",
        description="用当前活动相机渲染一张 PNG 到项目目录，不改动场景设置",
        params=(Param("samples", "int", "采样数上限", default=16, min=1, max=4096),),
        run=_still,
        undo=False,
    )
)

REGISTRY.add(
    Operation(
        id="shots.render_mp4",
        label="渲染 MP4",
        description="用活动相机渲染镜头区间（无镜头则为场景帧范围）为 MP4，宽高必须为偶数",
        params=(
            Param("width", "int", "宽", default=1280, min=2, max=7680),
            Param("height", "int", "高", default=720, min=2, max=4320),
            Param("fps", "int", "帧率", default=24, min=1, max=120),
            Param("samples", "int", "采样数上限", default=16, min=1, max=4096),
        ),
        run=_mp4,
        undo=False,
    )
)
