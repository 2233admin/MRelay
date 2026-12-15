# SPDX-License-Identifier: GPL-3.0-only. Migrated from MRelay/interaction/__init__.py.
"""Annotation and walkthrough operations. Recording, playback and focus never change the selection."""

from __future__ import annotations

import time

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy_extras import anim_utils, view3d_utils
from mathutils import Vector

from ..core.ops import REGISTRY, Operation, Param, Result
from . import logic
from .overlay import draw
from .overlay import reset as reset_overlay

_handler = None
_seen: dict[int, set[int]] = {}


class MR_PG_cue(bpy.types.PropertyGroup):
    role: StringProperty()
    message: StringProperty(maxlen=240)
    obj: PointerProperty(type=bpy.types.Object)
    target: StringProperty()
    has_target: BoolProperty()
    local: FloatVectorProperty(size=3)
    world: FloatVectorProperty(size=3)


class MR_PG_demo(bpy.types.PropertyGroup):
    steps: CollectionProperty(type=MR_PG_cue)
    role: StringProperty(default=logic.DEFAULT_ROLE)
    message: StringProperty(maxlen=240)
    speed: StringProperty(default="1")
    duration: FloatProperty(default=2.5, min=0.5, max=30)
    index: IntProperty(default=0, min=0)
    show: BoolProperty(default=False)
    recording: BoolProperty(options={"SKIP_SAVE"})
    narrating: BoolProperty(options={"SKIP_SAVE"})


def _redraw():
    for wm in bpy.data.window_managers:
        for win in wm.windows:
            for area in win.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()


def _activate(scene):
    logic.playback(scene.as_pointer()).last = time.monotonic()
    if not bpy.app.background and not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=0.02)
    _redraw()


def _center(obj):
    if obj.type in {"EMPTY", "CAMERA", "LIGHT", "SPEAKER"}:
        return obj.matrix_world.translation.copy()
    return obj.matrix_world @ (sum((Vector(p) for p in obj.bound_box), Vector()) / 8)


def _object(scene, name: str):
    obj = scene.objects.get(name)
    if obj is None:
        raise ValueError("物体不在当前场景")
    return obj


def _append(ctx, role: str, message: str, fallback: str, *, obj=None, point=None):
    scene = ctx.scene
    cfg = scene.mr_demo
    if len(cfg.steps) >= logic.MAX_STEPS:
        cfg.recording = False
        raise ValueError("当前场景已达 1024 步，请先整理步骤")
    if point is not None:
        position = Vector(point)
    elif obj is not None:
        position = _center(obj)
    else:
        position = scene.cursor.location.copy()
    step = cfg.steps.add()
    step.role = logic.role_or_default(role)
    step.message = logic.clean_message(message, fallback)
    step.obj = obj
    step.target = obj.name if obj else "空间标注" if point is not None else "说明"
    step.has_target = obj is not None or point is not None
    step.world = position
    if obj:
        step.local = obj.matrix_world.inverted_safe() @ position
    cfg.index = len(cfg.steps) - 1
    cfg.show = True
    state = logic.playback(scene.as_pointer())
    state.playing = False
    state.phase = 0.0
    _activate(scene)
    return step


def _jump(ctx, index: int, animate: bool = True):
    scene = ctx.scene
    cfg = scene.mr_demo
    if not cfg.steps:
        raise ValueError("先记录至少一个步骤")
    target = logic.clamp_index(index, len(cfg.steps))
    if cfg.index != target:
        cfg.index = target
    if not cfg.show:
        cfg.show = True
    logic.playback(scene.as_pointer()).phase = 0.0 if animate else 1.0
    _activate(scene)


def advance(ctx, elapsed: float) -> None:
    scene = ctx.scene
    cfg = scene.mr_demo
    state = logic.playback(scene.as_pointer())
    if not cfg.steps:
        state.playing = False
        return
    index = logic.clamp_index(cfg.index, len(cfg.steps))
    if index != cfg.index:
        cfg.index = index
    speed, single = logic.speed_factor(cfg.speed)
    state.phase = logic.advance_phase(state.phase, elapsed, speed, cfg.duration)
    following = logic.next_step(index, len(cfg.steps), state.phase, state.playing, single)
    if following is None:
        if state.phase >= 1 and state.playing:
            state.playing = False
    else:
        _jump(ctx, following)


def record_changes(ctx):
    scene = ctx.scene
    key = scene.as_pointer()
    cfg = scene.mr_demo
    current = {obj.as_pointer(): obj for obj in ctx.selected_objects}
    names = {ptr: obj.name for ptr, obj in current.items()}
    for ptr in logic.new_objects(_seen.get(key, set()), names):
        if len(cfg.steps) >= logic.MAX_STEPS:
            cfg.recording = False
            break
        obj = current[ptr]
        _append(ctx, cfg.role, cfg.message or obj.name, obj.name, obj=obj)
    _seen[key] = set(current)


def _tick():
    now = time.monotonic()
    active = False
    touched = False
    visited = set()
    for wm in bpy.data.window_managers:
        for win in wm.windows:
            scene = win.scene
            if not scene or scene.as_pointer() in visited or not hasattr(scene, "mr_demo"):
                continue
            key = scene.as_pointer()
            visited.add(key)
            cfg = scene.mr_demo
            state = logic.playback(key)
            if not (cfg.recording or state.playing or (cfg.show and state.phase < 1)):
                continue
            with bpy.context.temp_override(window=win):
                if cfg.recording:
                    record_changes(bpy.context)
                elapsed = min(0.25, now - state.last)
                state.last = now
                advance(bpy.context, max(0.0, elapsed))
            touched = True
            active = active or cfg.recording or state.playing or (cfg.show and state.phase < 1)
    if touched:
        _redraw()
    return 1 / 30 if active else None


def _view_region(ctx):
    if not ctx.area or ctx.area.type != "VIEW_3D":
        raise ValueError("请从 3D 视口操作")
    return next(r for r in ctx.area.regions if r.type == "WINDOW")


def ray_hit(ctx, region, xy):
    rv3d = ctx.space_data.region_3d
    origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, xy)
    direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, xy)
    found, position, _, _, obj, _ = ctx.scene.ray_cast(ctx.evaluated_depsgraph_get(), origin, direction)
    if found and obj:
        return obj.original, position
    return None, view3d_utils.region_2d_to_location_3d(region, rv3d, xy, ctx.scene.cursor.location)


def _cue_object(ctx, v):
    obj = _object(ctx.scene, v["object"])
    step = _append(ctx, v["role"], v["message"], obj.name, obj=obj)
    return Result(True, f"已记录：{step.message}", {"index": len(ctx.scene.mr_demo.steps) - 1})


def _cue_point(ctx, v):
    point = (v["x"], v["y"], v["z"])
    _append(ctx, v["role"], v["message"], "空间标注", point=point)
    return Result(True, "已记录空间标注", {"index": len(ctx.scene.mr_demo.steps) - 1})


def _pin(ctx, v):
    region = _view_region(ctx)
    obj, point = ray_hit(ctx, region, (v["x"], v["y"]))
    _append(ctx, v["role"], v["message"], "标注", obj=obj, point=None if obj else point)
    return Result(True, "已在视口标注", {"index": len(ctx.scene.mr_demo.steps) - 1})


def _snapshot(ctx, v):
    cfg = ctx.scene.mr_demo
    objects = sorted(ctx.selected_objects, key=lambda obj: obj.name)
    if not objects or len(objects) + len(cfg.steps) > logic.MAX_STEPS:
        raise ValueError("需选中物体，且总计不超过 1024 步")
    for obj in objects:
        _append(ctx, v["role"], v["message"], obj.name, obj=obj)
    return Result(True, f"追加 {len(objects)} 步", {"count": len(objects)})


def _set_recording(ctx, v):
    scene = ctx.scene
    cfg = scene.mr_demo
    cfg.recording = v["enabled"]
    logic.playback(scene.as_pointer()).playing = False
    cfg.role = logic.role_or_default(v["role"])
    cfg.message = logic.clean_message(v["message"], "")
    _seen.pop(scene.as_pointer(), None)
    if cfg.recording:
        record_changes(ctx)
        _activate(scene)
    return Result(True, "录制中" if cfg.recording else "已停止录制")


def _narrate(ctx, v):
    cfg = ctx.scene.mr_demo
    cfg.narrating = v["enabled"]
    if cfg.narrating:
        _activate(ctx.scene)
    return Result(True, "解说已开启" if cfg.narrating else "解说已关闭")


def _play(ctx, v):
    cfg = ctx.scene.mr_demo
    cfg.recording = False
    cfg.speed = v["speed"]
    cfg.duration = v["duration"]
    _jump(ctx, 0)
    logic.playback(ctx.scene.as_pointer()).playing = True
    return Result(True, "开始重播", {"steps": len(cfg.steps)})


def _pause(ctx, v):
    logic.playback(ctx.scene.as_pointer()).playing = False
    return Result(True, "已暂停")


def _resume(ctx, v):
    cfg = ctx.scene.mr_demo
    if not cfg.steps:
        raise ValueError("请先添加步骤")
    cfg.recording = False
    logic.playback(ctx.scene.as_pointer()).playing = True
    _activate(ctx.scene)
    return Result(True, "继续重播")


def _stop(ctx, v):
    scene = ctx.scene
    cfg = scene.mr_demo
    cfg.show = cfg.recording = False
    state = logic.playback(scene.as_pointer())
    state.playing = False
    state.phase = 1.0
    return Result(True, "已停止")


def _step(ctx, v):
    cfg = ctx.scene.mr_demo
    logic.playback(ctx.scene.as_pointer()).playing = False
    cfg.recording = False
    _jump(ctx, cfg.index + (1 if v["direction"] == "next" else -1))
    return Result(True, f"第 {cfg.index + 1} 步", {"index": cfg.index})


def _jump_to(ctx, v):
    _jump(ctx, v["index"], animate=v["animate"])
    return Result(True, f"第 {ctx.scene.mr_demo.index + 1} 步", {"index": ctx.scene.mr_demo.index})


def _focus(ctx, v):
    cfg = ctx.scene.mr_demo
    if not cfg.steps:
        raise ValueError("先记录至少一个步骤")
    region = _view_region(ctx)
    step = cfg.steps[logic.clamp_index(v["index"], len(cfg.steps))]
    point = step.obj.matrix_world @ Vector(step.local) if step.obj else Vector(step.world)
    ctx.space_data.region_3d.view_location = point
    region.tag_redraw()
    return Result(True, "视口已定位到该步骤（选区未改动）")


def _remove(ctx, v):
    scene = ctx.scene
    cfg = scene.mr_demo
    if not cfg.steps:
        raise ValueError("没有可移除的步骤")
    cfg.steps.remove(logic.clamp_index(v["index"], len(cfg.steps)))
    cfg.index = logic.clamp_index(cfg.index, len(cfg.steps))
    state = logic.playback(scene.as_pointer())
    state.playing = False
    cfg.show = bool(cfg.steps)
    state.phase = 1.0
    return Result(True, f"剩余 {len(cfg.steps)} 步")


def _clear(ctx, v):
    scene = ctx.scene
    cfg = scene.mr_demo
    cfg.steps.clear()
    cfg.index = 0
    cfg.show = cfg.recording = False
    state = logic.playback(scene.as_pointer())
    state.playing = False
    state.phase = 1.0
    return Result(True, "已清空")


def _z_curve(obj):
    channelbag = anim_utils.animdata_get_channelbag_for_assigned_slot(obj.animation_data)
    return next(c for c in channelbag.fcurves if c.data_path == "location" and c.array_index == 2)


def _key_z(obj, rest: float, first: int, offsets: list[float]) -> None:
    for index, offset in enumerate(offsets):
        obj.location.z = rest + offset
        obj.keyframe_insert(data_path="location", index=2, frame=first + index)
    obj.location.z = rest
    curve = _z_curve(obj)
    last = first + len(offsets) - 1
    for point in curve.keyframe_points:
        if first <= point.co[0] <= last:
            point.interpolation = "LINEAR"
    curve.update()


def _auto_height(obj, depsgraph) -> float:
    evaluated = obj.evaluated_get(depsgraph)
    heights = [(evaluated.matrix_world @ Vector(corner)).z for corner in evaluated.bound_box]
    extent = max(heights) - min(heights)
    return min(2 * extent, 1000.0) if extent > 0 else 1.0


def _frame_view(ctx) -> None:
    if bpy.app.background or ctx.window is None or ctx.screen is None:
        return
    area = next((a for a in ctx.screen.areas if a.type == "VIEW_3D"), None)
    if area is None:
        return
    region = next(r for r in area.regions if r.type == "WINDOW")
    try:
        with ctx.temp_override(window=ctx.window, area=area, region=region):
            bpy.ops.view3d.view_selected()
    except RuntimeError:
        pass


def _drop_in(ctx, v):
    scene = ctx.scene
    objects = sorted(ctx.selected_objects, key=lambda obj: obj.name)
    if not objects:
        raise ValueError("请先选中要落下的物体")
    render = scene.render
    fps = render.fps / render.fps_base
    start = scene.frame_current if v["start_frame"] < 0 else v["start_frame"]
    depsgraph = ctx.evaluated_depsgraph_get()
    plans = []
    for slot, obj in enumerate(objects):
        height = v["height"] or _auto_height(obj, depsgraph)
        offsets = logic.drop_offsets(height, fps, v["fall_time"], v["restitution"])
        plans.append((obj, float(obj.location.z), start + round(slot * v["stagger"] * fps), offsets))
    for obj, rest, first, offsets in plans:
        _key_z(obj, rest, first, offsets)
    frames = [min(first for _, _, first, _ in plans), max(first + len(o) - 1 for _, _, first, o in plans)]
    if v["focus"]:
        _frame_view(ctx)
    names = [obj.name for obj in objects]
    return Result(
        True, f"{len(names)} 个物体落下，第 {frames[0]}–{frames[1]} 帧", {"frames": frames, "objects": names}
    )


def _on_load(_dummy):
    logic.forget()
    _seen.clear()


_ROLE = Param("role", "enum", "讲解角色", default=logic.DEFAULT_ROLE, choices=logic.ROLES)
_MESSAGE = Param("message", "str", "说明", default="")
_INDEX = Param("index", "int", "步骤序号（从 0 起）", default=0, min=0, max=logic.MAX_STEPS - 1)

REGISTRY.add(
    Operation(
        id="interaction.cue_object",
        label="记录物体步骤",
        description="把场景中的物体记为一步演示；不改动选区",
        params=(_ROLE, _MESSAGE, Param("object", "str", "物体名", required=True)),
        run=_cue_object,
    )
)
REGISTRY.add(
    Operation(
        id="interaction.cue_point",
        label="记录空间标注",
        description="在世界坐标的一点记为一步演示；不改动选区",
        params=(
            _ROLE,
            _MESSAGE,
            Param("x", "float", "X", default=0.0),
            Param("y", "float", "Y", default=0.0),
            Param("z", "float", "Z", default=0.0),
        ),
        run=_cue_point,
    )
)
REGISTRY.add(
    Operation(
        id="interaction.pin_at_pointer",
        label="视口标注",
        description="在 3D 视口像素位置标注；命中物体则关联物体，否则用 3D 游标深度。不改动选区",
        params=(
            _ROLE,
            _MESSAGE,
            Param("x", "int", "视口 X 像素", required=True, min=0, max=16384),
            Param("y", "int", "视口 Y 像素", required=True, min=0, max=16384),
        ),
        run=_pin,
    )
)
REGISTRY.add(
    Operation(
        id="interaction.snapshot_selection",
        label="追加当前选区",
        description="把当前选中的物体按名称逐个记为演示步骤",
        params=(_ROLE, _MESSAGE),
        run=_snapshot,
    )
)
REGISTRY.add(
    Operation(
        id="interaction.narrate",
        label="解说开关",
        description="开启后，智能体、MCP 与定时操作的结果各记为一行解说步骤，显示在视口，只读取结果",
        params=(Param("enabled", "bool", "解说", default=True),),
        run=_narrate,
        agent=False,
    )
)
REGISTRY.add(
    Operation(
        id="interaction.set_recording",
        label="录制选区变化",
        description="开始或结束录制：录制期间，新选中的物体自动记为步骤（只读取选区）",
        params=(Param("enabled", "bool", "录制", default=True), _ROLE, _MESSAGE),
        run=_set_recording,
    )
)
REGISTRY.add(
    Operation(
        id="interaction.play",
        label="重播",
        description="从第一步开始按速度播放演示；只改动视口标注，不改动选区",
        params=(
            Param("speed", "enum", "速度", default="1", choices=tuple(logic.SPEEDS)),
            Param("duration", "float", "每步秒数", default=2.5, min=0.5, max=30),
        ),
        run=_play,
        undo=False,
    )
)
REGISTRY.add(
    Operation(
        id="interaction.pause",
        label="暂停",
        description="暂停重播",
        params=(),
        run=_pause,
        undo=False,
    )
)
REGISTRY.add(
    Operation(
        id="interaction.resume",
        label="继续",
        description="从当前步骤继续重播",
        params=(),
        run=_resume,
        undo=False,
    )
)
REGISTRY.add(
    Operation(
        id="interaction.stop",
        label="停止",
        description="停止重播和录制，隐藏标注",
        params=(),
        run=_stop,
        undo=False,
    )
)
REGISTRY.add(
    Operation(
        id="interaction.step",
        label="上一步 / 下一步",
        description="移动到相邻的演示步骤",
        params=(Param("direction", "enum", "方向", default="next", choices=("next", "previous")),),
        run=_step,
        undo=False,
    )
)
REGISTRY.add(
    Operation(
        id="interaction.jump_to_step",
        label="跳到步骤",
        description="展示指定序号的演示步骤",
        params=(_INDEX, Param("animate", "bool", "逐渐展开", default=True)),
        run=_jump_to,
        undo=False,
    )
)
REGISTRY.add(
    Operation(
        id="interaction.focus_step",
        label="定位到步骤",
        description="把视口中心移到该步骤的位置；不改动选区",
        params=(_INDEX,),
        run=_focus,
        undo=False,
    )
)
REGISTRY.add(
    Operation(
        id="interaction.remove_step",
        label="移除步骤",
        description="移除指定序号的演示步骤",
        params=(_INDEX,),
        run=_remove,
    )
)
REGISTRY.add(
    Operation(
        id="interaction.clear_steps",
        label="清空演示步骤",
        description="清空当前场景的全部演示步骤",
        params=(),
        run=_clear,
    )
)
REGISTRY.add(
    Operation(
        id="interaction.drop_in",
        label="落下入场",
        description="选中的物体从上方落下并弹跳着地；只写入 location Z 的线性关键帧，其它通道不变",
        params=(
            Param(
                "height",
                "float",
                "起始高度（米，0 为按包围盒自动）",
                default=0.0,
                min=0,
                max=1000,
                subtype="DISTANCE",
            ),
            Param("fall_time", "float", "首次触地时间（秒）", default=0.6, min=0.1, max=5),
            Param("restitution", "float", "回弹系数", default=0.35, min=0, max=0.8),
            Param("stagger", "float", "多物体错开（秒，按名称顺序）", default=0.08, min=0, max=2),
            Param("start_frame", "int", "起始帧（-1 为当前帧）", default=-1),
            Param("focus", "bool", "落下后视口对准该物体", default=True),
        ),
        run=_drop_in,
    )
)


def _on_invoke(op, actor, values, result):
    """Registry observer: an Agent, MCP or scheduled operation points at its targets while display is on."""
    scene = bpy.context.scene
    if scene is None or not hasattr(scene, "mr_demo"):
        return
    if scene.mr_demo.narrating and logic.should_narrate(op.id, actor):
        _append(
            bpy.context, logic.DEFAULT_ROLE, logic.narration(op.label, result.ok, result.message), op.label
        )
    if not logic.should_cue(op.id, actor, result.ok, scene.mr_demo.show):
        return
    selected = [obj.name for obj in bpy.context.view_layer.objects if obj.select_get()]
    for name in logic.cue_targets(result.outputs, selected):
        obj = scene.objects.get(name)
        if obj is not None:
            _append(bpy.context, logic.DEFAULT_ROLE, op.label, op.label, obj=obj)


def _no_window(what: str) -> Result:
    return Result(True, f"后台运行没有窗口，未{what}", {"changed": False})


def _view3d(ctx):
    screen = getattr(ctx, "screen", None)
    if bpy.app.background or getattr(ctx, "window", None) is None or screen is None:
        return None
    return next((a for a in screen.areas if a.type == "VIEW_3D"), None)


def _view_frame_object(ctx, v):
    obj = _object(ctx.scene, v["object"])
    area = _view3d(ctx)
    if area is None:
        return _no_window("对准视口")
    rv3d = area.spaces.active.region_3d
    rv3d.view_location = _center(obj)
    area.tag_redraw()
    return Result(True, f"视口已对准 {obj.name}（选区未改动）", {"changed": True})


def _view_workspace(ctx, v):
    window = getattr(ctx, "window", None)
    if bpy.app.background or window is None:
        return _no_window("切换工作区")
    workspace = bpy.data.workspaces.get(v["name"])
    if workspace is None:
        raise ValueError(f"没有工作区：{v['name']}")
    window.workspace = workspace
    return Result(True, f"已切换到工作区 {workspace.name}", {"changed": True})


REGISTRY.add(
    Operation(
        id="view.frame_object",
        label="对准物体",
        description="把 3D 视口的中心移到物体上，不改变选区；后台运行没有视口，只返回说明",
        params=(Param("object", "str", "物体名称", required=True),),
        run=_view_frame_object,
        undo=False,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="view.workspace",
        label="切换工作区",
        description="切换窗口的工作区（如 Layout、Modeling）；后台运行没有窗口，只返回说明",
        params=(Param("name", "str", "工作区名称", required=True),),
        run=_view_workspace,
        undo=False,
        effect="readonly",
    )
)


classes = (MR_PG_cue, MR_PG_demo)


def register():
    global _handler
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mr_demo = PointerProperty(type=MR_PG_demo)
    REGISTRY.add_observer(_on_invoke)
    bpy.app.handlers.load_post.append(_on_load)
    if not bpy.app.background:
        _handler = bpy.types.SpaceView3D.draw_handler_add(draw, (), "WINDOW", "POST_PIXEL")


def unregister():
    global _handler
    REGISTRY.remove_observer(_on_invoke)
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    if _handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handler, "WINDOW")
        _handler = None
    if _on_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load)
    logic.forget()
    _seen.clear()
    reset_overlay()
    del bpy.types.Scene.mr_demo
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
