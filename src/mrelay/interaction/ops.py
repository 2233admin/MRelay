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
from bpy_extras import view3d_utils
from mathutils import Vector

from ..core.ops import REGISTRY, Operation, Param, Result
from . import logic
from .overlay import draw

_handler = None
_last: dict[int, float] = {}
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
    playing: BoolProperty(options={"SKIP_SAVE"})
    recording: BoolProperty(options={"SKIP_SAVE"})
    phase: FloatProperty(min=0, max=1, default=1, options={"SKIP_SAVE"})


def _redraw():
    for wm in bpy.data.window_managers:
        for win in wm.windows:
            for area in win.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()


def _activate(scene):
    _last[scene.as_pointer()] = time.monotonic()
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
    cfg.playing = False
    cfg.phase = 0
    _activate(scene)
    return step


def _jump(ctx, index: int, animate: bool = True):
    cfg = ctx.scene.mr_demo
    if not cfg.steps:
        raise ValueError("先记录至少一个步骤")
    cfg.index = logic.clamp_index(index, len(cfg.steps))
    cfg.phase = 0 if animate else 1
    cfg.show = True
    _activate(ctx.scene)


def advance(ctx, elapsed: float) -> None:
    cfg = ctx.scene.mr_demo
    if not cfg.steps:
        cfg.playing = False
        return
    cfg.index = logic.clamp_index(cfg.index, len(cfg.steps))
    speed, single = logic.speed_factor(cfg.speed)
    cfg.phase = logic.advance_phase(cfg.phase, elapsed, speed, cfg.duration)
    following = logic.next_step(cfg.index, len(cfg.steps), cfg.phase, cfg.playing, single)
    if following is None:
        if cfg.phase >= 1 and cfg.playing:
            cfg.playing = False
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
    visited = set()
    for wm in bpy.data.window_managers:
        for win in wm.windows:
            scene = win.scene
            if not scene or scene.as_pointer() in visited or not hasattr(scene, "mr_demo"):
                continue
            key = scene.as_pointer()
            visited.add(key)
            cfg = scene.mr_demo
            if not (cfg.recording or cfg.playing or (cfg.show and cfg.phase < 1)):
                continue
            with bpy.context.temp_override(window=win):
                if cfg.recording:
                    record_changes(bpy.context)
                elapsed = min(0.25, now - _last.get(key, now))
                _last[key] = now
                advance(bpy.context, max(0, elapsed))
            active = True
    if active:
        _redraw()
        return 1 / 30
    return None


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
    cfg.playing = False
    cfg.role = logic.role_or_default(v["role"])
    cfg.message = logic.clean_message(v["message"], "")
    _seen.pop(scene.as_pointer(), None)
    if cfg.recording:
        record_changes(ctx)
        _activate(scene)
    return Result(True, "录制中" if cfg.recording else "已停止录制")


def _play(ctx, v):
    cfg = ctx.scene.mr_demo
    cfg.recording = False
    cfg.speed = v["speed"]
    cfg.duration = v["duration"]
    _jump(ctx, 0)
    cfg.playing = True
    return Result(True, "开始重播", {"steps": len(cfg.steps)})


def _pause(ctx, v):
    ctx.scene.mr_demo.playing = False
    return Result(True, "已暂停")


def _resume(ctx, v):
    cfg = ctx.scene.mr_demo
    if not cfg.steps:
        raise ValueError("请先添加步骤")
    cfg.recording = False
    cfg.playing = True
    _activate(ctx.scene)
    return Result(True, "继续重播")


def _stop(ctx, v):
    cfg = ctx.scene.mr_demo
    cfg.show = cfg.playing = cfg.recording = False
    cfg.phase = 1
    return Result(True, "已停止")


def _step(ctx, v):
    cfg = ctx.scene.mr_demo
    cfg.playing = cfg.recording = False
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
    cfg = ctx.scene.mr_demo
    if not cfg.steps:
        raise ValueError("没有可移除的步骤")
    cfg.steps.remove(logic.clamp_index(v["index"], len(cfg.steps)))
    cfg.index = logic.clamp_index(cfg.index, len(cfg.steps))
    cfg.playing = False
    cfg.show = bool(cfg.steps)
    cfg.phase = 1
    return Result(True, f"剩余 {len(cfg.steps)} 步")


def _clear(ctx, v):
    cfg = ctx.scene.mr_demo
    cfg.steps.clear()
    cfg.index = 0
    cfg.show = cfg.playing = cfg.recording = False
    cfg.phase = 1
    return Result(True, "已清空")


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

classes = (MR_PG_cue, MR_PG_demo)


def register():
    global _handler
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mr_demo = PointerProperty(type=MR_PG_demo)
    if not bpy.app.background:
        _handler = bpy.types.SpaceView3D.draw_handler_add(draw, (), "WINDOW", "POST_PIXEL")


def unregister():
    global _handler
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    if _handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handler, "WINDOW")
        _handler = None
    _last.clear()
    _seen.clear()
    del bpy.types.Scene.mr_demo
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
