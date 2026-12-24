# SPDX-License-Identifier: GPL-3.0-only
"""Per-scene object walkthroughs with native Blender selection and world pins."""
import time

import bpy
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty,
                       FloatVectorProperty, IntProperty, PointerProperty, StringProperty)
from bpy_extras import view3d_utils
from mathutils import Vector

from .motion import demo_pace
from .overlay import COLORS, draw
from . import demo_bar

MAX_STEPS = 1024
_handler = None
_last = {}
_seen = {}


class MR_PG_native_cue(bpy.types.PropertyGroup):
    role: StringProperty()
    message: StringProperty(name="说明",maxlen=240)
    obj: PointerProperty(type=bpy.types.Object)
    target: StringProperty()
    has_target: BoolProperty()
    local: FloatVectorProperty(size=3)
    world: FloatVectorProperty(size=3)


class MR_PG_native_demo(bpy.types.PropertyGroup):
    steps: CollectionProperty(type=MR_PG_native_cue)
    role: EnumProperty(name="讲解角色", items=[(role,role,'') for role in COLORS])
    message: StringProperty(name="说明",maxlen=240)
    speed: EnumProperty(name="速度",items=[(key,label,'') for key,label in
        [('0.5','0.5×'),('1','1×'),('2','2×'),('4','4×'),('step','逐步')]],default='1')
    duration: FloatProperty(name="每步秒数",default=2.5,min=0.5,max=30)
    index: IntProperty(default=0,min=0)
    show: BoolProperty(name="显示角色指针",default=False)
    playing: BoolProperty(options={'SKIP_SAVE'})
    paused: BoolProperty(options={'SKIP_SAVE'})
    recording: BoolProperty(options={'SKIP_SAVE'})
    phase: FloatProperty(min=0,max=1,default=1,options={'SKIP_SAVE'})
    select_on_play: BoolProperty(name="回放时同步选区",default=False)


def _redraw():
    for wm in bpy.data.window_managers:
        for win in wm.windows:
            for area in win.screen.areas:
                if area.type=='VIEW_3D':
                    area.tag_redraw()


def _activate(scene):
    _last[scene.as_pointer()] = time.monotonic()
    if not bpy.app.background and not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick,first_interval=0.02)
    _redraw()


def _center(obj):
    if obj.type in {'EMPTY','CAMERA','LIGHT','SPEAKER'}:
        return obj.matrix_world.translation.copy()
    return obj.matrix_world @ (sum((Vector(p) for p in obj.bound_box),Vector()) / 8)


def cue(ctx, role, message, obj=None, *, point=None):
    """Append a labelled object or world point without touching the user's selection."""
    scene = ctx.scene
    cfg = scene.mr_native_demo
    if isinstance(obj,str):
        if obj not in scene.objects:
            raise ValueError("物体不在当前场景")
        obj = scene.objects[obj]
    if obj and scene.objects.get(obj.name) != obj:
        raise ValueError("物体不在当前场景")
    if len(cfg.steps) >= MAX_STEPS:
        cfg.recording = False
        raise ValueError("当前场景已达 1024 步，请先整理步骤")
    position = Vector(point) if point is not None else _center(obj) if obj else scene.cursor.location.copy()
    step = cfg.steps.add()
    step.role = role if role in COLORS else "复核"
    step.message = ' '.join(str(message).split())[:239] or (obj.name if obj else step.role)
    step.obj = obj
    step.target = obj.name if obj else "空间标注" if point is not None else "说明"
    step.has_target = obj is not None or point is not None
    step.world = position
    if obj:
        step.local = obj.matrix_world.inverted_safe() @ position
    cfg.index = len(cfg.steps)-1
    cfg.show = True
    cfg.playing = False
    cfg.paused = False
    cfg.phase = 0
    _activate(scene)
    return step


def _select(ctx,obj):
    if (not obj or ctx.mode!='OBJECT' or ctx.view_layer.objects.get(obj.name)!=obj
            or not obj.visible_get() or obj.hide_select):
        return False
    for other in ctx.selected_objects:
        other.select_set(False)
    obj.select_set(True)
    ctx.view_layer.objects.active = obj
    return True


def jump(ctx,index,animate=True):
    cfg = ctx.scene.mr_native_demo
    if not cfg.steps:
        raise ValueError("先记录至少一个步骤")
    cfg.index = min(max(index,0), len(cfg.steps)-1)
    cfg.phase = 0 if animate else 1
    cfg.paused = False
    cfg.show = True
    if cfg.select_on_play:
        _select(ctx,cfg.steps[cfg.index].obj)
    _activate(ctx.scene)


def advance(ctx,elapsed):
    """Independent of frame rate; all scene access remains on Blender's main thread."""
    cfg = ctx.scene.mr_native_demo
    if cfg.paused:
        return
    if not cfg.steps:
        cfg.playing = False
        return
    if cfg.index >= len(cfg.steps):
        cfg.index = len(cfg.steps)-1
    speed, single = demo_pace(cfg)
    cfg.phase = min(1,cfg.phase + elapsed*speed/cfg.duration)
    if cfg.phase >= 1 and cfg.playing:
        if single or cfg.index+1 == len(cfg.steps):
            cfg.playing = False
        else:
            jump(ctx,cfg.index+1)


def record_changes(ctx):
    scene = ctx.scene
    key = scene.as_pointer()
    cfg = scene.mr_native_demo
    current = {obj.as_pointer():obj for obj in ctx.selected_objects}
    previous = _seen.get(key,set())
    for obj in sorted((obj for k,obj in current.items() if k not in previous),key=lambda ob:ob.name):
        if len(cfg.steps) >= MAX_STEPS:
            cfg.recording = False
            break
        cue(ctx,cfg.role,cfg.message or obj.name,obj)
    _seen[key] = set(current)


def _tick():
    now = time.monotonic()
    active = False
    visited = set()
    for wm in bpy.data.window_managers:
        for win in wm.windows:
            scene = win.scene
            if not scene or scene.as_pointer() in visited or not hasattr(scene,'mr_native_demo'):
                continue
            key = scene.as_pointer()
            visited.add(key)
            cfg = scene.mr_native_demo
            if not (cfg.recording or cfg.playing or (cfg.show and not cfg.paused and cfg.phase<1)):
                continue
            with bpy.context.temp_override(window=win):
                if cfg.recording:
                    record_changes(bpy.context)
                elapsed = min(0.25,now-_last.get(key,now))
                _last[key] = now
                advance(bpy.context,max(0,elapsed))
            active = True
    if active:
        _redraw()
        return 1/30
    return None


def _view_region(ctx):
    if not ctx.area or ctx.area.type!='VIEW_3D':
        raise ValueError("请从 3D 视口操作")
    return next(r for r in ctx.area.regions if r.type=='WINDOW')


def ray_hit(ctx, region, xy):
    rv3d = ctx.space_data.region_3d
    origin = view3d_utils.region_2d_to_origin_3d(region,rv3d,xy)
    direction = view3d_utils.region_2d_to_vector_3d(region,rv3d,xy)
    found,position,_,_,obj,_ = ctx.scene.ray_cast(ctx.evaluated_depsgraph_get(),origin,direction)
    if found and obj:
        return obj.original,position
    return None, view3d_utils.region_2d_to_location_3d(region,rv3d,xy,ctx.scene.cursor.location)


class MR_OT_mouse(bpy.types.Operator):
    bl_idname = "mrelay.pointer"
    bl_label = "视口交互"
    bl_options = {'UNDO'}
    action: StringProperty(options={'HIDDEN'})

    def invoke(self,ctx,event):
        if ctx.mode!='OBJECT':
            self.report({'WARNING'},"请切换到物体模式")
            return {'CANCELLED'}
        region = _view_region(ctx)
        if self.action=='box':
            with ctx.temp_override(region=region):
                result = bpy.ops.view3d.select_box('INVOKE_DEFAULT',wait_for_input=True,mode='SET')
                return {'CANCELLED'} if 'CANCELLED' in result else {'FINISHED'}
        self._area = ctx.area
        self._region = region
        ctx.area.header_text_set("左键点击网格或空白处 · 右键 / Esc 取消")
        ctx.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def cancel(self,ctx):
        try:
            self._area.header_text_set(None)
        except ReferenceError:
            pass

    def modal(self,ctx,event):
        if event.type in {'ESC','RIGHTMOUSE'}:
            self.cancel(ctx)
            return {'CANCELLED'}
        if event.type != 'LEFTMOUSE' or event.value!='PRESS':
            return {'PASS_THROUGH'}
        try:
            region = self._region
            xy = (event.mouse_x-region.x,event.mouse_y-region.y)
            if not (0<=xy[0]<region.width and 0<=xy[1]<region.height):
                return {'CANCELLED'}
            with ctx.temp_override(area=self._area,region=region):
                cfg = ctx.scene.mr_native_demo
                if self.action=='pick':
                    bpy.ops.view3d.select(location=xy,extend=event.shift,deselect_all=not event.shift)
                    obj = ctx.view_layer.objects.active
                    if obj and obj.select_get() and not cfg.recording:
                        cue(ctx,cfg.role,cfg.message or obj.name,obj)
                else:
                    obj,point = ray_hit(ctx,region,xy)
                    cue(ctx,cfg.role,cfg.message or "标注",obj,point=point)
            return {'FINISHED'}
        except Exception as exc:
            self.report({'WARNING'},str(exc))
            return {'CANCELLED'}
        finally:
            self.cancel(ctx)


class MR_OT_demo(bpy.types.Operator):
    bl_idname = "mrelay.demo"
    bl_label = "演示步骤"
    bl_options = {'UNDO'}
    action: StringProperty(options={'HIDDEN'})

    def invoke(self,ctx,event):
        if self.action=='clear':
            return ctx.window_manager.invoke_confirm(self,event,title="清空本场景的所有演示步骤？")
        return self.execute(ctx)

    def execute(self,ctx):
        cfg = ctx.scene.mr_native_demo
        action = self.action
        try:
            if action=='record':
                cfg.recording = not cfg.recording
                cfg.playing = False
                _seen.pop(ctx.scene.as_pointer(),None)
                if cfg.recording:
                    record_changes(ctx)
                    _activate(ctx.scene)
            elif action=='snapshot':
                objects = sorted(ctx.selected_objects,key=lambda obj:obj.name)
                if not objects or len(objects)+len(cfg.steps)>MAX_STEPS:
                    raise ValueError("需选中物体，且总计不超过 1024 步")
                for obj in objects:
                    cue(ctx,cfg.role,cfg.message or obj.name,obj)
            elif action=='play':
                cfg.recording = False
                jump(ctx,0)
                cfg.playing = True
            elif action=='pause':
                if not cfg.steps:
                    raise ValueError("请先添加步骤")
                cfg.recording = False
                cfg.playing = not cfg.playing
                cfg.paused = not cfg.playing
                if cfg.playing:
                    _activate(ctx.scene)
            elif action=='stop':
                cfg.show = cfg.playing = cfg.recording = cfg.paused = False
                cfg.phase = 1
            elif action in {'next','previous','show'}:
                cfg.playing = cfg.recording = False
                jump(ctx,cfg.index+{'next':1,'previous':-1,'show':0}[action])
            elif action=='focus':
                if not _select(ctx,cfg.steps[cfg.index].obj):
                    raise ValueError("目标已移除、不可选，或此步骤是空间标注")
                if ctx.area and ctx.area.type=='VIEW_3D':
                    with ctx.temp_override(region=_view_region(ctx)):
                        bpy.ops.view3d.view_selected(use_all_regions=False)
            elif action in {'clear','remove'}:
                cfg.playing = cfg.recording = False
                if action=='clear':
                    cfg.steps.clear()
                elif cfg.steps:
                    cfg.steps.remove(cfg.index)
                cfg.index = max(0,min(cfg.index,len(cfg.steps)-1))
                cfg.show = bool(cfg.steps)
                cfg.phase = 1
            else:
                raise ValueError("未知演示操作")
            _redraw()
            return {'FINISHED'}
        except Exception as exc:
            self.report({'WARNING'},str(exc))
            return {'CANCELLED'}


class MR_UL_steps(bpy.types.UIList):
    def draw_item(self,context,layout,data,item,icon,active_data,active_propname,index):
        layout.label(text=f"{index+1}  {item.role} · {item.message}")


def _button(layout,key,label,mouse=False):
    layout.operator("mrelay.pointer" if mouse else "mrelay.demo",text=label).action=key


class MR_PT_demo(bpy.types.Panel):
    bl_label = "演示与标注"
    bl_category = "MRelay"
    bl_region_type = 'UI'
    bl_space_type = 'VIEW_3D'
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self,ctx):
        ui = self.layout
        cfg = ctx.scene.mr_native_demo
        ui.prop(cfg,"role")
        ui.prop(cfg,"message")
        row = ui.row(align=True)
        for key,label in [('pick','点选'),('pin','标注'),('box','框选')]:
            _button(row,key,label,True)
        ui.label(text="空白处标注使用 3D 游标深度")
        row = ui.row(align=True)
        _button(row,'record',"结束录制" if cfg.recording else "录制选区变化")
        _button(row,'snapshot',"追加当前选区")
        if not cfg.steps:
            return
        ui.prop(cfg,"show")
        ui.template_list('MR_UL_steps','',cfg,'steps',cfg,'index',rows=4)
        if cfg.index<len(cfg.steps):
            ui.prop(cfg.steps[cfg.index],"message")
        row = ui.row(align=True)
        for key,label in [('show','展示'),('focus','定位物体'),('remove','移除')]:
            _button(row,key,label)
        ui.prop(cfg,"speed",expand=True)
        ui.prop(cfg,"duration")
        ui.prop(cfg,"select_on_play")
        row = ui.row(align=True)
        for key,label in [('play','重播'),('pause','暂停' if cfg.playing else '继续'),('stop','停止')]:
            _button(row,key,label)
        row = ui.row(align=True)
        for key,label in [('previous','上一步'),('next','下一步'),('clear','清空')]:
            _button(row,key,label)


classes = (MR_PG_native_cue,MR_PG_native_demo,MR_OT_mouse,MR_OT_demo,MR_UL_steps,MR_PT_demo,
           demo_bar.MR_OT_bar_click,demo_bar.MR_GT_demo_bar,demo_bar.MR_GGT_demo_bar)


def register():
    global _handler
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.mr_native_demo = PointerProperty(type=MR_PG_native_demo)
    if not bpy.app.background:
        _handler = bpy.types.SpaceView3D.draw_handler_add(draw,(),'WINDOW','POST_PIXEL')


def unregister():
    global _handler
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    if _handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handler,'WINDOW')
        _handler = None
    _last.clear()
    _seen.clear()
    del bpy.types.Scene.mr_native_demo
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
