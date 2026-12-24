# SPDX-License-Identifier: GPL-3.0-only
# Tripo InfHeartOS src/studio/gui/components/demo_bar.py:61-87,127-163 and
# src/studio/gui/components/stage_bar.py:221-250. MRelay 2026-12-14:
# native Blender gizmo, Chinese controls and viewport-safe layout.
"""No global mouse handler. Activate only on release inside the pressed control."""
from dataclasses import dataclass
from enum import Enum

import bpy
import gpu

from .. import palette as p
from .overlay import _rect, _text, viewport_bounds


class DemoBarState(Enum):
    PLAYING = "playing"
    PAUSED = "paused"
    ENDED = "ended"
    STOPPED = "stopped"


@dataclass(frozen=True)
class DemoBarSpec:
    text: str
    state: DemoBarState
    count: str
    speed: str
    identity: tuple
    progress: float
    approve: str = ""
    stage: bool = False
    recording: bool = False
    try_it: bool = False
    can_pause: bool = True


def snapshot(ctx):
    from .. import automation
    job=automation.active
    if job:
        if (ctx.window!=job['window'] or ctx.scene.name!=job['scene']
                or job['index']>=len(job['steps'])
                or not (job.get('show_demo') or job['plan'].get('team'))):
            return None
        index=job['index']
        role=job['steps'][index]
        stage=job.get('stage')
        track=stage.get(role) if stage else None
        held=job['awaiting'] or job['paused']
        allow=track and track.waiting=='approve' and not (held or track.paused)
        title='等待审批' if job['awaiting'] else '已暂停' if held else '等待确认' if allow else '执行中'
        return DemoBarSpec(role+' · '+title, DemoBarState.PAUSED if held else DemoBarState.PLAYING,
            f"{index+1} / {len(job['steps'])}", ctx.window_manager.mr_studio.speed if stage else '',
            ('job',str(job['folder']),index,role,job['revision']),index/len(job['steps']),
            approve='放行此步' if allow else '',stage=True,can_pause=not job['awaiting'])
    cfg=ctx.scene.mr_native_demo
    if not cfg.show or not cfg.steps or cfg.index>=len(cfg.steps):
        return None
    step=cfg.steps[cfg.index]
    state=DemoBarState.PLAYING if cfg.playing else DemoBarState.PAUSED
    if cfg.recording:
        state=DemoBarState.STOPPED
    elif not cfg.playing and not cfg.paused and cfg.index+1==len(cfg.steps) and cfg.phase>=1:
        state=DemoBarState.ENDED
    status='录制中' if cfg.recording else '已结束' if state==DemoBarState.ENDED else step.role
    return DemoBarSpec(status+' · '+step.message,state,f'{cfg.index+1} / {len(cfg.steps)}',
        cfg.speed,('demo',ctx.scene.as_pointer(),step.as_pointer(),cfg.index),
        (cfg.index+cfg.phase)/len(cfg.steps),recording=cfg.recording,try_it=bool(step.obj))


def _buttons(spec,unit):
    """Preserve demo/stage playback states, ordering and conditional actions."""
    speed='逐步' if spec.speed.lower()=='step' else spec.speed+'×'
    square=46*unit
    pause=('pause','暂停',square) if spec.state is DemoBarState.PLAYING else ('play','继续',square)
    if spec.recording:
        return [('record','结束录制',76*unit)]
    if spec.stage:
        buttons=[]
        if spec.approve:
            buttons.append(('approve',spec.approve,76*unit))
        if spec.can_pause:
            buttons.append(pause)
        if spec.speed:
            buttons.append(('speed',speed,52*unit))
        return buttons+[('feedback','补充指令',76*unit),('stop','停止',square)]
    if spec.state is DemoBarState.ENDED:
        buttons=[('again','再看一次',76*unit)]
        if spec.try_it:
            buttons.append(('focus','定位物体',76*unit))
        return buttons+[('close','关闭',square)]
    return [('back','上步',square),pause,('forward','下步',square),('replay','重播',square),
            ('speed',speed,52*unit),('close','关闭',square)]


def layout(spec,left,right,height,obstacle=None,unit=1.):
    """Use a single free bottom interval. Suppress controls on cramped views."""
    bottom,bar_height=14*unit,42*unit
    if height<195*unit:
        return None
    lanes=[(left,right)]
    if obstacle:
        x,y,w,h=obstacle
        if y<bottom+bar_height+8*unit and y+h>bottom-8*unit:
            lanes=[(left,min(right,x-8*unit)),(max(left,x+w+8*unit),right)]
    lo,hi=max(lanes,key=lambda pair:pair[1]-pair[0])
    pad,gap=7*unit,4*unit
    buttons=_buttons(spec,unit)
    controls=sum(item[2] for item in buttons)+gap*(len(buttons)-1)
    width=min(hi-lo,controls+320*unit)
    if width<controls+100*unit:
        return None
    x=lo+(hi-lo-width)/2
    cursor=x+width-pad-controls
    caption=cursor-x-2*pad
    buttons_out=[]
    for action,label,w in buttons:
        buttons_out.append((action,label,cursor,bottom+pad,w,bar_height-pad*2))
        cursor+=w+gap
    return (x,bottom,width,bar_height),caption,buttons_out


def geometry(ctx,spec):
    if spec and spec.stage and not bpy.app.background:
        from .. import automation
        if automation.active and automation.active.get('stage'):
            return None
    if not spec or not ctx.region or ctx.region.type!='WINDOW':
        return None
    from ..production.display_scale import resolve_display_scale
    unit=min(1.8,max(.8,resolve_display_scale(ctx.preferences,None)*2))
    left,bottom,right,top=viewport_bounds(ctx)
    out=layout(spec,left+14,right-14,top-bottom,unit=unit)
    if out is None or not bottom:
        return out
    (x,y,w,h),caption,buttons=out
    return ((x,y+bottom,w,h),caption,
            [(a,label,bx,by+bottom,bw,bh) for a,label,bx,by,bw,bh in buttons])


def hit(geometry,point):
    if geometry:
        for action,_,x,y,w,h in geometry[2]:
            if x<=point[0]<x+w and y<=point[1]<y+h:
                return action
    return ''


def dispatch(ctx,spec,action):
    if not spec or action not in {key for key,_,_ in _buttons(spec,1)}:
        return {'CANCELLED'}
    if action=='speed':
        settings=ctx.window_manager.mr_studio if spec.stage else ctx.scene.mr_native_demo
        speeds=('0.5','1','2','4','STEP' if spec.stage else 'step')
        settings.speed=speeds[(speeds.index(settings.speed)+1)%len(speeds)]
        return {'FINISHED'}
    if spec.stage:
        if action=='approve':
            return bpy.ops.mrelay.stage_action(role=spec.identity[3],action='approve')
        return bpy.ops.mrelay.production(action='pause' if action=='play' else action)
    if action=='play' and spec.speed=='step' and ctx.scene.mr_native_demo.phase>=1:
        action='forward'
    key={'back':'previous','forward':'next','play':'pause','replay':'play',
         'again':'play','close':'stop'}.get(action,action)
    return bpy.ops.mrelay.demo(action=key)


class MR_OT_bar_click(bpy.types.Operator):
    """Only live between a control press and its release, never a global listener."""
    bl_idname='mrelay.bar_click'
    bl_label='演示栏操作'
    bl_options={'INTERNAL'}

    def invoke(self,ctx,event):
        spec=snapshot(ctx)
        placement=geometry(ctx,spec)
        key=hit(placement,(event.mouse_region_x,event.mouse_region_y))
        if not key or event.type!='LEFTMOUSE' or event.value!='PRESS':
            return {'CANCELLED'}
        self.pressed=(spec.identity,placement,key,event.mouse_x,event.mouse_y)
        ctx.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self,ctx,event):
        identity,frame,key,x,y=self.pressed
        if event.type in {'ESC','RIGHTMOUSE','WINDOW_DEACTIVATE'}:
            return {'CANCELLED','PASS_THROUGH'}
        if event.type in {'MOUSEMOVE','LEFTMOUSE'} and (abs(event.mouse_x-x)>6 or abs(event.mouse_y-y)>6):
            return {'CANCELLED','PASS_THROUGH'}
        if event.type!='LEFTMOUSE' or event.value!='RELEASE':
            return {'PASS_THROUGH'}
        # Let the stage input operator release its own mouse hold too.
        spec=snapshot(ctx)
        if (not spec or spec.identity!=identity or geometry(ctx,spec)!=frame
                or hit(frame,(event.mouse_region_x,event.mouse_region_y))!=key):
            return {'CANCELLED','PASS_THROUGH'}
        return dispatch(ctx,spec,key) | {'PASS_THROUGH'}


class MR_GT_demo_bar(bpy.types.Gizmo):
    bl_idname='MR_GT_demo_bar'
    __slots__=('hover','frame')

    def setup(self):
        self.hover=''
        self.frame=None
        self.use_draw_modal=True
        self.use_draw_hover=False
        self.use_event_handle_all=True

    def draw(self,ctx):
        spec=snapshot(ctx)
        placement=geometry(ctx,spec)
        self.frame=None
        if not placement:
            return
        (x,y,w,h),caption,buttons=placement
        unit=h/42
        shader=gpu.shader.from_builtin('UNIFORM_COLOR')
        blend=gpu.state.blend_get()
        gpu.state.blend_set('ALPHA')
        try:
            _rect(shader,x,y,w,h,p.SURFACE)
            _rect(shader,x,y,w*min(1.,max(0.,spec.progress)),2*unit,p.ACCENT)
            _text(x+8*unit,y+16*unit,spec.count+'   '+spec.text,p.TEXT,round(13*unit),caption)
            for key,label,bx,by,bw,bh in buttons:
                color=p.HOVER if key==self.hover else p.ACCENT if key=="approve" else p.RAISED
                _rect(shader,bx,by,bw,bh,color)
                fg=p.INK if color==p.ACCENT else p.TEXT
                _text(bx+9*unit,by+9*unit,label,fg,round(13*unit),bw-12*unit)
            self.frame=(spec.identity,placement)
        finally:
            gpu.state.blend_set(blend)

    def test_select(self,ctx,location):
        spec=snapshot(ctx)
        placement=geometry(ctx,spec)
        key=hit(placement,location) if spec and self.frame==(spec.identity,placement) else ''
        if self.hover!=key:
            self.hover=key
            ctx.area.tag_redraw()
        return 0 if key else -1

    def invoke(self,ctx,event):
        if event.type!='LEFTMOUSE' or event.value!='PRESS' or any((event.alt,event.ctrl,event.shift,event.oskey)):
            return {'CANCELLED'}
        if self.test_select(ctx,(event.mouse_region_x,event.mouse_region_y))<0:
            return {'CANCELLED'}
        # A native gizmo can consume release itself. Give this gesture to
        # a short-lived operator so action and release use the same frame.
        result=bpy.ops.mrelay.bar_click('INVOKE_DEFAULT')
        return {'FINISHED'} if 'RUNNING_MODAL' in result else {'CANCELLED'}


class MR_GGT_demo_bar(bpy.types.GizmoGroup):
    bl_idname='MR_GGT_demo_bar'
    bl_label='MRelay 演示控制'
    bl_space_type='VIEW_3D'
    bl_region_type='WINDOW'
    bl_options={'PERSISTENT','SHOW_MODAL_ALL'}

    @classmethod
    def poll(cls,ctx):
        return bool(ctx.scene and hasattr(ctx.scene,'mr_native_demo') and snapshot(ctx))

    def setup(self,ctx):
        self.gizmos.new(MR_GT_demo_bar.bl_idname)
