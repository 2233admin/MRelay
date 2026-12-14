# SPDX-License-Identifier: GPL-3.0-only
"""Viewport workbench. Only dragging the header holds a modal interaction."""
import bpy
from bpy.props import BoolProperty,StringProperty
from . import view
from .floating_panel import FloatingPanelState
from .. import automation,crew,studio,conversation,scheduling

def field(wm):
    st=wm.mr_studio
    if st.section=='CHAT':return wm.mr_chat,'question','输入消息'
    if st.section=='SKILLS':return wm.mrelay_skills,'query','搜索技能'
    if automation.active or st.proposal or st.busy:return wm.mr_run,'change','补充指令'
    return st,'brief','制作目标'

def send(ctx):
    wm=ctx.window_manager
    st=wm.mr_studio
    owner,prop,_=field(wm)
    if not getattr(owner,prop).strip():
        return bpy.ops.mrelay.workbench_edit('INVOKE_DEFAULT',submit=True)
    if prop=='question':return bpy.ops.mrelay.chat(mode='send')
    if prop=='change':return bpy.ops.mrelay.production(action='queue' if st.busy else 'revise')
    if prop=='brief':return bpy.ops.mrelay.studio(action='plan')
    return {'FINISHED'}

class MR_OT_edit(bpy.types.Operator):
    bl_idname='mrelay.workbench_edit'
    bl_label='编辑'
    submit:BoolProperty()
    prop:StringProperty()
    def invoke(self,ctx,event):
        owner,self.prop,title=field(ctx.window_manager)
        self.old=getattr(owner,self.prop)
        return ctx.window_manager.invoke_props_dialog(self,width=480,title=title,confirm_text='发送' if self.submit else '确定')
    def draw(self,ctx):
        owner,prop,_=field(ctx.window_manager)
        if prop==self.prop:
            self.layout.activate_init=True
            self.layout.prop(owner,prop,text='')
    def cancel(self,ctx):
        owner,prop,_=field(ctx.window_manager)
        if prop==self.prop:setattr(owner,prop,self.old)
    def execute(self,ctx):
        if self.submit and field(ctx.window_manager)[1]==self.prop:
            owner,prop,_=field(ctx.window_manager)
            if getattr(owner,prop).strip():return send(ctx)
        return {'FINISHED'}

class MR_OT_tools(bpy.types.Operator):
    bl_idname='mrelay.workbench_tools'
    bl_label='MRelay 0.1'
    mode:StringProperty()
    def invoke(self,ctx,event):return ctx.window_manager.invoke_popup(self,width=460)
    def execute(self,ctx):return {'FINISHED'}
    def draw(self,ctx):
        wm=ctx.window_manager
        st=wm.mr_studio
        ui=self.layout
        if self.mode=='toolbox' or self.mode.startswith('panel:'):
            from .. import modeling,shots,passes,usd_io,board,generation,composition,assistant_tools
            panels=[modeling.MRELAY_PT_modeling,shots.MR_PT_shots,studio.MR_PT_picture_model,
                    board.MR_PT_sheet,generation.MR_PT_generation,passes.MR_PT_passes,
                    usd_io.MR_PT_usd,composition.MR_PT_stage,assistant_tools.MR_PT_tools]
            if self.mode=='toolbox':
                grid=ui.grid_flow(columns=2,even_columns=True,align=False)
                grid.operator_context='INVOKE_DEFAULT'
                for i,panel in enumerate(panels):
                    grid.operator('mrelay.workbench_tools',text=panel.bl_label).mode='panel:'+str(i)
            else:
                panel=panels[int(self.mode.split(':')[1])]
                ui.label(text=panel.bl_label)
                panel.draw(self,ctx)
        elif self.mode=='zoom':
            ui.prop(st,'panel_zoom',slider=True)
            ui.prop(st,'spacing')
        elif self.mode=='recipient':ui.prop(st,'recipient',expand=True)
        elif st.section=='TIMER':scheduling.MR_PT_schedule.draw(self,ctx)
        elif st.section=='CHAT':conversation.MRCHAT_PT_conversation.draw(self,ctx)
        elif st.section=='SKILLS':
            from ..skills.ui import MR_PT_skills
            MR_PT_skills.draw(self,ctx)
        else:
            cfg=wm.mr_run
            if not st.proposal and not automation.active:
                ui.label(text='批准后的制作与交付')
                for key in ('isolated','usd','preview'):ui.prop(cfg,key)
            if st.skill:ui.operator('mrelay.studio',text='取消所选技能').action='clear_skill'
            automation.controls(ui,ctx)
            from ..automation import replay
            if replay.MR_PT_replay.poll(ctx):ui.operator('mrelay.replay')

def press(ctx,state,key):
    wm=ctx.window_manager
    st=wm.mr_studio
    ui=wm.mrelay_skills
    def tools(mode='details'):bpy.ops.mrelay.workbench_tools('INVOKE_DEFAULT',mode=mode)
    if key=='close':st.floating=False
    elif key=='min':state.small=not state.small
    elif key.startswith('tab:'):
        st.section=key.split(':')[1]
        state.page=0
    elif key in ('team','demo'):
        if not st.busy and not st.proposal and not automation.active:setattr(st,key,not getattr(st,key))
    elif key=='speed':st.speed=crew.SPEEDS[(crew.SPEEDS.index(st.speed)+1)%len(crew.SPEEDS)]
    elif key.startswith('role:'):
        role=key.split(':')[1]
        st.recipient='all' if st.recipient==role else role
    elif key in ('input','search'):
        if automation.active and key=='input':automation.active['paused']=True
        state.page=0
        bpy.ops.mrelay.workbench_edit('INVOKE_DEFAULT')
    elif key=='send':send(ctx)
    elif key in ('pause','stop','discard'):bpy.ops.mrelay.production(action=key)
    elif key in ('brief','new','cancel'):bpy.ops.mrelay.chat(mode=key)
    elif key=='scene':wm.mr_chat.scene_info=not wm.mr_chat.scene_info
    elif key in ('prev','next'):
        n=sum(view._matches(it,ui.query) for it in ui.catalog)
        state.page=max(0,min((n-1)//8,state.page+(1 if key=='next' else -1)))
    elif key.startswith('skill:'):ui.selected=int(key.split(':')[1])
    elif key=='action':bpy.ops.mrelay.skill_action('INVOKE_DEFAULT',key=ui.catalog[ui.selected].key)
    elif key in ('link','use','reload'):
        bpy.ops.mrelay.skills(action={'link':'PLAN','use':'USE','reload':'RELOAD'}[key])
    elif key=='history':
        if st.section=='CHAT':bpy.ops.mrelay.chat(mode='all')
        else:
            st.section='PLAN'
            bpy.ops.mrelay.production(action='history')
        tools()
    elif key=='result':
        from pathlib import Path
        bpy.ops.wm.path_open(filepath=str(Path(ui.last_file).parent))
    elif key in ('details','timer','zoom','recipient','toolbox'):tools(key)
    if ctx.area:ctx.area.tag_redraw()

class MR_GT_workspace(bpy.types.Gizmo):
    bl_idname='MR_GT_workspace'
    __slots__=('area','region','small','page','pos','origin','hits','hover','drag','start')
    def setup(self):
        self.small=False
        self.pos=None
        self.page=0
        self.hits=[]
        self.hover=''
        self.drag=FloatingPanelState()
        self.use_draw_modal=True
        self.use_draw_hover=False
        self.use_event_handle_all=True

    def draw(self,ctx):
        self.area=ctx.area
        self.region=ctx.region
        view.draw(self)

    def test_select(self,ctx,location):
        x,y=location
        key=next((k for a,b,w,h,k in reversed(self.hits) if a<=x<=a+w and b<=y<=b+h),'')
        if self.hover!=key:
            self.hover=key
            if ctx.area:ctx.area.tag_redraw()
        return 0 if key else -1

    def invoke(self,ctx,event):
        self.test_select(ctx,(event.mouse_region_x,event.mouse_region_y))
        if self.hover=='drag':
            self.drag.drag_press=(event.mouse_x,event.mouse_y)
            self.start=self.origin
            self.drag.dragging=True
            return {'RUNNING_MODAL'}
        if self.hover:press(ctx,self,self.hover)
        return {'FINISHED'}

    def modal(self,ctx,event,tweak):
        if event.type=='ESC':
            self.pos=self.start
            return {'CANCELLED'}
        if event.type=='LEFTMOUSE' and event.value=='RELEASE':return {'FINISHED'}
        if event.type=='MOUSEMOVE':
            x,y=self.drag.drag_press
            self.pos=(self.start[0]+event.mouse_x-x,self.start[1]+event.mouse_y-y)
            if ctx.area:ctx.area.tag_redraw()
        return {'RUNNING_MODAL'}

class MR_GGT_workspace(bpy.types.GizmoGroup):
    bl_idname='MR_GGT_workspace'
    bl_label='MRelay'
    bl_space_type='VIEW_3D'
    bl_region_type='WINDOW'
    bl_options={'PERSISTENT','SHOW_MODAL_ALL'}
    @classmethod
    def poll(cls,ctx):
        st=getattr(ctx.window_manager,'mr_studio',None)
        return st and st.floating and ctx.region.width>400 and ctx.region.height>300
    def setup(self,ctx):self.gizmos.new(MR_GT_workspace.bl_idname)

classes=(MR_OT_edit,MR_OT_tools,MR_GT_workspace,MR_GGT_workspace)
def register():
    for cls in classes:bpy.utils.register_class(cls)

def unregister():
    view._logo=None
    for cls in reversed(classes):bpy.utils.unregister_class(cls)
