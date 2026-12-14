# SPDX-License-Identifier: GPL-3.0-only
import bpy,json,textwrap
from .. import mcp, project

class MR_OT_mcp(bpy.types.Operator):
    bl_idname='mrelay.mcp'
    bl_label='MCP'
    name:bpy.props.StringProperty()
    action:bpy.props.StringProperty()
    tool:bpy.props.StringProperty()
    args:bpy.props.StringProperty(name='参数',default='{}')
    check_key:bpy.props.StringProperty(options={'HIDDEN'})

    def invoke(self,ctx,event):
        if self.action in ('stop','use'):
            return self.execute(ctx)
        self.check_key=repr(mcp.config.get(self.name))
        return ctx.window_manager.invoke_props_dialog(self,width=510)

    def draw(self,ctx):
        self.layout.label(text=self.name+'  '+self.tool)
        if self.action=='connect':
            self.layout.label(text='确认启动此程序及参数',icon='QUESTION')
            for line in textwrap.wrap(repr(mcp.config.get(self.name)),56):
                self.layout.label(text=line)
        else:
            p=mcp.servers.get(self.name)
            spec=next((x for x in p.tools if x['name']==self.tool),{}) if p else {}
            for line in textwrap.wrap(str(spec.get('description',''))[:360],48):
                self.layout.label(text=line)
            self.layout.prop(self,'args')

    def execute(self,ctx):
        try:
            if self.action=='stop':
                mcp.disconnect(self.name)
            elif project(ctx.window_manager.mrelay).resolve()!=mcp.base:
                raise ValueError('请重载当前项目')
            elif self.action=='use':
                ctx.window_manager.mr_chat.reference=mcp.results[self.name]
            elif self.check_key!=repr(mcp.config.get(self.name)):
                raise ValueError('配置已改变，请重新确认')
            elif self.action=='connect':
                mcp.connect(self.name)
            else:
                mcp.invoke(self.name,self.tool,json.loads(self.args))
            if not bpy.app.timers.is_registered(refresh):
                bpy.app.timers.register(refresh,first_interval=.2)
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}

def refresh():
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type=='VIEW_3D':a.tag_redraw()
    return .3 if mcp.busy else None

class MR_PT_mcp(bpy.types.Panel):
    bl_label='MCP'
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_category='MRelay'
    bl_options={'DEFAULT_CLOSED'}
    def draw(self,ctx):
        ui=self.layout
        ui.operator('mrelay.skills',text='重载配置',icon='FILE_REFRESH').action='RELOAD'
        for name in mcp.config:
            p=mcp.servers.get(name)
            box=ui.box()
            box.label(text=name)
            def button(label,action,tool=''):
                op=box.operator('mrelay.mcp',text=label)
                op.name,op.action,op.tool=name,action,tool
            if name in mcp.busy:box.label(text='处理中')
            if not p:
                button('连接','connect')
                continue
            button('断开','stop')
            if p.status=='ready' and name not in mcp.busy:
                for item in p.tools:
                    button(item['name'],'call',item['name'])
            if mcp.results.get(name):
                for line in textwrap.wrap(mcp.results[name][:300],26):box.label(text=line)
                button('引用到对话','use')

def register():
    for c in (MR_OT_mcp,MR_PT_mcp):bpy.utils.register_class(c)

def unregister():
    if bpy.app.timers.is_registered(refresh):bpy.app.timers.unregister(refresh)
    for c in (MR_PT_mcp,MR_OT_mcp):bpy.utils.unregister_class(c)
