# SPDX-License-Identifier: GPL-3.0-only
import bpy,json,textwrap
from .. import mcp, project
from . import rust

class MR_OT_mcp(bpy.types.Operator):
    bl_idname='mrelay.mcp'
    bl_label='MCP'
    name:bpy.props.StringProperty()
    action:bpy.props.StringProperty()
    tool:bpy.props.StringProperty()
    args:bpy.props.StringProperty(name='参数',default='{}')
    check_key:bpy.props.StringProperty(options={'HIDDEN'})

    def invoke(self,ctx,event):
        if self.action in ('stop','use','preview','copy'):
            return self.execute(ctx)
        self.check_key=repr(mcp.config.get(self.name))
        return ctx.window_manager.invoke_props_dialog(self,width=510)

    def draw(self,ctx):
        self.layout.label(text=self.name+'  '+self.tool)
        if self.action in ('read','write'):
            self.layout.label(text='启动本机 Rust 桥接及服务，绑定当前 Blender')
            self.layout.label(text='只读检查' if self.action=='read' else '允许修改场景、文件和外部资源操作，请先保存副本',icon='ERROR')
            self.layout.label(text='仅在可信电脑启用，断开时关闭桥接')
        elif self.action=='connect':
            self.layout.label(text='确认启动此程序及参数',icon='QUESTION')
            for line in textwrap.wrap(repr(mcp.config.get(self.name)),56):
                self.layout.label(text=line)
        else:
            p=mcp.servers.get(self.name)
            spec=next((x for x in p.tools if x['name']==self.tool),{}) if p else {}
            for line in textwrap.wrap(str(spec.get('description',''))[:360],48):
                self.layout.label(text=line)
            if self.name==rust.NAME and p and '--read-only' not in p.args:
                self.layout.label(text='确认后直接执行，可能修改项目',icon='ERROR')
            self.layout.prop(self,'args')

    def execute(self,ctx):
        try:
            if self.action=='stop':
                if self.name==rust.NAME:
                    from .. import automation
                    if automation.active and 'client' in automation.active:
                        raise ValueError('请先停止制作')
                mcp.disconnect(self.name)
            elif self.action in ('read','write'):
                root=project(ctx.window_manager.mrelay)
                if root!=mcp.base:
                    if mcp.servers:
                        raise ValueError('请重载当前项目')
                    mcp.base=root
                mcp.connect(rust.NAME,self.action=='write')
            elif project(ctx.window_manager.mrelay).resolve()!=mcp.base:
                raise ValueError('请重载当前项目')
            elif self.action=='copy':
                ctx.window_manager.clipboard=mcp.results[self.name]
            elif self.action=='preview':
                rust.preview(mcp.responses[self.name])
                self.report({'INFO'},'已载入图像编辑器，可选择 Rust Preview')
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
        if rust.EXE.is_file() and rust.NAME not in mcp.servers:
            for mode,label in [('read','Rust · 只读检查'),('write','Rust · 允许编辑')]:
                op=ui.operator('mrelay.mcp',text=label)
                op.name,op.action=rust.NAME,mode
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
                if name==rust.NAME:
                    box.label(text='只读' if '--read-only' in p.args else '允许编辑')
                    selected=[o.name for o in ctx.selected_objects]
                    for label,tool,args in rust.shortcuts('--read-only' not in p.args,selected):
                        if any(t['name']==tool for t in p.tools):
                            op=box.operator('mrelay.mcp',text=label)
                            op.name,op.action,op.tool,op.args=name,'call',tool,json.dumps(args)
                for item in p.tools:
                    if name==rust.NAME and item['name'] in ('session','exec'):continue
                    if name==rust.NAME and '--read-only' in p.args and item['name'] not in ('scene','inspect','measure','look','batch'):continue
                    button(item['name'],'call',item['name'])
            if mcp.results.get(name):
                for line in textwrap.wrap(mcp.results[name][:300],26):box.label(text=line)
                button('引用到对话','use')
                button('复制完整结果','copy')
                result=mcp.responses.get(name)
                if result and result.images:
                    button(f'载入预览图 ({len(result.images)})','preview')

def register():
    for c in (MR_OT_mcp,MR_PT_mcp):bpy.utils.register_class(c)

def unregister():
    if bpy.app.timers.is_registered(refresh):bpy.app.timers.unregister(refresh)
    for c in (MR_PT_mcp,MR_OT_mcp):bpy.utils.unregister_class(c)
