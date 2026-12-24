# SPDX-License-Identifier: GPL-3.0-only
"""Transient face punch preview; the target mesh is committed only after acceptance."""
import bpy
from mathutils import Vector
from . import extra_mesh as xm, extra_mesh_punch as punch

_sessions=set()


def _source(ctx):
    target=ctx.active_object
    selected=list(ctx.selected_objects)
    if target is None or target not in selected or not 1<=len(selected)<=2:
        raise ValueError('选一个网格，或先选轮廓再选目标')
    selected.remove(target)
    source=selected[0] if selected else target
    if source.type!='MESH' or target.type!='MESH' or ctx.mode!='OBJECT':
        raise ValueError('请在物体模式下使用网格')
    return target,source


class PunchSession:
    def __init__(self,ctx,mouse_x,depth,mode="average",edge=-1,cleanup=True,allow_self=False):
        if _sessions:
            raise ValueError('已有冲孔预览')
        self.active=False
        self.tool=None
        self.mod=None
        self.area=ctx.area if ctx.area and ctx.area.type=='VIEW_3D' else None
        self.target,self.source=_source(ctx)
        self.faces=[p.index for p in self.source.data.polygons if p.select]
        if not self.faces:
            self.faces=punch.choose(self.source.data,[],[v.index for v in self.source.data.vertices if v.select],
                                    [e.index for e in self.source.data.edges if e.select])
        self.mode=mode
        self.edge=edge
        self.cleanup=cleanup
        self.allow_self=allow_self
        self.number=''
        self.status=''
        self.scene=ctx.scene
        self.base=self.target.data
        self.source_data=self.source.data
        self.baseline=(xm.extra_mesh_delta._signature(self.target),xm.extra_mesh_delta._signature(self.source))
        self.last_x=mouse_x
        self.residual=0.
        self.snap=False
        self.initial_depth=depth
        self.depth=depth
        self.scale=max(.0001,self.target.dimensions.length)
        self.margin=max(1e-6,self.scale*1e-5)
        self.step=self.scale/500
        self.sweep=punch.Sweep(ctx,self.target,self.source,self.faces,mode,edge,None,self.margin)
        self.report=None
        try:
            r=self.cut(ctx,True)
            if not r['passed']:
                raise ValueError(xm.geometry_gate.summary(r))
            self.tool=bpy.data.objects[r['operation']['object']]
            self.tool.hide_select=True
            self.tool.show_in_front=True
            self.tool.color=(1,.35,.05,1)
            self.mod=self.target.modifiers.new('MRelay · 冲孔预览','BOOLEAN')
            self.mod.operation='DIFFERENCE'
            self.mod.use_self=self.allow_self
            self.mod.solver='EXACT'
            self.mod.object=self.tool
            self.mod.show_render=False
            self.active=True
            _sessions.add(self)
            self.refresh()
        except Exception:
            self.close()
            raise

    def cut(self,ctx,preview):
        return punch.punch_sweep(ctx,self.target.name,self.faces,source=self.source.name,
                    depth=self.depth,margin=self.margin,mode=self.mode,edge=self.edge,
                    cleanup=self.cleanup,allow_self=self.allow_self,preview=preview)

    def refresh(self):
        self.depth=max(self.margin,self.depth)
        try:
            verts,_=self.sweep.geometry(self.depth)
            for v,p in zip(self.tool.data.vertices,verts):
                v.co=p
            self.tool.data.update()
            self.status=''
            self.mod.show_viewport=True
        except ValueError as error:
            self.status=str(error)
            self.mod.show_viewport=False
        if self.area:
            self.area.header_text_set(self.status or
                f'深度 {self.number or format(self.depth,".6g")} · {self.mode} · T 穿透 · D 复位 · A 吸附 {int(self.snap)} · N 平均 V 顶点 E 边 XYZ 游标 · C 清理 {int(self.cleanup)} · S 自交 {int(self.allow_self)} · Enter 确认 Esc 取消')
            self.area.tag_redraw()

    def close(self):
        _sessions.discard(self)
        self.active=False
        if self.mod is not None:
            try:
                if self.mod in list(self.target.modifiers):
                    self.target.modifiers.remove(self.mod)
            except ReferenceError:
                pass
            self.mod=None
        if self.tool is not None:
            try:
                xm._remove(self.tool)
            except ReferenceError:
                pass
            self.tool=None
        if self.area:
            try:
                self.area.header_text_set(None)
                self.area.tag_redraw()
            except ReferenceError:
                pass
            self.area=None

    def handle(self,ctx,event):
        if not self.active:
            return {'CANCELLED'}
        try:
            if (ctx.scene!=self.scene or ctx.mode!='OBJECT' or self.target.data!=self.base
                    or self.source.data!=self.source_data or event.type in {'ESC','RIGHTMOUSE','WINDOW_DEACTIVATE'}):
                self.close()
                return {'CANCELLED'}
            if event.type in {'LEFTMOUSE','RET','NUMPAD_ENTER'} and event.value=='PRESS':
                if self.status or self.number and float('0'+self.number)<=0:
                    return {'RUNNING_MODAL'}
                if self.mode in ('X','Y','Z'):
                    axis=ctx.scene.cursor.matrix.to_3x3().col['XYZ'.index(self.mode)].normalized()
                    if abs(axis.dot(self.sweep.dirs[0]))<.999999:
                        self.close()
                        return {'CANCELLED'}
                self.close()
                ctx.view_layer.update()
                if self.baseline!=(xm.extra_mesh_delta._signature(self.target),xm.extra_mesh_delta._signature(self.source)):
                    return {'CANCELLED'}
                self.report=self.cut(ctx,False)
                return {'FINISHED'} if self.report['passed'] else {'CANCELLED'}
            step=self.step*(.1 if event.shift else 1.)
            digits=dict(zip(('ZERO','ONE','TWO','THREE','FOUR','FIVE','SIX','SEVEN','EIGHT','NINE'), '0123456789'))
            digits.update({'NUMPAD_'+str(i):str(i) for i in range(10)})
            digits.update(PERIOD='.',NUMPAD_PERIOD='.')
            modekeys={'X':'X','Y':'Y','Z':'Z','N':'average','V':'vertex','E':'edge'}
            if event.type=='MOUSEMOVE':
                if not self.number:
                    self.depth+=(event.mouse_x-self.last_x)*step
                self.last_x=event.mouse_x
            elif event.type in {'WHEELUPMOUSE','WHEELDOWNMOUSE'}:
                self.number=''
                self.depth+=step*(5 if event.type=='WHEELUPMOUSE' else -5)
            elif event.value!='PRESS':
                return {'RUNNING_MODAL'}
            elif event.type in digits or event.type=='BACK_SPACE':
                if event.type=='BACK_SPACE':
                    self.number=self.number[:-1]
                else:
                    char=digits[event.type]
                    if len(self.number)<12 and (char!='.' or '.' not in self.number):
                        self.number+=char
                self.depth=float('0'+self.number)
            elif event.type=='D':
                self.number=''
                self.depth=self.initial_depth
            elif event.type=='A':
                self.snap=not self.snap
            elif event.type=='T':
                self.number=''
                self.depth=self.sweep.through
            elif event.type=='C':
                self.cleanup=not self.cleanup
            elif event.type=='S':
                self.allow_self=not self.allow_self
                self.mod.use_self=self.allow_self
            elif event.type in modekeys:
                newmode=modekeys[event.type]
                try:
                    sweep=punch.Sweep(ctx,self.target,self.source,self.faces,newmode,self.edge,None,self.margin)
                except ValueError as error:
                    if self.area:
                        self.area.header_text_set(str(error))
                    return {'RUNNING_MODAL'}
                self.mode,self.sweep=newmode,sweep
            else:
                return {'RUNNING_MODAL'}
            if self.snap and event.type in {'MOUSEMOVE','WHEELUPMOUSE','WHEELDOWNMOUSE'} and not self.number:
                unit=self.scale/100
                raw=self.depth+self.residual
                self.depth=max(unit,round(raw/unit)*unit)
                self.residual=max(-unit/2,raw-self.depth)
            else:self.residual=0.
            self.refresh()
            return {'RUNNING_MODAL'}
        except Exception:
            self.close()
            raise


class MR_OT_punch_drag(bpy.types.Operator):
    bl_idname='mrelay.punch_drag'
    bl_label='MRelay · 拖动冲孔'
    bl_options={'UNDO','BLOCKING'}
    depth:bpy.props.FloatProperty(name='起始深度',default=.1,min=.000001,subtype='DISTANCE')

    mode:bpy.props.EnumProperty(name='方向',items=[(x,x,'') for x in ('average','vertex','edge','X','Y','Z')])
    edge:bpy.props.IntProperty(name='方向边编号',default=-1,min=-1)
    cleanup:bpy.props.BoolProperty(name='清理新增共面边',default=True)
    allow_self:bpy.props.BoolProperty(name='精确求解器自交处理',default=False)

    def invoke(self,context,event):
        if not context.area or context.area.type!='VIEW_3D':
            self.report({'WARNING'},'在 3D 视图启动冲孔')
            return {'CANCELLED'}
        try:
            self.session=PunchSession(context,event.mouse_x,self.depth,self.mode,self.edge,self.cleanup,self.allow_self)
            context.window_manager.modal_handler_add(self)
            return {'RUNNING_MODAL'}
        except Exception as error:
            self.cancel(context)
            self.report({'WARNING'},str(error))
            return {'CANCELLED'}

    def modal(self,context,event):
        try:
            state=self.session.handle(context,event)
            if self.session.report and not self.session.report['passed']:
                self.report({'WARNING'},xm.geometry_gate.summary(self.session.report))
            return state
        except Exception as error:
            self.cancel(context)
            self.report({'WARNING'},str(error))
            return {'CANCELLED'}

    def cancel(self,context):
        if getattr(self,'session',None):
            self.session.close()


def register():
    bpy.utils.register_class(MR_OT_punch_drag)
    xm.extra_mesh_normal.register()


def unregister():
    for session in tuple(_sessions):
        session.close()
    xm.extra_mesh_normal.unregister()
    bpy.utils.unregister_class(MR_OT_punch_drag)
