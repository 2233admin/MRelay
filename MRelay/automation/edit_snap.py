# SPDX-License-Identifier: GPL-3.0-only
"""Align live BMesh selections in a common frame without mode changes."""
import bpy,bmesh,math,statistics
from mathutils import Vector,Matrix
from bpy_extras.view3d_utils import location_3d_to_region_2d as project


def _selection(ctx,space):
    if ctx.mode!='EDIT_MESH' or space not in {'local','world','cursor'}:
        raise ValueError('需要网格编辑模式和有效的坐标系')
    frame={'local':ctx.edit_object.matrix_world,'world':Matrix.Identity(4),
           'cursor':ctx.scene.cursor.matrix}[space].copy()
    rows=[]
    active=None
    for obj in ctx.objects_in_mode_unique_data:
        if obj.type!='MESH':continue
        mat=frame.inverted()@obj.matrix_world
        inv=mat.inverted()
        bm=bmesh.from_edit_mesh(obj.data)
        for v in bm.verts:
            if v.select and not v.hide:
                if obj==ctx.edit_object and bm.select_history.active==v:
                    active=len(rows)
                rows.append((obj,v,v.co.copy(),mat@v.co,inv))
    if not rows:raise ValueError('请选择顶点')
    return frame,rows,active


def _apply(rows,axes,mode,translate,destination,active):
    if not axes or set(axes)-set('XYZ') or len(destination)!=3 or not all(map(math.isfinite,destination)):
        raise ValueError('目标坐标或轴无效')
    points=[row[3] for row in rows]
    if mode=='active' and active is None:raise ValueError('请最后选中一个活动顶点')
    if mode=='cursor':
        center=Vector(destination)
    elif mode=='active':
        center=points[active]
    else:
        operations={'min':min,'max':max,'mean':statistics.mean,'median':statistics.median,
                    'center':lambda values:(min(values)+max(values))/2}
        if mode not in operations:raise ValueError('未知对齐方式')
        center=Vector([operations[mode](values) for values in zip(*points)])
    changes=[]
    for obj,v,old,p,inv in rows:
        if not v.is_valid:raise ValueError('选区已变化')
        q=p.copy()
        for axis in axes:
            i='XYZ'.index(axis)
            q[i]=p[i]+destination[i]-center[i] if translate else center[i]
        changes.append(inv@q)
    for row,co in zip(rows,changes):
        row[1].co=co
    _refresh(rows)


def _refresh(rows):
    for mesh in {row[0].data for row in rows}:
        bmesh.from_edit_mesh(mesh).normal_update()
        bmesh.update_edit_mesh(mesh,loop_triangles=True,destructive=False)


def edit_align(ctx,axes='X',mode='center',translate=False,space='world',destination=None):
    frame,rows,active=_selection(ctx,space)
    if destination is None:
        destination=frame.inverted()@ctx.scene.cursor.location if mode=='cursor' else (0,0,0)
    if translate and mode=='cursor':mode='center'
    _apply(rows,axes,mode,translate,destination,active)
    return dict(passed=True,geometry_checked=False,issues=[],
                operation=dict(kind='edit_align',vertices=len(rows),axes=axes))


class MR_OT_edit_snap(bpy.types.Operator):
    bl_idname='mrelay.edit_snap'
    bl_label='MRelay · 编辑选区吸附对齐'
    bl_options={'REGISTER','UNDO','BLOCKING'}
    axis:bpy.props.EnumProperty(items=[(a,a,'') for a in 'XYZ'])
    translate:bpy.props.BoolProperty(name='整组移动',default=False)
    destination:bpy.props.FloatVectorProperty(size=3,options={'HIDDEN'})

    @classmethod
    def poll(cls,ctx):
        return ctx.mode=='EDIT_MESH' and ctx.area and ctx.area.type=='VIEW_3D' and ctx.region.type=='WINDOW'

    def execute(self,ctx):
        edit_align(ctx,self.axis,'cursor',self.translate,'world',self.destination)
        return {'FINISHED'}

    def invoke(self,ctx,event):
        try:
            _,self.rows,_=_selection(ctx,'world')
        except ValueError as exc:
            self.report({'WARNING'},str(exc))
            return {'CANCELLED'}
        self.area=ctx.area
        self.targets=[]
        for obj in ctx.objects_in_mode_unique_data:
            if obj.type!='MESH':continue
            for v in bmesh.from_edit_mesh(obj.data).verts:
                if v.select or v.hide:continue
                p=obj.matrix_world@v.co
                xy=project(ctx.region,ctx.region_data,p)
                if xy is not None:self.targets.append((xy,p))
        self.preview(ctx,event)
        ctx.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def preview(self,ctx,event):
        mouse=Vector((event.mouse_region_x,event.mouse_region_y))
        xy,p=min(self.targets,key=lambda pair:(pair[0]-mouse).length_squared,default=(None,None))
        snap=xy is not None and (xy-mouse).length<=16
        self.destination=p if snap else ctx.scene.cursor.location
        _apply(self.rows,self.axis,'center' if self.translate else 'cursor',self.translate,self.destination,None)
        self.area.header_text_set('XYZ 轴  ·  G 整组/对齐  ·  单击确认  ·  Esc 取消   %s  %s  %.5f' %
                                  (self.axis,'顶点' if snap else '游标',self.destination['XYZ'.index(self.axis)]))

    def modal(self,ctx,event):
        if ctx.mode!='EDIT_MESH' or ctx.area!=self.area:
            self.cancel(ctx)
            return {'CANCELLED'}
        if event.type in {'ESC','RIGHTMOUSE'}:
            self.cancel(ctx)
            return {'CANCELLED'}
        if event.value=='PRESS':
            if event.type in {'LEFTMOUSE','RET','NUMPAD_ENTER'}:
                self.area.header_text_set(None)
                return {'FINISHED'}
            if event.type in {'X','Y','Z'}:self.axis=event.type
            elif event.type=='G':self.translate=not self.translate
            else:return {'RUNNING_MODAL'}
        elif event.type!='MOUSEMOVE':return {'RUNNING_MODAL'}
        self.preview(ctx,event)
        return {'RUNNING_MODAL'}

    def cancel(self,ctx):
        self.area.header_text_set(None)
        if ctx.mode=='EDIT_MESH':
            valid=[r for r in self.rows if r[1].is_valid and r[0].data.is_editmode]
            for _,v,old,_,_ in valid:v.co=old
            _refresh(valid)
