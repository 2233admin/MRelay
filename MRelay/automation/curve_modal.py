# SPDX-License-Identifier: GPL-3.0-only
"""Transient control-cage blend preview. The source snapshot is untouched until commit."""
from types import SimpleNamespace
import math
import bpy
from .curve_ops import lookup, check, curve_edit, curve_bezier, _KEY
from .curve_math import corner_tangent,curve_pick

_live = {}


class Drag:
    def __init__(self,ctx,obj,x,segments=8,slide=False):
        self.slide=slide
        self.obj=lookup(ctx,obj.name)
        self.scene=ctx.scene
        self.base=obj.data
        self.key=obj.as_pointer()
        check(self.key not in _live,'该对象已在预览')
        selected=[]
        for i,s in enumerate(self.base.splines):
            bez=s.type=='BEZIER'
            pts=s.bezier_points if bez else s.points
            ids=[j for j,p in enumerate(pts) if (p.select_control_point if bez else p.select)
                 and not p.hide and (s.use_cyclic_u or 0<j<len(pts)-1)]
            if ids:
                selected.append((i,ids))
        check(selected,'请在曲线上选择内部拐点，再切回物体模式')
        self.bezier=any(s.type=='BEZIER' for s in self.base.splines)
        check(not self.bezier or slide or all(self.base.splines[k].type=='BEZIER' for k,_ in selected),
              '请单独选择 Bézier 圆角')
        self.islands=dict(selected)
        self.profile='round'
        self.tension=.55
        lengths=[]
        self.tangent=1.
        for spline,ids in selected:
            poly=self.base.splines[spline]
            pts=poly.bezier_points if poly.type=='BEZIER' else poly.points
            for i in ids:
                a,b,c=(pts[j%len(pts)].co.xyz for j in (i-1,i,i+1))
                lengths.extend([(a-b).length,(c-b).length])
                if not slide:
                    self.tangent=min(self.tangent,corner_tangent(a,b,c))
        self.scale=min(lengths)
        self.x=x
        self.amount=0. if slide else .15
        self.segments=segments
        self.cubic=False
        self.preview=None
        self.error=''
        self.done=False
        _live[self.key]=self
        try:
            self.update()
        except Exception:
            self.cancel()
            raise

    def params(self):
        return dict(islands=self.islands,profile=self.profile,tension=self.tension,segments=self.segments,
                    radius=self.scale*self.amount*self.tangent,
                    trim=self.scale*self.amount if self.cubic else None)

    def update(self):
        check(self.obj.data==(self.preview or self.base),'曲线已被外部修改')
        if self.slide and not self.bezier:
            candidate=self.base.copy()
            candidate.use_fake_user=False
            try:
                for si,indices in self.islands.items():
                    original=self.base.splines[si].points
                    for j in indices:
                        a=original[j].co.xyz
                        b=original[(j+(1 if self.amount>=0 else -1))%len(original)].co.xyz
                        out=candidate.splines[si].points[j]
                        out.co=(*a.lerp(b,abs(self.amount)),original[j].co.w)
                old=self.preview
                self.obj.data=candidate
                self.preview=candidate
                if old and not old.users:
                    bpy.data.curves.remove(old)
            except Exception:
                if not candidate.users:
                    bpy.data.curves.remove(candidate)
                raise
            return
        # An unlinked sandbox object lets us reuse the transactional operator
        # without overwriting a user's earlier swap snapshot during mouse motion.
        data=self.base.copy()
        data.use_fake_user=False
        scratch=bpy.data.objects.new('MRelay preview',data)
        shadow=SimpleNamespace(mode='OBJECT',view_layer=SimpleNamespace(objects={scratch.name:scratch}))
        try:
            if self.bezier:
                from .curve_batch import curve_batch
                shadow.scene=self.scene
                if not self.slide or self.amount:
                    curve_batch(shadow,scratch.name,'slide_arc' if self.slide else self.profile,
                                selection=self.islands,factor=self.amount,radius=self.params()['radius'])
            else:
                curve_edit(shadow,scratch.name,'islands',**self.params())
            old=self.preview
            self.obj.data=scratch.data
            self.preview=scratch.data
            if old and not old.users:
                bpy.data.curves.remove(old)
        finally:
            bpy.data.objects.remove(scratch,do_unlink=True)
            if not data.users:
                bpy.data.curves.remove(data)

    def cancel(self):
        if self.done:
            return
        self.done=True
        _live.pop(self.key,None)
        try:
            if self.preview and self.obj.data==self.preview:
                self.obj.data=self.base
        except ReferenceError:
            pass
        try:
            if self.preview and not self.preview.users:
                bpy.data.curves.remove(self.preview)
        except ReferenceError:
            pass

    def accept(self):
        check(not self.done and self.preview and self.obj.data==self.preview,'预览已失效')
        self.obj[_KEY]=self.base.copy() if self.base.users else self.base
        self.done=True
        _live.pop(self.key,None)

    def event(self,event):
        key=event.type
        press=event.value=='PRESS'
        if key=='WINDOW_DEACTIVATE' or (press and key in {'RIGHTMOUSE','ESC'}):
            self.cancel()
            return {'CANCELLED'}
        if press and key in {'LEFTMOUSE','RET','NUMPAD_ENTER'}:
            self.accept()
            return {'FINISHED'}
        if self.slide:
            if key=='MOUSEMOVE':
                delta=(event.mouse_x-self.x)*(.0005 if event.shift else .005)
                self.x=event.mouse_x
                self.amount=max(-.999,min(.999,self.amount+delta))
                self.update()
            return {'RUNNING_MODAL'}
        previous=(self.amount,self.segments,self.cubic,self.tension,self.profile)
        if key=='MOUSEMOVE':
            delta=(event.mouse_x-self.x)*(.00025 if event.shift else .0025)
            self.x=event.mouse_x
            if self.cubic and getattr(event,'ctrl',False):
                self.tension=min(1.,max(.01,self.tension+delta))
            else:
                self.amount=min(.995,max(.001,self.amount+delta))
        elif self.bezier and key in {'B','WHEELUPMOUSE','WHEELDOWNMOUSE'}:
            return {'RUNNING_MODAL'}
        elif press and key in {'WHEELUPMOUSE','WHEELDOWNMOUSE'}:
            self.segments=min(128,max(2,self.segments+(1 if key=='WHEELUPMOUSE' else -1)))
        elif press and key in {'R','X','A'}:
            self.profile={'R':'reshape','X':'restore','A':'round'}[key]
        elif press and key=='B':
            self.cubic=not self.cubic
        else:
            return {'RUNNING_MODAL'}
        if previous!=(self.amount,self.segments,self.cubic,self.tension,self.profile):
            try:
                self.update()
                self.error=''
            except ValueError as exc:
                self.amount,self.segments,self.cubic,self.tension,self.profile=previous
                self.error=str(exc)
        return {'RUNNING_MODAL'}


class MR_OT_curve_blend_drag(bpy.types.Operator):
    bl_idname='mrelay.curve_blend_drag'
    bl_label='MRelay · 拖动曲线圆角'
    bl_options={'UNDO','BLOCKING'}

    @classmethod
    def poll(cls,ctx):
        return bool(ctx.area and ctx.area.type=='VIEW_3D' and ctx.object and ctx.object.type=='CURVE'
                    and (ctx.mode=='OBJECT' or (ctx.mode=='EDIT_CURVE' and len(ctx.objects_in_mode)==1)))

    slide: bpy.props.BoolProperty(name='沿相邻线段滑动',default=False)

    def draw_hint(self,ctx):
        d=self.drag
        if d.slide:
            ctx.area.header_text_set(f'滑动 {d.amount:+.1%} | Shift 微调 | 左键确认 Esc 取消')
            ctx.area.tag_redraw()
            return
        if d.bezier:
            ctx.area.header_text_set(f"Bézier {d.profile} 半径 {d.params()['radius']:.5g} | R 重调 X 还原 A 新建 | Shift 微调 | 左键确认 Esc 取消  {d.error}")
            ctx.area.tag_redraw()
            return
        kind='贝塞尔切距' if d.cubic else '圆角半径'
        value=d.params()['trim'] or d.params()['radius']
        ctx.area.header_text_set(f'{d.profile} | R 重调 X 还原 A 新建 | Ctrl 张力 {d.tension:.2f} | {kind} {value:.5g} | 滚轮 {d.segments} 段 | B 切换 | Shift 微调 | 左键确认 Esc 取消  {d.error}')
        ctx.area.tag_redraw()

    def invoke(self,ctx,event):
        try:
            self.return_edit = ctx.mode == 'EDIT_CURVE'
            self.edit_target = ctx.object
            if self.return_edit:
                bpy.ops.object.mode_set(mode='OBJECT')
            self.drag=Drag(ctx,ctx.object,event.mouse_x,slide=self.slide)
            self.draw_hint(ctx)
            ctx.window_manager.modal_handler_add(self)
            return {'RUNNING_MODAL'}
        except Exception as exc:
            self.cancel(ctx)
            self.report({'WARNING'},str(exc))
            return {'CANCELLED'}

    def modal(self,ctx,event):
        try:
            if not ctx.area or self.drag.done or ctx.mode!='OBJECT' or ctx.object!=self.drag.obj:
                self.cancel(ctx)
                return {'CANCELLED'}
            status=self.drag.event(event)
            if 'RUNNING_MODAL' in status:
                self.draw_hint(ctx)
            else:
                _return_curve_edit(self, ctx)
                ctx.area.header_text_set(None)
                ctx.area.tag_redraw()
            return status
        except Exception as exc:
            self.cancel(ctx)
            self.report({'WARNING'},str(exc))
            return {'CANCELLED'}

    def cancel(self,ctx):
        if hasattr(self,'drag'):
            self.drag.cancel()
        _return_curve_edit(self, ctx)
        if ctx.area:
            ctx.area.header_text_set(None)
            ctx.area.tag_redraw()


def _return_curve_edit(op, ctx):
    if getattr(op, 'return_edit', False) and ctx.mode=='OBJECT' and ctx.object==op.edit_target:
        op.return_edit = False
        bpy.ops.object.mode_set(mode='EDIT')


class MR_OT_curve_section(bpy.types.Operator):
    bl_idname='mrelay.curve_section'
    bl_label='MRelay · 拖动曲线截面'
    bl_options={'UNDO','BLOCKING'}

    @classmethod
    def poll(cls,ctx):
        return ctx.mode=='OBJECT' and ctx.object and ctx.object.type=='CURVE' and ctx.area.type=='VIEW_3D'

    def invoke(self,ctx,event):
        try:
            self.obj=lookup(ctx,ctx.object.name)
        except ValueError as exc:
            self.report({'WARNING'},str(exc))
            return {'CANCELLED'}
        self.base=self.obj.data
        self.preview=self.base.copy()
        self.preview.use_fake_user=False
        self.obj.data=self.preview
        self.area=ctx.area
        self.x=event.mouse_x
        self.step=max(self.obj.dimensions.length,.1)/1000
        self.attr='bevel_depth'
        self.hint()
        ctx.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def hint(self):
        self.area.header_text_set('B 厚度 %.5f  E 挤出 %.5f  滚轮细分 %d  Shift 微调  Esc 取消' %
                                  (self.preview.bevel_depth,self.preview.extrude,self.preview.bevel_resolution))

    def modal(self,ctx,event):
        if self.obj.data!=self.preview or event.type in {'ESC','RIGHTMOUSE'}:
            self.cancel(ctx)
            return {'CANCELLED'}
        if event.type=='MOUSEMOVE':
            delta=(event.mouse_x-self.x)*self.step*(.1 if event.shift else 1)
            setattr(self.preview,self.attr,max(0,getattr(self.preview,self.attr)+delta))
            self.x=event.mouse_x
        elif event.value=='PRESS':
            if event.type in {'LEFTMOUSE','RET','NUMPAD_ENTER'}:
                self.obj[_KEY]=self.base.copy() if self.base.users else self.base
                self.area.header_text_set(None)
                return {'FINISHED'}
            if event.type in {'B','E'}:
                self.attr='bevel_depth' if event.type=='B' else 'extrude'
                self.x=event.mouse_x
            if event.type in {'WHEELUPMOUSE','WHEELDOWNMOUSE'}:
                self.preview.bevel_resolution=max(0,min(32,self.preview.bevel_resolution+
                                                         (1 if event.type=='WHEELUPMOUSE' else -1)))
        self.hint()
        return {'RUNNING_MODAL'}

    def cancel(self,ctx):
        if self.obj.data==self.preview:
            self.obj.data=self.base
        if not self.preview.users:
            bpy.data.curves.remove(self.preview)
        self.area.header_text_set(None)


def register():
    bpy.utils.register_class(MR_OT_curve_section)
    bpy.utils.register_class(MR_OT_curve_pick_points)
    bpy.utils.register_class(MR_OT_curve_draw_path)
    bpy.utils.register_class(MR_OT_curve_blend_drag)
    bpy.utils.register_class(MR_OT_curve_knife)
    bpy.utils.register_class(MR_OT_curve_flick)
    bpy.utils.register_class(MR_OT_curve_align)
    bpy.utils.register_class(MR_MT_curve_pie)


def unregister():
    for d in list(_live.values()):
        d.cancel()
    bpy.utils.unregister_class(MR_MT_curve_pie)
    bpy.utils.unregister_class(MR_OT_curve_align)
    bpy.utils.unregister_class(MR_OT_curve_flick)
    bpy.utils.unregister_class(MR_OT_curve_knife)
    bpy.utils.unregister_class(MR_OT_curve_blend_drag)
    bpy.utils.unregister_class(MR_OT_curve_draw_path)
    bpy.utils.unregister_class(MR_OT_curve_pick_points)
    bpy.utils.unregister_class(MR_OT_curve_section)


def pick_segment(obj,mouse,project,max_pixels=18):
    """Project returns (pixel x, pixel y, homogeneous w) or None."""
    from mathutils.geometry import interpolate_bezier
    best=None
    for i,spline in enumerate(obj.data.splines):
        if spline.type not in {'POLY','BEZIER'}:
            continue
        bez=spline.type=='BEZIER'
        points=spline.bezier_points if bez else spline.points
        count=len(points)
        for j in range(count if spline.use_cyclic_u else count-1):
            a,b=points[j],points[(j+1)%count]
            if a.hide or b.hide:
                continue
            samples=interpolate_bezier(a.co,a.handle_right,b.handle_left,b.co,33) if bez else (a.co.xyz,b.co.xyz)
            screen=[project(obj.matrix_world@p) for p in samples]
            hit=curve_pick(mouse,[p[:2] if p else None for p in screen],False)
            if not hit:
                continue
            seg,t,dist=hit
            w0,w1=screen[seg][2],screen[seg+1][2]
            t=t*w0/((1-t)*w1+t*w0)
            fraction=(seg+t)/(len(screen)-1)
            if .0001<fraction<.9999 and dist<=max_pixels and (not best or dist<best[-1]):
                best=(i,j,fraction,dist)
    return best


def apply_pick(ctx,obj,hit):
    i,j,t,_=hit
    if obj.data.splines[i].type=='BEZIER':
        return curve_bezier(ctx,obj.name,'subdivide',spline=i,indices=[j],factor=t)
    return curve_edit(ctx,obj.name,'knife',spline=i,indices=[j],factor=t)


class MR_OT_curve_knife(bpy.types.Operator):
    bl_idname='mrelay.curve_knife'
    bl_label='MRelay · 曲线定位切点'
    bl_options={'UNDO','BLOCKING'}

    @classmethod
    def poll(cls,ctx):
        return bool(ctx.mode=='OBJECT' and ctx.area and ctx.area.type=='VIEW_3D' and ctx.object and ctx.object.type=='CURVE')

    def invoke(self,ctx,event):
        self.target=ctx.object
        self.data=ctx.object.data
        ctx.area.header_text_set('曲线切点 · 左键插入，右键或 Esc 退出')
        ctx.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self,ctx,event):
        try:
            if not ctx.area or ctx.object!=self.target or ctx.object.data!=self.data or event.type in {'ESC','RIGHTMOUSE','WINDOW_DEACTIVATE'}:
                self.cancel(ctx)
                return {'CANCELLED'}
            if event.type not in {'MOUSEMOVE','LEFTMOUSE'}:
                return {'RUNNING_MODAL'}
            mat=ctx.region_data.perspective_matrix
            def project(p):
                pt=mat@p.to_4d()
                if pt.w<=0:
                    return None
                return ((pt.x/pt.w+1)*ctx.region.width*.5,(pt.y/pt.w+1)*ctx.region.height*.5,pt.w)
            hit=pick_segment(self.target,(event.mouse_region_x,event.mouse_region_y),project)
            if not hit:
                ctx.area.header_text_set('移至 POLY 或贝塞尔线段内部 · 右键或 Esc 退出')
            elif event.type=='LEFTMOUSE' and event.value=='PRESS':
                apply_pick(ctx,self.target,hit)
                self.cancel(ctx)
                return {'FINISHED'}
            else:
                ctx.area.header_text_set(f'样条 {hit[0]} · 线段 {hit[1]} · 参数 {hit[2]:.3f} · 左键插入')
            return {'RUNNING_MODAL'}
        except Exception as exc:
            self.cancel(ctx)
            self.report({'WARNING'},str(exc))
            return {'CANCELLED'}

    def cancel(self,ctx):
        if ctx.area:
            ctx.area.header_text_set(None)
            ctx.area.tag_redraw()

class MR_OT_curve_flick(bpy.types.Operator):
    bl_idname='mrelay.curve_flick'
    bl_label='MRelay · 曲线滑动选轴对称'
    bl_options={'UNDO','BLOCKING'}

    @classmethod
    def poll(cls,ctx):
        return bool(ctx.area and ctx.area.type=='VIEW_3D' and ctx.mode=='OBJECT' and ctx.object and ctx.object.type=='CURVE')

    def invoke(self,ctx,event):
        self.origin=(event.mouse_region_x,event.mouse_region_y)
        self.target=ctx.object
        self.cursor=False
        ctx.area.header_text_set('拖向要保留的半边 | C 切换游标 | 左键确认 Esc 取消')
        ctx.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self,ctx,event):
        from bpy_extras.view3d_utils import location_3d_to_region_2d
        from mathutils import Vector
        from .curve_helpers import curve_flick
        from .curve_ops import curve_batch
        try:
            if not ctx.area or ctx.object!=self.target or event.type in {'ESC','RIGHTMOUSE','WINDOW_DEACTIVATE'}:
                self.cancel(ctx)
                return {'CANCELLED'}
            if event.type=='C' and event.value=='PRESS':
                self.cursor=not self.cursor
            if event.type not in {'MOUSEMOVE','C','LEFTMOUSE'}:
                return {'RUNNING_MODAL'}
            matrix=ctx.scene.cursor.matrix if self.cursor else self.target.matrix_world
            pt=matrix.translation
            def screen(v):
                pos=location_3d_to_region_2d(ctx.region,ctx.region_data,v)
                check(pos is not None,'原点位于视图后方')
                return pos
            axes=[tuple(screen(pt+axis.normalized()*.01)-screen(pt)) for axis in matrix.to_3x3().col]
            motion=(event.mouse_region_x-self.origin[0],event.mouse_region_y-self.origin[1])
            if math.hypot(*motion)<12:
                ctx.area.header_text_set('向外拖动至少 12 像素')
                return {'RUNNING_MODAL'}
            axis,sign=curve_flick(motion,axes,12)
            space='cursor' if self.cursor else 'local'
            if event.type=='LEFTMOUSE' and event.value=='PRESS':
                curve_batch(ctx,self.target.name,'symmetrize',axis='XYZ'[axis],sign=sign,space=space)
                self.cancel(ctx)
                return {'FINISHED'}
            ctx.area.header_text_set(f"{space} · 保留 {'+' if sign>0 else '-'}{'XYZ'[axis]} | C 切换游标 | 左键确认 Esc 取消")
            return {'RUNNING_MODAL'}
        except Exception as exc:
            self.cancel(ctx)
            self.report({'WARNING'},str(exc))
            return {'CANCELLED'}

    def cancel(self,ctx):
        if ctx.area:
            ctx.area.header_text_set(None)


class MR_OT_curve_align(bpy.types.Operator):
    bl_idname='mrelay.curve_align'
    bl_label='MRelay · 多样条对齐'
    bl_options={'REGISTER','UNDO'}
    axis: bpy.props.EnumProperty(name='轴',items=[(v,v,'') for v in 'XYZ'])
    space: bpy.props.EnumProperty(name='坐标系',items=[('local','局部',''),('world','世界',''),('cursor','游标','')])
    method: bpy.props.EnumProperty(name='目标',items=[('center','平均值',''),('min','最小值',''),('max','最大值',''),('origin','原点',''),('bounds','边界中点','')])

    def invoke(self,ctx,event):
        return ctx.window_manager.invoke_props_dialog(self)

    def execute(self,ctx):
        from .curve_ops import curve_batch
        try:
            check(ctx.object,'请选择曲线')
            curve_batch(ctx,ctx.object.name,'align',space=self.space,axis=self.axis,method=self.method)
            return {'FINISHED'}
        except ValueError as exc:
            self.report({'WARNING'},str(exc))
            return {'CANCELLED'}


class MR_MT_curve_pie(bpy.types.Menu):
    bl_idname='MR_MT_curve_pie'
    bl_label='MRelay · 曲线对齐'

    def draw(self,ctx):
        pie=self.layout.menu_pie()
        pie.operator_context='EXEC_DEFAULT'
        for axis,method,label in [('X','min','X 最小'),('X','max','X 最大'),('Z','min','Z 最小'),('Z','max','Z 最大'),('Y','min','Y 最小'),('Y','max','Y 最大')]:
            op=pie.operator('mrelay.curve_align',text=label)
            op.axis,op.method,op.space=axis,method,'local'
        pie.operator_context='INVOKE_DEFAULT'
        pie.operator('mrelay.curve_align',text='坐标系与对齐参数')
        pie.operator('mrelay.curve_flick',text='滑动对称')


def _visible_controls(data):
    for i, spline in enumerate(data.splines):
        bezier = spline.type == 'BEZIER'
        for j, pt in enumerate(spline.bezier_points if bezier else spline.points):
            if not pt.hide:
                yield (i,j), pt, bezier


def pick_control(obj, mouse, project, pixels=16):
    nearest = None
    for key, pt, bezier in _visible_controls(obj.data):
        p = project(obj.matrix_world @ (pt.co if bezier else pt.co.xyz))
        if p is None:
            continue
        d = math.dist(mouse, p[:2])
        item = (d, p[2], key)
        if d <= pixels and (nearest is None or item < nearest):
            nearest = item
    return nearest[2] if nearest else None


def _select(data, selected):
    for key, pt, bezier in _visible_controls(data):
        if bezier:
            pt.select_control_point = pt.select_left_handle = pt.select_right_handle = key in selected
        else:
            pt.select = key in selected


class MR_OT_curve_pick_points(bpy.types.Operator):
    bl_idname = 'mrelay.curve_pick_points'
    bl_label = 'MRelay · 点选曲线控制点'
    bl_options = {'UNDO', 'BLOCKING'}

    @classmethod
    def poll(cls, ctx):
        return bool(ctx.mode=='OBJECT' and ctx.area and ctx.area.type=='VIEW_3D' and ctx.object and ctx.object.type=='CURVE')

    def invoke(self, ctx, event):
        try:
            self.target = lookup(ctx, ctx.object.name)
        except ValueError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        self.data = self.target.data
        self.selected = {k for k,p,b in _visible_controls(self.data) if (p.select_control_point if b else p.select)}
        self.hint(ctx)
        ctx.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def hint(self, ctx):
        ctx.area.header_text_set(f'已选 {sorted(self.selected)[:8]} · 左键单选 Shift 切换 Ctrl 整条 · Enter 确认 Esc 取消')

    def modal(self, ctx, event):
        if (not ctx.area or ctx.mode!='OBJECT' or ctx.object!=self.target or self.target.data!=self.data
                or event.type in {'ESC','RIGHTMOUSE','WINDOW_DEACTIVATE'}):
            self.cancel(ctx)
            return {'CANCELLED'}
        if event.value != 'PRESS':
            return {'RUNNING_MODAL'}
        if event.type in {'RET','NUMPAD_ENTER','SPACE'}:
            if self.data.users > 1 or self.data.library:
                self.target.data = self.data.copy()
            _select(self.target.data, self.selected)
            self.target.data.update_tag()
            self.cancel(ctx)
            return {'FINISHED'}
        if event.type == 'LEFTMOUSE':
            mat = ctx.region_data.perspective_matrix
            def project(p):
                q = mat @ p.to_4d()
                if q.w <= 0:
                    return None
                return ((q.x/q.w+1)*ctx.region.width*.5,(q.y/q.w+1)*ctx.region.height*.5,q.w)
            key = pick_control(self.target, (event.mouse_region_x,event.mouse_region_y), project)
            if not event.shift:
                self.selected.clear()
            if key:
                ids = {k for k,_,_ in _visible_controls(self.data) if k[0]==key[0]} if event.ctrl else {key}
                self.selected.symmetric_difference_update(ids)
            self.hint(ctx)
        return {'RUNNING_MODAL'}

    def cancel(self, ctx):
        if ctx.area:
            ctx.area.header_text_set(None)
            ctx.area.tag_redraw()


class MR_OT_curve_draw_path(bpy.types.Operator):
    bl_idname = 'mrelay.curve_draw_path'
    bl_label = 'MRelay · 连续绘制曲线'
    bl_options = {'UNDO', 'BLOCKING'}

    @classmethod
    def poll(cls, ctx):
        return ctx.mode=='OBJECT' and ctx.area and ctx.area.type=='VIEW_3D'

    def invoke(self, ctx, event):
        from .curve_ops import curve_start
        self.origin = ctx.scene.cursor.location.copy()
        self.points = []
        name = curve_start(ctx)['operation']['object']
        self.target = bpy.data.objects[name]
        self.data = self.target.data
        self.hint(ctx)
        ctx.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def hint(self, ctx):
        ctx.area.header_text_set(f'{len(self.points)} 点 · 左键绘制 Ctrl 整格 Backspace 回退 Enter 完成 C 闭合 Esc 取消')
        ctx.area.tag_redraw()

    def modal(self, ctx, event):
        if (not ctx.area or ctx.mode!='OBJECT' or self.target.data != self.data
                or event.type in {'ESC','RIGHTMOUSE','WINDOW_DEACTIVATE'}):
            self.cancel(ctx)
            return {'CANCELLED'}
        if event.value!='PRESS':
            return {'RUNNING_MODAL'}
        if event.type in {'C','RET','NUMPAD_ENTER'} and len(self.points)>=(3 if event.type=='C' else 1):
            self.data.splines[0].use_cyclic_u = event.type=='C'
            ctx.view_layer.objects.active = self.target
            self.target.select_set(True)
            ctx.area.header_text_set(None)
            ctx.area.tag_redraw()
            return {'FINISHED'}
        if event.type=='LEFTMOUSE' and len(self.points)<10000:
            from bpy_extras.view3d_utils import region_2d_to_location_3d
            pos = region_2d_to_location_3d(ctx.region, ctx.region_data, (event.mouse_region_x,event.mouse_region_y), self.origin)
            if event.ctrl:
                pos.xyz = tuple(round(v) for v in pos)
            p = pos-self.origin
            if self.points and (p-self.points[-1]).length < 1e-7:
                return {'RUNNING_MODAL'}
            pts = self.data.splines[0].points
            if self.points:
                pts.add(1)
            pts[-1].co = (*p,1)
            self.points.append(p)
        elif event.type=='BACK_SPACE' and self.points:
            self.points.pop()
            self.data.splines.clear()
            pts = self.data.splines.new('POLY').points
            if self.points:
                pts.add(len(self.points)-1)
                for pt,p in zip(pts,self.points):
                    pt.co = (*p,1)
            else:
                pts[0].co = (0,0,0,1)
        self.hint(ctx)
        return {'RUNNING_MODAL'}

    def cancel(self, ctx):
        if ctx.area:
            ctx.area.header_text_set(None)
            ctx.area.tag_redraw()
        if self.target.data == self.data:
            bpy.data.objects.remove(self.target, do_unlink=True)
            if not self.data.users:
                bpy.data.curves.remove(self.data)
