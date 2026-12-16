# SPDX-License-Identifier: GPL-3.0-only
"""Transient library browser. Textures and handlers are scoped to the current session."""
from pathlib import Path
import bpy
import bpy.utils.previews
from mathutils import Vector
from .extra_mesh_library import plug_shelf

_cache=None


class MR_OT_pick_shelf(bpy.types.Operator):
    bl_idname='mrelay.open_plug_shelf'
    bl_label='MRelay · 打开嵌件目录'
    directory:bpy.props.StringProperty(subtype='DIR_PATH')
    library:bpy.props.StringProperty(name='首个库名',default='Inserts')

    def invoke(self,ctx,event):
        ctx.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self,ctx):
        directory=str(Path(bpy.path.abspath(self.directory)).resolve())
        if not Path(directory).is_dir():return {'CANCELLED'}
        try:
            state=plug_shelf(ctx,directory)['operation']
            if not state['libraries']:
                plug_shelf(ctx,directory,action='add',library=self.library)
            ctx.window_manager['_mr_shelf_dir']=directory
            return bpy.ops.mrelay.plug_gallery('INVOKE_DEFAULT')
        except Exception as e:
            self.report({'ERROR'},str(e))
            return {'CANCELLED'}


class MR_OT_plug_gallery(bpy.types.Operator):
    bl_idname='mrelay.plug_gallery'
    bl_label='MRelay · 嵌件浏览器'

    def invoke(self,ctx,event):
        directory=ctx.window_manager.get('_mr_shelf_dir','')
        if not directory:return bpy.ops.mrelay.open_plug_shelf('INVOKE_DEFAULT')
        state=plug_shelf(ctx,directory,action='reload')['operation']
        self.items=[]
        _cache.clear()
        for lib,entries in state['libraries'].items():
            for alias in entries:
                if len(self.items)>=256:break
                path=state['previews'][lib][alias]
                if path not in _cache:_cache.load(path,path,'IMAGE')
                self.items.append((lib,alias,path))
        return ctx.window_manager.invoke_popup(self,width=560)
    def draw(self,ctx):
        box=self.layout
        box.operator('mrelay.open_plug_shelf',text='选择目录')
        if not self.items:box.label(text='当前目录暂无嵌件')
        grid=box.grid_flow(columns=4,even_columns=True)
        for lib,alias,path in self.items:
            if path not in _cache:continue
            col=grid.column()
            col.template_icon(icon_value=_cache[path].icon_id,scale=4.)
            button=col.operator('mrelay.place_plug',text=lib+' / '+alias)
            button.library=lib
            button.entry=alias
    def execute(self,ctx):
        return {'FINISHED'}


class MR_OT_place_plug(bpy.types.Operator):
    bl_idname='mrelay.place_plug'
    bl_label='MRelay · 嵌件跟随放置'
    bl_options={'REGISTER','UNDO'}
    library:bpy.props.StringProperty()
    entry:bpy.props.StringProperty()
    size:bpy.props.FloatProperty(default=1.,min=.001,max=1000.)

    def invoke(self,ctx,event):
        if not ctx.area or ctx.area.type!='VIEW_3D' or ctx.mode!='OBJECT' or not ctx.object or ctx.object.type!='MESH':
            self.report({'WARNING'},'先选择接收网格并在三维视图操作')
            return {'CANCELLED'}
        self.target=ctx.object.name
        self.win=ctx.window.as_pointer()
        self.area=ctx.area
        self.region=next(r for r in ctx.area.regions if r.type=='WINDOW')
        directory=ctx.window_manager.get('_mr_shelf_dir','')
        state=plug_shelf(ctx,directory,'preview',library=self.library,name=self.entry)['operation']
        self.path=state['thumbnail']
        self.xy=None
        self.hit=None
        self.texture=bpy.data.images.load(self.path,check_existing=False)
        self.handle=bpy.types.SpaceView3D.draw_handler_add(self.preview,(),'WINDOW','POST_PIXEL')
        self.area.header_text_set('移动到表面 · 滚轮缩放 · 左键放置 · Esc 取消')
        ctx.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def preview(self):
        if not self.xy or not self.hit or bpy.context.area!=self.area:return
        import gpu
        from gpu_extras.presets import draw_texture_2d
        size=min(220,max(24,self.size*90))
        previous=gpu.state.blend_get()
        try:
            gpu.state.blend_set('ALPHA')
            draw_texture_2d(gpu.texture.from_image(self.texture),(self.xy[0]-size/2,self.xy[1]-size/2),size,size)
        finally:gpu.state.blend_set(previous)

    def cancel(self,ctx):
        if self.handle:
            bpy.types.SpaceView3D.draw_handler_remove(self.handle,'WINDOW')
            self.handle=None
            if self.texture and not self.texture.users:bpy.data.images.remove(self.texture)
            try:
                self.area.header_text_set(None)
                self.area.tag_redraw()
            except ReferenceError:pass

    def modal(self,ctx,event):
        from bpy_extras import view3d_utils as vu
        o=ctx.view_layer.objects.get(self.target)
        if not o or event.type in ('ESC','RIGHTMOUSE','WINDOW_DEACTIVATE') or ctx.area!=self.area:
            self.cancel(ctx)
            return {'CANCELLED'}
        try:
            if event.type in ('WHEELUPMOUSE','WHEELDOWNMOUSE'):
                self.size*=1.1 if event.type=='WHEELUPMOUSE' else 1/1.1
                self.area.tag_redraw()
            if event.type not in ('MOUSEMOVE','LEFTMOUSE'):return {'RUNNING_MODAL'}
            region=self.region
            view=self.area.spaces.active.region_3d
            self.xy=(event.mouse_x-region.x,event.mouse_y-region.y)
            origin=vu.region_2d_to_origin_3d(region,view,self.xy)
            direction=vu.region_2d_to_vector_3d(region,view,self.xy)
            inv=o.matrix_world.inverted()
            hit,pt,normal,index=o.ray_cast(inv@origin,inv.to_3x3()@direction)
            self.hit=(o.matrix_world@pt,index) if hit and 0<=index<len(o.data.polygons) else None
            self.area.tag_redraw()
            if self.hit and event.type=='LEFTMOUSE' and event.value=='PRESS':
                loc,index=self.hit
                r=plug_shelf(ctx,ctx.window_manager['_mr_shelf_dir'],'insert',library=self.library,
                             name=self.entry,scale=self.size,face=index,target=o.name)
                if not r['passed']:raise ValueError('嵌件未通过网格门禁')
                new=bpy.data.objects[r['operation']['object']]
                new.location=loc
                new.name=self.entry
                self.cancel(ctx)
                return {'FINISHED'}
            return {'RUNNING_MODAL'}
        except Exception as e:
            self.cancel(ctx)
            self.report({'ERROR'},str(e))
            return {'CANCELLED'}


_classes=(MR_OT_pick_shelf,MR_OT_plug_gallery,MR_OT_place_plug)

def register():
    global _cache
    _cache=bpy.utils.previews.new()
    for cls in _classes:bpy.utils.register_class(cls)

def unregister():
    global _cache
    for cls in reversed(_classes):bpy.utils.unregister_class(cls)
    if _cache is not None:
        bpy.utils.previews.remove(_cache)
        _cache=None
