# SPDX-License-Identifier: GPL-3.0-only
"""3D viewport snapshots and annotations stored in the current blend."""
from pathlib import Path
import bpy
import json
import tempfile
import uuid
from .workspace_ops import viewport
from .studio_actions import done

_KEY = 'mr_canvas_active'
_INDEX = 'mr_canvas_index'
_handle = None
_suspended = False


def _views(scene):
    return json.loads(scene.get(_INDEX,'{}'))


def _state(space):
    r=space.region_3d
    s=space.shading
    return dict(q=list(r.view_rotation),center=list(r.view_location),distance=r.view_distance,
                projection=r.view_perspective,zoom=r.view_camera_zoom,offset=list(r.view_camera_offset),
                lens=space.lens,overlays=space.overlay.show_overlays,
                shading={k:getattr(s,k) for k in ('type','light','color_type','show_cavity','show_shadows','show_xray','show_object_outline','cavity_type','background_type')})


def _restore(space,state):
    r=space.region_3d
    r.view_rotation=state['q']
    r.view_location=state['center']
    r.view_distance=state['distance']
    r.view_perspective=state['projection']
    r.view_camera_zoom=state['zoom']
    r.view_camera_offset=state['offset']
    space.lens=state['lens']
    space.overlay.show_overlays=state['overlays']
    for k,v in state['shading'].items():
        setattr(space.shading,k,v)



def _image(scene,uid):
    image=scene.get('mr_image_'+uid)
    if not isinstance(image,bpy.types.Image) or not image.packed_file:
        raise ValueError('缺少内嵌的视图快照')
    return image


def share_active(ctx):
    from . import tablet
    uid=ctx.scene.get(_KEY)
    if uid and tablet.status()['active']:
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'view.png'
            path.write_bytes(_image(ctx.scene,uid).packed_file.data)
            tablet.share_png(path)


def _sync(ctx):
    from . import tablet
    if tablet.status()['active']:
        tablet.refresh_canvas()
        share_active(ctx)
    for a in ctx.screen.areas:
        if a.type=='VIEW_3D':
            a.tag_redraw()


def _snapshot(ctx,area,path):
    global _suspended
    if path is None:
        if bpy.app.background:
            raise ValueError('后台模式请传入 PNG 路径')
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'snapshot.png'
            _suspended=True
            try:
                region=next(r for r in area.regions if r.type=='WINDOW')
                import gpu
                import numpy as np
                with ctx.temp_override(area=area,region=region):
                    space=area.spaces.active
                    view=space.region_3d
                    w,h=region.width,region.height
                    if min(w,h)<2:
                        raise ValueError('请先展开 3D 视图')
                    scale=min(1.,1920/max(w,h))
                    w,h=round(w*scale),round(h*scale)
                    off=gpu.types.GPUOffScreen(w,h)
                    try:
                        off.draw_view3d(ctx.scene,ctx.view_layer,space,region,view.view_matrix,
                                        view.window_matrix,do_color_management=True)
                        with off.bind():
                            pixels=gpu.state.active_framebuffer_get().read_color(0,0,w,h,4,0,'FLOAT')
                            pixels.dimensions=w*h*4
                            rgba=np.asarray(pixels,dtype=np.float32).copy()
                    finally:
                        off.free()
                    tmp=bpy.data.images.new('MRelay Capture',w,h,alpha=True)
                    try:
                        tmp.colorspace_settings.name='Non-Color'
                        tmp.pixels.foreach_set(rgba)
                        tmp.file_format='PNG'
                        tmp.filepath_raw=str(output)
                        tmp.save()
                    finally:
                        bpy.data.images.remove(tmp)
                return _snapshot(ctx,area,str(output))
            finally:
                _suspended=False
    p=Path(path)
    if not p.is_absolute() or p.stat().st_size>16000000:
        raise ValueError('需要 16 MB 以内 PNG 文件绝对路径')
    data=p.read_bytes()
    if data[:8]!=b'\x89PNG\r\n\x1a\n' or not all(0<int.from_bytes(data[i:i+4],'big')<=8192 for i in (16,20)):
        raise ValueError('无效的 PNG 或尺寸超限')
    image=bpy.data.images.load(str(p),check_existing=False)
    try:
        image.name='MRelay View'
        image.pack(data=data,data_len=len(data))
        return image
    except Exception:
        bpy.data.images.remove(image)
        raise


def canvas(ctx,action='list',uid=None,label='Sketch',path=None,ink=True,independent=False):
    """Capture, duplicate, switch, next, previous, clear, rename, remove or hide a saved view."""
    scene=ctx.scene
    views=_views(scene)
    focus=scene.get(_KEY,'')
    key=uid or focus
    area,space=viewport(ctx)
    if action=='list':
        return done('canvas',active=focus,views=views)
    from . import tablet
    if tablet.status()['active']:
        tablet._flush(tablet._server,16)
    if action in ('capture','duplicate'):
        if action=='duplicate':
            state=views[key]['state']
            image=_image(scene,key)
            if independent:
                import numpy as np
                pixels=np.empty(len(image.pixels),dtype=np.float32)
                image.pixels.foreach_get(pixels)
                clone=image.copy()
                try:
                    clone.pixels.foreach_set(pixels)
                    clone.update()
                    clone.pack()
                    image=clone
                except Exception:
                    bpy.data.images.remove(clone)
                    raise
            notes=scene.get('mr_ink_'+key,'[]') if ink else '[]'
        else:
            state=_state(space)
            image=_snapshot(ctx,area,path)
            notes='[]'
        key=uuid.uuid4().hex
        views[key]=dict(label=str(label)[:100],state=state)
        scene['mr_image_'+key]=image
        scene['mr_ink_'+key]=notes
    elif action in ('next','previous'):
        keys=list(views)
        if not keys:
            raise ValueError('没有已保存的视图')
        offset=1 if action=='next' else -1
        key=keys[(keys.index(focus)+offset)%len(keys)] if focus in keys else keys[0 if offset>0 else -1]
    elif action=='hide':
        key=''
    elif key not in views:
        raise ValueError('找不到画布')
    elif action in ('undo','redo'):
        tablet.history(scene,key,action)
    elif action=='clear':
        scene.pop('mr_redo_'+key,None)
        scene['mr_ink_'+key]='[]'
    elif action=='save_view':
        views[key]['state']=_state(space)
    elif action=='rename':
        views[key]['label']=str(label)[:100]
    elif action=='remove':
        image=scene.get('mr_image_'+key)
        scene.pop('mr_image_'+key,None)
        scene.pop('mr_ink_'+key,None)
        scene.pop('mr_redo_'+key,None)
        del views[key]
        if image and image.users==0:
            bpy.data.images.remove(image)
        key=focus if focus in views else next(iter(views),'')
    elif action!='switch':
        raise ValueError('未知画布操作')
    if key:
        _image(scene,key)
        if action not in ('capture','clear','rename','undo','redo','save_view'):
            _restore(space,views[key]['state'])
    scene[_KEY]=key
    scene[_INDEX]=json.dumps(views,ensure_ascii=False)
    _sync(ctx)
    return done('canvas',active=key,views=views)


def _overlay():
    if _suspended:
        return
    ctx=bpy.context
    scene=ctx.scene
    key=scene.get(_KEY)
    if not key or not ctx.region_data:
        return
    state=_views(scene).get(key,{}).get('state')
    if not state:
        return
    r=ctx.region_data
    if r.view_perspective!=state['projection'] or any(abs(x-y)>1e-4 for x,y in zip([*r.view_rotation,*r.view_location,r.view_distance,ctx.space_data.lens,r.view_camera_zoom,*r.view_camera_offset],[*state['q'],*state['center'],state['distance'],state['lens'],state['zoom'],*state['offset']])):
        return
    image=scene.get('mr_image_'+key)
    if image:
        from . import canvas_draw
        canvas_draw.draw(ctx,image,json.loads(scene.get('mr_ink_'+key,'[]')))


class MR_OT_canvas(bpy.types.Operator):
    bl_idname='mrelay.canvas'
    bl_label='MRelay · 视图画布'
    bl_options={'REGISTER','UNDO'}
    action:bpy.props.EnumProperty(items=[(k,v,'') for k,v in [
        ('capture','截取视图'),('next','下一张'),('previous','上一张'),('hide','隐藏'),
        ('undo','撤销笔迹'),('redo','重做笔迹'),('duplicate','复制画布'),('switch','显示'),('clear','清空笔迹'),('remove','移除画布')]])
    uid:bpy.props.StringProperty(default='')
    ink:bpy.props.BoolProperty(default=True,name='保留笔迹')

    def invoke(self,ctx,event):
        if self.action in ('remove','clear'):
            return ctx.window_manager.invoke_confirm(self,event)
        return self.execute(ctx)

    def execute(self,ctx):
        try:
            canvas(ctx,self.action,self.uid,ink=self.ink)
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class MR_OT_gallery(bpy.types.Operator):
    bl_idname='mrelay.gallery'
    bl_label='MRelay · 画布浏览器'

    def invoke(self,ctx,event):
        return ctx.window_manager.invoke_popup(self,width=460)

    def draw(self,ctx):
        layout=self.layout
        row=layout.row(align=True)
        for action,title in [('capture','截取视图'),('previous','上一张'),('next','下一张'),('hide','隐藏'),('undo','撤销'),('redo','重做')]:
            row.operator('mrelay.canvas',text=title).action=action
        for uid,view in _views(ctx.scene).items():
            row=layout.row(align=True)
            img=ctx.scene.get('mr_image_'+uid)
            if img:
                row.template_icon(icon_value=img.preview_ensure().icon_id,scale=3)
            for action,title in [('switch',view['label']),('duplicate','复制'),('duplicate','无笔迹副本'),('clear','清空'),('remove','删除')]:
                op=row.operator('mrelay.canvas',text=title,depress=action=='switch' and uid==ctx.scene.get(_KEY))
                op.action=action
                op.uid=uid
                op.ink=title!='无笔迹副本'

    def execute(self,ctx):
        return {'FINISHED'}


TOOLS={'canvas':canvas}


def register():
    global _handle
    bpy.utils.register_class(MR_OT_canvas)
    bpy.utils.register_class(MR_OT_gallery)
    if not bpy.app.background:
        _handle=bpy.types.SpaceView3D.draw_handler_add(_overlay,(),'WINDOW','POST_PIXEL')


def unregister():
    global _handle
    if _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle,'WINDOW')
        _handle=None
    if not bpy.app.background:
        from . import canvas_draw
        canvas_draw.clear()
    bpy.utils.unregister_class(MR_OT_gallery)
    bpy.utils.unregister_class(MR_OT_canvas)
