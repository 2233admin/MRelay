# SPDX-License-Identifier: GPL-3.0-only
import bpy
import numpy as np
from bpy.props import PointerProperty, EnumProperty, FloatProperty
from pathlib import Path
from tempfile import TemporaryDirectory
from .. import relay

modes=[('grade','曝光与饱和度',''),('line','提取边线',''),('key','去绿幕',''),('mirror','水平翻转',''),('gray','黑白',''),('invert','负片',''),('emboss','浮雕网格','')]

class MRImage(bpy.types.PropertyGroup):
    source: PointerProperty(type=bpy.types.Image,name='原图')
    mode: EnumProperty(items=modes,name='操作')
    exposure: FloatProperty(name='曝光',default=0,min=-6,max=6)
    saturation: FloatProperty(name='饱和度',default=1,min=0,max=3)
    strength: FloatProperty(name='强度',min=0.01,max=5,default=1)

def relief(ctx,y,k):
    h,w=y.shape
    d=max(1,int(np.ceil(max(w,h)/192)))
    z=y[::d,::d]
    h,w=z.shape
    if min(h,w)<2: raise ValueError('图像过窄')
    verts=[((i-w/2)/max(w,h)*4,(j-h/2)/max(w,h)*4,float(z[j,i])*k) for j in range(h) for i in range(w)]
    faces=[(n,n+1,n+w+1,n+w) for n in range(w*(h-1)) if n%w<w-1]
    mesh=bpy.data.meshes.new('MRelay · 浮雕')
    mesh.from_pydata(verts,[],faces)
    obj=bpy.data.objects.new(mesh.name,mesh)
    ctx.scene.collection.objects.link(obj)
    ctx.view_layer.objects.active=obj
    obj.select_set(True)

class MR_OT_image(bpy.types.Operator):
    bl_idname='mrelay.image'
    bl_label='制作本地副本'
    bl_options={'UNDO'}
    def execute(self,ctx):
        from .. import project,refresh
        t=ctx.window_manager.mr_image
        settings=ctx.window_manager.mrelay
        try:
            im=t.source
            if not im or not im.has_data or im.channels!=4: raise ValueError('请选择已加载的 RGBA 图像')
            w,h=im.size
            if w*h>17000000: raise ValueError('请先缩小到 1700 万像素以内')
            a=np.empty(w*h*4,dtype=np.float32)
            im.pixels.foreach_get(a)
            a=a.reshape(h,w,4)
            rgb=a[:,:,:3]
            y=rgb @ np.array([.2126,.7152,.0722],np.float32)
            k=t.strength
            if t.mode=='emboss':
                relief(ctx,y,k)
                return {'FINISHED'}
            if t.mode=='key':
                diff=rgb[:,:,1]-np.maximum(rgb[:,:,0],rgb[:,:,2])
                a[:,:,3]*=1-np.clip(diff*k*4,0,1)
            elif t.mode=='line':
                if min(w,h)<2: raise ValueError('图像过小')
                rgb[:]=(1-np.hypot(*np.gradient(y))*k*6)[:,:,None]
            elif t.mode=='gray': rgb[:]=y[:,:,None]
            elif t.mode=='invert': rgb[:]=1-rgb
            elif t.mode=='mirror': a=a[:,::-1].copy()
            else: rgb[:]=(y[:,:,None]+t.saturation*(rgb-y[:,:,None]))*2**t.exposure
            out=bpy.data.images.new('MRelay '+t.mode,w,h,alpha=True,float_buffer=True)
            try:
                out.pixels.foreach_set(np.clip(a,0,1).ravel())
                with TemporaryDirectory() as tmp:
                    path=Path(tmp)/(t.mode+'.png')
                    out.file_format='PNG'
                    out.save(filepath=str(path))
                    job=relay.submit(project(settings),'asset',prompt=im.name+' · '+dict((v,n) for v,n,_ in modes)[t.mode],source=path)
            finally:
                bpy.data.images.remove(out)
            t.source=bpy.data.images.load(job['result'])
            refresh(settings)
            settings.index=0
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}

class MR_PT_image(bpy.types.Panel):
    bl_label='图像处理'
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_category='MRelay'
    bl_options={'DEFAULT_CLOSED'}
    def draw(self,ctx):
        t=ctx.window_manager.mr_image
        ui=self.layout
        ui.template_ID(t,'source',open='image.open')
        ui.prop(t,'mode')
        if t.mode=='grade':
            ui.prop(t,'exposure')
            ui.prop(t,'saturation')
        if t.mode in ('key','line','emboss'): ui.prop(t,'strength')
        ui.operator('mrelay.image',text='生成网格' if t.mode=='emboss' else '保存新图到历史')

classes=(MRImage,MR_OT_image,MR_PT_image)
def register():
    for c in classes: bpy.utils.register_class(c)
    bpy.types.WindowManager.mr_image=PointerProperty(type=MRImage)
def unregister():
    del bpy.types.WindowManager.mr_image
    for c in reversed(classes): bpy.utils.unregister_class(c)
