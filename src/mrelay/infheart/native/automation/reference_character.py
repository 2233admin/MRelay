# SPDX-License-Identifier: GPL-3.0-only
"""Build a stylized doll from an explicit, reviewable front-view brief."""
import colorsys
import json
import math
import re
import bpy
from mathutils import Vector
from .pipeline_gate import pipeline_gate


def _sample(image, point):
    x, y = point
    w, h = image.size
    if not all(type(v) in (float, int) and 0 <= v < 1 for v in point):
        raise ValueError("Swatches use normalized coordinates from the upper left")
    # Reject transparent background pixels and take a small tinted patch median.
    pixels = image.pixels
    samples = []
    r = max(1, min(w, h) // 160)
    for j in range(max(0, int(y*h)-r), min(h, int(y*h)+r+1)):
        for i in range(max(0, int(x*w)-r), min(w, int(x*w)+r+1)):
            start = ((h-1-j)*w+i)*4
            if pixels[start+3] > .5:
                samples.append(tuple(pixels[start:start+3]))
    if not samples:
        raise ValueError("Swatch is outside the opaque subject")
    color = [sorted(channel)[len(samples)//2] for channel in zip(*samples)]
    if image.is_float:
        color = [12.92*c if c <= .0031308 else 1.055*c**(1/2.4)-.055 for c in color]
    return tuple(min(1., max(0., c)) for c in color)


def _hex(rgb):
    return '#' + ''.join(f'{round(min(1., max(0., c))*255):02X}' for c in rgb)


def brief(image, bounds, chin, swatches, views=None, colors=None):
    """Image names must refer to already loaded images. Never read a model-supplied path."""
    def check_image(name):
        im = bpy.data.images.get(name) if isinstance(name, str) else None
        if not im or min(im.size) < 16 or not im.has_data or im.channels != 4:
            raise ValueError('Load a color reference in Blender before building')
        return im

    front = check_image(image)
    if len(bounds) != 4 or not all(type(v) in (int,float) and 0 <= v <= 1 for v in bounds):
        raise ValueError('Expected normalized left, top, right, bottom')
    l,t,r,b = bounds
    if not l < r or type(chin) not in (int,float) or not t < chin < b:
        raise ValueError('Expected bounds and chin in top-left image coordinates')
    w,h = front.size
    aspect = (r-l)*w / ((b-t)*h)
    fraction = (b-chin)/(b-t)
    if not .48 <= aspect <= 1.02 or not .32 <= fraction <= .57:
        raise ValueError('This template expects a full chibi figure including the hair loop and feet')
    if not isinstance(swatches,dict) or 'hair' not in swatches:
        raise ValueError('Provide a hair color sample on the source image')
    palette = dict(skin='#FFE7D9', white='#FFF6EE', ink='#141730')
    hair = _sample(front, swatches['hair'])
    hue,sat,value = colorsys.rgb_to_hsv(*hair)
    def variant(ds, dv):
        return _hex(colorsys.hsv_to_rgb(hue, max(0.,min(1.,sat+ds)), min(1.,value*dv)))
    palette.update(hair=_hex(hair), shade=variant(.04,.58), light=variant(-.15,1.40),
                   iris=variant(-.05,1.56))
    for key,point in swatches.items():
        if key not in palette:
            raise ValueError('Unknown palette entry')
        palette[key] = _hex(_sample(front, point))
    for key,val in (colors or {}).items():
        if key not in palette or not isinstance(val,str) or not re.fullmatch('#[0-9a-fA-F]{6}',val):
            raise ValueError('Expected named #RRGGBB overrides')
        palette[key] = val
    evidence = {}
    profiles = []
    for side,source in (views or {}).items():
        if side not in {'left','right','back','sheet'} or source.get('origin') not in {'observed','inferred'}:
            raise ValueError('Label each supplementary view observed or inferred')
        other=check_image(source['image'])
        evidence[side] = dict(image=source['image'],origin=source['origin'])
        if 'bounds' in source:
            box=source['bounds']
            if len(box)!=4 or not all(type(v) in (int,float) and 0<=v<=1 for v in box):
                raise ValueError('Invalid guide bounds')
            x0,y0,x1,y1=box
            if x0>=x1 or y0>=y1:
                raise ValueError('Invalid guide bounds')
            evidence[side]['bounds']=list(box)
            if side in ('left','right'):
                ratio=(x1-x0)*other.size[0]/((y1-y0)*other.size[1])
                profiles.append((source['origin']=='observed',ratio))
    observed=[r for known,r in profiles if known]
    ratios=observed or [r for _,r in profiles]
    return dict(template='chibi-maid',front=image,size=[w,h],bounds=list(bounds),chin=chin,
                palette=palette,views=evidence,aspect=aspect,body_fraction=fraction,
                side_aspect=sum(ratios)/len(ratios) if ratios else None,
                uncertain=[side for side in ('left','right','back')
                           if evidence.get(side,{}).get('origin')!='observed'])


def _uv(mesh):
    """Unique face cells for flat-color assets. UV seams follow polygon borders."""
    layer = mesh.uv_layers.new(name='FaceTiles')
    grid = math.ceil(math.sqrt(len(mesh.polygons)))
    for face in mesh.polygons:
        axis = max(range(3), key=lambda k:abs(face.normal[k]))
        axes = [(axis+1)%3, (axis+2)%3]
        corners = [mesh.vertices[i].co for i in face.vertices]
        mins = [min(p[k] for p in corners) for k in axes]
        span = max(max(p[k] for p in corners)-m for k,m in zip(axes,mins))
        if span <= 0:
            raise ValueError('Point face')
        for loop,pt in zip(face.loop_indices,corners):
            u,v = [(pt[k]-m)/span for k,m in zip(axes,mins)]
            layer.uv[loop].vector = ((face.index%grid+.04+.92*u)/grid,
                                     (face.index//grid+.04+.92*v)/grid)


def _rig(ctx, collection, objects, warp):
    data = bpy.data.armatures.new('Doll Skeleton')
    rig = bpy.data.objects.new('Doll Rig',data)
    collection.objects.link(rig)
    rig.show_in_front = False
    rig.display_type = 'WIRE'
    data.display_type = 'STICK'
    ctx.view_layer.update()
    ctx.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        def bone(name, a,b, parent=None):
            joint=data.edit_bones.new(name)
            joint.head=warp(a)
            joint.tail=warp(b)
            if parent:
                joint.parent=data.edit_bones[parent]
        bone('hips',(0,0,.55),(0,0,.94))
        bone('torso',(0,0,.94),(0,0,1.4),'hips')
        bone('head',(0,0,1.4),(0,0,2.4),'torso')
        bone('hair',(0,.48,2.22),(0,.48,1.23),'head')
        bone('skirt',(0,0,.94),(0,0,.32),'hips')
        for side,s in [('L',1),('R',-1)]:
            bone('arm.'+side,(s*.27,0,1.32),(s*.54,-.19,.73),'torso')
            bone('leg.'+side,(s*.15,0,.58),(s*.15,0,.075),'hips')
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
    for obj in objects:
        part=obj['part']
        joint='head' if part.startswith('eye.') else part
        if joint not in data.bones:
            raise ValueError('No bone for '+joint)
        obj.parent=rig
        obj.vertex_groups.new(name=joint).add(list(range(len(obj.data.vertices))),1.,'REPLACE')
        obj.modifiers.new('Pose','ARMATURE').object=rig
    rig.select_set(False)
    return rig


def _blink(obj, warp):
    obj.shape_key_add(name='Basis')
    key=obj.shape_key_add(name='Blink')
    key.value=0.
    center=warp((0,0,1.89))[2]
    for p in key.data:
        p.co.z=center+(p.co.z-center)*.04
        if 'lash' not in obj.name.lower():
            p.co.y+=.19


def _cameras(ctx,collection):
    cameras={}
    for name,angle in [('Front',0),('Right',90),('Back',180),('Left',270),('ThreeQuarter',35)]:
        data=bpy.data.cameras.new(name)
        data.type='ORTHO'
        data.ortho_scale=3.64
        cam=bpy.data.objects.new('Doll '+name,data)
        collection.objects.link(cam)
        a=math.radians(angle)
        cam.location=(8*math.sin(a),-8*math.cos(a),1.61)
        cam.rotation_euler=(math.pi/2,0,a)
        ctx.view_layer.update()
        cam.hide_set(True)
        cameras[name]=cam.name
    return cameras


def reference_character(ctx,image,bounds,chin,swatches,views=None,colors=None,
                        depth=None,limit_exclusive=12000):
    """Build one editable chibi-maid draft from an annotated front image, without file IO."""
    from .character_body import build_body
    from .character_head import build_head
    if ctx.mode!='OBJECT' or (depth is not None and (type(depth) not in (int,float) or not .75<=depth<=1.25)):
        raise ValueError('Use object mode and a depth factor between .75 and 1.25')
    if type(limit_exclusive)!=int or not 1<=limit_exclusive<=12000:
        raise ValueError('Invalid triangle budget')
    info=brief(image,bounds,chin,swatches,views,colors)
    if depth is None:
        # Default rest silhouette width 2.20 and depth 1.62.
        relative=info['side_aspect']/info['aspect'] if info['side_aspect'] else 1.62/2.20
        depth=max(.75,min(1.25,relative*2.20/1.62))
    info['depth']=depth
    pivot=3.21*info['body_fraction']
    width=3.21*info['aspect']/2.20

    def warp(point):
        x,y,z=point
        height=z*pivot/1.4 if z<=1.4 else pivot+(z-1.4)*(3.21-pivot)/1.81
        return Vector((x*width,y*width*depth,height))

    collection=bpy.data.collections.new('Reference Doll')
    ctx.scene.collection.children.link(collection)
    original=ctx.view_layer.objects.active
    selected=list(ctx.selected_objects)
    owned=(bpy.data.meshes,bpy.data.materials,bpy.data.armatures,bpy.data.cameras)
    previous=[set(group) for group in owned]
    try:
        objects=build_body(ctx,collection,info['palette'])+build_head(ctx,collection,info['palette'])
        for obj in objects:
            for v in obj.data.vertices:
                v.co=warp(v.co)
            obj.data.update()
            _uv(obj.data)
            if obj['part'].startswith('eye.'):
                _blink(obj,warp)
        for o in selected:
            o.select_set(False)
        rig=_rig(ctx,collection,objects,warp)
        ctx.view_layer.update()
        cameras=_cameras(ctx,collection)
        ctx.view_layer.update()
        names=[o.name for o in objects]
        report=pipeline_gate(ctx,names,limit_exclusive,require_rig=True,require_weights=True,
                             require_uv=True,require_materials=True)
        report['operation']=dict(kind='reference_character',collection=collection.name,
                                 rig=rig.name,names=names,cameras=cameras,brief=info)
        collection['reference_brief']=json.dumps(info,ensure_ascii=False)
        return report
    except Exception:
        for obj in list(collection.objects):
            bpy.data.objects.remove(obj,do_unlink=True)
        bpy.data.collections.remove(collection)
        for group,old in zip(owned,previous):
            for item in set(group)-old:
                if item.users==0:
                    group.remove(item)
        raise
    finally:
        ctx.view_layer.objects.active=original
        for obj in selected:
            obj.select_set(True)



class MR_OT_reference_character(bpy.types.Operator):
    bl_idname='mrelay.reference_character'
    bl_label='MRelay · 参考图生成 Q 版女仆'
    bl_description='按原图归一化坐标搭建可编辑角色，参考图左上角为原点'
    bl_options={'REGISTER','UNDO'}

    image:bpy.props.StringProperty(name='正面参考图')
    bounds:bpy.props.FloatVectorProperty(name='左、上、右、下',size=4,default=(.12,.09,.88,.94),min=0,max=1)
    chin:bpy.props.FloatProperty(name='下巴高度 Y',default=.55,min=0,max=1)
    hair:bpy.props.FloatVectorProperty(name='发色采样 XY',size=2,default=(.45,.26),min=0,max=.9999)
    depth:bpy.props.FloatProperty(name='侧面厚度倍率',default=1.,min=.75,max=1.25)

    @classmethod
    def poll(cls,ctx):
        return ctx.mode=='OBJECT'

    def invoke(self,ctx,event):
        if getattr(ctx.space_data,'image',None):
            self.image=ctx.space_data.image.name
        return ctx.window_manager.invoke_props_dialog(self,width=420)

    def draw(self,ctx):
        ui=self.layout
        ui.prop_search(self,'image',bpy.data,'images')
        ui.label(text='左上为 (0, 0)，右下为 (1, 1)，选框包含头顶与鞋底')
        for key in ('bounds','chin','hair','depth'):
            ui.prop(self,key)

    def execute(self,ctx):
        try:
            report=reference_character(ctx,self.image,list(self.bounds),self.chin,
                                       {'hair':list(self.hair)},depth=self.depth)
        except (ValueError,RuntimeError,TypeError) as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}
        text=bpy.data.texts.new('Doll inspection.json')
        text.write(json.dumps(report,ensure_ascii=False,indent=2))
        self.report({'INFO'} if report['passed'] else {'WARNING'},
                    f"{report['triangles']} 个三角面 · {report['routing']['next']} · {text.name}")
        return {'FINISHED'}
