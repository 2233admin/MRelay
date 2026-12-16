# SPDX-License-Identifier: GPL-3.0-only
"""Local, non-destructive decal and painting operations. Pixel coordinates are bottom-left."""
import bpy
import math
import numpy as np
from pathlib import Path
from mathutils import Vector
from .art_math import brush, over, atlas, sliceedge


def _done(kind, **kw):
    return dict(passed=True, geometry_checked=False, issues=[], operation=dict(kind=kind, **kw))


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _size(w,h):
    _check(type(w)==type(h)==int and min(w,h)>0 and max(w,h)<=8192 and w*h<=4194304,'Invalid image size')


def _rgba(color):
    v=np.asarray(color,dtype=np.float32)
    _check(v.shape==(4,) and np.all((v>=0)&(v<=1)), 'Expected RGBA from zero to one')
    return v


def _read(name):
    image=bpy.data.images[name]
    w,h=image.size
    _size(w,h)
    _check(image.channels==4 and image.alpha_mode=='STRAIGHT' and not image.is_float,'Use a straight-alpha 8-bit RGBA image')
    pixels=np.empty((h,w,4),dtype=np.float32)
    image.pixels.foreach_get(pixels.reshape(-1))
    return pixels


def _write(name,pixels,kind,non_color=False,**kwargs):
    h,w,_=pixels.shape
    _size(w,h)
    image=bpy.data.images.new(name,w,h,alpha=True,float_buffer=False)
    try:
        if non_color:
            image.colorspace_settings.name='Non-Color'
        image.alpha_mode='STRAIGHT'
        image.pixels.foreach_set(np.ascontiguousarray(pixels,dtype=np.float32).reshape(-1))
        image.update()
        image.pack()
        image.use_fake_user=True
        image['mrelay_image']=kind
        return _done(kind,image=image.name,width=w,height=h,**kwargs)
    except Exception:
        bpy.data.images.remove(image)
        raise


def layer(ctx,width=512,height=512,color=(0,0,0,0),label='Ink layer'):
    _size(width,height)
    return _write(label,np.broadcast_to(_rgba(color),(height,width,4)),'ink_layer')


def paint(ctx,image,points,radius=4,color=(0,0,0,1),erase=False):
    rgba=_rgba(color)
    _check(0<radius<=256 and 1<=len(points)<=10000,'Stroke bounds')
    base=_read(image)
    mask=np.zeros(base.shape[:2],dtype=np.float32)
    prev=None
    samples=0
    for p in points:
        _check(len(p)==3 and all(math.isfinite(x) for x in p) and 0<=p[2]<=1,'Use (x,y,pressure) samples')
        if prev is None:
            prev=p
        count=max(1,math.ceil(math.dist(p[:2],prev[:2])/max(.5,radius*.25)))
        samples+=count
        _check(samples<=50000 and samples*(2*radius+3)**2<=100000000,'Split large strokes')
        for j in range(1,count+1):
            x,y,pressure=(a+(b-a)*j/count for a,b in zip(prev,p))
            if pressure>0:
                brush(mask,x,y,radius*pressure,pressure)
        prev=p
    if erase:
        base[...,3]*=1-mask*rgba[3]
    else:
        src=np.broadcast_to(rgba,base.shape).copy()
        src[...,3]*=mask
        base=over(base,src)
    return _write('Ink edit',base,'ink_paint',previous=image)


def compose(ctx,images,opacity=None,label='Ink composite',modes=None):
    result=_stack(images,opacity,modes,[128],0)
    return _write(label,result,'ink_compose',layers=list(images))


def _stack(images,opacity,modes,budget,depth):
    _check(isinstance(images,(list,tuple)) and 0<len(images)<=budget[0] and depth<8,
           'Use up to 128 layers in up to eight levels')
    budget[0]-=len(images)
    if opacity is None:
        opacity=[1]*len(images)
    _check(len(opacity)==len(images) and all(0<=a<=1 for a in opacity),'Opacity mismatch')
    if modes is None:
        modes=['normal']*len(images)
    _check(len(modes)==len(images) and all(mode in ('normal','multiply','screen','overlay','erase') for mode in modes),'Invalid blend modes')
    result=None
    for name,a,mode in zip(images,opacity,modes):
        if isinstance(name,dict):
            _check('images' in name and not set(name)-{'images','opacity','modes','mask'},'Bad layer group')
            src=_stack(name['images'],name.get('opacity'),name.get('modes'),budget,depth+1)
            if name.get('mask') is not None:
                mask=_read(name['mask'])
                _check(mask.shape==src.shape,'Mask dimensions differ')
                src[...,3]*=mask[...,3]
        else:
            src=_read(name)
        src[...,3]*=a
        if result is None:
            result=np.zeros_like(src)
        _check(result.shape==src.shape,'Dimension mismatch')
        if mode=='erase':
            result[...,3]*=1-src[...,3]
            continue
        if mode!='normal':
            base=result[...,:3]
            upper=src[...,:3]
            if mode=='multiply':
                blend=base*upper
            elif mode=='screen':
                blend=1-(1-base)*(1-upper)
            else:
                blend=np.where(base<=.5,2*base*upper,1-2*(1-base)*(1-upper))
            src[...,:3]=np.clip(upper+(blend-upper)*result[...,3:4],0,1)
        result=over(result,src)
    return result


def pack(ctx,images,width=1024,padding=2,label='Atlas'):
    _check(images and len(set(images))==len(images),'Choose distinct texture names')
    sizes=[tuple(bpy.data.images[n].size) for n in images]
    h,origins=atlas(sizes,width,padding)
    _size(width,h)
    canvas=np.zeros((h,width,4),dtype=np.float32)
    bounds={}
    for name,(x,y),(w,height) in zip(images,origins,sizes):
        tile=np.pad(_read(name),((padding,padding),(padding,padding),(0,0)),mode='edge')
        canvas[y-padding:y+height+padding,x-padding:x+w+padding]=tile
        bounds[name]=[x/width,y/h,(x+w)/width,(y+height)/h]
    r=_write(label,canvas,'decal_atlas',regions=bounds)
    import json
    bpy.data.images[r['operation']['image']]['mrelay_regions']=json.dumps(bounds)
    return r


def export(ctx,image,path):
    dest=Path(path)
    _check(dest.is_absolute() and dest.parent.is_dir() and dest.suffix.lower()=='.png','Choose an absolute PNG path')
    im=bpy.data.images[image]
    _check(im.get('mrelay_image'),'Only MRelay-generated images can be exported')
    # Render a temporary image, never overwrite an existing destination.
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)/'pixels.png'
        copy=im.copy()
        try:
            copy.file_format='PNG'
            copy.save(filepath=str(tmp))
            data=tmp.read_bytes()
            _check(data.startswith(b'\x89PNG'),'PNG export failed')
        finally:
            bpy.data.images.remove(copy)
        with dest.open('xb') as stream:
            stream.write(data)
    return _done('image_export',path=str(dest))


def _mesh(ctx,name):
    o=ctx.view_layer.objects[name]
    _check(o.type=='MESH' and o.mode=='OBJECT','Choose an object-mode mesh')
    return o


def _copy(ctx,obj,mat,region=None):
    _check(obj.data.uv_layers.active is not None,'Mesh requires UVs')
    copy=obj.copy()
    mesh=obj.data.copy()
    try:
        copy.data=mesh
        mesh.materials.clear()
        mesh.materials.append(mat)
        for poly in mesh.polygons:
            poly.material_index=0
        if region:
            x,y,u,v=region
            for loop in mesh.uv_layers.active.data:
                a,b=loop.uv
                _check(-1e-6<=a<=1.000001 and -1e-6<=b<=1.000001,'UV outside tile')
                loop.uv=(x+a*(u-x),y+b*(v-y))
        ctx.collection.objects.link(copy)
        copy.name='Decal '+obj.name
        ctx.view_layer.update()
        return _done('decal_material',object=copy.name,material=mat.name)
    except Exception:
        bpy.data.objects.remove(copy,do_unlink=True)
        if not mesh.users:
            bpy.data.meshes.remove(mesh)
        raise


def material(ctx,target,image,tile=None,roughness=.45,metallic=0.,height_image=None,depth=.01,parallax=False,orm_image=None,normal_image=None):
    import json
    obj=_mesh(ctx,target)
    _check(not parallax or height_image,'Parallax requires a height image')
    im=bpy.data.images[image]
    region=json.loads(im['mrelay_regions'])[tile] if tile else None
    _check(0<=roughness<=1 and 0<=metallic<=1 and 0<=depth<=1,'Invalid material controls')
    mat=bpy.data.materials.new('MRelay '+image)
    duplicates=[]
    def data_tex(name,x,y):
        src=bpy.data.images[name]
        if src.colorspace_settings.name!='Non-Color':
            src=src.copy()
            duplicates.append(src)
            src.use_fake_user=False
            src.colorspace_settings.name='Non-Color'
        t=tree.nodes.new('ShaderNodeTexImage')
        t.image=src
        t.location=(x,y)
        if tex.inputs['Vector'].is_linked:
            tree.links.new(tex.inputs['Vector'].links[0].from_socket,t.inputs['Vector'])
        return t
    try:
        mat.use_nodes=True
        tree=mat.node_tree
        shader=next(n for n in tree.nodes if n.type=='BSDF_PRINCIPLED')
        shader.inputs['Roughness'].default_value=roughness
        shader.inputs['Metallic'].default_value=metallic
        tex=tree.nodes.new('ShaderNodeTexImage')
        tex.image=im
        tex.location=(-540,180)
        tex.extension='CLIP'
        tree.links.new(tex.outputs['Color'],shader.inputs['Base Color'])
        tree.links.new(tex.outputs['Alpha'],shader.inputs['Alpha'])
        if height_image:
            height=tree.nodes.new('ShaderNodeTexImage')
            height.location=(-1000,-360)
            height.image=bpy.data.images[height_image]
            if parallax:
                region=_tile_bounds(im,tile,(height_image,normal_image,orm_image))
                height.extension='EXTEND'
                if height.image.colorspace_settings.name!='Non-Color':
                    data=height.image.copy()
                    duplicates.append(data)
                    data.use_fake_user=False
                    data.colorspace_settings.name='Non-Color'
                    height.image=data
                _parallax(tree,tex,height,depth,region)
            bump=tree.nodes.new('ShaderNodeBump')
            bump.location=(-480,-360)
            bump.inputs['Distance'].default_value=depth
            tree.links.new(height.outputs['Color'],bump.inputs['Height'])
            tree.links.new(bump.outputs['Normal'],shader.inputs['Normal'])
        if orm_image:
            orm=data_tex(orm_image,-1160,860)
            separate=tree.nodes.new('ShaderNodeSeparateColor')
            separate.mode='RGB'
            separate.location=(-820,860)
            tree.links.new(orm.outputs['Color'],separate.inputs[0])
            tree.links.new(separate.outputs[1],shader.inputs['Roughness'])
            tree.links.new(separate.outputs[2],shader.inputs['Metallic'])
            ao=tree.nodes.new('ShaderNodeMixRGB')
            ao.location=(-320,520)
            ao.blend_type='MULTIPLY'
            ao.inputs[0].default_value=1
            tree.links.new(tex.outputs['Color'],ao.inputs[1])
            tree.links.new(separate.outputs[0],ao.inputs[2])
            tree.links.new(ao.outputs[0],shader.inputs['Base Color'])
        if normal_image:
            texnormal=data_tex(normal_image,-1200,-900)
            nm=tree.nodes.new('ShaderNodeNormalMap')
            nm.location=(-830,-900)
            tree.links.new(texnormal.outputs['Color'],nm.inputs['Color'])
            tree.links.new(nm.outputs['Normal'],(bump if height_image else shader).inputs['Normal'])
        mat['mrelay_decal']=True
        return _copy(ctx,obj,mat,region)
    except Exception:
        if not mat.users:
            bpy.data.materials.remove(mat)
        for dup in duplicates:
            if not dup.users:
                bpy.data.images.remove(dup)
        raise


def match(ctx,target,reference,by_face=False,max_distance=0.,reference_faces=None):
    obj=_mesh(ctx,target)
    ref=_mesh(ctx,reference)
    _check(by_face or reference_faces is None,'Face filtering requires by_face')
    if by_face:
        from .art_extra import _face_selection
        from mathutils.bvhtree import BVHTree
        _check(0<=max_distance and math.isfinite(max_distance),'Invalid distance')
        ctx.view_layer.update()
        ref=ref.evaluated_get(ctx.evaluated_depsgraph_get())
        coords=[ref.matrix_world@v.co for v in ref.data.vertices]
        allowed=_face_selection(reference_faces,len(ref.data.polygons))
        indices=[p.index for p in ref.data.polygons if allowed is None or p.index in allowed]
        _check(indices,'No reference faces')
        tree=BVHTree.FromPolygons(coords,[tuple(ref.data.polygons[i].vertices) for i in indices])
        materials=[]
        ids=[]
        for poly in obj.data.polygons:
            _,_,idx,dist=tree.find_nearest(obj.matrix_world@poly.center)
            _check(idx is not None and (not max_distance or dist<=max_distance),'Missing reference inside distance limit')
            k=ref.data.polygons[indices[idx]].material_index
            _check(k<len(ref.material_slots) and ref.material_slots[k].material,'Reference face has no material')
            mat=ref.material_slots[k].material.original
            if mat not in materials:
                materials.append(mat)
            ids.append(materials.index(mat))
        _check(materials,'Empty target')
        result=_copy(ctx,obj,materials[0])
        copy=bpy.data.objects[result['operation']['object']]
        try:
            for mat in materials[1:]:
                copy.data.materials.append(mat)
            for face,k in zip(copy.data.polygons,ids):
                face.material_index=k
            result['operation'].update(kind='decal_match',materials=[m.name for m in materials])
            return result
        except Exception:
            mesh=copy.data
            bpy.data.objects.remove(copy,do_unlink=True)
            if not mesh.users:
                bpy.data.meshes.remove(mesh)
            raise
    _check(ref.active_material is not None,'Reference has no active material')
    return _copy(ctx,obj,ref.active_material)


def library(ctx):
    return _done('decal_library',materials=[m.name for m in bpy.data.materials if m.get('mrelay_decal')],
                 images=[im.name for im in bpy.data.images if im.get('mrelay_image')])


def panel(ctx,target,origin,normal,thickness=.005):
    obj=_mesh(ctx,target).evaluated_get(ctx.evaluated_depsgraph_get())
    norm=Vector(normal)
    _check(norm.length>1e-10 and 0<thickness<=1,'Invalid plane normal or thickness')
    n=tuple(norm.normalized())
    mesh=obj.data
    mesh.calc_loop_triangles()
    points=[tuple(obj.matrix_world@v.co) for v in mesh.vertices]
    edges=set()
    for tri in mesh.loop_triangles:
        seg=sliceedge([points[i] for i in tri.vertices],n,origin)
        if seg:
            a,b=sorted(tuple(round(x,7) for x in pt) for pt in seg)
            if a!=b:
                edges.add((a,b))
        _check(len(edges)<=10000,'Panel intersection too long')
    _check(edges,'No intersection')
    data=bpy.data.curves.new('Panel line','CURVE')
    result=None
    try:
        data.dimensions='3D'
        data.bevel_depth=thickness
        adjacency={}
        for a,b in edges:
            adjacency.setdefault(a,set()).add(b)
            adjacency.setdefault(b,set()).add(a)
        while adjacency:
            start=next((p for p,r in adjacency.items() if len(r)==1),next(iter(adjacency)))
            path=[start]
            while path[-1] in adjacency:
                a=path[-1]
                b=min(adjacency[a])
                for i,j in [(a,b),(b,a)]:
                    adjacency[i].remove(j)
                    if not adjacency[i]:
                        del adjacency[i]
                path.append(b)
                if b==start:
                    break
            spline=data.splines.new('POLY')
            if path[-1]==start:
                path.pop()
                spline.use_cyclic_u=True
            spline.points.add(len(path)-1)
            for p,co in zip(spline.points,path):
                p.co=(*co,1)
        result=bpy.data.objects.new(data.name,data)
        ctx.collection.objects.link(result)
        ctx.view_layer.update()
        return _done('panel_slice',object=result.name,segments=len(edges))
    except Exception:
        if result is not None:
            bpy.data.objects.remove(result,do_unlink=True)
        bpy.data.curves.remove(data)
        raise


TOOLS={'ink_layer':layer,'ink_paint':paint,'ink_compose':compose,'decal_atlas':pack,
       'image_export':export,'decal_material':material,'decal_match':match,
       'decal_library':library,'panel_slice':panel}


def _tile_bounds(image,tile,others):
    import json
    if tile is None:return None
    rect=json.loads(image['mrelay_regions'])[tile]
    for other in others:
        if other:
            _check(json.loads(bpy.data.images[other]['mrelay_regions'])[tile]==rect and
                   tuple(bpy.data.images[other].size)==tuple(image.size),'Mismatched atlas tile')
    w,h=image.size
    x,y,u,v=rect
    result=(x+.5/w,y+.5/h,u-.5/w,v-.5/h)
    _check(0<=result[0]<result[2]<=1 and 0<=result[1]<result[3]<=1,'Use a tile of at least two texels')
    return result


def _clamp_tile(tree,coords,bounds):
    if not bounds:return coords
    x,y,u,v=bounds
    for i,(kind,value) in enumerate((('MAXIMUM',(x,y,0)),('MINIMUM',(u,v,0)))):
        node=tree.nodes.new('ShaderNodeVectorMath')
        node.operation=kind
        node.label='Tile '+kind
        node.location=(coords.node.location.x+190,coords.node.location.y)
        tree.links.new(coords,node.inputs[0])
        node.inputs[1].default_value=value
        coords=node.outputs['Vector']
    return coords


def _parallax(tree,tex,height,depth,bounds=None):
    """Single-sample tangent-space UV displacement. Source height is centered at 0.5."""
    index=0
    def node(kind):
        nonlocal index
        n=tree.nodes.new(kind)
        n.location=(-2100+(index//4)*205,850-(index%4)*260)
        index+=1
        return n
    def operation(kind,a,b):
        n=node('ShaderNodeVectorMath')
        n.operation=kind
        tree.links.new(a,n.inputs[0])
        tree.links.new(b,n.inputs[1])
        return n.outputs['Value' if kind=='DOT_PRODUCT' else 'Vector']
    geo=node('ShaderNodeNewGeometry')
    tangent=node('ShaderNodeTangent')
    tangent.direction_type='UV_MAP'
    t=tangent.outputs[0]
    b=operation('CROSS_PRODUCT',geo.outputs['Normal'],t)
    incoming=geo.outputs['Incoming']
    xy=node('ShaderNodeCombineXYZ')
    for i,axis in enumerate([t,b]):
        tree.links.new(operation('DOT_PRODUCT',incoming,axis),xy.inputs[i])
    h=node('ShaderNodeMath')
    h.operation='MULTIPLY_ADD'
    tree.links.new(height.outputs['Color'],h.inputs[0])
    h.inputs[1].default_value=depth
    h.inputs[2].default_value=-depth/2
    displacement=node('ShaderNodeVectorMath')
    displacement.operation='SCALE'
    tree.links.new(xy.outputs[0],displacement.inputs[0])
    tree.links.new(h.outputs[0],displacement.inputs['Scale'])
    uv=node('ShaderNodeTexCoord')
    coords=operation('ADD',uv.outputs['UV'],displacement.outputs['Vector'])
    tree.links.new(_clamp_tile(tree,coords,bounds),tex.inputs['Vector'])


def camera_ink(ctx,points,camera=None,distance=1,thickness=.002,label='Camera ink'):
    """Normalized bottom-left UV coordinates and pressure, attached to an animated camera."""
    cam=ctx.view_layer.objects[camera] if camera else ctx.scene.camera
    _check(cam and cam.type=='CAMERA' and cam.data.type in ('PERSP','ORTHO'),'Select a perspective or orthographic camera')
    _check(cam.data.clip_start<distance<cam.data.clip_end and 0<thickness<=1,'Use a visible distance')
    _check(2<=len(points)<=10000,'Invalid stroke length')
    _check(all(len(p)==3 and all(0<=v<=1 for v in p) for p in points),'Use unit XY and pressure')
    frame=cam.data.view_frame(scene=ctx.scene)
    xmin,xmax=min(p.x for p in frame),max(p.x for p in frame)
    ymin,ymax=min(p.y for p in frame),max(p.y for p in frame)
    factor=distance/abs(frame[0].z) if cam.data.type=='PERSP' else 1
    data=bpy.data.curves.new(label,'CURVE')
    obj=None
    try:
        data.dimensions='3D'
        data.bevel_depth=thickness
        spline=data.splines.new('POLY')
        spline.points.add(len(points)-1)
        for p,(x,y,pressure) in zip(spline.points,points):
            p.co=((xmin+x*(xmax-xmin))*factor,(ymin+y*(ymax-ymin))*factor,-distance,1)
            p.radius=pressure
        obj=bpy.data.objects.new(label,data)
        obj.parent=cam
        import json
        obj['mr_camera_stroke']=json.dumps(dict(distance=distance,points=points))
        ctx.collection.objects.link(obj)
        ctx.view_layer.update()
        return _done('ink_camera',object=obj.name,camera=cam.name)
    except Exception:
        if obj is not None:
            bpy.data.objects.remove(obj,do_unlink=True)
        bpy.data.curves.remove(data)
        raise


def camera_reproject(ctx,target,camera=None,distance=None):
    """Rebuild a camera stroke from the original normalized positions after lens or aspect changes."""
    import json
    obj=ctx.view_layer.objects[target]
    _check(obj.type=='CURVE' and obj.mode=='OBJECT' and 'mr_camera_stroke' in obj and
           obj.data.users==1 and len(obj.data.splines)==1,'Expected a single camera stroke')
    cam=ctx.view_layer.objects[camera] if camera else obj.parent
    _check(cam and cam.type=='CAMERA' and cam.data.type in ('PERSP','ORTHO'),'Invalid camera')
    saved=json.loads(obj['mr_camera_stroke'])
    d=saved['distance'] if distance is None else distance
    _check(cam.data.clip_start<d<cam.data.clip_end,'Depth outside clip range')
    pts=obj.data.splines[0].points
    _check(len(pts)==len(saved['points']),'Stroke was edited')
    frame=cam.data.view_frame(scene=ctx.scene)
    x,u=min(p.x for p in frame),max(p.x for p in frame)
    y,v=min(p.y for p in frame),max(p.y for p in frame)
    scale=d/abs(frame[0].z) if cam.data.type=='PERSP' else 1.
    obj.parent=cam
    for point,(s,t,r) in zip(pts,saved['points']):
        point.co=((x+s*(u-x))*scale,(y+t*(v-y))*scale,-d,1)
        point.radius=r
    saved['distance']=d
    obj['mr_camera_stroke']=json.dumps(saved)
    ctx.view_layer.update()
    return _done('ink_reproject',object=obj.name,camera=cam.name,points=len(pts))


TOOLS['ink_reproject']=camera_reproject
TOOLS['ink_camera']=camera_ink


# Transient, user-triggered viewport strokes. No persistent event hooks.
_active=set()


def _capture_point(ctx,xyz,distance):
    from bpy_extras.view3d_utils import region_2d_to_location_3d
    xy=xyz[:2]
    point=region_2d_to_location_3d(ctx.region,ctx.region_data or ctx.space_data.region_3d,xy,distance)
    return (*point,xyz[2])


def _finish_stroke(ctx,coords,width):
    _check(len(coords)>=2,'Drag across the viewport to draw a stroke')
    data=bpy.data.curves.new('Viewport ink','CURVE')
    obj=None
    try:
        data.dimensions='3D'
        data.bevel_depth=width
        spline=data.splines.new('POLY')
        spline.points.add(len(coords)-1)
        for p,(x,y,z,pressure) in zip(spline.points,coords):
            p.co=(x,y,z,1)
            p.radius=max(.01,pressure)
        obj=bpy.data.objects.new(data.name,data)
        obj['mrelay_ink']=True
        ctx.collection.objects.link(obj)
        ctx.view_layer.update()
        return obj
    except Exception:
        if obj is not None:
            bpy.data.objects.remove(obj,do_unlink=True)
        bpy.data.curves.remove(data)
        raise


def _pressure_strip(xy,points):
    vertices=[]
    for i,((x,y),point) in enumerate(zip(xy,points)):
        a,b=xy[max(i-1,0)],xy[min(i+1,len(xy)-1)]
        length=math.dist(a,b)
        if not length:
            a,b=xy[i-1],xy[i]
            length=max(1,math.dist(a,b))
        scale=(.5+4*max(0,min(1,point[3])))/length
        dx,dy=(a[1]-b[1])*scale,(b[0]-a[0])*scale
        vertices.extend(((x+dx,y+dy,0),(x-dx,y-dy,0)))
    return vertices


class MR_OT_ink_capture(bpy.types.Operator):
    bl_idname='mrelay.ink_capture'
    bl_label='MRelay · 压感笔画采集'
    bl_description='在视图中拖动，松开生成穿过 3D 光标深度平面的曲线，Esc 取消'
    bl_options={'UNDO','BLOCKING'}
    width:bpy.props.FloatProperty(name='笔触半径',default=.01,min=.00001,max=10)

    @classmethod
    def poll(cls,ctx):
        return (not bpy.app.background and ctx.area and ctx.area.type=='VIEW_3D'
                and ctx.region and ctx.region.type=='WINDOW' and ctx.mode=='OBJECT' and not _active)

    def _draw(self):
        if not self._running or len(self._xy)<2 or bpy.context.region!=self._region:
            return
        import gpu
        from gpu_extras.batch import batch_for_shader
        shader=gpu.shader.from_builtin('UNIFORM_COLOR')
        batch=batch_for_shader(shader,'TRI_STRIP',{'pos':_pressure_strip(self._xy,self._points)})
        shader.bind()
        shader.uniform_float('color',(.1,.75,1,1))
        batch.draw(shader)

    def invoke(self,ctx,event):
        self._points=[]
        self._xy=[]
        self._down=False
        self._region=ctx.region
        self._area=ctx.area
        self._window=ctx.window
        self._plane=ctx.scene.cursor.location.copy()
        self._running=True
        self._handler=bpy.types.SpaceView3D.draw_handler_add(self._draw,(),'WINDOW','POST_PIXEL')
        _active.add(self)
        try:
            ctx.window_manager.modal_handler_add(self)
            ctx.window.cursor_modal_set('PAINT_BRUSH')
            ctx.area.header_text_set('MRelay · 拖动绘制，松开提交，Esc 取消')
            return {'RUNNING_MODAL'}
        except Exception:
            self._close()
            raise

    def _close(self):
        if not self._running:
            return
        self._running=False
        _active.discard(self)
        bpy.types.SpaceView3D.draw_handler_remove(self._handler,'WINDOW')
        try:
            self._window.cursor_modal_restore()
            self._area.header_text_set(None)
            self._area.tag_redraw()
        except ReferenceError:
            pass

    def cancel(self,ctx):
        self._close()

    def modal(self,ctx,event):
        try:
            if (not self._running or event.type in {'ESC','RIGHTMOUSE','WINDOW_DEACTIVATE'}
                or ctx.region!=self._region or ctx.mode!='OBJECT'):
                self._close()
                return {'CANCELLED'}
            if event.type=='LEFTMOUSE' and event.value=='PRESS':
                self._down=True
            if self._down and event.type in {'LEFTMOUSE','MOUSEMOVE','INBETWEEN_MOUSEMOVE'}:
                xy=(event.mouse_region_x,event.mouse_region_y)
                if len(self._xy)<10000 and (not self._xy or math.dist(self._xy[-1],xy)>=1):
                    pressure=event.pressure if getattr(event,'is_tablet',False) else 1
                    self._points.append(_capture_point(ctx,(*xy,pressure),self._plane))
                    self._xy.append(xy)
                    self._area.tag_redraw()
                if event.type=='LEFTMOUSE' and event.value=='RELEASE':
                    self._close()
                    _finish_stroke(ctx,self._points,self.width)
                    return {'FINISHED'}
            return {'RUNNING_MODAL'}
        except Exception as exc:
            self._close()
            self.report({'WARNING'},str(exc))
            return {'CANCELLED'}


def register():
    picker_ops.register()
    from .trim_ops import MR_OT_trim_cut
    bpy.utils.register_class(MR_OT_trim_cut)
    bpy.utils.register_class(MR_OT_ink_capture)


def unregister():
    picker_ops.unregister()
    for op in list(_active):
        op._close()
    from .trim_ops import MR_OT_trim_cut,_active_cut
    for op in list(_active_cut):op.finish()
    bpy.utils.unregister_class(MR_OT_trim_cut)
    bpy.utils.unregister_class(MR_OT_ink_capture)


def bake(ctx,target,reference,image,width=512,height=512,label='Decal bake'):
    """Rasterize a matching mesh's image through its UVs into the target UV layout.
    Uses one sample at each destination texel center. Last triangle wins in UV overlaps.
    """
    _size(width,height)
    source=_read(image)
    out=np.zeros((height,width,4),dtype=np.float32)
    dst=_mesh(ctx,target).data
    src=_mesh(ctx,reference).data
    _check(len(dst.loops)==len(src.loops) and len(dst.polygons)==len(src.polygons) and
           all(tuple(a.vertices)==tuple(b.vertices) for a,b in zip(src.polygons,dst.polygons)),
           'Baking requires matching face order')
    _check(dst.uv_layers.active and src.uv_layers.active,'Both meshes need UV maps')
    uv=dst.uv_layers.active.data
    src_uv=src.uv_layers.active.data
    dst.calc_loop_triangles()
    work=0
    hits=0
    for tri in dst.loop_triangles:
        xyz=np.asarray([tuple(uv[k].uv) for k in tri.loops])*(width,height)
        texture=np.asarray([tuple(src_uv[k].uv) for k in tri.loops])
        _check(np.isfinite(xyz).all() and np.isfinite(texture).all(),'Invalid UV data')
        a,b,c=xyz
        ab=b-a
        ac=c-a
        det=ab[0]*ac[1]-ab[1]*ac[0]
        if abs(det)<1e-12:
            continue
        x0,y0=np.floor(np.clip(xyz.min(axis=0),0,(width,height))).astype(int)
        x1,y1=np.ceil(np.clip(xyz.max(axis=0),0,(width,height))).astype(int)
        if x1<=x0 or y1<=y0:
            continue
        work+=(x1-x0)*(y1-y0)
        _check(work<80000000,'Excessive UV overlap')
        for row in range(y0,y1,64):
            yy,xx=np.mgrid[row:min(row+64,y1),x0:x1]
            x=xx+.5-a[0]
            y=yy+.5-a[1]
            u=(x*ac[1]-y*ac[0])/det
            v=(y*ab[0]-x*ab[1])/det
            inside=(u>=-1e-7)&(v>=-1e-7)&(u+v<=1.0000001)
            if not inside.any():
                continue
            p,q,r=texture
            st=p+u[inside,None]*(q-p)+v[inside,None]*(r-p)
            cols=np.clip(st[:,0]*source.shape[1],0,source.shape[1]-1).astype(int)
            rows=np.clip(st[:,1]*source.shape[0],0,source.shape[0]-1).astype(int)
            out[yy[inside],xx[inside]]=source[rows,cols]
            hits+=len(cols)
    _check(hits,'No UV pixels were covered')
    return _write(label,out,'decal_bake',samples=hits)


def bundle(ctx,images,path):
    """Self-contained atlas export with regions and alpha-aware image files."""
    import json,zipfile,tempfile
    dest=Path(path)
    _check(dest.is_absolute() and dest.parent.is_dir() and dest.suffix.lower()=='.zip','Choose an absolute ZIP path')
    _check(0<len(images)<=128 and len(set(images))==len(images),'Choose individual unique images')
    metadata=dict(origin='bottom-left',alpha='straight',textures=[])
    with tempfile.TemporaryDirectory() as td:
        archive=Path(td)/'textures.zip'
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for i,key in enumerate(images):
                im=bpy.data.images[key]
                file='image_%03d.png'%i
                p=Path(td)/file
                export(ctx,key,p)
                z.write(p,file)
                metadata['textures'].append(dict(name=key,path=file,size=list(im.size),
                    regions=json.loads(im.get('mrelay_regions','{}'))))
            z.writestr('manifest.json',json.dumps(metadata,indent=2,ensure_ascii=False))
        import shutil
        with archive.open('rb') as src, dest.open('xb') as dst:
            shutil.copyfileobj(src,dst)
    return _done('decal_bundle',path=str(dest),textures=len(images))


TOOLS.update(decal_bake=bake,decal_bundle=bundle)

from . import picker_ops
TOOLS.update(picker_ops.TOOLS)
