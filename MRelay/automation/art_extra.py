# SPDX-License-Identifier: GPL-3.0-only
"""Texture-set discovery and nearest-surface RGBA transfer across independent UV layouts."""
from pathlib import Path
import math
import re
import struct

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .art_ops import _size, _read, _write, _mesh, _done, _check


def _png_info(p):
    with p.open('rb') as f:
        header=f.read(26)
    _check(len(header)==26 and header[:8]==bytes.fromhex('89504e470d0a1a0a') and
           header[12:16]==b'IHDR' and header[24]==8,'Expected an 8-bit PNG')
    width,height=struct.unpack('>II',header[16:24])
    _size(width,height)
    return width,height


def _folder(path):
    folder=Path(path)
    _check(folder.is_absolute() and folder.is_dir(),'Choose an absolute PNG folder')
    return folder.resolve(strict=True)


def browse(ctx,folder):
    """Read only filenames and PNG headers in one directory. No recursive traversal."""
    root=_folder(folder)
    entries=[]
    skipped=[]
    for p in root.iterdir():
        if p.suffix.lower()!='.png' or p.is_symlink() or not p.is_file():
            continue
        _check(len(entries)+len(skipped)<4096,'Too many PNGs, select a smaller directory')
        try:
            w,h=_png_info(p)
        except (OSError,ValueError):
            skipped.append(p.name)
            continue
        match=re.fullmatch(r'(.+?)[_. -](albedo|basecolor|diffuse|normal|height|roughness|metallic|opacity|ao|orm|mask)',p.stem,re.I)
        group,kind=match.groups() if match else (p.stem,'unknown')
        entries.append(dict(file=p.name,width=w,height=h,group=group,channel=kind.lower()))
    return _done('decal_browse',files=sorted(entries,key=lambda r:r['file'].casefold()),skipped=sorted(skipped))


def load(ctx,folder,files):
    """Import selected PNG names as packed image copies. Preserve existing datablocks."""
    root=_folder(folder)
    _check(0<len(files)<=32 and len(set(files))==len(files),'Supply 1 to 32 distinct PNG names')
    plans=[]
    total=0
    for name in files:
        p=root/name
        _check(name==Path(name).name and ':' not in name and p.suffix.lower()=='.png' and
               p.is_file() and not p.is_symlink() and p.resolve().parent==root,'Only direct PNG filenames are allowed')
        w,h=_png_info(p)
        total+=w*h
        _check(total<=16777216,'Load fewer textures in one batch')
        plans.append((name,p,w,h))
    loaded={}
    try:
        for name,p,w,h in plans:
            source=bpy.data.images.load(str(p),check_existing=False)
            try:
                _check(tuple(source.size)==(w,h) and source.channels==4 and not source.is_float,'Cannot decode RGBA')
                source.alpha_mode='STRAIGHT'
                pixels=np.empty((h,w,4),dtype=np.float32)
                source.pixels.foreach_get(pixels.reshape(-1))
            finally:
                bpy.data.images.remove(source)
            loaded[name]=_write(p.stem,pixels,'decal_load')['operation']['image']
    except Exception:
        for key in loaded.values():
            bpy.data.images.remove(bpy.data.images[key])
        raise
    return _done('decal_load',images=loaded)


def _face_selection(faces,count):
    if faces is None:
        return None
    _check(isinstance(faces,(list,tuple)) and faces and
           all(type(i) is int and 0<=i<count for i in faces) and len(set(faces))==len(faces),
           'Expected unique evaluated polygon indices')
    return set(faces)


def _geometry(ctx,name,with_frames=False,selected=None):
    obj=_mesh(ctx,name).evaluated_get(ctx.evaluated_depsgraph_get())
    mesh=obj.data
    mesh.calc_loop_triangles()
    _check(mesh.uv_layers.active and mesh.loop_triangles,'A UV-mapped mesh is required')
    positions=[obj.matrix_world@p.co for p in mesh.vertices]
    faces=[tuple(t.vertices) for t in mesh.loop_triangles]
    uvs=mesh.uv_layers.active.data
    uv=np.asarray([[tuple(uvs[i].uv) for i in t.loops] for t in mesh.loop_triangles])
    _check(np.isfinite(uv).all(),'Non-finite texture coordinates')
    poly_count=len(mesh.polygons)
    poly_indices=[t.polygon_index for t in mesh.loop_triangles] if selected is not None else None
    frames=None
    if with_frames:
        # Temporary copy avoids mutating the evaluated mesh in the dependency graph.
        mesh=obj.to_mesh()
        try:
            mesh.calc_loop_triangles()
            mesh.calc_tangents(uvmap=mesh.uv_layers.active.name)
            axis=obj.matrix_world.to_3x3()
            determinant=axis.determinant()
            _check(abs(determinant)>1e-12,'Singular object transform')
            inverse=axis.inverted().transposed()
            sign=-1 if determinant<0 else 1
            per_loop=[(*((inverse@loop.normal).normalized()),*((axis@loop.tangent).normalized()),
                       sign*loop.bitangent_sign) for loop in mesh.loops]
            frames=np.asarray([[per_loop[k] for k in tri.loops] for tri in mesh.loop_triangles])
        finally:
            obj.to_mesh_clear()
    allowed=_face_selection(selected,poly_count) if selected is not None else None
    if allowed is not None:
        indices=[i for i,k in enumerate(poly_indices) if k in allowed]
        _check(indices,'No source triangles in selection')
        faces=[faces[i] for i in indices]
        uv=uv[indices]
        if frames is not None:
            frames=frames[indices]
    return positions,faces,uv,frames


def _basis(interpolated):
    def normalize(arr):
        lengths=np.linalg.norm(arr,axis=1,keepdims=True)
        _check(np.isfinite(lengths).all() and lengths.min()>1e-10,'Singular tangent basis or invalid normal')
        return arr/lengths
    normal=normalize(interpolated[:,:3])
    tangent=interpolated[:,3:6]
    tangent=normalize(tangent-(tangent*normal).sum(axis=1,keepdims=True)*normal)
    side=np.sign(interpolated[:,6:7])
    _check(np.all(side!=0),'Ambiguous tangent handedness')
    return np.stack((tangent,np.cross(normal,tangent)*side,normal),axis=2)


def _reorient(rgb,source,dest,flip):
    sign=np.array([1,-1 if flip else 1,1])
    world=np.einsum('nij,nj->ni',_basis(source),(2*rgb-1)*sign)
    local=np.einsum('nji,nj->ni',_basis(dest),world)*sign
    length=np.linalg.norm(local,axis=1,keepdims=True)
    _check(length.min()>.008,'Near-zero normal cannot be projected')
    return np.clip(.5+.5*local/length,0,1)


def _weights(hit,a,b,c):
    v0,v1,v2=b-a,c-a,hit-a
    d00,d01,d11=v0.dot(v0),v0.dot(v1),v1.dot(v1)
    d20,d21=v2.dot(v0),v2.dot(v1)
    denom=d00*d11-d01*d01
    if denom<=1e-12*d00*d11:
        raise ValueError('Degenerate reference triangle')
    v=(d11*d20-d01*d21)/denom
    w=(d00*d21-d01*d20)/denom
    u=1-v-w
    return np.array([u,v,w])


def _samples(positions,faces,uv,frames,width,height,cage=None):
    work=0
    for index,(ids,triangle) in enumerate(zip(faces,uv)):
        pts=triangle*(width,height)
        p,q,r=[np.asarray(positions[i]) for i in ids]
        a,b,c=pts
        u,v=b-a,c-a
        denom=u[0]*v[1]-u[1]*v[0]
        if abs(denom)<1e-12:
            continue
        x0,y0=np.floor(np.clip(pts.min(axis=0),0,(width,height))).astype(int)
        x1,y1=np.ceil(np.clip(pts.max(axis=0),0,(width,height))).astype(int)
        if x1<=x0 or y1<=y0:
            continue
        work+=(x1-x0)*(y1-y0)
        _check(work<=80000000,'Excessive UV overlap')
        for row in range(y0,y1,32):
            ys,xs=np.mgrid[row:min(row+32,y1),x0:x1]
            x=xs+.5-a[0]
            y=ys+.5-a[1]
            s=(x*v[1]-y*v[0])/denom
            t=(y*u[0]-x*u[1])/denom
            inside=(s>=-1e-8)&(t>=-1e-8)&(s+t<=1.00000001)
            if not inside.any():
                continue
            world=p+s[inside,None]*(q-p)+t[inside,None]*(r-p)
            frame=None
            rays=None
            if frames is not None or cage is not None:
                weights=np.stack(((1-s-t)[inside],s[inside],t[inside]),axis=1)
                if frames is not None:
                    frame=weights@frames[index]
                if cage is not None:
                    origins=weights@cage[list(ids)]
                    vectors=world-origins
                    lengths=np.linalg.norm(vectors,axis=1)
                    _check(np.isfinite(lengths).all() and lengths.min()>1e-10,'Cage coincides with target')
                    rays=origins,vectors/lengths[:,None],lengths
            yield ys[inside],xs[inside],world,frame,rays


def transfer(ctx,target,reference,channels,width=256,height=256,limit=0,label='Surface transfer',normal_channels=None,directx=False,mask=None,mask_channel=0,dilation=0,projection='NEAREST',cage=None,source_faces=None):
    """Bake named RGBA textures through closest surface points. UV edges clamp.
    Tangent-space maps named normal or supplied via normal_channels use per-corner Blender tangents.
    """
    _size(width,height)
    _check(isinstance(channels,dict) and 0<len(channels)<=8 and
           all(isinstance(k,str) and k.strip() for k in channels),'Supply channel names and Blender image names')
    _check(len(channels)*width*height<=8388608 and 0<=limit and math.isfinite(limit),'Invalid bake size or distance')
    _check(sum(math.prod(bpy.data.images[n].size) for n in channels.values())<=16777216,'Source image budget exceeded')
    ctx.view_layer.update()
    normal_keys={k for k in channels if k.lower() in ('normal','normal_map','normalgl','normaldx')} if normal_channels is None else set(normal_channels)
    _check(normal_keys.issubset(channels),'Unknown normal-map channel')
    source,triangles,srcuv,srcframes=_geometry(ctx,reference,bool(normal_keys),source_faces)
    tree=BVHTree.FromPolygons(source,triangles,all_triangles=True)
    _check(type(mask_channel)==int and 0<=mask_channel<=3,'Mask channel is RGBA index 0–3')
    _check(type(dilation)==int and 0<=dilation<=32,'Dilation must be 0–32 pixels')
    mask_pixels=_read(mask) if mask else None
    arrays={k:_read(n) for k,n in channels.items()}
    output={k:np.zeros((height,width,4),dtype=np.float32) for k in channels}
    nearest=np.full((height,width),float('inf'))
    _check(projection in ('NEAREST','OUTWARD','INWARD','BOTH'),'Invalid projection direction')
    cage_points=None
    if cage is not None:
        _check(projection=='NEAREST','Cage defines its own projection direction')
        deps=ctx.evaluated_depsgraph_get()
        shell=_mesh(ctx,cage).evaluated_get(deps)
        base=_mesh(ctx,target).evaluated_get(deps)
        _check(len(shell.data.vertices)==len(base.data.vertices) and
               len(shell.data.polygons)==len(base.data.polygons) and
               all(tuple(a.vertices)==tuple(b.vertices) for a,b in zip(shell.data.polygons,base.data.polygons)),
               'Cage must match evaluated target topology')
        cage_points=np.asarray([tuple(shell.matrix_world@v.co) for v in shell.data.vertices])
        projection='CAGE'
    dest=_geometry(ctx,target,bool(normal_keys) or projection not in ('NEAREST','CAGE'))
    for yy,xx,points,destframes,rays in _samples(*dest,width,height,cage_points):
        matches=[]
        for j,(y,x,world) in enumerate(zip(yy,xx,points)):
            if rays is not None:
                origins,directions,lengths=rays
                hit,_,i,distance=tree.ray_cast(Vector(origins[j]),Vector(directions[j]),float(lengths[j])+1e-6)
            elif projection=='NEAREST':
                hit,_,i,distance=tree.find_nearest(Vector(world))
            else:
                n=Vector(destframes[j,:3]).normalized()
                signs=(1,-1) if projection=='BOTH' else (1,) if projection=='OUTWARD' else (-1,)
                hits=[tree.ray_cast(Vector(world),n*sign,limit or 1e30) for sign in signs]
                hits=[h for h in hits if h[2] is not None]
                if not hits:
                    continue
                hit,_,i,distance=min(hits,key=lambda h:h[3])
            if i is None or (limit and distance>limit) or distance>=nearest[y,x]:
                continue
            weights=_weights(hit,*(source[k] for k in triangles[i]))
            uv=weights@srcuv[i]
            opacity=1.
            if mask_pixels is not None:
                h,w=mask_pixels.shape[:2]
                opacity=mask_pixels[min(h-1,max(0,int(uv[1]*h))),min(w-1,max(0,int(uv[0]*w))),mask_channel]
                if opacity<=0:
                    continue
            if normal_keys:
                matches.append((j,weights@srcframes[i]))
            nearest[y,x]=distance
            for key,src in arrays.items():
                h,w=src.shape[:2]
                col=min(w-1,max(0,int(uv[0]*w)))
                row=min(h-1,max(0,int(uv[1]*h)))
                output[key][y,x]=src[row,col]
                output[key][y,x,3]*=opacity
        if matches:
            idx,frame=zip(*matches)
            j=np.asarray(idx)
            for key in normal_keys:
                out=output[key]
                out[yy[j],xx[j],:3]=_reorient(out[yy[j],xx[j],:3],np.asarray(frame),destframes[j],directx or key.lower()=='normaldx')
    covered=np.isfinite(nearest)
    _check(covered.any(),'No surface within bake distance')
    images={}
    try:
        for key,rgba in output.items():
            _grow(covered,[rgba],dilation)
            images[key]=_write(label+' '+key,rgba,'decal_transfer',non_color=key in normal_keys or bpy.data.images[channels[key]].colorspace_settings.name=='Non-Color')['operation']['image']
    except Exception:
        for name in images.values():
            bpy.data.images.remove(bpy.data.images[name])
        raise
    return _done('decal_transfer',images=images,projection=projection,reoriented=sorted(normal_keys),pixels=int(covered.sum()),max_distance=float(nearest[covered].max()))


TOOLS={'decal_transfer':transfer,'decal_browse':browse,'decal_load':load}


def _grow(valid,images,steps):
    """Four-neighbor RGB bleed with deterministic ties, preserving original alpha."""
    if not steps:
        return
    covered=valid.copy()
    for _ in range(steps):
        if covered.all():
            break
        previous=covered.copy()
        for from_,to in ((np.s_[:-1,:],np.s_[1:,:]),(np.s_[1:,:],np.s_[:-1,:]),
                         (np.s_[:,:-1],np.s_[:,1:]),(np.s_[:,1:],np.s_[:,:-1])):
            fill=previous[from_]&~covered[to]
            if fill.any():
                for rgba in images:
                    rgba[to][fill,:3]=rgba[from_][fill,:3]
                covered[to][fill]=True
        if np.array_equal(covered,previous):
            break


def channel_atlas(ctx,tiles,width=1024,padding=4,dilation=2,mask_key=None,label='Decal maps'):
    """tiles maps each tile id to a complete channel -> Blender image set."""
    from .art_math import atlas
    import json
    _check(type(tiles)==dict and 0<len(tiles)<=256,'Choose 1–256 named tiles')
    _check(type(dilation)==int and 0<=dilation<=32,'Dilation must be 0–32 pixels')
    _check(type(width)==int and type(padding)==int and 0<=padding<=128,'Invalid packing bounds')
    keys=None
    sizes=[]
    for name,maps in tiles.items():
        _check(isinstance(name,str) and name.strip() and isinstance(maps,dict) and 1<=len(maps)<=8,'Invalid tile')
        if keys is None:
            keys=list(maps)
        _check(all(isinstance(k,str) and k.strip() for k in keys) and set(keys)==set(maps),'All tiles need the same channels')
        size={tuple(bpy.data.images[image].size) for image in maps.values()}
        _check(len(size)==1,'Maps within each tile must have the same dimensions')
        sizes.append(size.pop())
    _check(mask_key is None or mask_key in keys,'Unknown mask map')
    height,origins=atlas(sizes,width,padding)
    _size(width,height)
    _check(width*height*len(keys)<=8388608,'Atlas set exceeds working buffer budget')
    outputs={k:np.zeros((height,width,4),np.float32) for k in keys}
    regions={}
    clamps={}
    for (name,maps),(w,h),(x,y) in zip(tiles.items(),sizes,origins):
        arrays={k:_read(image) for k,image in maps.items()}
        first=next((k for k in keys if k.lower() in ('basecolor','albedo','color')),keys[0])
        valid=arrays[mask_key][...,0]>0 if mask_key else arrays[first][...,3]>0
        _grow(valid,list(arrays.values()),dilation)
        for k,img in arrays.items():
            outputs[k][y-padding:y+h+padding,x-padding:x+w+padding]=np.pad(img,((padding,padding),(padding,padding),(0,0)),mode='edge')
        regions[name]=[x/width,y/height,(x+w)/width,(y+h)/height]
        clamps[name]=[(x+.5)/width,(y+.5)/height,(x+w-.5)/width,(y+h-.5)/height]
    images={}
    try:
        for k,rgba in outputs.items():
            data=k.lower() not in ('albedo','base','base_color','basecolor','color','diffuse','emission')
            image=_write(label+' '+k,rgba,'decal_channel_atlas',non_color=data)['operation']['image']
            images[k]=image
            datablock=bpy.data.images[image]
            datablock['mrelay_regions']=json.dumps(regions,ensure_ascii=False)
            datablock['mrelay_texel_clamp']=json.dumps(clamps,ensure_ascii=False)
            datablock['mrelay_channel']=k
    except Exception:
        for image in images.values():
            bpy.data.images.remove(bpy.data.images[image])
        raise
    return _done('decal_channel_atlas',images=images,width=width,height=height,regions=regions,texel_clamp=clamps)


def _trace(heights):
    """Scalar reference for the unrolled GPU material below."""
    steps=len(heights)-1
    _check(steps>=1 and all(0<=h<=1 for h in heights),'Invalid ray samples')
    if heights[0]>=1:
        return 0.
    prev=heights[0]-1
    for i in range(1,steps+1):
        cur=heights[i]+i/steps-1
        if cur>=0:
            return (i-1-prev/(cur-prev))/steps
        prev=cur
    return 1.


def parallax_material(ctx,target,image,height_image,depth=.035,layers=12,roughness=.45,
                      metallic=0.,normal_image=None,flip_bitangent=False,tile=None,edge_fade=0.):
    """Unroll tangent-space parallax occlusion into a native, editable material."""
    from .art_ops import _copy,_clamp_tile,_tile_bounds
    obj=_mesh(ctx,target)
    _check(type(layers)==int and 2<=layers<=48 and 0<depth<=.5,'Use 2–48 layers and UV depth up to 0.5')
    _check(0<=roughness<=1 and 0<=metallic<=1,'Invalid surface values')
    _check(obj.data.uv_layers.active is not None,'Active UV layer required')
    color=bpy.data.images[image]
    _check(0<=edge_fade<=.5,'Use edge fade between 0 and 0.5')
    bounds=_tile_bounds(color,tile,(height_image,normal_image))
    height=bpy.data.images[height_image]
    normal=bpy.data.images[normal_image] if normal_image else None
    mat=bpy.data.materials.new('MRelay POM')
    mat.use_nodes=True
    tree=mat.node_tree
    copies=[]

    def data_map(src):
        if src.colorspace_settings.name=='Non-Color':
            return src
        copy=src.copy()
        copies.append(copy)
        copy.use_fake_user=False
        copy.colorspace_settings.name='Non-Color'
        return copy

    def node(kind):
        nonlocal seq
        n=tree.nodes.new('ShaderNode'+kind)
        n.location=(-1750+195*(seq%8),row-335*(seq//8))
        seq+=1
        return n

    def wire(value,socket):
        if isinstance(value,(int,float)):
            socket.default_value=value
        else:
            tree.links.new(value,socket)

    def scalar(kind,a,b):
        n=node('Math')
        n.operation=kind
        wire(a,n.inputs[0])
        wire(b,n.inputs[1])
        return n.outputs[0]

    def vector(kind,a,b):
        n=node('VectorMath')
        n.operation=kind
        wire(a,n.inputs[0])
        wire(b,n.inputs['Scale'] if kind=='SCALE' else n.inputs[1])
        return n.outputs['Value' if kind=='DOT_PRODUCT' else 'Vector']

    def sample(img,uv,title):
        tex=node('TexImage')
        tex.hide=True
        tex.label=title
        tex.image=img
        tex.extension='EXTEND'
        wire(_clamp_tile(tree,uv,bounds),tex.inputs['Vector'])
        return tex

    try:
        height=data_map(height)
        row,seq=880,0
        geom=node('NewGeometry')
        texcoord=node('UVMap')
        texcoord.uv_map=obj.data.uv_layers.active.name
        uv=texcoord.outputs[0]
        view=geom.outputs['Incoming']
        n=geom.outputs['Normal']
        tangent=node('Tangent')
        tangent.direction_type='UV_MAP'
        tangent.uv_map=texcoord.uv_map
        t=tangent.outputs[0]
        b=vector('CROSS_PRODUCT',n,t)
        xy=node('CombineXYZ')
        wire(vector('DOT_PRODUCT',view,t),xy.inputs[0])
        sy=vector('DOT_PRODUCT',view,b)
        wire(scalar('MULTIPLY',sy,-1) if flip_bitangent else sy,xy.inputs[1])
        denom=scalar('MAXIMUM',vector('DOT_PRODUCT',view,n),.1)
        if bounds:
            x,y,u,v=bounds
            size=node('CombineXYZ')
            size.inputs[0].default_value=u-x
            size.inputs[1].default_value=v-y
            step=vector('MULTIPLY',xy.outputs[0],size.outputs[0])
        else:
            step=xy.outputs[0]
        delta=vector('SCALE',step,scalar('DIVIDE',-depth,denom))
        # Signed depth residual. The first non-negative sample brackets the hit.
        residuals=[]
        for i in range(layers+1):
            row,seq=-225-i*960,0
            p=vector('ADD',uv,vector('SCALE',delta,i/layers))
            texture=sample(height,p,'Height %d/%d'%(i,layers))
            red=node('SeparateXYZ')
            wire(texture.outputs['Color'],red.inputs[0])
            residuals.append(scalar('ADD',red.outputs[0],i/layers-1))
        # Fold from back to front. Earlier intersections replace later ones.
        hit=1.
        for i in range(layers,0,-1):
            row,seq=-225-i*960,4
            prev,cur=residuals[i-1],residuals[i]
            gap=scalar('MAXIMUM',scalar('SUBTRACT',cur,prev),1e-7)
            frac=scalar('DIVIDE',scalar('MULTIPLY',prev,-1),gap)
            frac.node.use_clamp=True
            candidate=scalar('DIVIDE',scalar('ADD',i-1,frac),layers)
            before=scalar('LESS_THAN',cur,0)
            hit=scalar('ADD',candidate,scalar('MULTIPLY',before,scalar('SUBTRACT',hit,candidate)))
        row,seq=-225,4
        hit=scalar('MULTIPLY',hit,scalar('LESS_THAN',residuals[0],0))
        coord=vector('ADD',uv,vector('SCALE',delta,hit))
        coord.node.label='First intersection UV'
        tex=sample(color,coord,'Decal albedo')
        tex.extension='CLIP'
        shader=next(n for n in tree.nodes if n.type=='BSDF_PRINCIPLED')
        wire(tex.outputs['Color'],shader.inputs['Base Color'])
        alpha=tex.outputs['Alpha']
        if bounds or edge_fade:
            separate=node('SeparateXYZ')
            wire(coord,separate.inputs[0])
            left,bottom,right,top=bounds or (0,0,1,1)
            for axis,lo,hi in ((0,left,right),(1,bottom,top)):
                val=separate.outputs[axis]
                margin=scalar('MINIMUM',scalar('SUBTRACT',val,lo),scalar('SUBTRACT',hi,val))
                if edge_fade:
                    weight=scalar('DIVIDE',margin,edge_fade*(hi-lo))
                    weight.node.use_clamp=True
                else:
                    weight=scalar('GREATER_THAN',margin,-1e-7)
                alpha=scalar('MULTIPLY',alpha,weight)
            alpha.node.label='Tile edge opacity'
        wire(alpha,shader.inputs['Alpha'])
        wire(roughness,shader.inputs['Roughness'])
        wire(metallic,shader.inputs['Metallic'])
        if normal:
            normal_node=node('NormalMap')
            normal_node.uv_map=texcoord.uv_map
            wire(sample(data_map(normal),coord,'Decal normals').outputs['Color'],normal_node.inputs['Color'])
            wire(normal_node.outputs['Normal'],shader.inputs['Normal'])
        mat['mrelay_decal']=True
        mat['mrelay_pom_layers']=layers
        r=_copy(ctx,obj,mat,bounds)
        r['operation'].update(tile=tile,edge_fade=edge_fade,kind='decal_parallax',layers=layers,height_samples=layers+1,depth=depth)
        return r
    except Exception:
        if not mat.users:
            bpy.data.materials.remove(mat)
        for img in copies:
            if not img.users:
                bpy.data.images.remove(img)
        raise


TOOLS.update(decal_channel_atlas=channel_atlas,decal_parallax=parallax_material)

def visible_surface(triangles,width,height):
    """Resolve only projector-local front fragments, including partially hidden faces."""
    from mathutils.geometry import delaunay_2d_cdt
    if len(triangles)<2:
        return triangles
    keys={}
    faces=[]
    planes=[]
    for tri in triangles:
        a,b,c=[Vector(v[:3]) for v in tri]
        n=(b-a).cross(c-a)
        if n.z<=1e-12:
            continue
        faces.append(tuple(keys.setdefault(tuple(p[3:]),len(keys)) for p in tri))
        planes.append((-width*n.x/n.z,-height*n.y/n.z,
                       (n.dot(a)+.5*(width*n.x+height*n.y))/n.z))
    if not faces:
        return []
    verts,_,parts,_,_,origins=delaunay_2d_cdt(list(keys),[],faces,1,1e-7,True)
    _check(len(parts)<=30000,'Excessive projected overlap')
    def z(i,p):
        a,b,c=planes[i]
        return a*p.x+b*p.y+c
    def vertex(i,p):
        return ((p.x-.5)*width,(p.y-.5)*height,z(i,p),p.x,p.y)
    result=[]
    for indices,cover in zip(parts,origins):
        _check(len(cover)<=64,'Too many overlapping decal layers')
        for i in cover:
            poly=[verts[k] for k in indices]
            for j in cover:
                if j==i:
                    continue
                distance=[z(i,p)-z(j,p) for p in poly]
                if max(map(abs,distance))<1e-8:
                    if i<j:
                        continue
                    poly=[]
                    break
                new=[]
                for k,point in enumerate(poly):
                    d0,d1=distance[k-1],distance[k]
                    if d0*d1<0:
                        new.append(poly[k-1].lerp(point,d0/(d0-d1)))
                    if d1>=0:
                        new.append(point)
                poly=new
                if len(poly)<3:
                    break
            for k in range(1,len(poly)-1):
                a,b,c=poly[0],poly[k],poly[k+1]
                if (b-a).cross(c-a)>1e-11:
                    result.append((vertex(i,a),vertex(i,b),vertex(i,c)))
            _check(len(result)<12000,'Visible fragments exceed triangle budget')
    return result

from . import art_export
TOOLS.update(art_export.TOOLS)
