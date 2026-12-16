"""Texture-only asset exchange, engine maps and reversible UV layout."""
import hashlib
import json
import math
from pathlib import Path
import tempfile
import zipfile
import bpy
import numpy as np
from .art_ops import _read, _write, _done, _check, bake, export
from .mesh_trial import edit_copy
from .picker_ops import mesh_object, checked_faces

def _tracks(channels):
    _check(isinstance(channels,dict) and 0<len(channels)<=32 and all(
        isinstance(k,str) and 0<len(k)<=128 and isinstance(n,str) for k,n in channels.items()),'Expected named textures')
    _check(sum(math.prod(bpy.data.images[n].size) for n in channels.values())<=16777216,'Too many source pixels')

def _copy_regions(dst,src):
    for key in ('mrelay_regions','mrelay_texel_clamp'):
        if key in src:
            dst[key]=src[key]

def _rollback(names):
    for n in names:
        if n in bpy.data.images:
            bpy.data.images.remove(bpy.data.images[n])

def engine_maps(ctx,orm,preset='UNREAL',base=None,emission=None,opacity=None,normal=None,label='Game'):
    """ORM is RGB occlusion/roughness/metallic. Normal input is OpenGL tangent space."""
    _check(preset in {'UNREAL','UNITY_HDRP','UNITY_URP'},'Unknown game preset')
    src=bpy.data.images[orm]
    rgba=_read(orm)
    h,w=rgba.shape[:2]
    maps={}
    def read(n):
        _check(tuple(bpy.data.images[n].size)==(w,h),'Map dimensions must match')
        _check(json.loads(bpy.data.images[n].get('mrelay_regions','{}'))==json.loads(src.get('mrelay_regions','{}')),'Atlas regions differ')
        return _read(n)
    def write(key,arr,data=True):
        name=_write(label+' '+key,arr,'decal_engine_maps',non_color=data)['operation']['image']
        maps[key]=name
        im=bpy.data.images[name]
        im['mrelay_preset']=preset
        _copy_regions(im,src)
    def gray(values):
        arr=np.ones_like(rgba)
        arr[:,:,:3]=values[:,:,None]
        return arr
    try:
        packed=np.ones_like(rgba)
        if preset=='UNREAL':
            packed[:,:,:3]=rgba[:,:,:3]
            write('ORM',packed)
        else:
            packed[:,:,0]=rgba[:,:,2]
            packed[:,:,3]=1-rgba[:,:,1]
            if preset=='UNITY_HDRP':
                packed[:,:,1]=rgba[:,:,0]
                write('MaskMap',packed)
            else:
                packed[:,:,1:3]=0
                write('MetallicSmoothness',packed)
                write('Occlusion',gray(rgba[:,:,0]))
        if base:
            arr=read(base)
            if not opacity:
                write('Opacity',gray(arr[:,:,3]))
            arr[:,:,3]=1
            write('BaseColor',arr,False)
        if opacity:
            write('Opacity',gray(read(opacity)[:,:,0]))
        if emission:
            arr=read(emission)
            arr[:,:,3]=1
            write('Emission',arr,False)
        if normal:
            arr=read(normal)
            if preset=='UNREAL':
                arr[:,:,1]=1-arr[:,:,1]
            write('NormalDX' if preset=='UNREAL' else 'NormalGL',arr)
    except Exception:
        _rollback(maps.values())
        raise
    return _done('decal_engine_maps',preset=preset,images=maps)

_ATLAS='mr_uv_atlas_state'
def atlas_uv(ctx,target,image=None,tile=None,faces=None,restore=False,clamp=True):
    obj=mesh_object(ctx,target)
    def edit(mesh):
        layers=mesh.uv_layers
        if restore:
            _check(_ATLAS in mesh,'No atlas applied')
            info=json.loads(mesh[_ATLAS])
            _check(all(info[k] in layers for k in ('original','atlas','render')),'Missing saved UV layer')
            layers.remove(layers[info['atlas']])
            layers.active=layers[info['original']]
            layers[info['render']].active_render=True
            del mesh[_ATLAS]
            return dict(kind='decal_atlas_uv',restored=info['original'])
        _check(_ATLAS not in mesh and layers.active and len(layers)<8,'Need active UV and one free slot; restore current atlas first')
        im=bpy.data.images[image]
        rect=json.loads(im['mrelay_regions'])[tile]
        if clamp:
            if 'mrelay_texel_clamp' in im:
                rect=json.loads(im['mrelay_texel_clamp'])[tile]
            else:
                u,v=.5/im.size[0],.5/im.size[1]
                rect=[rect[0]+u,rect[1]+v,rect[2]-u,rect[3]-v]
        x,y,z,w=rect
        _check(0<=x<=z<=1 and 0<=y<=w<=1,'Invalid atlas rectangle')
        indices=checked_faces(mesh,faces)
        orig=layers.active.name
        render=next(l.name for l in layers if l.active_render)
        new=layers.new(name='MR Atlas',do_init=True)
        for f in indices:
            for i in mesh.polygons[f].loop_indices:
                u,v=layers[orig].data[i].uv
                _check(0<=u<=1 and 0<=v<=1,'Atlas expects UVs inside the unit square')
                new.data[i].uv=(x+u*(z-x),y+v*(w-y))
        layers.active=new
        new.active_render=True
        mesh[_ATLAS]=json.dumps(dict(original=orig,atlas=new.name,render=render))
        return dict(kind='decal_atlas_uv',tile=tile,uv=new.name,faces=len(indices),rect=rect)
    return edit_copy(ctx,obj,edit,closed=False,scope=[obj])

def bake_maps(ctx,target,reference,channels,width=512,height=512,label='Baked',dilation=0):
    from .art_extra import _grow
    _tracks(channels)
    _check(width*height*len(channels)<=8388608 and type(dilation)==int and 0<=dilation<=32,'Invalid texture budget or dilation')
    maps={}
    try:
        for key,name in channels.items():
            temp=bake(ctx,target,reference,name,width,height,label+' '+key)['operation']['image']
            try:
                arr=_read(temp)
                if dilation:
                    _grow(arr[:,:,3]>0, [arr], dilation)
                data=bpy.data.images[name].colorspace_settings.name=='Non-Color'
                maps[key]=_write(label+' '+key,arr,'decal_bake_maps',non_color=data)['operation']['image']
            finally:
                bpy.data.images.remove(bpy.data.images[temp])
    except Exception:
        _rollback(maps.values())
        raise
    return _done('decal_bake_maps',images=maps,dilation=dilation)

def asset_archive(ctx,path,action='LIST',channels=None,label='Decals'):
    """Portable ZIP with texture keys, display names, UV metadata, SHA-256 and color roles."""
    from .art_extra import _png_info
    dest=Path(path)
    _check(dest.is_absolute() and dest.suffix.lower()=='.zip' and action in ('LIST','EXPORT','IMPORT'),'Expected absolute ZIP path')
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        if action=='EXPORT':
            _tracks(channels)
            rows=[]
            tmp=root/'archive.zip'
            with zipfile.ZipFile(tmp,'x') as z:
                for i,(key,name) in enumerate(channels.items()):
                    im=bpy.data.images[name]
                    p=root/f'{i:02}.png'
                    export(ctx,name,p)
                    z.write(p,p.name)
                    rows.append(dict(key=key,name=name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                        size=list(im.size),data=im.colorspace_settings.name=='Non-Color',
                        regions=json.loads(im.get('mrelay_regions','{}')),clamps=json.loads(im.get('mrelay_texel_clamp','{}'))))
                manifest=dict(format='MRelay.TextureLibrary.1',label=label,textures=rows)
                metadata=json.dumps(manifest,ensure_ascii=False).encode()
                _check(len(metadata)<=1048576,'Metadata too large')
                z.writestr('manifest.json',metadata)
            import shutil
            with tmp.open('rb') as src,dest.open('xb') as out:
                shutil.copyfileobj(src,out)
            return _done('decal_archive',manifest=manifest,path=str(dest))
        _check(dest.stat().st_size<=134217728,'Archive too large')
        with zipfile.ZipFile(dest) as z:
            _check(z.getinfo('manifest.json').file_size<=1048576,'Oversized manifest')
            manifest=json.loads(z.read('manifest.json'))
            rows=manifest['textures']
            _check(manifest['format']=='MRelay.TextureLibrary.1' and isinstance(rows,list) and 0<len(rows)<=32 and
                   len(z.namelist())==len(rows)+1,'Invalid texture library')
            seen=set()
            total=0
            for i,r in enumerate(rows):
                p=root/f'{i:02}.png'
                _check(z.getinfo(p.name).file_size<=33554432 and isinstance(r['key'],str) and
                    0<len(r['key'])<=128 and r['key'] not in seen and type(r['data'])==bool and isinstance(r['name'],str),'Invalid texture entry')
                seen.add(r['key'])
                data=z.read(p.name)
                _check(hashlib.sha256(data).hexdigest()==r['sha256'],'Texture checksum mismatch')
                p.write_bytes(data)
                w,h=_png_info(p)
                total+=w*h
                _check(total<=16777216 and [w,h]==r['size'],'Wrong dimensions or pixel budget exceeded')
                for rects in (r['regions'],r['clamps']):
                    for x,y,u,v in rects.values():
                        _check(0<=x<=u<=1 and 0<=y<=v<=1,'Invalid atlas metadata')
        images={}
        if action=='IMPORT':
            try:
                for i,r in enumerate(rows):
                    temp=bpy.data.images.load(str(root/f'{i:02}.png'),check_existing=False)
                    try:
                        temp.alpha_mode='STRAIGHT'
                        if r['data']:
                            temp.colorspace_settings.name='Non-Color'
                        arr=_read(temp.name)
                    finally:
                        bpy.data.images.remove(temp)
                    name=_write(r['name'],arr,'decal_archive',non_color=r['data'])['operation']['image']
                    images[r['key']]=name
                    for key,field in [('mrelay_regions','regions'),('mrelay_texel_clamp','clamps')]:
                        if r[field]:
                            bpy.data.images[name][key]=json.dumps(r[field],ensure_ascii=False)
            except Exception:
                _rollback(images.values())
                raise
        return _done('decal_archive',manifest=manifest,images=images)

TOOLS=dict(decal_engine_maps=engine_maps,decal_atlas_uv=atlas_uv,decal_bake_maps=bake_maps,decal_archive=asset_archive)
