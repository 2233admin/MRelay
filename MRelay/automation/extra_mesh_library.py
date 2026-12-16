# SPDX-License-Identifier: GPL-3.0-only
"""Portable MRelay insert shelf. Immutable asset files and recoverable catalog edits."""
import bpy
import hashlib
import json
import os
import re
import struct
import tempfile
import uuid
import zlib
from pathlib import Path
import numpy as np

from . import extra_mesh as xm, extra_mesh_delta as codec
from .hard_surface import require

_SELECTION='_mr_shelf_active'
_CACHE='_mr_shelf_scan'
_LIMIT=128*1024*1024


def _bytes(data):
    return json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _label(name):
    require(isinstance(name,str) and name.strip()==name and 0<len(name.encode())<=128
            and all(c.isprintable() for c in name),'Invalid shelf label')
    return name


def _save(path,data,replace=False):
    require(not path.is_symlink(),'Refusing symbolic link')
    if not replace and path.exists():
        require(path.stat().st_size==len(data) and path.read_bytes()==data,'Conflicting asset')
        return
    f=tempfile.NamedTemporaryFile(dir=path.parent,delete=False)
    try:
        temp=Path(f.name)
        with f:f.write(data)
        if replace:os.replace(temp,path)
        else:
            require(not path.exists(),'Conflicting asset')
            os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)


def _thumbnail(mesh,size=128):
    """Isometric CPU z-buffer. No changes to viewport, camera or scene render settings."""
    points=np.asarray([tuple(v.co) for v in mesh.vertices],dtype=float)
    eye=np.array([1.,-1.5,1.])
    eye/=np.linalg.norm(eye)
    right=np.cross([0,0,1],eye)
    right/=np.linalg.norm(right)
    xyz=points@np.column_stack((right,np.cross(eye,right),eye))
    xy=xyz[:,:2]
    xy-=(xy.min(axis=0)+xy.max(axis=0))*.5
    xy*=size*.84/max(float(np.ptp(xy,axis=0).max()),1e-10)
    xy+=size*.5
    rgba=np.zeros((size,size,4),np.uint8)
    z=np.full((size,size),-np.inf)
    mesh.calc_loop_triangles()
    for tri in mesh.loop_triangles:
        a,b,c=xyz[list(tri.vertices)]
        n=np.cross(b-a,c-a)
        if abs(n[2])<1e-10:continue
        x0,y0=np.floor(np.minimum(np.minimum(a,b),c)[:2]).astype(int)
        x1,y1=np.ceil(np.maximum(np.maximum(a,b),c)[:2]).astype(int)
        yy,xx=np.ogrid[y0:y1,x0:x1]
        x,y=xx+.5-a[0],yy+.5-a[1]
        t=(x*(c[1]-a[1])-y*(c[0]-a[0]))/n[2]
        s=(y*(b[0]-a[0])-x*(b[1]-a[1]))/n[2]
        d=a[2]+t*(b[2]-a[2])+s*(c[2]-a[2])
        block=z[y0:y1,x0:x1]
        mask=(t>=-1e-8)&(s>=-1e-8)&(s+t<=1.00000001)&(d>block)
        block[mask]=d[mask]
        shade=.34+.65*max(0,float(np.dot(tri.normal,[-.15,-.6,.78])))
        rgba[y0:y1,x0:x1][mask]=[int(v*shade) for v in (186,218,245)]+[255]
    def chunk(name,data):
        return struct.pack('>I',len(data))+name+data+struct.pack('>I',zlib.crc32(name+data))
    rows=b''.join(b'\x00'+row.tobytes() for row in rgba[::-1])
    return (b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',size,size,8,6,0,0,0))+
            chunk(b'IDAT',zlib.compress(rows))+chunk(b'IEND',b''))


def _asset(base,digest,suffix):
    require(isinstance(digest,str) and re.fullmatch('[0-9a-f]{64}',digest),'Invalid digest')
    path=base/(digest+suffix)
    require(not path.is_symlink() and path.resolve().parent==base,'Invalid asset path')
    return path


def _load(path,digest):
    require(path.is_file() and path.stat().st_size<=_LIMIT,'Missing or oversized shelf asset')
    data=path.read_bytes()
    require(_sha(data)==digest,'Shelf checksum mismatch')
    return data


def _read(index):
    require(not index.is_symlink(),'Invalid shelf index')
    if not index.exists():return b'',{}
    require(not index.is_symlink() and index.stat().st_size<8*1024*1024,'Invalid shelf index')
    original=index.read_bytes()
    data=json.loads(original)
    require(data.get('format')=='mrelay-shelf-1','Unknown shelf format')
    libs=data['libraries']
    require(isinstance(libs,dict),'Invalid libraries')
    for label,entries in libs.items():
        _label(label)
        require(isinstance(entries,dict),'Invalid entries')
        for alias,item in entries.items():
            _label(alias)
            for key,ext in [('data','.json'),('preview','.png')]:
                _asset(index.parent,item[key],ext)
    return original,libs


def _commit(index,original,libs):
    data=_bytes(dict(format='mrelay-shelf-1',libraries=libs))
    require(len(data)<8*1024*1024,'Shelf index too large')
    lock=index.with_suffix('.lock')
    with lock.open('xb'):pass
    try:
        require((index.read_bytes() if index.exists() else b'')==original,'Shelf changed; reload')
        if original:_save(index.parent/('history-'+_sha(original)+'.json'),original)
        _save(index,data,replace=True)
    finally:
        lock.unlink(missing_ok=True)


def plug_shelf(ctx,directory,action='list',library=None,name=None,source=None,
               new_label=None,index=0,target=None,face=None,scale=1.,twist=0.,sink=0.,mode='PLACE'):
    """Manage an ordered directory-backed shelf, with library-local entry names."""
    root=Path(directory).expanduser()
    require(root.is_absolute() and root.is_dir(),'Absolute parent directory required')
    base=root.resolve()/'.mrelay-plugs'
    require(not base.is_symlink() and base.resolve().parent==root.resolve(),'Invalid shelf root')
    if action=='add':base.mkdir(exist_ok=True)
    path=base/'shelf.json'
    original,libs=_read(path)
    sid=_sha(str(base).encode())
    selected=json.loads(ctx.scene.get(_SELECTION,'{}'))
    active=selected.get('library') if selected.get('id')==sid else None
    if active not in libs:active=next(iter(libs),None)
    library=library or active
    added,changed,removed=[],[],[]
    if action=='add':
        require(_label(library) not in libs,'Library already exists')
        libs[library]={}
        active=library
    elif action=='clear':
        require(original,'Shelf does not exist')
        libs.clear()
        active=None
    elif action in ('list','reload'):
        pass
    else:
        require(library in libs,'Unknown library')
        entries=libs[library]
        if action=='select':
            active=library
        elif action=='rename':
            require(_label(new_label) not in libs,'Name conflict')
            libs={(new_label if k==library else k):v for k,v in libs.items()}
            if active==library:active=new_label
        elif action=='move':
            require(0<=index<len(libs),'Invalid position')
            pairs=list(libs.items())
            pairs.insert(index,pairs.pop(list(libs).index(library)))
            libs=dict(pairs)
        elif action=='remove':
            del libs[library]
            if active==library:active=next(iter(libs),None)
        elif action in ('put','replace'):
            name=_label(name or source)
            require((name in entries)==(action=='replace'),'Entry missing or already present')
            payload=codec.pack_plugs(ctx,[source])['operation']['payload']
            data=_bytes(payload)
            require(len(data)<=_LIMIT,'Oversized insert')
            image=_thumbnail(ctx.scene[xm._plug_key(source)])
            _save(_asset(base,_sha(data),'.json'),data)
            _save(_asset(base,_sha(image),'.png'),image)
            entries[name]=dict(data=_sha(data),preview=_sha(image))
        elif action in ('delete','detach'):
            require(name in entries,'Unknown entry')
            del entries[name]
        elif action in ('insert','load','preview'):
            require(name in entries,'Unknown entry')
            item=entries[name]
            if action=='preview':
                png=_asset(base,item['preview'],'.png')
                _load(png,item['preview'])
                return xm._done('plug_shelf',thumbnail=str(png),library=library,name=name)
            payload=json.loads(_load(_asset(base,item['data'],'.json'),item['data']))
            require(len(payload['parts'])==1,'Expected a single insert')
            temporary='mr_'+uuid.uuid4().hex
            alias=(new_label or name) if action=='load' else temporary
            payload['parts'][0]['name']=alias
            previous=(set(bpy.data.materials),set(bpy.data.images))
            codec.unpack_plugs(ctx,payload)
            if action=='load':
                return xm._done('plug_shelf',entry=alias,library=library,name=name)
            try:
                result=xm.insert_plug(ctx,target,alias,face,scale,twist,sink,mode)
                result['operation'].update(library=library,entry=name)
                return result
            finally:
                xm.remove_plug(ctx,alias)
                for collection,old in zip((bpy.data.materials,bpy.data.images),previous):
                    for value in set(collection)-old:
                        if not value.users:collection.remove(value)
        else:
            raise ValueError('Unknown shelf operation')
    if action not in ('list','select','reload'):
        _commit(path,original,libs)
    if action=='reload':
        previous=json.loads(ctx.scene.get(_CACHE,'{}'))
        prior=previous.get('items',{}) if previous.get('id')==sid else {}
        current={}
        added,changed=[],[]
        for label,entries in libs.items():
            for alias,item in entries.items():
                key=json.dumps([label,alias])
                info=[]
                for field,ext in [('data','.json'),('preview','.png')]:
                    digest=item[field]
                    file=_asset(base,digest,ext)
                    require(file.is_file(),'Shelf file missing')
                    stat=file.stat()
                    info.append([digest,stat.st_size,stat.st_mtime_ns])
                if info!=prior.get(key):
                    for digest,ext in zip((item['data'],item['preview']),('.json','.png')):
                        _load(_asset(base,digest,ext),digest)
                    (added if key not in prior else changed).append([label,alias])
                current[key]=info
        removed=[json.loads(k) for k in prior if k not in current]
        ctx.scene[_CACHE]=json.dumps(dict(id=sid,items=current))
    if action!='list':ctx.scene[_SELECTION]=json.dumps(dict(id=sid,library=active))
    return xm._done('plug_shelf',active=active,directory=str(base),libraries={k:list(v) for k,v in libs.items()},
                    added=added,changed=changed,removed=removed,
                    previews={k:{alias:str(_asset(base,item['preview'],'.png')) for alias,item in v.items()}
                              for k,v in libs.items()})


TOOLS={'plug_shelf':plug_shelf}
