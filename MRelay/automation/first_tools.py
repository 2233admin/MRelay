# SPDX-License-Identifier: GPL-3.0-only
"""Local Blender operations for object management, display, and modeling."""
import colorsys
import hashlib
import json
import math
import statistics
import time
from pathlib import Path
import bpy
from mathutils import Matrix,Vector
from . import mesh_trial,edit_snap


def _done(kind,**info):
    return {'passed':True,'issues':[],'geometry_checked':False,'operation':dict(kind=kind,**info)}


def _check(condition,text):
    if not condition:
        raise ValueError(text)


def _center(points,mode):
    _check(points and mode in ('mean','median','midpoint','floor'),'Expected center mode and points')
    axes=list(zip(*points))
    if mode in ('mean','median'):
        fn=statistics.mean if mode=='mean' else statistics.median
        return Vector([fn(values) for values in axes])
    result=Vector([(min(v)+max(v))*.5 for v in axes])
    if mode=='floor':
        result[2]=min(axes[2])
    return result


def center_mesh(ctx,target,indices,axes='XYZ',mode='midpoint',space='local',destination=(0,0,0),closed=True):
    """Translate selected points as a rigid set rather than flattening their extents."""
    _check(axes and set(axes)<=set('XYZ') and space in ('local','world','cursor'),'Invalid axes')
    obj=ctx.view_layer.objects[target]
    matrix={'local':Matrix.Identity(4),'world':obj.matrix_world,
            'cursor':ctx.scene.cursor.matrix.inverted()@obj.matrix_world}[space]
    def edit(mesh):
        ids=sorted(set(indices))
        _check(ids and min(ids)>=0 and max(ids)<len(mesh.vertices),'Missing vertices')
        points=[mesh.vertices[i] for i in ids]
        center=_center([matrix@p.co for p in points],mode)
        step=Vector(destination)-center
        for k,axis in enumerate('XYZ'):
            if axis not in axes:
                step[k]=0
        displacement=matrix.to_3x3().inverted()@step
        for p in points:
            p.co+=displacement
        mesh.update()
        return dict(kind='center_mesh',delta=list(displacement),mode=mode)
    return mesh_trial.edit_copy(ctx,obj,edit,closed,scope=[obj])


def group_members(ctx,target,action='adopt',names=(),copy_color=False,mirror=False,realign=False,
                  reparent=False,mirror_from=None):
    root=ctx.view_layer.objects[target]
    _check(root.type=='EMPTY' and root.is_editable and not root.instance_collection,'Expected ordinary editable empty')
    ctx.view_layer.update()
    if action=='adopt':
        _check(root.children,'Choose a parent empty with children')
        root['mrelay_root']=True
    elif action=='bake_size':
        _check(root.get('mrelay_root'),'Not a group')
        kids=[o for o in root.children_recursive if o.type=='MESH']
        _check(kids,'Missing mesh children')
        inv=root.matrix_world.inverted()
        bounds=[inv@o.matrix_world@Vector(c) for o in kids for c in o.bound_box]
        root.empty_display_size=max(.001,max(v.length for v in bounds))
    elif action=='attach':
        _check(root.get('mrelay_root') and names and len(names)==len(set(names)),'Expected a group and unique object names')
        objs=[ctx.view_layer.objects[n] for n in names]
        _check(all(o!=root and o.is_editable and (not o.parent or (reparent and o.parent_type=="OBJECT")) and root not in o.children_recursive
                   and not o.constraints and not o.animation_data for o in objs),'Static independent objects required')
        template=None
        if mirror_from:
            donor=ctx.view_layer.objects[mirror_from]
            template=next((m for m in donor.modifiers if m.type=='MIRROR'),None)
            _check(template and donor not in objs and template.mirror_object not in objs,
                   'Choose an independent object with a mirror modifier')
            mirror=True
        _check(not mirror or all(o.type=='MESH' for o in objs),'Mirror requires meshes')
        _check(not realign or (not root.parent and not root.animation_data and not root.constraints and
                all(o.is_editable and not o.constraints and not o.animation_data for o in root.children)),
               'Cannot realign a driven or nested hierarchy')
        inv=root.matrix_world.inverted()
        backup={o:(o.parent,o.matrix_parent_inverse.copy(),tuple(o.color)) for o in objs}
        offsets={o:inv@o.parent.matrix_world@o.matrix_parent_inverse if o.parent else inv for o in objs}
        added=[]
        try:
            for o in objs:
                o.parent=root
                o.matrix_parent_inverse=offsets[o]
                if copy_color:
                    o.color=root.color
                if mirror:
                    m=o.modifiers.new('Group symmetry','MIRROR')
                    added.append((o,m))
                    if template:
                        for key in ('use_axis','use_bisect_axis','use_bisect_flip_axis','use_clip',
                                    'use_mirror_merge','merge_threshold','bisect_threshold',
                                    'use_mirror_u','use_mirror_v','use_mirror_vertex_groups',
                                    'use_mirror_udim','mirror_offset_u','mirror_offset_v','offset_u','offset_v'):
                            if hasattr(template,key):
                                setattr(m,key,getattr(template,key))
                    m.mirror_object=(template.mirror_object if template else None) or root
            ctx.view_layer.update()
            if realign:
                from .workflows import group_frame
                group_frame(ctx,target,rotation='KEEP')
        except Exception:
            for o,m in added:
                o.modifiers.remove(m)
            for o,(parent,parent_matrix,color) in backup.items():
                o.parent=parent
                o.matrix_parent_inverse=parent_matrix
                o.color=color
            raise
    else:
        raise ValueError('Unknown group action')
    return _done('group_members',action=action,children=[o.name for o in root.children],size=root.empty_display_size)


def seeded_colors(ctx,names,by='material',seed=0,saturation=.65,brightness=.9):
    _check(0<=saturation<=1 and 0<=brightness<=1 and by in ('material','group','collection','object'),'Bad color options')
    objects=[ctx.view_layer.objects[n] for n in names]
    if by=='material':
        keys={m:m.name for obj in objects for m in getattr(obj.data,'materials',()) if m}
    else:
        keys={}
        for o in objects:
            parent=o
            while parent.parent:
                parent=parent.parent
            keys[o]=parent.name if by=='group' else min(c.name for c in o.users_collection) if by=='collection' else o.name
    _check(keys and all(o.is_editable for o in keys),'Expected editable data')
    colors={}
    for obj,key in keys.items():
        value=hashlib.sha256((str(seed)+'|'+key).encode()).digest()
        hue=int.from_bytes(value[:4],'big')/2**32
        rgba=(*colorsys.hsv_to_rgb(hue,saturation,brightness),1.)
        if by=='material':
            obj.diffuse_color=rgba
        else:
            obj.color=rgba
        colors[obj.name]=rgba
    return _done('seeded_colors',by=by,colors=colors)


def scene_look(ctx,label,action='store'):
    """Store resolution, color management and available Eevee options in the scene."""
    s=ctx.scene
    groups={'render':(s.render,('resolution_x','resolution_y','resolution_percentage','film_transparent')),
            'view':(s.view_settings,('view_transform','look','exposure','gamma')),
            'eevee':(getattr(s,'eevee',None),('taa_render_samples','taa_samples','use_raytracing','use_shadows','use_volumetric_shadows'))}
    props={k:(obj,[name for name in fields if hasattr(obj,name)]) for k,(obj,fields) in groups.items()}
    def capture():
        return {k:{name:getattr(obj,name) for name in fields} for k,(obj,fields) in props.items()}
    def assign(config):
        for k,(obj,fields) in props.items():
            for name in fields:
                if name in config.get(k,{}):
                    setattr(obj,name,config[k][name])
    saved=json.loads(s.get('_mr_scene_looks','{}'))
    if action=='store':
        saved[label]=capture()
        s['_mr_scene_looks']=json.dumps(saved)
    elif action=='apply':
        old=capture()
        engine=s.render.engine
        try:
            s.render.engine='BLENDER_EEVEE'
            assign(saved[label])
        except Exception:
            s.render.engine=engine
            assign(old)
            raise
    elif action=='remove':
        del saved[label]
        s['_mr_scene_looks']=json.dumps(saved)
    else:
        _check(action=='list','Invalid mode')
    return _done('scene_look',presets=list(saved),settings=capture())


def area_report(ctx):
    areas=[]
    for win in ctx.window_manager.windows:
        for a in win.screen.areas:
            areas.append(dict(screen=win.screen.name,workspace=win.workspace.name,type=a.type,ui=a.ui_type,
                              position=[a.x,a.y],size=[a.width,a.height],regions=[
                                dict(kind=r.type,size=[r.width,r.height],position=[r.x,r.y]) for r in a.regions]))
    return _done('area_report',blender=bpy.app.version_string,areas=areas)


def cursor_orbit(ctx,axis='Z',angle=90,steps=1,invert=False,offset=0.,space='local',adaptive=False,adaptive_factor=1.):
    _check(axis in ('X','Y','Z') and type(steps)==int and steps>0 and space in ('local','world'),'Invalid rotation')
    _check(math.isfinite(angle) and math.isfinite(offset),'Invalid values')
    if adaptive:
        from .workspace_ops import viewport
        _,s=viewport(ctx)
        _check(0<adaptive_factor<=100,'Invalid adaptive multiplier')
        distance=max(.0001,s.region_3d.view_distance)
        steps*=max(1,min(360,round(10*adaptive_factor/distance)))
    cursor=ctx.scene.cursor
    before=cursor.matrix.copy()
    rot=Matrix.Rotation(math.radians(angle)*(-1 if invert else 1)/steps,3,axis)
    old=before.to_3x3()
    new=old@rot if space=='local' else rot@old
    matrix=new.to_4x4()
    matrix.translation=before.translation+new.col['XYZ'.index(axis)]*offset
    cursor.matrix=matrix
    return _done('cursor_orbit',matrix=[list(row) for row in matrix])


def browser_path(ctx,mode='current',target=None,filepath=None,reveal=False):
    if mode=='library':
        if filepath:
            path=Path(bpy.path.abspath(filepath))
        else:
            obj=ctx.view_layer.objects[target]
            library=obj.library or getattr(obj.data,'library',None)
            _check(library,'No linked library')
            path=Path(bpy.path.abspath(library.filepath))
        _check(path.is_file() and path.suffix.lower()=='.blend','Missing Blender document')
    elif mode=='current':
        areas=[a for a in ctx.screen.areas if a.type=='FILE_BROWSER' and a.spaces.active.params]
        _check(areas,'No file browser')
        params=areas[0].spaces.active.params
        import os
        path=Path(os.fsdecode(params.directory))
        _check(path.is_dir(),'No local browser folder')
    else:
        raise ValueError('Use current or library')
    if reveal:
        _check(not bpy.app.background,'Desktop only')
        if mode=='library':
            _check(not bpy.data.is_dirty,'Save before switching documents')
            status=bpy.ops.wm.open_mainfile(filepath=str(path),use_scripts=False)
        else:
            status=bpy.ops.wm.path_open(filepath=str(path))
        _check('FINISHED' in status,'Failed to open')
    return _done('browser_path',path=str(path),opened=reveal)


def assembly_metadata(ctx,label,tags=(),author='',description='',origin=None):
    collection=bpy.data.collections[label]
    _check(collection.is_editable and all(isinstance(t,str) and t.strip() for t in tags),'Invalid collection or tags')
    if origin is not None:
        _check(len(origin)==3 and all(map(math.isfinite,origin)),'Invalid offset')
    if not collection.asset_data:
        collection.asset_mark()
    meta=collection.asset_data
    meta.author=author
    meta.description=description
    for tag in tags:
        meta.tags.new(tag,skip_if_exists=True)
    if origin is not None:
        collection.instance_offset=origin
    return _done('assembly_metadata',label=label,tags=[t.name for t in meta.tags],author=meta.author)


TOOLS={op.__name__:op for op in (center_mesh,group_members,seeded_colors,scene_look,area_report,
                                cursor_orbit,browser_path,assembly_metadata)}


def font_sheet(ctx,characters='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',columns=12,size=1.,spacing=1.5,font=None):
    """Create an editable grid of text curves without modifying source fonts."""
    chars=list(dict.fromkeys(c for c in characters if not c.isspace()))
    _check(0<len(chars)<=256 and 1<=columns<=64 and size>0 and spacing>0,'Invalid glyph layout')
    family=bpy.data.fonts[font] if font else None
    col=bpy.data.collections.new('Annotation glyphs')
    ctx.scene.collection.children.link(col)
    created=[]
    try:
        for i,char in enumerate(chars):
            data=bpy.data.curves.new('Glyph '+char,'FONT')
            data.body=char
            if family:
                data.font=family
            data.size=size
            data.align_x='CENTER'
            data.align_y='CENTER'
            obj=bpy.data.objects.new(data.name,data)
            created.append(obj)
            col.objects.link(obj)
            obj.location=ctx.scene.cursor.location+Vector((i%columns,-(i//columns),0))*spacing*size
        return _done('font_sheet',collection=col.name,glyphs=[o.name for o in created])
    except Exception:
        for o in created:
            d=o.data
            bpy.data.objects.remove(o,do_unlink=True)
            if not d.users:
                bpy.data.curves.remove(d)
        bpy.data.collections.remove(col)
        raise


def focus_level(ctx,names=(),action='push',zoom=1.,invert=False,ignore_mirror=False,ignore_array=False):
    from .workspace_ops import viewport
    _,s=viewport(ctx)
    rv=s.region_3d
    key='_mr_focus_levels'
    stack=json.loads(ctx.scene.get(key,'[]'))
    _check(action in ('push','pop','clear') and 0<zoom<100,'Invalid focus action')
    if action=='push':
        _check(len(stack)<32 and names and all(n in ctx.view_layer.objects for n in names),'Check focus objects or levels')
        obs=[o for o in ctx.view_layer.objects if (o.name in names)!=invert and o.type=='MESH']
        _check(obs,'No meshes')
        old=dict(location=list(rv.view_location),distance=rv.view_distance,mods=[])
        for o in obs:
            for m in o.modifiers:
                if m.show_viewport and ((ignore_mirror and m.type=='MIRROR') or (ignore_array and m.type=='ARRAY')):
                    old['mods'].append((o.name,m.name,o.session_uid,m.persistent_uid))
                    m.show_viewport=False
        try:
            ctx.view_layer.update()
            coords=[o.matrix_world@Vector(c) for o in obs for c in o.bound_box]
            center=_center(coords,'midpoint')
            rv.view_location=center
            rv.view_distance=max(.001,max((v-center).length for v in coords)*2.7/zoom)
            stack.append(old)
        except Exception:
            for name,mod,*_ in old['mods']:
                ctx.view_layer.objects[name].modifiers[mod].show_viewport=True
            raise
    else:
        _check(stack,'No stored focus level')
        while stack:
            entry=stack.pop()
            rv.view_location=entry['location']
            rv.view_distance=entry['distance']
            by_uid={o.session_uid:o for o in ctx.view_layer.objects}
            for name,mod,*uids in entry['mods']:
                obj=by_uid.get(uids[0]) if uids else ctx.view_layer.objects.get(name)
                if obj:
                    modifier=next((m for m in obj.modifiers if m.persistent_uid==uids[1]),None) if uids else obj.modifiers.get(mod)
                    if modifier:
                        modifier.show_viewport=True
            if action=='pop':
                break
    ctx.scene[key]=json.dumps(stack)
    return _done('focus_level',levels=len(stack),distance=rv.view_distance)


_labels={}
def hud_label(ctx,text='',coords=(30,70),size=18,color=(1,1,1,1),duration=2.,move_y=15,center=False,cancel=False):
    """Temporary Blender view text with fade; one slot per workspace window."""
    _check(not bpy.app.background and ctx.window,'Requires a live Blender window')
    import blf
    key=ctx.window.as_pointer()
    if key in _labels:
        _labels[key]()
    if cancel:
        return _done('hud_label',cancelled=True)
    _check(1<=len(text)<=1024 and len(coords)==2 and 1<=size<=256 and len(color)==4 and 0<duration<=60,'Invalid HUD parameters')
    started=time.monotonic()
    def draw():
        if not bpy.context.window or bpy.context.window.as_pointer()!=key:
            return
        t=min(1.,(time.monotonic()-started)/duration)
        font=0
        blf.size(font,size)
        x,y=coords
        if center:
            x-=blf.dimensions(font,text)[0]/2
        blf.color(font,*color[:3],color[3]*(1-t*t))
        blf.position(font,x,y+move_y*t,0)
        blf.draw(font,text)
    handle=bpy.types.SpaceView3D.draw_handler_add(draw,(),'WINDOW','POST_PIXEL')
    def close():
        if _labels.get(key) is close:
            del _labels[key]
            bpy.types.SpaceView3D.draw_handler_remove(handle,'WINDOW')
    def tick():
        if _labels.get(key) is not close:
            return None
        windows=[w for w in bpy.context.window_manager.windows if w.as_pointer()==key]
        for w in windows:
            for a in w.screen.areas:
                if a.type=='VIEW_3D':
                    a.tag_redraw()
        if not windows or time.monotonic()-started>=duration:
            close()
            return None
        return .04
    _labels[key]=close
    bpy.app.timers.register(tick,first_interval=.01)
    return _done('hud_label',text=text,duration=duration)


def local_copy(ctx,target,copy_materials=False):
    """Keep library source and make a new editable local object and local data."""
    src=ctx.view_layer.objects[target]
    _check(src.data is not None and hasattr(src.data,'copy'),'Expected data-backed object')
    new=src.copy()
    try:
        new.data=src.data.copy()
        new.name=src.name+' local'
        if copy_materials:
            for slot in new.material_slots:
                if slot.material:
                    slot.material=slot.material.copy()
        ctx.collection.objects.link(new)
        return _done('local_copy',object=new.name,data=new.data.name)
    except Exception:
        bpy.data.objects.remove(new,do_unlink=True)
        raise


TOOLS.update({fn.__name__:fn for fn in (font_sheet,focus_level,hud_label,local_copy)})

# Per-window transient overlays. Only coordinates, labels and colors are retained.
_drawings={}
_handler=None


def _ordered_chain(edges):
    adjacency={}
    for a,b in edges:
        _check(a!=b and b not in adjacency.get(a,()),'Duplicate edge')
        adjacency.setdefault(a,[]).append(b)
        adjacency.setdefault(b,[]).append(a)
    _check(adjacency and max(map(len,adjacency.values()))<=2,'Select a non-branching edge chain')
    ends=[i for i,v in adjacency.items() if len(v)==1]
    _check(len(ends) in (0,2),'Disconnected selection')
    path=[min(ends or adjacency)]
    while len(path)<=len(adjacency):
        options=[i for i in adjacency[path[-1]] if len(path)==1 or path[-2]!=i]
        if not options:
            break
        path.append(min(options))
        if path[-1]==path[0]:
            break
    _check(len(path)==len(edges)+1,'Disconnected selection')
    return path


def _mesh_points(obj):
    _check(obj and obj.type=='MESH','Expected mesh object')
    if obj.mode=='EDIT':
        import bmesh
        mesh=bmesh.from_edit_mesh(obj.data)
        mesh.verts.index_update()
        points=mesh.verts
        edges=lambda e:(e.verts[0].index,e.verts[1].index)
    else:
        mesh=obj.data
        points=mesh.vertices
        edges=lambda e:tuple(e.vertices)
    return ({p.index:obj.matrix_world @ p.co for p in points if not p.hide},
            [edges(e) for e in mesh.edges if e.select and not e.hide])


def _layer(ctx,slot,value):
    key=(ctx.window.as_pointer() if ctx.window else 0,slot)
    if value is None:
        _drawings.pop(key,None)
    else:
        _drawings[key]=value
    if ctx.window:
        for area in ctx.window.screen.areas:
            if area.type=='VIEW_3D':
                area.tag_redraw()


def _measurement(points):
    _check(2<=len(points)<=4096,'Expected 2–4096 points')
    lengths=[(b-a).length for a,b in zip(points,points[1:])]
    _check(all(x>1.e-10 and math.isfinite(x) for x in lengths),'Zero length or invalid segment')
    closed=len(points)>3 and (points[0]-points[-1]).length<1.e-10
    corners=list(range(1,len(points)-1))
    if closed:
        corners.insert(0,0)
    angles=[math.degrees((points[i-1 if i else -2]-points[i]).angle(points[i+1]-points[i])) for i in corners]
    labels=[((a+b)*.5,f'{d:.5g}') for a,b,d in zip(points,points[1:],lengths)]
    labels.extend((points[i],f'{v:.2f}°') for i,v in zip(corners,angles))
    labels.append((points[-1],f'Σ {sum(lengths):.6g}'))
    return dict(lengths=lengths,total=sum(lengths),angles=angles,closed=closed), (
        list(zip(points,points[1:])),labels,(1.,.75,.2,1.),False)


def measure_chain(ctx,target=None,indices=(),points=(),display=True,clear=False):
    """Use world coordinates, ordered vertex indices, or selected mesh edges."""
    if clear:
        _layer(ctx,'measure',None)
        return _done('measure_chain',cleared=True)
    if points:
        _check(not indices and not target and all(len(p)==3 for p in points),'Expected xyz points only')
        path=list(map(Vector,points))
    else:
        obj=ctx.view_layer.objects.get(target) if target else ctx.object
        vertices,edges=_mesh_points(obj)
        indices=list(indices) or _ordered_chain(edges)
        _check(all(i in vertices for i in indices),'Invalid or hidden vertex')
        path=[vertices[i] for i in indices]
    metrics,layer=_measurement(path)
    if display:
        _layer(ctx,'measure',layer)
    return _done('measure_chain',indices=list(indices),**metrics)


def debug_vectors(ctx,origins=(),vectors=(),labels=(),target=None,scale=1.,color=(.1,.9,1.,1.),action='draw'):
    """Draw world vectors or selected face normals, and hide or restore the debug layer."""
    key=(ctx.window.as_pointer() if ctx.window else 0,'debug')
    cached=(key[0],'debug_saved')
    if action=='clear':
        _layer(ctx,'debug',None)
        _drawings.pop(cached,None)
        return _done('debug_vectors',visible=False,count=0)
    if action=='toggle':
        if key in _drawings:
            _drawings[cached]=_drawings[key]
            _layer(ctx,'debug',None)
            return _done('debug_vectors',visible=False,count=len(_drawings[cached][0]))
        if cached in _drawings:
            layer=_drawings.pop(cached)
            _layer(ctx,'debug',layer)
            return _done('debug_vectors',visible=True,count=len(layer[0]))
        target=target or (ctx.object.name if ctx.object else None)
    _check(action in ('draw','toggle') and math.isfinite(scale) and scale>0,'Invalid drawing options')
    if target:
        obj=ctx.view_layer.objects.get(target)
        _check(obj and obj.type=='MESH' and not origins and not vectors,'Select a mesh')
        if obj.mode=='EDIT':
            obj.update_from_editmode()
        normal_matrix=obj.matrix_world.to_3x3().inverted().transposed()
        faces=[f for f in obj.data.polygons if f.select and not f.hide]
        _check(0<len(faces)<=4096,'Select 1–4096 faces')
        origins=[obj.matrix_world @ f.center for f in faces]
        vectors=[(normal_matrix @ f.normal).normalized() for f in faces]
        labels=labels or [str(f.index) for f in faces]
    _check(0<len(origins)==len(vectors)<=4096 and (not labels or len(labels)==len(vectors)),'Invalid vector count')
    _check(len(color)==4 and all(0<=c<=1 for c in color),'Invalid color')
    lines=[]
    for p,v in zip(origins,vectors):
        _check(len(p)==len(v)==3 and all(math.isfinite(x) for x in (*p,*v)),'Expected finite xyz')
        a=Vector(p)
        b=a+Vector(v)*scale
        _check((b-a).length>0 and all(math.isfinite(c) for c in b),'Invalid vector')
        lines.append((a,b))
    text=[(line[1],str(label)[:128]) for line,label in zip(lines,labels)]
    _drawings.pop(cached,None)
    _layer(ctx,'debug',(lines,text,tuple(color),True))
    return _done('debug_vectors',visible=True,count=len(lines),labels=len(text))


def _draw_geometry():
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    import blf,gpu
    from gpu_extras.batch import batch_for_shader
    ctx=bpy.context
    if not ctx.window or not ctx.region_data:
        return
    def project(p):
        return location_3d_to_region_2d(ctx.region,ctx.region_data,p)
    for slot in ('measure','debug'):
        layer=_drawings.get((ctx.window.as_pointer(),slot))
        if not layer:
            continue
        lines,labels,color,arrows=layer
        coords=[]
        for start,end in lines:
            a,b=project(start),project(end)
            if a is None or b is None:
                continue
            coords.extend([a,b])
            if arrows and (b-a).length>1:
                direction=(b-a).normalized()*min(10,(b-a).length*.4)
                side=Vector((-direction.y,direction.x))*.48
                coords.extend([b,b-direction+side,b,b-direction-side])
        if coords:
            shader=gpu.shader.from_builtin('UNIFORM_COLOR')
            batch=batch_for_shader(shader,'LINES',{'pos':[(p.x,p.y,0.) for p in coords]})
            shader.bind()
            shader.uniform_float('color',color)
            batch.draw(shader)
        blf.size(0,15)
        blf.color(0,*color)
        for p,label in labels:
            q=project(p)
            if q is not None:
                blf.position(0,q.x+6,q.y+6,0)
                blf.draw(0,label)


def support_bundle(ctx):
    """Local ZIP with an explicit allowlist. No filenames, preferences, paths, logs or scene strings."""
    import tempfile,zipfile,os
    from collections import Counter
    payload=dict(version=list(bpy.app.version),background=bpy.app.background,
                 mode=ctx.mode,objects=dict(Counter(o.type for o in ctx.scene.objects)),
                 selected=len(ctx.selected_objects),engine=ctx.scene.render.engine if ctx.scene.render.engine in
                 {'BLENDER_EEVEE','BLENDER_WORKBENCH','CYCLES'} else 'OTHER',
                 units=ctx.scene.unit_settings.system,debug_layers=[s for s in ('measure','debug')
                 if (ctx.window.as_pointer() if ctx.window else 0,s) in _drawings])
    fd,path=tempfile.mkstemp(prefix='MRelay-support-',suffix='.zip')
    try:
        with os.fdopen(fd,'wb') as out,zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
            z.writestr('diagnostics.json',json.dumps(payload,sort_keys=True,indent=2))
    except Exception:
        Path(path).unlink(missing_ok=True)
        raise
    return _done('support_bundle',path=path,diagnostics=payload)


def icon_catalog(ctx,query='',offset=0,limit=32):
    _check(type(offset)==type(limit)==int and 0<=offset and 1<=limit<=256,'Invalid page')
    icons=bpy.types.UILayout.bl_rna.functions['prop'].parameters['icon'].enum_items
    values=[i.identifier for i in icons if query.upper() in i.identifier and i.identifier!='NONE']
    return _done('icon_catalog',icons=values[offset:offset+limit],total=len(values),offset=offset)


TOOLS.update({fn.__name__:fn for fn in (measure_chain,debug_vectors,support_bundle,icon_catalog)})


class MR_OT_measure_chain(bpy.types.Operator):
    bl_idname='mrelay.measure_chain'
    bl_label='MRelay · 连续测量角度与长度'
    bl_options={'BLOCKING'}

    @classmethod
    def poll(cls,ctx):
        return bool(ctx.area and ctx.area.type=='VIEW_3D' and ctx.object and ctx.object.type=='MESH')

    def invoke(self,ctx,event):
        self.obj=ctx.object
        self.vertices,_=_mesh_points(self.obj)
        self.ids=[]
        self.saved=_drawings.get((ctx.window.as_pointer(),'measure'))
        _layer(ctx,'measure',None)
        self.hint(ctx)
        ctx.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def hint(self,ctx):
        hint='左键选顶点 · Backspace 回退 · C 闭合 · Enter 确认 · Del 清除 · Esc 取消'
        if len(self.ids)>1:
            metrics,layer=_measurement([self.vertices[i] for i in self.ids])
            _layer(ctx,'measure',layer)
            hint=f"Σ {metrics['total']:.6g} | "+hint
        elif self.ids:
            _layer(ctx,'measure',([] ,[(self.vertices[self.ids[0]],'1')],(1.,.75,.2,1.),False))
        else:
            _layer(ctx,'measure',None)
        ctx.area.header_text_set(hint)

    def modal(self,ctx,event):
        if not ctx.area or ctx.object!=self.obj or event.type in {'ESC','RIGHTMOUSE','WINDOW_DEACTIVATE'}:
            self.cancel(ctx)
            return {'CANCELLED'}
        if event.value!='PRESS':
            return {'RUNNING_MODAL'}
        if event.type=='DEL':
            _layer(ctx,'measure',None)
            ctx.area.header_text_set(None)
            return {'FINISHED'}
        if event.type in {'RET','NUMPAD_ENTER'} and len(self.ids)>1:
            ctx.area.header_text_set(None)
            return {'FINISHED'}
        if event.type=='BACK_SPACE' and self.ids:
            self.ids.pop()
        elif event.type=='C' and 3<=len(self.ids)<4096 and self.ids[0]!=self.ids[-1]:
            if (self.vertices[self.ids[0]]-self.vertices[self.ids[-1]]).length>1.e-10:
                self.ids.append(self.ids[0])
        elif event.type=='LEFTMOUSE' and len(self.ids)<4096:
            from bpy_extras.view3d_utils import location_3d_to_region_2d
            mouse=Vector((event.mouse_region_x,event.mouse_region_y))
            hits=[]
            for i,p in self.vertices.items():
                q=location_3d_to_region_2d(ctx.region,ctx.region_data,p)
                if q is not None and (q-mouse).length<=16:
                    hits.append(((q-mouse).length,(ctx.region_data.view_matrix @ p).length,i))
            if hits:
                vertex=min(hits)[-1]
                if not self.ids or (self.vertices[vertex]-self.vertices[self.ids[-1]]).length>1.e-10:
                    self.ids.append(vertex)
        self.hint(ctx)
        return {'RUNNING_MODAL'}

    def cancel(self,ctx):
        _layer(ctx,'measure',self.saved)
        if ctx.area:
            ctx.area.header_text_set(None)


_icons=[]
def _icon_options(self,ctx):
    if not _icons:
        icons=bpy.types.UILayout.bl_rna.functions['prop'].parameters['icon'].enum_items
        _icons.extend((i.identifier,i.identifier,'',i.identifier,n) for n,i in enumerate(icons) if i.identifier!='NONE')
    return _icons


class MR_OT_icon_catalog(bpy.types.Operator):
    bl_idname='mrelay.icon_catalog'
    bl_label='MRelay · 搜索并复制图标名'
    bl_property='icon'
    icon:bpy.props.EnumProperty(items=_icon_options)

    def invoke(self,ctx,event):
        ctx.window_manager.invoke_search_popup(self)
        return {'RUNNING_MODAL'}

    def execute(self,ctx):
        ctx.window_manager.clipboard=self.icon
        self.report({'INFO'},self.icon)
        return {'FINISHED'}


@bpy.app.handlers.persistent
def _reset_debug(_unused):
    for close in list(_labels.values()):
        close()
    _drawings.clear()


def register():
    global _handler
    bpy.utils.register_class(edit_snap.MR_OT_edit_snap)
    bpy.utils.register_class(MR_OT_measure_chain)
    bpy.utils.register_class(MR_OT_icon_catalog)
    bpy.app.handlers.load_pre.append(_reset_debug)
    if not bpy.app.background:
        _handler=bpy.types.SpaceView3D.draw_handler_add(_draw_geometry,(),'WINDOW','POST_PIXEL')


def unregister():
    global _handler
    if _handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handler,'WINDOW')
        _handler=None
    if _reset_debug in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_reset_debug)
    _reset_debug(None)
    bpy.utils.unregister_class(MR_OT_icon_catalog)
    bpy.utils.unregister_class(MR_OT_measure_chain)
    bpy.utils.unregister_class(edit_snap.MR_OT_edit_snap)
    _icons.clear()

from .first_detail import TOOLS as _detail_tools
TOOLS.update(_detail_tools)

TOOLS['edit_align']=edit_snap.edit_align
