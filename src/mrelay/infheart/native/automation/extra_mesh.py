# SPDX-License-Identifier: GPL-3.0-only
"""Static mesh actions. All cutter coordinates and plug placement distances use world space."""
import math
import bpy
import bmesh
from mathutils import Vector, Matrix
from . import suite, geometry_gate, mesh_trial, hard_surface as hs, solids
from . import extra_mesh_math as geom

PLUG='_mrelay_local_insert_'


def _mesh(ctx,name):
    ctx.view_layer.update()
    obj=ctx.view_layer.objects.get(name)
    hs.require(obj is not None and obj.type=='MESH','Expected a visible mesh')
    return obj


def _done(action,**kw):
    return dict(passed=True,geometry_checked=False,operation=dict(kind=action,**kw),issues=[])


def wedge(ctx,length=2.,width=1.,height=1.,tip_height=.1):
    return suite._make(ctx,'Wedge',geom.wedge(length,width,height,tip_height))


def _reject_disjoint(obj,tool):
    bounds=[list(zip(*(item.matrix_world@Vector(p) for p in item.bound_box))) for item in (obj,tool)]
    hs.require(all(min(a)<max(b) and min(b)<max(a) for a,b in zip(*bounds)), 'No overlapping bounds')


def _remove(tool):
    mesh=tool.data
    bpy.data.objects.remove(tool,do_unlink=True)
    if not mesh.users:
        bpy.data.meshes.remove(mesh)


def _cut(ctx,target,loop,depth,direction,margin,offset,groove,preview,floor_width=None):
    obj=_mesh(ctx,target)
    mesh_trial.validate(obj)
    hs.require(3<=len(loop)<=1400 and margin>0 and math.isfinite(margin),'Invalid contour or margin')
    poly=[Vector(p) for p in loop]
    origin=poly[0]
    local=[p-origin for p in poly]
    n=sum((a.cross(b) for a,b in zip(local,local[1:]+local[:1])),Vector()).normalized()
    hs.require(n.length>.99 and max(abs(p.dot(n)) for p in local)<1e-5,'Expected a planar loop')
    z=Vector(direction).normalized() if direction is not None else -n
    hs.require(z.dot(n)<-1e-4,'Direction must enter surface; reverse loop if needed')
    x=local[1].normalized()
    y=n.cross(x)
    plane=[(v.dot(x),v.dot(y)) for v in local]
    outer=geom.offset(plane,offset) if offset or groove else plane
    inner=geom.offset(plane,offset-groove) if groove else []
    floor=geom.offset(plane,offset-floor_width) if floor_width is not None else None
    ring=lambda seq:[origin+x*u+y*v for u,v in seq]
    if depth is None:
        bounds=[tuple(obj.matrix_world@Vector(v)) for v in obj.bound_box]
        depth=geom.through(bounds,tuple(origin),tuple(z),margin)
    hs.require(math.isfinite(depth) and depth>0,'Expected positive depth')
    size=len(loop)
    verts=[]
    faces=[]
    for seq in ([outer,inner] if groove else [outer]):
        k=len(verts)
        for level in (-margin,depth):
            outline=floor if k and level==depth and floor is not None else seq
            verts.extend([p+level*z for p in ring(outline)])
        for i in range(size):
            a=k+i
            b=k+(i+1)%size
            face=(a,a+size,b+size,b)
            faces.append(face[::-1] if k else face)
    if groove:
        for i in range(size):
            j=(i+1)%size
            face=(i,j,j+2*size,i+2*size)
            faces.extend([face,tuple(t+size for t in reversed(face))])
    else:
        faces.extend([tuple(range(size)),tuple(reversed(range(size,2*size)))])
    report=suite._make(ctx,'MR_CutPreview',(verts,faces))
    if not report['passed']:
        return report
    tool=bpy.data.objects[report['operation']['object']]
    keep=False
    try:
        _reject_disjoint(obj,tool)
        if preview:
            tool.display_type='WIRE'
            tool.hide_render=True
            extra_mesh_delta._tag_preview(tool,obj)
            keep=True
        else:
            report=solids.boolean(ctx,obj,tool)
        report['operation'].update(kind='offset_cut' if groove else 'punch_direction',depth=depth,
                                   preview=preview,direction=tuple(z),target=target)
        return report
    finally:
        if not keep:
            _remove(tool)


def punch_direction(ctx,target,loop,depth=None,direction=None,margin=.0001,offset=0.,preview=False):
    return _cut(ctx,target,loop,depth,direction,margin,offset,0.,preview)


def offset_cut(ctx,target,loop,width,depth,offset=0.,margin=.0001,preview=False):
    hs.require(width>0,'Expected positive groove width')
    return _cut(ctx,target,loop,depth,None,margin,offset,width,preview)


def _plug_key(name):
    hs.require(isinstance(name,str) and name.strip() and len(name.encode())<=36,'Invalid insert name')
    return PLUG+name


def save_plug(ctx,source,name):
    obj=_mesh(ctx,source)
    mesh_trial.validate(obj)
    key=_plug_key(name)
    hs.require(key not in ctx.scene,'Insert name exists')
    report=geometry_gate.inspect(ctx,[obj],True)
    if report['passed']:
        mesh=obj.data.copy()
        mesh.use_fake_user=False
        ctx.scene[key]=mesh
        report['operation']=dict(kind='save_plug',name=name)
    return report


def plugs(ctx):
    entries={k[len(PLUG):]:len(ctx.scene[k].polygons) for k in ctx.scene.keys()
             if k.startswith(PLUG) and isinstance(ctx.scene[k],bpy.types.Mesh)}
    return _done('plugs',entries=entries)


def remove_plug(ctx,name):
    key=_plug_key(name)
    mesh=ctx.scene[key]
    hs.require(isinstance(mesh,bpy.types.Mesh),'Invalid insert')
    del ctx.scene[key]
    if not mesh.users:
        bpy.data.meshes.remove(mesh)
    return _done('remove_plug',name=name)


def insert_plug(ctx,target,name,face,scale=1.,twist=0.,sink=0.,mode='PLACE'):
    obj=_mesh(ctx,target)
    hs.require(mode in ('PLACE','UNION','DIFFERENCE') and 0<=face<len(obj.data.polygons),'Invalid face or insertion mode')
    hs.require(scale>0 and all(map(math.isfinite,(scale,twist,sink))),'Invalid transform')
    mesh=ctx.scene[_plug_key(name)]
    poly=obj.data.polygons[face]
    normal=(obj.matrix_world.to_3x3().inverted().transposed()@poly.normal).normalized()
    center=obj.matrix_world@poly.center-normal*sink
    transform=Matrix.Translation(center)@normal.to_track_quat('Z','Y').to_matrix().to_4x4()@Matrix.Rotation(twist,4,'Z')@Matrix.Scale(scale,4)
    temp=bpy.data.objects.new(name,mesh.copy())
    keep=False
    try:
        ctx.collection.objects.link(temp)
        temp.matrix_world=transform
        ctx.view_layer.update()
        if mode=='PLACE':
            r=geometry_gate.inspect(ctx,[temp],True)
            keep=r['passed']
            r['operation']=dict(object=temp.name)
        else:
            _reject_disjoint(obj,temp)
            r=solids.boolean(ctx,obj,temp,mode)
        r['operation'].update(kind='insert_plug',mode=mode,plug=name,target=target)
        return r
    finally:
        if not keep:
            _remove(temp)


def variable_bevel(ctx,target,faces,start_factor,end_factor,axis='X',passes=0,flip=False):
    obj=_mesh(ctx,target)
    hs.require(axis in ('X','Y','Z') and 0<min(start_factor,end_factor) and max(start_factor,end_factor)<=10 and 0<=passes<=50,'Invalid taper')
    def edit(bm):
        rows,normals,_=hs._checked(hs.patch(bm,faces),flip)
        rows.sort(key=lambda row:sum(v.co['XYZ'.index(axis)] for v in row))
        heights=[sum(v.co['XYZ'.index(axis)] for v in row)/len(row) for row in rows]
        span=heights[-1]-heights[0]
        hs.require(span>1e-8,'Choose a nonconstant axis')
        scales=geom.smooth([start_factor+(end_factor-start_factor)*(h-heights[0])/span for h in heights],passes)
        for row,s in zip(rows,scales):
            anchor=hs._apex(row,normals)
            for v in row:
                v.co=anchor+(v.co-anchor)*s
        return dict(kind='variable_bevel',factors=scales)
    return mesh_trial.trial(ctx,obj,edit,scope=[obj])


def mark_loop(ctx,target,edges,seam=True,sharp=True):
    obj=_mesh(ctx,target)
    def edit(bm):
        hs.require(edges and min(edges)>=0 and max(edges)<len(bm.edges),'Invalid edge selection')
        for i in edges:
            bm.edges[i].smooth=not sharp
            bm.edges[i].seam=seam
        return dict(kind='mark_loop',edges=edges)
    return mesh_trial.trial(ctx,obj,edit,scope=[obj])


def conform(ctx,target,source,vertices,amount=1.,limit=0.):
    from mathutils.bvhtree import BVHTree
    obj,ref=_mesh(ctx,target),_mesh(ctx,source)
    hs.require(0<amount<=1 and limit>=0 and obj!=ref,'Invalid projection')
    tree=BVHTree.FromPolygons([ref.matrix_world@v.co for v in ref.data.vertices],
                              [tuple(f.vertices) for f in ref.data.polygons])
    inverse=obj.matrix_world.inverted()
    def edit(bm):
        bm.verts.ensure_lookup_table()
        hs.require(vertices and min(vertices)>=0 and max(vertices)<len(bm.verts),'Invalid vertices')
        for i in set(vertices):
            v=bm.verts[i]
            q,_,_,d=tree.find_nearest(obj.matrix_world@v.co)
            hs.require(q is not None and (not limit or d<=limit),'No surface within limit')
            v.co=v.co.lerp(inverse@q,amount)
        return dict(kind='conform',source=source)
    return mesh_trial.trial(ctx,obj,edit,scope=[obj])


def transfer_stashes(ctx,target,source,names):
    obj,ref=_mesh(ctx,target),_mesh(ctx,source)
    mesh_trial.validate(obj)
    mesh_trial.validate(ref)
    hs.require(names and len(set(names))==len(names) and set(names)<=set(hs.snapshots(ref)) and
               not set(names)&set(hs.snapshots(obj)),'Missing or duplicate stash')
    matrix=obj.matrix_world.inverted()@ref.matrix_world
    for name in names:
        mesh=ref[hs.PREFIX+name].copy()
        mesh.transform(matrix)
        obj[hs.PREFIX+name]=mesh
    return _done('transfer_stashes',names=names)


TOOLS={fn.__name__:fn for fn in (wedge,punch_direction,offset_cut,save_plug,plugs,remove_plug,
      insert_plug,variable_bevel,mark_loop,conform,transfer_stashes)}


def punch_faces(ctx,target,faces,depth=None,direction=None,margin=.0001,preview=False,source=None):
    """Extrude a planar region, including separate islands and holes, along a world-space vector."""
    obj=_mesh(ctx,target)
    ref=_mesh(ctx,source) if source else obj
    mesh_trial.validate(obj)
    mesh_trial.validate(ref)
    polys=ref.data.polygons
    hs.require(faces and min(faces)>=0 and max(faces)<len(polys) and math.isfinite(margin) and margin>0,'Invalid faces or margin')
    region=[polys[i] for i in sorted(set(faces))]
    basis=ref.matrix_world.to_3x3().inverted().transposed()
    normal=(basis@region[0].normal).normalized()
    vec=Vector(direction).normalized() if direction is not None else -normal
    hs.require(vec.dot(normal)<-1e-4,'Direction must enter the surface')
    indices=sorted({v for f in region for v in f.vertices})
    hs.require(len(indices)<=2900,'Selection exceeds budget')
    index={v:i for i,v in enumerate(indices)}
    pts=[ref.matrix_world@ref.data.vertices[i].co for i in indices]
    hs.require(all((basis@f.normal).normalized().dot(normal)>.999999 for f in region)
               and max(abs((p-pts[0]).dot(normal)) for p in pts)<1e-5,'Faces must be coplanar and consistently oriented')
    if depth is None:
        # Oblique punches need more travel than the perpendicular slab thickness.
        gap=max((pts[0]-obj.matrix_world@Vector(q)).dot(normal) for q in obj.bound_box)
        depth=(gap+margin)/(-vec.dot(normal))
    hs.require(depth>0 and math.isfinite(depth),'Invalid depth')
    verts=[p+vec*d for d in (-margin,depth) for p in pts]
    count=len(pts)
    caps=[]
    boundary=set()
    for f in region:
        ring=[index[v] for v in f.vertices]
        caps.append(ring)
        caps.append([v+count for v in reversed(ring)])
        for a,b in zip(ring,ring[1:]+ring[:1]):
            if (b,a) in boundary:
                boundary.remove((b,a))
            else:
                hs.require((a,b) not in boundary,'Inconsistent region winding')
                boundary.add((a,b))
    caps.extend((a,a+count,b+count,b) for a,b in sorted(boundary))
    report=suite._make(ctx,'MR_FaceCutter',(verts,caps))
    if not report['passed']:
        return report
    tool=bpy.data.objects[report['operation']['object']]
    keep=False
    try:
        _reject_disjoint(obj,tool)
        if preview:
            tool.display_type='WIRE'
            tool.hide_render=True
            extra_mesh_delta._tag_preview(tool,obj)
            keep=True
        else:
            report=solids.boolean(ctx,obj,tool)
        report['operation'].update(kind='punch_faces',depth=depth,preview=preview,
                                    direction=tuple(vec),faces=sorted(set(faces)),target=target)
        return report
    finally:
        if not keep:
            _remove(tool)


def turn_corner(ctx,target,edge,clockwise=False):
    """Rotate a shared diagonal in the pair of adjacent faces."""
    obj=_mesh(ctx,target)
    def edit(bm):
        hs.require(0<=edge<len(bm.edges),'Missing edge')
        e=bm.edges[edge]
        hs.require(e.is_contiguous,'Need two consistently oriented faces')
        new=bmesh.ops.rotate_edges(bm,edges=[e],use_ccw=not clockwise)
        hs.require(new['edges'],'Could not rotate diagonal')
        return dict(kind='turn_corner',edge=edge,clockwise=clockwise)
    return mesh_trial.trial(ctx,obj,edit,scope=[obj])


def quad_corner(ctx,target,face,bias=0.,corner=0):
    """Replace a single triangle with a three-quad fan, splitting its shared edges."""
    obj=_mesh(ctx,target)
    hs.require(0<=corner<=2 and 0<=bias<.85,'Invalid corner bias')
    def edit(bm):
        hs.require(0<=face<len(bm.faces),'Missing face')
        f=bm.faces[face]
        hs.require(len(f.verts)==3,'Requires one triangular corner face')
        original=list(f.verts)
        center=f.calc_center_median().lerp(original[corner].co,bias)
        mids=[]
        for a,b in zip(original,original[1:]+original[:1]):
            edge=bm.edges.get((a,b))
            adjacent=[(nb,next(t for t in nb.verts if t not in (a,b))) for nb in edge.link_faces if nb!=f and len(nb.verts)==3]
            _,mid=bmesh.utils.edge_split(edge,a,.5)
            for neighbor,opposite in adjacent:
                bmesh.utils.face_split(neighbor,mid,opposite)
            mids.append(mid)
        # Split between two midpoints, then turn that cut into a radial fan.
        new,loop=bmesh.utils.face_split(f,mids[0],mids[1])
        _,hub=bmesh.utils.edge_split(loop.edge,mids[0],.5)
        hub.co=center
        left=next(part for part in (f,new) if mids[2] in part.verts)
        bmesh.utils.face_split(left,hub,mids[2])
        hs.require(len(hub.link_faces)==3 and all(len(part.verts)==4 for part in hub.link_faces),'Incomplete quad fan')
        return dict(kind='quad_corner',face=face,bias=bias,corner=corner)
    return mesh_trial.trial(ctx,obj,edit,scope=[obj])


def offset(ctx,target,face,distance):
    """Offset a selected simple planar face's boundary in its local plane."""
    obj=_mesh(ctx,target)
    def edit(bm):
        hs.require(0<=face<len(bm.faces) and distance!=0,'Invalid face or distance')
        f=bm.faces[face]
        ring=list(f.verts)
        origin=ring[0].co.copy()
        axis=(ring[1].co-origin).normalized()
        y=f.normal.cross(axis)
        hs.require(max(abs((v.co-origin).dot(f.normal)) for v in ring)<1e-5,'Non-planar boundary')
        pts=[((v.co-origin).dot(axis),(v.co-origin).dot(y)) for v in ring]
        coords=geom.offset(pts,distance)
        for v,(a,b) in zip(ring,coords):
            v.co=origin+axis*a+y*b
        return dict(kind='offset',face=face,distance=distance)
    return mesh_trial.trial(ctx,obj,edit,scope=[obj])


def duplicate_boolean(ctx,target,source,mode='DIFFERENCE'):
    obj,tool=_mesh(ctx,target),_mesh(ctx,source)
    mesh_trial.validate(obj)
    copy=bpy.data.objects.new(obj.name+'_CSG',obj.data.copy())
    keep=False
    try:
        ctx.collection.objects.link(copy)
        copy.matrix_world=obj.matrix_world
        ctx.view_layer.update()
        r=solids.boolean(ctx,copy,tool,mode)
        r['operation'].update(kind='duplicate_boolean',original=target)
        keep=r['passed']
        return r
    finally:
        if not keep:
            _remove(copy)


def make_unique(ctx,target):
    obj=_mesh(ctx,target)
    mesh_trial.validate(obj)
    shared=obj.data.users>1
    if shared:
        obj.data=obj.data.copy()
    return _done('make_unique',object=target,detached=shared)


TOOLS.update({fn.__name__:fn for fn in (punch_faces,turn_corner,quad_corner,offset,duplicate_boolean,make_unique)})




def mesh_select(ctx,target,mode='sharp',seed=None,angle=30.,count=4):
    """Select mesh components by edge angle, planar flood, loop, ring, or vertex valence."""
    obj=_mesh(ctx,target)
    hs.require(obj.mode=='OBJECT' and obj.is_editable and obj.data.users==1,'Selection requires local single-user mesh')
    bm=bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.normal_update()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        selected=set()
        domain='edges'
        if mode=='valence':
            domain='vertices'
            selected={v for v in bm.verts if len(v.link_edges)==count}
        elif mode=='sides':
            domain='polygons'
            selected={f for f in bm.faces if len(f.verts)==count}
        elif mode=='sharp':
            selected={e for e in bm.edges if e.is_manifold and e.calc_face_angle()>math.radians(angle)}
        elif mode=='boundary':
            selected={e for e in bm.edges if e.is_boundary}
        elif mode in ('loop','ring'):
            hs.require(isinstance(seed,int) and 0<=seed<len(bm.edges),'Invalid edge seed')
            queue=[bm.edges[seed]]
            while queue:
                edge=queue.pop()
                if edge in selected:
                    continue
                selected.add(edge)
                if mode=='ring':
                    queue.extend(e for f in edge.link_faces if len(f.edges)==4 for e in f.edges if not set(e.verts)&set(edge.verts))
                else:
                    for v in edge.verts:
                        if len(v.link_edges)==4:
                            queue.extend(e for e in v.link_edges if e!=edge and not set(e.link_faces)&set(edge.link_faces))
        elif mode in ('planar','linked'):
            domain='polygons'
            hs.require(isinstance(seed,int) and 0<=seed<len(bm.faces),'Invalid face seed')
            start=bm.faces[seed]
            queue=[start]
            while queue:
                f=queue.pop()
                if f in selected:
                    continue
                selected.add(f)
                queue.extend(n for e in f.edges for n in e.link_faces
                             if mode=='linked' or start.normal.dot(n.normal)>=math.cos(math.radians(angle))-1e-7)
        else:
            raise ValueError('Unknown selection mode')
        ids=sorted(item.index for item in selected)
    finally:
        bm.free()
    for elements in (obj.data.polygons,obj.data.edges,obj.data.vertices):
        for item in elements:
            item.select=False
    for i in ids:
        item=getattr(obj.data,domain)[i]
        item.select=True
        if domain!='vertices':
            for idx in item.vertices:
                obj.data.vertices[idx].select=True
        if domain=='polygons':
            for idx in item.loop_indices:
                obj.data.edges[obj.data.loops[idx].edge_index].select=True
    obj.data.update()
    return _done('mesh_select',domain=domain,indices=ids,mode=mode)


def real_mirror(ctx,target,axis='X',pivot=0.,uv_offset=(0.,0.),custom_normals=True):
    """Reflect an independent object across a world-axis plane using mesh data."""
    obj=_mesh(ctx,target)
    mesh_trial.validate(obj)
    hs.require(axis in ('X','Y','Z') and math.isfinite(pivot),'Invalid reflection plane')
    k='XYZ'.index(axis)
    mirror=Matrix.Identity(4)
    mirror[k][k]=-1.
    mirror[k][3]=2*pivot
    mat=obj.matrix_world
    local=mat.inverted()@mirror@mat
    copy=bpy.data.objects.new(obj.name+'_reflected',obj.data.copy())
    keep=False
    try:
        normals={}
        if custom_normals and obj.data.has_custom_normals:
            normal_matrix=local.to_3x3().inverted().transposed()
            normals={(p.index,obj.data.loops[i].vertex_index):(normal_matrix@obj.data.corner_normals[i].vector).normalized()
                     for p in obj.data.polygons for i in p.loop_indices}
        copy.data.transform(local)
        copy.data.flip_normals()
        if normals:
            copy.data.normals_split_custom_set([normals[p.index,copy.data.loops[i].vertex_index]
                                                for p in copy.data.polygons for i in p.loop_indices])
        if len(uv_offset)!=2 or not all(map(math.isfinite,uv_offset)):
            raise ValueError('Invalid UV offset')
        for layer in copy.data.uv_layers:
            for entry in layer.data:
                entry.uv+=Vector(uv_offset)
        copy.data.update()
        ctx.collection.objects.link(copy)
        copy.matrix_world=mat
        ctx.view_layer.update()
        r=geometry_gate.inspect(ctx,[copy],True)
        r['operation']=dict(kind='real_mirror',object=copy.name,axis=axis,pivot=pivot)
        keep=r['passed']
        return r
    finally:
        if not keep:
            _remove(copy)


def validate_plug(ctx,name):
    mesh=ctx.scene[_plug_key(name)]
    hs.require(isinstance(mesh,bpy.types.Mesh),'Invalid insert')
    tool=bpy.data.objects.new('MR_InsertCheck',mesh)
    try:
        ctx.collection.objects.link(tool)
        ctx.view_layer.update()
        r=geometry_gate.inspect(ctx,[tool],True)
        r['operation']=dict(kind='validate_plug',name=name)
        return r
    finally:
        bpy.data.objects.remove(tool,do_unlink=True)


TOOLS.update({fn.__name__:fn for fn in (mesh_select,real_mirror,validate_plug)})


def live_boolean(ctx,target,source,mode='DIFFERENCE',solver='EXACT',use_self=False,hole_tolerant=False):
    obj=_mesh(ctx,target)
    tool=_mesh(ctx,source)
    hs.require(obj!=tool and obj.is_editable and mode in ('DIFFERENCE','UNION','INTERSECT'),'Invalid Boolean pair')
    hs.require(not tool.modifiers and not tool.parent and not tool.constraints,'Use a static, independent cutter')
    _reject_disjoint(obj,tool)
    modifier=obj.modifiers.new('MR Boolean','BOOLEAN')
    keep=False
    try:
        modifier.solver=solver
        if use_self or hole_tolerant:
            hs.require(solver=='EXACT','Self and hole handling require EXACT')
            modifier.use_self=use_self
            modifier.use_hole_tolerant=hole_tolerant
        modifier.operation=mode
        modifier.object=tool
        ctx.view_layer.update()
        report=geometry_gate.inspect(ctx,[obj],True)
        report['operation']=dict(kind='live_boolean',object=obj.name,modifier=modifier.name,mode=mode,source=source)
        keep=report['passed']
        return report
    finally:
        if not keep:
            obj.modifiers.remove(modifier)
            ctx.view_layer.update()


def bake_boolean(ctx,target):
    """Materialize evaluated Boolean-only stack into a new independent mesh."""
    obj=_mesh(ctx,target)
    hs.require(obj.modifiers and all(m.type=='BOOLEAN' and m.show_viewport and m.object for m in obj.modifiers),'Requires active object Boolean stack')
    deps=ctx.evaluated_depsgraph_get()
    data=bpy.data.meshes.new_from_object(obj.evaluated_get(deps),preserve_all_data_layers=True,depsgraph=deps)
    copy=bpy.data.objects.new(obj.name+'_Applied',data)
    keep=False
    try:
        ctx.collection.objects.link(copy)
        copy.matrix_world=obj.matrix_world
        ctx.view_layer.update()
        report=geometry_gate.inspect(ctx,[copy],True)
        report['operation']=dict(kind='bake_boolean',source=target,object=copy.name)
        keep=report['passed']
        return report
    finally:
        if not keep:
            _remove(copy)


def normal_straighten(ctx,target,faces,axis='Z',closed=True):
    """Project selected corner normals perpendicular to a local axis."""
    obj=_mesh(ctx,target)
    hs.require(axis in ('X','Y','Z') and faces and min(faces)>=0 and max(faces)<len(obj.data.polygons),'Invalid face selection')
    def change(mesh):
        vectors=[n.vector.copy() for n in mesh.corner_normals]
        for i in set(faces):
            f=mesh.polygons[i]
            f.use_smooth=True
            for j in f.loop_indices:
                v=vectors[j]
                v['XYZ'.index(axis)]=0
                hs.require(v.length>1e-6,'Normal parallel to axis')
                v.normalize()
        mesh.normals_split_custom_set(vectors)
        mesh.update()
        return dict(kind='normal_straighten',axis=axis,faces=faces)
    return mesh_trial.edit_copy(ctx,obj,change,closed,scope=[obj])


def stash(ctx,target,action='list',name=None):
    obj=_mesh(ctx,target)
    hs.require(action in ('list','save','restore','drop'),'Unknown stash action')
    if action!='list':
        hs.require(isinstance(name,str) and bool(name.strip()),'Missing stash name')
        hs.snapshot(obj,name,action)
    return _done('stash',object=target,method=action,entries=hs.snapshots(obj))


def chamfer(ctx,target,edges,width):
    """Make a one-segment bevel on a manifold edge set."""
    return mesh_trial.bevel(ctx,_mesh(ctx,target),edges,width,1)


TOOLS.update({fn.__name__:fn for fn in (live_boolean,bake_boolean,normal_straighten,stash,chamfer)})


from . import extra_mesh_delta
TOOLS.update(extra_mesh_delta.TOOLS)


from .extra_mesh_punch import punch_sweep
TOOLS['punch_sweep']=punch_sweep

from . import mesh_ops_rows
TOOLS.update(mesh_ops_rows.TOOLS)

from . import extra_mesh_band
TOOLS.update(extra_mesh_band.TOOLS)

from . import extra_mesh_detail
TOOLS.update(extra_mesh_detail.TOOLS)

from . import extra_mesh_library
TOOLS.update(extra_mesh_library.TOOLS)

from . import extra_mesh_normal
TOOLS.update(extra_mesh_normal.TOOLS)

from . import extra_mesh_refine
TOOLS.update(extra_mesh_refine.TOOLS)
