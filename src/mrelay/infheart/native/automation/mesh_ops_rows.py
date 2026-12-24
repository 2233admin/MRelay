# SPDX-License-Identifier: GPL-3.0-only
"""Independent row-level mesh operations, routed through the existing static-mesh gate."""
import math
import json
import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from . import mesh_trial, hard_surface as hs, geometry_gate, suite, extra_mesh as xm
from .hard_surface import require


def trace_edges(ctx,target,edge,min_angle=150.,limit=100,reverse=False,both=True):
    """Trace through high-valence junctions by minimum interior angle."""
    obj=xm._mesh(ctx,target)
    mesh=obj.data
    require(obj.mode=='OBJECT' and obj.is_editable and mesh.users==1,'Use an independent object')
    require(0<=edge<len(mesh.edges) and 0<=min_angle<=180 and 1<=limit<=100000,'Invalid trace parameters')
    links=[[] for _ in mesh.vertices]
    for e in mesh.edges:
        i,j=e.vertices
        links[i].append((j,e.index))
        links[j].append((i,e.index))
    a,b=mesh.edges[edge].vertices
    if reverse:a,b=b,a
    selected=[edge]
    visited={a,b}
    def extend(prev,cur):
        while len(selected)<limit:
            incoming=mesh.vertices[prev].co-mesh.vertices[cur].co
            candidates=[(incoming.angle(mesh.vertices[k].co-mesh.vertices[cur].co,0.),-eid,k)
                        for k,eid in links[cur] if k not in visited]
            if not candidates:break
            angle,neg,nxt=max(candidates)
            if math.degrees(angle)+1e-5<min_angle:break
            visited.add(nxt)
            selected.append(-neg)
            prev,cur=cur,nxt
    extend(a,b)
    if both:extend(b,a)
    for f in mesh.polygons:f.select=False
    for v in mesh.vertices:v.select=v.index in visited
    chosen=set(selected)
    for e in mesh.edges:e.select=e.index in chosen
    mesh.update()
    return xm._done('trace_edges',indices=selected)


def _resample(points,n):
    coords=[Vector(p) for p in points]
    require(len(coords)>1 and all(len(p)==3 for p in coords),'Use 3D rails')
    arclength=[0.]
    for p,q in zip(coords,coords[1:]):
        length=(q-p).length
        require(length>1e-9,'Zero rail segment')
        arclength.append(arclength[-1]+length)
    out=[tuple(coords[0])]
    k=1
    for i in range(1,n):
        d=arclength[-1]*i/n
        while d>arclength[k]:k+=1
        out.append(tuple(coords[k-1].lerp(coords[k],(d-arclength[k-1])/(arclength[k]-arclength[k-1]))))
    return out+[tuple(coords[-1])]


def quick_patch(ctx,bottom,top,left,right,subdivisions=4,offset=0.):
    """Resample four unequal rails and offset a Coons patch along local normals."""
    require(isinstance(subdivisions,int) and 1<=subdivisions<=77 and math.isfinite(offset),'Invalid patch dimensions')
    from .kernels.patch import patch
    verts,faces=patch(*[_resample(r,subdivisions) for r in (bottom,top,left,right)])
    if offset:
        pts=list(map(Vector,verts))
        normals=[Vector() for p in pts]
        for a,b,c,d in faces:
            normal=(pts[c]-pts[a]).cross(pts[d]-pts[b])
            for idx in (a,b,c,d):normals[idx]+=normal
        require(all(v.length>1e-8 for v in normals),'Invalid patch normal')
        verts=[tuple(p+v.normalized()*offset) for p,v in zip(pts,normals)]
    return suite._make(ctx,'QuickPatch',(verts,faces),False)


def _cast(tree,pt,normal,limit):
    hits=[tree.ray_cast(pt,axis,limit) for axis in (normal,-normal)]
    good=[hit for hit in hits if hit[0] is not None]
    require(good,'Projection missed surface')
    return min(good,key=lambda hit:hit[3])


def wrap_surface(ctx,target,source,vertices,mode='ray',amount=1.,offset=0.,limit=1e6,closed=True):
    obj=xm._mesh(ctx,target)
    ref=xm._mesh(ctx,source)
    require(mode in ('ray','nearest','vertex') and obj!=ref and 0<amount<=1 and 0<limit<1e12 and math.isfinite(offset),'Invalid wrap')
    dg=ctx.evaluated_depsgraph_get()
    eval_obj=ref.evaluated_get(dg)
    data=eval_obj.data
    coords=[eval_obj.matrix_world@v.co for v in data.vertices]
    tree=BVHTree.FromPolygons(coords,[tuple(p.vertices) for p in data.polygons])
    if mode=='vertex':
        from mathutils.kdtree import KDTree
        kd=KDTree(len(coords))
        for i,p in enumerate(coords):kd.insert(p,i)
        kd.balance()
        m=eval_obj.matrix_world.to_3x3().inverted().transposed()
        normals=[(m@v.normal).normalized() for v in data.vertices]
    inv=obj.matrix_world.inverted()
    def edit(bm):
        bm.verts.ensure_lookup_table()
        require(vertices and 0<=min(vertices) and max(vertices)<len(bm.verts),'Invalid vertices')
        for i in sorted(set(vertices)):
            v=bm.verts[i]
            p=obj.matrix_world@v.co
            if mode=='ray':
                hit,n,_,_=_cast(tree,p,(inv.to_3x3().transposed()@v.normal).normalized(),limit)
            elif mode=='nearest':
                hit,n,_,_=tree.find_nearest(p,limit)
                require(hit is not None,'Missing nearest point')
            else:
                hit,index,d=kd.find(p)
                require(hit is not None and d<=limit,'Missing nearest vertex')
                n=normals[index]
            v.co=v.co.lerp(inv@(hit+n*offset),amount)
        return dict(kind='wrap_surface',method=mode,source=source)
    return mesh_trial.trial(ctx,obj,edit,closed,scope=[obj])


def _bridge_insert(ctx,obj,insert,face,cap):
    def edit(bm,cap=cap):
        bm.faces.ensure_lookup_table()
        base=bm.faces[face]
        original=set(bm.verts)
        count=len(bm.faces)
        bm.from_mesh(insert.data)
        bm.faces.ensure_lookup_table()
        transform=obj.matrix_world.inverted()@insert.matrix_world
        bmesh.ops.transform(bm,matrix=transform,verts=[v for v in bm.verts if v not in original])
        bm.normal_update()
        added=list(bm.faces)[count:]
        if cap is None:
            cap=min(range(len(added)),key=lambda i:(added[i].normal.dot(base.normal),-added[i].calc_area()))
        require(isinstance(cap,int) and 0<=cap<len(added),'Invalid insert cap')
        bottom=added[cap]
        require(bottom.normal.dot(base.normal)<-.5,'Select a cap facing the target')
        edges=list(base.edges)+list(bottom.edges)
        require(all(e.is_contiguous for e in edges),'Both caps must be manifold')
        material=base.material_index
        for f in added:
            f.material_index=material
        bmesh.ops.delete(bm,geom=[base,bottom],context='FACES_ONLY')
        result=bmesh.ops.bridge_loops(bm,edges=edges)
        bm.normal_update()
        require(result['faces'] and all(e.is_contiguous for e in edges),'Bridge left open edges')
        for f in result['faces']:
            require(f.calc_area()>1e-10,'Degenerate bridge')
            f.material_index=material
        return dict(kind='conform_plug',cap=cap,bridge_faces=len(result['faces']))
    return mesh_trial.trial(ctx,obj,edit,scope=[obj])


def conform_plug(ctx,target,name,face,scale=1.,twist=0.,sink=0.,falloff=0.,limit=1e4,mode='PLACE',cap=None):
    """Deform an insert along its axis, preserving its local height profile."""
    from . import solids
    obj=xm._mesh(ctx,target)
    require(mode in ('PLACE','UNION','DIFFERENCE','BRIDGE') and 0<=falloff<=1 and limit>0,'Invalid insertion options')
    r=xm.insert_plug(ctx,target,name,face,scale,twist,sink,'PLACE')
    if not r['passed']:return r
    temp=bpy.data.objects[r['operation']['object']]
    keep=False
    try:
        tree=BVHTree.FromPolygons([obj.matrix_world@v.co for v in obj.data.vertices],[tuple(f.vertices) for f in obj.data.polygons])
        axis=temp.matrix_world.to_3x3().col[2].normalized()
        inv=temp.matrix_world.inverted()
        extent=max(abs(v.co.z) for v in temp.data.vertices) or 1.
        for v in temp.data.vertices:
            pt=temp.matrix_world@Vector((v.co.x,v.co.y,0))+axis*sink
            hit,_,_,_=_cast(tree,pt,axis,limit)
            weight=1.-falloff*abs(v.co.z)/extent
            v.co+=inv.to_3x3()@((hit-pt)*weight)
        temp.data.update()
        ctx.view_layer.update()
        r=geometry_gate.inspect(ctx,[temp],True)
        if r['passed'] and mode=='BRIDGE':
            r=_bridge_insert(ctx,obj,temp,face,cap)
            r['operation'].update(mode=mode,object=obj.name)
            return r
        if r['passed'] and mode!='PLACE':
            r=solids.boolean(ctx,obj,temp,mode)
        keep=r['passed'] and mode=='PLACE'
        r['operation']=dict(kind='conform_plug',mode=mode,object=temp.name if keep else obj.name)
        return r
    finally:
        if not keep:xm._remove(temp)


def stash_slot(ctx,target,index,action='swap'):
    obj=xm._mesh(ctx,target)
    mesh_trial.validate(obj)
    names=list(hs.snapshots(obj))
    require(isinstance(index,int) and 0<=index<len(names),'Invalid stash index')
    name=names[index]
    if action=='swap':
        k=hs.PREFIX+name
        current=obj.data
        obj.data=obj[k].copy()
        old=obj[k]
        obj[k]=current.copy() if current.users else current
        if not old.users:bpy.data.meshes.remove(old)
    elif action in ('drop','restore'):hs.snapshot(obj,name,action)
    else:raise ValueError('Invalid stash action')
    return xm._done('stash_slot',slot=index,name=name,method=action)


def plug_entry(ctx,library,name,action='info',target=None,face=None,scale=1.,twist=0.,sink=0.,mode='PLACE'):
    catalogs=json.loads(ctx.scene.get('_mr_insert_catalogs','{}'))
    require(library in catalogs and name in catalogs[library],'Insert not present in library')
    key=xm._plug_key(name)
    require(key in ctx.scene,'Stale insert')
    if action=='info':
        return xm._done('plug_entry',name=name,library=library,props=json.loads(ctx.scene[key].get('mr_insert_info','{}')))
    if action=='insert':
        return xm.insert_plug(ctx,target,name,face,scale,twist,sink,mode)
    if action=='detach':
        catalogs[library].remove(name)
    elif action=='delete':
        xm.remove_plug(ctx,name)
        for entries in catalogs.values():
            if name in entries:entries.remove(name)
    else:raise ValueError('Invalid library action')
    ctx.scene['_mr_insert_catalogs']=json.dumps(catalogs)
    return xm._done('plug_entry',name=name,library=library,method=action)


def edge_flags(ctx,target,edges,clear=False,sharp=True,seam=False,weight=1.):
    obj=xm._mesh(ctx,target)
    require(0<=weight<=1,'Expected unit weight')
    def change(mesh):
        require(edges and min(edges)>=0 and max(edges)<len(mesh.edges),'Invalid edges')
        layer=mesh.attributes.get('bevel_weight_edge') or mesh.attributes.new('bevel_weight_edge','FLOAT','EDGE')
        for i in edges:
            mesh.edges[i].use_edge_sharp=sharp and not clear
            mesh.edges[i].use_seam=seam and not clear
            layer.data[i].value=0. if clear else weight
        mesh.update()
        return dict(kind='edge_flags',count=len(set(edges)))
    return mesh_trial.edit_copy(ctx,obj,change,scope=[obj])


def flatten_region(ctx,target,faces,mode='average',dissolve=False,closed=True):
    obj=xm._mesh(ctx,target)
    require(mode in ('average','first'),'Unknown plane')
    def edit(bm):
        selected=hs.patch(bm,faces)
        verts={v for f in selected for v in f.verts}
        if mode=='first':
            plane=bm.faces[faces[0]]
            normal=plane.normal.copy()
            center=plane.calc_center_median()
        else:
            normal=sum((f.normal*f.calc_area() for f in selected),Vector()).normalized()
            center=sum((v.co for v in verts),Vector())/len(verts)
        require(normal.length>.99,'No stable plane')
        for v in verts:v.co-=normal*(v.co-center).dot(normal)
        if dissolve:
            edges=[e for e in bm.edges if e.is_contiguous and not e.seam and all(f in selected for f in e.link_faces) and
                   len({f.material_index for f in e.link_faces})==1]
            require(edges,'No interior edges')
            bmesh.ops.dissolve_edges(bm,edges=edges,use_verts=False)
        return dict(kind='flatten_region',method=mode,dissolve=dissolve)
    return mesh_trial.trial(ctx,obj,edit,closed,scope=[obj])


TOOLS={fn.__name__:fn for fn in (trace_edges,quick_patch,wrap_surface,conform_plug,stash_slot,plug_entry,edge_flags,flatten_region)}

def stitch_patch(ctx,target,bottom,top,left,right,subdivisions=1,offset=0.,closed=True):
    """Weld a four-sided opening in place, splitting existing rim edges where needed."""
    from .kernels.patch import patch
    from fractions import Fraction
    obj=xm._mesh(ctx,target)
    require(type(subdivisions)==int and 1<=subdivisions<=77 and math.isfinite(offset),'Check patch settings')
    def edit(bm):
        bm.verts.ensure_lookup_table()
        B,T,L,R=bottom,top,left,right
        for ids in (B,T,L,R):
            require(2<=len(ids)<=128 and min(ids)>=0 and max(ids)<len(bm.verts),'Invalid boundary IDs')
        require((B[0],B[-1],T[0],T[-1])==(L[0],R[0],L[-1],R[-1]),'Corners must meet')
        rim=list(B[:-1])+list(R[:-1])+list(reversed(T[1:]))+list(reversed(L[1:]))
        require(len(set(rim))==len(rim),'Boundary must be simple')
        lookup={i:bm.verts[i] for i in rim}
        for a,b in zip(rim,rim[1:]+rim[:1]):
            edge=bm.edges.get((lookup[a],lookup[b]))
            require(edge and edge.is_boundary,'All sides must be boundary edges')
        def knots(one,two):
            return sorted({Fraction(i,n) for n in (len(one)-1,len(two)-1,subdivisions) for i in range(n+1)})
        u,v=knots(B,T),knots(L,R)
        require((len(u)-1)*(len(v)-1)<6000,'Patch exceeds triangle limit')
        def split(ids,params):
            out=[lookup[ids[0]]]
            n=len(ids)-1
            for j in range(1,len(params)):
                t=params[j]*n
                if t.denominator==1:
                    out.append(lookup[ids[int(t)]])
                    continue
                upper=int(t)+1
                prev=params[j-1]*n
                a,b=out[-1],lookup[ids[upper]]
                edge=bm.edges.get((a,b))
                _,new=bmesh.utils.edge_split(edge,a,float((t-prev)/(upper-prev)))
                out.append(new)
            return out
        rails=split(B,u),split(T,u),split(L,v),split(R,v)
        coords,faces=patch(*[[tuple(v.co) for v in side] for side in rails])
        nu,nv=len(u),len(v)
        verts=[]
        for i,pt in enumerate(coords):
            y,x=divmod(i,nu)
            if y==0:vertex=rails[0][x]
            elif y==nv-1:vertex=rails[1][x]
            elif x==0:vertex=rails[2][y]
            elif x==nu-1:vertex=rails[3][y]
            else:vertex=bm.verts.new(pt)
            verts.append(vertex)
        seed=bm.edges.get((verts[0],verts[1]))
        reference=seed.link_faces[0]
        reverse=any(link.vert==verts[0] and link.link_loop_next.vert==verts[1] for link in reference.loops)
        # Extend a continuous UV rim. Split islands get their own normalized chart.
        charts=[]
        extended=[]
        for name in bm.loops.layers.uv.keys():
            layer=bm.loops.layers.uv[name]
            samples={}
            continuous=True
            for side in rails:
                for a,b in zip(side,side[1:]):
                    edge=bm.edges.get((a,b))
                    loop=edge.link_loops[0]
                    for point in (loop,loop.link_loop_next):
                        uv=point[layer].uv.copy()
                        previous=samples.setdefault(point.vert,uv)
                        if (previous-uv).length>1e-6:
                            continuous=False
            if continuous:
                uv_points,_=patch(*[[(samples[v].x,samples[v].y,0.) for v in side] for side in rails])
                values=[p[:2] for p in uv_points]
                def area(a,b,c):
                    ax,ay=values[a]
                    bx,by=values[b]
                    cx,cy=values[c]
                    return (bx-ax)*(cy-ay)-(by-ay)*(cx-ax)
                signs=[x for a,b,c,d in faces for x in (area(a,b,c),area(a,c,d))]
                continuous=min(signs)>1e-12 or max(signs)<-1e-12
            if continuous:
                extended.append(name)
            else:
                values=[(float(x),float(y)) for y in v for x in u]
            charts.append((layer,dict(zip(verts,values))))
        created=[]
        for face in faces:
            f=bm.faces.new([verts[i] for i in (face[::-1] if reverse else face)])
            f.material_index=reference.material_index
            f.smooth=reference.smooth
            for layer,chart in charts:
                for loop in f.loops:
                    loop[layer].uv=chart[loop.vert]
            created.append(f)
        bm.normal_update()
        if offset:
            moves=[]
            for y in range(1,nv-1):
                for x in range(1,nu-1):
                    vert=verts[y*nu+x]
                    moves.append((vert,vert.normal.copy()*offset*math.sin(math.pi*x/(nu-1))*math.sin(math.pi*y/(nv-1))))
            for vert,d in moves:vert.co+=d
        require(all(e.is_contiguous for f in created for e in f.edges),'Patch winding or rim mismatch')
        return dict(kind='stitch_patch',quads=len(created),grid=[nu,nv],uv_extended=extended,uv_isolated=len(charts)-len(extended))
    return mesh_trial.trial(ctx,obj,edit,closed,scope=[obj])


TOOLS['stitch_patch']=stitch_patch
