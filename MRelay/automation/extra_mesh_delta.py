# SPDX-License-Identifier: GPL-3.0-only
"""Arc-length fillets and conservative topology repair, using local mesh coordinates."""
from math import acos, cos, sin, tan, pi, isfinite, dist, floor
from itertools import product
from mathutils import Vector
import bpy, bmesh
from . import mesh_trial,hard_surface as hs,extra_mesh_assets as assets


def _order(rows, rails, start):
    lookup={v:i for i,row in enumerate(rows) for v in row}
    adj={i:set() for i in range(len(rows))}
    for edge in rails:
        a,b=(lookup[v] for v in edge.verts)
        adj[a].add(b)
        adj[b].add(a)
    ends=[i for i,n in adj.items() if len(n)==1]
    hs.require(len(ends) in (0,2) and all(1<=len(n)<=2 for n in adj.values()),'Need an unbranched band')
    cyclic=not ends
    if cyclic:
        ends=list(adj)
    if start is None:
        seed=min(ends,key=lambda i:min(v.index for v in rows[i]))
    else:
        hs.require(lookup.get(start) in ends,'Choose a vertex from an end cross section')
        seed=lookup[start]
    order=[seed]
    seen={seed}
    while True:
        more=adj[order[-1]]-seen
        if not more:
            break
        order.append(min(more))
        seen.add(order[-1])
    hs.require(len(order)==len(rows),'Disconnected band')
    return order,cyclic


def _arc(a,apex,b,radius,n):
    if radius==0:
        return [apex.copy() for _ in range(n+1)]
    u,v=(a-apex).normalized(),(b-apex).normalized()
    hs.require(abs(u.dot(v))<.999999 and min(u.length,v.length)>.99,'Invalid tangent rays')
    theta=acos(u.dot(v))
    center=apex+(u+v).normalized()*(radius/sin(theta/2))
    length=radius/tan(theta/2)
    x=(apex+u*length-center).normalized()
    y=x.cross(u.cross(v).normalized())
    step=(pi-theta)/n
    return [center+radius*(cos(i*step)*x+sin(i*step)*y) for i in range(n+1)]


def _radii(apices,order,r0,r1,easing,cyclic):
    radii=[r0]*len(apices)
    if r0==r1:
        return radii
    lengths=[0.]
    for a,b in zip(order,order[1:]):
        lengths.append(lengths[-1]+(apices[b]-apices[a]).length)
    hs.require(lengths[-1]>1e-8,'Zero-length band')
    total=lengths[-1]+((apices[order[0]]-apices[order[-1]]).length if cyclic else 0.)
    for i,d in zip(order,lengths):
        t=d/total
        if cyclic:
            t=1-abs(2*t-1)
        if easing=='smoothstep':
            t=t*t*(3-2*t)
        radii[i]=r0+(r1-r0)*t
    if not cyclic:
        radii[order[-1]]=r1
    return radii


def variable_fillet(ctx,target,faces,start_radius,end_radius=None,segments=6,start_vertex=None,
                    easing='smoothstep',flip=False):
    """Rebuild a chamfer or segmented quad strip using tangent circular sections."""
    from .extra_mesh import _mesh
    obj=_mesh(ctx,target)
    r0=start_radius
    r1=r0 if end_radius is None else end_radius
    hs.require(all(isfinite(r) and r>=0 for r in (r0,r1)) and max(r0,r1)>0,'Invalid radii')
    hs.require(isinstance(segments,int) and 2<=segments<=32 and easing in ('linear','smoothstep'),'Invalid sampling')
    def edit(bm):
        bm.verts.ensure_lookup_table()
        if start_vertex is not None:
            hs.require(isinstance(start_vertex,int) and 0<=start_vertex<len(bm.verts),'Invalid start vertex')
        start=bm.verts[start_vertex] if start_vertex is not None else None
        region=hs.patch(bm,faces)
        rows,normals,rails=hs._checked(region,flip)
        order,cyclic=_order(rows,rails,start)
        hs.require(not cyclic or min(r0,r1)>0,'Zero radius on a cycle would create a pinch point')
        if len(rows[0])>2:
            region,rows,normals,rails=hs._flatten(bm,region,flip)
        hs.require(len(region)*segments<6000,'Triangle budget exceeded')
        apices=[hs._apex(row,normals) for row in rows]
        radii=_radii(apices,order,r0,r1,easing,cyclic)
        samples=[_arc(a.co,p,b.co,r,segments) for (a,b),p,r in zip(rows,apices,radii)]
        # Reject an offset that would cross a neighbouring support vertex.
        footprint={v for row in rows for v in row}
        for (a,b),apex,pts in zip(rows,apices,samples):
            for v,p in ((a,pts[0]),(b,pts[-1])):
                axis=(v.co-apex).normalized()
                for edge in v.link_edges:
                    other=edge.other_vert(v)
                    if other not in footprint:
                        distance=(other.co-apex).dot(axis)
                        if distance>(v.co-apex).length+1e-6:
                            hs.require((p-apex).length<distance-1e-6,'Fillet exceeds the support')
        spans={f:tuple(edge.verts) for edge in rails for f in edge.link_faces if f in region}
        hs.require(set(spans)==region,'Missing support edges')
        chains={}
        for a,b in rows:
            verts=[a]
            for j in range(1,segments):
                edge=bm.edges.get((verts[-1],b))
                _,mid=bmesh.utils.edge_split(edge,verts[-1],1/(segments-j+1))
                verts.append(mid)
            verts.append(b)
            chains[a]=verts
            chains[b]=verts[::-1]
        for a,b in spans.values():
            for u,v in zip(chains[a][1:-1],chains[b][1:-1]):
                common=set(u.link_faces)&set(v.link_faces)
                hs.require(len(common)==1,'Ambiguous cross-section span')
                f=common.pop()
                sub,_=bmesh.utils.face_split(f,u,v)
                sub.smooth=f.smooth=True
        merge={}
        for (a,b),points,r in zip(rows,samples,radii):
            for v,point in zip(chains[a],points):
                v.co=point
            if r==0:
                merge.update({v:a for v in chains[a][1:]})
        if merge:
            bmesh.ops.weld_verts(bm,targetmap=merge)
        return dict(kind='variable_fillet',radii=[radii[i] for i in order],
                    segments=segments,cyclic=cyclic,washout=bool(merge),easing=easing)
    return mesh_trial.trial(ctx,obj,edit,scope=[obj])


def weld_near(ctx,target,vertices,tolerance=.0001,closed=True):
    """Only weld selected vertices to previous representatives within a Euclidean threshold."""
    from .extra_mesh import _mesh
    obj=_mesh(ctx,target)
    hs.require(isfinite(tolerance) and tolerance>0,'Expected positive weld tolerance')
    def edit(bm):
        bm.verts.ensure_lookup_table()
        hs.require(vertices and min(vertices)>=0 and max(vertices)<len(bm.verts),'Invalid vertex ids')
        mapping={}
        grid={}
        for idx in sorted(set(vertices)):
            v=bm.verts[idx]
            cell=tuple(floor(c/tolerance) for c in v.co)
            candidates=(u for shift in product((-1,0,1),repeat=3)
                        for u in grid.get(tuple(a+b for a,b in zip(cell,shift)),()))
            nearest=min((u for u in candidates if dist(u.co,v.co)<=tolerance),
                        key=lambda u:(dist(u.co,v.co),u.index),default=None)
            if nearest is None:
                grid.setdefault(cell,[]).append(v)
            else:
                mapping[v]=nearest
        hs.require(mapping,'No matching vertices')
        pairs=[(a.index,b.index) for a,b in mapping.items()]
        bmesh.ops.weld_verts(bm,targetmap=mapping)
        return dict(kind='weld_near',pairs=pairs)
    return mesh_trial.trial(ctx,obj,edit,closed,scope=[obj])


TOOLS={fn.__name__:fn for fn in (variable_fillet,weld_near)}


def _signature(obj):
    import hashlib
    coords=[tuple(v.co) for v in obj.data.vertices]
    faces=[tuple(p.vertices) for p in obj.data.polygons]
    matrix=[tuple(row) for row in obj.matrix_world]
    return hashlib.sha256(repr((obj.session_uid,matrix,coords,faces)).encode()).hexdigest()


def _tag_preview(tool,obj):
    tool['_mr_preview_target']=obj.name
    tool['_mr_preview_origin']=_signature(obj)
    tool['_mr_preview_state']=_signature(tool)


def finish_preview(ctx,source,action='cancel'):
    """Only consume the original preview tool in the same session, never a copy."""
    from . import extra_mesh as xm
    tool=xm._mesh(ctx,source)
    hs.require(action in ('cancel','confirm') and tool.get('_mr_preview_state')==_signature(tool),
               'This preview is absent or has been edited')
    hs.require(not tool.children and not tool.modifiers and not tool.animation_data and tool.data.users==1
               and tool.users==1 and tool.hide_render and tool.display_type=='WIRE',
               'Preview has external users or changed state')
    if action=='cancel':
        xm._remove(tool)
        return xm._done('finish_preview',method='cancel',source=source)
    obj=xm._mesh(ctx,tool['_mr_preview_target'])
    hs.require(tool['_mr_preview_origin']==_signature(obj),'Preview is stale; cancel and generate a new one')
    if '_mr_sweep_cleanup' in tool:
        from .extra_mesh_punch import commit
        report=commit(ctx,obj,tool,bool(tool['_mr_sweep_cleanup']),bool(tool['_mr_sweep_self']))
    else:
        report=xm.solids.boolean(ctx,obj,tool)
    if report['passed']:
        xm._remove(tool)
    report['operation'].update(kind='finish_preview',method='confirm')
    return report


def pack_plugs(ctx,names):
    """Return JSON-compatible local geometry, UVs, shading flags and metadata."""
    import json
    from . import extra_mesh as xm
    hs.require(0<len(names)<=64 and len(set(names))==len(names),'Select 1 to 64 unique inserts')
    materials,images={},{}
    parts=[]
    for name in names:
        mesh=ctx.scene[xm._plug_key(name)]
        hs.require(isinstance(mesh,bpy.types.Mesh),'Invalid insert')
        parts.append(dict(**assets.encode(mesh,materials,images),name=name,vertices=[list(v.co) for v in mesh.vertices],
            polygons=[list(f.vertices) for f in mesh.polygons],
            smooth=[bool(f.use_smooth) for f in mesh.polygons],
            uv={l.name:[list(p.uv) for p in l.data] for l in mesh.uv_layers},
            props=json.loads(mesh.get('mr_insert_info','{}'))))
    return xm._done('pack_plugs',payload=dict(schema='mrelay-inserts-2',parts=parts,materials=materials,images=images))


def unpack_plugs(ctx,payload,prefix='',library=None):
    """Import self-contained geometry only; validate each staged mesh before any publication."""
    import json
    import bpy
    from . import extra_mesh as xm
    hs.require(isinstance(payload,dict) and payload.get('schema') in ('mrelay-inserts-1','mrelay-inserts-2'),'Unknown insert schema')
    parts=payload['parts']
    hs.require(isinstance(parts,list) and 0<len(parts)<=64,'Invalid insert count')
    staged={}
    resources=assets.Resources(payload)
    names=[]
    catalog='_mr_insert_catalogs'
    if library is not None:
        hs.require(isinstance(library,str) and library.strip(),'Invalid library label')
        catalogs=json.loads(ctx.scene.get(catalog,'{}'))
        hs.require(library not in catalogs,'Choose a new library name')
    try:
        for part in parts:
            name=prefix+part['name']
            key=xm._plug_key(name)
            hs.require(key not in staged and key not in ctx.scene,'Insert name conflict')
            vertices,faces=part['vertices'],part['polygons']
            def valid(p,n):
                return isinstance(p,(list,tuple)) and len(p)==n and all(type(x) in (float,int) and isfinite(x) and abs(x)<1e12 for x in p)
            hs.require(3<=len(vertices)<=12000 and all(valid(p,3) for p in vertices),'Invalid insert vertices')
            hs.require(1<=len(faces)<12000 and all(3<=len(f)<=1024 and all(type(i) is int and 0<=i<len(vertices) for i in f)
                       and len(set(f))==len(f) for f in faces) and sum(len(f)-2 for f in faces)<12000,'Invalid polygon data')
            mesh=bpy.data.meshes.new(name)
            staged[key]=mesh
            names.append(name)
            mesh.from_pydata(vertices,[],faces)
            hs.require(not mesh.validate(),'Invalid insert geometry')
            mesh.update()
            flags=part['smooth']
            hs.require(len(flags)==len(faces) and all(type(f) is bool for f in flags),'Invalid shading flags')
            for f,flag in zip(mesh.polygons,flags):
                f.use_smooth=flag
            hs.require(len(part['uv'])<=8,'Too many UV layers')
            for label,coords in part['uv'].items():
                hs.require(len(coords)==len(mesh.loops) and all(valid(p,2) for p in coords),'UV count mismatch')
                layer=mesh.uv_layers.new(name=label)
                for item,co in zip(layer.data,coords):
                    item.uv=co
            resources.apply(mesh,part)
            props=part['props']
            hs.require(isinstance(props,dict) and set(props)<={'author','description','offset','category','scale'},'Unexpected metadata')
            mesh['mr_insert_info']=json.dumps(props,allow_nan=False)
            check=bpy.data.objects.new('MR_Staging',mesh)
            try:
                ctx.collection.objects.link(check)
                ctx.view_layer.update()
                report=xm.geometry_gate.inspect(ctx,[check],True)
                hs.require(report['passed'],xm.geometry_gate.summary(report))
            finally:
                bpy.data.objects.remove(check,do_unlink=True)
        for key,mesh in staged.items():
            ctx.scene[key]=mesh
        if library is not None:
            catalogs[library]=names
            ctx.scene[catalog]=json.dumps(catalogs)
    except Exception:
        for key,mesh in staged.items():
            if ctx.scene.get(key)==mesh:
                del ctx.scene[key]
            if not mesh.users:
                bpy.data.meshes.remove(mesh)
        resources.rollback()
        raise
    return xm._done('unpack_plugs',names=names,library=library)


TOOLS.update({fn.__name__:fn for fn in (pack_plugs,unpack_plugs,finish_preview)})
