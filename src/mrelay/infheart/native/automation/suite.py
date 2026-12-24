# SPDX-License-Identifier: GPL-3.0-only
"""Planner adapters for geometric primitives, annotations and surface details."""
import bpy
import math
from mathutils import Vector
from . import solids,geometry_gate
from .kernels import punch,thread,fillet,patch,decal,stroke,layout,fair


def _make(ctx,name,geometry,closed=True,uv=None):
    verts,faces=geometry
    if not faces or not all(math.isfinite(x) for p in verts for x in p):
        raise ValueError('没有有效表面')
    mesh=bpy.data.meshes.new(name)
    obj=None
    keep=False
    try:
        mesh.from_pydata(verts,[],faces)
        mesh.update()
        if uv is not None:
            layer=mesh.uv_layers.new(name='UVMap')
            for loop in mesh.loops:
                layer.data[loop.index].uv=uv[loop.vertex_index]
        obj=bpy.data.objects.new(name,mesh)
        ctx.collection.objects.link(obj)
        ctx.view_layer.update()
        r=geometry_gate.inspect(ctx,[obj],closed)
        r['operation']=dict(kind=name,object=obj.name)
        keep=r['passed']
        return r
    finally:
        if not keep:
            if obj is not None:
                bpy.data.objects.remove(obj,do_unlink=True)
            if not mesh.users:
                bpy.data.meshes.remove(mesh)


def bolt(ctx,radius=1,pitch=.25,depth=.08,turns=6,steps=32):
    return _make(ctx,'Thread',thread.thread(radius,pitch,depth,turns,steps))


def surface(ctx,bottom,top,left,right):
    return _make(ctx,'Patch',patch.patch(bottom,top,left,right),False)


def cut(ctx,target,loop,depth):
    if len(loop)>2900:
        raise ValueError('轮廓超过预算')
    r=_make(ctx,'Prism',punch.punch(loop,depth))
    if not r['passed']:
        return r
    tool=bpy.data.objects[r['operation']['object']]
    mesh=tool.data
    try:
        r=solids.boolean(ctx,target,tool)
        r['operation']=dict(kind='punch',object=target.name,depth=depth)
        return r
    finally:
        bpy.data.objects.remove(tool,do_unlink=True)
        if not mesh.users:
            bpy.data.meshes.remove(mesh)


def project(ctx,target,center,width,height,depth,offset=.001,occlusion=True):
    """Project along cursor-local -Z. Center is in world space."""
    if target.type!='MESH':
        raise ValueError('需要网格目标')
    axes=ctx.scene.cursor.matrix.to_3x3()
    origin=Vector(center)
    src=target.evaluated_get(ctx.evaluated_depsgraph_get())
    m=src.data
    m.calc_loop_triangles()
    pts=[axes.transposed()@(src.matrix_world@v.co-origin) for v in m.vertices]
    triangles=[]
    for tri in m.loop_triangles:
        a,b,c=[pts[i] for i in tri.vertices]
        if (b-a).cross(c-a).z>0:
            triangles.append([tuple(a),tuple(b),tuple(c)])
    clipped=decal.decal(triangles,width,height,depth)
    if occlusion:
        from .art_extra import visible_surface
        clipped=visible_surface(clipped,width,height)
    keys={}
    faces=[]
    for tri in clipped:
        face=tuple(keys.setdefault(tuple(round(x,8) for x in p),len(keys)) for p in tri)
        if len(set(face))==3:
            faces.append(face)
    verts=[origin+axes@Vector((x,y,z+offset)) for x,y,z,u,v in keys]
    return _make(ctx,'ProjectedDecal',(verts,faces),False,[p[3:] for p in keys])


def _curve(ctx,name,points,thickness,cyclic=False,pressure=False):
    if not 2<=len(points)<=10000 or not math.isfinite(thickness) or thickness<0:
        raise ValueError('采样数量或宽度不合法')
    data=bpy.data.curves.new(name,'CURVE')
    obj=None
    try:
        data.dimensions='3D'
        data.bevel_depth=thickness
        spline=data.splines.new('POLY')
        spline.points.add(len(points)-1)
        for p,(x,y,z) in zip(spline.points,points):
            if not all(map(math.isfinite,(x,y,z))):
                raise ValueError('非有限坐标')
            p.co=(x,y,0 if pressure else z,1)
            if pressure:
                p.radius=z
        spline.use_cyclic_u=cyclic
        obj=bpy.data.objects.new(name,data)
        ctx.collection.objects.link(obj)
        return dict(passed=True,operation=dict(kind=name,object=obj.name),samples=len(points),issues=[],geometry_checked=False)
    except Exception:
        if obj is not None:
            bpy.data.objects.remove(obj,do_unlink=True)
        bpy.data.curves.remove(data)
        raise


def round_corner(ctx,a,b,c,radius,segments=12,thickness=0):
    arc=fillet.fillet(a,b,c,radius,segments)
    if math.dist(a,arc[0])>1e-8:
        arc.insert(0,a)
    if math.dist(c,arc[-1])>1e-8:
        arc.append(c)
    return _curve(ctx,'Corner',arc,thickness)


def relax(ctx,points,strength=.4,iterations=3,closed=False,thickness=0):
    if len(points)>10000:
        raise ValueError('输入过长')
    return _curve(ctx,'Relax',fair.fair(points,strength,iterations,closed),thickness,closed)


def ink(ctx,points,spacing=.01,thickness=.01):
    return _curve(ctx,'Ink',stroke.stroke(points,spacing),thickness,pressure=True)


def arrange(ctx,names,gap=.1):
    if not names or len(set(names))!=len(names) or not math.isfinite(gap):
        raise ValueError('请提供不同对象')
    objs=[ctx.view_layer.objects[n] for n in names]
    if any(o.type!='MESH' or o.parent or o.constraints or not o.is_editable or any(o.lock_location) or o.animation_data for o in objs):
        raise ValueError('仅排列可移动的独立静态网格')
    ctx.view_layer.update()
    before=[o.matrix_world.copy() for o in objs]
    sizes=[]
    centers=[]
    for o in objs:
        corners=[o.matrix_world@Vector(c) for c in o.bound_box]
        spans=[(min(v),max(v)) for v in zip(*corners)]
        sizes.append(tuple(b-a for a,b in spans))
        centers.append(Vector([(b+a)/2 for a,b in spans]))
    positions=layout.layout(sizes,gap)
    try:
        for o,mat,p,c in zip(objs,before,positions,centers):
            m=mat.copy()
            m.translation+=Vector(p)-c
            o.matrix_world=m
        ctx.view_layer.update()
    except Exception:
        for o,m in zip(objs,before):
            o.matrix_world=m
        raise
    return dict(passed=True,operation=dict(kind='arrange',objects=names),issues=[],geometry_checked=False)

def spiral(ctx,radius=1,pitch=.5,turns=3,samples=32,end_radius=1,thickness=.02):
    from .kernels.helix import helix
    return _curve(ctx,'Spiral',helix(radius,pitch,turns,samples,end_radius),thickness)


def tube(ctx,points,radius=.1,sides=12):
    from .kernels.pipe import pipe
    return _make(ctx,'Tube',pipe(points,radius,sides))


def capsule(ctx,start,end,radius=.25,segments=16):
    from .kernels.profile import profile
    return _make(ctx,'Capsule',profile(start,end,radius,segments))


def band(ctx,points,width=.1):
    from .kernels.ribbon import ribbon
    return _make(ctx,'Ribbon',ribbon(points,width),False)


def fit(ctx,target,vertices,mode='plane',closed=True):
    from .kernels.circle import circle
    from .kernels.flatten import flatten
    from . import mesh_trial
    if mode not in ('plane','circle'):
        raise ValueError('Choose plane or circle')
    indices=sorted(set(vertices))
    def edit(bm):
        bm.verts.ensure_lookup_table()
        if not indices or indices[0]<0 or indices[-1]>=len(bm.verts):
            raise ValueError('Invalid vertex indices')
        verts=[bm.verts[i] for i in indices]
        coords=[tuple(v.co) for v in verts]
        result=(circle if mode=='circle' else flatten)(coords)
        for v,co in zip(verts,result):
            v.co=co
        return dict(kind='fit',mode=mode,vertices=indices)
    return mesh_trial.trial(ctx,target,edit,closed,scope=[target])
