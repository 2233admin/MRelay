# SPDX-License-Identifier: GPL-3.0-only
"""Small, explicit object-level actions for the local planner."""
import bpy
from mathutils import Vector,Matrix
from . import mesh_trial


def _objects(ctx,names):
    if not names or len(set(names))!=len(names):
        raise ValueError('需要无重复项的对象列表')
    objects=[ctx.view_layer.objects[n] for n in names]
    if not all(o.is_editable for o in objects):
        raise ValueError('只处理可编辑对象')
    return objects


def _done(kind,objects,**kw):
    return dict(passed=True,geometry_checked=False,issues=[],operation=dict(
        kind=kind,objects=[o.name for o in objects],**kw))


def group(ctx,names,label='Assembly'):
    objects=_objects(ctx,names)
    if any(o.parent or o.constraints or o.animation_data for o in objects):
        raise ValueError('仅支持无父级的静态对象')
    parent=bpy.data.objects.new(label,None)
    parent['mrelay_root']=True
    ctx.collection.objects.link(parent)
    ctx.view_layer.update()
    parent.location=sum((o.matrix_world.translation for o in objects),Vector())/len(objects)
    ctx.view_layer.update()
    for o in objects:
        o.parent=parent
        o.matrix_parent_inverse=parent.matrix_world.inverted()
    ctx.view_layer.update()
    return _done('group',objects,root=parent.name)


def ungroup(ctx,target):
    if target.type!='EMPTY' or not target.get('mrelay_root') or target.parent or target.animation_data:
        raise ValueError('请选择 MRelay 建立的静态组')
    objects=list(target.children)
    if any(o.constraints or o.animation_data or not o.is_editable for o in objects):
        raise ValueError('组内含不可编辑或动态对象')
    ctx.view_layer.update()
    transforms=[o.matrix_world.copy() for o in objects]
    for m in transforms:
        parts=m.decompose()
        if any(abs(x-y)>1e-5 for a,b in zip(m,Matrix.LocRotScale(*parts)) for x,y in zip(a,b)):
            raise ValueError('矩阵包含剪切，拒绝解组')
    for o,m in zip(objects,transforms):
        o.parent=None
        o.matrix_world=m
    del target['mrelay_root']
    ctx.view_layer.update()
    return _done('ungroup',objects,retained_empty=target.name)


def collection(ctx,names,label):
    objects=_objects(ctx,names)
    if not label.strip() or bpy.data.collections.get(label):
        raise ValueError('需要未使用的集合名')
    dest=bpy.data.collections.new(label)
    try:
        ctx.scene.collection.children.link(dest)
        for o in objects:
            dest.objects.link(o)
    except Exception:
        bpy.data.collections.remove(dest)
        raise
    return _done('collection',objects,collection=dest.name)


def align(ctx,names,axis='X',edge='MIN'):
    objects=_objects(ctx,names)
    if axis not in ('X','Y','Z') or edge not in ('MIN','MAX','CENTER'):
        raise ValueError('轴或对齐方式无效')
    k='XYZ'.index(axis)
    if any(o.type!='MESH' or o.parent or o.constraints or o.animation_data or o.lock_location[k] for o in objects):
        raise ValueError('只处理可移动的独立静态网格')
    ctx.view_layer.update()
    def bound(o):
        vals=[(o.matrix_world@Vector(pt))[k] for pt in o.bound_box]
        return {'MIN':min(vals),'MAX':max(vals),'CENTER':(min(vals)+max(vals))/2}[edge]
    anchor=bound(objects[0])
    for o in objects[1:]:
        o.location[k]+=anchor-bound(o)
    ctx.view_layer.update()
    return _done('align',objects,axis=axis,edge=edge)


def shade(ctx,target,smooth=True,closed=True):
    def edit(mesh):
        for f in mesh.polygons:
            f.use_smooth=smooth
        mesh.update()
        return dict(kind='shade',smooth=smooth)
    return mesh_trial.edit_copy(ctx,target,edit,closed,scope=[target])


def normals(ctx,target,faces,mode='flat',closed=True):
    ids=set(faces)
    def edit(mesh):
        if not ids or min(ids)<0 or max(ids)>=len(mesh.polygons):
            raise ValueError('需要有效面编号')
        normals=[c.vector.copy() for c in mesh.corner_normals]
        avg=sum((mesh.polygons[i].normal*mesh.polygons[i].area for i in ids),Vector())
        if mode=='average' and avg.length<1e-8:
            raise ValueError('所选法线相互抵消')
        if mode not in ('flat','average','reset'):
            raise ValueError('模式必须是 flat、average 或 reset')
        for i in ids:
            f=mesh.polygons[i]
            f.use_smooth=True
            for k in f.loop_indices:
                normals[k]={'flat':f.normal.copy(),'average':avg.normalized(),'reset':Vector()}[mode]
        mesh.normals_split_custom_set(normals)
        mesh.update()
        return dict(kind='corner_normals',mode=mode,faces=sorted(ids))
    return mesh_trial.edit_copy(ctx,target,edit,closed,scope=[target])


def measure(ctx,target,vertices):
    if len(vertices) not in (2,3) or target.type!='MESH' or min(vertices)<0 or max(vertices)>=len(target.data.vertices):
        raise ValueError('需要两个或三个有效顶点')
    pts=[target.matrix_world@target.data.vertices[i].co for i in vertices]
    if len(pts)==2:
        return _done('measure',[target],length=(pts[1]-pts[0]).length)
    return _done('measure',[target],radians=(pts[0]-pts[1]).angle(pts[2]-pts[1]))
