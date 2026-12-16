# SPDX-License-Identifier: GPL-3.0-only
"""Explicit local scene actions. No add-on dependencies or persistent preference edits."""
import bpy
import json
import math
from mathutils import Matrix,Vector
from .kernels.plane_frame import plane_frame
from .kernels.align_axis import align_axis
from .kernels.framing import framing
from .kernels.palette import palette
from .kernels.driver import driver
from .kernels.project_uv import project_uv
from .scene_actions import _objects
from . import mesh_trial

TOOLS={}
def action(fn):
    TOOLS[fn.__name__]=fn
    return fn


def done(kind,**data):
    return dict(passed=True,geometry_checked=False,issues=[],operation=dict(kind=kind,**data))


def obj(ctx,name):
    return _objects(ctx,[name])[0]


def free(o):
    if o.constraints or o.animation_data or o.parent or any(o.lock_location) or any(o.lock_rotation):
        raise ValueError('请使用静态、未锁定且没有父级的对象')


def verts(o,indices):
    if o.type!='MESH' or not indices or min(indices)<0 or max(indices)>=len(o.data.vertices):
        raise ValueError('顶点编号无效')
    return [o.matrix_world @ o.data.vertices[i].co for i in indices]


@action
def frame_align(ctx,target,source,vertices,axis=(1,0,0)):
    o=obj(ctx,target)
    free(o)
    pts=verts(obj(ctx,source),vertices)
    if len(pts)==1:
        o.location=pts[0]
    elif len(pts)==2:
        q=align_axis(axis,tuple(pts[0]),tuple(pts[1]))
        o.matrix_world=Matrix.LocRotScale(pts[0],q,o.scale)
    elif len(pts)==3:
        o.matrix_world=plane_frame(*pts)@Matrix.Diagonal((*o.scale,1))
    else:
        raise ValueError('需要 1、2 或 3 个顶点')
    ctx.view_layer.update()
    return done('frame_align',target=target)


@action
def relative_align(ctx,names,source,target):
    items=_objects(ctx,names)
    a,b=obj(ctx,source),obj(ctx,target)
    delta=b.matrix_world@a.matrix_world.inverted()
    for o in items:
        free(o)
    for o in items:
        o.matrix_world=delta@o.matrix_world
    ctx.view_layer.update()
    return done('relative_align',names=names)


@action
def cursor(ctx,mode='origin',names=(),angle=0,axis='Z'):
    cur=ctx.scene.cursor
    if mode=='origin':
        cur.matrix=Matrix.Identity(4)
    elif mode=='spin':
        cur.matrix=cur.matrix@Matrix.Rotation(angle,4,axis)
    elif mode=='center':
        obs=_objects(ctx,names)
        cur.location=sum((o.matrix_world.translation for o in obs),Vector())/len(obs)
    elif mode=='move':
        obs=_objects(ctx,names)
        for o in obs: free(o)
        shift=cur.location-sum((o.matrix_world.translation for o in obs),Vector())/len(obs)
        for o in obs:o.location+=shift
    else:raise ValueError('未知游标操作')
    ctx.view_layer.update()
    return done('cursor',location=list(cur.location))


@action
def origin(ctx,target,mode='bottom',source=None):
    o=obj(ctx,target)
    free(o)
    mesh_trial.validate(o)
    if o.children:raise ValueError('仅支持无子物体的目标')
    old=o.matrix_world.copy()
    if mode=='bottom':
        p=[old@Vector(c) for c in o.bound_box]
        loc=sum(p,Vector())/8
        loc.z=min(x.z for x in p)
    elif mode=='cursor':loc=ctx.scene.cursor.location.copy()
    elif mode=='object':loc=obj(ctx,source).matrix_world.translation
    else:raise ValueError('未知原点模式')
    new=old.copy()
    new.translation=loc
    # Coordinate changes must keep old snapshots in their original basis.
    if any(k.startswith(('_mr_saved_mesh_',mesh_trial.STASH)) for k in o.keys()):
        raise ValueError('为保护已有快照，请使用不含快照的独立对象')
    original=o.data
    clone=original.copy()
    clone.transform(new.inverted()@old)
    clone.update()
    o.data=clone
    o.matrix_world=new
    ctx.view_layer.update()
    return done('origin',target=target,old_location=list(old.translation))


@action
def uv_plane(ctx,target,axis='Z',closed=True):
    o=obj(ctx,target)
    def update(mesh):
        coords=project_uv([tuple(v.co) for v in mesh.vertices],axis)
        layer=mesh.uv_layers.new(name='MRelay_Planar')
        for l in mesh.loops:layer.data[l.index].uv=coords[l.vertex_index]
        mesh.uv_layers.active=layer
        return dict(kind='uv_plane',layer=layer.name)
    return mesh_trial.edit_copy(ctx,o,update,closed,scope=[o])


@action
def colors(ctx,names,by='collection',source=None):
    obs=_objects(ctx,names)
    if by=='material':
        values=[tuple(o.active_material.diffuse_color) if o.active_material else (1,1,1,1) for o in obs]
    elif by=='source':
        values=[tuple(obj(ctx,source).color)]*len(obs)
    elif by in ('group','collection','name'):
        keys=[(o.parent.name if o.parent else o.name) if by=='group'
              else (o.users_collection[0].name if by=='collection' and o.users_collection else o.name) for o in obs]
        lookup=palette(keys)
        values=[lookup[k] for k in keys]
    elif by=='materials':
        mats={o.active_material for o in obs if o.active_material}
        if any(not m.is_editable for m in mats):raise ValueError('包含只读材质')
        lookup=palette([m.name for m in mats])
        for m in mats:m.diffuse_color=lookup[m.name]
        return done('colors',materials=sorted(lookup))
    else:raise ValueError('未知着色来源')
    for o,v in zip(obs,values):o.color=v
    return done('colors',names=names)


@action
def link_motion(ctx,target,source,src='LOC_X',dst='location',index=0,x0=0,x1=1,y0=0,y1=1):
    a,b=obj(ctx,source),obj(ctx,target)
    if a==b or b.animation_data or a.animation_data or a.parent or a.constraints or b.constraints or b.parent:
        raise ValueError('只支持两个无驱动的独立静态对象')
    if dst not in ('location','rotation_euler','scale') or index not in (0,1,2) or src not in {k+'_'+v for k in ('LOC','ROT','SCALE') for v in 'XYZ'}:
        raise ValueError('仅可驱动位置、旋转或缩放')
    m,c=driver(x0,x1,y0,y1)
    d=b.driver_add(dst,index).driver
    try:
        var=d.variables.new()
        var.name='value'
        var.type='TRANSFORMS'
        t=var.targets[0]
        t.id=a
        t.transform_type=src
        t.transform_space='WORLD_SPACE'
        d.type='SCRIPTED'
        d.expression=f'({m!r})*value+({c!r})'
        ctx.view_layer.update()
    except Exception:
        b.driver_remove(dst,index)
        raise
    return done('link_motion',target=target)


@action
def camera_fit(ctx,names,direction=(1,1,-.65),lens=50):
    obs=_objects(ctx,names)
    if not 1<=lens<=1000:raise ValueError('焦距超限')
    pts=[o.matrix_world@Vector(v) for o in obs for v in o.bound_box]
    r=ctx.scene.render
    aspect=(r.resolution_x*r.pixel_aspect_x)/(r.resolution_y*r.pixel_aspect_y)
    loc,q=framing(pts,direction,2*math.atan(18/lens),aspect)
    cam=bpy.data.cameras.new('Framing')
    cam.sensor_fit='HORIZONTAL'
    cam.lens=lens
    cam.clip_start=.001
    cam.clip_end=max(1000,max((p-loc).length for p in pts)*2)
    o=bpy.data.objects.new('Framing',cam)
    ctx.collection.objects.link(o)
    o.matrix_world=Matrix.LocRotScale(loc,q,None)
    ctx.scene.camera=o
    ctx.view_layer.update()
    return done('camera_fit',camera=o.name)


@action
def camera_control(ctx,mode='next',target=None):
    cameras=sorted([o for o in ctx.scene.objects if o.type=='CAMERA'],key=lambda o:o.name)
    cam=ctx.scene.camera
    if not cameras:raise ValueError('场景没有相机')
    if mode=='next':
        cam=cameras[(cameras.index(cam)+1)%len(cameras)] if cam in cameras else cameras[0]
        ctx.scene.camera=cam
    elif mode=='active':
        cam=obj(ctx,target)
        if cam not in cameras:raise ValueError('目标非相机')
        ctx.scene.camera=cam
    elif not cam:raise ValueError('无活动相机')
    elif mode=='projection':
        cam.data.type='ORTHO' if cam.data.type=='PERSP' else 'PERSP'
    elif mode=='focus':
        point=bpy.data.objects.new('DOF',None)
        ctx.collection.objects.link(point)
        point.location=obj(ctx,target).matrix_world.translation if target else ctx.scene.cursor.location
        cam.data.dof.focus_object=point
        cam.data.dof.use_dof=True
        ctx.view_layer.update()
    elif mode=='select_focus':
        p=cam.data.dof.focus_object
        if not p or p.name not in ctx.view_layer.objects:raise ValueError('无焦点对象')
        p.select_set(True)
        ctx.view_layer.objects.active=p
    else:raise ValueError('未知相机操作')
    return done('camera_control',camera=cam.name)


@action
def group_pose(ctx,target,label,mode='store'):
    root=obj(ctx,target)
    if not root.get('mrelay_root') or not label.strip():raise ValueError('需要 MRelay 组和姿态名')
    key='_mr_poses'
    poses=json.loads(root.get(key,'{}'))
    parts=[root]+list(root.children_recursive)
    if mode=='store':
        if label in poses:raise ValueError('姿态已存在')
        poses[label]={o.name:[list(row) for row in o.matrix_basis] for o in parts}
    elif mode=='update' and label in poses:
        poses[label]={o.name:[list(row) for row in o.matrix_basis] for o in parts}
    elif mode=='restore':
        record=poses[label]
        if set(record)!={o.name for o in parts}:raise ValueError('组成员已变化')
        matrices=[Matrix(record[o.name]) for o in parts]
        for o,m in zip(parts,matrices):o.matrix_basis=m
        ctx.view_layer.update()
    elif mode=='remove':del poses[label]
    elif mode=='first':poses={label:poses[label],**poses}
    else:raise ValueError('未知姿态或操作')
    root[key]=json.dumps(poses)
    return done('group_pose',labels=list(poses))


@action
def duplicate_tree(ctx,target,linked=False):
    root=obj(ctx,target)
    members=[root]+list(root.children_recursive)
    copies={}
    try:
        for o in members:
            clone=o.copy()
            copies[o]=clone
            if not linked and o.data:clone.data=o.data.copy()
            ctx.collection.objects.link(clone)
        for o,clone in copies.items():
            if o.parent in copies:clone.parent=copies[o.parent]
            if '_mr_poses' in clone:del clone['_mr_poses']
    except Exception:
        for clone in copies.values():bpy.data.objects.remove(clone,do_unlink=True)
        raise
    ctx.view_layer.update()
    return done('duplicate_tree',root=copies[root].name,count=len(copies))


@action
def assembly(ctx,names,label,instance=True):
    obs=_objects(ctx,names)
    if not label or bpy.data.collections.get(label):raise ValueError('需要未使用的名称')
    dest=bpy.data.collections.new(label)
    try:
        for o in obs:dest.objects.link(o)
        dest.asset_mark()
        root=None
        if instance:
            root=bpy.data.objects.new(label,None)
            root.instance_type='COLLECTION'
            root.instance_collection=dest
            root.location=ctx.scene.cursor.location
            ctx.collection.objects.link(root)
    except Exception:
        bpy.data.collections.remove(dest)
        raise
    return done('assembly',collection=dest.name,instance=root.name if root else None)


@action
def select_set(ctx,mode='hierarchy',target=None,tolerance=.00001,include_overlay=False):
    if mode=='collection':items=list(bpy.data.collections[target].all_objects)
    elif mode=='wire':items=[o for o in ctx.view_layer.objects if o.display_type=='WIRE' or (include_overlay and o.show_wire)]
    elif mode=='center':items=[o for o in ctx.view_layer.objects if o.matrix_world.translation.length<=tolerance]
    elif mode in ('children','hierarchy','parent'):
        o=obj(ctx,target)
        items=([o.parent] if o.parent else []) if mode=='parent' else [o]+list(o.children_recursive if mode=='hierarchy' else o.children)
    else:raise ValueError('未知选择规则')
    visible=[o for o in items if o.name in ctx.view_layer.objects and o.visible_get() and not o.hide_select]
    if not visible:raise ValueError('没有可选对象')
    for o in list(ctx.selected_objects):o.select_set(False)
    for o in visible:o.select_set(True)
    ctx.view_layer.objects.active=visible[0]
    return done('select_set',names=[o.name for o in visible])
