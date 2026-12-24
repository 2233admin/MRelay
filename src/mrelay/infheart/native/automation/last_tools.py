# SPDX-License-Identifier: GPL-3.0-only
"""Viewport, scene and edit operations for MRelay."""
from pathlib import Path
import math
import re
import bpy
import bmesh
from mathutils import Vector, Matrix, Quaternion
from . import mesh_trial, workspace_ops as ws
from .studio_actions import done, obj


def _order(objects):
    pending=dict.fromkeys(objects)
    order=[]
    while pending:
        roots=[o for o in pending if o.parent not in pending]
        if not roots:
            raise ValueError('层级循环')
        for o in roots:
            del pending[o]
            order.append(o)
    return order


def _matrix(values):
    return Matrix([values[i:i+4] for i in range(0,16,4)])


def _flat(mat):
    return [v for row in mat for v in row]


def _close(a,b):
    return max(abs(x-y) for x,y in zip(_flat(a),_flat(b)))<1.e-5


def export_axes(ctx,names=(),action='prepare',triangulate=True):
    """Bake a local +90° X correction with inverse object rotation, preserving world vertices."""
    if action not in ('prepare','restore'):
        raise ValueError(action)
    key='_mr_axis_record'
    restore=action=='restore'
    if not names and restore:
        items=[o for o in ctx.scene.objects if key in o]
    else:
        items=[obj(ctx,n) for n in names]
    if not items:
        raise ValueError('无可处理的对象')
    if not restore:
        items=list(dict.fromkeys([*items,*(c for o in items for c in o.children_recursive)]))
    order=_order(items)
    for o in order:
        if o.type not in ('MESH','EMPTY') or o.constraints or o.animation_data or not o.is_editable or (o.data and (o.data.shape_keys or o.find_armature())):
            raise ValueError('仅支持静态网格与空物体')
        if bool(key in o)!=restore or any(c not in order for c in o.children) or (o.parent and o.parent not in order):
            raise ValueError('需选择完整且状态一致的层级')
        if restore and (o.get(key).get('parent')!=o.parent or o.data!=o[key].get('prepared') or
                        (o.data is not None and not o[key].get('original'))):
            raise ValueError('层级或网格已替换，无法自动恢复')
        if o.modifiers:
            raise ValueError('请先应用修改器或使用 game_copy 生成静态副本')
    old={o:(o.matrix_basis.copy(),o.matrix_parent_inverse.copy(),o.data,o.matrix_world.copy()) for o in order}
    generated=[]
    fix=Matrix.Rotation(math.pi/2,4,'X')
    try:
        for o in order:
            basis,inv,data,world=old[o]
            if restore:
                rec=o[key]
                if data:
                    o.data=rec['original']
                o.matrix_parent_inverse=_matrix(rec['inverse'])
                o.matrix_basis=_matrix(rec['basis'])
                continue
            o[key]=dict(basis=_flat(basis),inverse=_flat(inv))
            if o.parent:
                o[key]['parent']=o.parent
                o.matrix_parent_inverse=fix@inv
            o.matrix_basis=basis@fix.inverted()
            if data:
                mesh=data.copy()
                generated.append(mesh)
                mesh.transform(fix)
                if triangulate:
                    bm=bmesh.new()
                    try:
                        bm.from_mesh(mesh)
                        bmesh.ops.triangulate(bm,faces=[f for f in bm.faces if len(f.verts)>3])
                        bm.to_mesh(mesh)
                    finally:
                        bm.free()
                mesh.update()
                o[key]['original']=data
                o[key]['prepared']=mesh
                o.data=mesh
        ctx.view_layer.update()
        if not restore:
            if any(not _close(o.matrix_world@fix,old[o][3]) for o in order):
                raise ValueError('轴变换未能保持世界坐标')
        else:
            for o in order:
                if o.data and old[o][2].users==1:
                    o[mesh_trial.STASH]=old[o][2]
                del o[key]
    except Exception:
        for o,(basis,inv,data,_) in old.items():
            if data:o.data=data
            o.matrix_parent_inverse=inv
            o.matrix_basis=basis
            if not restore:o.pop(key,None)
        for mesh in generated:
            if not mesh.users:bpy.data.meshes.remove(mesh)
        ctx.view_layer.update()
        raise
    return done('export_axes',action=action,names=[o.name for o in order])


def group_transform(ctx,target,axis='X',mode='translate',amount=0.,space='LOCAL',pivot=None):
    root=obj(ctx,target)
    if axis in root.get('_mr_locks',''):raise ValueError('组轴已锁定')
    if not root.get('mrelay_root') or root.constraints or root.animation_data or not root.is_editable:
        raise ValueError('请选择静态组')
    if axis not in ('X','Y','Z') or space not in ('LOCAL','WORLD') or not math.isfinite(amount):
        raise ValueError('轴或变换量无效')
    idx='XYZ'.index(axis)
    if {'translate':root.lock_location,'rotate':root.lock_rotation,'scale':root.lock_scale}[mode][idx]:
        raise ValueError('指定轴已锁定')
    old=root.matrix_world.copy()
    start=root.matrix_basis.copy()
    direction=Vector(tuple(float(i==idx) for i in range(3)))
    if space=='LOCAL':direction=old.to_quaternion()@direction
    center=Vector(pivot) if pivot is not None else old.translation
    if mode=='translate':
        change=Matrix.Translation(direction*amount)
    elif mode=='rotate':
        change=Matrix.Rotation(math.radians(amount),4,direction)
    else:
        if amount<=0:raise ValueError('缩放应为正值')
        change=Matrix.Scale(amount,4,direction)
    target_mat=Matrix.Translation(center)@change@Matrix.Translation(-center)@old
    root.matrix_world=target_mat
    ctx.view_layer.update()
    if not _close(root.matrix_world,target_mat):
        root.matrix_basis=start
        ctx.view_layer.update()
        raise ValueError('无法无损分解变换矩阵')
    return done('group_transform',axis=axis,mode=mode,matrix=_flat(target_mat))


def group_handles(ctx,target,enabled=True,lock_axes='',size=1.):
    root=obj(ctx,target)
    if not root.get('mrelay_root') or not .01<=size<=10 or set(lock_axes)-set('XYZ'):
        raise ValueError('组、锁定轴或尺寸无效')
    if enabled:
        root['_mr_handles']=size
        root['_mr_locks']=lock_axes
    else:
        root.pop('_mr_handles',None)
        root.pop('_mr_locks',None)
    for area in ctx.screen.areas:
        if area.type=='VIEW_3D':area.tag_redraw()
    return done('group_handles',enabled=enabled,size=size,locks=lock_axes)


class MR_GGT_axes(bpy.types.GizmoGroup):
    bl_idname='MR_GGT_axes'
    bl_label='MRelay Group'
    bl_space_type='VIEW_3D'
    bl_region_type='WINDOW'
    bl_options={'3D','PERSISTENT'}
    @classmethod
    def poll(cls,ctx):
        return bool(ctx.object and ctx.object.get('_mr_handles') and ctx.mode=='OBJECT')
    def setup(self,ctx):
        self.handles=[]
        for i,color in enumerate(((.9,.15,.15),(.1,.85,.2),(.15,.4,1.))):
            h=self.gizmos.new('GIZMO_GT_arrow_3d')
            h.color=color
            h.alpha=.82
            h.color_highlight=(1,1,1)
            h.alpha_highlight=1.
            op=h.target_set_operator('transform.translate')
            op.constraint_axis=tuple(j==i for j in range(3))
            op.orient_type='LOCAL'
            self.handles.append(h)
    def draw_prepare(self,ctx):
        root=ctx.object
        if not root:return
        for i,h in enumerate(self.handles):
            h.hide='XYZ'[i] in root.get('_mr_locks','') or root.lock_location[i]
            h.scale_basis=float(root.get('_mr_handles',1))
            axis=root.matrix_world.to_quaternion()@Vector(tuple(int(j==i) for j in range(3)))
            h.matrix_basis=Matrix.LocRotScale(root.matrix_world.translation,axis.to_track_quat('Z','Y'),None)


def edge_transform(ctx,target,edge,mode='translate',axis='EDGE',amount=0.,face=None,
                   vertices=(),pivot='MID',align_end=False,closed=True):
    """Work in the frame defined by an edge and incident face, on object or selected points."""
    o=obj(ctx,target)
    if o.type!='MESH' or not 0<=edge<len(o.data.edges) or not math.isfinite(amount):
        raise ValueError('无效的网格边或变换')
    a,b=o.data.edges[edge].vertices
    mat=o.matrix_world.copy()
    pa,pb=[mat@o.data.vertices[v].co for v in (a,b)]
    if (pa-pb).length<1e-8:raise ValueError('退化边')
    tangent=(pb-pa).normalized()
    polys=[p for p in o.data.polygons if a in p.vertices and b in p.vertices and (face is None or face==p.index)]
    if not polys:raise ValueError('请选择该边相邻的面')
    n=mat.to_3x3().inverted().transposed()@polys[0].normal
    normal=n-tangent*n.dot(tangent)
    if normal.length<1e-8:raise ValueError('无法建立局部坐标')
    normal.normalize()
    vec={'EDGE':tangent,'NORMAL':normal,'CROSS':normal.cross(tangent)}[axis]
    center={'A':pa,'B':pb,'MID':(pa+pb)/2,'CURSOR':ctx.scene.cursor.location}[pivot]
    if mode=='translate':
        change=Matrix.Translation(vec*amount)
    elif mode=='rotate':
        change=Matrix.Rotation(math.radians(amount),4,vec)
    elif mode=='scale' and amount>0:
        change=Matrix.Scale(amount,4,vec)
    elif mode=='align':
        change=Matrix((tangent,normal.cross(tangent),normal)).transposed().to_4x4()@mat.to_quaternion().inverted().to_matrix().to_4x4()
    else:raise ValueError('无效变换类型或缩放')
    world=Matrix.Translation(center)@change@Matrix.Translation(-center)
    if not vertices:
        if not o.is_editable or o.constraints or o.animation_data:raise ValueError('目标不可自由移动')
        old=o.matrix_basis.copy()
        o.matrix_world=world@mat
        ctx.view_layer.update()
        if not _close(o.matrix_world,world@mat):
            o.matrix_basis=old
            ctx.view_layer.update()
            raise ValueError('变换将产生剪切')
        return done('edge_transform',axis=axis,mode=mode)
    def edit(bm):
        bm.verts.ensure_lookup_table()
        if min(vertices)<0 or max(vertices)>=len(bm.verts):raise ValueError('无效点索引')
        inv=mat.inverted()
        for index in set(vertices):
            v=bm.verts[index]
            point=world@(mat@v.co)
            if align_end:point+=tangent*tangent.dot(pb-point)
            v.co=inv@point
        return dict(kind='edge_transform',axis=axis,mode=mode)
    return mesh_trial.trial(ctx,o,edit,closed,scope=[o])


def _next(path):
    m=re.fullmatch(r'(.*?)([0-9]+)',path.stem)
    prefix=m[1] if m else path.stem+'_'
    width=len(m[2]) if m else 3
    start=int(m[2])+1 if m else 1
    names={p.name.casefold() for p in path.parent.iterdir()}
    for i in range(start,start+100000):
        new=path.with_name(prefix+str(i).zfill(width)+'.blend')
        if new.name.casefold() not in names:return new
    raise ValueError('没有空闲文件编号')


def save_document(ctx,action='increment',path=None,copy=False):
    """Save under a new name, optionally keeping the current document active."""
    if action not in ('increment','save_as','save'):raise ValueError(action)
    raw=path or bpy.data.filepath
    dest=Path(raw)
    if not dest.is_absolute() or dest.suffix.lower()!='.blend' or not dest.parent.is_dir():
        raise ValueError('需要绝对路径的 .blend 文件')
    if action=='increment':dest=_next(dest)
    if action=='save':
        if str(dest)!=bpy.data.filepath or copy:raise ValueError('仅能直接保存当前文档')
    elif dest.exists():raise ValueError('拒绝覆盖已有文档')
    if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(filepath=str(dest),copy=copy):
        raise IOError('保存未完成')
    return done('save_document',path=str(dest),copy=copy)


def weighted_motion(ctx,target,inputs=None,channel='location',index=0,prop=None,action='create',
                    start=(0.,0.),end=(1.,1.),clamp=True):
    """Map a sum of weighted transforms and scalar custom properties to one channel."""
    o=obj(ctx,target)
    def path(owner,key):
        if not isinstance(key,str) or type(owner.get(key)) not in (int,float):
            raise ValueError('请选择数值自定义属性')
        return '["'+bpy.utils.escape_identifier(key)+'"]'
    if prop is not None:
        channel=path(o,prop)
        index=-1
    elif channel not in ('location','rotation_euler','scale') or index not in (0,1,2):
        raise ValueError('目标属性无效')
    import hashlib,json
    tag='_mr_weights_'+hashlib.sha256((channel+str(index)).encode()).hexdigest()[:24]
    current=o.animation_data.drivers.find(channel,index=max(index,0)) if o.animation_data else None
    if action in ('edit','reverse'):
        saved=json.loads(o.get(tag,'{}'))
        if not current or current.driver.expression!=saved.get('expression') or inputs is not None:
            raise ValueError('请选择未被改写的多源驱动')
        if action=='reverse':
            start,end,clamp=saved['start'],saved['end'],saved['clamp']
            start[1],end[1]=end[1],start[1]
        inputs=saved['inputs']
        if len(current.driver.variables)!=len(inputs):
            raise ValueError('驱动变量已更改')
    elif action!='create' or not inputs:
        raise ValueError('请选择有效操作和源')
    elif current:
        raise ValueError('目标已有驱动')
    if not 1<=len(inputs)<=16:
        raise ValueError('需要 1 至 16 个源')
    terms=[]
    bindings=[]
    for i,item in enumerate(inputs):
        owner=obj(ctx,item['source']) if not current else current.driver.variables[i].targets[0].id
        if not owner:raise ValueError('驱动源已删除')
        weight=float(item.get('weight',1))
        if owner==o or owner in o.children_recursive or not math.isfinite(weight):
            raise ValueError('无效驱动源或权重')
        prop_path=path(owner,item['prop']) if 'prop' in item else None
        transform=item.get('src','LOC_X')
        space=item.get('space','WORLD_SPACE')
        if transform not in {k+'_'+a for k in ('LOC','ROT','SCALE') for a in 'XYZ'} or space not in ('LOCAL_SPACE','WORLD_SPACE','TRANSFORM_SPACE'):
            raise ValueError('变换通道无效')
        bindings.append((owner,prop_path,transform,space))
        terms.append(f'({weight!r}*v{i})')
    x0,y0=map(float,start)
    x1,y1=map(float,end)
    if x0==x1 or not all(map(math.isfinite,(x0,x1,y0,y1))):
        raise ValueError('驱动区间无效')
    value='+'.join(terms)
    if clamp:
        value=f'min(max({value},{min(x0,x1)!r}),{max(x0,x1)!r})'
    slope=(y1-y0)/(x1-x0)
    if not math.isfinite(slope):
        raise ValueError('驱动斜率无效')
    expr=f'(({value})-({x0!r}))*({slope!r})+({y0!r})'
    if len(expr)>255:
        raise ValueError('表达式过长')
    state=json.dumps(dict(start=[x0,y0],end=[x1,y1],inputs=inputs,clamp=bool(clamp),expression=expr))
    if current:
        driver=current.driver
        if [v.name for v in driver.variables]!=[f'v{i}' for i in range(len(inputs))]:
            raise ValueError('驱动变量已更改')
        original=driver.expression
        try:
            driver.expression=expr
            o.update_tag()
            ctx.view_layer.update()
            if not driver.is_valid or driver.expression!=expr:
                raise ValueError('驱动求值失败')
            o[tag]=state
        except Exception:
            driver.expression=original
            raise
        return done('weighted_motion',expression=expr)
    fc=o.driver_add(channel,index)
    try:
        driver=fc.driver
        driver.type='SCRIPTED'
        for i,(owner,key,transform,space) in enumerate(bindings):
            v=driver.variables.new()
            v.name=f'v{i}'
            v.type='SINGLE_PROP' if key else 'TRANSFORMS'
            ref=v.targets[0]
            owner.update_tag()
            ref.id=owner
            if key:
                ref.data_path=key
            else:
                ref.transform_type=transform
                ref.transform_space=space
        driver.expression=expr
        o.update_tag()
        ctx.view_layer.update()
        if not fc.is_valid or not driver.is_valid or driver.expression!=expr:
            raise ValueError('驱动求值失败')
        o[tag]=state
    except Exception:
        o.driver_remove(channel,index)
        raise
    return done('weighted_motion',expression=expr)


def motion_range(ctx,target,source=None,src='LOC_X',channel='location',index=0,action='create',
                 start=(0.,0.),end=(1.,1.),space='WORLD_SPACE',clamp=True):
    """Create, edit or reverse a driver without rebuilding unrelated animation channels."""
    o=obj(ctx,target)
    if channel not in ('location','rotation_euler','scale') or index not in (0,1,2):
        raise ValueError('目标属性无效')
    tag=f'_mr_range_{channel}_{index}'
    fc=o.animation_data.drivers.find(channel,index=index) if o.animation_data else None
    if action=='create':
        source_obj=obj(ctx,source)
        if fc or source_obj==o or source_obj in o.children_recursive or src not in {k+'_'+a for k in ('LOC','ROT','SCALE') for a in 'XYZ'}:
            raise ValueError('驱动冲突或无效源')
    elif not fc or not o.get(tag) or len(fc.driver.variables)!=1 or fc.driver.variables[0].name!='value':
        raise ValueError('请选择由本工具创建的驱动')
    if action=='reverse':
        x0,y1,x1,y0,clamp=o[tag]
    elif action in ('create','edit'):
        x0,y0=start
        x1,y1=end
    else:raise ValueError(action)
    if not all(math.isfinite(x) for x in [x0,y0,x1,y1]) or x0==x1:raise ValueError('驱动区间无效')
    slope=(y1-y0)/(x1-x0)
    argument=f'min(max(value,{min(x0,x1)!r}),{max(x0,x1)!r})' if clamp else 'value'
    expr=f'({slope!r})*{argument}+({(y0-slope*x0)!r})'
    if action=='create':
        fc=o.driver_add(channel,index)
        try:
            v=fc.driver.variables.new()
            v.name='value'
            v.type='TRANSFORMS'
            var=v.targets[0]
            var.id=source_obj
            var.transform_type=src
            var.transform_space=space
            fc.driver.type='SCRIPTED'
        except Exception:
            o.driver_remove(channel,index)
            raise
    fc.driver.expression=expr
    o[tag]=[float(t) for t in (x0,y0,x1,y1,clamp)]
    o.update_tag()
    ctx.view_layer.update()
    return done('motion_range',expression=expr)


TOOLS={f.__name__:f for f in (export_axes,group_transform,group_handles,edge_transform,save_document,motion_range,weighted_motion)}

def register():
    bpy.utils.register_class(MR_GGT_axes)
    bpy.utils.register_class(MR_OT_surface_draw)
    bpy.utils.register_class(MR_OT_snapshots)
    bpy.utils.register_class(MR_OT_edge_drag)
    bpy.utils.register_class(MR_OT_finish_edit)
    bpy.types.VIEW3D_HT_header.append(_edit_header)

def unregister():
    for close in list(_overlays.values()):close()
    _outline.clear()
    bpy.types.VIEW3D_HT_header.remove(_edit_header)
    bpy.utils.unregister_class(MR_OT_finish_edit)
    bpy.utils.unregister_class(MR_OT_edge_drag)
    bpy.utils.unregister_class(MR_OT_snapshots)
    bpy.utils.unregister_class(MR_OT_surface_draw)
    bpy.utils.unregister_class(MR_GGT_axes)

def move_origin(ctx,names,mode='bottom',source=None,rotation=False):
    """Change static mesh pivots including children and saved snapshots."""
    items=_order([obj(ctx,n) for n in names])
    if not items or any(o.type!='MESH' or o.modifiers or o.animation_data or o.constraints or not o.is_editable or o.data.shape_keys for o in items):
        raise ValueError('需要未绑定的可编辑网格')
    from .hard_surface import PREFIX
    changed=_order([*items,*(c for o in items for c in o.children)])
    if any(not o.is_editable or o.animation_data or o.constraints for o in changed):
        raise ValueError('子层级不可独立变换')
    prev={o:(o.matrix_world.copy(),o.matrix_parent_inverse.copy(),o.matrix_basis.copy()) for o in changed}
    data={(o,k):o[k] for o in items for k in o.keys() if (k.startswith(PREFIX) or k==mesh_trial.STASH) and isinstance(o[k],bpy.types.Mesh)}
    data.update({(o,None):o.data for o in items})
    created=[]
    goals={}
    for o in changed:
        old=prev[o][0]
        if o not in items:
            goals[o]=old
            continue
        if mode=='bottom':
            pts=[old@v.co for v in o.data.vertices]
            dest=old.copy()
            dest.translation=Vector(((min(s)+max(s))*.5 if j<2 else min(s)) for j,s in enumerate(zip(*pts)))
        elif mode in ('cursor','object'):
            ref=ctx.scene.cursor.matrix if mode=='cursor' else obj(ctx,source).matrix_world
            dest=Matrix.LocRotScale(ref.translation,ref.to_quaternion() if rotation else old.to_quaternion(),old.to_scale())
        else:raise ValueError(mode)
        goals[o]=dest
    try:
        for (o,key),base in data.items():
            mesh=base.copy()
            created.append(mesh)
            mesh.transform(goals[o].inverted()@prev[o][0])
            mesh.update()
            if key:o[key]=mesh
            else:o.data=mesh
        for o in changed:
            if o.parent:
                parent=goals.get(o.parent,o.parent.matrix_world)
                o.matrix_parent_inverse=parent.inverted()@goals[o]@prev[o][2].inverted()
            else:o.matrix_world=goals[o]
        ctx.view_layer.update()
        if not all(_close(o.matrix_world,goals[o]) for o in changed):raise ValueError('轴心校验失败')
    except Exception:
        for o,(_,inv,basis) in prev.items():
            o.matrix_parent_inverse=inv
            o.matrix_basis=basis
        for (o,k),mesh in data.items():
            if k:o[k]=mesh
            else:o.data=mesh
        for mesh in created:
            if not mesh.users:bpy.data.meshes.remove(mesh)
        ctx.view_layer.update()
        raise
    return done('move_origin',mode=mode,objects=names)


def assembly_origin(ctx,label,action='set',source=None,location=None,relative=False,keep_instances=True):
    """Adjust asset offset, move linked instances to compensate, or reset original pivot."""
    col=bpy.data.collections[label]
    key='_mr_initial_offset'
    before=col.instance_offset.copy()
    base=Vector(col.get(key,before))
    if action=='reset':after=base
    elif action=='set':
        after=Vector(location) if location is not None else (obj(ctx,source).matrix_world.translation.copy() if source else ctx.scene.cursor.location.copy())
        if relative:after+=base
    else:raise ValueError(action)
    if len(after)!=3 or not all(map(math.isfinite,after)) or col.library:raise ValueError('集合原点无效')
    instances=[o for o in bpy.data.objects if o.instance_collection==col] if keep_instances else []
    if any(o.library or o.parent or o.animation_data or o.constraints for o in instances):
        raise ValueError('实例存在变换依赖')
    if key not in col:col[key]=list(before)
    for o in instances:o.location+=o.matrix_world.to_3x3()@(after-before)
    col.instance_offset=after
    if action=='reset':col.pop(key,None)
    ctx.view_layer.update()
    return done('assembly_origin',offset=list(after),instances=len(instances))


def auto_slide(ctx,target,action='start',offset=0.):
    """Use a hidden snapshot of the current mesh as a projection target while editing."""
    o=obj(ctx,target)
    key='_mr_slide_cage'
    if action=='start':
        mesh_trial.validate(o)
        if key in o or '_mr_slide' in o or not math.isfinite(offset):raise ValueError('已有滑移会话或偏移无效')
        cage=bpy.data.objects.new('MRelay Slide Surface',o.data.copy())
        ctx.collection.objects.link(cage)
        cage.matrix_world=o.matrix_world
        cage.hide_set(True)
        cage.hide_render=True
        cage['_mr_slide_owner']=o
        try:
            result=ws.modifier(ctx,target,'slide',source=cage.name)
            o.modifiers[result['operation']['name']].offset=offset
            o[key]=cage
        except Exception:
            data=cage.data
            bpy.data.objects.remove(cage,do_unlink=True)
            if not data.users:bpy.data.meshes.remove(data)
            raise
    elif action in ('finish','cancel'):
        cage=o.get(key)
        mod=o.modifiers.get(o.get('_mr_slide',''))
        if not cage or cage.get('_mr_slide_owner')!=o or not mod or mod.target!=cage or o.mode!='OBJECT':
            raise ValueError('投射会话失效')
        if action=='finish':
            ctx.view_layer.update()
            ws.modifier(ctx,target,'finish_slide')
        else:
            o.modifiers.remove(mod)
            o.pop('_mr_slide')
            o[mesh_trial.STASH]=o.data
            o.data=cage.data.copy()
        del o[key]
        del cage['_mr_slide_owner']
        data=cage.data
        if cage.users<=1:
            bpy.data.objects.remove(cage,do_unlink=True)
            if not data.users:bpy.data.meshes.remove(data)
    else:raise ValueError(action)
    ctx.view_layer.update()
    return done('auto_slide',action=action,target=target)


def smart_geometry(ctx,target,domain,indices,mode='auto',cuts=1,amount=.05,closed=True):
    """Selection-sensitive topology actions, with explicit exceptions for ambiguous selections."""
    o=obj(ctx,target)
    if not indices or len(set(indices))!=len(indices) or not 1<=cuts<=64 or not math.isfinite(amount):
        raise ValueError('检查选区或分段')
    def apply(bm):
        seq={'VERT':bm.verts,'EDGE':bm.edges,'FACE':bm.faces}[domain]
        seq.ensure_lookup_table()
        if min(indices)<0 or max(indices)>=len(seq):raise ValueError('索引越界')
        sel=[seq[i] for i in indices]
        op=mode
        if mode=='auto':
            if domain=='VERT':
                if len(sel)==1:op='dissolve'
                elif len(sel)==2:op='last' if bm.edges.get(sel) else 'connect'
                else:op='face' if all(v.is_boundary for v in sel) else 'center'
            elif domain=='EDGE':
                op='fill' if all(e.is_boundary for e in sel) else ('rotate' if len(sel)==1 and len(sel[0].link_faces)==2 and all(len(f.verts)==3 for f in sel[0].link_faces) else 'subdivide')
            else:op='join' if len(sel)>1 and all(len(f.verts)==3 for f in sel) else 'inset'
        if domain=='VERT':
            if op in ('last','center') and len(sel)>=2:
                co=sel[-1].co.copy() if op=='last' else sum((v.co for v in sel),Vector())/len(sel)
                bmesh.ops.pointmerge(bm,verts=sel,merge_co=co)
            elif op=='connect':
                if not bmesh.ops.connect_verts(bm,verts=sel)['edges']:raise ValueError('无可连接顶点')
            elif op=='face' and len(sel)>=3:
                face=bm.faces.new(sel)
                if any(e.is_manifold and not e.is_contiguous for e in face.edges):face.normal_flip()
            elif op=='dissolve':bmesh.ops.dissolve_verts(bm,verts=sel)
            else:raise ValueError('点操作不适用')
        elif domain=='EDGE':
            if op=='rotate':
                if not bmesh.ops.rotate_edges(bm,edges=sel,use_ccw=amount<0)['edges']:raise ValueError('无法旋转')
            elif op=='fill':
                if not bmesh.ops.holes_fill(bm,edges=sel,sides=0)['faces']:raise ValueError('未形成开口环')
            elif op=='bridge':
                if not bmesh.ops.bridge_loops(bm,edges=sel)['faces']:raise ValueError('无法桥接')
            elif op=='subdivide':bmesh.ops.subdivide_edges(bm,edges=sel,cuts=cuts,use_grid_fill=True)
            elif op=='sharp':
                for e in sel:e.smooth=not e.smooth
            elif op=='dissolve':bmesh.ops.dissolve_edges(bm,edges=sel,use_verts=True)
            else:raise ValueError('边操作不适用')
        elif op=='inset' and amount>0:
            bmesh.ops.inset_region(bm,faces=sel,thickness=amount,use_even_offset=True,use_boundary=True)
        elif op=='join':
            if not bmesh.ops.join_triangles(bm,faces=sel,angle_face_threshold=math.pi,angle_shape_threshold=math.pi)['faces']:raise ValueError('无法合并')
        elif op=='triangulate':bmesh.ops.triangulate(bm,faces=sel)
        elif op=='poke':bmesh.ops.poke(bm,faces=sel,offset=amount)
        else:raise ValueError('面操作不适用')
        return dict(kind='smart_geometry',mode=op,domain=domain)
    return mesh_trial.trial(ctx,o,apply,closed,scope=[o])


def prepare_font(ctx,path,pack=True):
    file=Path(path)
    if not file.is_absolute() or not file.is_file() or file.suffix.lower() not in {'.ttf','.otf'}:
        raise ValueError('需要本地 TTF 或 OTF 字体')
    font=bpy.data.fonts.load(str(file),check_existing=False)
    try:
        if pack:font.pack()
        font.use_fake_user=True
        return done('prepare_font',name=font.name,packed=bool(font.packed_file))
    except Exception:
        bpy.data.fonts.remove(font)
        raise


def library_refresh(ctx,mode='active',names=()):
    if mode=='all':libs=list(bpy.data.libraries)
    elif mode=='active':
        libs=[]
        for o in ([obj(ctx,n) for n in names] if names else ctx.selected_objects):
            for item in (o,o.data,o.instance_collection,*[m.material for m in o.material_slots]):
                if item and item.library and item.library not in libs:libs.append(item.library)
    else:raise ValueError(mode)
    from .desktop_ops import refresh_libraries
    if libs:refresh_libraries(ctx,[x.name for x in libs])
    return done('library_refresh',mode=mode,count=len(libs))


def viewport_preset(ctx,action='snap',elements=('VERTEX',),snap_target='CLOSEST',align=False,
                    pivot='MEDIAN_POINT',orientation='GLOBAL',individual=False):
    ts=ctx.scene.tool_settings
    orient=ctx.scene.transform_orientation_slots[0]
    if action=='snap':
        old=ts.snap_elements,ts.snap_target,ts.use_snap_align_rotation,ts.use_snap
        try:
            if elements:ts.snap_elements=set(elements)
            ts.snap_target=snap_target
            ts.use_snap_align_rotation=align
            ts.use_snap=bool(elements)
        except Exception:
            ts.snap_elements,ts.snap_target,ts.use_snap_align_rotation,ts.use_snap=old
            raise
    elif action=='transform':
        old=ts.transform_pivot_point,orient.type,ts.use_transform_pivot_point_align
        try:
            ts.transform_pivot_point=pivot
            orient.type=orientation
            ts.use_transform_pivot_point_align=individual
        except Exception:
            ts.transform_pivot_point,orient.type,ts.use_transform_pivot_point_align=old
            raise
    else:raise ValueError(action)
    return done('viewport_preset',action=action)


def viewport_toggle(ctx,feature,region='sidebar',value=None):
    if feature=='assets' and ctx.area and ctx.area.type=='FILE_BROWSER':
        area,s=ctx.area,ctx.space_data
    else:area,s=ws.viewport(ctx)
    if feature=='curvature':
        sh=s.shading
        enabled=sh.show_cavity and sh.cavity_type in ('SCREEN','BOTH')
        turn_on=not enabled if value is None else bool(value)
        world=sh.show_cavity and sh.cavity_type in ('WORLD','BOTH')
        sh.show_cavity=world or turn_on
        sh.cavity_type=('BOTH' if world else 'SCREEN') if turn_on else 'WORLD'
    elif feature=='grid':
        ov=s.overlay
        turn_on=not ov.show_floor if value is None else bool(value)
        ov.show_floor=turn_on
        ov.show_ortho_grid=turn_on
    elif feature=='region':
        return ws.view(ctx,region,value)
    elif feature in ('orbit','orbit_selection'):
        nav=ctx.preferences.inputs
        if feature=='orbit':
            nav.view_rotate_method='TRACKBALL' if nav.view_rotate_method=='TURNTABLE' else 'TURNTABLE'
        else:nav.use_rotate_around_active=not nav.use_rotate_around_active
    elif feature=='assets':
        sp=ctx.space_data
        if sp and sp.type=='FILE_BROWSER':
            sp.show_region_tool_props=not sp.show_region_tool_props
        elif hasattr(s,'show_region_asset_shelf'):
            with ctx.temp_override(area=area,region=next(r for r in area.regions if r.type=='WINDOW')):
                if 'FINISHED' not in bpy.ops.screen.region_toggle(region_type='ASSET_SHELF'):raise ValueError('无法切换资产架')
        else:raise ValueError('当前编辑器不支持资产架')
    elif feature=='groups':
        outliner=next(a.spaces.active for a in ctx.screen.areas if a.type=='OUTLINER')
        previous=outliner.display_mode
        if previous!='VIEW_LAYER':
            outliner.display_mode='VIEW_LAYER'
        store=(ctx.scene.session_uid,outliner.as_pointer())
        if store not in _outline:
            _outline[store]=dict(children=outliner.use_filter_children,contents=outliner.use_filter_object_content,
                                  collections=outliner.use_filter_collection,display=previous)
            outliner.use_filter_children=True
            outliner.use_filter_object_content=False
            outliner.use_filter_collection=False
        else:
            rec=_outline[store]
            outliner.use_filter_children=bool(rec['children'])
            outliner.use_filter_object_content=bool(rec['contents'])
            outliner.use_filter_collection=bool(rec['collections'])
            outliner.display_mode=rec['display']
            del _outline[store]
    else:return ws.view(ctx,feature,value)
    area.tag_redraw()
    return done('viewport_toggle',feature=feature)


def smart_camera(ctx,names=(),action='toggle',margin=.08,lens=50):
    area,s=ws.viewport(ctx)
    view=s.region_3d
    cam=ctx.scene.camera
    if action=='toggle' and view.view_perspective=='CAMERA':
        view.view_perspective='PERSP'
    elif action=='fit' or not cam:
        if not (0<=margin<=10 and 1<=lens<=1000):raise ValueError('无效视场')
        items=[obj(ctx,n) for n in names] if names else list(ctx.selected_objects)
        points=[o.matrix_world@Vector(c) for o in items if o.type=='MESH' for c in o.bound_box]
        if not points:raise ValueError('请选择要取景的网格')
        center=sum(points,Vector())/len(points)
        radius=max((p-center).length for p in points)
        if radius<1e-6:raise ValueError('范围过小')
        data=bpy.data.cameras.new('MRelay Camera')
        data.lens=lens
        frame=data.view_frame(scene=ctx.scene)
        half_angle=min(math.atan2(abs(c[i]),abs(c.z)) for c in frame for i in (0,1))
        distance=radius*(1+margin)/math.sin(half_angle)
        data.clip_start=max(.0001,(distance-radius)*.1)
        data.clip_end=max(data.clip_start*2,(distance+radius)*2)
        cam=bpy.data.objects.new('MRelay Camera',data)
        ctx.collection.objects.link(cam)
        cam.matrix_world=Matrix.LocRotScale(center+view.view_rotation@Vector((0,0,distance)),view.view_rotation,None)
        ctx.scene.camera=cam
        view.view_perspective='CAMERA'
    elif action=='toggle':view.view_perspective='CAMERA'
    else:raise ValueError(action)
    area.tag_redraw()
    return done('smart_camera',camera=cam.name if cam else None,view=view.view_perspective)


TOOLS.update({f.__name__:f for f in (move_origin,assembly_origin,auto_slide,smart_geometry,prepare_font,
                                      library_refresh,viewport_preset,viewport_toggle,smart_camera)})



def shade_toggle(ctx,target,angle=None,enabled=None,closed=True):
    o=obj(ctx,target)
    if angle is not None and not 0<=angle<=180:raise ValueError('夹角范围为 0–180')
    key='_mr_smooth_record'
    prev=o.get(key)
    if angle is None:
        from .scene_actions import shade
        value=not all(p.use_smooth for p in o.data.polygons) if enabled is None else bool(enabled)
        report=shade(ctx,o,smooth=value,closed=closed)
        if report['passed']:o.pop(key,None)
        return report
    value=(prev is None) if enabled is None else bool(enabled)
    if value:
        from .local_tools import smooth_angle
        attrs=dict(smooth=[int(p.use_smooth) for p in o.data.polygons],sharp=[int(e.use_edge_sharp) for e in o.data.edges])
        result=smooth_angle(ctx,target,degrees=angle,closed=closed)
        if result['passed']:
            if prev is None:o[key]=attrs
            o[key]['mesh']=o.data
        return result
    if not prev or prev['mesh']!=o.data or len(prev['smooth'])!=len(o.data.polygons) or len(prev['sharp'])!=len(o.data.edges):
        raise ValueError('原始着色记录失效')
    def apply(mesh):
        for p,v in zip(mesh.polygons,prev['smooth']):p.use_smooth=bool(v)
        for e,v in zip(mesh.edges,prev['sharp']):e.use_edge_sharp=bool(v)
        mesh.update()
        return dict(kind='shade_toggle',enabled=False)
    report=mesh_trial.edit_copy(ctx,o,apply,closed,scope=[o])
    if report['passed']:del o[key]
    return report


def library_method(ctx,method):
    area=next((a for a in ctx.screen.areas if a.type=='FILE_BROWSER' and a.ui_type=='ASSETS'),None)
    if not area or not area.spaces.active.params:raise ValueError('需要打开资产浏览器')
    params=area.spaces.active.params
    params.import_method=method
    return done('library_method',method=params.import_method)


def managed_thumbnail(ctx,label,overlays=False,fit=True):
    from . import canvases,desktop_ops
    import tempfile
    if bpy.app.background:raise ValueError('缩略图生成需要图形窗口')
    col=bpy.data.collections[label]
    if not col.asset_data:raise ValueError('集合尚未标记为资产')
    area,space=ws.viewport(ctx)
    state=canvases._state(space)
    image=None
    hidden=[]
    try:
        visible=set(col.all_objects)
        for o in list(ctx.visible_objects):
            if o.type not in ('CAMERA','LIGHT') and o not in visible:
                hidden.append((o,o.select_get()))
                o.hide_set(True)
        if fit:
            names=[o.name for o in col.all_objects if o.name in ctx.view_layer.objects and o.type=='MESH']
            if not names:raise ValueError('资产没有可见网格')
            ws.view(ctx,'focus',names=names)
            space.region_3d.view_perspective='PERSP'
            space.region_3d.update()
        space.overlay.show_overlays=overlays
        image=canvases._snapshot(ctx,area,None)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'preview.png'
            path.write_bytes(image.packed_file.data)
            desktop_ops.asset_preview(ctx,label,str(path))
        return done('managed_thumbnail',label=label,size=list(image.size))
    finally:
        if image and not image.users:bpy.data.images.remove(image)
        for o,selected in hidden:
            o.hide_set(False)
            if selected:o.select_set(True)
        canvases._restore(space,state)
        area.tag_redraw()


class MR_OT_surface_draw(bpy.types.Operator):
    bl_idname='mrelay.surface_draw'
    bl_label='MRelay · 表面绘制'
    bl_options={'REGISTER','UNDO'}
    thickness:bpy.props.FloatProperty(default=.01,min=.00001,max=10.)
    offset:bpy.props.FloatProperty(default=.001,min=-10.,max=10.)

    @classmethod
    def poll(cls,ctx):
        return ctx.mode=='OBJECT' and ctx.object and ctx.object.type=='MESH' and ctx.area and ctx.area.type=='VIEW_3D'

    def invoke(self,ctx,event):
        self.target=ctx.object.name
        self.points=[]
        self.drawing=False
        ctx.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self,ctx,event):
        from bpy_extras import view3d_utils as vu
        from .desktop_ops import surface_line
        if event.type in {'RIGHTMOUSE','ESC','WINDOW_DEACTIVATE'} or self.target not in ctx.view_layer.objects:
            return {'CANCELLED'}
        if event.type=='LEFTMOUSE' and event.value=='PRESS':
            self.drawing=True
        if event.type=='LEFTMOUSE' and event.value=='RELEASE' and self.drawing:
            if len(self.points)<2:return {'CANCELLED'}
            surface_line(ctx,self.target,self.points,self.thickness,self.offset)
            return {'FINISHED'}
        if self.drawing and event.type in {'LEFTMOUSE','MOUSEMOVE'}:
            pos=(event.mouse_region_x,event.mouse_region_y)
            o=ctx.view_layer.objects[self.target]
            inv=o.matrix_world.inverted()
            origin=vu.region_2d_to_origin_3d(ctx.region,ctx.region_data,pos)
            direction=vu.region_2d_to_vector_3d(ctx.region,ctx.region_data,pos)
            hit,p,_,_=o.ray_cast(inv@origin,inv.to_3x3()@direction)
            if hit:
                point=o.matrix_world@p
                if not self.points or (point-self.points[-1]).length>self.thickness*.2:
                    self.points.append(point)
            return {'RUNNING_MODAL'}
        return {'PASS_THROUGH'}


TOOLS.update({f.__name__:f for f in (shade_toggle,library_method,managed_thumbnail)})



def browser_slot(ctx,index=0,action='recall',step=1):
    """Store and recall native asset library, catalog, import and display settings."""
    import json
    if type(index)!=int or not 0<=index<32:raise ValueError('书签序号范围为 0 至 31')
    slots=json.loads(ctx.scene.get('_mr_asset_slots','{}'))
    k=str(index)
    if action=='remove':
        del slots[k]
    elif action!='list':
        area=next((a for a in ctx.screen.areas if a.type=='FILE_BROWSER' and a.ui_type=='ASSETS'),None)
        if not area or not area.spaces.active.params:raise ValueError('请先打开资产浏览器')
        p=area.spaces.active.params
        fields=('asset_library_reference','asset_catalog_visibility','catalog_id','import_method','filter_search','display_size')
        before={attr:getattr(p,attr) for attr in fields}
        if action=='store':slots[k]=before
        elif action=='recall':
            entry=slots[k]
            try:
                for attr in fields:setattr(p,attr,entry[attr])
            except Exception:
                for attr in fields:setattr(p,attr,before[attr])
                raise
        elif action=='zoom':
            prop=p.bl_rna.properties['display_size']
            p.display_size=max(prop.hard_min,min(prop.hard_max,int(p.display_size+16*step)))
        else:raise ValueError(action)
        area.tag_redraw()
    ctx.scene['_mr_asset_slots']=json.dumps(slots)
    return done('browser_slot',slots=slots)


def isolate_level(ctx,names=(),action='push',invert=False,zoom=1.):
    from .first_tools import focus_level
    if not ctx.window:raise ValueError('缺少窗口')
    import json
    key='_mr_isolate'
    stack=json.loads(ctx.scene.get(key,'[]'))
    if action=='push':
        focus_level(ctx,names,zoom=zoom,invert=invert)
        changed=[]
        for o in ctx.view_layer.objects:
            if (o.name in names)==invert and not o.hide_get():
                changed.append((o.name,o.select_get(),o.session_uid))
                o.hide_set(True)
        stack.append(changed)
    elif action in ('pop','clear') and stack:
        while stack:
            focus_level(ctx,action='pop')
            by_uid={o.session_uid:o for o in ctx.view_layer.objects}
            for name,selected,*uid in stack.pop():
                o=by_uid.get(uid[0]) if uid else ctx.view_layer.objects.get(name)
                if o:
                    o.hide_set(False)
                    if selected:o.select_set(True)
            if action=='pop':break
    else:raise ValueError('没有对应的隔离层')
    ctx.scene[key]=json.dumps(stack)
    return done('isolate_level',depth=len(stack))


def fit_clipping(ctx,names=(),action='fit',margin=2.):
    _,space=ws.viewport(ctx)
    key='_mr_clip'
    if action=='restore':
        near,far=ctx.scene[key]
        del ctx.scene[key]
    elif action=='fit' and 1<=margin<=100:
        items=[obj(ctx,n) for n in names] if names else list(ctx.visible_objects)
        points=[o.matrix_world@Vector(c) for o in items if o.type=='MESH' for c in o.bound_box]
        if not points:raise ValueError('需要网格')
        r=space.region_3d
        eye=r.view_location+r.view_rotation@Vector((0,0,r.view_distance))
        far=max(.001,max((p-eye).length for p in points)*margin)
        near=max(.000001,far*1.e-6)
        if key not in ctx.scene:ctx.scene[key]=[space.clip_start,space.clip_end]
    else:raise ValueError('裁剪参数无效')
    space.clip_end=far
    space.clip_start=near
    return done('fit_clipping',near=space.clip_start,far=space.clip_end)


def cleanup_scene(ctx,mode='collections',apply=()):
    """Preview empty branches, unused datablocks or removable non-asset scene links."""
    if mode=='collections':
        candidates={}
        def empty(col):
            if col.library or col.asset_data or col.use_fake_user or col.objects or col.users!=1:return False
            if not all(empty(c) for c in col.children):return False
            candidates[col.name]=col
            return True
        for col in ctx.scene.collection.children_recursive:empty(col)
        if not set(apply)<=candidates.keys():raise ValueError('集合仍在使用')
        if any(c.name not in apply for name in apply for c in candidates[name].children):
            raise ValueError('请同时明确要删除的空子集合')
        for name,col in candidates.items():
            if name in apply:bpy.data.collections.remove(col)
    elif mode=='non_assets':
        users=bpy.data.user_map()
        protected={id for id in users if id.asset_data or id.library}
        while True:
            more={id for id,refs in users.items() if id not in protected and protected.intersection(refs)}
            if not more:break
            protected.update(more)
        candidates={o.name:o for o in ctx.scene.objects if o not in protected and o.is_editable and not o.use_fake_user
                    and o!=ctx.scene.camera and not o.children and all(c in ctx.scene.collection.children_recursive or c==ctx.scene.collection for c in o.users_collection)
                    and all(ref in list(o.users_collection) or ref==ctx.scene for ref in users.get(o,()))}
        if not set(apply)<=candidates.keys():raise ValueError('该对象仍被引用')
        for name in set(apply):
            o=candidates[name]
            for c in list(o.users_collection):c.objects.unlink(o)
    elif mode=='unused':
        candidates={id.bl_rna.identifier+'/'+id.name:id for id in bpy.data.user_map() if not id.users and not id.library and
                    not id.use_fake_user and not id.asset_data and id.bl_rna.identifier not in ('Scene','WindowManager','Screen','WorkSpace','Library') and not id.is_embedded_data}
        if not set(apply)<=candidates.keys():raise ValueError('数据仍在使用')
        if apply:bpy.data.batch_remove(ids={candidates[k] for k in apply})
    else:raise ValueError(mode)
    return done('cleanup_scene',eligible=sorted(candidates),removed=sorted(set(apply)))


_overlays={}
_outline={}


def transient_wire(ctx,mode,target=None,name=None,axis='X',pivot=0.,offset=(0,0,0),duration=1.,alpha=.75,
                   size=1.,reverse=False,depth=False):
    """Draw a fading GPU wireframe without leaving exportable geometry behind."""
    from . import desktop_ops
    import time
    if bpy.app.background or not ctx.window or not 0<duration<=60 or not 0<alpha<=1 or not .01<=size<=100:
        raise ValueError('需要图形窗口及有效的预览范围')
    if mode=='clear':
        for close in list(_overlays.values()):close()
        return done('transient_wire',edges=0)
    created=desktop_ops.wire_preview(ctx,mode,target,name,axis,pivot,offset)['operation']['objects']
    lines=[]
    try:
        for item in created:
            ob=bpy.data.objects[item]
            points=[ob.matrix_world@(v.co*size) for v in ob.data.vertices]
            lines.extend(points[i] for e in ob.data.edges for i in e.vertices)
    finally:
        for item in created:
            ob=bpy.data.objects[item]
            data=ob.data
            bpy.data.objects.remove(ob,do_unlink=True)
            if not data.users:bpy.data.meshes.remove(data)
    if not lines:raise ValueError('预览没有棱边')
    import gpu
    from gpu_extras.batch import batch_for_shader
    shader=gpu.shader.from_builtin('UNIFORM_COLOR')
    batch=batch_for_shader(shader,'LINES',{'pos':lines})
    start=time.monotonic()
    scene=ctx.scene.session_uid
    window=ctx.window.as_pointer()
    key=(window,mode)
    if key in _overlays:_overlays[key]()
    def draw():
        c=bpy.context
        if c.scene.session_uid!=scene or c.window.as_pointer()!=window:return
        blend,depth_test=gpu.state.blend_get(),gpu.state.depth_test_get()
        try:
            gpu.state.blend_set('ALPHA')
            gpu.state.depth_test_set('LESS_EQUAL' if depth else 'NONE')
            t=min(1.,(time.monotonic()-start)/duration)
            shader.bind()
            shader.uniform_float('color',(1.,.48,.09,alpha*(t if reverse else 1-t)))
            batch.draw(shader)
        finally:
            gpu.state.depth_test_set(depth_test)
            gpu.state.blend_set(blend)
    handle=bpy.types.SpaceView3D.draw_handler_add(draw,(),'WINDOW','POST_VIEW')
    def close():
        if _overlays.get(key) is close:
            del _overlays[key]
            bpy.types.SpaceView3D.draw_handler_remove(handle,'WINDOW')
    def tick():
        if _overlays.get(key) is not close:return None
        for w in bpy.context.window_manager.windows:
            if w.as_pointer()==window:
                for a in w.screen.areas:
                    if a.type=='VIEW_3D':a.tag_redraw()
        if time.monotonic()-start>=duration:
            close()
            return None
        return .03
    _overlays[key]=close
    bpy.app.timers.register(tick)
    return done('transient_wire',edges=len(lines)//2)


TOOLS.update({f.__name__:f for f in (browser_slot,isolate_level,fit_clipping,cleanup_scene,transient_wire)})


def snapshot_browser(ctx,action='list',target=None,name=None,orphans=False):
    """List linked or detached objects' snapshots. Recover to an independent mesh."""
    from .hard_surface import snapshots,PREFIX
    objects=([o for o in bpy.data.objects if not o.users_collection] if orphans else list(ctx.scene.objects))
    entries=[(o.name,n) for o in objects for n in snapshots(o)]
    if action=='list':return done('snapshot_browser',entries=entries)
    if (target,name) not in entries:raise ValueError('快照已失效')
    o=bpy.data.objects[target]
    if action=='recover':
        mesh=o[PREFIX+name].copy()
        new=bpy.data.objects.new(o.name+' '+name,mesh)
        try:
            ctx.collection.objects.link(new)
            new.matrix_world=o.matrix_world
            return done('snapshot_browser',object=new.name)
        except Exception:
            bpy.data.objects.remove(new,do_unlink=True)
            if not mesh.users:bpy.data.meshes.remove(mesh)
            raise
    raise ValueError(action)


class MR_OT_snapshots(bpy.types.Operator):
    bl_idname='mrelay.snapshot_browser'
    bl_label='MRelay · 浏览与找回网格快照'
    bl_options={'REGISTER','UNDO'}
    orphans:bpy.props.BoolProperty(name='仅孤立对象',default=False)
    alpha:bpy.props.FloatProperty(name='透明度',min=.05,max=1.,default=.75)
    def draw(self,ctx):
        self.layout.prop(self,'orphans')
        self.layout.prop(self,'alpha')
    def invoke(self,ctx,event):
        if bpy.app.background or ctx.area.type!='VIEW_3D':return {'CANCELLED'}
        self.index=0
        self.show_depth=False
        self.handle=None
        self.area=ctx.area
        self.scene=ctx.scene.session_uid
        if not self.refresh(ctx):return {'CANCELLED'}
        ctx.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}
    def refresh(self,ctx):
        from .hard_surface import PREFIX
        entries=snapshot_browser(ctx,orphans=self.orphans)['operation']['entries']
        if not entries:
            self.report({'WARNING'},'没有可浏览的快照')
            return False
        self.index%=len(entries)
        self.target,self.snapshot_name=entries[self.index]
        owner=bpy.data.objects[self.target]
        mesh=owner[PREFIX+self.snapshot_name]
        import gpu
        from gpu_extras.batch import batch_for_shader
        shader=gpu.shader.from_builtin('UNIFORM_COLOR')
        batch=batch_for_shader(shader,'LINES',{'pos':[owner.matrix_world@v.co for v in mesh.vertices]},
                               indices=[tuple(e.vertices) for e in mesh.edges])
        area=self.area.as_pointer()
        def draw():
            if bpy.context.area.as_pointer()!=area:return
            old=gpu.state.blend_get(),gpu.state.depth_test_get()
            try:
                gpu.state.blend_set('ALPHA')
                gpu.state.depth_test_set('LESS_EQUAL' if self.show_depth else 'NONE')
                shader.bind()
                shader.uniform_float('color',(.1,.85,1.,self.alpha))
                batch.draw(shader)
            finally:
                gpu.state.blend_set(old[0])
                gpu.state.depth_test_set(old[1])
        self.close()
        self.handle=bpy.types.SpaceView3D.draw_handler_add(draw,(),'WINDOW','POST_VIEW')
        self.area.header_text_set(f'{self.index+1}/{len(entries)}  {self.target} · {self.snapshot_name}   滚轮切换   O 孤立对象   X 透视   Enter 恢复副本   Esc 关闭')
        self.area.tag_redraw()
        return True
    def close(self):
        if self.handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.handle,'WINDOW')
            self.handle=None
            try:
                self.area.header_text_set(None)
                self.area.tag_redraw()
            except ReferenceError:pass
    def cancel(self,ctx):
        self.close()
    def modal(self,ctx,event):
        if event.type in {'ESC','RIGHTMOUSE','WINDOW_DEACTIVATE'} or ctx.scene.session_uid!=self.scene:
            self.close()
            return {'CANCELLED'}
        if event.value!='PRESS':return {'PASS_THROUGH'}
        if event.type in {'RET','NUMPAD_ENTER'}:
            self.close()
            snapshot_browser(ctx,'recover',self.target,self.snapshot_name,self.orphans)
            return {'FINISHED'}
        if event.type in ('WHEELUPMOUSE','WHEELDOWNMOUSE'):
            self.index+=1 if event.type=='WHEELUPMOUSE' else -1
        elif event.type=='O':self.orphans=not self.orphans
        elif event.type=='X':self.show_depth=not self.show_depth
        else:return {'PASS_THROUGH'}
        if not self.refresh(ctx):
            self.close()
            return {'CANCELLED'}
        return {'RUNNING_MODAL'}


def detach_group(ctx,names,realign=True,location='AVERAGE',rotation='KEEP'):
    roots=set()
    items=[obj(ctx,n) for n in names]
    if not items or len(set(items))!=len(items):raise ValueError('成员列表无效')
    state={}
    for o in items:
        if not o.parent or not o.parent.get('mrelay_root') or not o.is_editable or o.constraints or o.animation_data:
            raise ValueError('需要组内静态成员')
        roots.add(o.parent)
        m=o.matrix_world
        if not _close(m,Matrix.LocRotScale(*m.decompose())):raise ValueError('无法保留剪切')
    for root in roots:
        for o in [root,*root.children]:
            state[o]=(o.parent,o.matrix_basis.copy(),o.matrix_parent_inverse.copy(),o.matrix_world.copy())
    try:
        for o in items:
            o.parent=None
            o.matrix_world=state[o][3]
        ctx.view_layer.update()
        if realign:
            from .workflows import group_frame
            for root in roots:
                if root.children:group_frame(ctx,root.name,location=location,rotation=rotation)
    except Exception:
        for o,(parent,basis,inv,_) in state.items():
            o.parent=parent
            o.matrix_parent_inverse=inv
            o.matrix_basis=basis
        ctx.view_layer.update()
        raise
    return done('detach_group',members=names)


TOOLS.update(snapshot_browser=snapshot_browser,detach_group=detach_group)



def release_groups(ctx,names,recursive=True,remove_empty=False):
    """Release static group members from innermost to outermost, preserving world poses."""
    roots=[obj(ctx,n) for n in names]
    if not roots or any(not r.get('mrelay_root') for r in roots):raise ValueError('请选择组根')
    if recursive:
        roots.extend([c for r in list(roots) for c in r.children_recursive if c.get('mrelay_root')])
    roots=_order(roots)
    children=_order([c for r in roots for c in r.children])
    before={o:(o.parent,o.matrix_basis.copy(),o.matrix_parent_inverse.copy(),o.matrix_world.copy()) for o in children}
    if any(o.animation_data or o.constraints or not o.is_editable for o in [*roots,*children]):
        raise ValueError('组含受约束的变换')
    if any(not _close(m,Matrix.LocRotScale(*m.decompose())) for _,_,_,m in before.values()):
        raise ValueError('变换中含剪切')
    if remove_empty:
        users=bpy.data.user_map(subset=set(roots))
        for r in roots:
            if r.type!='EMPTY' or r.instance_collection or r.use_fake_user or any(ref not in [ctx.scene,*r.users_collection,*r.children] for ref in users.get(r,())):
                raise ValueError('组根仍有外部依赖')
    try:
        for c in reversed(children):
            c.parent=None
            c.matrix_world=before[c][3]
        ctx.view_layer.update()
        if any(not _close(c.matrix_world,before[c][3]) for c in children):
            raise ValueError('解除后变换有差异')
    except Exception:
        for c,(parent,basis,inv,_) in before.items():
            c.parent=parent
            c.matrix_parent_inverse=inv
            c.matrix_basis=basis
        ctx.view_layer.update()
        raise
    released=[c.name for c in children if c not in roots]
    for r in reversed(roots):
        if remove_empty:bpy.data.objects.remove(r,do_unlink=True)
        else:
            r.pop('mrelay_root',None)
            r.pop('_mr_handles',None)
            r.pop('_mr_locks',None)
    ctx.view_layer.update()
    return done('release_groups',released=released)


def mirror_remove(ctx,target,modifier=None,axes='XYZ'):
    """Remove selected axes of a named mirror. Unrelated modifiers remain unchanged."""
    o=obj(ctx,target)
    m=o.modifiers.get(modifier or o.get('_mr_mirror',''))
    if not m or m.type!='MIRROR' or not axes or set(axes)-set('XYZ') or not o.is_editable:
        raise ValueError('需要明确的镜像修改器和有效轴')
    rest=tuple(used and axis not in axes for axis,used in zip('XYZ',m.use_axis))
    if not any(rest):
        if o.get('_mr_mirror')==m.name:o.pop('_mr_mirror')
        o.modifiers.remove(m)
    else:
        m.use_axis=rest
        m.use_bisect_axis=tuple(a and b for a,b in zip(rest,m.use_bisect_axis))
    return done('mirror_remove',remaining=''.join(k for k,b in zip('XYZ',rest) if b))


TOOLS.update(release_groups=release_groups,mirror_remove=mirror_remove)


def _editing(ctx):
    import json
    for label in reversed(json.loads(ctx.scene.get('_mr_edit_stack','[]'))):
        col=ctx.scene.collection.children.get(label)
        if col and col.get('_mr_edit')==ctx.scene.name:return label


def _edit_header(self,ctx):
    if _editing(ctx):self.layout.operator('mrelay.finish_assembly',text='结束集合编辑')


class MR_OT_finish_edit(bpy.types.Operator):
    bl_idname='mrelay.finish_assembly'
    bl_label='MRelay · 结束集合编辑'
    bl_options={'UNDO'}
    def execute(self,ctx):
        from .local_tools import assembly_edit
        label=_editing(ctx)
        if not label:return {'CANCELLED'}
        assembly_edit(ctx,label,action='finish')
        return {'FINISHED'}


class MR_OT_edge_drag(bpy.types.Operator):
    bl_idname='mrelay.edge_drag'
    bl_label='MRelay · 沿边变换'
    bl_options={'UNDO'}
    mode:bpy.props.EnumProperty(items=[('translate','平移',''),('rotate','旋转',''),('scale','缩放','')])
    axis:bpy.props.EnumProperty(items=[('EDGE','边',''),('NORMAL','法线',''),('CROSS','横向','')])
    pivot:bpy.props.EnumProperty(items=[('MID','中点',''),('A','首端',''),('B','末端',''),('CURSOR','游标','')])
    edge:bpy.props.IntProperty(default=-1,min=-1)
    @classmethod
    def poll(cls,ctx):
        return ctx.area and ctx.area.type=='VIEW_3D' and ctx.mode=='OBJECT' and ctx.object and ctx.object.type=='MESH'
    def invoke(self,ctx,event):
        o=ctx.object
        if not o.is_editable or o.constraints or o.animation_data:return {'CANCELLED'}
        if self.edge==-1:
            from bpy_extras.view3d_utils import location_3d_to_region_2d
            from mathutils.geometry import intersect_point_line
            xy=Vector((event.mouse_region_x,event.mouse_region_y))
            pts=[location_3d_to_region_2d(ctx.region,ctx.region_data,o.matrix_world@v.co) for v in o.data.vertices]
            candidates=[]
            for e in o.data.edges:
                a,b=(pts[i] for i in e.vertices)
                if a is None or b is None or (a-b).length<.001:continue
                _,t=intersect_point_line(xy,a,b)
                distance=(xy-a.lerp(b,max(0,min(1,t)))).length
                candidates.append((distance,e.index))
            if not candidates:return {'CANCELLED'}
            self.edge=min(candidates)[1]
        if self.edge>=len(o.data.edges):return {'CANCELLED'}
        self.original=o.matrix_basis.copy()
        self.owner=o
        self.x=event.mouse_x
        self.area=ctx.area
        self.factor=max(.00001,ctx.space_data.region_3d.view_distance/ctx.region.width)
        ctx.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}
    def cancel(self,ctx):
        try:self.owner.matrix_basis=self.original
        except ReferenceError:pass
        try:self.area.header_text_set(None)
        except ReferenceError:pass
    def modal(self,ctx,event):
        if event.type in ('ESC','RIGHTMOUSE','WINDOW_DEACTIVATE') or ctx.area!=self.area or ctx.object!=self.owner:
            self.cancel(ctx)
            return {'CANCELLED'}
        if event.type in ('LEFTMOUSE','RET') and event.value=='PRESS':
            self.area.header_text_set(None)
            return {'FINISHED'}
        if event.value=='PRESS':
            if event.type in ('G','R','S'):self.mode={'G':'translate','R':'rotate','S':'scale'}[event.type]
            elif event.type in ('X','Y','Z'):self.axis={'X':'EDGE','Y':'CROSS','Z':'NORMAL'}[event.type]
            elif event.type=='P':self.pivot={'MID':'A','A':'B','B':'CURSOR','CURSOR':'MID'}[self.pivot]
        if event.type=='MOUSEMOVE' or event.value=='PRESS':
            delta=(event.mouse_x-self.x)*(.1 if event.shift else 1.)
            amount={'translate':delta*self.factor,'rotate':delta*.5,'scale':max(.001,1+delta*.01)}[self.mode]
            if event.ctrl:amount=round(amount/5)*5 if self.mode=='rotate' else max(.01,round(amount,1)) if self.mode=='scale' else round(amount,1)
            self.owner.matrix_basis=self.original
            ctx.view_layer.update()
            try:edge_transform(ctx,self.owner.name,self.edge,self.mode,self.axis,amount,pivot=self.pivot)
            except Exception as e:
                self.cancel(ctx)
                self.report({'WARNING'},str(e))
                return {'CANCELLED'}
            self.area.header_text_set(f'G/R/S  {self.mode} {amount:.4f}    X/Y/Z  {self.axis}    P  {self.pivot}    Shift 微调    Ctrl 吸附')
        return {'RUNNING_MODAL'}
