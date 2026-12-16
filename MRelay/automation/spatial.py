# SPDX-License-Identifier: GPL-3.0-only
"""World, orientation, cursor, selection and local topology actions."""
from pathlib import Path
import math
import bpy
import bmesh
from mathutils import Matrix,Vector
from .studio_actions import done,obj
from . import mesh_trial


def align_surface(ctx,target,source,edge,face=None,position=.5,roll=0.,offset=0.,reverse=False):
    """Align X along an edge, Z to the incident face, then rotate about X."""
    dest,ref=obj(ctx,target),obj(ctx,source)
    if dest==ref or not dest.is_editable or dest.constraints or dest.animation_data or ref.type!='MESH':
        raise ValueError('需要独立的目标对象和参考网格')
    if not 0<=edge<len(ref.data.edges) or not all(math.isfinite(x) for x in [position,roll,offset]):
        raise ValueError('无效的边或坐标')
    ids=list(ref.data.edges[edge].vertices)
    if reverse:ids.reverse()
    mat=ref.matrix_world
    a,b=[mat@ref.data.vertices[j].co for j in ids]
    key=tuple(sorted(ids))
    faces=[f for f in ref.data.polygons if key in f.edge_keys and (face is None or face==f.index)]
    if not faces or (a-b).length<1e-8:raise ValueError('请指定边的相邻面')
    x=(b-a).normalized()
    n=mat.inverted().transposed().to_3x3()@faces[0].normal
    y=n.cross(x).normalized()
    if y.length<1e-6:raise ValueError('法线与参考边重合')
    z=x.cross(y)
    rot=Matrix((x,y,z)).transposed()@Matrix.Rotation(math.radians(roll),3,'X')
    goal=Matrix.LocRotScale(a.lerp(b,position)+z*offset,rot.to_quaternion(),dest.matrix_world.to_scale())
    orig=dest.matrix_basis.copy()
    dest.matrix_world=goal
    ctx.view_layer.update()
    from .last_tools import _close
    if not _close(dest.matrix_world,goal):
        dest.matrix_basis=orig
        ctx.view_layer.update()
        raise ValueError('当前父级不能保持局部正交坐标')
    return done('align_surface',edge=edge,face=faces[0].index)


def align_bounds(ctx,names,source=None,axis='X',side='CENTER',anchor='first',gap=0.):
    from .maintenance import _bounds
    if axis not in ('X','Y','Z') or side not in ('MIN','MAX','CENTER') or len(names)<2 or not math.isfinite(gap):
        raise ValueError('需要多个网格和有效的轴向')
    rot,bounds=_bounds(ctx,names,source)
    items=[obj(ctx,n) for n in names]
    if any(o.parent or o.constraints or o.animation_data or o.library or any(o.lock_location) for o in items):
        raise ValueError('请选择可平移的独立对象')
    idx='XYZ'.index(axis)
    values=[{'MIN':lo[idx],'MAX':hi[idx],'CENTER':(lo[idx]+hi[idx])/2}[side] for lo,hi in bounds]
    axisvec=rot.col[idx]
    ref={'first':values[0],'last':values[-1],'cursor':axisvec.dot(ctx.scene.cursor.location),
         'min':min(values),'max':max(values),'average':sum(values)/len(values),'world':0.}[anchor]
    for j,(o,current) in enumerate(zip(items,values)):
        if (anchor=='first' and j==0) or (anchor=='last' and j==len(items)-1):continue
        o.location+=axisvec*(ref+gap-current)
    ctx.view_layer.update()
    return done('align_bounds',axis=axis,reference=ref,mode=side)


def cursor_selection(ctx,mode='median',orientation='normal'):
    """Use active edit history when possible and transform normals by inverse transpose."""
    if orientation not in ('normal','object','world','keep'):raise ValueError('未知游标朝向')
    cursor=ctx.scene.cursor
    o=ctx.object
    normal=None
    if mode=='origin':
        loc=Vector()
    elif not o:raise ValueError('没有活动对象')
    elif ctx.mode=='EDIT_MESH':
        bm=bmesh.from_edit_mesh(o.data)
        active=bm.select_history.active or bm.faces.active
        vs=[v for v in bm.verts if v.select and not v.hide]
        if not vs:raise ValueError('没有可见选点')
        if mode=='active' and active is not None:
            vs=[active] if isinstance(active,bmesh.types.BMVert) else list(active.verts)
            normal=active.normal.copy() if hasattr(active,'normal') else None
        if normal is None:normal=sum((v.normal for v in vs),Vector())
        normal=o.matrix_world.to_3x3().inverted().transposed()@normal
        pts=[o.matrix_world@v.co for v in vs]
    else:
        pts=[o.matrix_world.translation] if mode=='active' else [ob.matrix_world.translation for ob in ctx.selected_objects]
        if not pts:raise ValueError('没有选中对象')
    if mode!='origin':
        if mode in ('active','median'):loc=sum(pts,Vector())/len(pts)
        elif mode=='bounds':loc=Vector((min(values)+max(values))*.5 for values in zip(*pts))
        else:raise ValueError('未知位置')
    if orientation=='world' or mode=='origin' and orientation!='keep':rot=Matrix.Identity(3)
    elif orientation=='keep':rot=cursor.matrix.to_3x3()
    elif orientation=='normal' and normal is not None and normal.length>1e-7:rot=normal.to_track_quat('Z','Y').to_matrix()
    else:rot=o.matrix_world.to_quaternion().to_matrix()
    cursor.matrix=Matrix.LocRotScale(loc,rot.to_quaternion(),None)
    return done('cursor_selection',mode=mode,location=list(loc))


def switch_mode(ctx,mode='toggle',extend=False,expand=False):
    if not ctx.object:raise ValueError('请选择对象')
    if mode=='toggle':mode='OBJECT' if ctx.mode!='OBJECT' else 'EDIT'
    if mode in ('VERT','EDGE','FACE'):
        if ctx.object.type!='MESH':raise ValueError('仅适用网格')
        if ctx.mode!='EDIT_MESH':bpy.ops.object.mode_set(mode='EDIT')
        index=('VERT','EDGE','FACE').index(mode)
        cur=ctx.tool_settings.mesh_select_mode
        if cur[index] and (extend or sum(cur)==1):result={'FINISHED'}
        else:result=bpy.ops.mesh.select_mode(type=mode,use_extend=extend,use_expand=expand,action='ENABLE')
    elif mode in ('EDIT','OBJECT'):
        if mode=='EDIT' and ctx.object.type not in ('MESH','CURVE','FONT','SURFACE','ARMATURE','LATTICE','GREASEPENCIL','META'):
            raise ValueError('该对象不支持编辑')
        result=bpy.ops.object.mode_set(mode=mode)
    else:raise ValueError(mode)
    if 'FINISHED' not in result:raise ValueError('模式切换被取消')
    return done('switch_mode',mode=ctx.mode,selection=list(ctx.tool_settings.mesh_select_mode))


def cleanup_mesh(ctx,target,distance=.00001,angle=.1,remove_loose=True,recalculate=True,closed=True):
    """Attempt repairs on a copy, validate before swapping and retain a mesh backup."""
    if not 0<=distance<1 or not 0<=angle<=15:raise ValueError('清理阈值无效')
    o=obj(ctx,target)
    def apply(bm):
        before=[len(bm.verts),len(bm.edges),len(bm.faces)]
        if distance:
            bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=distance)
            bmesh.ops.dissolve_degenerate(bm,edges=list(bm.edges),dist=distance)
        if remove_loose:
            wires=[e for e in bm.edges if not e.link_faces]
            if wires:bmesh.ops.delete(bm,geom=wires,context='EDGES')
            loose=[v for v in bm.verts if not v.link_edges]
            if loose:bmesh.ops.delete(bm,geom=loose,context='VERTS')
        if not bm.faces:raise ValueError('清理后没有面')
        if recalculate:bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
        bm.normal_update()
        if angle:
            edges=[e for e in bm.edges if e.is_contiguous and not e.seam and e.smooth]
            if edges:bmesh.ops.dissolve_limit(bm,angle_limit=math.radians(angle),verts=[],edges=edges,
                delimit={'NORMAL','MATERIAL','SEAM','SHARP','UV'},use_dissolve_boundaries=False)
        return dict(kind='cleanup_mesh',before=before,after=[len(bm.verts),len(bm.edges),len(bm.faces)])
    return mesh_trial.trial(ctx,o,apply,closed,scope=[o])


def world_texture(ctx,path,strength=1.,angle=0.,pack=False):
    path=Path(path)
    if not path.is_absolute() or not path.is_file() or path.suffix.lower() not in {'.hdr','.exr','.png','.jpg','.jpeg'}:
        raise ValueError('需要本地环境贴图')
    if not math.isfinite(strength) or strength<0 or not math.isfinite(angle):raise ValueError('无效灯光参数')
    image=bpy.data.images.load(str(path),check_existing=False)
    world=bpy.data.worlds.new(path.stem)
    try:
        if pack:image.pack()
        world.use_nodes=True
        tree=world.node_tree
        bg=next(n for n in tree.nodes if n.type=='BACKGROUND')
        tex=tree.nodes.new('ShaderNodeTexEnvironment')
        mapping=tree.nodes.new('ShaderNodeMapping')
        coord=tree.nodes.new('ShaderNodeTexCoord')
        mapping.inputs['Rotation'].default_value.z=math.radians(angle)
        tex.image=image
        bg.inputs['Strength'].default_value=strength
        for n,j in enumerate([tex,mapping,coord]):j.location=(bg.location.x-(n+1)*310,bg.location.y)
        tree.links.new(coord.outputs['Generated'],mapping.inputs['Vector'])
        tree.links.new(mapping.outputs['Vector'],tex.inputs['Vector'])
        tree.links.new(tex.outputs['Color'],bg.inputs['Color'])
        ctx.scene.world=world
    except Exception:
        bpy.data.worlds.remove(world)
        if not image.users:bpy.data.images.remove(image)
        raise
    return done('world_texture',world=world.name,image=image.name)


TOOLS={fn.__name__:fn for fn in (world_texture,switch_mode,align_surface,align_bounds,cursor_selection,cleanup_mesh)}


def bake_local(ctx,target,rotation=True,scale=True,location=False):
    """Apply local transforms to all shape keys and stashed meshes, preserving child poses."""
    from .hard_surface import PREFIX
    from .last_tools import _close
    o=obj(ctx,target)
    if o.type!='MESH' or o.mode!='OBJECT' or not o.is_editable or o.constraints or o.animation_data or o.modifiers:
        raise ValueError('仅限可编辑的静态网格')
    if any(not c.is_editable or c.parent_type!='OBJECT' for c in o.children):
        raise ValueError('无法补偿受限制的子级')
    old=o.matrix_basis.copy()
    t,q,s=old.decompose()
    desired=Matrix.LocRotScale(None if location else t,None if rotation else q,None if scale else s)
    change=desired.inverted()@old
    if abs(change.determinant())<1e-9:raise ValueError('变换不可逆')
    previous={c:(c.matrix_parent_inverse.copy(),c.matrix_world.copy()) for c in o.children}
    data={k:o[k] for k in o.keys() if (k.startswith(PREFIX) or k==mesh_trial.STASH) and isinstance(o[k],bpy.types.Mesh)}
    data[None]=o.data
    copies=[]
    try:
        for key,mesh in data.items():
            new=mesh.copy()
            copies.append(new)
            new.transform(change,shape_keys=True)
            if change.is_negative:new.flip_normals()
            new.update()
            if key:o[key]=new
            else:o.data=new
        o.matrix_basis=desired
        for c,(inv,world) in previous.items():c.matrix_parent_inverse=change@inv
        ctx.view_layer.update()
        if not _close(o.matrix_basis,desired) or any(not _close(c.matrix_world,m) for c,(_,m) in previous.items()):
            raise ValueError('变换后子级位置不一致')
    except Exception:
        for key,mesh in data.items():
            if key:o[key]=mesh
            else:o.data=mesh
        o.matrix_basis=old
        for c,(inv,_) in previous.items():c.matrix_parent_inverse=inv
        for mesh in copies:
            if not mesh.users:bpy.data.meshes.remove(mesh)
        ctx.view_layer.update()
        raise
    return done('bake_local',meshes=len(copies),children=len(previous))


def cycle_camera(ctx,action='next',target=None,visible_only=False,all_views=False):
    candidates=sorted((o for o in ctx.scene.objects if o.type=='CAMERA' and
                       (not visible_only or (o.name in ctx.view_layer.objects and o.visible_get()))),key=lambda o:o.name.casefold())
    if not candidates:raise ValueError('没有可用相机')
    prev=ctx.scene.camera
    if action=='active':
        cam=obj(ctx,target) if target else ctx.object
        if cam not in candidates:raise ValueError('请选择可用相机')
    elif action in ('next','previous'):
        step=1 if action=='next' else -1
        cam=candidates[(candidates.index(prev)+step)%len(candidates)] if prev in candidates else candidates[0 if step==1 else -1]
    else:raise ValueError(action)
    ctx.scene.camera=cam
    from .workspace_ops import viewport
    if all_views:
        areas=[a for win in ctx.window_manager.windows if win.scene==ctx.scene for a in win.screen.areas if a.type=='VIEW_3D']
    else:areas=[viewport(ctx)[0]]
    for area in areas:
        space=area.spaces.active
        space.camera=cam
        space.region_3d.view_perspective='CAMERA'
        area.tag_redraw()
    return done('cycle_camera',camera=cam.name,views=len(areas))


def clean_document(ctx,action='preview',names=(),orphans=False):
    """Explicit scene-local unlink with preservation of other scenes and linked assets."""
    eligible={o.name:o for o in ctx.scene.objects if o.is_editable and not o.library and not o.asset_data
              and not o.use_fake_user and len(o.users_scene)==1 and all(not c.asset_data and not c.library for c in o.users_collection)}
    if action=='preview':return done('clean_document',objects=sorted(eligible))
    if action!='unlink' or not names or not set(names)<=eligible.keys():raise ValueError('请明确指定可解除关联的对象')
    targets=set(eligible[n] for n in names)
    users=bpy.data.user_map(subset=targets)
    for o in targets:
        if any(r!=ctx.scene and r not in targets and r not in list(o.users_collection) for r in users[o]):
            raise ValueError('对象仍被其他数据引用')
    original={o:list(o.users_collection) for o in targets}
    camera=ctx.scene.camera
    try:
        if camera in targets:ctx.scene.camera=None
        for o,collections in original.items():
            for c in collections:c.objects.unlink(o)
    except Exception:
        for o,collections in original.items():
            for c in collections:
                if o.name not in c.objects:c.objects.link(o)
        ctx.scene.camera=camera
        raise
    if orphans:
        bpy.data.batch_remove(ids=[o for o in targets if not o.users])
    return done('clean_document',removed=list(names))


TOOLS.update(bake_local=bake_local,cycle_camera=cycle_camera,clean_document=clean_document)

def punch_contours(ctx,target,loops,direction=None,depth=None,margin=.0001,overshoot=0.,cleanup=True,preview=False):
    """Punch coplanar outlines with nested holes using even-odd fill."""
    from mathutils.geometry import delaunay_2d_cdt
    from . import extra_mesh_punch as punch,extra_mesh as xm
    o=obj(ctx,target)
    mesh_trial.validate(o,scaled=True)
    if not loops or any(len(loop)<3 for loop in loops) or not 3<=sum(map(len,loops))<=1500:
        raise ValueError('轮廓范围无效')
    points=[Vector(p) for loop in loops for p in loop]
    if any(len(p)!=3 or not all(map(math.isfinite,p)) for p in points) or not math.isfinite(margin) or margin<=0:
        raise ValueError('轮廓坐标或间隙无效')
    origin=points[0]
    n=sum(((points[i]-origin).cross(points[i+1]-origin) for i in range(1,len(loops[0])-1)),Vector())
    if n.length<1e-9:raise ValueError('轮廓面积不足')
    n.normalize()
    u=(points[1]-origin).normalized()
    v=n.cross(u)
    if v.length<.999 or any(abs((p-origin).dot(n))>1e-5 for p in points):
        raise ValueError('轮廓需共面')
    d=-n if direction is None else Vector(direction).normalized()
    if len(d)!=3 or not all(map(math.isfinite,d)) or abs(d.dot(n))<1e-5:
        raise ValueError('方向与轮廓相切')
    xy=[Vector(((p-origin).dot(u),(p-origin).dot(v))) for p in points]
    edges=[]
    base=0
    for loop in loops:
        count=len(loop)
        edges.extend((base+j,base+(j+1)%count) for j in range(count))
        base+=count
    coords,_,tris,links,_,_=delaunay_2d_cdt(xy,edges,[],0,1e-7)
    if len(coords)!=len(points) or any(len(a)!=1 for a in links):raise ValueError('轮廓有交叉或重合')
    lookup=[ids[0] for ids in links]
    def inside(point):
        x,y=point
        return sum(1 for i,j in edges if (xy[i].y>y)!=(xy[j].y>y)
                   and x<xy[i].x+(xy[j].x-xy[i].x)*(y-xy[i].y)/(xy[j].y-xy[i].y))%2
    faces=[]
    for tri in tris:
        if inside(sum((coords[j] for j in tri),Vector((0,0)))/3):
            ordering=tri if n.dot(d)<0 else list(reversed(tri))
            faces.append([lookup[j] for j in ordering])
    if not faces:raise ValueError('没有可用面域')
    mesh=bpy.data.meshes.new('MRelay contours')
    ref=None
    try:
        mesh.from_pydata([tuple(p-origin) for p in points],[],faces)
        mesh.update()
        ref=bpy.data.objects.new(mesh.name,mesh)
        ctx.collection.objects.link(ref)
        ref.location=origin
        ctx.view_layer.update()
        result=punch.punch_sweep(ctx,target,faces=list(range(len(faces))),source=ref.name,mode='vector',
                   direction=d,depth=depth,margin=margin,overshoot=overshoot,cleanup=cleanup,preview=preview)
        result['operation'].update(kind='punch_contours',loops=len(loops))
        return result
    finally:
        if ref:bpy.data.objects.remove(ref,do_unlink=True)
        if not mesh.users:bpy.data.meshes.remove(mesh)


TOOLS['punch_contours']=punch_contours

def organize_collection(ctx,names,label,parent=None,move=False,merge=False):
    objects=[obj(ctx,n) for n in names]
    root=bpy.data.collections[parent] if parent else ctx.scene.collection
    dest=bpy.data.collections.get(label)
    if not label.strip() or not objects or len(set(objects))!=len(objects) or (dest and not merge):
        raise ValueError('名称冲突或重复成员')
    if root.library or (dest and (dest.library or dest==root or root in list(dest.children_recursive))):
        raise ValueError('不可编辑或会造成集合循环')
    old={o:list(o.users_collection) for o in objects}
    shared={c for s in bpy.data.scenes if s!=ctx.scene for c in [s.collection,*s.collection.children_recursive]}
    if move and any(c.library or c.asset_data or c in shared for cols in old.values() for c in cols):
        raise ValueError('请勿移动共享集合或资产中的对象')
    create=dest is None
    if create:dest=bpy.data.collections.new(label)
    added=False
    try:
        if dest.name not in root.children:
            root.children.link(dest)
            added=True
        for o,cols in old.items():
            if dest not in cols:dest.objects.link(o)
            if move:
                for c in cols:
                    if c!=dest:c.objects.unlink(o)
    except Exception:
        for o,cols in old.items():
            for col in cols:
                if o.name not in col.objects:col.objects.link(o)
            if dest not in cols and o.name in dest.objects:dest.objects.unlink(o)
        if added:root.children.unlink(dest)
        if create:bpy.data.collections.remove(dest)
        raise
    return done('organize_collection',collection=dest.name,objects=names)


def expand_instance(ctx,target,linked=False,hide_original=True):
    """Realize nested static collection instances with offsets and shared data reuse."""
    instance=obj(ctx,target)
    if instance.instance_type!='COLLECTION' or not instance.instance_collection:raise ValueError('需要集合实例')
    result=[]
    copies={}
    def visit(col,mat,stack):
        if col in stack or len(stack)>32:raise ValueError('循环或过深的实例关系')
        base=mat@Matrix.Translation(-col.instance_offset)
        for ob in col.all_objects:
            if len(result)>=4096 or ob.animation_data or ob.constraints:raise ValueError('实例过大或包含动画和约束')
            world=base@ob.matrix_world
            if ob.instance_type=='COLLECTION' and ob.instance_collection:
                visit(ob.instance_collection,world,stack+[col])
                continue
            if ob.instance_type!='NONE':raise ValueError('不支持的实例类型')
            from .last_tools import _close
            if not _close(world,Matrix.LocRotScale(*world.decompose())):raise ValueError('实例结果包含剪切')
            clone=ob.copy()
            result.append(clone)
            clone.parent=None
            if ob.data and not linked:
                if ob.data not in copies:copies[ob.data]=ob.data.copy()
                clone.data=copies[ob.data]
            ctx.collection.objects.link(clone)
            clone.matrix_world=world
    try:
        visit(instance.instance_collection,instance.matrix_world,[])
        if not result:raise ValueError('无可拆解对象')
        if hide_original:
            instance.hide_set(True)
            instance.hide_render=True
        ctx.view_layer.update()
    except Exception:
        for o in result:bpy.data.objects.remove(o,do_unlink=True)
        if copies:bpy.data.batch_remove(ids=list(copies.values()))
        raise
    return done('expand_instance',objects=[o.name for o in result],retained_instance=target)


def view_profile(ctx,label,action='save'):
    import json
    from .canvases import _state,_restore
    from .workspace_ops import viewport
    area,s=viewport(ctx)
    profiles=json.loads(ctx.scene.get('_mr_profiles','{}'))
    if not label.strip():raise ValueError('需要预设名称')
    if action=='save':
        profiles[label]=dict(view=_state(s),clip=[s.clip_start,s.clip_end],
                             flags={k:getattr(s.overlay,k) for k in ('show_floor','show_axis_x','show_axis_y','show_axis_z','show_wireframes','show_cursor','show_text','show_extras')})
    elif action=='apply':
        profile=profiles[label]
        _restore(s,profile['view'])
        s.clip_start,s.clip_end=profile['clip']
        for k,v in profile['flags'].items():setattr(s.overlay,k,v)
        area.tag_redraw()
    elif action=='remove':del profiles[label]
    elif action!='list':raise ValueError(action)
    if action in ('save','remove'):ctx.scene['_mr_profiles']=json.dumps(profiles)
    return done('view_profile',labels=list(profiles))


TOOLS.update(organize_collection=organize_collection,expand_instance=expand_instance,view_profile=view_profile)
