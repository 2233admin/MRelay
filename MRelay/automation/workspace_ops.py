# SPDX-License-Identifier: GPL-3.0-only
"""Opt-in Blender view, selection, lighting and asset operations."""
import bpy
import math
from mathutils import Vector,Matrix
from .studio_actions import obj,done,_objects,free
from . import mesh_trial
TOOLS={}
def tool(f):
    TOOLS[f.__name__]=f
    return f


def viewport(ctx):
    if ctx.screen is None:raise ValueError('需要工作区')
    areas=[a for a in ctx.screen.areas if a.type=='VIEW_3D']
    if not areas:raise ValueError('当前工作区没有 3D 视图')
    area=ctx.area if ctx.area in areas else max(areas,key=lambda a:a.width*a.height)
    return area,area.spaces.active


@tool
def view(ctx,action,value=None,names=()):
    area,s=viewport(ctx)
    rv=s.region_3d
    flags={'grid':(s.overlay,'show_floor'),'wire':(s.overlay,'show_wireframes'),
        'outline':(s.overlay,'show_outline_selected'),'overlay':(s.overlay,'show_overlays'),
        'annotation':(s.overlay,'show_annotation'),'cavity':(s.shading,'show_cavity'),
        'sidebar':(s,'show_region_ui'),'toolbar':(s,'show_region_toolbar'),
        'header':(s,'show_region_header')}
    if action in flags:
        owner,key=flags[action]
        if not hasattr(owner,key):raise ValueError('当前版本不支持此视图属性')
        value=not getattr(owner,key) if value is None else bool(value)
        setattr(owner,key,value)
    elif action=='curvature':
        s.shading.show_cavity=True
        s.shading.cavity_type=value or 'SCREEN'
    elif action=='shading':
        s.shading.type=value
    elif action=='matcap':
        if value and value not in {l.name for l in ctx.preferences.studio_lights if l.type=='MATCAP'}:
            raise ValueError('未找到 MatCap')
        s.shading.light='MATCAP'
        if value:s.shading.studio_light=value
        value=s.shading.studio_light
    elif action=='light_angle':
        s.shading.studiolight_rotate_z=float(value)
    elif action=='clip':
        lo,hi=value
        if not .000001<=lo<hi:raise ValueError('无效裁剪区间')
        s.clip_start=lo
        s.clip_end=hi
    elif action=='projection':
        rv.view_perspective=value or ('ORTHO' if rv.view_perspective=='PERSP' else 'PERSP')
        value=rv.view_perspective
    elif action=='axis':
        normal=Vector({'TOP':(0,0,1),'BOTTOM':(0,0,-1),'RIGHT':(1,0,0),'LEFT':(-1,0,0),
                       'FRONT':(0,-1,0),'BACK':(0,1,0)}[value])
        rv.view_rotation=(-normal).to_track_quat('-Z','Y')
        rv.view_perspective='ORTHO'
    elif action=='focus':
        ctx.view_layer.update()
        pts=[o.matrix_world@Vector(c) for o in _objects(ctx,names) for c in o.bound_box]
        center=sum(pts,Vector())/len(pts)
        rv.view_location=center
        rv.view_distance=max(.01,max((p-center).length for p in pts)*2.7)
    elif action=='reset':
        rv.view_location=(0,0,0)
        rv.view_distance=10
        rv.view_rotation=Vector((-1,1,-1)).to_track_quat('-Z','Y')
        rv.view_perspective='PERSP'
    else:raise ValueError('未知视图动作')
    area.tag_redraw()
    return done('view',action=action,value=value)


@tool
def scene_preset(ctx,action,value):
    s=ctx.scene
    if action=='snap':
        t=s.tool_settings
        if value:
            t.snap_elements=set(value)
        t.use_snap=bool(value)
    elif action=='orientation':
        s.transform_orientation_slots[0].type=value
    elif action=='pivot':
        s.tool_settings.transform_pivot_point=value
    elif action=='workspace':
        if not ctx.window or value not in bpy.data.workspaces:raise ValueError('指定工作区不可用')
        ctx.window.workspace=bpy.data.workspaces[value]
    elif action=='resolution':
        w,h=value
        if not 4<=min(w,h)<=max(w,h)<=16384:raise ValueError('分辨率超限')
        s.render.resolution_x,s.render.resolution_y=int(w),int(h)
    elif action=='eevee':
        if not isinstance(value,int) or not 1<=value<=4096:raise ValueError('采样数无效')
        if not hasattr(s,'eevee') or not hasattr(s.eevee,'taa_render_samples'):raise ValueError('当前版本不提供 EEVEE 采样设置')
        s.render.engine='BLENDER_EEVEE'
        s.eevee.taa_render_samples=value
    else:raise ValueError('未知场景选项')
    return done('scene_preset',action=action,value=value)


@tool
def world(ctx,label='Environment',color=(.1,.1,.1,1),strength=1,density=0):
    if strength<0 or density<0 or len(color)!=4:raise ValueError('世界参数无效')
    w=bpy.data.worlds.new(label)
    try:
        w.use_nodes=True
        nodes=w.node_tree.nodes
        bg=next(n for n in nodes if n.type=='BACKGROUND')
        bg.inputs['Color'].default_value=color
        bg.inputs['Strength'].default_value=strength
        if density:
            out=next(n for n in nodes if n.type=='OUTPUT_WORLD')
            v=nodes.new('ShaderNodeVolumePrincipled')
            v.inputs['Density'].default_value=density
            w.node_tree.links.new(v.outputs[0],out.inputs['Volume'])
        ctx.scene.world=w
    except Exception:
        bpy.data.worlds.remove(w)
        raise
    return done('world',world=w.name)


@tool
def material_pick(ctx,target,source,face=0):
    src=obj(ctx,source)
    dest=obj(ctx,target)
    if src.type!='MESH' or dest.type!='MESH' or not 0<=face<len(src.data.polygons):
        raise ValueError('源面无效')
    mat=src.material_slots[src.data.polygons[face].material_index].material if src.material_slots else None
    if mat is None:raise ValueError('源面没有材质')
    if dest.data.users>1:dest.data=dest.data.copy()
    if dest.material_slots:dest.active_material=mat
    else:dest.data.materials.append(mat)
    return done('material_pick',material=mat.name)


@tool
def bevel_shader(ctx,target,radius=.01):
    o=obj(ctx,target)
    if o.type!='MESH' or not 0<=radius<=100:raise ValueError('目标或半径无效')
    mat=o.active_material.copy() if o.active_material else bpy.data.materials.new('Edge finish')
    try:
        mat.use_nodes=True
        tree=mat.node_tree
        shader=next((n for n in tree.nodes if n.type=='BSDF_PRINCIPLED'),None)
        if not shader:raise ValueError('材质缺少 Principled 节点')
        normal=shader.inputs['Normal']
        node=tree.nodes.get('MRelay_Bevel')
        if node is None:
            node=tree.nodes.new('ShaderNodeBevel')
            node.name='MRelay_Bevel'
            if normal.links:tree.links.new(normal.links[0].from_socket,node.inputs['Normal'])
            tree.links.new(node.outputs['Normal'],normal)
        node.inputs['Radius'].default_value=radius
        if o.data.users>1:o.data=o.data.copy()
        if o.material_slots:o.active_material=mat
        else:o.data.materials.append(mat)
    except Exception:
        bpy.data.materials.remove(mat)
        raise
    return done('bevel_shader',material=mat.name,engine='CYCLES')


@tool
def modifier(ctx,target,action,axis='X',source=None):
    o=obj(ctx,target)
    if o.type!='MESH' or axis not in ('X','Y','Z'):raise ValueError('目标或轴无效')
    if action in ('mirror','slide'):
        ref=obj(ctx,source) if source else None
        if ref==o or (action=='slide' and (not ref or ref.type!='MESH')):
            raise ValueError('需要不同的投射目标')
        m=o.modifiers.new('MRelay_'+action,'MIRROR' if action=='mirror' else 'SHRINKWRAP')
        if action=='mirror':
            m.use_axis=tuple(c==axis for c in 'XYZ')
            m.mirror_object=ref
        else:
            m.target=ref
            m.show_in_editmode=True
            m.show_on_cage=True
        o['_mr_'+action]=m.name
        return done('modifier',name=m.name)
    if action not in ('unmirror','finish_slide'):raise ValueError('未知修改器操作')
    label='mirror' if action=='unmirror' else 'slide'
    m=next((m for m in reversed(list(o.modifiers)) if m.name==o.get('_mr_'+label) and m.type==('MIRROR' if label=='mirror' else 'SHRINKWRAP')),None)
    if not m:raise ValueError('未找到受管理的修改器')
    if action=='unmirror':o.modifiers.remove(m)
    else:
        if len(o.modifiers)!=1 or o.data.shape_keys:raise ValueError('应用投射需要单一修改器')
        evaluated=o.evaluated_get(ctx.evaluated_depsgraph_get())
        mesh=bpy.data.meshes.new_from_object(evaluated)
        old=o.data
        o.modifiers.remove(m)
        o.data=mesh
        o[mesh_trial.STASH]=old
    del o['_mr_'+label]
    return done('modifier',action=action)


@tool
def hierarchy(ctx,target,action,other=None):
    root=obj(ctx,target)
    if action=='add':
        member=obj(ctx,other)
        free(member)
        if member==root or root in member.children_recursive:raise ValueError('层级循环')
        inv=root.matrix_world.inverted()
        member.parent=root
        member.matrix_parent_inverse=inv
    elif action=='detach':
        m=root.matrix_world.copy()
        if root.constraints or root.animation_data:raise ValueError('需要静态对象')
        root.parent=None
        root.matrix_world=m
    elif action=='size':
        if root.type!='EMPTY' or not float(other)>0:raise ValueError('需要空物体和正尺寸')
        root.empty_display_size=float(other)
    elif action=='unique':
        if root.data is None:raise ValueError('没有可复制的数据块')
        root.data=root.data.copy()
    elif action=='remove_collection':
        if len(root.users_collection)<2 or other not in {c.name for c in root.users_collection}:
            raise ValueError('保留至少一个集合')
        bpy.data.collections[other].objects.unlink(root)
    elif action=='move':
        free(root)
        root.location=Vector(other)
    else:raise ValueError('未知层级操作')
    ctx.view_layer.update()
    return done('hierarchy',target=target,action=action)


@tool
def asset(ctx,label,action,value=None):
    source=bpy.data.collections.get(label)
    if not source:raise ValueError('找不到集合')
    if action=='mark':
        source.asset_mark()
    elif action=='unmark':
        if not source.asset_data:raise ValueError('当前集合不是资产')
        source.asset_clear()
    elif action=='variant':
        clone=source.copy()
        clone.name=value or label+' Variant'
        clone.asset_mark()
        label=clone.name
    elif action=='origin':
        source.instance_offset=Vector(value)
    elif action=='instance':
        instance=bpy.data.objects.new(label,None)
        instance.instance_type='COLLECTION'
        instance.instance_collection=source
        instance.location=ctx.scene.cursor.location
        try:ctx.collection.objects.link(instance)
        except Exception:
            bpy.data.objects.remove(instance,do_unlink=True)
            raise
        return done('asset',instance=instance.name)
    else:raise ValueError('未知资产操作')
    return done('asset',collection=label,action=action)


@tool
def game_copy(ctx,names,label='Game',triangulate=True):
    """Bake static evaluated geometry to an isolated collection in world coordinates."""
    from . import geometry_gate
    import bmesh
    obs=_objects(ctx,names)
    if bpy.data.collections.get(label) or any(o.type!='MESH' or o.find_armature() or o.data.shape_keys or o.animation_data for o in obs):
        raise ValueError('使用未占用的集合名及无骨架、无形态键、无动画的静态网格')
    dest=bpy.data.collections.new(label)
    dest['_mr_game']=True
    ctx.scene.collection.children.link(dest)
    keep=False
    made=[]
    meshes=[]
    try:
        ctx.view_layer.update()
        graph=ctx.evaluated_depsgraph_get()
        for o in obs:
            ev=o.evaluated_get(graph)
            mesh=bpy.data.meshes.new_from_object(ev,preserve_all_data_layers=True,depsgraph=graph)
            meshes.append(mesh)
            mesh.transform(ev.matrix_world)
            if ev.matrix_world.to_3x3().determinant()<0:mesh.flip_normals()
            if triangulate:
                bm=bmesh.new()
                try:
                    bm.from_mesh(mesh)
                    bmesh.ops.triangulate(bm,faces=list(bm.faces))
                    bm.to_mesh(mesh)
                finally:bm.free()
            mesh.update()
            copy=bpy.data.objects.new(label+'_'+o.name,mesh)
            made.append(copy)
            copy['_mr_game']=True
            dest.objects.link(copy)
        ctx.view_layer.update()
        report=geometry_gate.inspect(ctx,made,False)
        keep=report['passed']
        report['operation']=dict(kind='game_copy',collection=label,objects=[o.name for o in made])
        return report
    finally:
        if not keep:
            for o in made:bpy.data.objects.remove(o,do_unlink=True)
            for m in meshes:
                if not m.users:bpy.data.meshes.remove(m)
            bpy.data.collections.remove(dest)


@tool
def game_visibility(ctx,label,visible):
    c=bpy.data.collections.get(label)
    if not c or not c.get('_mr_game'):raise ValueError('需要由 game_copy 创建的集合')
    c.hide_viewport=c.hide_render=not visible
    return done('game_visibility',collection=label,visible=visible)


@tool
def apply_static(ctx,target,scale=True,rotation=True):
    o=obj(ctx,target)
    free(o)
    if o.type!='MESH' or o.data.shape_keys or o.children or o.modifiers or any(k.startswith(('_mr_saved_mesh_',mesh_trial.STASH)) for k in o.keys()):
        raise ValueError('需要没有快照、修改器和子级的独立静态网格')
    ctx.view_layer.update()
    matrix=o.matrix_world.copy()
    pos,rot,size=matrix.decompose()
    if abs(matrix.to_3x3().determinant())<1e-9:raise ValueError('不可逆变换')
    new=Matrix.LocRotScale(pos,None if rotation else rot,None if scale else size)
    transform=new.inverted()@matrix
    mesh=o.data.copy()
    mesh.transform(transform)
    if transform.to_3x3().determinant()<0:mesh.flip_normals()
    mesh.update()
    o.data=mesh
    o.matrix_world=new
    ctx.view_layer.update()
    return done('apply_static',object=target)


@tool
def render_copy(ctx,path):
    """Render without changing project output settings or overwriting files."""
    from pathlib import Path
    import tempfile
    dest=Path(path)
    if dest.suffix.lower()!='.png' or not dest.is_absolute() or dest.exists() or not dest.parent.is_dir():
        raise ValueError('需要未占用的 PNG 绝对路径')
    if not ctx.scene.camera:raise ValueError('需要活动相机')
    r=ctx.scene.render
    prev=(r.filepath,r.image_settings.file_format,r.use_file_extension,r.use_compositing,r.use_sequencer)
    try:
        with tempfile.TemporaryDirectory() as folder:
            temp=Path(folder)/'preview.png'
            r.use_compositing=False
            r.use_sequencer=False
            r.filepath=str(temp)
            r.image_settings.file_format='PNG'
            r.use_file_extension=True
            if 'FINISHED' not in bpy.ops.render.render(write_still=True):
                raise ValueError('渲染失败')
            with dest.open('xb') as f:f.write(temp.read_bytes())
    finally:
        r.filepath,r.image_settings.file_format,r.use_file_extension,r.use_compositing,r.use_sequencer=prev
    return done('render_copy',path=str(dest))

@tool
def boundary_curve(ctx,target,faces,thickness=.005):
    from .kernels.border import border
    o=obj(ctx,target)
    if o.type!='MESH' or not faces or min(faces)<0 or max(faces)>=len(o.data.polygons) or thickness<0:
        raise ValueError('需要网格和有效面索引')
    loops=border([list(o.data.polygons[i].vertices) for i in sorted(set(faces))])
    if not loops:raise ValueError('选区没有边界')
    data=bpy.data.curves.new('Contour','CURVE')
    data.dimensions='3D'
    data.bevel_depth=thickness
    for loop in loops:
        s=data.splines.new('POLY')
        s.points.add(len(loop)-1)
        for p,i in zip(s.points,loop):p.co=(*o.data.vertices[i].co,1)
        s.use_cyclic_u=True
    out=bpy.data.objects.new('Contour',data)
    ctx.collection.objects.link(out)
    out.matrix_world=o.matrix_world.copy()
    return done('boundary_curve',object=out.name,loops=len(loops))


@tool
def ink_import(ctx,strokes,camera=None,tolerance=.001,thickness=.002,distance=1):
    from .kernels.stroke_filter import stroke_filter
    from .art_ops import camera_ink
    if not 0<len(strokes)<=512 or sum(map(len,strokes))>50000 or any(len(line)>4096 for line in strokes):
        raise ValueError('笔迹数量超限')
    paths=[stroke_filter(line,tolerance) for line in strokes]
    created=[]
    try:
        for line in paths:
            r=camera_ink(ctx,line,camera,distance,thickness)
            created.append(r['operation']['object'])
    except Exception:
        for n in created:
            o=bpy.data.objects[n]
            data=o.data
            bpy.data.objects.remove(o,do_unlink=True)
            if not data.users:bpy.data.curves.remove(data)
        raise
    return done('ink_import',objects=created,samples=sum(map(len,paths)))


@tool
def trim_strip(ctx,points,width=.1):
    from .kernels.ribbon import ribbon
    from .kernels.unroll import unroll
    from .suite import _make
    points=list(map(tuple,points))
    uv=[(u,v) for u in unroll(points) for v in (1,0)]
    return _make(ctx,'TrimStrip',ribbon(points,width),False,uv)

@tool
def plug_library(ctx,action='list',label=None,new_label=None,names=(),index=0):
    """Non-destructive ordered catalogs. Removing a catalog preserves the actual meshes."""
    import json
    from .extra_mesh import plugs
    key='_mr_insert_catalogs'
    available=plugs(ctx)['operation']['entries']
    catalogs=json.loads(ctx.scene.get(key,'{}'))
    if action=='add':
        if not label or label in catalogs:raise ValueError('需要未使用的库名')
        catalogs[label]=[]
    elif action=='reload':
        catalogs={k:[n for n in v if n in available] for k,v in catalogs.items()}
    elif action=='clear':
        catalogs={}
    elif action!='list':
        if label not in catalogs:raise ValueError('没有该嵌件库')
        if action=='rename':
            if not new_label or new_label in catalogs:raise ValueError('新名称不可用')
            catalogs={(new_label if k==label else k):v for k,v in catalogs.items()}
        elif action=='remove':del catalogs[label]
        elif action=='move':
            items=list(catalogs.items())
            items.insert(index,items.pop(list(catalogs).index(label)))
            catalogs=dict(items)
        elif action=='assign':
            if not set(names)<=set(available):raise ValueError('请先保存嵌件')
            catalogs[label]=list(dict.fromkeys(catalogs[label]+list(names)))
        elif action=='detach':
            catalogs[label]=[v for v in catalogs[label] if v not in names]
        else:raise ValueError('未知库操作')
    if action!='list':ctx.scene[key]=json.dumps(catalogs)
    return done('plug_library',catalogs=catalogs,available=available)


@tool
def stash_index(ctx,target=None,mode='list'):
    from .hard_surface import snapshots
    if mode=='swap':
        mesh_trial.swap(obj(ctx,target))
    elif mode=='orphans':
        return done('stash_index',unlinked=[o.name for o in bpy.data.objects if not o.users_collection and snapshots(o)])
    elif mode!='list':raise ValueError('未支持的快照操作')
    objects=[obj(ctx,target)] if target else ctx.scene.objects
    return done('stash_index',entries={o.name:snapshots(o) for o in objects if snapshots(o)})


@tool
def edge_space(ctx,target,vertices,straight=False,closed=True):
    from .kernels.unroll import unroll
    def edit(bm):
        bm.verts.ensure_lookup_table()
        if len(vertices)<3 or min(vertices)<0 or max(vertices)>=len(bm.verts) or len(set(vertices))!=len(vertices):
            raise ValueError('选择顺序必须为开放点链')
        vs=[bm.verts[i] for i in vertices]
        if not all(bm.edges.get(pair) for pair in zip(vs,vs[1:])):
            raise ValueError('选点需要沿边连续排列')
        points=[v.co.copy() for v in vs]
        d=unroll([tuple(p) for p in points])
        k=1
        for i,v in enumerate(vs[1:-1],1):
            t=i/(len(vs)-1)
            if straight:
                v.co=points[0].lerp(points[-1],t)
            else:
                while d[k]<t:k+=1
                v.co=points[k-1].lerp(points[k],(t-d[k-1])/(d[k]-d[k-1]))
        return dict(kind='edge_space',straight=straight)
    o=obj(ctx,target)
    return mesh_trial.trial(ctx,o,edit,closed,scope=[o])


@tool
def smart_edit(ctx,target,mode,indices,closed=True):
    import bmesh
    def edit(bm):
        for seq in (bm.verts,bm.edges,bm.faces):seq.ensure_lookup_table()
        domain={'connect':bm.verts,'merge':bm.verts,'fill':bm.edges,'subdivide':bm.edges,
                'dissolve':bm.edges,'triangulate':bm.faces,'quads':bm.faces}.get(mode)
        if domain is None or not indices or min(indices)<0 or max(indices)>=len(domain) or len(indices)!=len(set(indices)):
            raise ValueError('无效模式或索引')
        sel=[domain[i] for i in indices]
        if mode=='connect':
            if len(sel)!=2 or bm.edges.get(sel):raise ValueError('需要两个不相邻顶点')
            if not bmesh.ops.connect_verts(bm,verts=sel)['edges']:raise ValueError('无法连接顶点')
        elif mode=='merge':
            if len(sel)<2:raise ValueError('至少需要两个顶点')
            bmesh.ops.pointmerge(bm,verts=sel,merge_co=sel[-1].co.copy())
        elif mode=='fill':
            if not all(e.is_boundary for e in sel):raise ValueError('仅支持开边')
            if not bmesh.ops.holes_fill(bm,edges=sel,sides=0)['faces']:raise ValueError('未形成闭合边界')
        elif mode=='subdivide':bmesh.ops.subdivide_edges(bm,edges=sel,cuts=1,use_grid_fill=True)
        elif mode=='dissolve':bmesh.ops.dissolve_edges(bm,edges=sel,use_verts=False)
        elif mode=='triangulate':bmesh.ops.triangulate(bm,faces=sel)
        elif mode=='quads':
            if not all(len(f.verts)==3 for f in sel):raise ValueError('请选择三角面')
            if not bmesh.ops.join_triangles(bm,faces=sel,angle_face_threshold=.3,angle_shape_threshold=1.5)['faces']:
                raise ValueError('无法合并四边面')
        return dict(kind='smart_edit',mode=mode,indices=indices)
    o=obj(ctx,target)
    return mesh_trial.trial(ctx,o,edit,closed,scope=[o])


@tool
def view_mode(ctx,mode):
    if mode=='OBJECT':
        if ctx.mode!='OBJECT':bpy.ops.object.mode_set(mode='OBJECT')
    elif mode in ('VERT','EDGE','FACE'):
        if not ctx.object or ctx.object.type!='MESH':raise ValueError('需要活动网格')
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_mode(type=mode)
    else:raise ValueError('未知模式')
    return done('view_mode',mode=ctx.mode)

@tool
def project_copy(ctx,directory,stem='MRelay',incremental=True):
    """Save a numbered native copy, keeping the current document and existing files intact."""
    from pathlib import Path
    import tempfile
    import shutil
    import re
    out=Path(directory)
    if not out.is_absolute() or not out.is_dir() or not re.fullmatch(r'[\w -]{1,90}',stem):
        raise ValueError('请选择现有绝对目录和简单文件名')
    dest=out/(stem+'.blend')
    if incremental:
        dest=next((out/f'{stem}_{i:04}.blend' for i in range(1,10000) if not (out/f'{stem}_{i:04}.blend').exists()),None)
    if not dest or dest.exists():raise ValueError('不能覆盖现有工程')
    # Save in the same folder so Blender can remap linked data correctly.
    with tempfile.NamedTemporaryFile(dir=out,suffix='.blend',delete=False) as f:
        temp=Path(f.name)
    temp.unlink()
    try:
        if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(filepath=str(temp),copy=True,relative_remap=True):
            raise RuntimeError('保存失败')
        with temp.open('rb') as src,dest.open('xb') as dst:
            shutil.copyfileobj(src,dst)
    finally:
        temp.unlink(missing_ok=True)
    return done('project_copy',path=str(dest))


@tool
def assembly_parts(ctx,target,linked=False):
    root=obj(ctx,target)
    coll=root.instance_collection
    if root.instance_type!='COLLECTION' or coll is None or not coll.all_objects:
        raise ValueError('需要非空集合实例')
    ctx.view_layer.update()
    base=root.matrix_world@Matrix.Translation(-coll.instance_offset)
    members=list(coll.all_objects)
    if any(o.constraints or o.animation_data or o.instance_type!='NONE' for o in members):
        raise ValueError('只支持静态无嵌套集合')
    clones={}
    try:
        for o in members:
            copy=o.copy()
            clones[o]=copy
            if not linked and o.data:copy.data=o.data.copy()
            ctx.scene.collection.objects.link(copy)
        for o,copy in clones.items():
            if o.parent in clones:copy.parent=clones[o.parent]
            else:
                copy.parent=None
                copy.matrix_world=base@o.matrix_world
        ctx.view_layer.update()
    except Exception:
        for copy in clones.values():bpy.data.objects.remove(copy,do_unlink=True)
        raise
    return done('assembly_parts',objects=[o.name for o in clones.values()],retained_instance=root.name)


@tool
def library_asset(ctx,collection,path):
    from pathlib import Path
    import tempfile,shutil
    dest=Path(path)
    if not dest.is_absolute() or dest.suffix.lower()!='.blend' or dest.exists() or not dest.parent.is_dir():
        raise ValueError('需要尚不存在的 .blend 绝对路径')
    coll=bpy.data.collections[collection]
    if not coll.asset_data:raise ValueError('集合需要先标记为资产')
    with tempfile.TemporaryDirectory() as td:
        temp=Path(td)/'asset.blend'
        bpy.data.libraries.write(str(temp),{coll},path_remap='ABSOLUTE',fake_user=True,compress=True)
        with temp.open('rb') as src,dest.open('xb') as dst:shutil.copyfileobj(src,dst)
    return done('library_asset',path=str(dest))


@tool
def world_rotate(ctx,angle=0):
    world=ctx.scene.world
    if not world or not world.node_tree:raise ValueError('需要节点环境')
    nodes=world.node_tree.nodes
    images=[n for n in nodes if n.type=='TEX_ENVIRONMENT']
    if not images:raise ValueError('环境缺少环境贴图')
    for tex in images:
        sock=tex.inputs['Vector']
        if sock.links and sock.links[0].from_node.type=='MAPPING':
            mapping=sock.links[0].from_node
        else:
            mapping=nodes.new('ShaderNodeMapping')
            previous=sock.links[0].from_socket if sock.links else nodes.new('ShaderNodeTexCoord').outputs['Generated']
            world.node_tree.links.new(previous,mapping.inputs['Vector'])
            world.node_tree.links.new(mapping.outputs['Vector'],sock)
        mapping.inputs['Rotation'].default_value[2]=angle
    return done('world_rotate',count=len(images))


@tool
def group_move_origin(ctx,target,point):
    root=obj(ctx,target)
    if not root.get('mrelay_root') or root.parent or root.animation_data or root.get('_mr_poses'):
        raise ValueError('仅支持未保存姿态的独立 MRelay 组')
    kids=list(root.children)
    if any(o.constraints or o.animation_data for o in kids):raise ValueError('需要无约束、无动画的组')
    before=[o.matrix_world.copy() for o in kids]
    root.location=Vector(point)
    ctx.view_layer.update()
    for member,matrix in zip(kids,before):member.matrix_world=matrix
    ctx.view_layer.update()
    return done('group_move_origin',root=root.name)


@tool
def convert_selection(ctx,target,mode='edges'):
    """Convert active selection into a separate non-destructive line or face object."""
    o=obj(ctx,target)
    if o.type!='MESH' or o.mode!='OBJECT':raise ValueError('请先返回物体模式')
    if mode not in ('edges','faces'):raise ValueError('仅支持边或面')
    parts=o.data.edges if mode=='edges' else o.data.polygons
    selected=[tuple(p.vertices) for p in parts if p.select]
    if not selected:raise ValueError('选区为空')
    keys={}
    mapped=[tuple(keys.setdefault(v,len(keys)) for v in part) for part in selected]
    mesh=bpy.data.meshes.new('Selection')
    mesh.from_pydata([o.data.vertices[i].co for i in keys],mapped if mode=='edges' else [],mapped if mode=='faces' else [])
    mesh.update()
    result=bpy.data.objects.new('Selection',mesh)
    ctx.collection.objects.link(result)
    result.matrix_world=o.matrix_world.copy()
    return done('convert_selection',object=result.name)
