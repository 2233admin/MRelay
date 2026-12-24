# SPDX-License-Identifier: GPL-3.0-only
"""Optional palette and local administration. No automatic updates or global shortcuts."""
import bpy, math, os, json
from pathlib import Path
from mathutils import Vector
from .studio_actions import obj,done
from .workspace_ops import viewport
from . import mesh_trial
TOOLS={}
def action(f):
    TOOLS[f.__name__]=f
    return f


@action
def align_points(ctx,target,indices,axis='X',at='CENTER',uv=False,closed=True):
    o=obj(ctx,target)
    k='XYZ'.index(axis)
    if len(axis)!=1 or (uv and k>1):raise ValueError('轴不适用')
    def edit(mesh):
        if uv and mesh.uv_layers.active is None:raise ValueError('没有 UV 图层')
        data=mesh.uv_layers.active.data if uv else mesh.vertices
        if not indices or min(indices)<0 or max(indices)>=len(data):raise ValueError('索引越界')
        values=[data[i].uv if uv else data[i].co for i in indices]
        lo=min(v[k] for v in values)
        hi=max(v[k] for v in values)
        x={'MIN':lo,'MAX':hi,'CENTER':(lo+hi)*.5,'ZERO':0.,'LAST':values[-1][k]}[at]
        for v in values:v[k]=x
        mesh.update()
        return dict(kind='align_points',axis=axis,at=at,uv=uv)
    return mesh_trial.edit_copy(ctx,o,edit,closed,scope=[o])


@action
def slide_vertex(ctx,target,vertex,neighbor,factor,closed=True):
    o=obj(ctx,target)
    if not 0<=factor<1:raise ValueError('比例需在 [0,1) 范围内')
    def apply(bm):
        bm.verts.ensure_lookup_table()
        if not 0<=min(vertex,neighbor)<=max(vertex,neighbor)<len(bm.verts):
            raise ValueError('顶点索引越界')
        a,b=bm.verts[vertex],bm.verts[neighbor]
        if a==b or not bm.edges.get((a,b)):raise ValueError('顶点不相邻')
        a.co=a.co.lerp(b.co,factor)
        return dict(kind='slide_vertex',factor=factor)
    return mesh_trial.trial(ctx,o,apply,closed,scope=[o])


@action
def smooth_angle(ctx,target,degrees=30,closed=True):
    o=obj(ctx,target)
    if not 0<=degrees<=180:raise ValueError('无效角度')
    def apply(bm):
        for f in bm.faces:f.smooth=True
        for e in bm.edges:e.smooth=e.is_manifold and e.calc_face_angle()<=math.radians(degrees)
        return dict(kind='smooth_angle',degrees=degrees)
    return mesh_trial.trial(ctx,o,apply,closed,scope=[o])


@action
def plug_props(ctx,name,properties=None,clear=False):
    from .extra_mesh import _plug_key
    mesh=ctx.scene[_plug_key(name)]
    if clear and 'mr_insert_info' in mesh:del mesh['mr_insert_info']
    elif properties is not None:
        if not isinstance(properties,dict) or not set(properties)<={'author','description','offset','category','scale'}:
            raise ValueError('嵌件属性无效')
        mesh['mr_insert_info']=json.dumps(properties,allow_nan=False)
    return done('plug_props',properties=json.loads(mesh.get('mr_insert_info','{}')))


@action
def snapshot_sweep(ctx,target,names):
    from .hard_surface import snapshots,snapshot
    o=obj(ctx,target)
    if not names or len(names)!=len(set(names)) or not set(names)<=snapshots(o).keys():
        raise ValueError('仅可移除指定名称的现有快照')
    for name in names:snapshot(o,name,'drop')
    return done('snapshot_sweep',remaining=sorted(snapshots(o)))


@action
def diagnostics(ctx,debug=None):
    from .modeling_plan import catalog
    if debug is not None:ctx.scene['mr_debug']=bool(debug)
    return done('diagnostics',debug=bool(ctx.scene.get('mr_debug',False)),version=bpy.app.version_string,
                areas=[dict(type=a.type,width=a.width,height=a.height) for a in ctx.screen.areas] if ctx.screen else [],
                operations=sorted(catalog()),active=ctx.object.name if ctx.object else None,
                selection=[o.name for o in ctx.selected_objects])


@action
def scene_label(ctx,target,text,size=.25,offset=(0,0,0)):
    o=obj(ctx,target)
    if not 0<size<=100 or not 0<len(text)<=512:raise ValueError('文字或大小无效')
    data=bpy.data.curves.new('MRelay label','FONT')
    data.body=text
    data.size=size
    data.align_x='CENTER'
    label=bpy.data.objects.new('MRelay label',data)
    ctx.collection.objects.link(label)
    label.parent=o
    label.location=Vector(offset)
    return done('scene_label',object=label.name)


@action
def assembly_edit(ctx,label,action='begin'):
    coll=bpy.data.collections[label]
    root=ctx.scene.collection
    history=json.loads(ctx.scene.get('_mr_edit_stack','[]'))
    if action=='begin':
        if label in root.children or coll.get('_mr_edit'):raise ValueError('集合已链接')
        root.children.link(coll)
        coll['_mr_edit']=ctx.scene.name
        history.append(label)
    elif action=='finish':
        if coll.get('_mr_edit')!=ctx.scene.name or not coll.asset_data or label not in root.children:
            raise ValueError('仅可结束本工具发起的资产编辑')
        root.children.unlink(coll)
        del coll['_mr_edit']
        history=[n for n in history if n!=label]
    else:raise ValueError('未知操作')
    ctx.scene['_mr_edit_stack']=json.dumps(history)
    return done('assembly_edit',label=label,action=action,stack=history)


@action
def bookmarks(ctx,label=None,directory=None,remove=False):
    data=json.loads(ctx.scene.get('_mr_bookmarks','{}'))
    if remove:del data[label]
    elif directory is not None:
        path=Path(directory)
        if not label or not path.is_absolute() or not path.is_dir():raise ValueError('需要书签名和绝对目录')
        data[label]=str(path)
    if remove or directory is not None:ctx.scene['_mr_bookmarks']=json.dumps(data)
    return done('bookmarks',directories=data)


@action
def project_browser(ctx,directory,mode='recent',current=None):
    folder=Path(directory)
    if not folder.is_absolute() or not folder.is_dir():raise ValueError('请选择目录')
    files=sorted((p for p in folder.glob('*.blend') if p.is_file() and not p.is_symlink()),key=lambda p:p.name.casefold())
    if not files:raise ValueError('未找到工程')
    if mode=='recent':path=max(files,key=lambda p:p.stat().st_mtime_ns)
    elif mode in ('next','previous'):
        i=files.index(Path(current or bpy.data.filepath))
        path=files[(i+(1 if mode=='next' else -1))%len(files)]
    else:raise ValueError('未知浏览操作')
    if bpy.data.filepath and path.resolve()==Path(bpy.data.filepath).resolve():
        return done('project_browser',path=str(path),collections=list(bpy.data.collections.keys()),objects=list(bpy.data.objects.keys()))
    with bpy.data.libraries.load(str(path)) as (src,dst):
        return done('project_browser',path=str(path),collections=list(src.collections),objects=list(src.objects))


@action
def asset_import(ctx,path,label,method='APPEND'):
    path=Path(path)
    if not path.is_absolute() or path.suffix.lower()!='.blend' or not path.is_file() or method not in ('APPEND','LINK'):
        raise ValueError('需要本地可信的 .blend 资产路径与导入模式')
    with bpy.data.libraries.load(str(path),link=method=='LINK',assets_only=True) as (src,dst):
        if label not in src.collections:raise ValueError('文件中未找到此集合资产')
        dst.collections=[label]
    coll=dst.collections[0]
    ctx.scene.collection.children.link(coll)
    return done('asset_import',collection=coll.name,method=method)


@action
def driver_range(ctx,target,axis=0,channel='location',x0=0,x1=1,y0=0,y1=1,reverse=False):
    from .kernels.driver import driver
    o=obj(ctx,target)
    if not o.animation_data:raise ValueError('无可调驱动')
    curve=o.animation_data.drivers.find(channel,index=axis)
    if not curve or len(curve.driver.variables)!=1 or curve.driver.variables[0].name!='value':
        raise ValueError('只支持单变量 value 驱动')
    m,b=driver(x0,x1,y1 if reverse else y0,y0 if reverse else y1)
    curve.driver.expression=f'({m!r})*value+({b!r})'
    return done('driver_range',expression=curve.driver.expression)


@action
def duplicate_nodes(ctx,target,nodes,offset=(300,0)):
    mat=obj(ctx,target).active_material
    if not mat or not mat.node_tree or not nodes:raise ValueError('请选择材质节点')
    tree=mat.node_tree
    originals=[tree.nodes[n] for n in nodes]
    if len(set(nodes))!=len(nodes) or any(n.type in {'GROUP','OUTPUT_MATERIAL','SCRIPT','VALTORGB','CURVE_RGB','CURVE_VEC'} for n in originals):
        raise ValueError('不支持该节点类型或重复选择')
    copies={}
    try:
        for n in originals:
            node=tree.nodes.new(n.bl_idname)
            copies[n]=node
            for key in ('operation','blend_type','image','extension','projection','interpolation','label','width','use_clamp'):
                if hasattr(n,key):setattr(node,key,getattr(n,key))
            node.location=n.location+Vector(offset)
            for a,b in zip(list(n.inputs)+list(n.outputs),list(node.inputs)+list(node.outputs)):
                if hasattr(a,'default_value') and not b.is_property_readonly('default_value'):
                    b.default_value=a.default_value
        for link in list(tree.links):
            if link.from_node in copies and link.to_node in copies:
                i=list(link.from_node.outputs).index(link.from_socket)
                j=list(link.to_node.inputs).index(link.to_socket)
                tree.links.new(copies[link.from_node].outputs[i],copies[link.to_node].inputs[j])
    except Exception:
        for n in copies.values():tree.nodes.remove(n)
        raise
    return done('duplicate_nodes',nodes=[n.name for n in copies.values()])


class MR_MT_tools(bpy.types.Menu):
    bl_idname='MR_MT_tools'
    bl_label='MRelay'
    def draw(self,ctx):
        pie=self.layout.menu_pie()
        for name in ('trial_bevel','rebuild_bevel','punch_drag','curve_blend_drag','surface_fuse','boolean_cleanup','ink_capture','named_mesh'):
            pie.operator('mrelay.'+name)


class MR_OT_palette(bpy.types.Operator):
    bl_idname='mrelay.tool_pie'
    bl_label='MRelay · 建模工具轮盘'
    menu:bpy.props.StringProperty(default='MR_MT_tools')
    def invoke(self,ctx,event):
        if not getattr(bpy.types,self.menu,None) or not issubclass(getattr(bpy.types,self.menu),bpy.types.Menu):
            return {'CANCELLED'}
        return bpy.ops.wm.call_menu_pie(name=self.menu)


def register():
    bpy.utils.register_class(MR_MT_tools)
    bpy.utils.register_class(MR_OT_palette)


def unregister():
    bpy.utils.unregister_class(MR_OT_palette)
    bpy.utils.unregister_class(MR_MT_tools)
