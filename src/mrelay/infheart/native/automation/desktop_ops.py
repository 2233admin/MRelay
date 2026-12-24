# SPDX-License-Identifier: GPL-3.0-only
"""Interactive desktop operations. Explicit actions only, no automatic startup hooks."""
from pathlib import Path
import bpy
from mathutils import Vector
from .local_tools import project_browser
from .studio_actions import done,obj

TOOLS={}
def tool(fn):
    TOOLS[fn.__name__]=fn
    return fn


@tool
def editor(ctx,mode,value=None):
    if mode in ('orbit','orbit_selection'):
        nav=ctx.preferences.inputs
        if mode=='orbit':nav.view_rotate_method=value
        else:nav.use_rotate_around_active=bool(value)
    elif mode in ('uv','image'):
        if not ctx.area:raise ValueError('请在要切换的编辑器中调用')
        ctx.area.ui_type='UV' if mode=='uv' else 'IMAGE_EDITOR'
    elif mode=='icons':
        items=bpy.types.UILayout.bl_rna.functions['label'].parameters['icon'].enum_items
        return done('editor',icons=[i.identifier for i in items if str(value or '').upper() in i.identifier])
    elif mode=='tool':
        from .workspace_ops import viewport
        area,s=viewport(ctx)
        region=next(r for r in area.regions if r.type=='WINDOW')
        with ctx.temp_override(area=area,region=region):
            if 'FINISHED' not in bpy.ops.wm.tool_set_by_id(name=value):raise ValueError('工具不可用')
    elif mode in ('expand','collapse','children','groups'):
        area=next((a for a in ctx.screen.areas if a.type=='OUTLINER'),None)
        if area is None:raise ValueError('需要大纲视图')
        with ctx.temp_override(area=area,region=next(r for r in area.regions if r.type=='WINDOW')):
            if mode=='groups':area.spaces.active.use_filter_children=bool(value)
            elif mode=='children':
                space=area.spaces.active
                space.use_filter_children=not space.use_filter_children if value is None else bool(value)
                area.tag_redraw()
            else:bpy.ops.outliner.show_one_level(open=mode=='expand')
    elif mode in ('assets','files'):
        if not ctx.area:raise ValueError('需要当前编辑区')
        ctx.area.ui_type='ASSETS' if mode=='assets' else 'FILES'
    elif mode in ('thumbnail','file_display'):
        area=next((a for a in ctx.screen.areas if a.type=='FILE_BROWSER'),None)
        if not area or not area.spaces.active.params:raise ValueError('需要文件浏览器')
        params=area.spaces.active.params
        if mode=='thumbnail':params.display_size=value
        else:params.display_type=value
    else:raise ValueError('未知编辑器操作')
    return done('editor',mode=mode)


@tool
def open_folder(ctx,mode='project',target=None,reveal=False):
    if mode=='temp':path=Path(bpy.app.tempdir)
    elif mode=='project' and bpy.data.filepath:path=Path(bpy.data.filepath).parent
    elif mode=='library':
        item=ctx.view_layer.objects[target]
        lib=item.library or (item.data and item.data.library)
        if not lib:raise ValueError('对象未链接外部库')
        path=Path(bpy.path.abspath(lib.filepath)).parent
    else:raise ValueError('工程未保存或位置无效')
    if not reveal:return done('open_folder',path=str(path),opened=False)
    if bpy.app.background or not path.is_dir():raise ValueError('需要桌面模式和有效目录')
    if 'FINISHED' not in bpy.ops.wm.path_open(filepath=str(path)):raise ValueError('无法打开目录')
    return done('open_folder',path=str(path))


@tool
def refresh_libraries(ctx,names):
    libs=[bpy.data.libraries[n] for n in names]
    if not libs or not all(Path(bpy.path.abspath(x.filepath)).is_file() for x in libs):
        raise ValueError('请明确列出已链接的可信本地库')
    for lib in libs:lib.reload()
    return done('refresh_libraries',names=names)


@tool
def cleanup_plan(ctx,kind='unused',apply_names=()):
    """Restrict changes to unlinked, zero-user IDs of the named types."""
    if kind not in ('unused','collections','non_assets'):raise ValueError('未知清理类型')
    groups=['collections'] if kind=='collections' else ['meshes','curves','collections','materials','cameras','lights']
    candidates={}
    for group in groups:
        for item in getattr(bpy.data,group):
            if not item.users and not item.use_fake_user and not item.library and not item.asset_data:
                candidates[group+'/'+item.name]=item
    if apply_names:
        if not set(apply_names)<=candidates.keys():raise ValueError('存在已引用或不适用的数据块')
        bpy.data.batch_remove(ids={candidates[k] for k in apply_names})
    return done('cleanup_plan',eligible=sorted(candidates),removed=sorted(set(apply_names)))


@tool
def asset_preview(ctx,label,path):
    item=bpy.data.collections[label]
    p=Path(path)
    if not item.asset_data or not p.is_absolute() or not p.is_file() or p.suffix.lower() not in ('.jpg','.png','.jpeg'):
        raise ValueError('需要集合资产及本地预览图')
    with ctx.temp_override(id=item):
        if 'FINISHED' not in bpy.ops.ed.lib_id_load_custom_preview(filepath=str(p)):raise ValueError('预览更新失败')
    return done('asset_preview',label=label)


@tool
def group_gizmo(ctx,target,style='ARROWS',size=1.0):
    o=obj(ctx,target)
    if o.type!='EMPTY' or not .01<=size<=100:raise ValueError('需要空物体及有效尺寸')
    o.empty_display_type=style
    o.empty_display_size=size
    return done('group_gizmo',target=target)


@tool
def surface_line(ctx,target,points,thickness=.01,offset=.001):
    from .suite import _curve
    from mathutils.bvhtree import BVHTree
    o=obj(ctx,target)
    ev=o.evaluated_get(ctx.evaluated_depsgraph_get())
    if ev.type!='MESH' or not ev.data.polygons:raise ValueError('需要非空网格')
    tree=BVHTree.FromPolygons([ev.matrix_world@v.co for v in ev.data.vertices],[tuple(p.vertices) for p in ev.data.polygons])
    result=[]
    for p in points:
        hit,n,_,_=tree.find_nearest(Vector(p))
        if hit is None:raise ValueError('没有投射位置')
        result.append(tuple(hit+offset*n))
    return _curve(ctx,'Surface ink',result,thickness)


@tool
def annotate(ctx,text,location=(0,0,0),size=.2,font=None):
    if not text or not 0<size<100:raise ValueError('文字或尺寸无效')
    face=bpy.data.fonts[font] if font else None
    data=bpy.data.curves.new('Annotation','FONT')
    data.body=text
    data.size=size
    if face:data.font=face
    o=bpy.data.objects.new('Annotation',data)
    o.location=Vector(location)
    ctx.collection.objects.link(o)
    return done('annotate',object=o.name)


@tool
def fair_chain(ctx,target,vertices,strength=.3,iterations=2,closed=True):
    from .kernels.fair import fair
    from .mesh_trial import trial
    o=obj(ctx,target)
    def edit(bm):
        bm.verts.ensure_lookup_table()
        if len(vertices)<3 or min(vertices)<0 or max(vertices)>=len(bm.verts) or len(set(vertices))!=len(vertices):
            raise ValueError('输入一条开放顶点链')
        row=[bm.verts[i] for i in vertices]
        if not all(bm.edges.get(pair) for pair in zip(row,row[1:])):raise ValueError('顶点顺序必须相邻')
        for v,p in zip(row,fair([tuple(v.co) for v in row],strength,iterations)):
            v.co=p
        return dict(kind='fair_chain',vertices=vertices)
    return trial(ctx,o,edit,closed,scope=[o])


_hud=None
_keys=[]
def _draw():
    import blf
    ctx=bpy.context
    if not ctx.area or ctx.area.type!='VIEW_3D':return
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    from .hard_surface import snapshots
    area=ctx.area
    blf.size(0,15)
    blf.color(0,1,.8,.3,1)
    blf.position(0,18,64,0)
    blf.draw(0,'MRelay  ·  '+ctx.mode+'  ·  '+str(len(ctx.selected_objects))+' selected  '+ ' '.join(_keys[-5:]))
    for o in list(ctx.selected_objects)[:60]:
        xy=location_3d_to_region_2d(ctx.region,ctx.region_data,o.matrix_world.translation)
        if not xy:continue
        parts=[o.name]
        if o.type=='MESH':
            parts.extend([str(len(o.data.polygons))+' faces',str(len(snapshots(o)))+' saved'])
        if o.parent:parts.append('in '+o.parent.name)
        if o.children:parts.append(str(len(o.children))+' children')
        blf.position(0,xy.x+8,xy.y+8,0)
        blf.draw(0,' · '.join(parts))


def _close():
    global _hud
    if _hud is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_hud,'WINDOW')
        _hud=None
    _keys.clear()


class MR_OT_hud(bpy.types.Operator):
    bl_idname='mrelay.inspect_hud'
    bl_label='MRelay · 选择与按键提示'
    @classmethod
    def poll(cls,ctx):
        return not bpy.app.background and ctx.area and ctx.area.type=='VIEW_3D'

    def invoke(self,ctx,event):
        global _hud
        if _hud is not None:
            _close()
            return {'FINISHED'}
        _hud=bpy.types.SpaceView3D.draw_handler_add(_draw,(),'WINDOW','POST_PIXEL')
        self.handle=_hud
        ctx.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self,ctx,event):
        if _hud!=self.handle:return {'CANCELLED'}
        if event.type in ('ESC','WINDOW_DEACTIVATE'):
            _close()
            return {'CANCELLED'}
        if ctx.area and ctx.area.type=='VIEW_3D':
            if event.value=='PRESS' and event.type in {'LEFTMOUSE','RIGHTMOUSE','MIDDLEMOUSE','LEFT_SHIFT','LEFT_CTRL','LEFT_ALT','TAB','SPACE','RET','WHEELUPMOUSE','WHEELDOWNMOUSE'}:
                _keys.append(event.type)
                del _keys[:-5]
            ctx.area.tag_redraw()
        return {'PASS_THROUGH'}

    def cancel(self,ctx):
        if self.handle==_hud:_close()


@tool
def recent_files(ctx,limit=10):
    if type(limit)!=int or not 1<=limit<=1000:
        raise ValueError('文件数量无效')
    history=Path(bpy.utils.user_resource('CONFIG'))/'recent-files.txt'
    files={}
    if history.is_file():
        for line in history.read_text(encoding='utf-8-sig').splitlines():
            file=Path(line.strip())
            if not file.is_absolute() or file.suffix.lower()!='.blend':
                continue
            try:
                if file.is_file():
                    files[file.resolve()]=None
            except (OSError,RuntimeError):
                continue
            if len(files)>=limit:
                break
    return done('recent_files',paths=list(map(str,files)))


class MR_OT_document(bpy.types.Operator):
    bl_idname='mrelay.document'
    bl_label='MRelay · 本地工程'
    mode:bpy.props.EnumProperty(items=[('next','下一个',''),('previous','上一个',''),('recent','目录最近',''),('history','最近打开',''),('save','保存',''),('new','新建','')])
    def invoke(self,ctx,event):
        return ctx.window_manager.invoke_confirm(self,event)

    def execute(self,ctx):
        if bpy.app.background: return {'CANCELLED'}
        if self.mode=='save':
            if not bpy.data.filepath:return {'CANCELLED'}
            return bpy.ops.wm.save_as_mainfile(filepath=bpy.data.filepath)
        if bpy.data.is_dirty:
            self.report({'WARNING'},'先保存当前工程')
            return {'CANCELLED'}
        if self.mode=='new':return bpy.ops.wm.read_homefile()
        if self.mode=='history':
            paths=recent_files(ctx,1)['operation']['paths']
            if not paths:
                self.report({'WARNING'},'未找到最近工程')
                return {'CANCELLED'}
            return bpy.ops.wm.open_mainfile(filepath=paths[0],use_scripts=False)
        if not bpy.data.filepath:return {'CANCELLED'}
        path=project_browser(ctx,str(Path(bpy.data.filepath).parent),self.mode)['operation']['path']
        return bpy.ops.wm.open_mainfile(filepath=path,use_scripts=False)


def register():
    bpy.utils.register_class(MR_OT_hud)
    bpy.utils.register_class(MR_OT_document)


def unregister():
    _views.clear()
    clear_shortcuts()
    _stop_backup()
    _close()
    bpy.utils.unregister_class(MR_OT_document)
    bpy.utils.unregister_class(MR_OT_hud)


@tool
def grease_project(ctx,target,source,offset=.001):
    from mathutils.bvhtree import BVHTree
    ink,mesh=obj(ctx,target),obj(ctx,source)
    if ink.type!='GREASEPENCIL' or mesh.type!='MESH' or not mesh.data.polygons:
        raise ValueError('需要蜡笔对象和投射网格')
    tree=BVHTree.FromPolygons([mesh.matrix_world@v.co for v in mesh.data.vertices],
                              [tuple(f.vertices) for f in mesh.data.polygons])
    copy=ink.copy()
    copy.data=ink.data.copy()
    count=0
    try:
        for layer in copy.data.layers:
            frame=layer.current_frame()
            if not frame:continue
            matrix=ink.matrix_world@layer.matrix_local
            inverse=matrix.inverted()
            for line in frame.drawing.strokes:
                for p in line.points:
                    point,normal,_,_=tree.find_nearest(matrix@p.position)
                    p.position=inverse@(point+normal*offset)
                    count+=1
            frame.drawing.tag_positions_changed()
        if not count:raise ValueError('当前帧没有笔画')
        ctx.collection.objects.link(copy)
        copy.matrix_world=ink.matrix_world
    except Exception:
        data=copy.data
        bpy.data.objects.remove(copy,do_unlink=True)
        if not data.users:bpy.data.grease_pencils.remove(data)
        raise
    return done('grease_project',object=copy.name,points=count)


_shortcuts=[]
def clear_shortcuts():
    while _shortcuts:
        km,item=_shortcuts.pop()
        try:km.keymap_items.remove(item)
        except ReferenceError:pass


@tool
def shortcuts(ctx,enabled=False):
    """Opt-in session shortcuts. Remove only the bindings created here."""
    clear_shortcuts()
    if enabled:
        kc=ctx.window_manager.keyconfigs.addon
        if kc is None:raise ValueError('当前环境没有插件键位配置')
        km=kc.keymaps.new(name='3D View',space_type='VIEW_3D')
        try:
            for letter,op in [('M','tool_pie'),('P','punch_drag'),('B','curve_blend_drag'),('I','ink_capture')]:
                _shortcuts.append((km,km.keymap_items.new('mrelay.'+op,letter,'PRESS',ctrl=True,alt=True,shift=True)))
        except Exception:
            clear_shortcuts()
            raise
    return done('shortcuts',count=len(_shortcuts))


_backup={}
def _save_copy(force=False):
    from .workspace_ops import project_copy
    if not _backup or _backup['scene']!=bpy.context.scene.session_uid:
        _backup.clear()
        return None
    try:
        if (force or bpy.data.is_dirty) and bpy.context.mode=='OBJECT':
            result=project_copy(bpy.context,_backup['directory'],'MRelay-backup')
            _backup['latest']=result['operation']['path']
            _backup['remaining']-=1
            if not _backup['remaining']:return None
    except Exception as exc:
        _backup['error']=str(exc)
        return None
    return _backup['seconds']


def _stop_backup():
    if bpy.app.timers.is_registered(_save_copy):
        bpy.app.timers.unregister(_save_copy)
    _backup.clear()


@tool
def backup(ctx,action='status',directory=None,seconds=600,copies=3):
    if action=='stop':_stop_backup()
    elif action=='start':
        path=Path(directory)
        if not path.is_absolute() or not path.is_dir() or not 60<=seconds<=86400 or type(copies)!=int or not 1<=copies<=24:
            raise ValueError('需要现有绝对目录、60 秒以上间隔和 1 到 24 份副本')
        _stop_backup()
        _backup.update(directory=str(path),seconds=seconds,remaining=copies,scene=ctx.scene.session_uid)
        bpy.app.timers.register(_save_copy,first_interval=seconds)
    elif action=='now':
        if not _backup.get('remaining') or _backup.get('scene')!=ctx.scene.session_uid or ctx.mode!='OBJECT':
            raise ValueError('没有可立即备份的会话')
        status=_save_copy(force=True)
        if status is None and bpy.app.timers.is_registered(_save_copy):bpy.app.timers.unregister(_save_copy)
        if _backup.get('error'):raise IOError(_backup['error'])
    elif action!='status':raise ValueError('未知备份操作')
    return done('backup',active=bpy.app.timers.is_registered(_save_copy),**_backup)

@tool
def wire_preview(ctx,mode,target=None,name=None,axis='X',pivot=0.0,offset=(0,0,0)):
    """Independent wire overlays of mesh states. The source is unchanged. Clear before a whole-scene export."""
    from .extra_mesh import _plug_key
    from .hard_surface import PREFIX
    import json
    from mathutils import Matrix
    if mode=='clear':
        old=[o for o in ctx.scene.objects if o.get('_mr_wire') and o.type=='MESH' and not o.children]
        for o in old:
            mesh=o.data
            bpy.data.objects.remove(o,do_unlink=True)
            if not mesh.users:bpy.data.meshes.remove(mesh)
        return done('wire_preview',removed=len(old))
    items=[]
    if mode=='plug':
        items=[(ctx.scene[_plug_key(name)],ctx.scene.cursor.matrix.copy(),None)]
    else:
        o=obj(ctx,target)
        if mode=='stash':
            items=[(o[PREFIX+name],o.matrix_world.copy(),None)]
        elif mode in ('mirror','symmetry'):
            if axis not in ('X','Y','Z') or o.type!='MESH':raise ValueError('需要网格及 X、Y 或 Z')
            k='XYZ'.index(axis)
            mirror=Matrix.Identity(4)
            mirror[k][k]=-1
            mirror[k][3]=2*pivot
            if mode=='mirror':
                items=[(o.data,mirror@o.matrix_world,None)]
            else:
                items=[(o.data,o.matrix_world@mirror,(k,pivot))]
        elif mode in ('group','rest','children'):
            root=o.parent if mode=='group' and o.parent else o
            states=json.loads(root.get('_mr_poses','{}'))[name] if mode=='rest' else {}
            def world(item):
                if not states:return item.matrix_world
                local=Matrix(states[item.name])
                return local if item==root else world(item.parent)@item.matrix_parent_inverse@local
            for member in [root]+list(root.children_recursive):
                if member.type=='MESH' and (mode!='children' or member!=root):
                    items.append((member.data,world(member),None))
        else:raise ValueError('未知预览')
    if not items:raise ValueError('没有可显示的网格')
    made=[]
    try:
        for mesh,matrix,cut in items:
            clone=mesh.copy()
            preview=bpy.data.objects.new('MRelay preview '+mode,clone)
            made.append(preview)
            if cut:
                import bmesh
                bm=bmesh.new()
                try:
                    bm.from_mesh(clone)
                    normal=Vector((0,0,0))
                    normal[cut[0]]=1
                    bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),
                        plane_co=normal*cut[1],plane_no=normal,clear_inner=True,dist=.00001)
                    bm.to_mesh(clone)
                finally:bm.free()
            preview['_mr_wire']=True
            preview.display_type='WIRE'
            preview.hide_render=True
            preview.hide_select=True
            preview.show_in_front=True
            preview.color=(1,.45,.06,1)
            preview.matrix_world=Matrix.Translation(Vector(offset))@matrix
            ctx.collection.objects.link(preview)
        return done('wire_preview',objects=[o.name for o in made])
    except Exception:
        for preview in made:
            data=preview.data
            bpy.data.objects.remove(preview,do_unlink=True)
            if not data.users:bpy.data.meshes.remove(data)
        raise


@tool
def session_preset(ctx,action='apply',show_grid=False,overlay=True,clip=(.005,2000)):
    """Reversible viewport setup, local to current 3D area."""
    from .workspace_ops import viewport
    area,space=viewport(ctx)
    key=space.as_pointer()
    if action=='apply':
        if not .00001<=clip[0]<clip[1]:raise ValueError('无效范围')
        _views.setdefault(key,(space.overlay.show_floor,space.overlay.show_overlays,space.clip_start,space.clip_end))
        values=(show_grid,overlay,*clip)
    elif action=='restore' and key in _views:
        values=_views.pop(key)
    else:raise ValueError('无记录或未知操作')
    space.overlay.show_floor,space.overlay.show_overlays,space.clip_start,space.clip_end=values
    area.tag_redraw()
    return done('session_preset',action=action)


_views={}
