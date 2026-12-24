# SPDX-License-Identifier: GPL-3.0-only
"""Opt-in session controls. No modification of foreign keymaps or packages."""
import math
from pathlib import Path
import bpy
from mathutils import Vector, Matrix
from . import desktop_ops as desktop
from .studio_actions import done

_saved = None
_ids = {'mrelay.' + op for op in ('tool_pie','punch_drag','curve_blend_drag','ink_capture')}


class MR_OT_dummy(bpy.types.Operator):
    bl_idname = 'mrelay.dummy'
    bl_label = 'MRelay'
    desc: bpy.props.StringProperty(default='')

    @classmethod
    def description(cls, context, properties):
        return properties.desc

    def execute(self, context):
        return {'CANCELLED'}


def _read():
    return [dict(id=k.idname, key=k.type, ctrl=k.ctrl, shift=k.shift,
                 alt=k.alt, active=k.active, value=k.value, oskey=k.oskey,
                 key_modifier=k.key_modifier, repeat=k.repeat, any=k.any)
            for _, k in desktop._shortcuts]


def _replace(ctx, items):
    new = []
    if items:
        kc = ctx.window_manager.keyconfigs.addon
        if not kc:
            raise ValueError('没有可用的插件键位配置')
        km = kc.keymaps.new(name='3D View', space_type='VIEW_3D')
        try:
            for spec in items:
                opts = dict(spec)
                active = opts.pop('active',True)
                k = km.keymap_items.new(opts.pop('id'),opts.pop('key'),opts.pop('value','PRESS'),**opts)
                new.append((km,k))
                k.active = active
        except Exception:
            for km,k in new:
                km.keymap_items.remove(k)
            raise
    desktop.clear_shortcuts()
    desktop._shortcuts.extend(new)


def keymap(ctx, action='list', items=None):
    """Inspect, set, reset or restore MRelay session bindings without saving preferences."""
    global _saved
    if action == 'set':
        keys = set('ABCDEFGHIJKLMNOPQRSTUVWXYZ') | {'TAB','RET','SPACE','ESC','UP_ARROW','DOWN_ARROW','LEFT_ARROW','RIGHT_ARROW'} | {f'F{i}' for i in range(1,13)}
        seen, chords, rows = set(), set(), []
        for item in items or []:
            op = item.get('id')
            key = item.get('key','').upper()
            mods = {m:item.get(m,False) for m in ('ctrl','shift','alt')}
            chord = (key,*mods.values())
            if op not in _ids or op in seen or key not in keys or chord in chords or any(type(v)!=bool for v in mods.values()):
                raise ValueError('无效或重复的 MRelay 快捷键')
            seen.add(op)
            chords.add(chord)
            rows.append(dict(id=op,key=key,**mods))
        if not rows:
            raise ValueError('请提供键位列表')
        _replace(ctx, rows)
    elif action == 'reset':
        previous = _read()
        _replace(ctx,[dict(id='mrelay.'+op,key=letter,ctrl=True,alt=True,shift=True)
                      for letter,op in zip('MPBI',('tool_pie','punch_drag','curve_blend_drag','ink_capture'))])
        _saved = previous
    elif action == 'restore':
        if _saved is None:
            raise ValueError('尚未保存重置前的快捷键')
        _replace(ctx,_saved)
        _saved = None
    elif action != 'list':
        raise ValueError(action)
    return done('keymap',items=_read(),can_restore=_saved is not None)


def versioned_startup(ctx, directory=None, replace_home=False):
    """Save a numbered copy. Explicit replace_home backs up startup.blend before saving."""
    from .workspace_ops import project_copy
    from shutil import copyfileobj
    from hashlib import file_digest
    if replace_home is not True:
        if not directory:
            raise ValueError('请选择已有文件夹')
        return project_copy(ctx,directory,stem='startup',incremental=True)
    root = Path(bpy.utils.user_resource('CONFIG',create=True))
    home = root / 'startup.blend'
    backup = None
    if home.exists():
        for i in range(1,10000):
            path = root / f'startup_{i:04}.blend'
            try:
                with path.open('xb') as dst, home.open('rb') as src:
                    copyfileobj(src,dst)
            except FileExistsError:
                continue
            with path.open('rb') as dst, home.open('rb') as src:
                if file_digest(src,'sha256').digest()!=file_digest(dst,'sha256').digest():
                    raise IOError('启动文件备份校验失败')
            backup = str(path)
            break
        if not backup:
            raise ValueError('启动文件备份编号已满')
    if 'FINISHED' not in bpy.ops.wm.save_homefile() or not home.is_file():
        raise IOError('启动文件保存失败')
    return done('versioned_startup',path=str(home),backup=backup)


def _bounds(ctx,names,source):
    if not names or len(set(names))!=len(names):
        raise ValueError('请选择不同的对象')
    ctx.view_layer.update()
    rot = ctx.view_layer.objects[source].matrix_world.to_quaternion().to_matrix() if source else Matrix.Identity(3)
    frame = rot.transposed()
    bounds = []
    deps = ctx.evaluated_depsgraph_get()
    for name in names:
        ob = ctx.view_layer.objects[name].evaluated_get(deps)
        if ob.type != 'MESH' or not ob.data.vertices:
            raise ValueError('需要有顶点的网格')
        mat = frame.to_4x4() @ ob.matrix_world
        pts = [mat @ v.co for v in ob.data.vertices]
        bounds.append(tuple(Vector(fn(col) for col in zip(*pts)) for fn in (min,max)))
    return rot,bounds


def fit_bounds(ctx,names,source=None,create=False):
    """World or reference oriented bounds, including evaluated mesh modifiers."""
    rot,bounds = _bounds(ctx,names,source)
    low,high = [Vector(fn(col) for col in zip(*(b[i] for b in bounds))) for i,fn in enumerate((min,max))]
    center = rot @ ((high+low)*.5)
    dims = high-low
    obj = None
    if create:
        obj = bpy.data.objects.new('MRelay Bounds',None)
        ctx.collection.objects.link(obj)
        obj.empty_display_type = 'CUBE'
        obj.matrix_world = Matrix.LocRotScale(center,rot.to_quaternion(),dims*.5)
    return done('fit_bounds',center=list(center),dimensions=list(dims),object=obj.name if obj else None)


def space_bounds(ctx,names,gap=0.0,axis='X',source=None):
    """Space evaluated surfaces equally along an oriented axis, keeping extent midpoint fixed."""
    if axis not in ('X','Y','Z') or not math.isfinite(gap) or gap<0 or len(names)<2:
        raise ValueError('至少两个网格、有效轴和非负间距')
    rot,bounds = _bounds(ctx,names,source)
    objs = [ctx.view_layer.objects[n] for n in names]
    if any(o.parent or o.constraints or o.library or any(o.lock_location) for o in objs):
        raise ValueError('仅支持可自由移动的独立对象')
    a = 'XYZ'.index(axis)
    order = sorted(range(len(names)),key=lambda i:bounds[i][0][a])
    widths = [hi[a]-lo[a] for lo,hi in bounds]
    cursor = (min(lo[a] for lo,hi in bounds)+max(hi[a] for lo,hi in bounds)-sum(widths)-gap*(len(names)-1))*.5
    old = [o.matrix_world.copy() for o in objs]
    try:
        for i in order:
            delta = rot.col[a]*(cursor-bounds[i][0][a])
            objs[i].matrix_world = Matrix.Translation(delta) @ old[i]
            cursor += widths[i]+gap
        ctx.view_layer.update()
        _,after = _bounds(ctx,names,source)
        if any(abs(after[j][0][a]-after[i][1][a]-gap)>1e-5 for i,j in zip(order,order[1:])):
            raise ValueError('间距验收失败')
    except Exception:
        for o,mat in zip(objs,old):
            o.matrix_world = mat
        ctx.view_layer.update()
        raise
    return done('space_bounds',order=[names[i] for i in order],gap=gap)


def cutter_preset(ctx,shape='BOX',mode='CUT',external=False):
    """Set session cutter mode, optionally synchronize an enabled BoxCutter tool."""
    if shape not in ('BOX','CIRCLE','NGON') or mode not in ('CUT','SLICE','INTERSECT','UNION','MAKE'):
        raise ValueError('未知的切割预设')
    if external:
        if not getattr(ctx.scene,'bc',None) or not ctx.area or ctx.area.type!='VIEW_3D':
            raise ValueError('当前视口中没有可用的 BoxCutter')
        tool = ctx.workspace.tools.from_space_view3d_mode(ctx.mode,create=False)
        if not tool or 'boxcutter' not in tool.idname.lower():
            raise ValueError('请先激活 BoxCutter')
        opts = tool.operator_properties('bc.shape_draw')
        before = opts.shape_type,opts.mode
        try:
            opts.shape_type,opts.mode = shape,mode
        except Exception:
            opts.shape_type,opts.mode = before
            raise
    ctx.scene['mr_cutter'] = dict(shape=shape,mode=mode)
    return done('cutter_preset',shape=shape,mode=mode,external=external)


def cutter_shape(ctx,target=None,center=(0,0,0),size=(1,1,1),points=(),segments=32):
    """Create a closed cutter or non-destructive CSG including two-piece slices."""
    import bmesh
    preset = ctx.scene.get('mr_cutter',{})
    shape,mode = preset.get('shape','BOX'),preset.get('mode','CUT')
    if mode not in ('CUT','MAKE','UNION','INTERSECT','SLICE') or shape not in ('BOX','CIRCLE','NGON'):
        raise ValueError('无效预设')
    if len(center)!=3 or len(size)!=3 or not all(math.isfinite(x) for x in (*center,*size)) or min(size)<=0:
        raise ValueError('无效的尺寸')
    obj = ctx.view_layer.objects.get(target or '')
    if mode!='MAKE' and (not obj or obj.type!='MESH' or obj.library):
        raise ValueError('需要可编辑的网格')
    if shape=='BOX':
        loop = [(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)]
    elif shape=='CIRCLE':
        if not 3<=segments<=512:
            raise ValueError('圆周段数应在 3 至 512 之间')
        loop = [(.5*math.cos(i*math.tau/segments),.5*math.sin(i*math.tau/segments)) for i in range(segments)]
    else:
        loop = list(points)
        if not 3<=len(loop)<=512 or any(len(p)!=2 or not all(map(math.isfinite,p)) for p in loop):
            raise ValueError('需要有限的二维轮廓')
        from mathutils.geometry import intersect_line_line_2d
        edges = list(zip(loop,loop[1:]+loop[:1]))
        if len(set(map(tuple,loop)))!=len(loop) or any(intersect_line_line_2d(*map(Vector,(a,b,c,d))) is not None for i,(a,b) in enumerate(edges) for j,(c,d) in enumerate(edges) if j>i+1 and (i,j)!=(0,len(loop)-1)):
            raise ValueError('轮廓重复或自交')
    n = len(loop)
    verts = [(x*size[0],y*size[1],z*size[2]) for z in (-.5,.5) for x,y in loop]
    faces = [list(reversed(range(n))),list(range(n,2*n))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
    mesh = bpy.data.meshes.new('MRelay Cutter')
    created,mods = [],[]
    try:
        mesh.from_pydata(verts,[],faces)
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
            if abs(bm.calc_volume(signed=True))<1e-10 or any(f.calc_area()<1e-10 for f in bm.faces):
                raise ValueError('切割体退化')
            bm.to_mesh(mesh)
        finally:
            bm.free()
        cut = bpy.data.objects.new('MRelay Cutter',mesh)
        created.append(cut)
        ctx.collection.objects.link(cut)
        cut.location = center
        if mode!='MAKE':
            cut.display_type = 'WIRE'
            cut.hide_render = True
            targets = [(obj,{'CUT':'DIFFERENCE','SLICE':'DIFFERENCE'}.get(mode,mode))]
            if mode=='SLICE':
                other = obj.copy()
                created.append(other)
                ctx.collection.objects.link(other)
                targets.append((other,'INTERSECT'))
            for owner,op in targets:
                mod = owner.modifiers.new('MRelay '+op,'BOOLEAN')
                mods.append((owner,mod))
                mod.operation,mod.object,mod.solver = op,cut,'EXACT'
        ctx.view_layer.update()
        return done('cutter_shape',object=cut.name,mode=mode,outputs=[o.name for o,_ in mods])
    except Exception:
        for o,m in mods:
            o.modifiers.remove(m)
        for o in reversed(created):
            bpy.data.objects.remove(o,do_unlink=True)
        bpy.data.meshes.remove(mesh)
        raise


TOOLS = {fn.__name__:fn for fn in (keymap,versioned_startup,fit_bounds,space_bounds,cutter_preset,cutter_shape)}

def register():
    bpy.utils.register_class(MR_OT_dummy)

def unregister():
    global _saved
    _saved = None
    bpy.utils.unregister_class(MR_OT_dummy)
