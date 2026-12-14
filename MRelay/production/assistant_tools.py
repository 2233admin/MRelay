# SPDX-License-Identifier: GPL-3.0-only
"""Local mesh diagnostics and strictly declarative actions for human review."""
import hashlib
import json
import os
import re
import stat
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path

import bpy
from bpy.props import CollectionProperty, FloatProperty, IntProperty, StringProperty

actions = {'GRID':'网格排列', 'ROW':'横排', 'COLUMN':'竖排', 'GROUND':'落地',
           'SCATTER':'散布', 'DECIMATE':'减面副本', 'SMOOTH':'平滑副本',
           'TRIANGULATE':'三角化副本', 'SUBSURF':'细分副本', 'SELECT':'仅选中'}
geometry = {'DECIMATE', 'SMOOTH', 'TRIANGULATE', 'SUBSURF'}
labels = {'zero_area_faces':'零面积面', 'loose_vertices':'孤立点', 'negative_scale':'负缩放',
          'duplicate_name':'同名或编号副本', 'zero_scale':'零缩放', 'empty_mesh':'空网格'}
MAX_BYTES = 65536
MAX_OBJECTS = 256


def _mesh_stats(mesh):
    used = bytearray(len(mesh.vertices))
    for edge in mesh.edges:
        a, b = edge.vertices
        used[a] = used[b] = 1
    return {'zero_area_faces':sum(face.area <= 1e-12 for face in mesh.polygons),
            'loose_vertices':used.count(0), 'empty_mesh':not len(mesh.vertices)}


def describe(ctx):
    scene = ctx.scene
    objects, stats = [], {}
    issues = {key:[] for key in labels}
    def stem(name):
        return re.sub(r'\.\d{3,}$', '', name).casefold()
    names = Counter(stem(o.name) for o in scene.objects)
    for obj in scene.objects:
        flags = {'negative_scale':min(obj.scale) < 0,
                 'zero_scale':any(abs(v) < 1e-10 for v in obj.scale),
                 'duplicate_name':names[stem(obj.name)] > 1}
        if obj.type == 'MESH':
            if obj.data not in stats:
                stats[obj.data] = _mesh_stats(obj.data)
            flags.update(stats[obj.data])
        for key, value in flags.items():
            if value:
                issues[key].append(obj.name)
        objects.append(dict(name=obj.name, type=obj.type, selected=obj.select_get(),
                            faces=len(obj.data.polygons) if obj.type=='MESH' else 0,
                            size=list(obj.dimensions), diagnostics=flags))
    missing = [i.name for i in bpy.data.images if i.source=='FILE' and not i.packed_file
               and i.filepath and not Path(bpy.path.abspath(i.filepath, library=i.library)).is_file()]
    problem_names = sorted({name for group in issues.values() for name in group})
    return dict(scene=scene.name, objects=objects, camera=scene.camera.name if scene.camera else '',
                missing=missing, issues=issues, issue_objects=problem_names, allowed=list(actions),
                example=dict(scene=scene.name, action='GROUND', objects=[o.name for o in ctx.selected_objects]))


def _unique(pairs):
    if len(pairs) != len(dict(pairs)):
        raise ValueError("JSON 字段重复")
    return dict(pairs)


def _name(value):
    return (isinstance(value, str) and bool(value.strip()) and len(value.encode('utf8')) <= 255
            and not any(unicodedata.category(c) in {'Cc','Cf','Cs'} for c in value))


def validate(ctx, raw):
    if len(raw) > MAX_BYTES or len(raw.encode('utf8')) > MAX_BYTES:
        raise ValueError("指令超过 64 KiB")
    try:
        p = json.loads(raw, object_pairs_hook=_unique)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("需要有效的 JSON 对象") from exc
    if not isinstance(p, dict) or set(p) != {'scene','action','objects'}:
        raise ValueError("只接受 scene、action、objects 三个字段")
    if not _name(p['scene']) or ctx.scene.name != p['scene']:
        raise ValueError("指令与当前场景不符")
    if not isinstance(p['action'],str) or p['action'] not in actions:
        raise ValueError("操作未列入允许列表")
    names = p['objects']
    if not isinstance(names,list) or not 1 <= len(names) <= MAX_OBJECTS or not all(map(_name,names)):
        raise ValueError("请列出 1–256 个有效对象名")
    if len(set(names)) != len(names):
        raise ValueError("对象名重复")
    return p


def _targets(ctx, names):
    needed = set(names)
    found = {}
    for obj in ctx.scene.objects:
        if obj.name in needed:
            if obj.name in found:
                raise ValueError("当前场景存在同名对象")
            found[obj.name] = obj
    for name in names:
        obj = found.get(name)
        if not obj or obj.hide_select or ctx.view_layer.objects.get(name) != obj or not obj.visible_get():
            raise ValueError("对象缺失、隐藏或不可选 · " + name)
    return [found[name] for name in names]


def _select(ctx, names):
    if ctx.mode != 'OBJECT':
        raise ValueError("请切换到物体模式")
    objects = _targets(ctx, names)
    before, active = list(ctx.selected_objects), ctx.view_layer.objects.active
    try:
        for obj in before:
            obj.select_set(False)
        for obj in objects:
            obj.select_set(True)
        ctx.view_layer.objects.active = objects[0]
        if set(ctx.selected_objects) != set(objects):
            raise ValueError("部分对象不可选")
    except Exception:
        for obj in objects:
            obj.select_set(False)
        for obj in before:
            obj.select_set(True)
        ctx.view_layer.objects.active = active
        raise


def plan(ctx):
    p = validate(ctx, ctx.window_manager.mr_plan)
    if set(_targets(ctx, p['objects'])) != set(ctx.selected_objects):
        raise ValueError("请先选中提案中的全部对象")
    return p['action']


def _directory(ctx, name):
    from .. import project
    folder = project(ctx.window_manager.mrelay) / name
    if folder.is_symlink() or folder.resolve() != folder:
        raise ValueError("项目子目录不能是链接")
    return folder


def _regular(path):
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or getattr(info,'st_file_attributes',0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError("只接受项目内的普通文件")
    return info


def history(ctx):
    wm = ctx.window_manager
    wm.mr_history.clear()
    wm.mr_index = 0
    entries = []
    with os.scandir(_directory(ctx,'proposals')) as files:
        for i, entry in enumerate(files):
            if i >= 4096:
                raise ValueError("请归档旧提案，目录最多 4096 项")
            if not entry.name.endswith('.json') or not _name(entry.name):
                continue
            try:
                info = _regular(Path(entry.path))
            except (OSError, ValueError):
                continue
            entries.append((info.st_mtime_ns, entry.name))
    for _, name in sorted(entries, reverse=True):
        wm.mr_history.add().name = name


def load(ctx, name):
    wm = ctx.window_manager
    wm.mr_plan = ''
    if not _name(name) or not name.endswith('.json') or any(ch in name for ch in '/\\:'):
        raise ValueError("无效提案文件名")
    path = _directory(ctx,'proposals') / name
    info = _regular(path)
    if info.st_size > MAX_BYTES:
        raise ValueError("提案超过 64 KiB")
    with path.open('rb') as handle:
        if not os.path.samestat(info, os.fstat(handle.fileno())):
            raise ValueError("文件已改变，请重新读取")
        raw = handle.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("提案超过 64 KiB")
    text = raw.decode('utf-8-sig')
    validate(ctx, text)
    wm.mr_plan = text.strip()


def _details(ctx, action):
    cfg = ctx.scene.mrelay_layout
    if action == 'DECIMATE':
        return f"保留比例 {ctx.window_manager.mr_ratio:.4g}"
    if action in geometry:
        return "新建重叠副本并添加修改器"
    if action == 'GROUND':
        return "原件移至世界 Z = 0"
    if action == 'SELECT':
        return "仅改变选区，不修改几何"
    detail = f"移动原件，间距 {cfg.gap:.5g}"
    if action in {'GRID','SCATTER'}:
        detail += f"，列数 {cfg.columns or '自动'}"
    if action == 'SCATTER':
        detail += f"，偏移 {cfg.jitter:.5g}，种子 {cfg.seed}"
    return detail


def _signature(ctx):
    action = plan(ctx)
    return hashlib.sha256((ctx.window_manager.mr_plan + _details(ctx,action)).encode('utf8')).hexdigest()


def _review(ui, ctx, p):
    ui.label(text="场景 · " + p['scene'])
    ui.label(text=actions[p['action']] + ' · ' + p['action'])
    ui.label(text=_details(ctx,p['action']))
    ui.label(text=f"全部对象 · {len(p['objects'])}")
    for index, name in enumerate(p['objects'], 1):
        ui.label(text=f"{index}. {name}")


class MR_PG_proposal(bpy.types.PropertyGroup):
    name: StringProperty()


class MR_OT_tool(bpy.types.Operator):
    bl_idname = 'mrelay.tool'
    bl_label = '核对操作'
    bl_options = {'UNDO'}
    mode: StringProperty(options={'HIDDEN'})
    signature: StringProperty(options={'HIDDEN','SKIP_SAVE'})

    def invoke(self,ctx,event):
        if self.mode == 'apply':
            try:
                self.signature = _signature(ctx)
            except ValueError as exc:
                self.report({'ERROR'},str(exc))
                return {'CANCELLED'}
            return ctx.window_manager.invoke_props_dialog(self, width=520, confirm_text="确认应用")
        return self.execute(ctx)

    def draw(self,ctx):
        try:
            _review(self.layout,ctx,validate(ctx,ctx.window_manager.mr_plan))
        except ValueError as exc:
            self.layout.label(text=str(exc),icon='ERROR')

    def execute(self,ctx):
        try:
            op = self.mode
            wm = ctx.window_manager
            if op in {'inspect','issues'}:
                report = describe(ctx)
                wm.mr_summary = ' · '.join(f"{labels[k]} {len(v)}" for k,v in report['issues'].items())
                if op == 'issues':
                    names = report['issue_objects']
                    if names:
                        _select(ctx,names)
                    self.report({'INFO'},f"发现 {len(names)} 个待检查对象")
                else:
                    root = _directory(ctx,'reports')
                    root.mkdir(parents=True,exist_ok=True)
                    dest = root / (datetime.now().strftime('%Y%m%d-%H%M%S-%f')+'.json')
                    with dest.open('x',encoding='utf8') as stream:
                        json.dump(report,stream,ensure_ascii=False,indent=2)
                    self.report({'INFO'},f"{len(report['issue_objects'])} 个待检查对象，{len(report['missing'])} 张缺图 · reports/{dest.name}")
                return {'FINISHED'}
            if op in {'latest','history','load'}:
                wm.mr_plan = ''
                if op != 'load':
                    history(ctx)
                if not 0 <= wm.mr_index < len(wm.mr_history):
                    raise ValueError("没有待审核提案")
                if op != 'history':
                    load(ctx,wm.mr_history[wm.mr_index].name)
                return {'FINISHED'}
            if op == 'select':
                _select(ctx,validate(ctx,wm.mr_plan)['objects'])
                return {'FINISHED'}
            if op == 'apply':
                if self.signature and self.signature != _signature(ctx):
                    raise ValueError("内容已变更，请重新审核")
                op = plan(ctx)
                if op == 'SELECT':
                    return {'FINISHED'}
            if ctx.mode != 'OBJECT' or not ctx.selected_objects:
                raise ValueError('请在物体模式选中对象')
            if op in ('GRID','ROW','COLUMN','GROUND','SCATTER'):
                return bpy.ops.mrelay.layout(mode=op)
            if op not in geometry or any(o.type != 'MESH' for o in ctx.selected_objects):
                raise ValueError('只支持网格物体')
            copies = []
            for src in list(ctx.selected_objects):
                obj = src.copy()
                obj.data = src.data.copy()
                obj.name = src.name+' · '+actions[op]
                ctx.scene.collection.objects.link(obj)
                copies.append(obj)
                mod = obj.modifiers.new('MRelay',op)
                if op == 'DECIMATE':
                    mod.ratio = wm.mr_ratio
                src.select_set(False)
                obj.select_set(True)
            ctx.view_layer.objects.active = copies[0]
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}


class MR_PT_tools(bpy.types.Panel):
    bl_category = 'MRelay'
    bl_label = '几何与 Agent 协作'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self,ctx):
        ui, wm = self.layout, ctx.window_manager
        ui.prop(wm,'mr_ratio')
        grid = ui.grid_flow(columns=2,align=True)
        for key in ('DECIMATE','SUBSURF','TRIANGULATE','SMOOTH'):
            grid.operator('mrelay.tool',text=actions[key]).mode = key
        ui.label(text='副本与原件重叠，可单独查看')
        ui.operator('mrelay.tool',text='导出场景检查报告 · JSON').mode = 'inspect'
        ui.operator('mrelay.tool',text='检查并选中问题对象').mode = 'issues'
        if wm.mr_summary:
            for line in wm.mr_summary.split(' · '):
                ui.label(text=line)
        box = ui.box()
        box.label(text='MCP · 待确认')
        row = box.row(align=True)
        row.operator('mrelay.tool',text='读取最新').mode = 'latest'
        row.operator('mrelay.tool',text='刷新历史').mode = 'history'
        if wm.mr_history:
            box.template_list('UI_UL_list','mr_proposals',wm,'mr_history',wm,'mr_index',rows=3)
            box.operator('mrelay.tool',text='读取所选提案').mode = 'load'
        box.prop(wm,'mr_plan')
        if wm.mr_plan:
            try:
                p = validate(ctx,wm.mr_plan)
                _review(box,ctx,p)
                box.operator('mrelay.tool',text='选中列出的对象').mode = 'select'
                key = plan(ctx)
                if key != 'SELECT':
                    box.operator('mrelay.tool',text='审核并应用…').mode = 'apply'
            except ValueError as exc:
                box.label(text=str(exc),icon='ERROR')


classes = (MR_PG_proposal, MR_OT_tool, MR_PT_tools)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    wm = bpy.types.WindowManager
    wm.mr_history = CollectionProperty(type=MR_PG_proposal,options={'SKIP_SAVE'})
    wm.mr_index = IntProperty(default=0,options={'SKIP_SAVE'})
    wm.mr_summary = StringProperty(options={'SKIP_SAVE'})
    wm.mr_plan = StringProperty(name='Agent JSON',options={'SKIP_SAVE'})
    wm.mr_ratio = FloatProperty(name='减面保留比例',default=.5,min=.01,max=1)


def unregister():
    wm = bpy.types.WindowManager
    del wm.mr_history, wm.mr_index, wm.mr_summary, wm.mr_plan, wm.mr_ratio
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
