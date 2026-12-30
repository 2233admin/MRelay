"""Local static mesh operations, with one persistent mesh swap per object."""
import math
import bpy
import bmesh
from .geometry_gate import LIMIT, MAX_LIMIT, inspect, summary

STASH = '_mrelay_mesh_backup_v1'


def validate(obj, *, scaled=False):
    if obj is None or obj.type != 'MESH' or obj.mode != 'OBJECT' or not obj.is_editable:
        raise ValueError('请在物体模式激活可编辑网格')
    if obj.modifiers or obj.data.shape_keys or obj.vertex_groups or obj.data.animation_data:
        raise ValueError('仅支持未绑定、无修改器、无形态键的静态网格')
    if scaled:
        basis=obj.matrix_world.to_3x3()
        if not basis.is_orthogonal_axis_vectors or basis.determinant()<=1e-10:
            raise ValueError('缩放退化、翻转或有剪切')
    elif any(abs(x-1) > 1e-5 for x in obj.scale):
        raise ValueError('请先应用缩放')


def swap(obj):
    validate(obj,scaled=True)
    old = obj.get(STASH)
    if not isinstance(old, bpy.types.Mesh):
        raise ValueError('没有可切换的网格快照')
    current = obj.data
    obj.data = old
    obj[STASH] = current


def bevel(ctx, obj, edge_ids, width, segments, closed=True):
    validate(obj)
    if not math.isfinite(width) or width <= 0 or not 1 <= segments <= 12:
        raise ValueError('宽度必须为正，段数范围 1 至 12')
    ids = sorted(set(edge_ids))
    base = obj.data
    if not ids or ids[0] < 0 or ids[-1] >= len(base.edges):
        raise ValueError('请在编辑模式选边，再回到物体模式')
    def apply(bm):
        bm.edges.ensure_lookup_table()
        edges = [bm.edges[i] for i in ids]
        if not all(e.is_manifold for e in edges):
            raise ValueError('倒角边必须各连接两个面')
        result = bmesh.ops.bevel(bm, geom=edges, offset=width, segments=segments,
                                 affect='EDGES', profile=0.5, clamp_overlap=True)
        if not result['faces']:
            raise ValueError('倒角未产生新面')
        return dict(kind='bevel', edges=ids, requested_width=width, segments=segments)
    return trial(ctx, obj, apply, closed)


def trial(ctx, obj, apply, closed=True, scope=None, *, scaled=False):
    def edit(candidate):
        bm = bmesh.new()
        try:
            bm.from_mesh(candidate)
            bm.faces.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.normal_update()
            operation = apply(bm)
            bm.normal_update()
            bm.to_mesh(candidate)
            candidate.update()
            return operation
        finally:
            bm.free()
    return edit_copy(ctx,obj,edit,closed,scope,scaled=scaled)


def edit_copy(ctx,obj,edit,closed=True,scope=None,*,scaled=False):
    validate(obj,scaled=scaled)
    base = obj.data
    scope = list(ctx.selected_objects) if scope is None else list(scope)
    if obj not in scope:
        scope.append(obj)
    before = inspect(ctx,scope,closed)
    candidate = base.copy()
    candidate.use_fake_user = False
    committed = False
    try:
        operation = edit(candidate)
        obj.data = candidate
        ctx.view_layer.update()
        # The budget stops an edit that goes over it, not work on an object that already was.
        own = next((m['triangles'] for m in before['meshes'] if m['name'] == obj.name), 0)
        limit = LIMIT if own < LIMIT else MAX_LIMIT
        report = inspect(ctx, scope, closed, limit)
        report['operation'] = dict(operation, object=obj.name, before_triangles=before['triangles'])
        if report['passed']:
            obj[STASH] = base.copy() if base.users else base
            committed = True
        return report
    finally:
        if candidate is not None and not committed:
            obj.data = base
            if not candidate.users:
                bpy.data.meshes.remove(candidate)
            ctx.view_layer.update()


class MR_OT_trial_bevel(bpy.types.Operator):
    bl_idname = 'mrelay.trial_bevel'
    bl_label = '试做选边倒角'
    bl_options = {'REGISTER', 'UNDO'}
    width: bpy.props.FloatProperty(name='宽度', default=0.02, min=0.000001, subtype='DISTANCE')
    segments: bpy.props.IntProperty(name='段数', default=3, min=1, max=12)

    def invoke(self, ctx, event):
        return ctx.window_manager.invoke_props_dialog(self)

    def execute(self, ctx):
        import json
        try:
            obj = ctx.object
            validate(obj)
            r = bevel(ctx, obj, [e.index for e in obj.data.edges if e.select],
                      self.width, self.segments, ctx.window_manager.mr_run.mesh_closed)
        except ValueError as err:
            self.report({'WARNING'}, str(err))
            return {'CANCELLED'}
        text = bpy.data.texts.new('MRelay-bevel.json')
        text.write(json.dumps(r, ensure_ascii=False, indent=2))
        self.report({'INFO'} if r['passed'] else {'WARNING'}, summary(r) + ' · ' + text.name)
        return {'FINISHED'}


class MR_OT_swap_mesh(bpy.types.Operator):
    bl_idname = 'mrelay.swap_mesh'
    bl_label = '交换网格与上次快照'
    bl_options = {'UNDO'}

    def execute(self, ctx):
        try:
            swap(ctx.object)
        except ValueError as err:
            self.report({'WARNING'}, str(err))
            return {'CANCELLED'}
        return {'FINISHED'}
