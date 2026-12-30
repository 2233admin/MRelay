"""MRelay geometry contract. Read evaluated meshes without editing source data."""
import json
import math
import bpy
import bmesh
from . import surface_scan

# Strictly below LIMIT unless a caller names another bound, which may not exceed MAX_LIMIT.
LIMIT = 12000
MAX_LIMIT = 2_000_000

FIX = {
    'coincident': '检查完全重合的三角形，移除重复几何',
    'z_fighting_risk': '同向表面相距约 1 毫米以内且局部重叠，导出后可能闪烁。检查接缝或将饰面合并到基底',
    'self_crossing': '检查同一对象穿插的面，调整布线或拆分部件',
    'part_crossing': '复核部件间穿插是否为有意装配',
    'islands': '复核独立面片是否应连成连续表面',
    'pair_limit': '候选对超限，请拆分重叠部件后重新检测',
    'empty': '提供至少一个有面的网格，检查修改器输出',
    'unsupported': '先将曲线、实例等转换为实际网格',
    'nonfinite': '检查坐标与变换中的 NaN 或无穷大',
    'degenerate': '检查零面积三角形，合并重合点或重建面',
    'loose': '清理孤立顶点与未连接面的边',
    'boundary': '填补开口或焊接接缝',
    'multi_face': '拆分多面共边，移除内部面',
    'winding': '统一相邻面绕序，重算法线',
    'pinch': '拆分仅以一个顶点连接的面扇',
    'duplicate': '移除使用同一组顶点的重复三角形',
    'budget': '降低细分级别或简化高面数部件，合计必须低于 {limit}',
}


def inspect(ctx, objects, closed=False, limit=LIMIT):
    rows = []
    graph = ctx.evaluated_depsgraph_get()
    report = dict(schema='mrelay.mesh.v1', closed=closed, limit_exclusive=limit,
                  frame=ctx.scene.frame_current, triangles=0, meshes=[], issues=[])

    def issue(name, code, unit, ids, blocking=True):
        if ids:
            report['issues'].append(dict(object=name, code=code, unit=unit, count=len(ids),
                                         samples=ids[:8], blocking=blocking, fix=FIX[code].format(limit=limit)))

    for source in objects:
        name = source.name
        obj = source.evaluated_get(graph)
        if obj.type == 'MESH' and not obj.is_evaluated:
            raise ValueError(f'{name} 在视口中已停用，读不到当前位置和修改器结果。请先在视口中启用再检查')
        if obj.is_instancer or obj.type not in {'MESH', 'ARMATURE'}:
            issue(name, 'unsupported', 'object', [name])
            continue
        if obj.type == 'ARMATURE':
            continue
        mesh = obj.to_mesh()
        try:
            mesh.calc_loop_triangles()
            count = len(mesh.loop_triangles)
            report['triangles'] += count
            report['meshes'].append(dict(name=name, triangles=count))
            if not count:
                issue(name, 'empty', 'object', [name])
                continue
            points = [obj.matrix_world @ v.co for v in mesh.vertices]
            bad = [i for i, p in enumerate(points) if not all(map(math.isfinite, p))]
            if bad:
                issue(name, 'nonfinite', 'vertex', bad)
                continue
            sizes = surface_scan.islands(mesh)
            report['meshes'][-1].update(islands=len(sizes), largest_faces=sizes[:8])
            if len(sizes)>1:
                issue(name, 'islands', 'component_faces', sizes, False)
            if report['triangles'] < report['limit_exclusive']:
                # A mirroring transform turns the corners round. Turn them back so normals point outward.
                step = -1 if obj.matrix_world.determinant() < 0 else 1
                rows.extend((name, t.polygon_index, tuple(t.vertices), tuple(points[v] for v in t.vertices)[::step])
                            for t in mesh.loop_triangles)
            seen, repeats, flat = set(), [], []
            for tri in mesh.loop_triangles:
                key = tuple(sorted(tri.vertices))
                if key in seen:
                    repeats.append(tri.polygon_index)
                seen.add(key)
                a, b, c = (points[i] for i in key)
                cross = (b-a).cross(c-a)
                if not all(map(math.isfinite, cross)) or cross.length_squared == 0:
                    flat.append(tri.polygon_index)
            issue(name, 'duplicate', 'polygon', sorted(set(repeats)))
            issue(name, 'degenerate', 'polygon', sorted(set(flat)))
            bm = bmesh.new()
            try:
                bm.from_mesh(mesh)
                issue(name, 'loose', 'vertex', [v.index for v in bm.verts if not v.link_edges])
                issue(name, 'loose', 'edge', [e.index for e in bm.edges if e.is_wire])
                issue(name, 'boundary', 'edge', [e.index for e in bm.edges if e.is_boundary], closed)
                issue(name, 'multi_face', 'edge', [e.index for e in bm.edges if len(e.link_faces)>2])
                issue(name, 'winding', 'edge', [e.index for e in bm.edges if e.is_manifold and not e.is_contiguous])
                issue(name, 'pinch', 'vertex', [v.index for v in bm.verts if v.link_faces and not v.is_manifold])
            finally:
                bm.free()
        finally:
            obj.to_mesh_clear()
    if not report['meshes']:
        issue('*', 'empty', 'scene', ['selection'])
    if report['triangles'] >= report['limit_exclusive']:
        issue('*', 'budget', 'scene', ['total'])
    report['surface_scan'] = 'skipped_budget' if report['triangles'] >= report['limit_exclusive'] else 'checked'
    if report['surface_scan']=='checked':
        surface_scan.analyze(rows, issue, gap=.001 / ctx.scene.unit_settings.scale_length)
        if any(i['code']=='pair_limit' for i in report['issues']):
            report['surface_scan']='incomplete'
    report['passed'] = not any(i['blocking'] for i in report['issues'])
    return report


def summary(r):
    result = '通过' if r['passed'] else '拦截'
    first = next((i for i in r['issues'] if i['blocking']), None)
    detail = first['object'] + ' · ' + first['fix'] if first else f"{len(r['issues'])} 项提醒"
    if any(i['code']=='z_fighting_risk' for i in r['issues']):
        detail += ' · 表面可能闪烁'
    return f"几何{result} · {r['triangles']} 三角形 · {detail}"


def enforce(ctx, job):
    if not job.get('mesh_gate'):
        return
    r = inspect(ctx, job['objects'], job['mesh_closed'])
    job['geometry'] = r
    path = job['folder'] / 'geometry.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding='utf8')
    tmp.replace(path)
    if not r['passed']:
        raise ValueError(summary(r) + ' · 详见 geometry.json')


class MR_OT_geometry(bpy.types.Operator):
    bl_idname = 'mrelay.check_geometry'
    bl_label = '检查选中模型'

    @classmethod
    def poll(cls, ctx):
        return ctx.mode == 'OBJECT' and bool(ctx.selected_objects)

    def execute(self, ctx):
        r = inspect(ctx, ctx.selected_objects, ctx.window_manager.mr_run.mesh_closed)
        text = bpy.data.texts.new('MRelay-geometry.json')
        text.write(json.dumps(r, ensure_ascii=False, indent=2))
        self.report({'INFO'} if r['passed'] else {'WARNING'}, summary(r) + ' · ' + text.name)
        return {'FINISHED'}
