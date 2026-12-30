# SPDX-License-Identifier: GPL-3.0-only
"""Read-only quality gate for a named asset in the current view layer."""
import math

from . import geometry_gate


def _armatures(obj, weights):
    for mod in obj.modifiers:
        if (mod.type == 'ARMATURE' and mod.show_viewport and mod.show_render and
                mod.object and mod.object.type == 'ARMATURE' and
                (not weights or mod.use_vertex_groups) and
                any(b.use_deform for b in mod.object.data.bones)):
            yield mod.object


def _weight_errors(obj, rigs, limit):
    bones = {b.name for rig in rigs for b in rig.data.bones if b.use_deform}
    deform = {g.index for g in obj.vertex_groups if g.name in bones}
    missing, invalid, excess = [], [], []
    for vertex in obj.data.vertices:
        weights = [g.weight for g in vertex.groups if g.group in deform and g.weight != 0]
        if not weights:
            missing.append(vertex.index)
        elif (not all(math.isfinite(w) and w > 0 for w in weights) or
              abs(sum(weights) - 1) > .001):
            invalid.append(vertex.index)
        if len(weights) > limit:
            excess.append(vertex.index)
    return missing, invalid, excess


def pipeline_gate(ctx, names, limit_exclusive=geometry_gate.LIMIT, closed=True, require_rig=False,
                  require_weights=False, require_materials=False, require_uv=False,
                  max_influences=4, require_connected=False):
    """Validate an explicit mesh scope without changing selection or applying repairs."""
    if (not isinstance(names, (list, tuple)) or not names or
            not all(isinstance(n, str) and n for n in names) or len(set(names)) != len(names)):
        raise ValueError('提供非空且不重复的网格对象名列表')
    if type(limit_exclusive) is not int or not 1 <= limit_exclusive <= geometry_gate.MAX_LIMIT:
        raise ValueError(f'三角面上限必须是 1 到 {geometry_gate.MAX_LIMIT} 的整数，且不含上限')
    if type(max_influences) is not int or max_influences < 1:
        raise ValueError('每顶点骨骼影响上限必须是正整数')
    if not all(type(v) is bool for v in (closed, require_rig, require_weights,
                                          require_materials, require_uv, require_connected)):
        raise ValueError('检查开关必须为布尔值')
    objects = []
    for name in names:
        obj = ctx.view_layer.objects.get(name)
        if not obj or obj.type != 'MESH' or obj.mode != 'OBJECT':
            raise ValueError('当前视图层缺少物体模式的网格 ' + name)
        objects.append(obj)

    report = geometry_gate.inspect(ctx, objects, closed, max(limit_exclusive, geometry_gate.LIMIT))
    issues = report['issues']
    report.update(limit_exclusive=limit_exclusive, geometry_checked=True,
                  operation=dict(kind='pipeline_gate', names=list(names)),
                  asset_observations=[], requirements=dict(
                      rig=require_rig or require_weights, weights=require_weights,
                      materials=require_materials, uv=require_uv,
                      max_influences=max_influences, connected=require_connected))
    for issue in issues:
        issue['stage'] = 'budget' if issue['code'] == 'budget' else 'geometry'
        if issue['code'] == 'islands' and require_connected:
            issue['blocking'] = True

    def block(stage, name, code, unit, ids, fix):
        if ids:
            issues.append(dict(stage=stage, object=name, code=code, unit=unit,
                               count=len(ids), samples=ids[:8], blocking=True, fix=fix))

    if report['triangles'] >= limit_exclusive:
        issues[:] = [i for i in issues if i['code'] != 'budget']
        block('budget', '*', 'budget', 'scene', [report['triangles']],
              f'降低细分或简化高面数部件，合计必须低于 {limit_exclusive}')
    graph = ctx.evaluated_depsgraph_get()
    for source in objects:
        obj = source.evaluated_get(graph)
        name = source.name
        slots = obj.material_slots
        missing = [p.index for p in obj.data.polygons if
                   p.material_index >= len(slots) or slots[p.material_index].material is None]
        rigs = list(_armatures(obj, require_weights))
        uv = next((u for u in obj.data.uv_layers if u.active_render), None)
        report['asset_observations'].append(dict(
            name=name, armatures=[r.name for r in rigs], missing_material_faces=len(missing),
            render_uv=uv.name if uv else None, uv_layers=[u.name for u in obj.data.uv_layers],
            shape_keys=len(source.data.shape_keys.key_blocks) if source.data.shape_keys else 0))
        if require_materials:
            block('material', name, 'missing_material', 'polygon', missing, '为这些面指定有效材质槽')
        if require_uv:
            if not uv:
                block('uv', name, 'missing_uv', 'object', [name], '展开网格并激活渲染 UV 层')
            else:
                bad = []
                obj.data.calc_loop_triangles()
                for triangle in obj.data.loop_triangles:
                    a, b, c = (uv.uv[i].vector for i in triangle.loops)
                    area = (b - a).cross(c - a)
                    if not math.isfinite(area) or area == 0:
                        bad.append(triangle.polygon_index)
                block('uv', name, 'invalid_uv', 'polygon', sorted(set(bad)), '重展非有限或零面积 UV 面')
        if (require_rig or require_weights) and not rigs:
            block('rig', name, 'missing_rig', 'object', [name],
                  '启用视口及渲染骨架修改器，检查变形骨骼与顶点组绑定')
        elif require_weights:
            missing, invalid, excess = _weight_errors(obj, rigs, max_influences)
            block('weights', name, 'unweighted', 'vertex', missing, '绑定到有效变形骨骼的同名顶点组')
            block('weights', name, 'invalid_weights', 'vertex', invalid, '清除异常权重并归一化变形组')
            block('weights', name, 'excess_influences', 'vertex', excess,
                  f'每顶点最多保留 {max_influences} 个变形组并重新归一化')

    tasks = [{k: i[k] for k in ('stage', 'object', 'code', 'unit', 'count', 'samples', 'fix')}
             for i in issues if i['blocking']]
    report['passed'] = not tasks
    report['routing'] = dict(next='repair' if tasks else 'accept', tasks=tasks)
    return report
