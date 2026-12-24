"""Run only in a dedicated factory-startup Blender process."""
import json
from pathlib import Path
import sys
import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import modeling_plan as mp

assert bpy.app.background
ctx = bpy.context
cube = ctx.object


def check(expected=(), **options):
    result = mp.step(ctx, 'pipeline_gate', **options)
    json.dumps(result, allow_nan=False)
    assert result['passed'] == (not expected), result
    assert result['routing']['next'] == ('repair' if expected else 'accept')
    tasks = result['routing']['tasks']
    assert all(t['fix'] and t['object'] and t['stage'] for t in tasks)
    assert set(expected) <= {t['code'] for t in tasks}, result
    return result


names = [cube.name]
for bad in ([], cube.name, names * 2, ['absent'], ['Camera']):
    try:
        check(names=bad)
    except ValueError:
        continue
    raise AssertionError(bad)

assert check(names=names, limit_exclusive=13, require_uv=True)['triangles'] == 12
check(['budget'], names=names, limit_exclusive=12)
array = cube.modifiers.new('Instance', 'ARRAY')
array.relative_offset_displace = (2., 0., 0.)
assert check(names=names)['triangles'] == 24
check(['islands', 'budget'], names=names, limit_exclusive=24, require_connected=True)
cube.modifiers.remove(array)
cube.data.materials.clear()
check(['missing_material', 'missing_rig'], names=names, require_materials=True, require_weights=True)
cube.data.materials.append(bpy.data.materials.new('Material'))
check(names=names, require_materials=True)
cube.data.uv_layers.remove(cube.data.uv_layers.active)
cube.data.update()
check(['missing_uv'], names=names, require_uv=True)
cube.data.uv_layers.new()
for coord in cube.data.uv_layers.active.uv:
    coord.vector = (0, 0)
cube.data.update()
check(['invalid_uv'], names=names, require_uv=True)

bpy.ops.object.armature_add()
rig = ctx.object
mod = cube.modifiers.new('Skin', 'ARMATURE')
mod.object = rig
params = dict(names=names, require_weights=True)
check(['unweighted'], **params)
group = cube.vertex_groups.new(name=rig.data.bones[0].name)
group.add(range(8), .5, 'REPLACE')
check(['invalid_weights'], **params)
group.add(range(8), 1., 'REPLACE')
check(**params)
mod.show_render = False
check(['missing_rig'], **params)
mod.show_render = True
bpy.ops.object.mode_set(mode='EDIT')
bone = rig.data.edit_bones.new('Other')
bone.head = (0, 0, 1)
bone.tail = (0, 0, 2)
bpy.ops.object.mode_set(mode='OBJECT')
other = cube.vertex_groups.new(name='Other')
other.add(range(8), .5, 'REPLACE')
group.add(range(8), .5, 'REPLACE')
check(['excess_influences'], **params, max_influences=1)
check(**params, max_influences=2)

mesh = bpy.data.meshes.new('broken')
mesh.from_pydata([(0,0,0), (1,0,0), (2,0,0), (0,1,0), (0,-1,0)], [],
                 [(0,1,2), (0,1,3), (0,1,4)])
broken = bpy.data.objects.new('broken', mesh)
ctx.collection.objects.link(broken)
broken.select_set(True)
check(['multi_face', 'degenerate', 'boundary'], names=[broken.name])
check(**params)
assert broken.select_get() and ctx.object == rig
print('PIPELINE PASS')
