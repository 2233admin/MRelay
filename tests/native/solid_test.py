import sys,bpy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
MRelay.register()
from MRelay.automation import solids,mesh_trial
ctx=bpy.context
target=ctx.object
base=target.data
bpy.ops.mesh.primitive_cube_add(location=(1,.25,.5))
source=ctx.object
target.select_set(True)
ctx.view_layer.objects.active=target
for mode,volume in [('DIFFERENCE',5.375),('INTERSECT',2.625),('UNION',13.375)]:
    import bmesh
    assert bpy.ops.mrelay.csg(mode=mode)=={'FINISHED'}
    bm=bmesh.new()
    bm.from_mesh(target.data)
    assert abs(bm.calc_volume()-volume)<1e-4
    bm.free()
    mesh_trial.swap(target)
    assert target.data==base
    print(mode,volume)
source.location.x=12
ctx.view_layer.update()
assert not solids.boolean(ctx,target,source,'INTERSECT')['passed']
assert target.data==base
assert bpy.ops.mrelay.quad_sphere(steps=8)=={'FINISHED'}
ball=bpy.data.objects['MRelay_QuadSphere']
assert len(ball.data.polygons)==384
assert all(len(f.vertices)==4 for f in ball.data.polygons)
try:solids.normals(ctx,target,ball,.001)
except ValueError:pass
else:raise AssertionError()
assert target.data==base
source.select_set(False)
ball.select_set(True)
assert bpy.ops.mrelay.project_normals()=={'FINISHED'}
assert target.data.has_custom_normals
assert target.data.corner_normals[0].vector.dot(target.data.vertices[target.data.loops[0].vertex_index].co.normalized())>.95
mesh_trial.swap(target)
assert target.data==base
from MRelay.automation import modeling_plan as mp
from MRelay import skills
assert 'mp.step' in skills.get_instructions('mesh-workflow')
assert len(mp.catalog())>=18
r=mp.step(ctx,'quad_sphere',steps=4,radius=.7)
assert r['passed'] and r['triangles']==192
new=bpy.data.objects[r['operation']['object']]
r=mp.asset_check(ctx,[new])
assert r['passed'] and r['asset_observations'][0]['missing_material_faces']==96
assert mp.step(ctx,'normals',target=target.name,source=new.name)['passed']
try:mp.step(ctx,'wm.quit_blender')
except ValueError:pass
else:raise AssertionError()
print('SKILL PASS')

MRelay.unregister()
print('SOLID PASS')
