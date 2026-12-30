import bpy, sys, json, math, tempfile
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
MRelay.register()
from MRelay.automation import geometry_gate as g
ctx=bpy.context
cube=ctx.object
def check(objects, closed=True):
    return g.inspect(ctx,objects,closed)
assert check([cube])['passed']
assert bpy.ops.mrelay.check_geometry()=={'FINISHED'}
assert json.loads(bpy.data.texts['MRelay-geometry.json'].as_string())['triangles']==12
assert not check([])['passed']
cube.modifiers.new('Sub','SUBSURF').levels=1
assert check([cube])['triangles']==48
cube.modifiers.clear()
cube.scale.z=0
assert 'degenerate' in {i['code'] for i in check([cube])['issues']}
cube.scale.z=1
bpy.ops.mesh.primitive_plane_add()
plane=ctx.object
assert check([plane],False)['passed']
assert not check([plane])['passed']

# A finish may share only part of a floor. Report its two polygon IDs once,
# without changing the gate or duplicating a coincident-triangle error.
finish = plane.copy()
ctx.collection.objects.link(finish)


def depth_warnings(x, z, flip=False, reverse=False):
    finish.location = (x, 0, z)
    finish.rotation_euler.x = math.pi if flip else 0
    report = check([finish, plane] if reverse else [plane, finish], False)
    risks = [i for i in report['issues'] if i['code'] == 'z_fighting_risk']
    assert not risks or report['passed']
    return risks


for gap in (0, .001):
    risk, = depth_warnings(.8, gap)
    assert risk['count'] == 1 and not risk['blocking']
    assert risk['samples'] == [[(plane.name, 0), (finish.name, 0)]]
assert not depth_warnings(2, 0)
assert not depth_warnings(.8, .01)
assert not depth_warnings(.8, 0, flip=True)
assert not depth_warnings(0, 0)
ctx.scene.unit_settings.scale_length = .01
assert depth_warnings(.8, .05)  # half a millimetre
ctx.scene.unit_settings.scale_length = 1

# A large base must not inflate the gap tolerance for a tiny panel.
plane.scale = (500, 500, 1)
for reverse in (True, False):
    assert not depth_warnings(.8, .0015, reverse=reverse)
    assert depth_warnings(.8, .0005, reverse=reverse)
plane.scale = (1, 1, 1)
finish.location = (.8, 0, 0)
with patch.object(g.surface_scan, '_MAX_NEIGHBOURS', 1):
    limited = check([plane, finish], False)
    assert limited['passed'] and limited['surface_scan'] == 'incomplete'
    assert any(i['code'] == 'pair_limit' and not i['blocking'] for i in limited['issues'])
bpy.data.objects.remove(finish, do_unlink=True)

with tempfile.TemporaryDirectory() as folder:
    j=dict(mesh_gate=True,mesh_closed=True,folder=Path(folder),objects=[plane])
    try:g.enforce(ctx,j)
    except ValueError:pass
    else:raise AssertionError('open mesh escaped')
    assert not json.loads((Path(folder)/'geometry.json').read_text('utf8'))['passed']
    j['objects']=[cube]
    g.enforce(ctx,j)
    assert j['geometry']['passed']
bpy.ops.mesh.primitive_grid_add(x_subdivisions=100,y_subdivisions=60)
grid=ctx.object
r=check([grid],False)
assert r['triangles']==12000 and not r['passed'],r
mesh=bpy.data.meshes.new('shared')
mesh.from_pydata([(0,0,0),(1,0,0),(0,1,0),(0,0,1),(0,-1,0)],[],[(0,1,2),(1,0,3),(0,1,4)])
ob=bpy.data.objects.new('bad',mesh)
ctx.collection.objects.link(ob)
assert 'multi_face' in {i['code'] for i in check([ob],False)['issues']}
from MRelay import automation as run
with tempfile.TemporaryDirectory() as folder:
    bpy.ops.object.select_all(action='DESELECT')
    plane.select_set(True)
    run.active=dict(mesh_gate=True,mesh_closed=True,folder=Path(folder),objects=[plane],
        scene=ctx.scene.name,root=None,plan={},steps=['复核','导出'],index=0,paused=False,awaiting=False)
    with patch.object(run,'project',return_value=None), patch.object(run,'notify'), patch.object(run.native,'advance') as advance:
        try:run.step(ctx)
        except ValueError as e:assert 'geometry.json' in str(e)
        else:raise AssertionError('gate bypass')
        advance.assert_not_called()
        assert run.active['index']==0
    run.active=None

from MRelay.automation import mesh_trial as trial
bpy.ops.object.select_all(action='DESELECT')
cube.select_set(True)
ctx.view_layer.objects.active=cube
base=cube.data
r=trial.bevel(ctx,cube,[0],.1,3)
assert r['passed'] and r['triangles']>12,r
beveled=cube.data
trial.swap(cube)
assert cube.data==base
trial.swap(cube)
assert cube.data==beveled
trial.swap(cube)
grid.select_set(True)
r=trial.bevel(ctx,cube,[0],.1,3,False)
assert not r['passed'] and cube.data==base and cube[trial.STASH]==beveled
grid.select_set(False)
other=cube.copy()
other.data=cube.data.copy()
ctx.collection.objects.link(other)
assert 'coincident' in {i['code'] for i in check([cube,other])['issues']}
other.location=(.5,.6,.7)
r=check([cube,other])
assert r['passed'] and 'part_crossing' in {i['code'] for i in r['issues']},r
other.location=(2,0,0)
assert check([cube,other])['passed']
m=bpy.data.meshes.new('X')
m.from_pydata([(-1,-1,0),(1,-1,0),(0,1,0),(0,0,-1),(0,0,1),(0,2,0)],[],[(0,1,2),(3,4,5)])
x=bpy.data.objects.new('X',m)
ctx.collection.objects.link(x)
r=check([x],False)
assert r['meshes'][0]['islands']==2 and 'self_crossing' in {i['code'] for i in r['issues']},r
assert bpy.ops.mrelay.trial_bevel(width=.1,segments=2)=={'FINISHED'}
assert cube.data!=base
assert bpy.ops.mrelay.swap_mesh()=={'FINISHED'} and cube.data==base
print('TRIAL PASS')

with tempfile.TemporaryDirectory() as folder:
    target=str(Path(folder)/'snapshot.blend')
    name=cube.name
    bpy.ops.wm.save_as_mainfile(filepath=target)
    bpy.ops.wm.open_mainfile(filepath=target)
    restored=bpy.data.objects[name]
    assert len(restored.data.polygons)==6
    trial.swap(restored)
    assert len(restored.data.polygons)>6
    trial.swap(restored)
    assert len(restored.data.polygons)==6
    print('REOPEN PASS')

MRelay.unregister()
print('GATE PASS')
