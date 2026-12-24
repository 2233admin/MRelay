import sys,bpy,bmesh
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
MRelay.register()
from MRelay.automation import mesh_trial,modeling_plan as mp,extra_mesh_modal as modal
ctx=bpy.context
cube=ctx.object
base=cube.data
bpy.ops.mesh.primitive_plane_add(size=1,location=(0,0,1))
src=ctx.object
cube.select_set(True)
ctx.view_layer.objects.active=cube
def run(**options):
    r=mp.step(ctx,'punch_sweep',target=cube.name,source=src.name,**options)
    assert r['passed'],r
    return r['operation']
def volume(amount):
    bm=bmesh.new()
    bm.from_mesh(cube.data)
    assert abs(bm.calc_volume()-amount)<1e-4,bm.calc_volume()
    bm.free()
    mesh_trial.swap(cube)
    assert cube.data==base
op=run(vertices=[0],depth=.5,overshoot=.1)
assert op['removed_edges']>0
cleaned=len(cube.data.edges)
volume(7.4)
op=run(edges=[1],depth=.6,cleanup=False)
assert op['removed_edges']==0 and len(cube.data.edges)>cleaned
volume(7.4)
run(faces=[0],mode='vector',direction=(.2,0,-1),depth=.25)
volume(8-.25/1.04**.5)
for mode,angles in [('X',(0,1.5707963,0)),('Y',(1.5707963,0,0)),('Z',(0,0,0))]:
    ctx.scene.cursor.rotation_euler=angles
    run(faces=[0],mode=mode,allow_self=True)
    volume(6)
run(faces=[0],mode='vertex',depth=.2)
volume(7.8)
op=run(faces=[0],depth=.25,preview=True)
assert mp.step(ctx,'finish_preview',source=op['object'],action='confirm')['passed']
volume(7.75)
def ev(key):
    return SimpleNamespace(type=key,value='PRESS',shift=False,mouse_x=20)
s=modal.PunchSession(ctx,0,.3)
for k in ('V','Z','C','S','ZERO','PERIOD','FOUR','THREE','BACK_SPACE','MOUSEMOVE'):
    assert s.handle(ctx,ev(k))=={'RUNNING_MODAL'}
assert abs(s.depth-.4)<1e-6 and not s.cleanup and s.allow_self
assert s.handle(ctx,ev('RET'))=={'FINISHED'}
volume(7.6)
bm=bmesh.new()
bm.from_mesh(src.data)
bmesh.ops.triangulate(bm,faces=list(bm.faces))
bm.to_mesh(src.data)
bm.free()
src.data.update()
run(faces=[0,1],depth=.375)
volume(7.625)
src.select_set(False)
top_id=max(cube.data.polygons,key=lambda f:f.normal.z).index
edge=next(e.index for e in cube.data.edges if cube.data.vertices[e.vertices[0]].co.z!=cube.data.vertices[e.vertices[1]].co.z)
for f in cube.data.polygons:f.select=f.index==top_id
s=modal.PunchSession(ctx,0,.3,edge=edge)
s.handle(ctx,ev('E'))
assert s.mode=='edge'
s.handle(ctx,ev('V'))
assert s.mode=='vertex'
s.handle(ctx,ev('T'))
assert s.status and not s.mod.show_viewport
assert s.handle(ctx,ev('RET'))=={'RUNNING_MODAL'}
s.handle(ctx,ev('ESC'))
assert not cube.modifiers and cube.data==base
for opts in [dict(vertices=[0]),dict(faces=[top_id],mode='vertex',depth=4),dict(faces=[top_id],mode='X')]:
    try:mp.step(ctx,'punch_sweep',target=cube.name,**opts)
    except ValueError:pass
    else:raise AssertionError(opts)
    assert cube.data==base
op=mp.step(ctx,'punch_sweep',target=cube.name,faces=[top_id],mode='vertex',depth=.125)
assert op['passed'] and op['operation']['removed_volume']>0
mesh_trial.swap(cube)
assert not any(o.name.startswith('MR_Sweep') or o.name.startswith('MR_CutTransaction') for o in bpy.data.objects)
MRelay.unregister()
print('PUNCH DELTA PASS')
