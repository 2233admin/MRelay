import bpy,sys,bmesh
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import extra_mesh_modal as modal, mesh_trial
ctx=bpy.context
cube=ctx.object
src=cube.data
bpy.ops.mesh.primitive_plane_add(size=1,location=(0,0,1))
plane=ctx.object
cube.select_set(True)
ctx.view_layer.objects.active=cube
def ev(k,x=0,shift=False):
    return SimpleNamespace(type=k,value='PRESS',mouse_x=x,shift=shift)
def volume():
    ctx.view_layer.update()
    m=bmesh.new()
    m.from_mesh(cube.evaluated_get(ctx.evaluated_depsgraph_get()).data)
    v=m.calc_volume()
    m.free()
    return v
def clean():
    assert not modal._sessions and not cube.modifiers and not any(o.name.startswith('MR_FaceCutter') for o in bpy.data.objects)
    assert not any(m.name.startswith('MR_FaceCutter') for m in bpy.data.meshes)
modal.register()
assert bpy.ops.mrelay.punch_drag.get_rna_type()
s=modal.PunchSession(ctx,100,.2)
assert abs(volume()-7.8)<1e-4
s.handle(ctx,ev('MOUSEMOVE',120))
assert abs(volume()-8+s.depth)<1e-4
d=s.depth
s.handle(ctx,ev('MOUSEMOVE',130,True))
assert abs(s.depth-d-s.step)<1e-5
s.handle(ctx,ev('WHEELUPMOUSE'))
assert s.depth>d+s.step
assert s.handle(ctx,ev('ESC'))=={'CANCELLED'}
assert cube.data==src
clean()
s=modal.PunchSession(ctx,100,.2)
s.handle(ctx,ev('T'))
assert abs(volume()-6)<1e-4
assert s.handle(ctx,ev('LEFTMOUSE'))=={'FINISHED'}
assert abs(volume()-6)<1e-4
clean()
mesh_trial.swap(cube)
assert cube.data==src
plane.select_set(False)
for p in cube.data.polygons:
    p.select=p.normal.z>.9
s=modal.PunchSession(ctx,100,.5)
assert s.handle(ctx,ev('RET'))=={'FINISHED'}
assert abs(volume()-6)<1e-4
mesh_trial.swap(cube)
s=modal.PunchSession(ctx,100,.5)
modal.unregister()
clean()
assert not s.active and abs(volume()-8)<1e-4
print('PUNCH MODAL PASS')
