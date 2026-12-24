import bpy,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import modeling_plan as mp
assert bpy.app.background
ctx=bpy.context
box=ctx.object
bpy.ops.object.empty_add(location=(5,3,1))
root=ctx.object
box.parent=root
root.rotation_euler.z=.8
mp.step(ctx,'group_members',target=root.name,action='adopt')
m=box.modifiers.new('M','MIRROR')
m.use_axis=(False,True,True)
m.use_clip=True
m.merge_threshold=.04
bpy.ops.object.empty_add(location=(3,1,-5))
old=ctx.object
old.scale=(2,1,3)
old.rotation_euler.x=.55
bpy.ops.mesh.primitive_cube_add(location=(2,5,1))
o=ctx.object
o.parent=old
o.matrix_parent_inverse.translation=(1,3,2)
ctx.view_layer.update()
before=o.matrix_world.copy()
mp.step(ctx,'group_members',target=root.name,action='attach',names=[o.name],mirror_from=box.name,reparent=True)
assert o.parent==root
assert all((a-b).length<1e-5 for a,b in zip(o.matrix_world,before))
mod=o.modifiers[-1]
assert tuple(mod.use_axis)==(False,True,True) and mod.use_clip and mod.merge_threshold==m.merge_threshold
assert mod.mirror_object==root
