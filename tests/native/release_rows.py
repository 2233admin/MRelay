from pathlib import Path
import bpy,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
from MRelay.automation import modeling_plan as mp
assert bpy.app.background
MRelay.register()
ctx=bpy.context
def run(tool,**kw):
    r=mp.step(ctx,tool,**kw)
    assert r['passed'],r
    return r['operation']
a=ctx.object
run('mirror_axes',target=a.name,axes='XY',bisect='XY')
assert run('mirror_remove',target=a.name,axes='X')['remaining']=='Y'
run('modifier',target=a.name,action='unmirror')
assert not a.modifiers
print('ROWS 235')
bpy.ops.mesh.primitive_cube_add(location=(4,1,2))
b=ctx.object
p=run('group',names=[a.name,b.name])['root']
g=run('group',names=[p],label='Outer')['root']
run('export_axes',names=[g])
run('export_axes',action='restore')
assert len(a.data.polygons)==6
run('group_handles',target=g,lock_axes='Z')
try:run('group_transform',target=g,axis='Z',amount=2)
except ValueError:pass
else:raise AssertionError
before=b.matrix_world.copy()
run('release_groups',names=[g],recursive=True,remove_empty=True)
assert not b.parent and p not in bpy.data.objects and g not in bpy.data.objects
assert (before.translation-b.matrix_world.translation).length<1e-5
print('ROWS 155 173 197 234')
MRelay.unregister()
