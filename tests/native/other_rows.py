from pathlib import Path
import bpy,sys,tempfile,math
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import modeling_plan as mp
assert bpy.app.background
ctx=bpy.context
def run(tool,**kw):
    r=mp.step(ctx,tool,**kw)
    assert r['passed'],r
    return r['operation']
a=ctx.object
run('stash',target=a.name,name='A',action='save')
run('stash',target=a.name,name='B',action='save')
for c in list(a.users_collection):c.objects.unlink(a)
assert len(run('snapshot_browser',orphans=True)['entries'])==2
b=bpy.data.objects[run('snapshot_browser',orphans=True,target=a.name,name='A',action='recover')['object']]
assert len(b.data.polygons)==6
print('ROWS 71 72')
ctx.collection.objects.link(a)
b.location.x=4
root=run('group',names=[a.name,b.name])['root']
run('detach_group',names=[a.name])
assert a.parent is None and (b.matrix_world.translation-Vector((4,0,0))).length<1e-5
assert abs(b.parent.location.x-4)<1e-5
print('ROWS 164')
bpy.ops.mesh.primitive_cube_add()
o=ctx.object
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.mesh.subdivide(number_cuts=1)
bpy.ops.object.mode_set(mode='OBJECT')
ids=sorted([v.index for v in o.data.vertices if v.co.x==1 and v.co.y==1],key=lambda j:o.data.vertices[j].co.z)
o.data.vertices[ids[1]].co.x+=.1
run('edge_space',target=o.name,vertices=ids,straight=True)
assert abs(o.data.vertices[ids[1]].co.x-1)<1e-6
print('ROWS 207')
ctx.scene.render.engine='CYCLES'
ctx.scene.cycles.samples=1
ctx.scene.render.resolution_x=ctx.scene.render.resolution_y=32
ctx.scene.render.resolution_percentage=100
old=ctx.scene.render.filepath
with tempfile.TemporaryDirectory() as tmp:
    image=Path(tmp)/'x.png'
    run('render_copy',path=str(image))
    assert image.read_bytes()[:8]==b'\x89PNG\r\n\x1a\n' and ctx.scene.render.filepath==old
print('ROWS 167')
print('OTHER PASS')
