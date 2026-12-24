from pathlib import Path
import sys,bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import modeling_plan as mp
ctx=bpy.context
def run(tool,**kw):
    r=mp.step(ctx,tool,**kw)
    assert r['passed'],r
    return r['operation']
a=ctx.object
a.data.normals_split_custom_set([(1,0,0)]*len(a.data.loops))
o=run('real_mirror',target=a.name,uv_offset=(1,2))
m=bpy.data.objects[o['object']].data
assert min(u.uv.x for u in m.uv_layers.active.data)>=1
assert all(n.vector.x<-.99 for n in m.corner_normals)
bpy.ops.mesh.primitive_cube_add(location=(3,0,0))
s=ctx.object
s.data.vertices[0].co.y=-1.5
run('mirror_half',target=s.name,uv_offset=(2,0),direction='NEGATIVE_X')
assert min(v.co.y for v in s.data.vertices if v.co.x>0)<-1.4
for f in s.data.polygons:
    assert all((s.data.uv_layers.active.data[i].uv.x>=2)==(f.center.x>0) for i in f.loop_indices)
bpy.ops.mesh.primitive_cube_add(location=(.85,0,0),size=1)
b=ctx.object
run('live_boolean',target=a.name,source=b.name,solver='EXACT',use_self=True,hole_tolerant=True)
for inst in (True,False):
    r=run('boolean_stack',target=a.name,instance=inst)
    copy=bpy.data.objects[r['object']]
    assert (copy.data==a.data)==inst
    assert copy.modifiers[0].object!=b
    assert (copy.modifiers[0].object.data==b.data)==inst
r=run('boolean_stack',target=a.name,action='apply')
assert set(r['snapshots'])=={'Original','Cutter 1'}
run('stash',target=r['object'],action='restore',name='Cutter 1')
c=bpy.data.objects[r['object']]
assert abs(min(v.co.x for v in c.data.vertices)-.35)<1e-5
assert len(a.modifiers)==1
print('STACK PASS')
