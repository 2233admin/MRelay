import sys,bpy,bmesh,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
MRelay.register()
from MRelay.automation import modeling_plan as plan
from MRelay.automation.kernels.fillet import fillet
from MRelay.automation.kernels.stroke import stroke
ctx=bpy.context
cube=ctx.object
def run(tool,**kw):
    r=plan.step(ctx,tool,**kw)
    assert r['passed'],r
    print(tool,r.get('triangles',r.get('samples','ok')))
    if 'object' in r['operation']:
        return bpy.data.objects[r['operation']['object']]
def volume(obj):
    bm=bmesh.new()
    bm.from_mesh(obj.data)
    try:return bm.calc_volume()
    finally:bm.free()
bolt=run('thread')
assert volume(bolt)>0
assert abs(bolt.data.vertices[0].co.length-bolt.data.vertices[16].co.length)>.07
assert bolt.data.vertices[4*32].co.x>bolt.data.vertices[0].co.x
grid=run('patch',bottom=[(0,0,0),(.5,0,1),(1,0,0)],top=[(0,1,0),(.5,1,1),(1,1,0)],left=[(0,0,0),(0,.5,0),(0,1,0)],right=[(1,0,0),(1,.5,0),(1,1,0)])
assert grid.data.vertices[4].co.z==1
for angle in [math.pi/3,math.pi/2,2*math.pi/3]:
    arc=fillet((2,0,0),(0,0,0),(2*math.cos(angle),2*math.sin(angle),0),.3,12)
    assert all(abs(math.dist(p,(.3/math.tan(angle/2),.3,0))-.3)<1e-7 for p in arc)
run('fillet',a=(1,0,0),b=(0,0,0),c=(0,1,0),radius=.2)
run('relax',points=[(0,0,0),(1,1,0),(2,0,0)])
line=run('ink',points=[(0,0,0),(1,1,1)])
assert line.data.splines[0].points[-1].radius==1
label=run('decal',target=cube.name,center=(0,0,1),width=.8,height=.5,depth=.1)
assert abs(sum(p.area for p in label.data.polygons)-.4)<1e-5
assert all(0<=x<=1 for p in label.data.uv_layers.active.data for x in p.uv)
run('punch',target=cube.name,loop=[(-.3,-.3,1),(.3,-.3,1),(.3,.3,1),(-.3,.3,1)],depth=.5)
assert abs(volume(cube)-7.82)<1e-4
assert not bpy.data.objects.get('Prism')
run('arrange',names=[cube.name,bolt.name])
assert abs(cube.location.z-1)<1e-5
assert len(plan.catalog())>=30
def step(tool,**kw):
    r=plan.step(ctx,tool,**kw)
    assert r['passed']
    return r['operation']
names=[cube.name,bolt.name]
step('collection',names=names,label='Scene tools')
step('align',names=names,axis='X',edge='CENTER')
assert abs(cube.location.x-bolt.location.x)<1e-5
pos=bolt.matrix_world.copy()
root=step('group',names=names)['root']
assert bolt.parent.name==root
step('ungroup',target=root)
assert bolt.parent is None and (bolt.matrix_world.translation-pos.translation).length<1e-5
step('shade',target=bolt.name)
assert bolt.data.polygons[0].use_smooth
for mode in ('flat','average','reset'):
    step('corner_normals',target=bolt.name,faces=[0,1],mode=mode)
assert step('measure',target=bolt.name,vertices=[0,1])['length']>0
assert step('measure',target=bolt.name,vertices=[0,1,2])['radians']>0
print('SCENE PASS')
run('helix',turns=2.2)
tube=run('pipe',points=[(0,0,0),(1,0,0),(1,1,0)])
assert volume(tube)>0
cap=run('capsule',start=(0,0,0),end=(1,2,3))
assert volume(cap)>0
ribbon=run('ribbon',points=[(0,0,0),(1,0,0),(1,1,0)])
assert all(f.normal.z>.99 for f in ribbon.data.polygons)
bpy.ops.mesh.primitive_cube_add()
box=ctx.object
box.data.vertices[1].co.z+=.1
idx=[v.index for v in box.data.vertices if v.co.z>0]
for mode in ('plane','circle'):
    run('fit',target=box.name,vertices=idx,mode=mode)
assert all(math.isfinite(v.co.z) for v in box.data.vertices)
MRelay.unregister()
print('SUITE PASS')
