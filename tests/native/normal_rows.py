# SPDX-License-Identifier: GPL-3.0-only
import bpy,bmesh,sys
from types import SimpleNamespace
from mathutils import Matrix,Vector
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
MRelay.register()
from MRelay.automation import modeling_plan as mp,extra_mesh_normal as mn
ctx=bpy.context
def run(tool,**kw):
    r=mp.step(ctx,tool,**kw)
    assert r['passed'],str(r)[:300]
    return r['operation']
cube=ctx.object
ref=cube.copy()
ref.data=cube.data.copy()
ctx.collection.objects.link(ref)
for f in cube.data.polygons:f.use_smooth=True
run('normal_regions',target=cube.name,source=ref.name,mode='transfer',sharps='angle',angle=45)
assert sum(e.use_edge_sharp for e in cube.data.edges)==12
for f in cube.data.polygons:
    for j in f.loop_indices:assert f.normal.dot(cube.data.corner_normals[j].vector)>.999
run('normal_regions',target=cube.name,mode='clear',sharps='clear')
assert not cube.data.has_custom_normals and not any(e.use_edge_sharp for e in cube.data.edges)
run('normal_regions',target=cube.name,mode='flat',faces=[0],sharps='boundary')
assert sum(e.use_edge_sharp for e in cube.data.edges)==4
n=cube.data.polygons[0].normal
assert all(cube.data.corner_normals[j].vector.dot(n)>.999 for j in cube.data.polygons[0].loop_indices)
ref.location.x=10
old=cube.data
try:run('normal_regions',target=cube.name,source=ref.name,mode='transfer',limit=.02)
except ValueError:pass
else:raise AssertionError('Out of range transfer')
assert cube.data==old
ref.location.x=0
f=cube.data.polygons[0]
eid=cube.data.loops[f.loop_start].edge_index
run('normal_regions',target=cube.name,mode='straight',faces=[0],edge=eid)
e=cube.data.edges[eid]
d=(cube.data.vertices[e.vertices[0]].co-cube.data.vertices[e.vertices[1]].co).normalized()
for j in cube.data.polygons[0].loop_indices:assert abs(cube.data.corner_normals[j].vector.dot(d))<.001
print('NORMAL PASS')
def event(key,x=0,y=0):return SimpleNamespace(type=key,value='PRESS',mouse_x=x,mouse_y=y)
s=mn.WedgeSession(ctx,cube,eid,0,0,0,.25,.3,.02)
center=s.tool.matrix_world.translation.copy()
s.handle(event('F'))
assert abs((s.tool.matrix_world.translation-center).length-.25)<1e-5
s.handle(event('R'))
s.handle(event('MOUSEMOVE',30,15))
assert abs(s.slide-.2)<1e-6 and abs(s.depth-.1)<1e-6
count=len(bpy.data.objects)
assert s.handle(event('ESC'))=={'CANCELLED'} and len(bpy.data.objects)==count-1
s=mn.WedgeSession(ctx,cube,eid,0,0,0,.25,.3,.02)
assert s.handle(event('RET'))=={'FINISHED'} and not s.tool.show_in_front
print('WEDGE PASS')
bm=bmesh.new()
bmesh.ops.create_cube(bm,size=2)
bmesh.ops.create_cube(bm,size=2,matrix=Matrix.Translation((1,.5,.25)))
bm.to_mesh(ref.data)
bm.free()
ref.data.update()
run('cleanup_crossings',target=ref.name,resolve_self=True)
bm=bmesh.new()
bm.from_mesh(ref.data)
assert abs(bm.calc_volume()-13.375)<.0001,bm.calc_volume()
bm.free()
bm=bmesh.new()
bmesh.ops.create_cube(bm,size=2)
bmesh.ops.triangulate(bm,faces=list(bm.faces))
next(e for e in bm.edges if e.calc_length()>2.5).seam=True
bm.to_mesh(cube.data)
bm.free()
cube.data.update()
run('cleanup_crossings',target=cube.name,mark_seams=True)
assert len(cube.data.polygons)==7 and any(e.use_seam and e.use_edge_sharp for e in cube.data.edges)
run('cleanup_crossings',target=cube.name,protect_seams=False,protect_sharp=False)
assert len(cube.data.polygons)==6
MRelay.unregister()
print('NORMAL ROWS PASS')
