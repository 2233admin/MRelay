# SPDX-License-Identifier: GPL-3.0-only
import bpy,bmesh,sys,math
from mathutils import Vector
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
MRelay.register()
from MRelay.automation import modeling_plan as mp,extra_mesh as xm,hard_surface as hs
ctx=bpy.context
def run(tool,**kw):
    r=mp.step(ctx,tool,**kw)
    assert r['passed'],str(r)[:320]
    return r['operation']
def cube(loc=(0,0,0)):
    bpy.ops.mesh.primitive_cube_add(location=loc)
    return ctx.object
def vol(obj):
    bm=bmesh.new()
    bm.from_mesh(obj.data)
    v=bm.calc_volume(signed=True)
    bm.free()
    return v
assert bpy.app.background
def check_mesh(o):
    bm=bmesh.new()
    try:
        bm.from_mesh(o.data)
        assert all(e.is_contiguous for e in bm.edges)
        assert all(f.calc_area()>1e-7 for f in bm.faces)
    finally:bm.free()
o=cube()
L=[(-.8,-.8,1),(.8,-.8,1),(.8,0,1),(0,0,1),(0,.8,1),(-.8,.8,1)]
run('tapered_cut',target=o.name,loop=L,width=.1,bottom_width=.04,depth=.25)
check_mesh(o)
expected=8-.25*(6.4*.07-4*(.1**2+.1*.04+.04**2)/3)
assert abs(vol(o)-expected)<.00005,(vol(o),expected)
before=o.data
try:run('tapered_cut',target=o.name,loop=L,width=.1,bottom_width=.45,depth=.25)
except ValueError:pass
else:raise AssertionError('Oversized groove floor accepted')
assert o.data==before
from MRelay.automation import extra_mesh_math as geom
try:geom.offset([(0,0),(3,0),(3,3),(1,-1),(0,3)],0)
except ValueError:pass
else:raise AssertionError('Self crossing contour')
print('ROWS 43')
o=cube()
bm=bmesh.new()
bm.from_mesh(o.data)
bmesh.ops.triangulate(bm,faces=list(bm.faces))
bm.to_mesh(o.data)
bm.free()
o.data.update()
r=run('corner_batch',target=o.name,indices=list(range(12)),mode='quad',bias=.2)
check_mesh(o)
assert len(r['edges'])==36 and len(o.data.vertices)==38 and len(o.data.polygons)==36
assert all(len(p.vertices)==4 for p in o.data.polygons) and abs(vol(o)-8)<1e-5
assert all(o.data.edges[i].use_seam and o.data.edges[i].use_edge_sharp for i in r['edges'])
assert o.data.uv_layers.active
print('ROWS 46')
mesh=bpy.data.meshes.new('Fan')
verts=[(math.cos(i*math.tau/5),math.sin(i*math.tau/5),z) for z in [1,-1] for i in range(5)]
mesh.from_pydata(verts,[],[(0,1,2),(0,2,3),(0,3,4),(9,8,7,6,5)]+[(i,i+5,(i+1)%5+5,(i+1)%5) for i in range(5)])
o=bpy.data.objects.new('Fan',mesh)
ctx.collection.objects.link(o)
ctx.view_layer.update()
ids=[e.index for e in mesh.edges if set(e.vertices) in ({0,2},{0,3})]
assert len(ids)==2
v=vol(o)
r=run('corner_batch',target=o.name,indices=ids,mode='rotate')
assert len(r['edges'])==2 and abs(vol(o)-v)<1e-5
assert all(o.data.edges[i].use_edge_sharp and o.data.edges[i].use_seam for i in r['edges'])
check_mesh(o)
print('ROWS 64')
o=cube()
bm=bmesh.new()
bm.from_mesh(o.data)
face=max(bm.faces,key=lambda f:f.calc_center_median().z)
a,b,c,d=[v.index for v in face.verts]
bmesh.ops.delete(bm,geom=[face],context='FACES_ONLY')
layer=bm.loops.layers.uv.new('Continuous')
for f in bm.faces:
    for l in f.loops:l[layer].uv=(l.vert.co.x*.2+.5,l.vert.co.y*.2+.5)
bm.to_mesh(o.data)
bm.free()
r=run('stitch_patch',target=o.name,bottom=[a,b],top=[d,c],left=[a,d],right=[b,c],subdivisions=3)
assert 'Continuous' in r['uv_extended'] and r['uv_isolated']==1,r
tops=[f for f in o.data.polygons if f.normal.z>.99]
assert len(tops)==9
for f in tops:
    for i in f.loop_indices:
        xy=o.data.vertices[o.data.loops[i].vertex_index].co
        expected=Vector((xy.x*.2+.5,xy.y*.2+.5))
        assert (o.data.uv_layers['Continuous'].data[i].uv-expected).length<1e-5
print('ROWS 47')
MRelay.unregister()
