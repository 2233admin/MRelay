import bpy,bmesh,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import modeling_plan as mp
assert bpy.app.background
ctx=bpy.context
o=ctx.object
bm=bmesh.new()
bm.from_mesh(o.data)
face=max(bm.faces,key=lambda f:f.calc_center_median().z)
v=list(face.verts)
bmesh.ops.delete(bm,geom=[face],context='FACES_ONLY')
_,extra=bmesh.utils.edge_split(bm.edges.get((v[0],v[1])),v[0],.5)
bm.verts.index_update()
ids=[p.index for p in v]
mid=extra.index
bm.to_mesh(o.data)
bm.free()
a,b,c,d=ids
before=o.data
try:mp.step(ctx,'stitch_patch',target=o.name,bottom=[a,b],top=[d,c],left=[a,d],right=[b,c])
except ValueError:pass
else:raise AssertionError
assert o.data==before
r=mp.step(ctx,'stitch_patch',target=o.name,bottom=[a,mid,b],top=[d,c],left=[a,d],right=[b,c],subdivisions=3,offset=.1)
assert r['passed'] and r['operation']['quads']==12,r
bm=bmesh.new()
bm.from_mesh(o.data)
assert all(e.is_contiguous for e in bm.edges)
assert bm.calc_volume()>8
bm.free()
print('ROWS 47')
