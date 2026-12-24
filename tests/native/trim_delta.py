from pathlib import Path
import sys,bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation.trim_ops import trim_sheet,trim_uv,panel_mesh
ctx=bpy.context
cube=ctx.object
trim_sheet(ctx,'Factory','set',{'A':[0,.1,.25,.5],'B':[.5,.5,.9,.8]})
trim_sheet(ctx,'Factory','update',{'C':[.5,0,1,.25]})
assert len(trim_sheet(ctx,'Factory')['operation']['rectangles'])==3
def coords(o):return [tuple(v.uv) for v in o.data.uv_layers.active.data]
def fit(o,act,**kw):
    result=trim_uv(ctx,o.name,act,**kw)
    assert result['passed'],result
saved=coords(cube)
fit(cube,'fit',sheet='Factory',trim='A',faces=[0],turns=1,padding=.01)
assert all(.009<u<.241 and .109<v<.491 for u,v in coords(cube)[:4])
assert coords(cube)[4:]==saved[4:]
fit(cube,'adjust',trim='B',turns=3,scale=.5,offset=(.1,0))
assert min(u for u,v in coords(cube)[:4])>.5
prior=cube.data
try:fit(cube,'adjust',padding=.3)
except ValueError:pass
else:raise AssertionError()
assert cube.data==prior
fit(cube,'restore')
assert coords(cube)==saved
print('TRIM FIT PASS')
m=bpy.data.meshes.new('Strip')
m.from_pydata([(i,j,0) for i in range(5) for j in range(2)],[],[(i,i+2,i+3,i+1) for i in range(0,8,2)])
o=bpy.data.objects.new('Strip',m)
ctx.collection.objects.link(o)
ctx.view_layer.update()
fit(o,'strip',sheet='Factory',trim='A',faces=[0,1,2,3],repeat=2)
assert coords(o)[:8]==coords(o)[8:]
fit(o,'adjust',repeat=4,turns=1)
assert coords(o)[:4]==coords(o)[4:8]
fit(o,'remove')
assert not o.data.uv_layers
print('TRIM REPEAT PASS')
ids=[e.index for e in o.data.edges if all(i%2==0 for i in e.vertices)]
r=panel_mesh(ctx,o.name,edges=ids)
assert r['passed'],r
out=bpy.data.objects[r['operation']['object']]
assert len(out.data.polygons)==4 and out.data.uv_layers.active
print('EDGES PASS')
bpy.ops.object.grease_pencil_add(type='EMPTY')
gp=ctx.object
layer=gp.data.layers.new('draw',set_active=True)
drawing=layer.frames.new(ctx.scene.frame_current).drawing
drawing.add_strokes([3])
for v,p in zip(drawing.strokes[0].points,[(0,0,0),(1,0,0),(1,1,0)]):v.position=p
r=panel_mesh(ctx,gp.name)
assert r['passed'],r
assert len(bpy.data.objects[r['operation']['object']].data.polygons)==2
print('GREASE PENCIL PASS')

bpy.ops.mesh.primitive_cylinder_add(vertices=12)
cyl=ctx.object
before=coords(cyl)
faces=[f.index for f in cyl.data.polygons if len(f.vertices)==4]
fit(cyl,'strip',sheet='Factory',trim='C',faces=faces,repeat=3)
assert all(-1e-6<=v<=.25001 and .49999<=u<=1.00001 for i in faces for k in cyl.data.polygons[i].loop_indices for u,v in (coords(cyl)[k],))
fit(cyl,'restore')
assert coords(cyl)==before
rim=[e.index for e in cyl.data.edges if all(cyl.data.vertices[i].co.z>.9 for i in e.vertices)]
r=panel_mesh(ctx,cyl.name,edges=rim)
assert r['passed']
assert len(bpy.data.objects[r['operation']['object']].data.polygons)==12
print('CLOSED STRIP PASS')
