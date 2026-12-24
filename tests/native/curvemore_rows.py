import sys,bpy
from pathlib import Path
from mathutils import Vector
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import modeling_plan as mp
from MRelay.automation.curve_modal import Drag
ctx=bpy.context
assert bpy.app.background
d=bpy.data.curves.new('N','CURVE')
d.dimensions='3D'
o=bpy.data.objects.new('n',d)
ctx.collection.objects.link(o)
def run(tool,**kw):
    return mp.step(ctx,tool,target=o.name,**kw)['operation']
for order,n in [(3,5),(4,7),(4,6),(3,6)]:
 for endpoint in [False,True]:
  for cyc in [False,True]:
   if cyc and n%(order-1):continue
   d.splines.clear()
   s=d.splines.new('NURBS')
   s.points.add(n-1)
   for j,p in enumerate(s.points):p.co=(j,j%2,0,1+j*.25)
   s.order_u=order;s.use_bezier_u=True;s.use_endpoint_u=endpoint;s.use_cyclic_u=cyc;s.resolution_u=8
   ctx.view_layer.update()
   mesh=o.evaluated_get(ctx.evaluated_depsgraph_get()).to_mesh()
   samples=run('curve_evaluate',segments=len(mesh.vertices)-int(not cyc),spacing='parameter')['samples']
   error=max((v.co-Vector(x[:3])).length for v,x in zip(mesh.vertices,samples))
   assert error<1e-4,(order,n,endpoint,cyc,error)
   o.evaluated_get(ctx.evaluated_depsgraph_get()).to_mesh_clear()
d.splines.clear()
s=d.splines.new('BEZIER')
s.bezier_points.add(2)
for j,p in enumerate(s.bezier_points):
    p.handle_left_type=p.handle_right_type='FREE'
    p.co=[(-2,0,0),(0,0,0),(0,2,0)][j]
    p.handle_left=[(-3,0,0),(-1,0,0),(.4,1,0)][j]
    p.handle_right=[(-1,.5,0),(0,1,0),(0,3,0)][j]
    p.select_control_point=j==1
ctx.view_layer.update()
drag=Drag(ctx,o,0)
assert len(o.data.splines[0].bezier_points)==4
drag.cancel()
assert o.data==d
drag=Drag(ctx,o,0,slide=True)
drag.event(SimpleNamespace(type='MOUSEMOVE',mouse_x=100,value='NOTHING',shift=False))
assert o.data.splines[0].bezier_points[1].co.x>.1
drag.cancel()
def controls():
    return [(v.copy()) for p in o.data.splines[0].bezier_points for v in (p.co,p.handle_left,p.handle_right)]
original=controls()
run('curve_batch',action='round',selection={0:[1]},radius=.25)
points=o.data.splines[0].bezier_points
assert len(points)==4
for p in points[1:3]:
    assert (p.co-p.handle_left).normalized().dot((p.handle_right-p.co).normalized())>.99999
first=controls()
run('curve_batch',action='reshape',selection={0:[1,2]},radius=.1)
assert (first[3]-controls()[3]).length>.01
run('curve_batch',action='restore',selection={0:[1,2]})
assert len(controls())==9 and all((p-q).length<1e-5 for p,q in zip(controls(),original))
print('ROWS 262')
run('curve_batch',action='slide_arc',selection={0:[1]},factor=-.5)
assert o.data.splines[0].bezier_points[1].co.y>.1
print('ROWS 261 267 269')
