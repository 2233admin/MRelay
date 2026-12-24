import bpy,sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import curve_modal as modal
from MRelay.automation.curve_ops import curve_edit,curve_swap,curve_start
from MRelay.automation.modeling_plan import step
from MRelay.automation.curve_helpers import curve_flick
ctx=bpy.context
modal.register()
def new(points):
    obj=bpy.data.objects[curve_start(ctx,points=points)['operation']['object']]
    ctx.view_layer.objects.active=obj
    obj.select_set(True)
    return obj
def run(obj,action,**kw):
    r=step(ctx,'curve_batch',target=obj.name,action=action,**kw)
    assert r['passed']
    return r['operation']['counts']
def pts(o,i=0):return o.data.splines[i].points
a=new([(0,0,0),(1,0,0),(4,0,0)])
curve_edit(ctx,a.name,'add',positions=[(5,0,1),(6,0,1),(7,0,1)])
pts(a)[2].radius=5
pts(a)[2].tilt=2
pts(a)[1].weight_softbody=.4
pts(a,1)[1].hide=True
run(a,'interpolate',selection={0:[0,1,2]})
assert abs(pts(a)[1].radius-2)<.001 and abs(pts(a)[1].tilt-.5)<.001
assert abs(pts(a)[1].weight_softbody-.4)<.001 and pts(a,1)[1].hide
run(a,'align',selection={'0':[1,2],'1':[2]},method='max',axis='Z')
assert pts(a)[2].co.z==1 and pts(a)[0].co.z==0
pts(a,1)[1].hide=False
assert run(a,'merge',selection={'0':[1,2],'1':[0,1]},method='last')==[3]
assert pts(a)[1].co.x==6
curve_swap(ctx,a.name)
assert run(a,'merge',selection={0:[1,2],1:[0,1]},method='center')==[3]
assert abs(pts(a)[1].co.x-4)<1e-5
print('BATCH ATTRIBUTES PASS')
b=new([(-1,0,0),(1,0,0),(2,1,0)])
assert run(b,'symmetrize',selection={0:[0]},sign=1)==[5]
assert [p.co.x for p in pts(b)]==[2,1,0,-1,-2]
run(b,'convert',selection={0:[1]},kind='NURBS')
assert b.data.splines[0].order_u==2
run(b,'convert',selection={0:[1]},kind='POLY')
run(b,'slide',selection={0:[1,2]},factor=.5)
assert pts(b)[1].co.x==.5 and pts(b)[2].co.x==-.5
c=new([(-2,-1,0),(2,-1,0),(2,1,0),(-2,1,0)])
curve_edit(ctx,c.name,'style',cyclic=True)
ctx.scene.cursor.location.x=.5
assert run(c,'symmetrize',space='cursor',selection={0:[1]})==[6]
assert c.data.splines[0].use_cyclic_u
assert min(p.co.x for p in pts(c))==-1
assert curve_flick((17.,-1.),[(0,0),(1,0),(0,1)],12)==(1,1)
print('SYMMETRY PASS')
d=new([(0,0,0),(1,0,0),(1,0,0),(2,0,0),(1,0,0)])
curve_edit(ctx,d.name,'add',positions=[(2,0,0)])
assert run(d,'cleanup')==[3]
assert pts(d)[1].co.x==2
for v in pts(d):v.select=True
assert bpy.ops.mrelay.curve_align(method='min',axis='X')=={'FINISHED'}
assert all(v.co.x==0 for v in pts(d))
modal.unregister()
print('CURVE MORE PASS')
from types import SimpleNamespace
modal.register()
s=new([(0,0,0),(1,0,0),(2,0,0),(3,0,0)])
for p in pts(s):p.select=True
base=s.data
drag=modal.Drag(ctx,s,0,slide=True)
def event(key,x=0):
    return drag.event(SimpleNamespace(type=key,value='PRESS',mouse_x=x,shift=False))
event('MOUSEMOVE',100)
assert [v.co.x for v in pts(s)]==[0,1.5,2.5,3]
event('MOUSEMOVE',-100)
assert [v.co.x for v in pts(s)]==[0,.5,1.5,3]
event('ESC')
assert s.data==base
modal.unregister()
print('SLIDE PASS')
