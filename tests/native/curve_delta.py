import bpy,sys
from types import SimpleNamespace
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation.curve_ops import curve_start,curve_swap,curve_edit,curve_bezier
from MRelay.automation import curve_modal as modal
from MRelay.automation.curve_math import curve_groups
ctx=bpy.context
modal.register()
assert curve_groups(8,[7,0,1,6,4],True)==[[6,7,0,1],[4]]
def start(points):
    return bpy.data.objects[curve_start(ctx,points=points)['operation']['object']]
a=start([(0,0,0),(1,0,0),(1,1,0),(2,1,0),(2,0,0)])
curve_edit(ctx,a.name,'add',positions=[(0,0,1),(0,1,1),(1,1,1)])
for s in a.data.splines:
    for i,p in enumerate(s.points):
        p.select=i in (1,3)
base=a.data
d=modal.Drag(ctx,a,0)
def event(key,x=0,ctrl=False):
    return d.event(SimpleNamespace(type=key,mouse_x=x,shift=False,ctrl=ctrl,value='PRESS'))
assert [len(s.points) for s in a.data.splines]==[21,11]
event('B')
event('MOUSEMOVE',30,True)
assert d.tension>.55
event('B')
event('LEFTMOUSE')
before=a.data
d=modal.Drag(ctx,a,0)
event('X')
assert [len(s.points) for s in a.data.splines]==[5,3]
event('R')
event('WHEELDOWNMOUSE')
assert [len(s.points) for s in a.data.splines]==[19,10]
event('ESC')
assert a.data==before
curve_swap(ctx,a.name)
assert a.data==base
print('MULTI ISLANDS PASS')
b=start([(0,0,0),(1,0,0),(1,1,0),(0,1,0)])
curve_edit(ctx,b.name,'style',cyclic=True)
curve_edit(ctx,b.name,'islands',islands={0:[0]},segments=4)
curve_edit(ctx,b.name,'shuffle',indices=[2])
r=curve_edit(ctx,b.name,'islands',islands={0:[6,7,0,1,2]},profile='restore')
assert r['operation']['counts']==[4]
print('CYCLIC PASS')
c=start([(0,0,0),(10,0,0)])
h=modal.pick_segment(c,(50,0),lambda p:(10*p.x,10*p.y,1+p.x/10))
assert abs(h[2]-1/3)<.0001
modal.apply_pick(ctx,c,h)
assert abs(c.data.splines[0].points[1].co.x-10/3)<1e-5
curve_swap(ctx,c.name)
curve_bezier(ctx,c.name,'convert')
ctx.view_layer.update()
h=modal.pick_segment(c,(22,1),lambda p:(10*p.x,10*p.y,1))
modal.apply_pick(ctx,c,h)
assert abs(c.data.splines[0].bezier_points[1].co.x-2.2)<.01
print('KNIFE PASS')
modal.unregister()
