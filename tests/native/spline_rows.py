# SPDX-License-Identifier: GPL-3.0-only
import sys, math, bpy
from pathlib import Path
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation.curve_ops import curve_start,curve_batch,curve_bezier,curve_swap
ctx=bpy.context
target=curve_start(ctx,points=[(0,0,0),(1,0,0),(1,1,0),(2,1,0)])['operation']['object']
obj=bpy.data.objects[target]
def run(action,**params):
    assert curve_batch(ctx,target,action,**params)['passed']
def checkpoint(action,label=''):
    return curve_swap(ctx,target,action,label)['operation']['labels']
curve_bezier(ctx,target,'convert')
s=obj.data.splines[0]
s.bezier_points[1].weight_softbody=.28
s.bezier_points[1].radius=.75
s.bezier_points[1].tilt=.4
s2=obj.data.splines.new('POLY')
s2.points.add(2)
for j,p in enumerate(s2.points):
    p.co=(j,3,0,1)
    p.select=j==1
obj.data.splines.active=s2
obj.data['studio_note']='preserve'
obj.location=(2,3,1)
ctx.view_layer.update()
assert checkpoint('store','base')==['base']
run('round',radius=.2,selection={0:[1,2]})
s=obj.data.splines[0]
assert len(s.bezier_points)==6
a,b=s.bezier_points[1:3]
assert (a.co-Vector((.8,0,0))).length<1.e-5
assert (b.co-Vector((1,.2,0))).length<1.e-5
assert abs(a.weight_softbody-.28)<1.e-5 and abs(b.tilt-.4)<1.e-5
assert a.handle_right_type=='FREE' and b.handle_left_type=='FREE'
mid=(a.co+3*a.handle_right+3*b.handle_left+b.co)/8
assert abs((mid-Vector((.8,.2,0))).length-.2)<.0001,mid
assert obj.data.splines.active==obj.data.splines[1]
assert checkpoint('store','fillet')==['base','fillet']
run('reshape',radius=.12,selection={0:[1,2,3,4]})
assert abs(obj.data.splines[0].bezier_points[1].co.x-.88)<.0001
run('restore',selection={0:[1,2,3,4]})
assert len(obj.data.splines[0].bezier_points)==4
assert (obj.data.splines[0].bezier_points[1].co-Vector((1,0,0))).length<1.e-5
print('CUBIC CORNER PASS')
checkpoint('restore','fillet')
def handle():
    p=obj.data.splines[0].bezier_points[1]
    return p.handle_right-p.co
delta=handle()
run('align',selection={0:[1],1:[1]},axis='Z',space='world',value=4.)
assert (handle()-delta).length<1.e-6
assert abs(obj.data.splines[1].points[1].co.z-3)<.0001
run('slide',selection={0:[1],1:[1]},factor=.25)
assert (handle()-delta).length<1.e-6
assert abs(obj.data.splines[1].points[1].co.x-1.25)<.0001
run('style',selection={0:[1],1:[1]},radius=2,tilt=.25,method='multiply',twist='MINIMUM',twist_smooth=2.,extrusion=.2,thickness=.12)
p=obj.data.splines[0].bezier_points[1]
assert abs(p.radius-1.5)<.0001 and abs(p.tilt-.1)<.0001 and abs(p.weight_softbody-.28)<.0001
assert obj.data['studio_note']=='preserve' and obj.data.twist_smooth==2.
assert abs(obj.data.bevel_depth-.12)<1.e-6 and abs(obj.data.extrude-.2)<1.e-6
run('interpolate',selection={0:[0,1,2],1:[0,1,2]})
print('MIXED BATCH PASS')
obj.location=(10,10,10)
checkpoint('restore','base')
assert (obj.location-Vector((2,3,1))).length<.0001 and len(obj.data.splines[0].bezier_points)==4
assert checkpoint('drop','fillet')==['base'] and checkpoint('drop','base')==[]
assert checkpoint('list')==[]
print('NAMED CHECKPOINT PASS')
s=obj.data.splines[0]
s.use_cyclic_u=True
s.bezier_points[3].co=(0,1,0)
s2=obj.data.splines[1]
s2.points[1].co=(1,4,0,1)
curve_bezier(ctx,target,'convert',spline=1)
for i,s in enumerate(obj.data.splines):
    for j,p in enumerate(s.bezier_points):
        p.select_control_point=j==i
run('round',radius=.001)
assert [len(s.bezier_points) for s in obj.data.splines]==[5,4]
run('restore')
assert [len(s.bezier_points) for s in obj.data.splines]==[4,3]
assert obj.data.splines[0].bezier_points[0].co.length<1.e-5
old=obj.data
try:
    run('round',radius=10)
except ValueError:
    pass
else:
    raise AssertionError('Should reject overlapping corners')
assert old==obj.data
print('SEAM MULTI PASS')
