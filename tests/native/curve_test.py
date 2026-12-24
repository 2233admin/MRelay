import sys,bpy,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation.curve_ops import TOOLS
ctx=bpy.context
r=TOOLS['curve_start'](ctx)
name=r['operation']['object']
o=bpy.data.objects[name]
def edit(action,**kw):
    r=TOOLS['curve_edit'](ctx,name,action,**kw)
    assert r['passed']
    return r['operation']['counts']
def pts():return o.data.splines[0].points
assert edit('extend',positions=[(1,0,0),(1,1,0),(2,1,0)])==[4]
assert edit('blend',indices=[1,2],segments=4)==[12]
assert edit('reblend',indices=[1,5],radius=.15,segments=3)==[11]
assert edit('unblend',indices=[1,4])==[8]
assert edit('unblend',indices=[2,6])==[4]
assert edit('blend',indices=[1],trim=.2,tension=.6,segments=5)==[9]
assert pts()[5].co.y<pts()[6].co.y
TOOLS['curve_swap'](ctx,name)
assert len(pts())==4
assert edit('knife',indices=[0])==[5]
assert edit('split',indices=[1,2])==[2,2,3]
assert edit('join',other=1)==[3,3]
assert edit('bridge',other=1)==[5]
assert edit('slide',indices=[1],factor=.5)==[5]
assert edit('merge',indices=[0,1],method='last')==[4]
assert edit('add',positions=[(1,0,0)])==[4,1]
assert edit('cleanup')==[4]
edit('align',axis='Z',space='cursor',value=2)
assert all(p.co.z==2 for p in pts())
edit('attributes',indices=[3],radius=4,tilt=.9)
edit('interpolate',indices=[0,3])
assert abs(pts()[2].radius-3)<1e-5
edit('reverse')
edit('shuffle',indices=[2])
edit('convert',kind='NURBS')
assert o.data.splines[0].type=='NURBS'
edit('convert',kind='POLY')
edit('style',thickness=.1,extrusion=.1,resolution=6,cyclic=True)
assert o.data.splines[0].use_cyclic_u
assert edit('resample',segments=12)==[12]
edit('style',cyclic=False)
assert edit('mirror',axis='Z')==[24]
old=o.data
try:edit('blend',indices=[1],radius=1000)
except ValueError:pass
else:raise AssertionError()
assert old==o.data
print('CURVE PASS')
from mathutils.geometry import interpolate_bezier
name=TOOLS['curve_start'](ctx,points=[(0,0,0),(1,0,0),(2,0,0)])['operation']['object']
o=bpy.data.objects[name]
def bez(action,**kw):
    r=TOOLS['curve_bezier'](ctx,name,action,**kw)
    assert r['passed']
    return r['operation']['counts'][0]
def bp():return o.data.splines[0].bezier_points
assert bez('convert')==3
assert bp()[1].handle_right_type=='VECTOR'
bez('handles',indices=[0],right=(.1,.9,0))
bez('handles',indices=[1],left=(.9,.9,0))
bez('attributes',indices=[1],radius=2,tilt=.5)
bez('move',indices=[1],offset=(0,0,1))
assert bp()[1].handle_left.z==1 and bp()[1].handle_right_type=='VECTOR'
def sample(i,n):
    a,b=bp()[i],bp()[i+1]
    return interpolate_bezier(a.co,a.handle_right,b.handle_left,b.co,n)
original=sample(0,17)
assert bez('subdivide',indices=[0])==4
assert max((a-b).length for a,b in zip(original,sample(0,9)[:-1]+sample(1,9)))<1e-5
bez('reverse')
assert (bp()[-1].co-original[0]).length<1e-6
bez('cyclic',cyclic=True)
assert bez('sample',segments=5)==20
assert o.data.splines[0].type=='POLY'
TOOLS['curve_swap'](ctx,name)
assert len(bp())==4
print('BEZIER PASS')
name=TOOLS['curve_start'](ctx,points=[(0,0,0),(1,0,1),(2,1,0),(3,0,0)])['operation']['object']
o=bpy.data.objects[name]
edit('convert',kind='NURBS')
assert bez('convert')==4
print('NURBS PASS')
