import sys,bpy
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import curve_modal as modal
from MRelay.automation.curve_ops import curve_start,curve_swap,_KEY
ctx=bpy.context
modal.register()
name=curve_start(ctx,points=[(0,0,0),(1,0,0),(1,1,0),(2,1,0)])['operation']['object']
obj=bpy.data.objects[name]
obj[_KEY]=obj.data.copy()
old=obj[_KEY]
base=obj.data
for p in base.splines[0].points:
    p.select=True
count=len(bpy.data.curves)
num=len(bpy.data.objects)
def send(key,x=0,shift=False):
    return d.event(SimpleNamespace(type=key,mouse_x=x,shift=shift,value='PRESS'))
d=modal.Drag(ctx,obj,10)
assert obj.data!=base and len(obj.data.splines[0].points)==20
for i in range(25):
    send('MOUSEMOVE',i+50)
assert len(bpy.data.curves)==count+1 and len(bpy.data.objects)==num
assert obj[_KEY]==old
send('WHEELUPMOUSE')
assert len(obj.data.splines[0].points)==22
send('B')
assert d.cubic
send('MOUSEMOVE',9999)
assert d.error and d.amount<.5
assert send('ESC')=={'CANCELLED'}
assert obj.data==base and obj[_KEY]==old and len(bpy.data.curves)==count
d=modal.Drag(ctx,obj,0)
send('MOUSEMOVE',30,True)
assert abs(d.amount-.1575)<1e-6
assert send('LEFTMOUSE')=={'FINISHED'}
assert obj[_KEY]==base and obj.data!=base
curve_swap(ctx,name)
assert obj.data==base
d=modal.Drag(ctx,obj,5)
modal.unregister()
assert obj.data==base and not modal._live
print('CURVE MODAL PASS')
