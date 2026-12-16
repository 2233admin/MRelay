import bpy,sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import MRelay
MRelay.register()
from MRelay.automation import modeling_plan as mp
ctx=bpy.context
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()
def show(tool,x,y,**kw):
    r=mp.step(ctx,tool,**kw)
    assert r['passed'],r
    obj=bpy.data.objects[r['operation']['object']]
    obj.location.x+=x
    obj.location.y+=y
    return obj
show('thread',-4,2,radius=.8,depth=.16,turns=5,pitch=.36)
show('capsule',-1,2,start=(-1,0,0),end=(1,0,1.4),radius=(.32,.5))
show('helix',2,2,radius=.85,end_radius=.35,thickness=.07)
show('pipe',5,2,points=[(-1,0,0),(0,0,0),(0,0,1),(1,0,1)],radius=.25)
show('fillet',-4,-1,a=(-1,0,0),b=(0,0,1.7),c=(1,0,0),radius=.5,thickness=.09)
show('ribbon',-1,-1,points=[(-1,0,0),(0,0,1),(1,.4,.3)],width=.65)
show('ink',2,-1,points=[(-1,0,.1),(-.6,1,.45),(0,0,1),(.6,1,.45),(1,0,.1)],thickness=.14)
bpy.ops.mesh.primitive_cube_add(location=(5,-1,0))
cube=ctx.object
r=mp.step(ctx,'punch',target=cube.name,loop=[(5+.62*math.cos(i*math.tau/20),-1+.62*math.sin(i*math.tau/20),1) for i in range(20)],depth=1.1)
assert r['passed']
for a in ctx.screen.areas:
    if a.type=='VIEW_3D':
        s=a.spaces.active
        s.overlay.show_floor=False
        s.overlay.show_axis_x=False
        s.overlay.show_axis_y=False
        s.shading.show_cavity=True
        s.region_3d.view_distance=15
        s.region_3d.view_rotation=(.9,.43589,0,0)
        s.region_3d.view_perspective='ORTHO'
bpy.ops.object.select_all(action='DESELECT')
bpy.ops.wm.save_as_mainfile(filepath=str(Path(sys.argv[-1]).resolve()),relative_remap=False)
