import sys,tempfile,bpy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
MRelay.register()
from MRelay.automation import art_ops as art
ctx=bpy.context
manual=not hasattr(bpy.types,'MRELAY_OT_ink_capture')
if manual:
    art.register()
assert not bpy.ops.mrelay.ink_capture.poll()
from types import SimpleNamespace
area=next(a for a in ctx.screen.areas if a.type=='VIEW_3D')
region=next(r for r in area.regions if r.type=='WINDOW')
class Sim:
    _running=True
    _region=region
    _area=area
    _plane=ctx.scene.cursor.location.copy()
    _points=[]
    _xy=[]
    _down=False
    width=.05
    def _close(self):
        self._running=False
    def report(self,*args):
        print('SIM ERROR',args)
op=Sim()
with ctx.temp_override(area=area,region=region):
    for k,v,x in [('LEFTMOUSE','PRESS',10),('MOUSEMOVE','NOTHING',100),('LEFTMOUSE','RELEASE',150)]:
        event=SimpleNamespace(type=k,value=v,is_tablet=True,pressure=x/200,mouse_region_x=x,mouse_region_y=100)
        result=art.MR_OT_ink_capture.modal(op,ctx,event)
    assert result=={'FINISHED'} and len(op._points)==3 and op._points[1][3]==.5
    assert art.MR_OT_ink_capture.modal(Sim(),ctx,SimpleNamespace(type='ESC'))=={'CANCELLED'}
drawn=art._finish_stroke(ctx,[(0,0,0,.2),(1,0,0,.8)],.05)
assert abs(drawn.data.splines[0].points[1].radius-.8)<1e-5
if manual:
    art.unregister()
def step(tool,**kw):
    result=art.TOOLS[tool](ctx,**kw)
    assert result['passed']
    return result['operation']
base=step('ink_layer',width=16,height=16)['image']
red=step('ink_paint',image=base,points=[(2,4,1),(15,4,1)],color=(1,0,0,.5),radius=2)['image']
assert art._read(red)[4,6,0]>.99
assert art._read(base).sum()==0
erased=step('ink_paint',image=red,points=[(6,4,1)],erase=True)['image']
assert art._read(erased)[4,6,3]==0
blue=step('ink_layer',width=16,height=16,color=(0,0,1,1))['image']
comp=step('ink_compose',images=[blue,red])['image']
assert abs(art._read(comp)[4,6,0]-.5)<.01 and abs(art._read(comp)[4,6,2]-.5)<.01
pack=step('decal_atlas',images=[blue,red],width=40,padding=2)
assert pack['height']==20 and pack['regions'][blue]==[.05,.1,.45,.9]
obj=step('decal_material',target='Cube',image=pack['image'],tile=blue,height_image=blue)['object']
assert all(.049<v.uv.x<.451 for v in bpy.data.objects[obj].data.uv_layers.active.data)
copy=step('decal_match',target='Cube',reference=obj)['object']
assert bpy.data.objects[copy].active_material==bpy.data.objects[obj].active_material
assert len(step('decal_library')['materials'])==1
curve=step('panel_slice',target='Cube',origin=(0,0,0),normal=(0,0,1))
assert curve['segments']==8 and bpy.data.objects[curve['object']].data.splines[0].use_cyclic_u
par=step('decal_material',target='Cube',image=blue,height_image=red,parallax=True)
assert bpy.data.materials[par['material']].node_tree.nodes.get('Tangent')
ink=step('ink_camera',points=[(.2,.1,.5),(.9,.7,1)])
line=bpy.data.objects[ink['object']]
assert line.parent==ctx.scene.camera
from bpy_extras.object_utils import world_to_camera_view
pos=world_to_camera_view(ctx.scene,ctx.scene.camera,line.matrix_world@line.data.splines[0].points[0].co.xyz)
assert abs(pos.x-.2)<1e-5 and abs(pos.y-.1)<1e-5

with tempfile.TemporaryDirectory() as path:
    baked=step('decal_bake',target='Cube',reference=obj,image=pack['image'],width=32,height=32)
    assert baked['samples']>0 and art._read(baked['image'])[...,2].max()>.98
    import zipfile,json
    zpath=Path(path)/'Atlas.zip'
    step('decal_bundle',images=[pack['image'],baked['image']],path=str(zpath))
    with zipfile.ZipFile(zpath) as z:
        assert z.testzip() is None
        assert json.loads(z.read('manifest.json'))['textures'][0]['regions'][blue]==[.05,.1,.45,.9]
    dest=Path(path)/'Atlas.png'
    step('image_export',image=pack['image'],path=str(dest))
    assert dest.is_file()
    check=bpy.data.images.load(str(dest),check_existing=False)
    assert art._read(check.name)[2,2,2]>.98
    bpy.data.images.remove(check)
    try:step('image_export',image=pack['image'],path=str(dest))
    except FileExistsError:pass
    else:raise AssertionError()
    filename=str(Path(path)/'layers.blend')
    bpy.ops.wm.save_as_mainfile(filepath=filename,relative_remap=False)
    bpy.ops.wm.open_mainfile(filepath=filename)
    assert abs(art._read(comp)[4,6,0]-.5)<.01
MRelay.unregister()
print('ART PASS')
