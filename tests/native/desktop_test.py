from pathlib import Path
import bpy,sys,tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
MRelay.register()
from MRelay.automation import modeling_plan as mp
ctx=bpy.context
def call(tool,**kw):
    r=mp.step(ctx,tool,**kw)
    assert r['passed']
    return r['operation']
n=ctx.object.name
assert 'CUBE' in call('editor',mode='icons',value='CUBE')['icons']
call('surface_line',target=n,points=[(-.5,-.5,1.2),(.5,.4,1.4)])
call('annotate',text='Test')
call('fair_chain',target=n,vertices=list(ctx.object.data.polygons[0].vertices)[:3])
empty=bpy.data.collections.new('Unused')
assert 'collections/Unused' in call('cleanup_plan')['eligible']
call('cleanup_plan',apply_names=['collections/Unused'])
root=call('group',names=[n])['root']
call('group_gizmo',target=root)
call('assembly',names=[n],label='Assembly',instance=False)
with tempfile.TemporaryDirectory() as folder:
    p=Path(folder)/'preview.png'
    img=bpy.data.images.new('Thumb',width=32,height=32)
    img.filepath_raw=str(p)
    img.file_format='PNG'
    img.save()
    call('asset_preview',label='Assembly',path=str(p))
    lib=str(Path(folder)/'Kit.blend')
    call('library_asset',collection='Assembly',path=lib)
    call('asset_import',path=lib,label='Assembly',method='LINK')
    call('refresh_libraries',names=[bpy.data.libraries[-1].name])
assert call('open_folder',mode='temp')['path']
try:call('open_folder',mode='temp',reveal=True)
except ValueError:pass
else:raise AssertionError()
with tempfile.TemporaryDirectory() as directory:
    assert call('backup',action='start',directory=directory)['active']
    assert not call('backup',action='stop')['active']
assert not call('shortcuts',enabled=False)['count']
if ctx.window_manager.keyconfigs.addon:
    assert call('shortcuts',enabled=True)['count']==4
    call('shortcuts',enabled=False)
data=bpy.data.grease_pencils.new('Pen')
pen=bpy.data.objects.new('Pen',data)
ctx.collection.objects.link(pen)
layer=data.layers.new('Sketch',set_active=True)
frame=layer.frames.new(ctx.scene.frame_current)
frame.drawing.add_strokes([3])
for i,p in enumerate(frame.drawing.strokes[0].points):p.position=(.2*i,.2,2)
ctx.view_layer.update()
assert call('grease_project',target=pen.name,source=n)['points']==3
call('session_preset')
call('session_preset',action='restore')
bpy.ops.mesh.primitive_cube_add()
case=ctx.object.name
call('stash',target=case,name='Before',action='save')
call('save_plug',source=case,name='Icon')
for mode,name in [('plug','Icon'),('stash','Before'),('mirror',None),('symmetry',None)]:
    assert call('wire_preview',mode=mode,target=case,name=name)['objects']
root=call('group',names=[case])['root']
call('group_pose',target=root,label='Base')
for mode in ('rest','children','group'):
    call('wire_preview',mode=mode,target=root,name='Base')
assert call('wire_preview',mode='clear')['removed']==7
MRelay.unregister()
print('DESKTOP PASS')
