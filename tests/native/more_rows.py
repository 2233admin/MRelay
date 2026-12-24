from pathlib import Path
import bpy,bmesh,sys,os,tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import modeling_plan as mp,mesh_trial
ctx=bpy.context
assert bpy.app.background
cube=ctx.object
def run(tool,**args):
    r=mp.step(ctx,tool,**args)
    assert r['passed'],r
    return r['operation']
cube.scale=(2,.7,1.5)
ctx.view_layer.update()
p=run('punch_contours',target=cube.name,loops=[[(-.2,-.2,1.5),(.2,-.2,1.5),(.2,.2,1.5),(-.2,.2,1.5)]],direction=(.1,0,-1),preview=True)
r=run('finish_preview',source=p['object'],action='confirm')
assert abs(r['removed_world_volume']-.48)<1e-4,r
assert cube.scale.x==2 and cube.scale.z==1.5
mesh_trial.swap(cube)
assert len(cube.data.vertices)==8
print('ROWS 255 256 257')
def layer(color):
    return run('ink_layer',width=2,height=2,color=color)['image']
red=layer((1,0,0,1))
blue=layer((0,0,1,1))
mask=layer((1,1,1,.5))
group={'images':[{'images':[blue],'opacity':[.5]}],'mask':mask}
image=run('ink_compose',images=[red,group],opacity=[1,.5])['image']
assert all(abs(a-b)<.01 for a,b in zip(bpy.data.images[image].pixels[:4],(.875,0,.125,1))),list(bpy.data.images[image].pixels[:4])
print('ROWS 274')
root=Path(bpy.utils.user_resource('CONFIG'))
assert (root/'isolated-test').exists()
with tempfile.TemporaryDirectory() as tmp:
    a,b=[Path(tmp)/n for n in ('example.blend','新项目.blend')]
    a.touch()
    b.touch()
    (root/'recent-files.txt').write_text('\n'.join(map(str,[root/'absent.blend',b,b,a])),encoding='utf8')
    assert run('recent_files')['paths']==[str(b.resolve()),str(a.resolve())]
print('ROWS 135')
light=bpy.data.objects['Light']
cube.show_wire=True
assert cube.name in run('select_set',mode='wire',include_overlay=True)['names']
print('ROWS 187')
m=cube.modifiers.new('mirror','MIRROR')
run('focus_level',names=[cube.name],ignore_mirror=True)
assert not m.show_viewport
cube.name='renamed'
m.name='new'
run('focus_level',action='pop')
assert m.show_viewport
run('isolate_level',names=[cube.name])
light.name='renamed light'
assert light.hide_get()
run('isolate_level',action='pop')
assert not light.hide_get()
print('ROWS 129')
light.location.x=1
cam=bpy.data.objects['Camera']
cam.location.x=3
run('weighted_motion',target=cube.name,inputs=[dict(source=light.name),dict(source=cam.name)],start=(0,0),end=(8,10))
assert cube.location.x==5
light.name='new source'
run('weighted_motion',target=cube.name,action='edit',start=(1,2),end=(5,10))
assert cube.location.x==8
run('weighted_motion',target=cube.name,action='reverse')
assert cube.location.x==4
print('ROWS 192 201 210')
bpy.ops.object.select_all(action='DESELECT')
cube.select_set(True)
ctx.view_layer.objects.active=cube
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bm=bmesh.from_edit_mesh(cube.data)
r=run('edit_align',axes='X',mode='center',translate=True,destination=(2,0,0))
assert r['vertices']==8 and {round((cube.matrix_world@v.co).x) for v in bm.verts}=={0,4}
for v in bm.verts:
    v.select_set(v.co.z>0)
run('edit_align',axes='Z',mode='cursor',destination=(0,0,3))
assert {round((cube.matrix_world@v.co).z,2) for v in bm.verts}=={-1.5,3}
bpy.ops.object.mode_set(mode='OBJECT')
print('ROWS 80 93')
