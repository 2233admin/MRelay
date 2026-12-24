from pathlib import Path
import bpy,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
MRelay.register()
from MRelay.automation import modeling_plan as mp
ctx=bpy.context
def call(tool,**kw):
    r=mp.step(ctx,tool,**kw)
    assert r['passed'],r
    return r['operation']
a=ctx.object
bpy.ops.mesh.primitive_cube_add(location=(5,0,0))
b=ctx.object
names=[a.name,b.name]
call('cursor',mode='center',names=names)
assert abs(ctx.scene.cursor.location.x-2.5)<.001
call('cursor',mode='origin')
call('frame_align',target=b.name,source=a.name,vertices=[0,1])
call('frame_align',target=b.name,source=a.name,vertices=[0,1,2])
call('origin',target=b.name)
call('relative_align',names=[b.name],source=a.name,target=b.name)
call('uv_plane',target=a.name)
assert a.data.uv_layers.active
call('colors',names=names,by='name')
assert tuple(a.color)!=tuple(b.color)
camera=call('camera_fit',names=names)['camera']
for mode in ('projection','next','active','focus','select_focus'):
    call('camera_control',mode=mode,target=camera if mode=='active' else a.name)
call('assembly',names=names,label='Kit')
root=call('group',names=names)['root']
call('group_pose',target=root,label='start')
pos=b.location.copy()
b.location.z+=5
call('group_pose',target=root,label='start',mode='restore')
assert (b.location-pos).length<1e-5
assert call('duplicate_tree',target=root)['count']==3
assert len(call('select_set',target=root)['names'])==3
call('ungroup',target=root)
call('link_motion',target=b.name,source=a.name,x1=2,y1=4)
a.location.x=3
ctx.view_layer.update()
assert abs(b.location.x-6)<1e-5,b.location.x
print('STUDIO PASS',len(mp.catalog()))
MRelay.unregister()
