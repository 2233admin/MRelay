from pathlib import Path
import bpy,sys,json,tempfile,urllib.request,urllib.error,math
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import art_ops as a, tablet as t, canvases as c
from MRelay.automation.modeling_plan import step
ctx=bpy.context
def go(tool,**kw):
    return step(ctx,tool,**kw)['operation']
def view(action,**kw):
    return go('canvas',action=action,**kw)['active']
stroke=a._pressure_strip([(0,0),(20,0)],[(0,0,0,.25),(0,0,0,1)])
assert math.dist(*stroke[:2])==3 and math.dist(*stroke[2:])==9
cam=ctx.scene.camera
pts=[[.2,.3,.1],[.7,.9,.8]]
name=go('ink_camera',points=pts)['object']
cam.data.lens=85
cam.data.shift_x=.2
ctx.scene.render.resolution_y=2300
for mode in ['PERSP','ORTHO']:
    cam.data.type=mode
    go('ink_reproject',target=name,distance=2.)
    obj=ctx.scene.objects[name]
    for p,(x,y,r) in zip(obj.data.splines[0].points,pts):
        actual=world_to_camera_view(ctx.scene,cam,obj.matrix_world@p.co.xyz)
        assert np.allclose((actual.x,actual.y,p.radius),(x,y,r),atol=.00001),actual
bpy.ops.mesh.primitive_plane_add()
target=ctx.object.name
im=a._write('base',np.ones((8,8,4))*.5,'test')['operation']['image']
maps=go('decal_channel_atlas',tiles={'a':dict(base=im,height=im),'b':dict(base=im,height=im)},width=24,padding=2)
args=dict(target=target,image=maps['images']['base'],height_image=maps['images']['height'],tile='b')
for kind,kwargs in [('decal_material',dict(parallax=True)),('decal_parallax',dict(layers=4,edge_fade=.1))]:
    op=go(kind,**args,**kwargs)
    nodes=bpy.data.materials[op['material']].node_tree.nodes
    assert sum(n.label=='Tile MINIMUM' for n in nodes)==(1 if kind=='decal_material' else 6)
    if kind=='decal_parallax':assert any(n.label=='Tile edge opacity' and n.outputs[0].is_linked for n in nodes)
    uv=[d.uv[:] for d in ctx.scene.objects[op['object']].data.uv_layers.active.data]
    assert np.allclose(np.min(uv,axis=0),maps['texel_clamp']['b'][:2])
def request(path,data=None,nonce=None):
    headers={'Authorization':'Bearer '+token,'X-Canvas-Epoch':nonce or epoch}
    req=urllib.request.Request(url+path,headers=headers,data=json.dumps(data).encode() if data else None)
    try:return urllib.request.urlopen(req,timeout=3)
    except urllib.error.HTTPError as e:return e
def event(s):
    for _ in range(10):
        v=s.readline()
        if v.startswith(b'data: '):return json.loads(v[6:])
    raise AssertionError
with tempfile.TemporaryDirectory() as td:
    img=str(Path(td)/'img.png')
    a.export(ctx,im,img)
    key=view('capture',path=img)
    space=c.viewport(ctx)[1]
    space.lens=43
    view('save_view')
    space.lens=22
    view('switch',uid=key)
    assert space.lens==43
    copy=view('duplicate',independent=True)
    assert c._image(ctx.scene,key)!=c._image(ctx.scene,copy)
    assert np.allclose(c._image(ctx.scene,key).pixels[:],c._image(ctx.scene,copy).pixels[:])
    epoch=''
    url,token=t.start().split('#')
    try:
        with request('events') as left,request('events') as right:
            init=event(left)
            assert init==event(right)
            epoch=init['epoch']
            for k in ('pen','erase'):
                assert request('note',dict(kind=k,points=pts)).status==202
                t._pump()
                assert event(left)==event(right)
            inp=t.status()['last_input']
            assert request('history','undo','stale').status==409
            for k,n in [('undo',1),('redo',2),('undo',1)]:
                assert request('history',k).status==202
                t._pump()
                snap=event(left)
                assert snap==event(right) and len(snap['notes'])==n
                assert snap['notes'][-1]['kind']==('pen' if n==1 else 'erase')
            assert t.status()['last_input']==inp
    finally:t.stop()
    f=str(Path(td)/'ink.blend')
    bpy.ops.wm.save_as_mainfile(filepath=f)
    bpy.ops.wm.open_mainfile(filepath=f)
    view('redo')
    assert json.loads(ctx.scene['mr_ink_'+copy])[-1]['kind']=='erase'
    assert ctx.scene['mr_ink_'+key]=='[]'
print('INK_ROWS_OK')
