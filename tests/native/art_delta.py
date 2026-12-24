from pathlib import Path
import sys,bpy
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
from MRelay.automation import art_ops as art,art_extra as extra
ctx=bpy.context
bpy.ops.mesh.primitive_plane_add(size=2)
ref=ctx.object
bpy.ops.mesh.primitive_grid_add(x_subdivisions=3,y_subdivisions=4,size=2,location=(0,0,.05))
dst=ctx.object
pixels=np.empty((8,8,4),dtype=np.float32)
pixels[:]=(.8,.5,.9,.7)
name=art._write('Tangent test',pixels,'test')['operation']['image']
def assign(obj,func):
    layer=obj.data.uv_layers.active or obj.data.uv_layers.new()
    for loop in obj.data.loops:
        p=obj.data.vertices[loop.vertex_index].co
        layer.data[loop.index].uv=func((1+p.x)/2,(1+p.y)/2)
    obj.data.update()
def test(func,expected,**options):
    assign(dst,func)
    result=extra.transfer(ctx,dst.name,ref.name,{'normal':name,'raw':name},width=8,height=8,**options)['operation']
    seen=art._read(result['images']['normal'])
    assert np.allclose(seen,expected,atol=.01),(seen[0,0],expected)
    assert np.allclose(art._read(result['images']['raw']),pixels,atol=.01)
assign(ref,lambda u,v:(u,v))
test(lambda u,v:(u,v),(.8,.5,.9,.7))
test(lambda u,v:(1-u,v),(.2,.5,.9,.7))
test(lambda u,v:(v,1-u),(.5,.2,.9,.7))
test(lambda u,v:(v,1-u),(.5,.8,.9,.7),directx=True)
dst.scale.x=-1
test(lambda u,v:(u,v),(.2,.5,.9,.7))
print('TANGENT PASS')
from MRelay.automation import tablet as tablet
import json,urllib.request,urllib.error
url,key=tablet.start().split('#')
def post(endpoint,data,token=key):
    req=urllib.request.Request(url+endpoint,data=json.dumps(data).encode(),headers={'Authorization':'Bearer '+token})
    try:
        with urllib.request.urlopen(req,timeout=4) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code
try:
    points=[[.1,.1,.25],[.3,.35,.5],[.8,.8,.75]]
    assert post('preview',points,'invalid')==403
    assert post('preview',[[0,0,-1],[0,1,1]])==400
    assert post('preview',points)==202
    tablet._pump()
    assert tablet.status()['preview_points']==3 and not tablet.status()['completed']
    assert post('preview',[])==202 and tablet.status()['preview_points']==0
    assert post('preview',points)==202
    assert post('stroke',points)==202
    tablet._pump()
    assert not tablet.status()['preview_points']
    ink=bpy.data.objects[tablet.status()['completed'][0]]
    assert abs(ink.data.splines[0].points[0].radius-.25)<1e-5
finally:
    tablet.stop()
print('TABLET DELTA PASS')
