"""Loopback-only authenticated dual event streams, camera-less persistence and reset."""
from pathlib import Path
import sys,json,urllib.request,urllib.error,tempfile
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import tablet as t
scene=bpy.context.scene
scene.camera=None
img=bpy.data.images.new('tablet test',width=64,height=64)
img.generated_color=(.2,.4,.6,1)
img.pixels.foreach_set([.2,.4,.6,1]*(64*64))
img.update()
img.pack()
for key in ['a','b']:
    scene['mr_ink_'+key]='[]'
    scene['mr_image_'+key]=img
scene['mr_canvas_active']='a'
count=len(scene.objects)
url,token=t.start().split('#')
def request(endpoint,data=None,auth=token,epoch=None):
    headers={'Authorization':'Bearer '+auth}
    if epoch:
        headers['X-Canvas-Epoch']=epoch
    body=json.dumps(data).encode() if data is not None else None
    req=urllib.request.Request(url+endpoint,data=body,headers=headers)
    try:return urllib.request.urlopen(req,timeout=4)
    except urllib.error.HTTPError as e:return e

def event(client):
    for _ in range(12):
        line=client.readline()
        if line.startswith(b'data: '):
            return json.loads(line[6:])
    raise AssertionError('event stream timeout')

try:
    assert request('events',auth='x').status==403
    assert request('notes',auth='x').status==403
    assert request('frame').read().startswith(bytes.fromhex('89504e47'))
    with request('events') as left,request('events') as right:
        init=event(left)
        assert init==event(right) and init['canvas']=='a' and init['notes']==[]
        assert t.status()['devices']==2
        epoch=init['epoch']
        pts=[[.1,.1,.2],[.5,.5,.6],[.6,.8,1]]
        for k in ('pen','text','erase','legacy'):
            n=dict(kind=k,color='#ffee11',width=.02,points=pts)
            if k=='text':
                n.update(points=pts[:1],text='支持中文')
            assert request('stroke' if k=='legacy' else 'note',pts if k=='legacy' else n,epoch=epoch).status==202
            t._pump()
            packet=event(left)
            assert packet==event(right) and packet['type']=='append'
            assert packet['note']['kind']==('pen' if k=='legacy' else k)
        assert len(scene.objects)==count
        assert len(json.loads(scene['mr_ink_a']))==4
        assert request('note',dict(kind='text',points=pts[:1],text='')).status==400
        assert request('note',dict(kind='erase',points=pts,color='something')).status==400
        scene['mr_canvas_active']='b'
        t.refresh_canvas()
        assert event(left)['notes']==[] and event(right)['canvas']=='b'
        assert request('stroke',pts,epoch=epoch).status==409
        assert request('stroke',pts).status==202
        t._pump()
        assert len(json.loads(scene['mr_ink_b']))==1
        scene['mr_canvas_active']='a'
        t.refresh_canvas()
        assert len(json.loads(request('notes').read())['notes'])==4
finally:
    t.stop()
with tempfile.TemporaryDirectory() as tmp:
    dest=str(Path(tmp)/'tablet.blend')
    bpy.ops.wm.save_as_mainfile(filepath=dest,relative_remap=False)
    bpy.ops.wm.open_mainfile(filepath=dest)
    assert json.loads(bpy.context.scene['mr_ink_a'])[1]['text']=='支持中文'
print('TABLET SYNC PASS')
