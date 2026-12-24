from pathlib import Path
import sys,bpy,urllib.request,urllib.error,json,tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
from MRelay.automation import tablet as pen
MRelay.register()
url,token=pen.start().split('#')
def request(path,data=None,key=token):
    r=urllib.request.Request(url+path,data=None if data is None else json.dumps(data).encode(),headers={'Authorization':'Bearer '+key})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r,timeout=4) as result:
            return result.status,result.read()
    except urllib.error.HTTPError as e:
        return e.code,None
try:
    assert b'canvas' in request('')[1]
    assert request('frame',key='no')[0]==403
    assert request('frame')[0]==204
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'test.png'
        img=bpy.data.images.new('Test',16,16)
        img.filepath_raw=str(p)
        img.file_format='PNG'
        img.save()
        pen.share_png(str(p))
        assert request('frame')[1]==p.read_bytes()
    assert request('stroke',[[0,1,2],[1,0,0]])[0]==400
    assert request('stroke',[[0,1,.4],[1,0,.8]])[0]==202
    assert pen.status()['pending']==1
    pen._pump()
    state=pen.status()
    assert len(state['completed'])==1 and not state['error'],state
    obj=bpy.data.objects[state['completed'][0]]
    assert abs(obj.data.splines[0].points[1].radius-.8)<1e-5
finally:
    pen.stop()
assert not pen.status()['active']
pen.start()
MRelay.unregister()
assert not pen.status()['active']
print('TABLET PASS')
