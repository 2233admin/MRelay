"""Protocol-only loopback. Synthetic measurements are never physical hardware evidence."""
import bpy,sys,json,urllib.request
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import tablet
url,token=tablet.start().split('#')
try:
    data=[[.1,.1,.12],[.22,.35,.75],[.3,.4,.6],[.5,.6,0]]
    req=urllib.request.Request(url+'stroke',data=json.dumps(data).encode(),headers={'Authorization':'Bearer '+token,'X-MRelay-Input':'pen'})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=3) as r:
        assert r.status==202
    result=tablet.status()['last_input']
    assert result['positive_levels']==3 and result['reported_type']=='pen' and result['loopback']
    assert result['min_pressure']==.12 and result['max_pressure']==.75
    tablet._pump()
    assert len(tablet.status()['completed'])==1
finally:
    tablet.stop()
print('SYNTHETIC INPUT PASS')
