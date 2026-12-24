"""Run one Blender test script and record successful calls to registered functions."""
from pathlib import Path
import runpy,sys,json
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'tools'))
from MRelay.automation import modeling_plan as mp
from MRelay.automation import art_ops
test,folder=sys.argv[-2:]
assert Path(test).name==test and test.endswith('.py')
codes={fn.__code__:name for name,fn in mp.TOOLS.items()}
hits={}
def profiler(frame,event,result):
    if event!='return' or frame.f_code not in codes or not isinstance(result,dict) or result.get('passed') is not True:return
    key=codes[frame.f_code]
    params={k:v for k,v in frame.f_locals.items() if k in ('mode','action','by','axis','method') and isinstance(v,str)}
    if params not in hits.setdefault(key,[]):hits[key].append(params)
sys.setprofile(profiler)
try:
    runpy.run_path(str(base/'tests'/test),run_name='__main__')
finally:
    sys.setprofile(None)
(Path(folder)/(Path(test).stem+'.json')).write_text(json.dumps(dict(test=test,hits=hits,catalog=mp.catalog()),ensure_ascii=False,indent=2),encoding='utf8')
print('AUDIT PASS',test,len(hits),len(codes))
