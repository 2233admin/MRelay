from pathlib import Path
from types import SimpleNamespace
import sys,bpy,bmesh
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import modeling_plan as mp,extra_mesh_modal as modal,mesh_trial
ctx=bpy.context
assert bpy.app.background
cube=ctx.object
def run(tool,**kw):
    r=mp.step(ctx,tool,**kw)
    assert r['passed'],r
    return r['operation']
def ring(r):return [(x*r,y*r,1) for x,y in ((-1,-1),(1,-1),(1,1),(-1,1))]
def volume():
    bm=bmesh.new()
    bm.from_mesh(cube.data)
    assert all(e.is_contiguous for e in bm.edges)
    size=bm.calc_volume()
    bm.free()
    return size
loops=[ring(.75),ring(.5),ring(.25)]
r=run('punch_contours',target=cube.name,loops=loops,depth=.5,cleanup=True)
assert abs(volume()-7.25)<1e-5,volume()
mesh_trial.swap(cube)
print('ROWS 156 254 258')
r=run('punch_contours',target=cube.name,loops=[ring(.2)],direction=(.15,0,-1),preview=True)
assert r['through_depth']>2 and abs(volume()-8)<1e-5
run('finish_preview',source=r['object'],action='confirm')
assert abs(volume()-7.68)<1e-4,volume()
mesh_trial.swap(cube)
print('ROWS 255 256 257')
for f in cube.data.polygons:f.select=f.normal.z>.99
s=modal.PunchSession(ctx,0,.25)
def event(t,x=0):
    return s.handle(ctx,SimpleNamespace(type=t,value='PRESS',mouse_x=x,shift=False))
event('A')
for x in range(1,15):event('MOUSEMOVE',x)
assert s.depth>.30
event('D')
assert abs(s.depth-.25)<1e-6
assert event('ESC')=={'CANCELLED'} and not cube.modifiers
assert abs(volume()-8)<1e-6
print('ROWS 253 259')
