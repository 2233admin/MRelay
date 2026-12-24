# SPDX-License-Identifier: GPL-3.0-only
import bpy,os
if not bpy.app.background and os.getenv('MRELAY_DEBUG_WINDOW')!='1':raise RuntimeError('Use isolated window')
import sys
import json
import math
import zipfile
from pathlib import Path
from types import SimpleNamespace,MethodType
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import first_tools as mod
ctx=bpy.context
rendered=[]
if not bpy.app.background:
    draw=mod._draw_geometry
    def checked_draw():
        draw()
        if mod._drawings:
            rendered.append(True)
    mod._draw_geometry=checked_draw
mod.register()

def op(name,**params):
    report=mod.TOOLS[name](ctx,**params)
    assert report['passed']
    return report['operation']

v=op('measure_chain',points=((0,0,0),(0,3,0),(4,3,0)))
assert v['total']==7 and abs(v['angles'][0]-90)<.0001
v=op('measure_chain',points=((0,0,0),(0,3,0),(4,3,0),(0,0,0)))
assert v['closed'] and v['total']==12 and math.isclose(sum(v['angles']),180,abs_tol=.0001)
assert mod._ordered_chain([(3,2),(1,0),(1,2)])==[0,1,2,3]
assert mod._ordered_chain([(3,2),(1,0),(1,2),(0,3)])==[0,1,2,3,0]
for case in [[(1,2),(2,3),(4,2)],[(0,1),(2,3)],[(0,1),(1,2),(2,0),(3,4)]]:
    try:
        mod._ordered_chain(case)
    except ValueError:
        continue
    raise AssertionError(case)
cube=ctx.object
cube.name='PRIVACY_SENTINEL_6515'
cube.scale.x=2
ctx.view_layer.update()
v=op('measure_chain',target=cube.name,indices=[0,4])
assert v['total']==4
for f in cube.data.polygons:
    f.select=True
v=op('debug_vectors',target=cube.name,scale=.1)
assert v['count']==6
assert not op('debug_vectors',action='toggle')['visible']
assert op('debug_vectors',action='toggle')['visible']
v=op('debug_vectors',origins=[[0,0,0]],vectors=[[1,2,3]],labels=['PRIVACY_SENTINEL_6515'])
assert v['count']==v['labels']==1
v=op('support_bundle')
path=Path(v['path'])
try:
    with zipfile.ZipFile(path) as z:
        assert z.namelist()==['diagnostics.json']
        data=z.read('diagnostics.json').decode()
        assert 'PRIVACY_SENTINEL' not in data and '/' not in data and chr(92) not in data
        assert json.loads(data)==v['diagnostics']
finally:
    path.unlink()
assert 'CUBE' in op('icon_catalog',query='cube')['icons']
assert 'CUBE' in [a[0] for a in mod._icon_options(None,ctx)]
print('DEBUG METRICS ZIP ICON PASS',flush=True)
from bpy_extras.view3d_utils import location_3d_to_region_2d
area=next(a for a in ctx.screen.areas if a.type=='VIEW_3D')
region=next(r for r in area.regions if r.type=='WINDOW')
rv=area.spaces.active.region_3d
fake=SimpleNamespace(area=area,region=region,region_data=rv,object=cube,window=ctx.window,window_manager=SimpleNamespace(modal_handler_add=lambda op:None))
key=(ctx.window.as_pointer(),'measure')
saved=mod._drawings[key]
def start():
    operator=SimpleNamespace()
    for attr in ('invoke','modal','hint','cancel'):
        setattr(operator,attr,MethodType(getattr(mod.MR_OT_measure_chain,attr),operator))
    assert operator.invoke(fake,None)=={'RUNNING_MODAL'}
    return operator
def event(op,kind,index=0):
    p=location_3d_to_region_2d(region,rv,op.vertices[index])
    return op.modal(fake,SimpleNamespace(type=kind,value='PRESS',mouse_region_x=p.x,mouse_region_y=p.y))
tool=start()
for i in [0,4,5]:
    event(tool,'LEFTMOUSE',i)
assert len(tool.ids)==3,tool.ids
event(tool,'C')
assert len(tool.ids)==4
event(tool,'BACK_SPACE')
assert len(tool.ids)==3
assert event(tool,'ESC')=={'CANCELLED'} and mod._drawings[key] is saved
tool=start()
event(tool,'LEFTMOUSE',0)
event(tool,'LEFTMOUSE',4)
assert event(tool,'RET')=={'FINISHED'} and mod._drawings[key] is not saved
assert event(start(),'DEL')=={'FINISHED'} and key not in mod._drawings
print('DEBUG MODAL PASS',flush=True)
if bpy.app.background:
    mod.unregister()
    assert not mod._drawings
else:
    op('measure_chain',points=((0,0,0),(0,3,0),(4,3,0)))
    op('hud_label',text='Hello',duration=.3)
    def finish():
        mod.unregister()
        print('DEBUG GUI FRAMES',len(rendered),flush=True)
        bpy.ops.wm.quit_blender()
    bpy.app.timers.register(finish,first_interval=1.)
