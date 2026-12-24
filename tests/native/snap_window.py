import sys,bpy,os,traceback,bmesh
from pathlib import Path
from bpy_extras.view3d_utils import location_3d_to_region_2d as project
if os.getenv('MRELAY_ROWS_WINDOW')!='1':raise RuntimeError('Use an isolated window')
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
ctx=bpy.context
def steps():
    MRelay.register()
    win=ctx.window_manager.windows[0]
    a=next(a for a in win.screen.areas if a.type=='VIEW_3D')
    r=next(r for r in a.regions if r.type=='WINDOW')
    def scope():return ctx.temp_override(window=win,area=a,region=r)
    with scope():
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='DESELECT')
        bm=bmesh.from_edit_mesh(ctx.object.data)
        v=next(v for v in bm.verts if v.co.x<0)
        v.select_set(True)
        ref=next(p for p in bm.verts if p.co.x>0)
        pt=project(r,ctx.region_data,ref.co)
        original=v.co.copy()
    x,y=int(pt.x)+r.x,int(pt.y)+r.y
    def key(k):
        for value in ('PRESS','RELEASE'):win.event_simulate(type=k,value=value,x=x,y=y)
    win.event_simulate(type='MOUSEMOVE',value='NOTHING',x=x,y=y)
    yield .2
    for event in ['ESC','RET']:
        with scope():
            assert 'RUNNING_MODAL' in bpy.ops.mrelay.edit_snap('INVOKE_DEFAULT')
        win.event_simulate(type='MOUSEMOVE',value='NOTHING',x=x+1,y=y)
        yield .2
        assert v.co.x==1,v.co
        key(event)
        yield .2
        if event=='ESC':assert v.co==original
        else:assert v.co.x==1
    with scope():
        bpy.ops.object.mode_set(mode='OBJECT')
        bpy.ops.curve.primitive_bezier_curve_add()
        curve=ctx.object
        base=curve.data
    for end in ('ESC','RET'):
        with scope():
            assert 'RUNNING_MODAL' in bpy.ops.mrelay.curve_section('INVOKE_DEFAULT')
        win.event_simulate(type='MOUSEMOVE',value='NOTHING',x=x+31,y=y)
        yield .2
        key('E')
        win.event_simulate(type='MOUSEMOVE',value='NOTHING',x=x+40,y=y)
        yield .2
        assert curve.data.bevel_depth>0 and curve.data.extrude>0
        key(end)
        yield .2
        assert (curve.data==base)==(end=='ESC')
    print('ROWS 80 93 268',flush=True)
    MRelay.unregister()
    print('WINDOW PASS',flush=True)
it=steps()
def tick():
    try:return next(it)
    except StopIteration:pass
    except Exception:traceback.print_exc()
    bpy.ops.wm.quit_blender()
    return None
bpy.app.timers.register(tick,first_interval=1)
