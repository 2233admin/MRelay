import sys,bpy,os,traceback
from pathlib import Path
if os.getenv('MRELAY_ROWS_WINDOW')!='1':raise RuntimeError('Use an isolated window')
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
from MRelay.automation import modeling_plan as mp
ctx=bpy.context
def steps():
    MRelay.register()
    win=ctx.window_manager.windows[0]
    a=next(a for a in win.screen.areas if a.type=='VIEW_3D')
    r=next(r for r in a.regions if r.type=='WINDOW')
    def scope():return ctx.temp_override(window=win,screen=win.screen,area=a,region=r)
    x,y=r.x+r.width//2,r.y+r.height//2
    def key(k,dx=0):
        for value in ('PRESS','RELEASE'):
            win.event_simulate(type=k,value=value,x=x+dx,y=y)
    def move(dx):win.event_simulate(type='MOUSEMOVE',value='NOTHING',x=x+dx,y=y)
    move(0)
    yield .2
    with scope():
        for label in ('One','Two'):
            col=bpy.data.collections.new(label)
            col.asset_mark()
            mp.step(ctx,'assembly_edit',label=label,action='begin')
        mp.step(ctx,'cursor_orbit',axis='X',adaptive=True,adaptive_factor=3)
        assert 'RUNNING_MODAL' in bpy.ops.mrelay.edge_drag('INVOKE_DEFAULT',edge=0)
        o=ctx.object
        move(55)
    yield .3
    assert o.location.length>.001
    key('ESC',55)
    yield .3
    with scope():
        assert o.location.length<.00001
        for name in ('Two','One'):
            assert 'FINISHED' in bpy.ops.mrelay.finish_assembly()
            assert name not in ctx.scene.collection.children
        assert 'RUNNING_MODAL' in bpy.ops.mrelay.edge_drag('INVOKE_DEFAULT',edge=0)
        key('R',55)
        move(100)
        key('RET',100)
    yield .35
    with scope():
        assert o.rotation_euler.to_quaternion().angle>.05
        print('ROWS 109 121 127 231',flush=True)
        assert 'CANCELLED' not in bpy.ops.mrelay.tool_pie('INVOKE_DEFAULT')
    yield .3
    key('ESC')
    yield .2
    with scope():
        assert 'CANCELLED' not in bpy.ops.mrelay.tool_pie('INVOKE_DEFAULT',menu='MR_MT_curve_pie')
    yield .3
    key('ESC')
    yield .2
    print('ROWS 7 92',flush=True)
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
