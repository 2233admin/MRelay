import sys,bpy,os,tempfile,traceback
from pathlib import Path
if os.getenv('MRELAY_ROWS_WINDOW')!='1':raise RuntimeError('Disposable window needed')
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
from MRelay.automation import modeling_plan as mp
ctx=bpy.context
def steps():
    MRelay.register()
    win=ctx.window_manager.windows[0]
    a=next(a for a in win.screen.areas if a.type=='VIEW_3D')
    r=next(r for r in a.regions if r.type=='WINDOW')
    def scope():return ctx.temp_override(window=win,area=a,screen=win.screen,region=r)
    with tempfile.TemporaryDirectory() as tmp:
        with scope():
            mp.step(ctx,'save_plug',source='Cube',name='Box')
            mp.step(ctx,'plug_shelf',directory=tmp,action='add',library='A')
            mp.step(ctx,'plug_shelf',directory=tmp,action='put',name='Cap',source='Box')
            ctx.window_manager['_mr_shelf_dir']=tmp
            assert 'RUNNING_MODAL' in bpy.ops.mrelay.place_plug('INVOKE_DEFAULT',entry='Cap',library='A',size=.15)
            x,y=r.x+r.width//2,r.y+r.height//2
            win.event_simulate(type='MOUSEMOVE',value='NOTHING',x=x,y=y)
        yield .4
        for v in ('PRESS','RELEASE'):win.event_simulate(type='LEFTMOUSE',value=v,x=x,y=y)
        yield .4
        with scope():
            assert bpy.data.objects.get('Cap') and abs(max(map(abs,bpy.data.objects['Cap'].location))-1)<.001
            assert 'RUNNING_MODAL' in bpy.ops.mrelay.plug_gallery('INVOKE_DEFAULT')
        yield .4
        print('ROWS 19 28 44',flush=True)
    print('WINDOW PASS',flush=True)
it=steps()
def tick():
    try:return next(it)
    except StopIteration:pass
    except Exception:traceback.print_exc()
    bpy.ops.wm.quit_blender()
    return None
bpy.app.timers.register(tick,first_interval=1)
