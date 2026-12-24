from pathlib import Path
import sys,bpy,json,traceback,os
if os.getenv('MRELAY_ISOLATED_GALLERY')!='1':
    raise RuntimeError('Requires a disposable Blender window and MRELAY_ISOLATED_GALLERY=1')
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
from MRelay.automation import canvases as cv
def steps():
    MRelay.register()
    ctx=bpy.context
    win=ctx.window_manager.windows[0]
    area=next(a for a in win.screen.areas if a.type=='VIEW_3D')
    reg=next(r for r in area.regions if r.type=='WINDOW')
    with ctx.temp_override(window=win,screen=win.screen,area=area,region=reg):
        print('WINDOW',win.width,win.height,area.width,area.height,reg.width,reg.height,flush=True)
        uid=cv.canvas(ctx,'capture')['operation']['active']
        image=cv._image(ctx.scene,uid)
        print('Captured',tuple(image.size),flush=True)
        assert min(image.size)>100
        import numpy as np
        px=np.empty(image.size[0]*image.size[1]*4,dtype=np.float32)
        image.pixels.foreach_get(px)
        assert np.ptp(px[::4])>.01
        ctx.scene['mr_ink_'+uid]=json.dumps([dict(id='af',kind='text',text='Preview',color='#3366ff',points=[[.5,.5,1]],width=.05)])
        area.tag_redraw()
    yield .4
    with ctx.temp_override(window=win,screen=win.screen,area=area,region=reg):
        assert 'FINISHED' in bpy.ops.mrelay.canvas(action='duplicate',ink=True)
        assert len(cv._views(ctx.scene))==2
        bpy.ops.mrelay.gallery('INVOKE_DEFAULT')
    yield .4
    print('GALLERY PASS',flush=True)

it=steps()
def tick():
    try:return next(it)
    except StopIteration:pass
    except Exception:traceback.print_exc()
    bpy.ops.wm.quit_blender()
    return None
bpy.app.timers.register(tick,first_interval=1)
