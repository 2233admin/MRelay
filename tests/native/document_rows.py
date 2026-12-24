"""Exercise native editor and document transitions in an isolated Blender GUI only."""
import bpy,sys,os,tempfile,traceback
from pathlib import Path
if os.getenv('MRELAY_ROWS_WINDOW')!='1':raise RuntimeError('Disposable Blender window required')
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
from MRelay.automation import modeling_plan as mp
ctx=bpy.context
def run(tool,**kw):
    r=mp.step(ctx,tool,**kw)
    assert r['passed'],r
    return r['operation']
def steps():
    MRelay.register()
    with tempfile.TemporaryDirectory() as tmp:
        a,b=[Path(tmp)/name for name in ('A.blend','B.blend')]
        run('save_document',path=str(a),action='save_as')
        run('save_document',path=str(b),action='save_as')
        assert Path(run('open_folder',mode='project')['path'])==Path(tmp)
        print('ROWS 148',flush=True)
        win=ctx.window_manager.windows[0]
        area=next(a for a in win.screen.areas if a.type=='VIEW_3D')
        def scope():return ctx.temp_override(window=win,screen=win.screen,area=area,region=next(r for r in area.regions if r.type=='WINDOW'))
        with scope():run('editor',mode='image')
        yield .4
        with scope():
            assert area.ui_type=='IMAGE_EDITOR'
            print('ROWS 134',flush=True)
            run('editor',mode='files')
        yield .6
        with scope():
            assert area.ui_type=='FILES'
            p=area.spaces.active.params
            p.directory=os.fsencode(tmp+os.sep)
            run('editor',mode='file_display',value='THUMBNAIL')
            assert p.display_type=='THUMBNAIL'
            assert Path(run('browser_path')['path'])==Path(tmp)
            print('ROWS 125 126',flush=True)
        for action,dest,row in [('previous',a,137),('next',b,136),('recent',b,135)]:
            if action=='recent':os.utime(b,None)
            assert 'FINISHED' in bpy.ops.mrelay.document(mode=action)
            yield .4
            assert Path(bpy.data.filepath)==dest
            print('ROWS',row,flush=True)
        assert 'FINISHED' in bpy.ops.mrelay.document(mode='new')
        yield .5
        assert not bpy.data.filepath
        print('ROWS 146',flush=True)
    print('WINDOW PASS',flush=True)
it=steps()
def step():
    try:return next(it)
    except StopIteration:pass
    except Exception:traceback.print_exc()
    bpy.ops.wm.quit_blender()
    return None
bpy.app.timers.register(step,first_interval=1,persistent=True)
