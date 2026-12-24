import os,sys,bpy,traceback
from pathlib import Path
if os.getenv('MRELAY_ROWS_WINDOW')!='1':raise RuntimeError('Requires a disposable Blender')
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
    win=ctx.window_manager.windows[0]
    def scope():
        area=next(a for a in win.screen.areas if a.type=='VIEW_3D')
        return ctx.temp_override(window=win,screen=win.screen,area=area,region=next(r for r in area.regions if r.type=='WINDOW'))
    with scope():
        for label in ['A','B']:run('stash',target='Cube',action='save',name=label)
        assert 'RUNNING_MODAL' in bpy.ops.mrelay.snapshot_browser('INVOKE_DEFAULT')
        x=ctx.region.x+ctx.region.width//2
        y=ctx.region.y+ctx.region.height//2
        for key in ('WHEELUPMOUSE','X','RET'):
            win.event_simulate(type=key,value='PRESS',x=x,y=y)
            if key!='WHEELUPMOUSE':win.event_simulate(type=key,value='RELEASE',x=x,y=y)
    yield .5
    with scope():
        assert 'Cube B' in bpy.data.objects
        print('ROWS 72',flush=True)
        root=run('group',names=['Cube','Cube B'])['root']
        group=bpy.data.objects[root]
        for o in ctx.selected_objects:o.select_set(False)
        group.select_set(True)
        ctx.view_layer.objects.active=group
        run('group_handles',target=root,size=1.25,lock_axes='Z')
        ctx.area.tag_redraw()
    yield .4
    with scope():
        out=next(a.spaces.active for a in win.screen.areas if a.type=='OUTLINER')
        prev=out.use_filter_children
        run('editor',mode='children')
        assert out.use_filter_children!=prev
        run('viewport_toggle',feature='groups')
        assert out.use_filter_children and not out.use_filter_object_content and not out.use_filter_collection
        run('viewport_toggle',feature='groups')
        assert out.use_filter_children!=prev
        print('ROWS 223 224',flush=True)
        other=next(w for w in bpy.data.workspaces if w.name=='Modeling')
        run('scene_preset',action='workspace',value=other.name)
    yield .6
    assert win.workspace.name=='Modeling'
    print('ROWS 212',flush=True)
    MRelay.unregister()
    print('WINDOW PASS',flush=True)
it=steps()
def step():
    try:return next(it)
    except StopIteration:pass
    except Exception:traceback.print_exc()
    bpy.ops.wm.quit_blender()
    return None
bpy.app.timers.register(step,first_interval=1)
