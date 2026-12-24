"""Isolated viewport actions and proof of changed UI state."""
import sys,bpy,os,traceback
from pathlib import Path
if os.getenv('MRELAY_ROWS_WINDOW')!='1':raise RuntimeError('Disposable window required')
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
from MRelay.automation import modeling_plan as mp,desktop_ops
ctx=bpy.context
def run(tool,**kw):
    r=mp.step(ctx,tool,**kw)
    assert r['passed'],r
    return r['operation']
def steps():
    MRelay.register()
    win=ctx.window_manager.windows[0]
    area=next(a for a in win.screen.areas if a.type=='VIEW_3D')
    reg=next(r for r in area.regions if r.type=='WINDOW')
    sp=area.spaces.active
    def scope():return ctx.temp_override(window=win,screen=win.screen,area=area,region=next(r for r in area.regions if r.type=='WINDOW'))
    with scope():
        run('hud_label',text='MRelay',duration=.4)
        assert bpy.ops.mrelay.inspect_hud('INVOKE_DEFAULT')=={'RUNNING_MODAL'}
        assert desktop_ops._hud
        run('editor',mode='tool',value='builtin.move')
        assert ctx.workspace.tools.from_space_view3d_mode('OBJECT').idname=='builtin.move'
        print('ROWS 180 195',flush=True)
        count=len(bpy.data.objects)
        assert run('transient_wire',mode='mirror',target='Cube',duration=.2)['edges']==12
        assert len(bpy.data.objects)==count
        orig=sp.show_region_ui,sp.show_region_toolbar
        run('view',action='sidebar')
        run('view',action='toolbar')
    yield .5
    with scope():
        assert (sp.show_region_ui,sp.show_region_toolbar)==tuple(not v for v in orig)
        print('ROWS 225 228',flush=True)
        bpy.ops.mrelay.inspect_hud('INVOKE_DEFAULT')
        assert not desktop_ops._hud
        col=ctx.collection
        col.asset_mark()
        result=run('managed_thumbnail',label=col.name)
        assert min(result['size'])>32 and col.preview
        print('ROWS 236',flush=True)
        run('viewport_toggle',feature='assets')
        print('SHELF EVENT',flush=True)
        x,y=int(reg.x+reg.width/2),int(reg.y+reg.height/2)
        assert 'RUNNING_MODAL' in bpy.ops.mrelay.surface_draw('INVOKE_DEFAULT')
        before=len(bpy.data.curves)
        for kind,value,dx in [('LEFTMOUSE','PRESS',-10),('MOUSEMOVE','NOTHING',0),('MOUSEMOVE','NOTHING',10),('LEFTMOUSE','RELEASE',10)]:
            win.event_simulate(type=kind,value=value,x=x+dx,y=y)
    yield .5
    with scope():
        assert len(bpy.data.curves)>before
        print('ROWS 208',flush=True)
        area.ui_type='UV'
    yield .3
    with scope():
        run('editor',mode='uv')
        assert area.ui_type=='UV'
        print('ROWS 239',flush=True)
        area.ui_type='ASSETS'
    yield .7
    with scope():
        print('ASSET',area.ui_type,flush=True)
        sp=area.spaces.active
        state=sp.show_region_tool_props
        run('viewport_toggle',feature='assets')
        print('REGION',state,sp.show_region_tool_props,flush=True)
        if sp.params:
            run('browser_slot',action='store',index=5)
            sp.params.filter_search='Test'
            run('browser_slot',action='zoom',step=-1)
            run('browser_slot',action='recall',index=5)
            assert sp.params.filter_search!='Test'
            print('ROWS 89 124',flush=True)
            run('library_method',method='APPEND')
            assert sp.params.import_method=='APPEND'
            print('ROWS 190',flush=True)
    yield .3
    with scope():
        assert sp.show_region_tool_props!=state
        print('ROWS 214',flush=True)
    print('WINDOW PASS',flush=True)
it=steps()
def step():
    try:return next(it)
    except StopIteration:pass
    except Exception:traceback.print_exc()
    bpy.ops.wm.quit_blender()
    return None
bpy.app.timers.register(step,first_interval=1)
