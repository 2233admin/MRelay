import bpy,sys,time,traceback
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[1]/'tools'))
assert (root.parents[1]/'src/mrelay/infheart/native/mcp/rust.py').is_file()
import MRelay
from MRelay import mcp
from MRelay.mcp import rust
n=rust.NAME
def log(*a):
    print(*a,flush=True)
def run():
    MRelay.register()
    import tempfile,json
    ctx=bpy.context
    wm=ctx.window_manager
    a=MRelay.automation
    root=Path(tempfile.mkdtemp())
    log(root)
    wm.mrelay.root=str(root)
    mcp.base=root
    wm.mr_run.rust_launch=True
    parts=[dict(shape=k,position=[i*3,0,0],rotation=[0,0,15],size=[1,2,3],color=[.1,.2,.3]) for i,k in enumerate(('box','sphere','cone','cylinder','torus'))]
    plan=dict(model=dict(source='create',parts=parts),camera=dict(lens=50,motion='orbit',frames=24,direction='forward'),light=dict(lighting='soft'),review=dict(decision='ready',reason=''))
    cfg,st=wm.mr_run,wm.mr_studio
    cfg.isolated=cfg.preview=True
    cfg.rust_ao=cfg.rust_glb=True
    cfg.usd=True
    cfg.gap=.4
    st.origin=ctx.scene.name
    st.proposal=json.dumps(plan)
    a.approve(ctx)
    j=a.active
    ctx.scene.render.resolution_x=512
    ctx.scene.render.resolution_y=320
    ctx.scene.cycles.samples=8
    ctx.scene.cycles.use_denoising=False
    started=time.monotonic()
    count=0
    while a.active:
        count+=1
        if j.get('render_entry') and not j.get('pause_test'):
            j['pause_test']=True
            j['paused']=True
        if j['paused'] and j.get('render_entry',{}).get('status')=='done':
            log('Paused worker completed')
            j['paused']=False
        if j['paused'] and not j.get('render_entry'):j['paused']=False
        if count%30==0:log(cfg.status,j['paused'],j['awaiting'],mcp.busy,bpy.app.timers.is_registered(a.tick),j.get('stage'))
        if time.monotonic()-started>150:raise TimeoutError()
        yield .1
    log(cfg.status,j['events'],j['files'])
    log(mcp.results.get(n,'')[:500])
    assert j['outcome']=='finished'
    assert len(j['objects'])==5
    for ob in j['objects']:
        assert all(abs(x-y)<.001 for x,y in zip(ob.dimensions,[1,2,3])),(ob.name,ob.dimensions)
    assert '0 error(s)' in j['mesh_summary']
    assert j['render_entry']['status']=='done'
    from MRelay.delivery import packages
    from MRelay import relay
    assert '--factory-startup' in j['client'].args
    assert 'GLB' in cfg.receipt and 'USD' in cfg.receipt
    entries=relay.jobs(root)
    assert {packages.source(root,e).suffix for e in entries if e['status']=='done'}=={'.jpg','.glb','.png'}
    assert packages.source(root,j['render_entry']).read_bytes()==(j['folder']/'preview.png').read_bytes()
    assert all(Path(f).is_file() for f in j['files'])
    assert len(list(j['folder'].glob('ao-*.png')))==5
    assert (j['folder']/'model.glb').read_bytes()[:4]==b'glTF'
    assert all(ob.data.uv_layers for ob in j['objects'])
    assert not any(not ob.active_material for ob in j['objects'])
    cfg.usd=cfg.isolated=False
    plan['model']=dict(source='selection',parts=[])
    plan['camera']['motion']='keep'
    plan['light']['lighting']='keep'
    j=a.start(ctx,plan)
    while a.active and not j.get('render_entry'):
        if time.monotonic()-started>180:raise TimeoutError()
        yield .1
    assert a.active
    a.stop(ctx,'已停止')
    yield .5
    while n in mcp.busy:yield .1
    log('Cancel',j['render_entry']['status'],mcp.results[n][:110])
    assert j['render_entry']['status']=='cancelled'
    cfg.preview=cfg.rust_glb=cfg.rust_ao=False
    cfg.rust_uv=True
    repeated=[dict(parts[1],position=[i*3,0,0],color=[i%2,0,0]) for i in range(10)]
    job=a.start(ctx,dict(plan,model=dict(source='create',parts=repeated)))
    while a.active:
        if time.monotonic()-started>200:raise TimeoutError()
        yield .1
    assert job['outcome']=='finished',cfg.status
    assert 'fallback' in job and len({ob.data for ob in job['objects']})==10
    assert all(ob.data.uv_layers and ob.active_material.diffuse_color[0]==i%2 for i,ob in enumerate(job['objects']))
    print('REPEATED_MESH_PASS',flush=True)
    mcp.disconnect(n)
    mcp.connect(n,False,clean_worker=False)
    assert "--factory-startup" not in mcp.servers[n].args
    while n in mcp.busy:yield .05
    cfg.preview=False
    j=a.start(ctx,plan)
    while a.active:
        if time.monotonic()-started>200:raise TimeoutError()
        yield .1
    assert j['outcome']=='finished',cfg.status
    assert [x['tool'] for x in j['audit']]==['batch','look','look']
    log('Read-only',j['visual'])
    mcp.disconnect(n)
    MRelay.unregister()
    log('DONE')
it=run()
def tick():
    try:return next(it)
    except StopIteration:pass
    except Exception:log(traceback.format_exc())
    mcp.shutdown()
    bpy.ops.wm.quit_blender()
bpy.app.timers.register(tick,first_interval=.6)
