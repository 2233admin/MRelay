import bpy,json,sys,tempfile,subprocess
from pathlib import Path
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'tools'))
import MRelay as mr
from MRelay.automation import viewer

if '--' in sys.argv and sys.argv[sys.argv.index('--')+1]=='viewer':
    v=viewer.Viewer(sys.argv[-1])
    v.show(0)
    before=len(bpy.context.scene.objects)
    v.show(1)
    assert len(bpy.context.scene.objects)>before
    v.show(len(v.frames)-1)
    assert bpy.context.scene.camera
    v.show(0)
    assert len(bpy.context.scene.objects)==before
    print('VIEWER_PASS')
else:
    mr.register()
    ctx=bpy.context
    wm=ctx.window_manager
    a=mr.automation
    with tempfile.TemporaryDirectory() as d:
        wm.mrelay.root=d
        wm.mr_studio.team=wm.mr_studio.demo=True
        wm.mr_studio.speed='4'
        wm.mr_run.isolated=True
        wm.mr_run.usd=wm.mr_run.preview=False
        part=dict(shape='box',position=[0,0,0],rotation=[0,0,0],size=[1,2,3],color=[.1,.2,.3])
        plan=dict(model=dict(source='create',parts=[part]),camera=dict(lens=50,motion='orbit',frames=24,direction='forward'),light=dict(lighting='soft'),review=dict(decision='ready',reason=''))
        job=a.start(ctx,plan,False)
        bus=job['stage'].bus
        t=[bus.now()]
        bus._clock=lambda:t[0]
        for _ in range(20):
            if not a.active:break
            t[0]+=3
            a.step(ctx)
        assert not a.active
        assert len(job['snapshots'])==1+len(job['steps']),job.get('replay_error')
        original=ctx.scene,tuple(bpy.data.objects),tuple(bpy.data.scenes)
        sub=subprocess.run([bpy.app.binary_path,'-b','--factory-startup','--disable-autoexec','--python-exit-code','1','--python',__file__,'--','viewer',str(job['folder']/'replay')],capture_output=True,timeout=60)
        assert b'VIEWER_PASS' in sub.stdout,(sub.stdout,sub.stderr)
        assert original==(ctx.scene,tuple(bpy.data.objects),tuple(bpy.data.scenes))
    mr.unregister()
    print('REPLAY_PASS')
