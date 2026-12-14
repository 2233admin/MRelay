"""Run with the local model active. --mesh also requires the local image service."""
import bpy,time,sys,json,tempfile,threading
from pathlib import Path
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base))
import MRelay as m
m.register()
s=m.studio
ctx=bpy.context
wm=ctx.window_manager
def execute(mode):
    s.start(ctx,mode)
    bpy.app.timers.unregister(s.tick)
    for i in range(900):
        if s.tick() is None: break
        time.sleep(.25)
    print(wm.mr_studio.status)
    if wm.mr_studio.status.startswith('失败'):raise RuntimeError(wm.mr_studio.status)
try:
    with tempfile.TemporaryDirectory() as root:
        from MRelay.production.local_worker import save_state
        state=Path(root)/'state.json'
        save_state(state,{'step':1})
        with state.open('rb') as reader:
            release=threading.Timer(.09,reader.close)
            release.start()
            try:
                save_state(state,{'step':2})
            finally:
                release.join()
        assert json.loads(state.read_text(encoding='utf8'))=={'step':2}
        assert not list(Path(root).glob('*.tmp'))
        print('REPLACE_WHILE_READING_PASS')
        wm.mrelay.root=root
        assert wm.mr_studio.brief==''
        assert not wm.mr_studio.team and not wm.mr_studio.demo and wm.mr_studio.speed=='1'
        assert '摄影角色' in s.role_message('all','@摄影：现在的机位合适吗？')
        assert bpy.ops.mrelay.studio(action='plan')=={'CANCELLED'}
        bpy.ops.mesh.primitive_cube_add()
        before=set(ctx.scene.objects)
        wm.mr_studio.brief='使用当前选中的网格作为主体，不要新增几何。用 35mm 摄影机环绕拍摄 120 帧。'
        execute('plan')
        p=json.loads(wm.mr_studio.proposal)
        m.automation.validate(p)
        print('PLAN',p)
        assert p['model']['source']=='selection'
        assert not p['team'] and not p['opinions']
        assert p['camera']['motion']=='orbit' and p['camera']['frames']==120 and p['camera']['lens']==35
        assert set(ctx.scene.objects)==before
        assert bpy.ops.mrelay.studio(action='apply')=={'CANCELLED'}
        wm.mr_studio.speed='STEP'
        f=Path(root)/'sessions'/wm.mr_studio.session_id/'request.json'
        assert json.loads(f.read_text(encoding='utf8'))['speed']=='STEP'
        assert json.loads(f.with_name('state.json').read_text(encoding='utf8'))['plan']['speed']=='STEP'
        assert json.loads(wm.mr_studio.proposal)['speed']=='STEP'
        print('AGENTS_PASS')
        if '--mesh' in sys.argv:
            wm.mr_studio.source=str(base/'tests'/'fixtures'/'MRelay-Reference.png')
            wm.mr_studio.steps=12
            wm.mr_studio.resolution=128
            execute('mesh')
            assert bpy.ops.mrelay.action(action='separate')=={'FINISHED'}
            faces=sum(len(o.data.polygons) for o in ctx.scene.objects if o.type=='MESH')
            assert faces>100
            print('MESH_PASS',faces)
finally:m.unregister()
