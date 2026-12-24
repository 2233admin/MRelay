from pathlib import Path
import tempfile,bpy,sys,time,json
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay as m
from MRelay import scheduling as s
m.register()
wm=bpy.context.window_manager
def finish():
    if bpy.app.timers.is_registered(m.studio.tick):bpy.app.timers.unregister(m.studio.tick)
    for i in range(400):
        if m.studio.tick() is None:break
        time.sleep(.1)
    assert wm.mr_studio.proposal,wm.mr_studio.status
    return json.loads(wm.mr_studio.proposal)
try:
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        wm.mrelay.root=d
        wm.mr_studio.team=True
        wm.mr_studio.demo=True
        wm.mr_studio.speed='2'
        cfg=wm.mr_schedule
        now=time.time()
        for rule in [s.m.DailySchedule("10:05"),s.m.WeeklySchedule((1,),"12:30"),s.m.OnceSchedule(s.datetime.fromtimestamp(now+3600,s.resolve_tzinfo(s.zone)).replace(tzinfo=None).isoformat(timespec='minutes'))]:
            due=s.next_fire_at(rule,s.zone,strictly_after=now)
            assert due>now
        bpy.ops.mesh.primitive_cube_add()
        key=s.save(root,s.m.IntervalSchedule(5,now+60),'使用当前选区作为主体，不新建物体。环绕 120 帧，35mm。',now=now)
        assert s.take(root,now) is None
        s.fire(bpy.context,now=now+61)
        assert s.take(root,now+61) is None
        assert wm.mr_studio.busy
        first=wm.mr_studio.session_id
        wm.mr_run.queued='@摄影：只把镜头改成 50mm'
        p=finish()
        assert p['model']['source']=='selection'
        assert p['team'] and p['demo'] and p['speed']=='2' and p['recipient']=='camera'
        m.automation.validate(p)
        assert all(p['opinions'][r] for r in ('model','camera','light','review')),p
        second=wm.mr_studio.session_id
        assert second!=first and not wm.mr_run.queued and not wm.mr_studio.busy
        assert p['camera']['lens']==50,p
        m.studio.start(bpy.context,'plan',revision='镜头改成 85mm，时长 48 帧')
        assert not wm.mr_studio.proposal
        updated=finish()
        assert updated['model']==p['model'] and updated['camera']['lens']==85 and updated['camera']['frames']==48,updated
        last=wm.mr_studio.session_id
        for current,parent in ((first,''),(second,first),(last,second)):
            session=root/'sessions'/current
            assert json.loads((session/'request.json').read_text(encoding='utf8'))['parent']==parent
            assert json.loads((session/'state.json').read_text(encoding='utf8'))['status']=='done'
        assert bpy.ops.mrelay.production(action='history')=={'FINISHED'}
        assert len(json.loads(wm.mr_run.history))==3
        wm.mr_studio.speed='0.5'
        m.automation.restore(bpy.context,second)
        assert wm.mr_studio.speed=='2' and wm.mr_studio.recipient=='camera'
        m.automation.restore(bpy.context,last)
        assert wm.mr_studio.speed=='0.5'
        print('REVISION_SCHEDULE_PASS')
finally:m.unregister()

