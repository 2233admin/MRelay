# SPDX-License-Identifier: GPL-3.0-only
"""Run in Blender factory background mode. No network or model service required."""
import bpy
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay as m


def run(action,**kwargs):
    assert bpy.ops.mrelay.production(action=action,**kwargs)=={'FINISHED'},action


def test_run():
    ctx=bpy.context
    a=m.automation
    wm=ctx.window_manager
    cfg,st=wm.mr_run,wm.mr_studio
    solid=dict(shape='box',position=[0,0,0],rotation=[0,0,0],size=[1,2,3],color=[.1,.2,.3])
    plan=dict(model=dict(source='create',parts=[solid,dict(solid,shape='torus',position=[0,0,3])]),
              camera=dict(lens=50,motion='orbit',frames=24,direction='forward'),
              light=dict(lighting='soft'),review=dict(decision='ready',reason=''))
    with tempfile.TemporaryDirectory() as temp:
        wm.mrelay.root=temp
        cfg.preview=cfg.usd=cfg.isolated=True
        original=ctx.scene
        original.cursor.location=(2,3,4)
        st.brief=ctx.scene.name
        st.origin=original.name
        st.proposal=json.dumps(plan)
        run('start')
        j=a.active
        assert not st.proposal and j['index']==0 and original!=ctx.scene
        ctx.scene.render.resolution_x=ctx.scene.render.resolution_y=32
        ctx.scene.cycles.samples=1
        ctx.scene.cycles.use_denoising=False
        a.step(ctx)
        assert j['index']==1 and len(j['objects'])==2 and len(ctx.selected_objects)==2
        assert tuple(j['objects'][0].location)==(2,3,4)
        run('pause')
        a.step(ctx)
        assert j['index']==1
        run('pause')
        def revise(context,mode,revision):
            assert mode=='plan' and '建模' in revision and ctx.scene.name in revision
            assert json.loads(st.proposal)==plan
            st.origin=ctx.scene.name
            st.selected=json.dumps(a.current_names(ctx))
            st.proposal=''
            st.busy=1
        key=a.review_key(ctx)
        run('feedback')
        assert a.reviews.feedback_is_open(key)
        a.step(ctx)
        assert j['paused'] and j['index']==1
        cfg.change=ctx.scene.name
        assert a.reviews.feedback_for(key)==cfg.change
        with patch.object(a.studio,'start',revise):
            run('revise')
        a.step(ctx)
        assert j['paused'] and j['awaiting'] and j['index']==1
        assert not a.reviews.feedback_for(key)
        run('feedback')
        cfg.change=ctx.scene.name
        run('queue')
        assert ctx.scene.name in cfg.queued
        cfg.queued=''
        updated=dict(plan,model=dict(source='create',parts=[solid]),camera=dict(plan['camera'],frames=32))
        st.proposal=json.dumps(updated)
        st.busy=0
        a.step(ctx)
        assert j['index']==1
        run('start')
        assert j['revision']==2 and j['plan']['model']==plan['model'] and not j['paused']
        while a.active:a.step(ctx)
        assert len(j['files'])==2 and all(Path(f).is_file() for f in j['files'])
        assert len([o for o in ctx.scene.objects if o.type=='MESH'])==2
        assert not ctx.scene.mr_native_demo.steps and ctx.scene.camera and ctx.scene.frame_end>=32
        assert cfg.progress==1
        assert json.loads((j['folder']/'run.json').read_text(encoding='utf8'))['revision']==2
        ctx.window.scene=original
        selected=dict(plan,model=dict(source='selection',parts=[]),
                      camera=dict(plan['camera'],motion='keep'),light=dict(lighting='keep'))
        cfg.preview=cfg.usd=cfg.isolated=False
        key='a'*32
        folder=Path(temp)/'sessions'/key
        folder.mkdir(parents=True)
        (folder/'request.json').write_text(json.dumps(dict(brief=original.name)),encoding='utf8')
        (folder/'state.json').write_text(json.dumps(dict(plan=selected)),encoding='utf8')
        cfg.search=original.name
        run('history')
        assert json.loads(cfg.history)[0][0]==key
        run('restore',key=key)
        assert st.session_id==key and json.loads(st.proposal)==selected
        before=set(ctx.scene.objects)
        run('start')
        assert a.active['steps']==['建模','复核']
        while a.active:a.step(ctx)
        assert set(ctx.scene.objects)==before
        try:
            a.start(ctx,dict(selected,model=dict(source='unsupported',parts=[])))
            raise AssertionError('unsupported accepted')
        except ValueError:
            pass
        # The real DemoBus with a deterministic clock, no artificial background window.
        events=[]
        def capture(event):
            return lambda context,job,role:events.append((event,role,job['index']))
        a.hooks.update({name:capture(name) for name in ('start','before','after','end')})
        st.team=st.demo=True
        st.speed='STEP'
        p=dict(selected,team=True,demo=True,speed='STEP',skill='',recipient='all',opinions={})
        j=a.start(ctx,p,animate=False)
        seq=j['stage']
        clock=[seq.bus.now()]
        seq.bus._clock=lambda:clock[0]
        assert len(seq.bus.tracks())==2
        clock[0]+=3
        a.step(ctx)
        assert not j['index'] and seq.get('建模').waiting=='approve'
        seq.key('复核','pause')
        assert seq.get('复核').paused and not seq.get('建模').paused
        seq.mouse('LEFTMOUSE',True)
        seq.key('建模','approve')
        a.step(ctx)
        assert j['index']==0
        seq.mouse('LEFTMOUSE',False)
        clock[0]+=1.99
        a.step(ctx)
        assert j['index']==0
        clock[0]+=.02
        a.step(ctx)
        assert j['index']==1 and len(ctx.scene.mr_native_demo.steps)==1
        st.speed='4'
        clock[0]+=3
        a.step(ctx)
        assert j['index']==1 and seq.get('复核').speed==4
        assert json.loads((folder/'request.json').read_text(encoding='utf8'))['speed']=='4'
        seq.key('复核','pause')
        assert seq.key('复核','take')=='now'
        a.step(ctx)
        assert j['index']==1
        assert seq.key('复核','return')
        seq.key('复核','take')
        seq.key('复核','done')
        a.step(ctx)
        assert not a.active and j['outcome']=='finished'
        assert [e[0] for e in events]==['start','before','after','before','after','end']
        assert seq.get('复核').results[0].by_user
        a.start(ctx,p,animate=False)
        a.stop(ctx,'停止')
        assert not a.active and events[-1][0]=='end'
        print('RUN_PASS',cfg.status)


if __name__=='__main__':
    m.register()
    try:
        test_run()
    finally:
        m.unregister()
