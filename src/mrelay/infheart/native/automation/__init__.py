# SPDX-License-Identifier: GPL-3.0-only
"""Approved, interruptible production sequence. bpy calls only occur on the UI thread."""
import bpy,json,time,uuid,traceback,hashlib
from pathlib import Path
from bpy.props import IntProperty, StringProperty, BoolProperty, PointerProperty, FloatProperty
from .. import crew,studio,modeling,shots,usd_io,project
from . import stage, handoff, native

hooks={}

def notify(event,ctx,job,role=''):
    callback=hooks.get(event)
    if callback:
        try:callback(ctx,job,role)
        except Exception as exc:
            traceback.print_exc()
            job['events'].append({'time':time.time(),'message':'回放记录失败 · '+str(exc)[:120]})

# InfHeartOS / Tripo, src/studio/agent/ui/plan_state.py (GPL-3.0-only), class unchanged.
class PlanInteractionState:
    """Feedback draft and inline-editor visibility for waiting Plan blocks."""

    def __init__(self) -> None:
        self._live_blocks: dict[str, int] = {}
        self._feedback: dict[tuple[str, int], str] = {}
        self._feedback_open: set[tuple[str, int]] = set()

    @staticmethod
    def block_key(session_id: str, block_uid: int) -> tuple[str, int]:
        return str(session_id), int(block_uid)

    def sync_block(self, session_id: str, block_uid: int) -> None:
        """Keep one active state set per session, pruning a resolved old block."""

        session_id = str(session_id)
        block_uid = int(block_uid)
        if self._live_blocks.get(session_id) == block_uid:
            return
        self.clear_session(session_id)
        self._live_blocks[session_id] = block_uid

    def session_ids(self) -> set[str]:
        return set(self._live_blocks)

    def clear_session(self, session_id: str) -> None:
        session_id = str(session_id)
        self._live_blocks.pop(session_id, None)
        for key in tuple(self._feedback):
            if key[0] == session_id:
                self._feedback.pop(key, None)
        self._feedback_open = {
            key for key in self._feedback_open if key[0] != session_id
        }

    def feedback_for(self, key: tuple[str, int]) -> str:
        return self._feedback.get(key, "")

    def set_feedback(self, key: tuple[str, int], text: str) -> None:
        self._feedback[key] = str(text)

    def feedback_is_open(self, key: tuple[str, int]) -> bool:
        return key in self._feedback_open

    def open_feedback(self, key: tuple[str, int]) -> None:
        self._feedback_open.add(key)

    def close_feedback(self, key: tuple[str, int]) -> None:
        self._feedback_open.discard(key)



reviews=PlanInteractionState()

from . import geometry_gate, hard_surface, reference_character
active=None
STEPS=('建模','灯光','摄影','复核','导出','预览')

def redraw():
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type=='VIEW_3D': a.tag_redraw()

class MRRun(bpy.types.PropertyGroup):
    approvals: StringProperty(options={'SKIP_SAVE'})
    clean_worker: BoolProperty(name='快速预览（后台跳过用户插件）',default=True)
    receipt: StringProperty(options={'SKIP_SAVE'})
    mesh_gate: BoolProperty(name='启用几何门禁 · <12K 三角形', default=False)
    mesh_closed: BoolProperty(name='要求封闭网格', default=True)
    result_id: StringProperty(options={'SKIP_SAVE'})
    result_outcome: StringProperty(options={'SKIP_SAVE'})
    rust_launch: BoolProperty(name='批准时启动本机 Rust（允许编辑）',options={'SKIP_SAVE'})
    rust_texture: StringProperty(name='首件 Poly Haven 纹理 ID',options={'SKIP_SAVE'},maxlen=128)
    rust_uv: BoolProperty(name='新模型 · 智能 UV')
    rust_ao: BoolProperty(name='逐件烘焙 AO（含 UV）')
    rust_glb: BoolProperty(name='额外交付 GLB')
    use_rust: BoolProperty(name='使用已连接的 Rust 执行与复核',default=True)
    gap: FloatProperty(name='间隔（秒）',default=1.8,min=.4,max=20)
    usd: BoolProperty(name='导出 USD',default=True)
    preview: BoolProperty(name='渲染 PNG',default=False)
    isolated: BoolProperty(name='在新场景制作',default=False)
    status: StringProperty()
    destination: StringProperty()
    change: StringProperty(name='修改意见',maxlen=501,update=lambda self,ctx: save_draft(ctx))
    last: StringProperty()
    queued: StringProperty()
    history: StringProperty()
    show_history: BoolProperty(default=False)
    details: BoolProperty(name='部件明细',default=True)
    search: StringProperty(name='检索')
    progress: FloatProperty(subtype='FACTOR',min=0,max=1)

def log(job,msg):
    job['events'].append({'time':time.time(),'message':msg})
    data={k:job[k] for k in ('plan','steps','index','events','scene','files','revision','brief')}
    data['mesh_gate']=job.get('mesh_gate',False)
    data['mesh_closed']=job.get('mesh_closed',True)
    if 'geometry' in job:data['geometry']=job['geometry']
    if 'verification' in job:data['verification']=job['verification']
    if job.get('recording') and job['plan'].get('assignments'):
        data['checkpoint'] = dict(objects=[o.name for o in job['objects']], partial=job.get('partial',{}),
            origin=job.get('assembly_origin'), frames=len(job['snapshots']), manual=job.get('manual_roles',[]),
            outcome=job.get('outcome',''), speed=job['stage'].speed if job.get('stage') else '1')
    if 'client' in job:
        data['rust']={key:job[key] for key in ('write','uv','ao','glb','texture')}
    tmp=job['folder']/'state.tmp'
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    tmp.replace(job['folder']/'run.json')

def signal(ctx,role,msg,obj=None):
    try:
        from .. import interaction
        interaction.cue(ctx,role,msg,obj)
    except ImportError: pass
    except Exception: traceback.print_exc()


def validate(plan):
    if (not isinstance(plan,dict) or not set(crew.ROLES).issubset(plan)
            or set(plan)-set(crew.ROLES)-{'opinions','team','demo','speed','recipient','skill','assignments','object_work'}):
        raise ValueError('计划结构不完整')
    for role in crew.ROLES:
        crew.validate(role,plan[role])
    crew.validate_assignments(plan)
    crew.validate_work(plan)
    if plan['model']['source']=='unsupported':
        raise ValueError('当前工具无法完成此请求，请修改计划')


def schedule(plan,usd,preview,done=()):
    pending=[r['agent_name'] for r in plan.get('assignments') or plan.get('object_work',[])] or ['建模']
    if plan['light']['lighting']!='keep':pending.append('灯光')
    if plan['camera']['motion']!='keep':pending.append('摄影')
    pending.append('复核')
    if usd:pending.append('导出')
    if preview:pending.append('预览')
    return list(done)+[s for s in pending if s not in done]


def current_names(ctx):
    return sorted(o.name for o in ctx.selected_objects if ctx.scene.objects.get(o.name)==o)


def start(ctx,plan,animate=True):
    global active
    if active:raise ValueError('已有制作任务')
    from .transport import player
    if player.preview:raise ValueError('请先返回制作场景')
    validate(plan)
    crew.validate_work(plan,current_names(ctx))
    if ctx.mode!='OBJECT':raise ValueError('请先回到物体模式')
    cfg=ctx.window_manager.mr_run
    st=ctx.window_manager.mr_studio
    current=ctx.scene
    if plan.get('object_work') and cfg.isolated:
        raise ValueError('选区修改需要当前场景，请取消在新场景制作')
    selected=list(ctx.selected_objects) if plan['model']['source']=='selection' else []
    if plan['model']['source']=='selection':
        shots._bounds(ctx)
        if cfg.isolated and any(o.parent and not o.parent.select_get() for o in selected):
            raise ValueError('请同时选择父级，或取消新建场景')
    if cfg.preview and plan['camera']['motion']=='keep' and not current.camera:
        raise ValueError('当前场景无相机，请关闭预览或先规划镜头')
    root=project(ctx.window_manager.mrelay)
    connection={'root':root}
    native.attach(ctx,connection)
    if 'client' in connection:
        native.check(ctx,connection)
    folder=root/'runs'/uuid.uuid4().hex
    folder.mkdir(parents=True)
    steps=schedule(plan,cfg.usd,cfg.preview)
    if cfg.isolated:
        scene=bpy.data.scenes.new('MRelay · '+current.name)
        scene['mr_flow']=current
        scene.render.engine='CYCLES'
        scene.cycles.samples=8
        scene.render.resolution_x,scene.render.resolution_y=960,720
        scene.render.fps=current.render.fps
        scene.render.fps_base=current.render.fps_base
        scene.world=current.world
        scene.cursor.location=current.cursor.location
        scene.frame_end=current.frame_end if plan['camera']['motion']=='keep' else plan['camera']['frames']
        linked=set(selected)
        if plan['camera']['motion']=='keep' and current.camera:linked.add(current.camera)
        if plan['light']['lighting']=='keep':linked.update(o for o in current.objects if o.type=='LIGHT')
        for ob in linked:scene.collection.objects.link(ob)
        if current.camera in linked:scene.camera=current.camera
        ctx.window.scene=scene
        for ob in linked:ob.select_set(ob in selected)
        if selected:ctx.view_layer.objects.active=selected[0]
    active=dict(production_id=st.session_id,plan=plan,scene=ctx.scene.name,window=ctx.window,folder=folder,steps=steps,index=0,
                events=[],files=[],paused=False,objects=selected,frame=ctx.scene.frame_current,root=root,
                revision=1,awaiting=False,brief=st.brief,usd=cfg.usd,preview=cfg.preview)
    active.update(connection)
    active.update(mesh_gate=cfg.mesh_gate or plan.get('skill') in ('mesh-workflow','bundled/mesh-workflow'),mesh_closed=cfg.mesh_closed)
    active['scene_id']=ctx.scene.session_uid
    cfg.receipt=''
    cfg.result_id = cfg.result_outcome = ''
    cfg.destination=str(folder)
    cfg.status='等待制作'
    cfg.progress=0
    st.status=''
    stage.begin(ctx,active)
    notify('start',ctx,active)
    log(active,'已批准第 1 版')
    if animate and not bpy.app.timers.is_registered(tick):bpy.app.timers.register(tick,first_interval=.35)
    return active


def guard(ctx,job):
    if ctx.scene.name!=job['scene'] or ctx.mode!='OBJECT' or project(ctx.window_manager.mrelay)!=job['root']:
        raise ValueError('请回到原项目、制作场景和物体模式')
    if job['objects'] and set(job['objects'])!=set(ctx.selected_objects):
        raise ValueError('请恢复制作时的选区')


def effective(plan):
    if not active:return plan
    merged=dict(plan)
    done=active['steps'][:active['index']]
    if active['plan'].get('object_work')!=plan.get('object_work'):
        raise ValueError('执行期间不能更换已分配的对象')
    if active['plan'].get('assignments') and (done or active.get('partial')):
        old=active['plan']
        if plan.get('assignments') is None or len(plan['assignments'])!=len(old['assignments']):
            raise ValueError('制作中不能更改分工数量')
        merged['assignments']=[]
        parts=[]
        for i,entry in enumerate(old['assignments']):
            src=old if entry['agent_name'] in done else plan
            row=src['assignments'][i]
            start=len(parts)
            batch=src['model']['parts'][row['start']:row['end']]
            n=active.get("partial",{}).get(row["agent_name"],0)
            if n and (len(batch)<=n or batch[:n]!=old['model']['parts'][entry["start"]:entry["start"]+n]):
                raise ValueError("修订会改动已制作的部件，请保留已完成部分")
            parts.extend(batch)
            merged['assignments'].append(dict(row,start=start,end=len(parts)))
        merged['model']=dict(source='create',parts=parts)
        crew.validate('model',merged['model'])
    for role,key in [('建模','model'),('灯光','light'),('摄影','camera')]:
        if role in done or '复核' in done:merged[key]=active['plan'][key]
    return merged


def _checks(st,plan):
    digest=hashlib.sha256((st.session_id+'|'+st.proposal).encode()).hexdigest()
    done=active['steps'][:active['index']] if active else []
    rows={r['agent_name']:r['task_name'] for r in plan.get('assignments') or plan.get('object_work',[]) if r['agent_name'] not in done}
    if plan['review']['decision']=='check':
        rows['复核提醒']='已阅读并接受复核提醒'
    return {digest+':'+role:label for role,label in rows.items()}


def approve(ctx):
    wm=ctx.window_manager
    st,cfg=wm.mr_studio,wm.mr_run
    if st.busy or cfg.queued or not st.proposal:raise ValueError('请等待最新计划')
    if ctx.scene.name!=st.origin:raise ValueError('请回到申请方案的场景')
    proposal=json.loads(st.proposal)
    validate(proposal)
    plan=effective(proposal)
    if set(_checks(st,plan))-set(cfg.approvals.split('|')):
        raise ValueError('请在详情中确认分工及复核提醒')
    if plan['model']['source']=='selection' and json.loads(st.selected)!=current_names(ctx):
        raise ValueError('请核对原选区')
    if active:
        guard(ctx,active)
        if not active['awaiting']:raise ValueError('无需重复审批')
        if active['preview'] and plan['camera']['motion']=='keep' and not ctx.scene.camera:
            raise ValueError('预览需要活动相机')
        done=active['steps'][:active['index']]
        if not any(name.startswith('建模') for name in done):
            active['objects']=list(ctx.selected_objects) if plan['model']['source']=='selection' else []
            if plan['model']['source']=='selection':shots._bounds(ctx)
        active.update(plan=plan,steps=schedule(plan,active['usd'],active['preview'],done),
                      paused=False,awaiting=False,revision=active['revision']+1)
        stage.begin(ctx,active)
        cfg.status=f"第 {active['revision']} 版已批准 · 继续制作"
        log(active,cfg.status)
    else:
        start(ctx,plan)
    cfg.last=json.dumps(plan,ensure_ascii=False)
    cfg.approvals=''
    st.proposal=st.status=''
    cfg.change=''


def step(ctx):
    global active
    j=active
    cfg=ctx.window_manager.mr_run
    if j is None or j.get('reviewing'):return
    seq=j.get('stage')
    if seq and 'pending' not in j and not (j['paused'] or j['awaiting']):seq.rotate(j)
    if j.get('connecting'):
        if native.NAME in native.mcp.busy:
            cfg.status='正在连接本机 Rust'
            return
        if j['client'].status!='ready':
            raise ValueError(native.mcp.results.get(native.NAME) or 'Rust 启动失败')
        j['connecting']=False
    role=j['steps'][j['index']]
    manual=False
    if seq and 'pending' not in j:
        seq.configure(ctx.window_manager.mr_studio.speed)
        seq.update(j['paused'] or j['awaiting'])
        if not seq.ready(role):return
        manual=seq.user_finished
    if j['paused'] or j['awaiting']:
        if 'pending' in j and role=='预览' and j.get('render_entry',{}).get('status')=='running':
            guard(ctx,j)
            native.advance(ctx,j,role)
            cfg.status='已暂停 · 跟踪已提交的后台预览'
        return
    if manual:
        if ctx.scene.name!=j['scene'] or project(ctx.window_manager.mrelay)!=j['root'] or ctx.mode!='OBJECT':
            raise ValueError('请回到制作场景')
    else:guard(ctx,j)
    p=j['plan']
    scene=ctx.scene
    if 'pending' not in j:
        notify('before',ctx,j,role)
    if role in ('复核','导出','预览') and 'pending' not in j:
        geometry_gate.enforce(ctx,j)
    if not manual and role.startswith('建模') and p['model']['source']=='create':
        j.setdefault('assembly_origin',tuple(scene.cursor.location))
    if not manual and not native.advance(ctx,j,role):
        return
    share=next((r for r in p.get('object_work',[]) if r['agent_name']==role),None)
    if manual:
        j.setdefault('manual_roles',[]).append(role)
        if role.startswith('建模'):
            if share:
                for ob in list(ctx.selected_objects):ob.select_set(False)
                for ob in j['objects']:ob.select_set(True)
            elif p.get('assignments'):
                added=[o for o in ctx.selected_objects if o not in j['objects']]
                if not added:raise ValueError('请选中本次完成的新主体')
                j['objects'].extend(added)
                for ob in j['objects']:ob.select_set(True)
            else:j['objects']=list(ctx.selected_objects)
            ctx.view_layer.update()
            center,radius=shots._bounds(ctx)
            j.update(center=center,radius=radius)
        elif role=='摄影':
            j['camera']=scene.camera
        if not role.startswith('建模'):
            for item in list(ctx.selected_objects):item.select_set(False)
            for item in j['objects']:item.select_set(True)
            ctx.view_layer.objects.active=j['objects'][0]
        obj=scene.camera if role=='摄影' else j['objects'][0]
        msg='已由用户完成'
    elif share:
        obj,msg=handoff.apply_share(ctx,j,share)
        j['center'],j['radius']=shots._bounds(ctx)
    elif role.startswith('建模'):
        m=p['model']
        assignment=next((r for r in p.get('assignments',[]) if r['agent_name']==role),None)
        if assignment:
            origin=j['assembly_origin']
            count=j.get('partial',{}).get(role,0)
            batch=m['parts'][assignment['start']+count:assignment['end']]
            created=modeling.generate(ctx,batch[:1] if seq else batch,origin=origin)
            for i,ob in enumerate(created,count+1):
                ob.name=f"{role} · {assignment['task_name'][:12]} · {i:02d}"
                ob['mrelay_agent']=assignment['agent_id']
            j['objects'].extend(created)
            for ob in j['objects']:ob.select_set(True)
        elif m['source']=='create' and not j['objects']:
            j['objects']=modeling.generate(ctx,m['parts'])
        ctx.view_layer.update()
        center,radius=shots._bounds(ctx)
        j.update(center=center,radius=radius)
        obj=created[0] if assignment else j['objects'][0]
        # Keep pending teammates' targets on screen as each batch arrives.
        if assignment:
            from mathutils import Vector
            from math import hypot
            bounds=[(Vector(b["position"]),hypot(*b["size"])/2) for b in m["parts"]]
            lo=Vector([min(pt[k]-r for pt,r in bounds) for k in range(3)])
            hi=Vector([max(pt[k]+r for pt,r in bounds) for k in range(3)])
            center=Vector(origin)+(lo+hi)/2
            radius=(hi-lo).length/2
        for a in ctx.screen.areas:
            if a.type=='VIEW_3D':
                v=a.spaces.active
                v.shading.color_type='MATERIAL'
                v.region_3d.view_perspective='PERSP'
                v.region_3d.view_location=center
                v.region_3d.view_distance=radius*3.3
        msg=(f'已交接 {len(created)} 件 · ' if assignment else '主体 · ')+obj.name
    elif role=='灯光':
        j['lights']=[o.session_uid for o in studio.lights(scene,j['center'],j['radius'],p['light']['lighting'])]
        msg=LIGHTS[p['light']['lighting']]
        obj=next((o for o in scene.objects if o.type=='LIGHT'),j['objects'][0])
    elif role=='摄影':
        if set(ctx.selected_objects)!=set(j['objects']):raise ValueError('选区有变，已停止')
        ca=p['camera']
        opts=scene.mrelay_shots
        opts.lens,opts.frames,opts.reverse=ca['lens'],ca['frames'],ca['direction']=='reverse'
        scene.frame_set(j['frame'])
        obj=shots.create_shot(ctx,ca['motion'])
        j['camera']=obj
        scene.frame_end=max(scene.frame_end,obj['mrelay_end'])
        if not any(m.camera and m.frame==scene.frame_current for m in scene.timeline_markers):
            shots.cut(scene,obj)
        for a in ctx.screen.areas:
            if a.type=='VIEW_3D':
                a.spaces.active.camera=obj
                a.spaces.active.region_3d.view_perspective='CAMERA'
        msg=f"{shots.MODES[ca['motion']]} · {ca['lens']} mm · {ca['frames']} 帧"
    elif role=='复核':
        obj=j['objects'][0]
        if ('camera' in j and scene.camera!=j['camera']) or any(o.name not in scene.objects for o in j['objects']):
            raise ValueError('复核发现相机或主体已变')
        j['checked']=handoff.said(j,handoff.verify(ctx,j))
        msg=f"已核对 {len(j['objects'])} 个对象 · {j['checked']}"
        if j.get('mesh_summary'):log(j,j.get('mesh_label',j['mesh_summary']))
        if j.get('visual'):msg+=' · '+j['visual']
    elif role=='导出':
        if p.get('team'):handoff.verify(ctx,j)
        scoped = j.get('mesh_gate', False)
        if scoped and set(j['objects']) != set(ctx.selected_objects):
            raise ValueError('导出选区与已检查对象不一致')
        path=usd_io.export_usd(ctx,directory=j['folder']/'USD',fmt='usdc',animation=True,selected=scoped)
        j['files'].append(str(path))
        ctx.window_manager.mrelay_usd.source=str(path)
        obj=j['objects'][0]
        msg='已写入 '+path.name
    elif 'render_entry' in j:
        obj=j['objects'][0]
        msg='后台预览已保存 · '+j['visual']
    else:
        path=shots.preview(ctx)
        obj=j['objects'][0]
        j['files'].append(str(path))
        msg='预览已保存'
    if seq:
        track=seq.get(role)
        seq.finish(role,msg,obj)
        if track.index+1<len(track.steps):
            j.setdefault('partial',{})[role]=j.get('partial',{}).get(role,0)+1
            cfg.progress=seq.progress(j)
            seq.rotate(j,after_write=True)
            cfg.status=f"{role} · {j['partial'][role]} 个部件已完成"
            notify('after',ctx,j,role)
            log(j,cfg.status)
            redraw()
            return
    j.get('partial',{}).pop(role,None)
    j['index']+=1
    cfg.progress=seq.progress(j) if seq else j['index']/len(j['steps'])
    cfg.status=role+' · '+msg
    if seq:
        signal(ctx,role,msg,obj)
        ctx.scene.mr_native_demo.show=False
    notify('after',ctx,j,role)
    log(j,cfg.status)
    if j['index']==len(j['steps']):
        cfg.status='制作完成 · '+str(len(j['steps']))+' 步'
        elapsed=time.time()-j['events'][0]['time']
        labels={'png':'PNG','jpg':'JPG','jpeg':'JPG','glb':'GLB','usdc':'USD','usd':'USD','usda':'USD'}
        formats=[labels.get(Path(x).suffix[1:].lower()) for x in j['files']]
        lines=[f"{len(j['objects'])} 个对象 · 用时 {elapsed:.1f} 秒",j.get('mesh_label'),j.get('visual'),j.get('checked')]
        if any(formats):
            for group in (('PNG','JPG'),('GLB','USD')):
                lines.append('   ·   '.join(f'{k} × {formats.count(k)}' for k in group if k in formats))
        cfg.receipt='\n'.join(filter(None,lines))
        j['outcome']='finished'
        cfg.result_id = j['production_id']
        cfg.result_outcome = j['outcome']
        notify('end',ctx,j)
        log(j,cfg.status)
        active=None
    redraw()

def stop(ctx,reason):
    global active
    j,active=active,None
    ctx.window_manager.mr_run.status=reason
    if j:
        try:native.cancel(j,reason)
        except Exception:traceback.print_exc()
        j['outcome']='stopped'
        ctx.window_manager.mr_run.result_id = j['production_id']
        ctx.window_manager.mr_run.result_outcome = j['outcome']
        notify('end',ctx,j)
        ctx.window_manager.mr_run.queued=''
        ctx.window_manager.mr_studio.proposal=''
        log(j,reason)
    redraw()

def tick():
    if not active:return None
    if not active.get('stage') and (active['paused'] or active['awaiting']) and 'pending' not in active:return .4
    ctx=bpy.context
    try:
        w=active['window']
        a=next(a for a in w.screen.areas if a.type=='VIEW_3D')
        region=next(r for r in a.regions if r.type=='WINDOW')
        with ctx.temp_override(window=w,area=a,region=region):step(ctx)
        if active:
            if 'pending' in active or active.get('connecting'):return .04
            if active.get('stage'):
                redraw()
                return 1/30
            return ctx.window_manager.mr_run.gap
    except Exception as e:
        traceback.print_exc()
        stop(ctx,'中止 · '+str(e)[:80])
    return None


LIGHTS={'keep':'沿用灯光','soft':'柔光','rim':'轮廓光','day':'日光'}
SHAPES={'box':'长方体','cylinder':'圆柱','cone':'圆锥','torus':'圆环','sphere':'球体'}


def review_key(ctx):
    st=ctx.window_manager.mr_studio
    session=st.session_id or st.origin or ctx.scene.name
    uid=active['revision'] if active else 0
    reviews.sync_block(session,uid)
    return reviews.block_key(session,uid)


def save_draft(ctx):
    if ctx and hasattr(ctx.window_manager,'mr_studio'):
        reviews.set_feedback(review_key(ctx),ctx.window_manager.mr_run.change)


def request_revision(ctx):
    if active and 'pending' in active:raise ValueError('请等当前 Rust 步骤结束再修订')
    wm=ctx.window_manager
    cfg,st=wm.mr_run,wm.mr_studio
    key=review_key(ctx)
    change=reviews.feedback_for(key).strip() or cfg.change.strip()
    if not change:raise ValueError('请填写修改意见')
    if active:
        guard(ctx,active)
        done=active['steps'][:active['index']]
        if done:change+='\n已完成并锁定：'+'、'.join(done)+'。只改未执行部分。'
    if st.busy:
        combined=(cfg.queued+'\n'+change).strip()
        if len(combined)>600:raise ValueError('排队意见累计超过 600 字')
        cfg.queued=combined
    else:
        if active:
            active.update(paused=True,awaiting=True)
            if not st.proposal:
                st.proposal=json.dumps(active['plan'],ensure_ascii=False)
            st.brief=active['brief']
            log(active,'边界暂停 · '+change)
            cfg.status='已暂停 · 等待修订及重新审批'
        if not st.proposal:raise ValueError('请先生成计划')
        try:
            studio.start(ctx,'plan',revision=change)
        except Exception:
            if active:st.proposal=''
            raise
    reviews.set_feedback(key,'')
    reviews.close_feedback(key)
    cfg.change=''
    redraw()


def _read_session(ctx,key):
    if len(key)!=32 or any(c not in '0123456789abcdef' for c in key):raise ValueError('无效计划编号')
    root=project(ctx.window_manager.mrelay)/'sessions'/key
    def read(name):
        path=root/name
        if path.resolve()!=path or path.stat().st_size>262144:raise ValueError('计划文件超限或为链接')
        return json.loads(path.read_text(encoding='utf8'))
    request=read('request.json')
    state=read('state.json')
    plan=state['plan']
    for role in crew.ROLES:crew.validate(role,plan[role])
    if not isinstance(request['brief'],str):raise ValueError('无效需求')
    return request,plan


def history(ctx):
    cfg=ctx.window_manager.mr_run
    base=project(ctx.window_manager.mrelay)/'sessions'
    rows=[]
    for file in sorted(base.glob('*/state.json'),key=lambda f:f.stat().st_mtime,reverse=True):
        try:
            req,plan=_read_session(ctx,file.parent.name)
            text=req['brief']+' '+str(req.get('revision',''))
            if cfg.search.casefold() not in text.casefold():continue
            rows.append([file.parent.name,text.strip()[:50]])
            if len(rows)==20:break
        except (OSError,ValueError,KeyError,TypeError):continue
    cfg.history=json.dumps(rows,ensure_ascii=False)
    cfg.show_history=True


def restore(ctx,key):
    wm=ctx.window_manager
    cfg,st=wm.mr_run,wm.mr_studio
    if active or st.busy:raise ValueError('当前任务尚未结束')
    req,plan=_read_session(ctx,key)
    st.session_id=key
    for prop in ('team','demo','speed','skill','recipient'):
        value=req.get(prop,plan.get(prop))
        if value is not None:setattr(st,prop,value)
    st.brief=req['brief']
    st.origin=ctx.scene.name
    st.selected=json.dumps(current_names(ctx))
    st.proposal=json.dumps(plan,ensure_ascii=False)
    st.status='已恢复计划 · 将使用当前场景和选区'
    cfg.approvals=''
    cfg.change=reviews.feedback_for(review_key(ctx))
    cfg.show_history=False
    cfg.queued=cfg.status=''


class MR_OT_run(bpy.types.Operator):
    bl_idname='mrelay.production'
    bl_label='制作任务'
    action:StringProperty()
    key:StringProperty()

    def execute(self,ctx):
        wm=ctx.window_manager
        st,cfg=wm.mr_studio,wm.mr_run
        try:
            a=self.action
            if a=='start':approve(ctx)
            elif a=='confirm':
                if not st.proposal or self.key not in _checks(st,effective(json.loads(st.proposal))):
                    raise ValueError('计划已变，请重新查看')
                selected=set(filter(None,cfg.approvals.split('|')))
                selected.symmetric_difference_update({self.key})
                cfg.approvals='|'.join(sorted(selected & set(_checks(st,effective(json.loads(st.proposal))))))
            elif a=='pause' and active and not active['awaiting']:
                active['paused']=not active['paused']
                cfg.status='已暂停' if active['paused'] else '继续制作'
                log(active,cfg.status)
            elif a=='stop' and active:stop(ctx,'已停止，保留已完成步骤')
            elif a=='history':history(ctx)
            elif a=='restore':restore(ctx,self.key)
            elif a=='feedback':
                key=review_key(ctx)
                if reviews.feedback_is_open(key):reviews.close_feedback(key)
                else:
                    if active and not active['paused']:
                        active['paused']=True
                        cfg.status='已在步骤之间暂停 · 可提交修改或继续'
                        log(active,cfg.status)
                    reviews.open_feedback(key)
                    cfg.change=reviews.feedback_for(key)
            elif a in {'revise','queue'}:request_revision(ctx)
            elif a=='ask':
                from .. import conversation
                if not cfg.change.strip():raise ValueError('请先填写问题')
                conversation.send(ctx,cfg.change.strip())
                cfg.change=''
                cfg.status='已发至对话 · 计划保持不变'
            elif a=='discard' and not active and not st.busy:
                cfg.approvals=''
                reviews.clear_session(review_key(ctx)[0])
                st.proposal=st.status=cfg.change=cfg.queued=''
            else:raise ValueError('无可用任务')
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}


def button(ui,a,label):
    op=ui.operator('mrelay.production',text=label)
    op.action=a
    return op


def details(ui,ctx,p):
    cfg=ctx.window_manager.mr_run
    model,ca=p['model'],p['camera']
    box=ui.box()
    if active and active['awaiting']:
        box.label(text='修订待审 · 已完成的步骤保持不变')
    if model['source']=='unsupported':
        box.label(text='当前工具无法直接制作，请修订',icon='ERROR')
    elif model['source']=='selection':
        box.label(text='使用当前选区')
        for task in p.get('object_work',[]):
            box.label(text=task['agent_name']+' · '+'、'.join(handoff.LABELS[t] for t in task['tools']))
            box.label(text='、'.join(task['objects']))
        if p.get('object_work'):box.label(text='倒角默认 0.01 m / 3 段，细分默认 1 级')
        for name in current_names(ctx):box.label(text=name)
    else:
        box.prop(cfg,'details',text=f"部件明细 · {len(model['parts'])} 件")
        if cfg.details:
            for index,part in enumerate(model['parts'],1):
                item=box.box()
                item.label(text=str(index)+' · '+SHAPES[part['shape']])
                for key,label in [('size','尺寸'),('position','游标偏移'),('rotation','旋转 °'),('color','RGB')]:
                    item.label(text=label+'  '+' / '.join(f'{v:.5g}' for v in part[key]))
    box.label(text=LIGHTS[p['light']['lighting']])
    if ca['motion']=='keep':box.label(text='沿用相机')
    else:
        direction='反向' if ca['direction']=='reverse' else '正向'
        box.label(text=f"{shots.MODES[ca['motion']]} · {direction} · {ca['lens']} mm · {ca['frames']} 帧")
    review=p['review']
    for role,opinion in p.get('opinions',{}).items():
        if role=='review' or not isinstance(opinion,str):continue
        box.label(text=crew.NAMES.get(role,role)+'意见')
        for i in range(0,min(len(opinion),600),18):box.label(text=opinion[i:i+18])
    box.label(text='复核提醒' if review['decision']=='check' else '复核意见')
    for i in range(0,len(review['reason']),18):box.label(text=review['reason'][i:i+18])


def controls(ui,ctx):
    st=ctx.window_manager.mr_studio
    cfg=ctx.window_manager.mr_run
    planning=bool(studio.running and studio.running[3]=='plan')
    available=bool(st.proposal and not st.busy and not cfg.queued and (not active or active['awaiting']))
    if active:
        ui.progress(factor=cfg.progress,text=f"{active['index']} / {len(active['steps'])}")
        if active.get('stage'):stage.controls(ui,ctx,active)
        else:ui.prop(cfg,'gap',text='步骤间隔（秒）')
        for i,role in enumerate(active['steps']):
            ui.label(text=role,icon='CHECKMARK' if i<active['index'] else ('PLAY' if i==active['index'] else 'BLANK1'))
        row=ui.row(align=True)
        if not active['awaiting']:button(row,'pause','继续' if active['paused'] else '暂停')
        button(row,'stop','停止')
    if available:
        try:
            raw=json.loads(st.proposal)
            plan=effective(raw)
            details(ui,ctx,plan)
            if not active:
                row=ui.row(align=True)
                row.prop(cfg,'usd')
                row.prop(cfg,'preview')
                ui.prop(cfg,'isolated')
                client=native.mcp.servers.get(native.NAME)
                reason = '' if client else native.mcp.rust.unavailable()
                if reason:
                    ui.label(text=reason,icon='INFO')
                    if cfg.use_rust and cfg.rust_launch:
                        ui.prop(cfg,'rust_launch',text='取消勾选以改用本地制作')
                    else:
                        ui.label(text='使用 Blender 本地制作')
                else:
                    ui.prop(cfg,'use_rust')
                if cfg.use_rust and not reason:
                    if client:
                        ui.label(text='Rust · '+('只读复核' if '--read-only' in client.args else '批量建模、四视图、后台预览'))
                    else:
                        ui.prop(cfg,'rust_launch')
                        if cfg.rust_launch:ui.prop(cfg,'clean_worker')
                    if (('--read-only' not in client.args) if client else cfg.rust_launch) and raw['model']['source']=='create':
                        for key in ('rust_uv','rust_ao','rust_glb'):ui.prop(cfg,key)
                        ui.label(text='可选 · 填写 ID 将联网下载并应用纹理')
                        ui.prop(cfg,'rust_texture')
            if raw['model']['source']!='unsupported':
                checks=_checks(st,plan)
                confirmed=set(cfg.approvals.split('|'))
                for token,label in checks.items():
                    op=ui.operator('mrelay.production',text=token.split(':')[-1]+' · '+label[:22],
                                   icon='CHECKBOX_HLT' if token in confirmed else 'CHECKBOX_DEHLT')
                    op.action='confirm'
                    op.key=token
                row=ui.row()
                row.enabled=not set(checks)-confirmed
                button(row,'start','批准修订并继续' if active else '批准并开始制作')
            if not active:button(ui,'discard','放弃计划')
        except (KeyError,ValueError,TypeError):
            ui.label(text='计划格式错误，请重新规划',icon='ERROR')
    if st.proposal or planning or active:
        key=review_key(ctx)
        button(ui,'feedback','补充指令' if active or planning else '请求修改')
        if reviews.feedback_is_open(key):
            ui.prop(cfg,'change',text='意见')
            if active:
                button(ui,'ask','单独询问 · '+crew.NAMES.get(st.recipient,'全部'))
            button(ui,'queue' if st.busy else 'revise',
                   '排队修订' if st.busy else '暂停并修订未完成步骤' if active else '提交修改')
        if cfg.queued:ui.label(text='已排队 · '+cfg.queued[:18])
    if cfg.status:ui.label(text=cfg.status)
    if hasattr(ctx.scene,'mr_native_demo') and ctx.scene.mr_native_demo.steps:
        row=ui.row(align=True)
        row.prop(ctx.scene.mr_native_demo,'show',text='显示标注')
        row.operator('mrelay.demo',text='重播指针').action='play'
    if cfg.destination:ui.operator('wm.path_open',text='打开交付目录',icon='FILE_FOLDER').filepath=cfg.destination
    if cfg.show_history:
        box=ui.box()
        box.prop(cfg,'show_history',text='历史计划')
        box.prop(cfg,'search')
        button(box,'history','搜索需求和修订')
        rows=json.loads(cfg.history or '[]')
        if not rows:box.label(text='未找到计划')
        for key,title in rows:
            row=box.row()
            row.enabled=not active and not st.busy
            button(row,'restore',title).key=key


def register():
    from . import recovery
    recovery.register()
    stage.register()
    hard_surface.register()
    bpy.utils.register_class(reference_character.MR_OT_reference_character)
    bpy.utils.register_class(MRRun)
    bpy.types.WindowManager.mr_run=PointerProperty(type=MRRun)
    bpy.utils.register_class(MR_OT_run)

def unregister():
    global active
    active=None
    from . import recovery
    recovery.unregister()
    stage.unregister()
    hooks.clear()
    if bpy.app.timers.is_registered(tick):bpy.app.timers.unregister(tick)
    for session in reviews.session_ids():reviews.clear_session(session)
    bpy.utils.unregister_class(reference_character.MR_OT_reference_character)
    hard_surface.unregister()
    bpy.utils.unregister_class(MR_OT_run)
    del bpy.types.WindowManager.mr_run
    bpy.utils.unregister_class(MRRun)


