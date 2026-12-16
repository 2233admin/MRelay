# SPDX-License-Identifier: GPL-3.0-only
"""MRelay studio. All bpy operations stay on Blender's main thread."""
from pathlib import Path
import bpy,json,sys,os,subprocess,uuid,shutil
from bpy.props import StringProperty,IntProperty,PointerProperty,EnumProperty,BoolProperty
from mathutils import Vector
from .. import relay
from . import crew
from .local_worker import read_state,save_state
from dataclasses import dataclass
import time,textwrap

running=None
# The unified Studio add-on owns its own preferences and SlimGUI viewport.
_STUDIO_HOST = __package__.rsplit('.', 1)[0].endswith('.native')
_HOST_ID = __package__.rsplit('.', 2 if _STUDIO_HOST else 1)[0]

labels={'selection':'当前选区','create':'新建几何','unsupported':'超出能力范围',
        'rim':'冷暖轮廓','day':'明亮日光','soft':'柔光棚','keep':'保留灯光'}

class MRPreferences(bpy.types.AddonPreferences):
    bl_idname=__package__.rsplit(".",1)[0]
    checkpoint:StringProperty(name='模型文件名',description='留空自动匹配，填写 ComfyUI 中与图生 3D 工作流兼容的 checkpoint 名称')
    graph:StringProperty(name='图生模型工作流',subtype='FILE_PATH',description='可信的 ComfyUI API JSON，包含一个 LoadImage 和一个 SaveGLB')
    program:StringProperty(name='ACP 程序',subtype='FILE_PATH',description='留空使用随附的 ACP Agent')
    arguments:StringProperty(name='启动参数',default='[]',description='JSON 字符串数组')
    def draw(self,ctx):
        self.layout.prop(self,'graph')
        if not self.graph:self.layout.prop(self,'checkpoint')
        self.layout.prop(self,'program')
        if self.program:self.layout.prop(self,'arguments')

def role_message(role,text):
    recipient,body=crew.directed(text,role)
    if recipient=='all':
        return body
    return f'请以{crew.NAMES[recipient]}角色单独回答，仅给出本职责的观察与建议，不执行操作。\n{body}'


def _skill_names(self,ctx,edit_text):
    try:
        from .. import skills
        return [n for n in skills.names() if edit_text.casefold() in n.casefold()]
    except (ImportError,AttributeError,OSError,ValueError):
        return []


def _rewrite(path,data):
    save_state(path,data,timeout=.1)


def _speed_changed(st,ctx):
    if not st.session_id or not ctx:
        return
    from .. import project
    try:
        if len(st.session_id)!=32 or any(c not in '0123456789abcdef' for c in st.session_id):
            return
        path=project(ctx.window_manager.mrelay)/'sessions'/st.session_id/'request.json'
        if not path.is_file() or path.resolve()!=path:
            return
        request=read_state(path)
        if request.get('speed')!=st.speed:
            request['speed']=st.speed
            _rewrite(path,request)
        done=path.with_name('state.json')
        if not st.busy and done.is_file() and done.resolve()==done:
            saved=read_state(done)
            if saved.get('status')=='done' and saved['plan'].get('speed')!=st.speed:
                saved['plan']['speed']=st.speed
                _rewrite(done,saved)
        if st.proposal:
            plan=json.loads(st.proposal)
            plan['speed']=st.speed
            st.proposal=json.dumps(plan,ensure_ascii=False)
    except (ValueError,OSError,TypeError,KeyError,AttributeError) as exc:
        st.status='速度未能写入会话 · '+str(exc)[:80]


def _section_changed(st,ctx):
    if st.section=='TIMER' and ctx:
        from .. import scheduling
        try:scheduling.sync(ctx.window_manager)
        except Exception as exc:ctx.window_manager.mr_schedule.note=str(exc)

class MRStudio(bpy.types.PropertyGroup):
    floating:BoolProperty(name='浮动工作台',default=not _STUDIO_HOST)
    panel_zoom:IntProperty(name='工作台缩放',min=70,max=160,default=100,subtype='PERCENTAGE')
    section:EnumProperty(name='工作区',items=[('PLAN','规划','制作规划与审批'),('TIMER','定时','定时规划与调度'),('SKILLS','技能','Skills 技能库'),('CHAT','对话','持续对话 · ACP')],default='PLAN',update=_section_changed)
    spacing:IntProperty(name='面板行高',min=85,max=160,default=110,subtype='PERCENTAGE')
    display:BoolProperty(name='显示设置',default=False)
    project_open:BoolProperty(name='项目与场景',default=False)
    team:BoolProperty(name='组队',default=False,description='各角色并行观察并给出意见，批准后串行写入场景')
    demo:BoolProperty(name='演示',default=False,description='在制作过程中显示步骤')
    speed:EnumProperty(name='速度',items=[(s,'逐步' if s=='STEP' else s+'×','') for s in crew.SPEEDS],
                       default='1',update=_speed_changed)
    recipient:EnumProperty(name='发送给',items=[(r,n,'') for r,n in crew.NAMES.items()],default='all')
    skill:StringProperty(name='技能',search=_skill_names,description='可选，仅使用前 1600 字作为规划参考')
    brief:StringProperty(name='目标',maxlen=1200,options={'SKIP_SAVE'})
    session_id:StringProperty(options={'SKIP_SAVE'})
    source:StringProperty(name='参考图',subtype='FILE_PATH')
    seed:IntProperty(name='种子',min=0,default=42)
    steps:IntProperty(name='采样',min=4,max=60,default=20)
    resolution:IntProperty(name='体素',min=64,max=320,default=192)
    status:StringProperty(default='',options={'SKIP_SAVE'})
    proposal:StringProperty(options={'SKIP_SAVE'})
    origin:StringProperty(options={'SKIP_SAVE'})
    selected:StringProperty(options={'SKIP_SAVE'})
    busy: IntProperty(options={'SKIP_SAVE'})

def lights(scene,center,radius,style):
    if style=='keep':return
    palettes={'soft':[(1,.88,.77),(.74,.86,1),(1,1,1)],'rim':[(1,.59,.32),(.29,.55,1),(.3,.94,1)],'day':[(1,.96,.88),(.81,.9,1),(1,.96,.9)]}
    for i,(pos,energy) in enumerate([((-2,-3,3),280),((3,-1,1),135),((.5,2,2.2),365)]):
        data=bpy.data.lights.new(('主光','补光','轮廓光')[i],'AREA')
        data.shape='DISK'
        data.energy=energy*radius**2
        data.size=radius*(1.5 if style=='rim' else 3)
        data.color=palettes[style][i]
        ob=bpy.data.objects.new(data.name,data)
        ob.location=center+Vector(pos)*radius
        ob.rotation_euler=(center-ob.location).to_track_quat('-Z','Y').to_euler()
        scene.collection.objects.link(ob)


# Adapted from Tripo InfHeartOS studio/agent/visibility/run_progress.py
# (GPL-3.0, 2026-12-14): one worker, only observed phases and elapsed time.
@dataclass(frozen=True)
class RunProgress:
    session_id: str
    phase: str
    elapsed: float


REFRESH_EVERY=.25
_started=0.
_progress=None


def _redraw(wm):
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type=='VIEW_3D':
                area.tag_redraw()


def _finish(st):
    global running,_progress
    running=None
    _progress=None
    st.busy=0


def tick():
    global _progress
    if not running:
        return None
    proc,folder,root,mode=running
    wm=bpy.context.window_manager
    st=wm.mr_studio
    try:
        rc=proc.poll()
        file=folder/'state.json'
        try:
            state=read_state(file) if file.exists() else {}
        except (OSError,ValueError):
            if rc is None:
                return REFRESH_EVERY
            raise
        if rc is None:
            phase=state.get('message',_progress.phase)
            _progress=RunProgress(folder.name,phase,time.monotonic()-_started)
            st.status=f'{phase} · 已用 {int(_progress.elapsed)} 秒'
            return REFRESH_EVERY
        if rc or state.get('status')!='done':
            raise ValueError(state.get('message','请查看任务目录 worker.log'))
        from .. import refresh,project
        if project(wm.mrelay)!=root:
            raise ValueError('项目已切换，请回原项目查看任务')
        if mode=='plan':
            request=read_state(folder/'request.json')
            plan=state['plan']
            if plan.get('speed')!=st.speed:
                plan['speed']=st.speed
                _rewrite(file,state)
            for role in crew.ROLES:
                crew.validate(role,plan[role])
            st.team=bool(plan.get('team',st.team))
            st.proposal=json.dumps(plan,ensure_ascii=False)
            st.brief=request['brief']
            cfg=wm.mr_run
            if cfg.queued.strip():
                revision=cfg.queued.strip()
                # Return the interval from this very timer; do not unregister
                # the callback while Blender is dispatching it.
                _finish(st)
                try:
                    start(bpy.context,'plan',revision=revision,_chained=True)
                except Exception:
                    st.proposal=''
                    raise
                cfg.queued=''
                return REFRESH_EVERY
            st.status='计划已生成 · 请审阅后批准'
        else:
            job=relay.submit(root,'asset',prompt='图片转模型',source=folder/'model.glb')
            refresh(wm.mrelay)
            wm.mrelay.index=next(i for i,x in enumerate(wm.mrelay.history) if x.key==job['id'])
            st.status='已生成 GLB · 在历史中选择导入'
    except Exception as exc:
        st.status='失败 · '+str(exc)[:240]
        if mode=='plan' and wm.mr_run.queued:
            wm.mr_run.change=wm.mr_run.queued
            wm.mr_run.queued=''
    finally:
        _redraw(wm)
    _finish(st)
    return None


def start(ctx,mode,revision='',*,_chained=False):
    global running,_progress,_started
    from .. import project
    if running:
        raise ValueError('请等待当前任务完成')
    wm=ctx.window_manager
    st=wm.mr_studio
    root=project(wm.mrelay)
    folder=root/'sessions'/uuid.uuid4().hex
    addon=ctx.preferences.addons.get(_HOST_ID)
    prefs=addon.preferences if addon else None
    if mode=='mesh':
        src=Path(bpy.path.abspath(st.source))
        if not src.is_file() or src.suffix.lower() not in relay.IMAGES or src.stat().st_size>32*1024**2:
            raise ValueError('请选择本地图片，最大 32 MB')
        snapshot=folder/('reference'+src.suffix.lower())
        args=dict(mode=mode,source=str(snapshot),steps=st.steps,seed=st.seed,resolution=st.resolution,
                  checkpoint=prefs.checkpoint.strip() if prefs else '')
        if prefs and prefs.graph:
            graph=Path(prefs.graph)
            if not graph.is_absolute() or graph.suffix.lower()!='.json' or graph.stat().st_size>2000000:
                raise ValueError('请选择可信 API JSON 工作流的绝对路径')
            args['graph']=json.loads(graph.read_text(encoding='utf-8-sig'))
        phase='正在提交本机工作流'
    elif mode=='plan':
        if not st.brief.strip() or len(st.brief)>1200:
            raise ValueError('请填写 1 至 1200 字目标')
        if len(revision)>600:
            raise ValueError('修改意见最多 600 字')
        if revision and not st.proposal:
            raise ValueError('请先恢复要修改的计划')
        if not revision and st.proposal:
            raise ValueError('请先审阅或放弃待确认的计划')
        previous=json.loads(st.proposal) if revision else None
        selected=sorted(o.name for o in ctx.selected_objects)
        skill=st.skill.strip()
        guidance=''
        if skill:
            from .. import skills
            if skill not in skills.names():
                raise ValueError('请选择已安装的技能或清空技能栏')
            guidance=skills.get_instructions(skill)[:1600]
        recipient,_=crew.directed(revision or st.brief,st.recipient)
        observation=dict(objects=len(ctx.scene.objects),frame=ctx.scene.frame_current,
            camera=ctx.scene.camera.name if ctx.scene.camera else '',
            selected_count=len(selected),selection=[dict(name=ob.name,type=ob.type,
                faces=len(ob.data.polygons) if ob.type=='MESH' else 0,
                size=[round(v,4) for v in ob.dimensions]) for ob in ctx.selected_objects[:160]])
        args=dict(mode=mode,brief=st.brief,revision=revision,previous=previous,
                  team=st.team,demo=st.demo,speed=st.speed,recipient=recipient,
                  skill=skill,guidance=guidance,observation=observation,
                  parent=st.session_id if revision else '',scene=ctx.scene.name,selection=selected)
        phase='正在分析修改意见' if revision else '正在规划目标'
    else:
        raise ValueError('未知任务')
    folder.mkdir(parents=True)
    if mode=='mesh':
        shutil.copyfile(src,snapshot)
    (folder/'request.json').write_text(json.dumps(args,ensure_ascii=False),encoding='utf8')
    py=Path(sys.prefix)/'bin'/('python.exe' if os.name=='nt' else 'python3')
    if not py.is_file():
        py=py.with_name(f'python{sys.version_info.major}.{sys.version_info.minor}')
    env={k:v for k,v in os.environ.items() if k.upper() in (
        'PATH','SYSTEMROOT','TEMP','TMP','WINDIR','LANG','HOME','USERPROFILE')}
    with (folder/'worker.log').open('wb') as log:
        proc=subprocess.Popen([str(py),'-I','-B',str(Path(__file__).with_name('local_worker.py')),str(folder)],
            stdout=log,stderr=log,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    running=(proc,folder,root,mode)
    _started=time.monotonic()
    _progress=RunProgress(folder.name,phase,0.)
    if mode=='plan':
        st.session_id=folder.name
        st.proposal=''
        st.origin=ctx.scene.name
        st.selected=json.dumps(selected,ensure_ascii=False)
    st.busy=1
    st.status=phase
    if not _chained and not bpy.app.timers.is_registered(tick):
        bpy.app.timers.register(tick,first_interval=REFRESH_EVERY)


class MR_OT_studio(bpy.types.Operator):
    bl_idname='mrelay.studio'
    bl_label='发送任务'
    action:StringProperty()

    def execute(self,ctx):
        try:
            if self.action=='clear_skill':
                ctx.window_manager.mr_studio.skill=''
                return {'FINISHED'}
            start(ctx,self.action)
            return {'FINISHED'}
        except Exception as e:
            self.report({'WARNING'},str(e))
            return {'CANCELLED'}


class MR_PT_workspace(bpy.types.Panel):
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_category='MRelay'
    bl_label='MRelay 0.1'
    bl_order=0

    bl_options={'HIDE_HEADER'}

    def draw(self,ctx):
        from .. import automation,conversation,scheduling
        from ..skills import ui as catalogue
        wm=ctx.window_manager
        st=wm.mr_studio
        ui=self.layout
        from .. import icons
        top=ui.row(align=True)
        top.label(text='MRelay 0.1',icon_value=icons['M'].icon_id)
        if 'MRelayStudio' in ctx.preferences.addons:
            top.operator('mrelay_studio.workspace',text='',icon='WINDOW').action='window'
        else:
            top.prop(st,'floating',text='',icon='WINDOW',toggle=True)
        top.prop(st,'display',text='',icon='PREFERENCES',toggle=True)
        tabs=ui.row(align=True)
        tabs.scale_y=1.35
        tabs.prop(st,'section',expand=True)
        row=ui.row(align=True)
        row.prop(ctx.preferences.view,'ui_scale',text='UI Scale · 全局')
        if st.display:
            ui.prop(st,'panel_zoom',slider=True)
            ui.prop(st,'spacing',slider=True)
        ui.scale_y=st.spacing/100
        if st.section!='PLAN' and (st.busy or st.proposal or automation.active):
            row=ui.row()
            row.prop_enum(st,'section','PLAN',text='返回制作进度' if automation.active or st.busy else '审阅制作计划',icon='BACK')
        if st.section=='TIMER':
            scheduling.MR_PT_schedule.draw(self,ctx)
        elif st.section=='SKILLS':
            ui.label(text=f'Skills  ·  {len(wm.mrelay_skills.catalog)} 项技能',icon='BOOKMARKS')
            catalogue.MR_PT_skills.draw(self,ctx)
        elif st.section=='CHAT':
            ui.label(text='持续对话 · ACP',icon='COMMUNITY')
            conversation.MRCHAT_PT_conversation.draw(self,ctx)
        else:
            self.draw_plan(ctx)
        ui.separator()
        ui.prop(st,'project_open',text='项目与场景',icon='TRIA_DOWN' if st.project_open else 'TRIA_RIGHT',emboss=False)
        if st.project_open:
            ui.prop(wm.mrelay,'root',text='')
            ui.template_ID(ctx.window,'scene')
            row=ui.row(align=True)
            row.operator('mrelay.map',text='空间地图',icon='NODETREE')
            row.operator('view3d.view_camera',text='相机视图',icon='CAMERA_DATA')

    def draw_plan(self,ctx):
        from .. import automation
        wm=ctx.window_manager
        st=wm.mr_studio
        ui=self.layout
        row=ui.row(align=True)
        row.label(text='制作规划',icon='PRESET')
        row.operator('mrelay.production',text='计划历史',icon='TIME').action='history'
        row=ui.row(align=True)
        modes=row.row(align=True)
        modes.enabled=not st.busy and not automation.active and not st.proposal
        modes.prop(st,'team',toggle=True)
        if not st.busy and not st.proposal and not automation.active:
            modes.operator('mrelay.dispatch',text='并排分工')
        modes.prop(st,'demo',toggle=True)
        if st.demo:row.prop(st,'speed',text='')
        ui.prop(st,'recipient',text='发送给')
        if st.skill:
            row=ui.row(align=True)
            label=next((x.name for x in wm.mrelay_skills.catalog if x.key==st.skill),st.skill)
            row.prop_enum(st,'section','SKILLS',text=label,icon='BOOKMARKS')
            row.operator('mrelay.studio',text='',icon='X').action='clear_skill'
        col=ui.column(align=True)
        col.enabled=not st.busy and not automation.active and not st.proposal
        col.label(text='任务目标')
        col.prop(st,'brief',text='')
        if not automation.active and not st.proposal:
            row=col.row()
            row.scale_y=1.22
            col.operator('mrelay.import_plan',icon='PASTEDOWN')
            row.enabled=bool(st.brief.strip())
            row.operator('mrelay.studio',text='规划中…' if st.busy else '生成计划',icon='PLAY').action='plan'
        if st.status:
            for line in textwrap.wrap(st.status,max(10,int((ctx.region.width-52)/(14*max(.8,ctx.preferences.system.ui_scale))))):
                ui.label(text=line)
        if st.proposal and not automation.active:
            ui.label(text='待审阅',icon='PRESET')
        automation.controls(ui,ctx)


class MR_PT_picture_model(bpy.types.Panel):
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_category='MRelay'
    bl_label='图片转模型'
    bl_options={'DEFAULT_CLOSED'}
    bl_parent_id='MRELAY_PT_studio' if _STUDIO_HOST else 'MR_PT_workspace'

    def draw(self,ctx):
        from .. import automation
        st=ctx.window_manager.mr_studio
        ui=self.layout
        ui.enabled=not st.busy and not automation.active
        ui.prop(st,'source')
        row=ui.row(align=True)
        row.prop(st,'steps')
        row.prop(st,'resolution')
        ui.prop(st,'seed')
        ui.operator('mrelay.studio',text='生成 GLB',icon='MESH_DATA').action='mesh'
        m=ctx.window_manager.mrelay
        if 0<=m.index<len(m.history) and m.history[m.index].result.lower().endswith('.glb'):
            row=ui.row(align=True)
            row.operator('mrelay.action',text='导入当前场景').action='import'
            row.operator('mrelay.action',text='新场景打开').action='separate'



def import_plan(ctx,text):
    """Stage data only. Approval and execution use the same path as local plans."""
    from .compact import decode
    stage_plan(ctx, decode(text))


def stage_plan(ctx, plan, *, modeling=False):
    from .. import automation
    wm=ctx.window_manager
    st=wm.mr_studio
    if automation.active or st.busy or st.proposal or wm.mr_run.queued:
        raise ValueError('请先处理当前计划')
    workflow = modeling or st.skill.strip() in {'mesh-workflow', 'bundled/mesh-workflow'}
    plan.update(team=False,demo=False,speed=st.speed,recipient='all',
                skill='mesh-workflow' if workflow else '',opinions={})
    automation.validate(plan)
    st.origin=ctx.scene.name
    selected = automation.current_names(ctx) if plan['model']['source'] == 'selection' else []
    if plan['model']['source'] == 'selection' and not selected:
        raise ValueError("请先选择对象")
    st.selected = json.dumps(selected, ensure_ascii=False)
    st.session_id=uuid.uuid4().hex
    wm.mr_run.approvals=''
    st.proposal=json.dumps(plan,ensure_ascii=False)
    count = len(selected) or len(plan["model"]["parts"])
    st.status = f"已载入 {count} 件 · 审阅后批准"


class MR_OT_import_plan(bpy.types.Operator):
    bl_idname='mrelay.import_plan'
    bl_label='粘贴模型计划'
    bl_description='读取剪贴板的色板与几何阵列 JSON，校验后进入待审批状态'
    def execute(self,ctx):
        try:
            import_plan(ctx,ctx.window_manager.clipboard)
        except (ValueError,TypeError,OverflowError,RecursionError) as exc:
            self.report({'ERROR'},str(exc)[:160])
            return {'CANCELLED'}
        return {'FINISHED'}


class MR_OT_restore_studio(bpy.types.Operator):
    bl_idname = 'mrelay.restore_studio'
    bl_label = '恢复工作台组件与动效'
    bl_description = '恢复对话、输入栏、资源面板、角色栏、操作卡和完整动效，保留网络、声音与模型设置'

    def execute(self, ctx):
        from ...src.ui.internal_header import current
        from . import studio_motion
        app = current(ctx, True)
        if not app:
            self.report({'WARNING'}, '请先打开工作台')
            return {'CANCELLED'}
        try:
            studio_motion.initialize(ctx.preferences.addons[_HOST_ID].preferences, restore=True)
            studio_motion.reveal(app)
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        ctx.area.tag_redraw()
        return {'FINISHED'}


if _STUDIO_HOST:
    classes = (MRStudio, MR_OT_studio, MR_OT_import_plan, MR_PT_picture_model, MR_OT_restore_studio)
else:
    classes = (MRPreferences, MRStudio, MR_OT_studio, MR_OT_import_plan, MR_PT_workspace, MR_PT_picture_model)


_startup_attempts = 0


def _open_studio():
    global _startup_attempts
    _startup_attempts += 1
    # Open once on startup. The operator toggles, so leave existing sessions alone.
    from ...src.ui.internal_header import current
    from . import studio_motion
    addon = bpy.context.preferences.addons.get(_HOST_ID)
    if addon and addon.preferences:
        try:
            studio_motion.initialize(addon.preferences)
        except (AttributeError, OSError, TypeError, ValueError):
            import traceback
            traceback.print_exc()
    for window in bpy.context.window_manager.windows:
        areas = (a for a in window.screen.areas if a.type == 'VIEW_3D')
        area = max(areas, key=lambda a: a.width * a.height, default=None)
        if not area:
            continue
        region = next((r for r in area.regions if r.type == 'WINDOW'), None)
        if region:
            with bpy.context.temp_override(window=window, area=area, region=region):
                if current(bpy.context, True):
                    return None
                if bpy.ops.bas.open_ai_studio.poll():
                    result = bpy.ops.bas.open_ai_studio('INVOKE_DEFAULT')
                    if 'CANCELLED' not in result:
                        return None
    # Preferences and workspace windows can finish registering after the timer.
    return 0.5 if _startup_attempts < 10 else None


def _production_header(self, ctx):
    if ctx.area.width >= 900:
        self.layout.popover(panel="MRELAY_PT_production", text="制作计划", icon="PRESET")


@bpy.app.handlers.persistent
def _reset(*_):
    global running,_progress
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)
    if running and running[0].poll() is None:
        try:
            running[0].terminate()
        except OSError:
            pass
    running=_progress=None


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.WindowManager.mr_studio=PointerProperty(type=MRStudio,options={'SKIP_SAVE'})
    bpy.app.handlers.load_pre.append(_reset)
    if _STUDIO_HOST:
        bpy.types.VIEW3D_HT_header.append(_production_header)
        if not bpy.app.background:
            global _startup_attempts
            _startup_attempts = 0
            bpy.app.timers.register(_open_studio, first_interval=0.5)


def unregister():
    _reset()
    if _STUDIO_HOST:
        if bpy.app.timers.is_registered(_open_studio):
            bpy.app.timers.unregister(_open_studio)
        bpy.types.VIEW3D_HT_header.remove(_production_header)
    bpy.app.handlers.load_pre.remove(_reset)
    del bpy.types.WindowManager.mr_studio
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
