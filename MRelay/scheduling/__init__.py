# SPDX-License-Identifier: GPL-3.0-only
"""Project schedules. Only local planning may run unattended."""
import bpy,json,sqlite3,time,uuid
from contextlib import contextmanager
from datetime import datetime
from bpy.props import BoolProperty,StringProperty,IntProperty,EnumProperty,PointerProperty
from .. import project,studio,automation
from . import models as m
from .calculator import next_fire_at
from .timezone import local_timezone_name,resolve_tzinfo

armed=None
zone=local_timezone_name()
def when(ts):return datetime.fromtimestamp(ts,resolve_tzinfo(zone)).strftime('%m-%d %H:%M') if ts else '已结束'

@contextmanager
def store(root):
    path=root/'automation'
    path.mkdir(exist_ok=True,parents=True)
    db=sqlite3.connect(path/'schedule.sqlite',timeout=.25)
    db.row_factory=sqlite3.Row
    try:
        db.execute('CREATE TABLE IF NOT EXISTS tasks(id TEXT PRIMARY KEY, brief TEXT, rule TEXT, tz TEXT, due REAL, enabled INTEGER, last TEXT)')
        db.execute('BEGIN IMMEDIATE')
        yield db
        db.commit()
    finally:db.close()

def rule(cfg,now):
    if cfg.kind=='once':return m.OnceSchedule(cfg.date.strip()+'T'+cfg.at.strip())
    if cfg.kind=='interval':return m.IntervalSchedule(cfg.minutes,now+cfg.minutes*60)
    if cfg.kind=='daily':return m.DailySchedule(cfg.at.strip())
    return m.WeeklySchedule((int(cfg.day),),cfg.at.strip())

def save(root,spec,brief,key='',now=None):
    now=time.time() if now is None else now
    if not 1<=len(brief.strip())<=1200:raise ValueError('请填写任务需求')
    due=next_fire_at(spec,zone,strictly_after=now)
    if due is None:raise ValueError('时间已过，请填写未来时间')
    key=key or uuid.uuid4().hex
    with store(root) as db:
        db.execute('INSERT OR REPLACE INTO tasks VALUES (?,?,?,?,?,1,?)',(key,brief,json.dumps(m.schedule_to_dict(spec)),zone,due,''))
    return key

def take(root,now,key=None):
    with store(root) as db:
        row=db.execute('SELECT * FROM tasks WHERE id=?',(key,)).fetchone() if key else db.execute(
          'SELECT * FROM tasks WHERE enabled=1 AND due<=? ORDER BY due LIMIT 1',(now,)).fetchone()
        if not row:return None
        spec=m.schedule_from_dict(json.loads(row['rule']))
        due=next_fire_at(spec,row['tz'],strictly_after=now) if not key else row['due']
        db.execute('UPDATE tasks SET due=?,enabled=?,last=? WHERE id=?',(due,int(bool(row['enabled'] and due)),when(now)+' 已领取',row['id']))
        return dict(row)

def rows(root):
    with store(root) as db:return [dict(r) for r in db.execute('SELECT * FROM tasks ORDER BY enabled DESC,due')]

def sync(wm):
    cfg=wm.mr_schedule
    root=project(wm.mrelay)
    cfg.root=str(root)
    cfg.snapshot=json.dumps(rows(root),ensure_ascii=False)
    automation.redraw()

def fire(ctx,key=None,now=None):
    wm=ctx.window_manager
    st=wm.mr_studio
    if studio.running or st.proposal or automation.active or ctx.mode!='OBJECT':
        if key:raise ValueError('请先完成当前计划并返回物体模式')
        return
    root=project(wm.mrelay)
    job=take(root,now or time.time(),key)
    if not job:return
    old=st.brief
    try:
        st.brief=job['brief']
        studio.start(ctx,'plan')
        status='已提交计划'
    except Exception as e:
        st.brief=old
        status='提交失败 '+str(e)
        raise
    finally:
        with store(root) as db: db.execute('UPDATE tasks SET last=? WHERE id=?',(when(time.time())+' '+status,job['id']))
        sync(wm)

def heartbeat():
    global armed
    if armed is None:return None
    try:
        wm=bpy.context.window_manager
        if project(wm.mrelay)!=armed:
            armed=None
            return None
        with bpy.context.temp_override(window=wm.windows[0]):fire(bpy.context)
    except Exception as e:
        bpy.context.window_manager.mr_schedule.note=str(e)[:90]
        armed=None
        return None
    return 3.0

def arm(wm):
    global armed
    armed=project(wm.mrelay)
    if not bpy.app.timers.is_registered(heartbeat):bpy.app.timers.register(heartbeat,first_interval=1)

class MRSchedule(bpy.types.PropertyGroup):
    kind:EnumProperty(name='重复',items=[('once','单次',''),('interval','间隔',''),('daily','每天',''),('weekly','每周','')])
    date:StringProperty(name='日期',default=datetime.now().strftime('%Y-%m-%d'))
    at:StringProperty(name='时间',default='20:00')
    minutes:IntProperty(name='分钟',min=1,max=525600,default=60)
    day:EnumProperty(name='星期',items=[(str(i),n,'') for i,n in enumerate('一二三四五六日')])
    root:StringProperty()
    snapshot:StringProperty()
    editing:StringProperty()
    note:StringProperty()

class MR_OT_schedule(bpy.types.Operator):
    bl_idname='mrelay.schedule'
    bl_label='计划调度'
    mode:StringProperty()
    key:StringProperty()
    def execute(self,ctx):
        global armed
        wm=ctx.window_manager
        cfg=wm.mr_schedule
        root=project(wm.mrelay)
        try:
            if str(root)!=cfg.root:cfg.editing=''
            if self.mode=='save':
                save(root,rule(cfg,time.time()),wm.mr_studio.brief,cfg.editing)
                cfg.editing=''
                arm(wm)
            elif self.mode=='toggle':
                if armed==root:armed=None
                else:arm(wm)
            elif self.mode=='now':fire(ctx,self.key)
            elif self.mode=='cancel':cfg.editing=''
            elif self.mode in ('pause','edit','remove'):
                with store(root) as db:
                    row=db.execute('SELECT * FROM tasks WHERE id=?',(self.key,)).fetchone()
                    if not row:raise ValueError('任务已变更，请刷新')
                    spec=m.schedule_from_dict(json.loads(row['rule']))
                    if self.mode=='pause':
                        due=next_fire_at(spec,row['tz'],strictly_after=time.time())
                        if not row['enabled'] and not due:raise ValueError('单次任务已结束，请重新编辑')
                        db.execute('UPDATE tasks SET enabled=?,due=? WHERE id=?',(int(not row['enabled']),due,self.key))
                    elif self.mode=='edit':
                        wm.mr_studio.brief=row['brief']
                        cfg.editing=self.key
                        cfg.kind=spec.kind
                        if spec.kind=='once':cfg.date,cfg.at=spec.local_datetime.split('T')
                        elif spec.kind=='interval':cfg.minutes=spec.minutes
                        else:
                            cfg.at=spec.local_time
                            if spec.kind=='weekly':cfg.day=str(spec.weekdays[0])
                    else:
                        db.execute('DELETE FROM tasks WHERE id=?',(self.key,))
                        if cfg.editing==self.key:cfg.editing=''
            cfg.note=''
            sync(wm)
            return {'FINISHED'}
        except Exception as e:
            cfg.note=str(e)
            self.report({'ERROR'},str(e))
            return {'CANCELLED'}

def button(ui,mode,title,key=''):
    op=ui.operator('mrelay.schedule',text=title)
    op.key=key
    op.mode=mode

class MR_PT_schedule(bpy.types.Panel):
    bl_label='计划调度'
    bl_category='MRelay'
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_options={'DEFAULT_CLOSED'}
    def draw(self,ctx):
        wm=ctx.window_manager
        cfg=wm.mr_schedule
        ui=self.layout
        ui.label(text='定时规划',icon='TIME')
        ui.label(text='到时生成计划，批准后执行')
        col=ui.column()
        col.enabled=not (wm.mr_studio.busy or wm.mr_studio.proposal or automation.active)
        col.prop(wm.mr_studio,'brief',text='目标')
        ui.prop(cfg,'kind')
        if cfg.kind=='once':ui.prop(cfg,'date')
        if cfg.kind=='weekly':ui.prop(cfg,'day')
        ui.prop(cfg,'minutes' if cfg.kind=='interval' else 'at')
        row=ui.row(align=True)
        row.enabled=bool(wm.mr_studio.brief.strip()) and col.enabled
        button(row,'save','保存修改' if cfg.editing else '添加并启用')
        if cfg.editing:button(ui,'cancel','取消编辑')
        row=ui.row(align=True)
        button(row,'toggle','暂停调度' if armed else '启用调度')
        button(row,'refresh','刷新')
        if cfg.note:ui.label(text=cfg.note)
        jobs=json.loads(cfg.snapshot or '[]')
        ui.label(text=f'计划任务 · {len(jobs)}')
        for job in jobs:
            b=ui.box()
            b.label(text=job['brief'][:24])
            b.label(text=when(job['due']) if job['enabled'] else '已暂停或结束')
            if job['last']:b.label(text=job['last'])
            row=b.row(align=True)
            for act,label in [('now','立即'),('pause','暂停' if job['enabled'] else '启用'),('edit','编辑'),('remove','移除')]:
                button(row,act,label,job['id'])

def register():
    for c in (MRSchedule,MR_OT_schedule):bpy.utils.register_class(c)
    bpy.types.WindowManager.mr_schedule=PointerProperty(type=MRSchedule)

def unregister():
    global armed
    armed=None
    if bpy.app.timers.is_registered(heartbeat):bpy.app.timers.unregister(heartbeat)
    del bpy.types.WindowManager.mr_schedule
    for c in (MR_OT_schedule,MRSchedule):bpy.utils.unregister_class(c)
