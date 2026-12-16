# SPDX-License-Identifier: GPL-3.0-only
"""Project-scoped conversations. Only the main thread reads Blender data."""
import atexit
import json
import queue
import threading
import textwrap
from pathlib import Path
from .acp_bridge import Conversation, load, search, run, discover, fork, file_key

try:
    import bpy
    from bpy.props import BoolProperty, CollectionProperty, IntProperty, PointerProperty, StringProperty
except ModuleNotFoundError:
    bpy = None

_live = _worker = _profile = None
_events = queue.SimpleQueue()


_STUDIO_HOST = __package__.rsplit('.', 1)[0].endswith('.native')
_HOST_ID = __package__.rsplit('.', 2 if _STUDIO_HOST else 1)[0]


def _settings(ctx):
    from .. import project
    addon = ctx.preferences.addons.get(_HOST_ID)
    prefs = addon.preferences if addon else None
    if _STUDIO_HOST and prefs:
        from ...src.acp_settings import native_command
        return (project(ctx.window_manager.mrelay), *native_command(prefs))
    return (project(ctx.window_manager.mrelay), bpy.path.abspath(prefs.program) if prefs and prefs.program else '',
            prefs.arguments if prefs and prefs.program else '[]')


def _connection_profile(ctx):
    from ..mcp import bridge
    settings=_settings(ctx)
    return (*settings,bridge.selected(settings))


def _context(ctx, ui):
    parts = []
    if ui.scene_info:
        scene=ctx.scene
        selected=ctx.selected_objects
        parts.append(json.dumps(dict(scene=scene.name,frame=scene.frame_current,
            camera=scene.camera.name if scene.camera else '',objects=len(scene.objects),
            selected_count=len(selected),selection=[dict(name=o.name,type=o.type,
            dimensions=[round(x,3) for x in o.dimensions]) for o in selected[:24]]),ensure_ascii=False))
    if ui.reference.strip():
        parts.append(ui.reference.strip())
    from .. import mcp, project
    if mcp.base and project(ctx.window_manager.mrelay).resolve()==mcp.base:
        note=mcp.agent.get('instructions','')
        if isinstance(note,str) and note.strip():
            parts.append(note[:2000])
    return '\n'.join(parts)


def _work(chat, question, context, events, entry_id):
    try:
        answer=chat.ask(question,context,lambda text: events.put(('status',text)),entry_id=entry_id)
        events.put(('done',answer['answer']))
    except Exception as exc:
        events.put(('error','已取消' if chat.cancel.is_set() else str(exc)[:300]))


def _queue_view(ui, record):
    ui.waiting.clear()
    for entry in record.get("pending", []):
        row = ui.waiting.add()
        row.name = entry["text"].splitlines()[0][:70]


def _prepare(ctx, ui):
    global _live, _profile
    profile=_connection_profile(ctx)
    if ui.root and ui.root!=str(profile[0]):
        raise ValueError('项目已切换，请搜索当前项目或新建会话')
    if _profile!=profile or not _live or _live.record['id']!=ui.ident:
        if _worker:
            raise ValueError('当前 Agent 设置已变更，请等待当前轮结束')
        _stop()
        _live=Conversation(*profile[:3],ident=ui.ident,grants=profile[3])
        _profile=profile
        if not ui.ident:
            _live.record.update(owner=file_key(bpy.data.filepath),filename=Path(bpy.data.filepath).name)
        ui.root=str(profile[0])
        ui.ident=_live.record['id']
    return _live


def _begin(ui, question, context, entry_id=''):
    global _worker
    _live.cancel.clear()
    ui.status='等待 Agent 回复'
    ui.busy=True
    ui.pending=question
    ui.active_entry=entry_id
    _worker=threading.Thread(target=_work,args=(_live,question,context,_events,entry_id),daemon=True)
    _worker.start()
    if not bpy.app.timers.is_registered(tick):
        bpy.app.timers.register(tick,first_interval=.1)


def _next(ctx,ui):
    chat=_prepare(ctx,ui)
    pending=chat.record.get('pending',[])
    if not pending:
        raise ValueError('没有待发消息')
    item=pending[0]
    _begin(ui,item['text'],item['context'],item['id'])


def send(ctx,question):
    ui=ctx.window_manager.mr_chat
    if not question.strip() or len(question)>8192:
        raise ValueError('请输入 1 到 8192 字问题')
    from .. import skills,studio
    original=question
    question=studio.role_message(ctx.window_manager.mr_studio.recipient,skills.expand(question))
    if len(question)>8192:
        raise ValueError('含技能的问题超过 8192 字，请缩短提问')
    context=_context(ctx,ui)
    if len(context)>8192:
        raise ValueError('请缩短附件，合计最多 8192 字')
    chat=_prepare(ctx,ui)
    if _worker or ui.busy or chat.record.get('pending'):
        chat.enqueue(question,context)
        _queue_view(ui,chat.record)
        if not _worker:
            _next(ctx,ui)
        else:
            ui.status='已追加，将按顺序发送'
    else:
        _begin(ui,question,context)
    if ui.question==original:
        ui.question=''
    ui.reference=''
    return ui.ident


def _view(ui,record,index):
    _queue_view(ui,record)
    turns=record['turns']
    ui.total=len(turns)
    ui.index=max(0,min(index,len(turns)-1))
    ui.reply=turns[ui.index]['answer'] if turns else ''
    ui.prompt=turns[ui.index]['question'] if turns else ''
    ui.attachment=turns[ui.index]['context'] if turns else ''
    ui.page=0


def tick():
    global _worker
    if not _worker:
        return None
    ui=bpy.context.window_manager.mr_chat
    if _live and _live.grants:
        try:
            if _connection_profile(bpy.context)!=_profile:
                _live.cancel.set()
        except Exception:
            _live.cancel.set()
    while not _events.empty():
        event,value=_events.get()
        if event=='status':
            ui.status=value
            continue
        _worker.join()
        _worker=None
        ui.busy=False
        ui.status='已保存至当前项目' if event=='done' else value
        was_queued=bool(ui.active_entry)
        if event=='done':
            _view(ui,_live.record,len(_live.record['turns'])-1)
        else:
            if not was_queued and not ui.question:
                ui.question=ui.pending
            _queue_view(ui,_live.record)
        ui.pending=ui.active_entry=''
        if event=='done' and ui.waiting and not _live.cancel.is_set():
            try:
                if _connection_profile(bpy.context)!=_profile:
                    raise ValueError('项目或 Agent 已切换，后续消息已暂停')
                _next(bpy.context,ui)
            except Exception as exc:
                ui.status=str(exc)
        break
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type=='VIEW_3D':
                area.tag_redraw()
    return .12 if _worker else None


def _stop(*_args):
    global _worker,_live,_profile,_events
    if _live:
        _live.cancel.set()
        if _worker:
            _worker.join(3.5)
        _live.close()
    _worker=_live=_profile=None
    _events=queue.SimpleQueue()


def _reset(ui,root):
    _stop()
    ui.ident=ui.status=ui.pending=ui.reference=ui.question=''
    ui.root=str(root)
    ui.scene_info=False
    _view(ui,{'turns':[]},0)


if bpy:
    class MRCHAT_PG_history(bpy.types.PropertyGroup):
        ident:StringProperty()
        turn:IntProperty()

    class MRCHAT_PG_session(bpy.types.PropertyGroup):
        ident:StringProperty()
        root:StringProperty()
        question:StringProperty(name='提问',maxlen=8192)
        reference:StringProperty(name='引用文本',maxlen=8192)
        scene_info:BoolProperty(name='附场景与选区摘要',default=False,
            description='包括名称、帧、相机、数量和前 24 个选中对象的尺寸，不含项目路径')
        status:StringProperty()
        prompt:StringProperty()
        pending:StringProperty()
        attachment:StringProperty()
        reply:StringProperty()
        busy:BoolProperty()
        active_entry:StringProperty()
        waiting:CollectionProperty(type=MRCHAT_PG_history)
        current_only:BoolProperty(name="仅当前文件")
        index:IntProperty()
        total:IntProperty()
        page:IntProperty(min=0)
        keyword:StringProperty(name='搜索')
        hits:CollectionProperty(type=MRCHAT_PG_history)
        hit:IntProperty(min=0)

    class MRCHAT_OT_run(bpy.types.Operator):
        bl_idname='mrelay.chat'
        bl_label='MRelay 对话'
        mode:StringProperty()

        def execute(self,ctx):
            wm=ctx.window_manager
            ui=wm.mr_chat
            try:
                mode=self.mode
                if mode=='cancel':
                    if _live and _worker:
                        _live.cancel.set()
                        ui.status='正在取消'
                    return {'FINISHED'}
                if mode=='send':
                    send(ctx,ui.question)
                    return {'FINISHED'}
                if mode=='withdraw':
                    if ui.busy and ui.active_entry and len(ui.waiting)<=1:
                        raise ValueError('消息正在处理，请取消当前轮')
                    if ui.question or ui.reference:
                        raise ValueError('请先保留输入框中的内容并清空')
                    chat=_prepare(ctx,ui)
                    item=chat.withdraw()
                    ui.question=item['text']
                    ui.reference=item['context']
                    ui.scene_info=False
                    _queue_view(ui,chat.record)
                    ui.status='已撤回至输入框'
                    return {'FINISHED'}
                if ui.busy:
                    raise ValueError('请等待或取消当前提问')
                root,program,args=_settings(ctx)
                if mode=='new':
                    ui.hits.clear()
                    _reset(ui,root)
                elif mode=='resume':
                    _next(ctx,ui)
                elif mode in ('find','all'):
                    if ui.root!=str(root):
                        _reset(ui,root)
                    if mode=='all':
                        ui.keyword=''
                        ui.current_only=False
                    scope='current' if ui.current_only and bpy.data.filepath else 'unassigned' if ui.current_only else 'all'
                    matches=discover(root,ui.keyword,bpy.data.filepath,scope)
                    ui.hits.clear()
                    ui.hit=0
                    owner=file_key(bpy.data.filepath)
                    for item in matches:
                        meta=item.record
                        source='当前文件' if owner and item.project_id==owner else item.project_path or '未关联文件'
                        row=ui.hits.add()
                        row.name=source+' · '+meta['title'][:42]+' · '+meta['updated'][:10]
                        row.ident=item.identifier
                        row.turn=meta['turn']
                    ui.status=f'找到 {len(matches)} 个会话'
                elif ui.root!=str(root):
                    raise ValueError('请先搜索当前项目或新建会话')
                elif mode=='open':
                    row=ui.hits[ui.hit]
                    record=load(root,row.ident)
                    _reset(ui,root)
                    if record.get('owner') and record['owner']!=file_key(bpy.data.filepath):
                        record=fork(root,record,bpy.data.filepath)
                        ui.status='已在当前文件创建续聊副本，原会话保留'
                    else:
                        ui.status='已恢复会话'
                    ui.ident=record['id']
                    _view(ui,record,row.turn)
                elif mode in ('prev','next'):
                    _view(ui,load(root,ui.ident),ui.index+(1 if mode=='next' else -1))
                elif mode=='copy':
                    wm.clipboard=ui.reply
                elif mode=='ref':
                    ui.reference=ui.reply[:8192]
                elif mode=='brief':
                    wm.mr_studio.brief=ui.reply
                    wm.mr_studio.section='PLAN'
                    ui.status='已填入协作需求，尚未启动'
                elif mode=='draft':
                    send(ctx,'请根据当前对话整理为可直接交给制作团队的需求。只输出 300 字以内的需求正文，明确主体、材质、镜头、交付物及验收条件。信息缺失处注明待确认。')
                elif mode=='back':
                    ui.page=max(0,ui.page-1)
                elif mode=='more':
                    ui.page+=1
            except Exception as exc:
                self.report({'WARNING'},str(exc)[:220])
                return {'CANCELLED'}
            return {'FINISHED'}

    class MRCHAT_PT_conversation(bpy.types.Panel):
        bl_label='持续对话 · ACP'
        bl_space_type='VIEW_3D'
        bl_region_type='UI'
        bl_category='MRelay'

        def draw(self,ctx):
            ui=ctx.window_manager.mr_chat
            def button(container,mode,text):
                container.operator('mrelay.chat',text=text).mode=mode
            layout=self.layout
            addon=ctx.preferences.addons.get(_HOST_ID)
            program = ''
            if addon:
                program = addon.preferences.mr_external if _STUDIO_HOST else addon.preferences.program
                if _STUDIO_HOST and program == 'builtin':
                    program = ''
            if program:
                layout.label(text='外部 Agent · '+Path(program).name)
                try:
                    grants=_connection_profile(ctx)[3]
                    for grant in grants:
                        layout.label(text=f'MCP · {grant.name} / {grant.tool}',icon='LINKED')
                except ValueError:
                    pass
            if ui.busy:
                layout.label(text=ui.pending[:48])
                layout.label(text=ui.status[:56])
                button(layout,'cancel','取消当前提问')
            else:
                row=layout.row(align=True)
                button(row,'all','全部会话')
                button(row,'new','新建')
                row=layout.row(align=True)
                row.prop(ui,'keyword',text='',icon='VIEWZOOM')
                button(row,'find','搜索')
                layout.prop(ui,'current_only')
                if ui.hits:
                    layout.template_list('UI_UL_list','chat_hits',ui,'hits',ui,'hit',rows=4)
                    button(layout,'open','恢复选中会话')
            if ui.total and not ui.busy:
                box=layout.box()
                row=box.row(align=True)
                button(row,'prev','上轮')
                row.label(text=f'{ui.index+1} / {ui.total}')
                button(row,'next','下轮')
                box.label(text='问 · '+ui.prompt[:60])
                if ui.attachment:
                    box.label(text='附件 · '+ui.attachment[:58])
                width=max(13,int(ctx.region.width/16))
                lines=[line for part in ui.reply.splitlines() for line in textwrap.wrap(part,width) or ['']]
                page=min(ui.page,max(0,(len(lines)-1)//12))
                col=box.column(align=True)
                for line in lines[page*12:page*12+12]:
                    col.label(text=line)
                if len(lines)>12:
                    row=box.row(align=True)
                    if page: button(row,'back','上一页')
                    row.label(text=f'{page+1} / {(len(lines)+11)//12}')
                    if (page+1)*12<len(lines): button(row,'more','下一页')
                row=box.row(align=True)
                button(row,'copy','复制回复')
                button(row,'ref','引用回复')
                row=box.row(align=True)
                button(row,'draft','整理需求')
                button(row,'brief','转到规划')
            if ui.waiting:
                box=layout.box()
                offset=1 if ui.active_entry else 0
                if len(ui.waiting)>offset:
                    box.label(text=f"待发送 · {len(ui.waiting)-offset}")
                    for i in range(offset,min(offset+4,len(ui.waiting))):
                        box.label(text=ui.waiting[i].name[:48])
                    button(box,'withdraw','撤回最后一条')
                if not ui.busy:
                    button(box,'resume','继续发送')
            layout.prop(ui,'scene_info')
            layout.prop(ui,'reference')
            layout.prop(ctx.window_manager.mr_studio,'recipient')
            layout.prop(ui,'question')
            button(layout,'send','追加消息' if ui.busy else '发送并保存至项目')
            if ui.status and not ui.busy:
                for line in textwrap.wrap(ui.status,max(13,int(ctx.region.width/16))):
                    layout.label(text=line)

    _classes=(MRCHAT_PG_history,MRCHAT_PG_session,MRCHAT_OT_run)
    bpy.app.handlers.persistent(_stop)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.mr_chat=PointerProperty(type=MRCHAT_PG_session,options={'SKIP_SAVE'})
    bpy.app.handlers.load_pre.append(_stop)
    atexit.register(_stop)


def unregister():
    _stop()
    atexit.unregister(_stop)
    bpy.app.handlers.load_pre.remove(_stop)
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)
    del bpy.types.WindowManager.mr_chat
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)

