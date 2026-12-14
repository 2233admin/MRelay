# SPDX-License-Identifier: GPL-3.0-only
import json
import bpy,blf,gpu
from .floating_panel import PANEL_WIDTH,panel_clamp,header_height
from .composer_layout import composer_layout
from ..production.display_scale import resolve_display_scale
from .. import automation,crew
from ..skills.ui import _matches
from gpu_extras.presets import draw_texture_2d
from ..interaction.overlay import _rect
ACCENT=(55/255,120/255,229/255,1)
ICE=(248/255,249/255,251/255,1)
_logo=None

def logo(x,y,scale):
    global _logo
    from .. import icons
    if 'brand' not in icons:return
    if _logo is None:
        icon=icons['brand']
        w,h=icon.image_size
        if not w or not h:return
        pixels=gpu.types.Buffer('FLOAT',w*h*4,icon.image_pixels_float[:])
        _logo=gpu.types.GPUTexture((w,h),format='RGBA16F',data=pixels)
    draw_texture_2d(_logo,(x,y),78*scale,27*scale)

def colors(c):
    theme=c.preferences.themes[0].user_interface
    def opaque(rgb):return tuple(rgb[:3])+(1.,)
    fg=opaque(theme.wcol_regular.text)
    mid=opaque(theme.wcol_regular.inner)
    bg=opaque(theme.wcol_box.inner)
    dark=sum(fg[:3])>1.5
    bg=tuple(max(.12,v*.75) if dark else max(.74,v) for v in bg[:3])+(1.,)
    dim=tuple(.73*v+.27*b for v,b in zip(fg,bg))
    hover=tuple(.8*v+.2*f for v,f in zip(mid,fg))
    return bg,mid,hover,fg,dim

def draw(state):
    c=bpy.context
    if c.area!=state.area or c.region!=state.region:return
    BG,SURF,PILL,FG,DIM=colors(c)
    wm=c.window_manager
    st=wm.mr_studio
    scale=min(1.8,max(.7,resolve_display_scale(c.preferences,None)*2*st.panel_zoom/100))
    side=lambda typ:max([r.width for r in c.area.regions if r.type==typ]+[0])
    left=side('TOOLS')
    right=c.region.width-side('UI')
    H=c.region.height
    scale=min(scale,(right-left-26)/PANEL_WIDTH,(H-70)/534)
    if scale<.45:
        state.hits=[]
        return
    W=PANEL_WIDTH
    h=header_height(True) if state.small else 534
    x,y=panel_clamp(state.pos or (left+24,H-76-h*scale),(W*scale,h*scale),(left,6,right,H-36),margin=10)
    state.origin=x,y
    state.hits=[]
    shader=gpu.shader.from_builtin('UNIFORM_COLOR')
    def box(a,b,w,d,color,r=8,key=None):
        if key:state.hits.append((x+a*scale,y+(h-b-d)*scale,w*scale,d*scale,key))
        _rect(shader,x+a*scale,y+(h-b-d)*scale,w*scale,d*scale,color)
    def size(n):blf.size(0,max(8,round(n*scale)))
    def text(a,b,s,n=14,color=FG,width=375,center=False):
        size(n)
        s=str(s).replace('\n',' ')
        if blf.dimensions(0,s)[0]>width*scale:
            s=s[:140]
            while s and blf.dimensions(0,s+'…')[0]>width*scale:s=s[:-1]
            s+='…'
        offset=-blf.dimensions(0,s)[0]/2 if center else 0
        blf.color(0,*color)
        blf.position(0,round(x+a*scale+offset),round(y+(h-b)*scale),0)
        blf.draw(0,s)
    def lines(a,b,s,count=3,width=360):
        size(14)
        line=''
        for ch in str(s)[:600]:
            if ch=='\n' or blf.dimensions(0,line+ch)[0]>width*scale:
                text(a,b,line,14,FG,width)
                b+=21
                count-=1
                if count<=0:return
                line=''
            if ch!='\n':line+=ch
        if count:text(a,b,line,14,FG,width)
    def btn(a,b,w,label,key,on=False,strong=False,d=30):
        bg=ACCENT if strong or on else PILL if state.hover==key else SURF
        box(a,b,w,d,bg,8,key)
        text(a+w/2,b+d/2+5,label,14,ICE if strong or on else FG,w-8,True)
    old=gpu.state.blend_get()
    gpu.state.blend_set('ALPHA')
    try:
        box(-1,-1,W+2,h+2,(.038,.04,.045,.97))
        box(0,0,W,h,BG,16,'drag')
        box(0,0,W,header_height(True),tuple(.82*t for t in BG[:3])+(1.,))
        logo(x+13*scale,y+(h-39)*scale,scale)
        text(102,32,'MRelay',15,FG,65)
        text(163,32,'0.1',12,DIM,30)
        btn(196,11,65,'历史','history')
        btn(267,11,64,str(st.panel_zoom)+'%','zoom')
        btn(337,11,30,'+' if state.small else '−','min')
        btn(373,11,30,'×','close')
        if state.small:return
        for i,(key,v) in enumerate([('PLAN','制作规划'),('CHAT','对话'),('SKILLS','技能'),('TIMER','定时任务')]):
            btn(16+i*97,56,96,v,'tab:'+key,st.section==key)
        chat=wm.mr_chat
        run=wm.mr_run
        ui=wm.mrelay_skills
        act=automation.active
        revision=bool(st.proposal or act or st.busy)
        if st.section=='SKILLS':
            btn(16,100,298,ui.query or '搜索技能名称或英文 ID','search')
            btn(321,100,82,'重载','reload')
            items=[(i,it) for i,it in enumerate(ui.catalog) if _matches(it,ui.query)]
            pg=min(state.page,max(0,(len(items)-1)//8))
            for n,(i,item) in enumerate(items[pg*8:pg*8+8]):
                btn(16+n%2*197,143+n//2*38,190,item.name,'skill:'+str(i),ui.selected==i)
            text(22,326,f'{len(items)} 项技能   ·   {pg+1} / {max(1,(len(items)+7)//8)}',14,DIM)
            btn(273,305,62,'上一页','prev')
            btn(341,305,62,'下一页','next')
            if ui.selected<len(ui.catalog) and any(i==ui.selected for i,_ in items):
                item=ui.catalog[ui.selected]
                text(20,369,item.name,17,FG)
                lines(20,396,item.detail,2,375)
                if ui.last_file:btn(16,430,378,'打开结果目录','result')
                elif ui.status and not ui.status.startswith('已载入'):text(20,451,ui.status,13,DIM)
                btn(16,476,112,'用于规划','link')
                btn(135,476,110,'填入对话','use')
                from ..skills.actions import available,label
                if available(item.key):btn(252,476,151,label(item.key),'action',strong=True)
                else:btn(252,476,151,'技能详情','details')
            return
        if st.section=='TIMER':
            cfg=wm.mr_schedule
            text(20,118,'定时规划',18)
            btn(272,99,131,'管理定时任务','timer',strong=True)
            jobs=json.loads(cfg.snapshot or '[]')
            if not jobs:text(20,170,'暂无定时任务',15,DIM)
            from ..scheduling import when
            for i,job in enumerate(jobs[:6]):
                b=146+57*i
                text(22,b+16,job['brief'],15)
                text(22,b+39,when(job['due']) if job['enabled'] else '已暂停或结束',13,DIM)
            text(20,507,'到时生成计划，审批后执行',14,DIM)
            return
        plan=st.section=='PLAN'
        if plan and revision:
            text(20,114,st.brief,15)
            if st.busy:
                lines(20,154,st.status,5)
            elif act and not act['awaiting']:
                text(20,153,run.status,15,FG)
                for i,role in enumerate(act['steps'][:6]):
                    text(24,180+i*20,f'{i+1}    {role}',14,FG if i<=act['index'] else DIM)
                btn(18,302,116,'继续' if act['paused'] else '暂停','pause')
                btn(145,302,115,'步骤控制','details')
                btn(271,302,131,'停止','stop')
            elif st.proposal:
                p=json.loads(st.proposal)
                model=p['model']
                text(20,147,'待审批',16,FG)
                text(20,179,'主体    '+(f"新建 {len(model['parts'])} 个部件" if model['source']=='create' else '当前选区' if model['source']=='selection' else '请修订目标'))
                from ..production import shots
                text(20,205,'镜头    '+shots.MODES.get(p['camera']['motion'],'沿用相机')+'    '+str(p['camera']['lens'])+' mm')
                lines(20,235,p['review']['reason'],2)
                text(20,285,' · '.join(automation.schedule(p,run.usd,run.preview)),13,DIM)
                btn(18,302,110,'放弃计划','discard')
                btn(138,302,265,'检查参数与审批','details',strong=True)
        elif plan:
            text(20,122,'当前场景',15,DIM)
            text(20,157,c.scene.name,22)
            text(20,188,f'{len(c.scene.objects)} 个对象     /     已选 {len(c.selected_objects)}     /     第 {c.scene.frame_current} 帧',14,DIM)
            box(16,207,387,1,PILL,0)
            btn(302,216,101,'制作工具','toolbox')
            text(20,238,'组队分工' if st.team else '单人执行',15,FG)
            if st.team:
                for i,(k,v) in enumerate(list(crew.NAMES.items())[1:]):
                    btn(16+98*i,252,93,v,'role:'+k,st.recipient==k)
            else:text(20,270,'规划    ›    审批    ›    制作    ›    复核',15)
            if run.destination:btn(16,302,137,'查看交付记录','details')
            text(165 if run.destination else 20,322,run.status or st.status,13,DIM,230 if run.destination else 377)
        else:
            text(20,118,chat.pending or chat.prompt or '持续对话 · ACP',15,FG)
            lines(20,151,chat.reply or chat.status,7,370)
            btn(16,302,132,'对话与引用','details')
            if chat.reply:btn(160,302,132,'转到规划','brief')
            if chat.busy:btn(305,302,96,'取消','cancel')
        ly=composer_layout(388,30,190,106,96,side_buttons=2)
        box(16,348,388,1,PILL)
        a=16+ly.padding
        if plan:
            btn(a,359,63,'组队','team',st.team)
            btn(a+68,359,63,'演示','demo',st.demo)
            if st.demo:btn(a+136,359,60,'逐步' if st.speed=='STEP' else st.speed+'×','speed',True)
            btn(392-ly.permission_width,359,ly.permission_width,'审批设置','details')
        else:
            btn(a,359,120,'附场景摘要','scene',chat.scene_info)
            btn(286,359,106,'新对话','new')
        field=(run.change if revision else st.brief) if plan else chat.question
        box(a,396,ly.inner_width,64,tuple(v*.68 for v in BG[:3])+(1.,),0,'input')
        if field:lines(a+11,418,field,2,ly.inner_width-22)
        else:text(a+11,433,('补充或修改计划' if revision else '输入制作目标') if plan else '输入消息',15,DIM)
        btn(a,475,60,'技能','tab:SKILLS',bool(st.skill))
        btn(a+67,475,81,crew.NAMES.get(st.recipient,'全部'),'recipient')
        if st.skill:text(a+157,495,next((i.name for i in ui.catalog if i.key==st.skill),st.skill),13,FG,96)
        btn(392-ly.send_width,475,ly.send_width,('提交修改' if revision else '生成计划') if plan else '发送','send',strong=True)
    finally:gpu.state.blend_set(old)
