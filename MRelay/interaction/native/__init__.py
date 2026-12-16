# SPDX-License-Identifier: GPL-3.0-only
"""Frame bridge for upstream guide_marks and demo_marks in Blender POST_PIXEL."""
from pathlib import Path
import sys
import time
from mathutils import Matrix

_backend = None
_previous = 0.


def _load():
    vendor = str(Path(__file__).parent / "lib")
    sys.path.insert(0, vendor)
    try:
        from .app.renderer import Renderer
        return Renderer()
    finally:
        sys.path.remove(vendor)


def shutdown():
    global _backend
    if _backend:
        _backend.shutdown()
        _backend = None


def _stage(imgui, font, frame, hits, h, unit):
    from .components import stage_bar as bar
    left,top,width,seq,job,rows,state,role=frame
    labels=bar.StageBarLabels("暂停","继续","速度","直接完成","停止","关闭","成员控制",expand="展开分工",collapse="收起")
    fonts=bar.DemoBarFonts(font,font)
    items=[]
    for name,color in rows:
        t=seq.get(name)
        tone=bar.StageRowTone.PAUSED if t.paused else bar.StageRowTone.PLAYING if name==role else bar.StageRowTone.WAITING
        text="暂停" if t.paused else state if name==role else "等待"
        items.append(bar.StageRow(name,name,f"{text} · {t.step.caption}",f"{t.index+1}/{len(t.steps)}",color=color,tone=tone))
    spec=bar.StageBarSpec(f"演示 · {len(items)} 人",tuple(items),labels,paused=job['paused'],
        speed="逐步" if seq.speed=="STEP" else seq.speed+"x",
        approve="放行" if seq.get(role).waiting=="approve" else "",
        collapsible=True,expanded=seq.expanded,progress=bar.StageProgress(f"{seq.progress(job):.0%}",seq.progress(job)))
    from dataclasses import replace
    limit=seq.bar_height_limit
    ideal_w,ideal_h=bar.stage_bar_size(spec,fonts,unit=1.)
    if spec.expanded and ideal_h*unit>limit:
        spec=replace(spec,expanded=False)
        ideal_w,ideal_h=bar.stage_bar_size(spec,fonts,unit=1.)
    unit=min(unit,(width-4)/(ideal_w+12),limit/max(1.,ideal_h))
    if unit<.5:return
    sw,sh=bar.stage_bar_size(spec,fonts,unit=unit)
    sw=min(width,sw+12*unit)
    pos=(left+(width-sw)/2,h-top)
    seq.bar_bounds=(pos[0],top-sh,sw,sh)
    imgui.set_next_window_pos((0.,0.))
    imgui.set_next_window_size((float(imgui.get_io().display_size[0]),float(h)))
    flags=imgui.WindowFlags
    imgui.begin("##MRelayStage",flags=flags.NO_DECORATION|flags.NO_BACKGROUND|flags.NO_SAVED_SETTINGS|flags.NO_MOVE|flags.NO_SCROLL_WITH_MOUSE)
    try:
        imgui.set_cursor_screen_pos(pos)
        result=bar.draw_stage_bar("##MRelayActions",spec,fonts,(sw,sh),unit=unit)
        for key,(x,y,w,hh) in result.controls.items():
            hits.append((key[4:] if key.startswith("row:") else ":"+key,x,h-y-hh,w,hh))
    finally:
        imgui.end()


def render(ctx, marks, unit, hits, frame):
    global _backend, _previous
    if _backend is None:
        _backend = _load()
    from .app.renderer import imgui
    from .components import demo_marks as demo, guide_marks as guide
    backend = _backend
    old = imgui.get_current_context()
    backend.ensure_ctx()
    w,h=ctx.region.width,ctx.region.height
    backend.io.display_size=(w,h)
    backend.io.add_mouse_pos_event(*frame[3].mouse_pos.get(ctx.region.as_pointer(),(-100,-100)))
    backend.io.display_framebuffer_scale=(1,1)
    now=time.monotonic()
    backend.io.delta_time=max(.001,min(.1,now-_previous))
    _previous=now
    backend.set_mvp_matrix(Matrix(((1,0,0,0),(0,-1,0,h),(0,0,1,0),(0,0,0,1))),
        Matrix.Identity(4),Matrix(((2/w,0,0,-1),(0,2/h,0,-1),(0,0,1,0),(0,0,0,1))))
    try:
        imgui.new_frame()
        try:
            dl=imgui.get_foreground_draw_list()
            font=backend.font_manager.medium_font
            _stage(imgui,font,frame,hits,h,unit)
            for role,tip,color,badge,card in marks:
                point=(tip[0],h-tip[1])
                spec=guide.GuidePointerSpec(color=color,badge=badge)
                guide.draw_guide_pointer(dl,point,spec,font=font,unit=unit)
                if card is None:continue
                x,y,label,step=card
                y=h-y
                def chip(text,y):
                    item=guide.GuideChipSpec(text,color=color)
                    cw,ch=guide.guide_chip_size(item,font,unit)
                    guide.draw_guide_chip(dl,(x,y,cw,ch),item,font=font,unit=unit)
                    hits.append((role,x,h-y-ch,cw,ch))
                    return y+ch+3*unit
                y=chip(label,y)
                if step and step.keys:
                    y=chip(" › ".join(step.path),y)
                    demo.draw_key_caps(dl,(x,y),step.keys,font=font,unit=unit)
        finally:
            imgui.render()
        backend.render(imgui.get_draw_data())
    finally:
        if old is not None and old is not backend._ctx:
            imgui.set_current_context(old)
