# SPDX-License-Identifier: GPL-3.0-only
"""Viewport-only drawing. No OS mouse emulation or synthetic key presses."""
import math

import bpy
import blf
import gpu
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from .motion import drag_point, pointer

from .. import palette as p

COLORS = dict.fromkeys(("建模", "摄影", "灯光", "复核", "导出"), p.ACCENT)
WHITE = p.TEXT
_RING = tuple((7*math.cos(i*math.pi/12),7*math.sin(i*math.pi/12)) for i in range(25))


def viewport_bounds(ctx):
    """Work in region pixels. Preserve native Blender side panels even without the desk."""
    from .. import workbench
    area = getattr(ctx, "area", None)
    region=ctx.region
    left,bottom,right,top=0,0,region.width,region.height
    for r in getattr(area,"regions",()):
        if r.type not in {"TOOLS","UI","HEADER","TOOL_HEADER","ASSET_SHELF","ASSET_SHELF_HEADER"} or min(r.width,r.height)<=1:
            continue
        x,y=r.x-region.x,r.y-region.y
        if x>=right or x+r.width<=left or y>=top or y+r.height<=bottom:continue
        if r.type in {"TOOLS","UI"}:
            if x<=0:left=max(left,x+r.width)
            elif x+r.width>=region.width:right=min(right,x)
        elif y<=0:bottom=max(bottom,y+r.height)
        elif y+r.height>=region.height:top=min(top,y)
    if __package__.startswith("MRelayStudio."):
        from ...src.ui.internal_header import current
        app=current(ctx)
        if app and app.screen_width and app.screen_height:
            from ...src.studio.gui.window_bounds import get_scene_content_rect
            rect=get_scene_content_rect(app)
            sx,sy=region.width/app.screen_width,region.height/app.screen_height
            left=max(left,rect.x_min*sx)
            right=min(right,rect.x_max*sx)
            top=min(top,region.height-rect.y_min*sy)
            bottom=max(bottom,region.height-rect.y_max*sy)
    bounds = getattr(workbench,"viewport_bounds",None)
    if bounds is None:
        return left,bottom,right,top
    x,y,r,t = bounds(ctx)
    return max(x,left),max(y,bottom),min(r,right),min(t,top)


def world_point(step):
    if step.obj:
        return step.obj.matrix_world @ Vector(step.local)
    return Vector(step.world)


def project(ctx, point):
    value = view3d_utils.location_3d_to_region_2d(ctx.region, ctx.region_data, point)
    return tuple(value) if value is not None and all(map(math.isfinite, value)) else None


def visible_steps(settings):
    latest = {}
    for index in range(min(settings.index, len(settings.steps)-1), -1, -1):
        step = settings.steps[index]
        if step.role not in latest:
            latest[step.role] = (index,step)
        if len(latest) == len(COLORS):
            break
    return list(reversed(latest.values()))


def _shape(shader, kind, points, color):
    batch = batch_for_shader(shader,kind,{"pos": points})
    shader.bind()
    shader.uniform_float("color",color)
    batch.draw(shader)


def _rect(shader,x,y,w,h,color):
    _shape(shader,'TRIS',[(x,y),(x+w,y),(x+w,y+h),(x,y),(x+w,y+h),(x,y+h)],color)


def _text(x,y,text,color,size=13,width=240):
    blf.size(0,size)
    blf.color(0,*color)
    blf.position(0,x,y,0)
    if blf.dimensions(0,text)[0] > width:
        lo,hi=0,len(text)
        while lo<hi:
            mid=(lo+hi+1)//2
            if blf.dimensions(0,text[:mid]+"…")[0]<=width:
                lo=mid
            else:
                hi=mid-1
        text=text[:lo]+"…"
    blf.draw(0,text)


def draw():
    ctx = bpy.context
    if not ctx.region_data or not hasattr(ctx.scene, 'mr_demo'):
        return
    cfg = ctx.scene.mr_demo
    if not cfg.show or not cfg.steps:
        return
    from .demo_bar import geometry,snapshot
    from .. import automation
    if automation.active and automation.active.get('stage'):
        return
    left,bottom,right,height=viewport_bounds(ctx)
    left+=16
    right-=18
    bar=geometry(ctx,snapshot(ctx)) if ctx.space_data.show_gizmo else None
    floor=bar[0][1]+bar[0][3]+16 if bar else bottom+14
    if right-left < 130 or height-floor < 100:
        return
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    old = gpu.state.blend_get()
    gpu.state.blend_set('ALPHA')
    try:
        items = visible_steps(cfg)
        if not items:
            return
        spacing = min(52,(height-16-floor)/len(items))
        if spacing<18:
            return
        card_w = min(260, max(115, (right-left)*0.34))
        lines = []
        for lane,(index,step) in enumerate(items):
            color = p.ACCENT if index == cfg.index else p.MUTED
            top = height - 16 - lane*spacing
            anchor = (left+card_w,top-spacing*0.44)
            end = project(ctx,world_point(step))
            hidden = end is None or not (left <= end[0] <= right and floor <= end[1] <= height)
            if end is not None and step.has_target:
                end = (min(max(end[0],left+10),right-10), min(max(end[1],floor+10),height-12))
                origin = anchor
                if index == cfg.index and cfg.phase*3.2 < 1:
                    for previous in range(index-1,-1,-1):
                        prev = cfg.steps[previous]
                        if prev.role == step.role:
                            start = project(ctx,world_point(prev))
                            if start and left+10 <= start[0] <= right-10 and floor+10 <= start[1] <= height-12:
                                origin = start
                            break
                    end = drag_point(origin,end,cfg.phase*3.2)
                _shape(shader,'LINES',[anchor,end],(*color[:3],0.72))
                _shape(shader,'TRIS',pointer(end,anchor),color)
                ring = [(end[0]+x,end[1]+y) for x,y in _RING]
                _shape(shader,'LINE_STRIP',ring,color)
            lines.append((step,color,top,index,hidden))
        for step,color,top,index,hidden in lines:
            _rect(shader,left,top-spacing+3,card_w,spacing-3,p.RAISED if index==cfg.index else p.SURFACE)
            _rect(shader,left,top-spacing+3,3,spacing-3,color)
            label=step.role+'   '+(step.obj.name if step.obj else step.target)
            if hidden and step.has_target:
                label += ' · 画外'
            if spacing > 40:
                _text(left+10,top-18,label,color,13,card_w-18)
                _text(left+10,top-36,step.message,p.TEXT,12,card_w-18)
            else:
                _text(left+8,top-spacing+6,label,color,11,card_w-14)
    finally:
        gpu.state.blend_set(old)
