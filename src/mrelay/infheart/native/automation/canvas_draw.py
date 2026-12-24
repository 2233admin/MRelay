# SPDX-License-Identifier: GPL-3.0-only
"""POST_PIXEL canvas compositor. Ink is premultiplied and independent of the snapshot."""
import math
import blf
import gpu
import imbuf
import numpy as np
from gpu_extras.batch import batch_for_shader

_cache = {}


def clear():
    _cache.clear()


def fit(ctx, image):
    """Centered image bounds, in bottom-left region pixel coordinates."""
    iw, ih = image.size
    rw, rh = ctx.region.width, ctx.region.height
    if min(iw, ih, rw, rh) <= 0:
        return 0., 0., 0., 0.
    scale = min(rw / iw, rh / ih)
    w, h = iw * scale, ih * scale
    return (rw-w)*.5, (rh-h)*.5, w, h


def _mask_text(w, h, x, y, size, text):
    result = imbuf.new((w,h))
    try:
        with result.with_buffer(write=True) as pixels:
            np.asarray(pixels).fill(0)
        with blf.bind_imbuf(0, result):
            blf.size(0, min(1024, max(1, round(size))))
            blf.color(0, 1, 1, 1, 1)
            for i,line in enumerate(text.splitlines()):
                blf.position(0, x, y - i * size * 1.25, 0)
                blf.draw_buffer(0, line)
        with result.with_buffer() as pixels:
            return np.asarray(pixels)[:,:,3].astype(np.float32)/255.
    finally:
        result.free()


def _stroke(mask, pts, width):
    h,w = mask.shape
    prev = pts[0]
    for px, py, pressure in pts:
        x0,y0,r0 = prev
        prev = px,py,pressure
        a,b = x0*w, y0*h
        dx,dy = px*w-a, py*h-b
        r0,r1 = r0*width*.5, pressure*width*.5
        radius = max(r0,r1)
        if not radius:
            continue
        # Subdivide long diagonal strokes to avoid allocating a full-frame grid per segment.
        count = max(1, math.ceil(max(abs(dx),abs(dy))/128))
        for i in range(count):
            ta,tb=i/count,(i+1)/count
            xa,xb = sorted((a+dx*ta,a+dx*tb))
            ya,yb = sorted((b+dy*ta,b+dy*tb))
            left,right = max(0,int(xa-radius-1)),min(w,math.ceil(xb+radius+1))
            bottom,top = max(0,int(ya-radius-1)),min(h,math.ceil(yb+radius+1))
            if left>=right or bottom>=top:
                continue
            u = np.arange(left,right,dtype=np.float32)[None,:]+(.5-a)
            v = np.arange(bottom,top,dtype=np.float32)[:,None]+(.5-b)
            length2=dx*dx+dy*dy
            t=np.clip((u*dx+v*dy)/length2,ta,tb) if length2 else 1.
            r = r0+(r1-r0)*t
            coverage = np.clip(r+.5-np.hypot(u-t*dx,v-t*dy),0,1)
            area=mask[bottom:top,left:right]
            np.maximum(area,coverage,out=area)


def raster(w,h,notes,rgba=None):
    """Float RGBA in display sRGB, origin bottom left. Erasers remove only earlier ink."""
    if rgba is None:
        rgba=np.zeros((h,w,4),dtype=np.float32)
    for note in notes:
        try:
            kind=note['kind']
            points=np.asarray(note['points'],dtype=np.float64)
            width=float(note['width'])*h
            if kind not in ('pen','erase','text') or points.ndim!=2 or points.shape[1]!=3 or not len(points):
                continue
            if not np.isfinite(points).all() or not 0<width<=h:
                continue
            points=np.clip(points,0,1)
            if kind!='erase':
                color=bytes.fromhex(note['color'].lstrip('#'))
                if len(color)!=3:
                    continue
                rgb=np.array(tuple(color),dtype=np.float32)/255.
        except (ValueError,TypeError,KeyError,AttributeError,OverflowError):
            continue
        if kind=='text':
            mask=_mask_text(w,h,points[0,0]*w,points[0,1]*h,width,str(note.get('text','')))
        else:
            # Allocate only the touched rectangle; pressure and fixed width remain in pixels.
            points[:,:2]*=(w,h)
            x0,y0=np.maximum(0,np.floor(points[:,:2].min(axis=0)-width*.5-1).astype(int))
            x1,y1=np.minimum((w,h),np.ceil(points[:,:2].max(axis=0)+width*.5+1).astype(int))
            mask=np.zeros((y1-y0,x1-x0),np.float32)
            points[:,:2]-=(x0,y0)
            points[:,:2]/=(x1-x0,y1-y0)
            _stroke(mask,points,width)
        if kind=='text':
            x0,y0,x1,y1=0,0,w,h
        alpha=mask[...,None]
        layer=rgba[y0:y1,x0:x1]
        layer*=1.-alpha
        if kind!='erase':
            layer[:,:,:3]+=alpha*rgb
            layer[:,:,3:]+=alpha
    return rgba


def _quad(texture,bounds,shader_name):
    x,y,w,h=bounds
    shader=gpu.shader.from_builtin(shader_name)
    batch=batch_for_shader(shader,'TRI_FAN',dict(
        pos=((x,y),(x+w,y),(x+w,y+h),(x,y+h)),
        texCoord=((0,0),(1,0),(1,1),(0,1))))
    shader.bind()
    shader.uniform_sampler('image',texture)
    batch.draw(shader)


def draw(ctx,image,notes):
    bounds=fit(ctx,image)
    if not bounds[2]:
        return
    blend=gpu.state.blend_get()
    depth=gpu.state.depth_test_get()
    try:
        gpu.state.depth_test_set('NONE')
        gpu.state.blend_set('ALPHA_PREMULT' if image.alpha_mode=='PREMUL' else 'ALPHA')
        _quad(gpu.texture.from_image(image),bounds,'IMAGE_SCENE_LINEAR_TO_REC709_SRGB')
        if not notes:
            return
        scale=min(1.,2048/max(bounds[2:]))
        w,h=[max(1,round(x*scale)) for x in bounds[2:]]
        key=(ctx.window.as_pointer() if getattr(ctx,'window',None) else 0,w,h)
        signatures=tuple(map(repr,notes))
        previous=_cache.get('signatures',())
        if _cache.get('key')!=key or signatures!=previous:
            append=_cache.get('key')==key and signatures[:len(previous)]==previous
            prior=_cache.get('pixels') if append else None
            clear()
            data=raster(w,h,notes[len(previous):] if append else notes,prior)
            buf=gpu.types.Buffer('FLOAT',data.size,data.ravel())
            texture=gpu.types.GPUTexture((w,h),format='RGBA8',data=buf)
            _cache.update(key=key,texture=texture,pixels=data,signatures=signatures)
        gpu.state.blend_set('ALPHA_PREMULT')
        _quad(_cache['texture'],bounds,'IMAGE')
    finally:
        gpu.state.depth_test_set(depth)
        gpu.state.blend_set(blend)
