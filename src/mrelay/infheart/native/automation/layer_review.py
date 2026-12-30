# SPDX-License-Identifier: GPL-3.0-only
"""Pixel-center depth tests for opaque garment and character components."""
import math
import numpy as np
import bpy

from .reference_blockout import calibrate
from .view_fit import _geometry, _AXES, _outline, _at


def _depth(tris, side, region, shape, elevation=0):
    # Greater depth is closer to the camera. Never assume garment order at a pixel.
    axis, sign = _AXES[side]
    h, w = shape
    l, bottom, r, top = region
    proj = tris[:, :, [axis, 2, 1-axis]].copy()
    if type(elevation) not in (float, int) or not -90 <= elevation <= 90:
        raise ValueError('Elevation must be in degrees between -90 and +90')
    if elevation:
        angle = math.radians(elevation)
        z = proj[:, :, 1].copy()
        near = proj[:, :, 2]*(sign if axis else -sign)
        proj[:, :, 1] = z*math.cos(angle)-near*math.sin(angle)
        proj[:, :, 2] = (near*math.cos(angle)+z*math.sin(angle))*(sign if axis else -sign)
    proj[:, :, 0] = (proj[:, :, 0]*sign-l)*w/(r-l)-.5
    proj[:, :, 1] = (top-proj[:, :, 1])*h/(top-bottom)-.5
    proj[:, :, 2] *= sign if axis else -sign
    depth = np.full(shape, -np.inf)
    a, b, c = proj.transpose(1, 0, 2)
    u, v = b-a, c-a
    det = u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]
    lo = np.ceil(proj[:, :, :2].min(axis=1)).clip(0, [w, h]).astype(int)
    hi = (np.floor(proj[:, :, :2].max(axis=1))+1).clip(0, [w, h]).astype(int)
    valid = (abs(det) > 1e-12) & (hi > lo).all(axis=1)
    if (hi[valid]-lo[valid]).prod(axis=1).sum() > 30000000:
        raise ValueError('Excessive depth overlap. Isolate fewer layers')
    wide = hi[:, 0]-lo[:, 0]
    many = wide*(hi[:, 1]-lo[:, 1])
    for i in np.flatnonzero(valid & (many > 600)):
        x, y = lo[i]
        end, stop = hi[i]
        dx = np.arange(x, end)-a[i, 0]
        dy = np.arange(y, stop)[:, None]-a[i, 1]
        t = (dx*v[i, 1]-dy*v[i, 0])/det[i]
        s = (dy*u[i, 0]-dx*u[i, 1])/det[i]
        inside = (t >= -1e-9) & (s >= -1e-9) & (s+t <= 1+1e-9)
        z = a[i, 2]+t*u[i, 2]+s*v[i, 2]
        tile = depth[y:stop, x:end]
        np.maximum(tile, z, out=tile, where=inside)
    # Dense meshes are mostly tiny triangles. Take every pixel of their boxes at once, a million at a time.
    ids = np.flatnonzero(valid & (many <= 600))
    wide, many = wide[ids], many[ids]
    for part in np.split(np.arange(len(ids)), np.flatnonzero(np.diff(np.cumsum(many)//1000000))+1):
        n = many[part]
        step = np.arange(n.sum())-np.repeat(np.cumsum(n)-n, n)
        row, column = np.divmod(step, np.repeat(wide[part], n))
        i = np.repeat(ids[part], n)
        x, y = lo[i, 0]+column, lo[i, 1]+row
        dx, dy = x-a[i, 0], y-a[i, 1]
        t = (dx*v[i, 1]-dy*v[i, 0])/det[i]
        s = (dy*u[i, 0]-dx*u[i, 1])/det[i]
        inside = (t >= -1e-9) & (s >= -1e-9) & (s+t <= 1+1e-9)
        z = a[i, 2]+t*u[i, 2]+s*v[i, 2]
        np.maximum.at(depth, (y[inside], x[inside]), z[inside])
    return depth


def _target(view, contour, frame, region, shape):
    h, w = shape
    if 'mask' in view:
        im = bpy.data.images.get(view['mask'])
        if not im or tuple(im.size) != tuple(frame[0].size):
            raise ValueError('Mask must match the source image dimensions')
        x, y, r, b = frame[1]
        ix = x + ((np.arange(w)+.5)*(r-x)/w).astype(int)
        iy = y + ((np.arange(h)+.5)*(b-y)/h).astype(int)
        iw, ih = im.size
        buf = np.empty(iw*ih*4, dtype=np.float32)
        im.pixels.foreach_get(buf)
        rgba = buf.reshape(ih, iw, 4)[ih-1-iy[:, None], ix]
        return (rgba[:, :, 0] >= .5) & (rgba[:, :, 3] >= .5)
    p = _outline(contour)
    q = np.roll(p, -1, axis=0)
    l, bottom, r, top = region
    mask = np.zeros(shape, dtype=bool)
    for j in range(h):
        z = top-(j+.5)*(top-bottom)/h
        cross = (p[:, 1] > z) != (q[:, 1] > z)
        edges = np.sort(_at(p[cross], q[cross], z))
        for start, end in np.ceil((edges-l)*w/(r-l)-.5).clip(0, w).astype(int).reshape(-1, 2):
            mask[j, start:end] = True
    return mask


def review_layers(ctx, layers, preview):
    from .reference_review import _frame, _triptych, _shape, check_size, LEGEND
    if not isinstance(layers, dict) or not 1 <= len(layers) <= 16:
        raise ValueError('Provide 1 to 16 named layers')
    results, images = {}, {}
    count = 0
    for name, layer in layers.items():
        objects = layer['objects']
        blockers = layer.get('occluders', [])
        if not name or not isinstance(objects, list) or not objects or not isinstance(blockers, list):
            raise ValueError('Name each layer and supply target meshes and optional occluders')
        views = {side:dict(spec, outline=spec.get('outline', [])) for side, spec in layer['views'].items()}
        count += len(views)
        if count > 16:
            raise ValueError('Split the review into at most 16 layer-view pairs per call')
        contours, measures = calibrate(views)
        tris, owner, names, _ = _geometry(ctx, objects+blockers)
        target = owner < len(objects)
        scores = {}
        for side, view in views.items():
            if 'mask' in view and view['outline']:
                raise ValueError('Choose either a mask or an outline per layer view')
            im, box, region = _frame(view)
            check_size(box)
            shape = _shape(box)
            want = _target(view, contours[side], (im, box), region, shape)
            area = int(want.sum())
            if not area:
                raise ValueError('Empty layer target. Check annotation and crop')
            elevation = view.get('elevation', 0)
            depth = _depth(tris[target], side, region, shape, elevation)
            full = np.isfinite(depth)
            got = full.copy()
            if blockers:
                got &= depth >= _depth(tris[~target], side, region, shape, elevation)
            error = (want ^ got).sum(axis=1)
            peak = int(error.argmax())
            scores[side] = dict(elevation=elevation, origin=view['origin'], frame=box, resolution=list(shape[::-1]),
                iou=float((want & got).sum()/(want | got).sum()),
                underfill=float((want & ~got).sum()/area), overfill=float((~want & got).sum()/area),
                hidden_fraction=float((full & ~got).sum()/max(1, int(full.sum()))),
                worst_row=None if not error[peak] else dict(
                    image_y=box[1]+(peak+.5)*(box[3]-box[1])/shape[0],
                    mismatch_px=float(error[peak])*(box[2]-box[0])/shape[1]))
            if preview:
                images[name+'/'+side] = _triptych(im, box, region, None, None, (want, got))
        results[name] = dict(mode='visible' if blockers else 'isolated', views=scores,
                             objects=names[:len(objects)], occluders=names[len(objects):], measurements=measures)
    return dict(operation='reference_review', layers=results, previews=images,
                image_order=list(images), legend=LEGEND)
