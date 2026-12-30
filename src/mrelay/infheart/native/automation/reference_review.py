# SPDX-License-Identifier: GPL-3.0-only
"""Compare existing meshes against loaded annotations without changing the scene."""
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import numpy as np

from ..generation.local import save_png
from .reference_blockout import calibrate
from .view_fit import _measure, _outline, _spans, projections, _ROWS


def _box(view):
    image = bpy.data.images[view['image']]
    w, h = image.size
    box = view.get('crop', [0, 0, w, h])
    if not isinstance(box, list) or len(box) != 4 or any(type(v) != int for v in box):
        raise ValueError('crop requires four integer pixel edges')
    x, y, r, b = box
    if not (0 <= x < r <= w and 0 <= y < b <= h):
        raise ValueError('Invalid crop inside reference image')
    return image, box


def _frame(view):
    image, box = _box(view)
    x, y, r, b = box
    u, v = view['anchor']
    scale = view['pixels_per_unit']
    region = ((x-u)/scale, (v-b)/scale, (r-u)/scale, (v-y)/scale)
    return image, box, region


LEGEND = 'Reference with green target | mesh silhouette | gray overlap, red missing, cyan excess'


def _shape(box):
    x, y, r, b = box
    factor = min(1., 512/max(r-x, b-y))
    return max(1, round((b-y)*factor)), max(1, round((r-x)*factor))


def check_size(box):
    if (box[2]-box[0])*(box[3]-box[1]) > 16777216:
        raise ValueError('Expected at most 16 megapixels inside the crop')


def _sample_rgb(image, box):
    w, h = image.size
    x, y, r, b = box
    check_size(box)
    if len(image.pixels) != w*h*4:
        raise ValueError('Preview requires an RGBA buffer')
    height, width = _shape(box)
    pixels = np.empty(w*h*4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    ix = x + ((np.arange(width)+.5)*(r-x)/width).astype(int)
    iy = y + ((np.arange(height)+.5)*(b-y)/height).astype(int)
    ref = pixels.reshape(h, w, 4)[h-1-iy[:, None], ix]
    rgb = np.clip(ref[:, :, :3], 0, 1)
    if image.is_float:  # 8-bit pixels are stored as they are shown
        rgb = np.where(rgb <= .0031308, rgb*12.92, 1.055*rgb**(1/2.4)-.055)
    return rgb*ref[:, :, 3:] + (1-ref[:, :, 3:])


def reference_crop(ctx, views):
    """Preview loaded images before a mesh exists. Reuse returned frames for landmark input."""
    if not isinstance(views, dict) or not views or set(views) - {'front', 'left', 'right', 'back'}:
        raise ValueError('Expected one to four orthographic views')
    frames, images = {}, {}
    for name, view in views.items():
        if not isinstance(view, dict) or view.get('origin') not in ('observed', 'inferred'):
            raise ValueError('Label the reference origin')
        image, box = _box(view)
        rgb = _sample_rgb(image, box)
        frames[name] = dict(image=image.name, crop=box, sample_size=list(rgb.shape[1::-1]),
                            point_space='crop', origin=view['origin'])
        for key in ('anchor', 'pixels_per_unit'):
            if key in view:
                frames[name][key] = view[key]
        images[name] = _png(rgb)
    return dict(operation='reference_crop', frames=frames, previews=images)


def _triptych(image, box, region, p, triangles, masks=None):
    ref = _sample_rgb(image, box)
    height, width = ref.shape[:2]

    if masks is None:
        xmin, zmin, xmax, zmax = region
        q = np.roll(p, -1, axis=0)
        lo, mid, hi = triangles.transpose(1, 0, 2)
        masks = np.zeros((2, height, width), dtype=bool)
        for j in range(height):
            z = zmax-(j+.5)*(zmax-zmin)/height
            expected, actual, _ = _spans(p, q, lo, mid, hi, z)
            for mask, spans in zip(masks, (expected, actual)):
                edges = np.ceil((spans-xmin)*width/(xmax-xmin)-.5).clip(0, width).astype(int)
                for start, end in edges:
                    mask[j, start:end] = True
    want, got = masks
    model = np.full_like(ref, .97)
    model[got] = [.23, .29, .37]
    ref[want] = .69*ref[want]+.31*np.array([.08, .86, .60])
    diff = np.full_like(ref, .97)
    diff[want & got] = [.48, .55, .62]
    diff[want & ~got] = [1., .24, .19]
    diff[got & ~want] = [0., .67, .91]
    gap = np.ones((height, 4, 3))
    rgb = np.concatenate([ref, gap, model, gap, diff], axis=1)
    return _png(rgb)


def _png(rgb):
    with TemporaryDirectory() as folder:
        path = Path(folder)/'review.png'
        save_png(path, np.dstack((rgb, np.ones(rgb.shape[:2]))))
        return base64.b64encode(path.read_bytes()).decode('ascii')


def reference_review(ctx, objects=None, views=None, collection=None, preview=True, layers=None, inspect_angles=None):
    """Supply either annotated views or a blockout collection name to reuse its design."""
    if inspect_angles is not None:
        if any(v is not None for v in (layers, views, collection)) or type(preview) is not bool:
            raise ValueError('Angle inspection expects objects, inspect_angles and optional preview')
        from .volume_review import inspect_volume
        return inspect_volume(ctx, objects, inspect_angles, preview)
    if layers is not None:
        if any(v is not None for v in (objects, views, collection)) or type(preview) is not bool:
            raise ValueError('Layer review takes only layers and preview')
        from .layer_review import review_layers
        return review_layers(ctx, layers, preview)
    if type(preview) is not bool or (views is None) == (collection is None):
        raise ValueError('Specify views or collection, and a boolean preview flag')
    if collection is not None:
        group = bpy.data.collections.get(collection)
        if group is None or 'design' not in group:
            raise ValueError('No reference design on collection')
        views = json.loads(group['design'])['views']
    if isinstance(views, dict) and any(isinstance(v, dict) and 'elevation' in v for v in views.values()):
        raise ValueError('Use layers for elevated image comparisons')
    contours, measurements = calibrate(views)
    outlines = {key: _outline(spec) for key, spec in contours.items()}
    results, images = {}, {}
    for key, p, triangles, owners, names, bounds in projections(ctx, objects, outlines):
        view = views[key]
        image, box, region = _frame(view)
        score = _measure(p, triangles, owners, names, bounds, region if 'crop' in view else None)
        row = score['worst_row']
        if row:
            scale = view['pixels_per_unit']
            row['image_y'] = view['anchor'][1]-row['z']*scale
            row['mismatch_px'] = row['mismatch_width']*scale
        results[key] = dict(origin=view['origin'], frame=box, cropped='crop' in view, **score)
        if preview:
            images[key] = _triptych(image, box, region, p, triangles)
    return dict(operation='reference_review', rows=_ROWS, views=results,
                measurements=measurements, previews=images, image_order=list(images),
                legend=LEGEND)
