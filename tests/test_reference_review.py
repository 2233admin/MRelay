# SPDX-License-Identifier: GPL-3.0-only
"""Blender --factory-startup -b --python-exit-code 1 --python tests/test_reference_review.py"""
import base64
import json
from pathlib import Path
import sys

import bpy

assert bpy.app.background
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from MRelay.automation import modeling_plan as mp

ctx = bpy.context
bpy.ops.mesh.primitive_cube_add(size=2)
cube = ctx.object
cube.location = (1, 2, 0)
im = bpy.data.images.new('Calibration', width=160, height=160)
im.generated_color = (1, 1, 1, 1)


def target(center, origin='observed'):
    x = 80+center*20
    return dict(image=im.name, origin=origin, anchor=[80, 80], pixels_per_unit=20,
                outline=[[x-20, 60], [x+20, 60], [x+20, 100], [x-20, 100]])


def review(**params):
    result = mp.step(ctx, 'reference_review', objects=[cube.name], **params)
    json.dumps(result, allow_nan=False)
    return result


views = dict(front=target(1), right=target(2), left=target(-2), back=target(-1, 'inferred'))
before = set(bpy.data.objects), set(bpy.data.images), ctx.object, ctx.scene.camera
exact = review(views=views)
assert all(v['iou'] == 1 for v in exact['views'].values())
assert exact['views']['back']['origin'] == 'inferred'
assert exact['image_order'] == list(views)
assert all(base64.b64decode(x).startswith(b'\x89PNG') for x in exact['previews'].values())
group = bpy.data.collections.new('Saved')
group['design'] = json.dumps(dict(views=views))
cube.location.y += 1
moved = review(collection=group.name, preview=False)
assert not moved['previews'] and moved['views']['front']['iou'] == 1
for key in ['left', 'right']:
    result = moved['views'][key]
    assert abs(result['iou']-1/3) < .0001
    assert result['worst_row']['mismatch_px'] == 40
roi = dict(views['right'], crop=[120, 60, 140, 100])
assert review(views={'right': roi})['views']['right']['iou'] == 1
for bad in [[0, 0, 161, 100], [0, 10, 12, 10], [0, 0, 20, 20]]:
    try:
        review(views={'right': dict(roi, crop=bad)})
    except ValueError:
        continue
    raise AssertionError('Invalid crop accepted')
cube.location.y -= 1
assert review(collection=group.name)['views']['left']['iou'] == 1
assert before == (set(bpy.data.objects), set(bpy.data.images), ctx.object, ctx.scene.camera)
print('REFERENCE REVIEW PASS')
