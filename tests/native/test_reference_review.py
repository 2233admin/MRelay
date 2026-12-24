# SPDX-License-Identifier: GPL-3.0-only
"""Blender --factory-startup -b --python-exit-code 1 --python tests/test_reference_review.py"""
import base64
import json
from pathlib import Path
import sys

import bpy

assert bpy.app.background
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools'))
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

# A front panel masks the left half of the garment. Moving it behind must
# restore visibility even though its 2D projection is unchanged.
bpy.ops.mesh.primitive_cube_add(size=2, location=(.5, 0, 0))
panel = ctx.object
panel.scale.x = .5
visible = dict(views['front'], outline=[[100,60],[120,60],[120,100],[100,100]])
layers = dict(skirt=dict(objects=[cube.name], views={'front': views['front']}),
              exposed=dict(objects=[cube.name], occluders=[panel.name], views={'front': visible}))


def layered():
    result = mp.step(ctx, 'reference_review', layers=layers)
    json.dumps(result, allow_nan=False)
    assert result['image_order'] == ['skirt/front', 'exposed/front']
    assert result['layers']['skirt']['views']['front']['iou'] == 1
    return result['layers']['exposed']['views']['front']


assert layered()['iou'] == 1 and layered()['hidden_fraction'] == .5
panel.location.y = 5
assert layered()['iou'] == .5 and layered()['hidden_fraction'] == 0
mask = bpy.data.images.new('Panel mask', width=160, height=160)
import numpy as np
buf = np.zeros((160,160,4), dtype=np.float32)
buf[60:100,80:120] = 1
mask.pixels.foreach_set(buf.ravel())
visible.pop('outline')
visible['mask'] = mask.name
assert layered()['iou'] == 1
print('LAYER DEPTH AND MASK PASS')

# Reversing the camera must swap visibility on both depth axes.
panel.scale = (1,1,1)
for side, opposite, axis, offset in [('front','back',1,-3), ('right','left',0,3)]:
    panel.location = cube.location.copy()
    panel.location[axis] += offset
    checks = {'base': dict(objects=[cube.name], occluders=[panel.name],
                           views={k:views[k] for k in (side, opposite)})}
    scores = mp.step(ctx, 'reference_review', layers=checks, preview=False)['layers']['base']['views']
    assert scores[side]['hidden_fraction'] == 1 and scores[side]['iou'] == 0
    assert scores[opposite]['hidden_fraction'] == 0 and scores[opposite]['iou'] == 1
print('FOUR DIRECTION OCCLUSION PASS')
