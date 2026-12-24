# SPDX-License-Identifier: GPL-3.0-only
"""Run in Blender factory startup with --python-exit-code 1."""
from pathlib import Path
import json
import sys
import base64
import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import modeling_plan as mp
from MRelay.automation.layer_review import _depth
from MRelay.automation.volume_review import _basis

ctx = bpy.context
bpy.ops.mesh.primitive_cube_add(location=(0, 0, 0))
front = ctx.object
bpy.ops.mesh.primitive_cube_add(location=(0, 3, 0))
rear = ctx.object
names = [front.name, rear.name]
snapshot = (ctx.object, ctx.scene.camera, set(bpy.data.images), set(bpy.data.objects))


def inspect(angles, preview=True):
    report = mp.step(ctx, 'reference_review', objects=names, inspect_angles=angles, preview=preview)
    json.dumps(report, allow_nan=False)
    assert report['scan_complete']
    assert snapshot == (ctx.object, ctx.scene.camera, set(bpy.data.images), set(bpy.data.objects))
    return report


result = inspect([[0, 0], [180, 0], [45, 25], [0, -80]])
assert result['findings']['part_crossing']['count'] == 0
assert result['frames'][0]['visible_fraction'][rear.name] == 0
assert result['frames'][1]['visible_fraction'][front.name] == 0
assert len(result['previews']) == 4 and all(base64.b64decode(data).startswith(b'\x89PNG')
                                             for data in result['previews'].values())
rear.location = (.47, 1.21, .18)
report = inspect([[45, 15]], False)
assert not report['previews'] and report['findings']['part_crossing']['count'] > 0
for invalid in ([], [[0, 91]], [[False, 10]], [[0, 0]]*9):
    try:
        inspect(invalid)
    except ValueError:
        continue
    raise AssertionError(invalid)
tri = np.array([[[.2, .1, 0.], [.5, -.1, .3], [-.7, .2, .2]]])
for side, yaw in [('front', 0), ('right', 90), ('left', -90), ('back', 180)]:
    args = ((-1, -1, 1, 1), (128, 128))
    a = _depth(tri, side, *args, elevation=20)
    b = _depth(tri @ _basis(yaw, 20).T, 'front', *args)
    assert np.isfinite(a).any() and np.allclose(a, b)
print('VOLUME, OCCLUSION, INTERSECTION AND ELEVATION PASS')
