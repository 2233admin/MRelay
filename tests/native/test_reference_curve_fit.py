# SPDX-License-Identifier: GPL-3.0-only
"""blender -b --factory-startup --python-exit-code 1 -P tests/test_reference_curve_fit.py"""
import base64
import sys
from pathlib import Path

import bpy
import numpy as np

assert bpy.app.background
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation.modeling_plan import step

ctx = bpy.context
image = bpy.data.images.new('Two views', width=960, height=620)
parts = dict(front=dict(image=image.name, crop=[60, 100, 860, 500], origin='observed'))
r = step(ctx, 'reference_crop', views=parts)
assert base64.b64decode(r['previews']['front']).startswith(b'\x89PNG')
frame = r['frames']['front']
assert frame['sample_size'] == [512, 256]
front = dict(frame, anchor=[260, 300], pixels_per_unit=100, points={'p': [256, 128]})
side = dict(origin='inferred', anchor=[50, 100], pixels_per_unit=100, points={'p': [60, 100]})
views = dict(front=front, right=side)
assert step(ctx, 'reference_landmarks', views=views)['points']['p']['xyz'] == [2, .1, 0]

mesh = bpy.data.meshes.new('Control')
mesh.from_pydata([(i, 0, j) for j in range(3) for i in range(3)], [],
                 [(i, i+1, i+4, i+3) for i in (0, 1, 3, 4)])
mesh.update()
ids = mesh.attributes.new('point_id', 'INT', 'POINT')
for i, v in enumerate(ids.data):
    v.value = i+100
head = bpy.data.objects.new('Test cage', mesh)
head.location.x = 1.
ctx.collection.objects.link(head)
data = bpy.data.curves.new('Stroke', 'CURVE')
data.dimensions = '3D'
obj = bpy.data.objects.new('Guide', data)
ctx.collection.objects.link(obj)
obj.location = (1, 0, 1)
sp = data.splines.new('BEZIER')
sp.bezier_points.add(1)
a, b = sp.bezier_points
a.co, b.co = (0, 0, 0), (2, 0, 0)
a.handle_right, b.handle_left = (.5, .4, 0), (1.5, .4, 0)
bindings = [dict(curve=obj.name, vertices=[103, 104, 105], positions=[0, .5, 1]),
            dict(landmarks=['p'], vertices=[101])]


def fit(rows=bindings, **params):
    return step(ctx, 'reference_curve_fit', target=head.name, index_attribute='point_id',
                bindings=rows, views=views, **params)


def rejected(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('Expected invalid input to be rejected')


def coords():
    return np.array([v.co[:] for v in mesh.vertices])


start = coords()
preview = fit()
assert preview['passed'] and not preview['applied'] and np.array_equal(start, coords())
stamp = preview['topology']
assert fit(topology=stamp, apply=True)['applied']
assert fit(topology=stamp)['moved'] == 0
assert np.allclose(coords()[[1, 4]], [[1, .1, 0], [1, .3, 1]])
assert coords()[7, 1] > 0 and len(mesh.polygons) == 4
obj.location.y += .05
assert fit(topology=stamp, apply=True)['applied']
assert np.isclose(coords()[4, 1], .35)
previous = coords()
rejected(lambda: fit(apply=True, topology='different'))
rejected(lambda: fit(bindings+[dict(landmarks=['p'], vertices=[104])], apply=True))
rejected(lambda: fit([dict(curve=obj.name, vertices=[500])]))
side['points']['p'] = [60, 116]
rejected(lambda: fit(apply=True))
side['points']['p'] = [60, 100]
front['points']['p'] = [-1, 0]
rejected(lambda: fit())
front['points']['p'] = [256, 128]
obj.location.z = -1.
report = fit(apply=True, rings=0)
assert not report['applied'] and report['flipped_triangles'] > 0
assert np.array_equal(previous, coords())
print('REFERENCE CROP / FIXED TOPOLOGY / CURVE REUSE PASS')
