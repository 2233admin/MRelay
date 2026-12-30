# SPDX-License-Identifier: GPL-3.0-only
"""Read-only comparison of world-space mesh silhouettes and annotated contours.

Orthographic projection, no framing adjustment. Integrate the exact horizontal
union of projected triangle intervals at midpoint scanlines. This captures
holes and gaps without counting occluded surfaces twice. Features thinner
than a row can be missed. The input is one simple polygon per annotated view.
"""
import math
import numpy as np

_ROWS = 256
_MAX_TRIANGLES = 500_000  # four views of that many take 3 to 6 seconds
_MAX_POINTS = 512
_AXES = {'front': (0, 1), 'left': (1, -1), 'right': (1, 1), 'back': (0, -1)}


def _outline(spec):
    if not isinstance(spec, dict) or spec.get('origin') not in ('observed', 'inferred'):
        raise ValueError('Specify observed or inferred for each contour')
    points = spec.get('outline')
    if not isinstance(points, (list, tuple)) or not 3 <= len(points) <= _MAX_POINTS:
        raise ValueError('Expected 3 to 512 contour points')
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) != 2 or not all(
                type(x) in (int, float) and -1e30 <= x <= 1e30 for x in point):
            raise ValueError('Expected finite horizontal and height coordinates')
    p = np.asarray(points, dtype=np.float64)
    if np.array_equal(p[0], p[-1]):
        p = p[:-1]
    if len(p) < 3 or len(set(map(tuple, p))) != len(p):
        raise ValueError('Invalid or repeated contour vertices')
    q = np.roll(p, -1, axis=0)
    # Reject intersections and collinear backtracking, including touching edges.
    delta = q - p
    def cross(u, v):
        return u[..., 0]*v[..., 1] - u[..., 1]*v[..., 0]
    previous = np.roll(delta, 1, axis=0)
    if np.any((cross(previous, delta) == 0) & ((previous*delta).sum(axis=1) < 0)):
        raise ValueError('Overlapping contour edges')
    for i in range(len(p)-2):
        sl = slice(i+2, len(p)-1 if i == 0 else len(p))
        a, b = p[sl], q[sl]
        overlap = np.all((np.minimum(a, b) <= np.maximum(p[i], q[i])) &
                         (np.maximum(a, b) >= np.minimum(p[i], q[i])), axis=1)
        ab = cross(delta[i], a-p[i])*cross(delta[i], b-p[i])
        cd = cross(b-a, p[i]-a)*cross(b-a, q[i]-a)
        if np.any(overlap & (ab <= 0) & (cd <= 0)):
            raise ValueError('Self-intersecting outline')
    return p


def _geometry(ctx, objects, *, scan_rows=None):
    if not isinstance(objects, (list, tuple)) or not 1 <= len(objects) <= 512:
        raise ValueError('Specify 1 to 512 mesh objects')
    graph = ctx.evaluated_depsgraph_get()
    triangles, owners, names, bounds = [], [], [], []
    total = 0
    for entry in objects:
        source = ctx.view_layer.objects.get(entry) if isinstance(entry, str) else entry
        if (getattr(source, 'type', None) != 'MESH' or source.mode != 'OBJECT'
                or ctx.view_layer.objects.get(source.name) != source or source.name in names):
            raise ValueError('Expected unique object-mode meshes in the current view layer')
        obj = source.evaluated_get(graph)
        if not obj.is_evaluated:
            raise ValueError(source.name + ' is disabled in the viewport, so its current position and '
                             'modifiers cannot be read. Enable it first')
        if obj.is_instancer:
            raise ValueError('Realize instances before contour checks')
        mesh = obj.to_mesh()
        try:
            total += len(mesh.loops) - 2*len(mesh.polygons)
            if total > _MAX_TRIANGLES or not mesh.polygons:
                raise ValueError('Expected nonempty meshes totaling at most %d triangles' % _MAX_TRIANGLES)
            mesh.calc_loop_triangles()
            matrix = obj.matrix_world
            coords = np.asarray([[tuple(matrix @ mesh.vertices[v].co) for v in t.vertices]
                                 for t in mesh.loop_triangles], dtype=np.float64)
            if not np.isfinite(coords).all():
                raise ValueError('Non-finite world geometry')
            if scan_rows is not None:
                from mathutils import Vector
                step = -1 if matrix.determinant() < 0 else 1  # a mirroring transform turns the corners round
                scan_rows.extend((source.name, t.polygon_index, tuple(t.vertices),
                                  tuple(Vector(v) for v in points[::step]))
                                 for t, points in zip(mesh.loop_triangles, coords))
            triangles.append(coords)
            owners.append(np.full(len(coords), len(names), dtype=np.int32))
            names.append(source.name)
            bounds.append((coords[:, :, 2].min(), coords[:, :, 2].max()))
        finally:
            obj.to_mesh_clear()
    return np.concatenate(triangles), np.concatenate(owners), names, np.asarray(bounds)


def _union(pairs):
    if not len(pairs):
        return pairs.reshape(0, 2)
    pairs = pairs[np.argsort(pairs[:, 0])]
    ends = np.maximum.accumulate(pairs[:, 1])
    starts = np.flatnonzero(np.r_[True, pairs[1:, 0] > ends[:-1]])
    return np.column_stack((pairs[starts, 0], ends[np.r_[starts[1:]-1, len(ends)-1]]))


def _width(pairs):
    return float((pairs[:, 1]-pairs[:, 0]).sum())


def _at(a, b, z):
    return a[:, 0] + (b[:, 0]-a[:, 0])*((z-a[:, 1])/(b[:, 1]-a[:, 1]))


def _spans(p, q, lo, mid, hi, z):
    crosses = (p[:, 1] > z) != (q[:, 1] > z)
    expected = np.sort(_at(p[crosses], q[crosses], z)).reshape(-1, 2)
    ids = np.flatnonzero((lo[:, 1] <= z) & (hi[:, 1] > z))
    low = mid[ids, 1] > z
    a = _at(lo[ids], hi[ids], z)
    b = _at(np.where(low[:, None], lo[ids], mid[ids]),
            np.where(low[:, None], mid[ids], hi[ids]), z)
    actual = _union(np.column_stack((np.minimum(a, b), np.maximum(a, b)))[a != b])
    return expected, actual, ids[a != b]


def _clip(row, xmin, xmax):
    row = np.clip(row, xmin, xmax)
    return row[row[:, 1] > row[:, 0]]


def _measure(p, triangles, owners, names, bounds, region=None):
    q = np.roll(p, -1, axis=0)
    lo, mid, hi = triangles.transpose(1, 0, 2)
    heights = _union(np.vstack((bounds, [p[:, 1].min(), p[:, 1].max()])))
    if region is not None:
        xmin, zmin, xmax, zmax = region
        heights = _clip(heights, zmin, zmax)
        if not len(heights):
            raise ValueError('Region does not intersect reference')
    lengths = np.cumsum(heights[:, 1]-heights[:, 0])
    step = lengths[-1]/_ROWS
    missing = extra = common = 0.
    worst = None
    for s in (np.arange(_ROWS)+.5)*step:
        band = np.searchsorted(lengths, s)
        z = heights[band, 1] - (lengths[band]-s)
        expected, actual, active = _spans(p, q, lo, mid, hi, z)
        if region is not None:
            expected, actual = (_clip(row, xmin, xmax) for row in (expected, actual))
        want, got = _width(expected), _width(actual)
        union = _width(_union(np.vstack((expected, actual))))
        under, over = max(0., union-got), max(0., union-want)
        common += max(0., want+got-union)
        missing += under
        extra += over
        error = under+over
        if error > (worst['mismatch_width'] if worst else 0.):
            parts = np.unique(owners[active])
            if not len(parts):
                parts = [np.minimum(abs(bounds[:, 0]-z), abs(bounds[:, 1]-z)).argmin()]
            worst = dict(z=float(z), mismatch_width=error, expected=expected[:16].tolist(),
                         actual=actual[:16].tolist(), parts=[names[i] for i in parts[:16]],
                         truncated=max(len(expected), len(actual), len(parts)) > 16)
    area = common+missing
    if area <= 0 or not math.isfinite(area):
        raise ValueError('Outline unresolved at scanline resolution')
    return dict(iou=common/(area+extra), underfill=missing/area, overfill=extra/area,
                worst_row=worst)


def compare_views(ctx, objects, views):
    """Return per-view IoU and missed/extra fractions relative to reference area."""
    if not isinstance(views, dict) or not views or set(views)-_AXES.keys():
        raise ValueError('Expected one or more of front, left, right, back')
    outlines = {key: _outline(spec) for key, spec in views.items()}
    results = {}
    for key, p, projection, owners, names, bounds in projections(ctx, objects, outlines):
        results[key] = dict(origin=views[key]['origin'], **_measure(
            p, projection, owners, names, bounds))
    return dict(views=results, rows=_ROWS, min_iou=min(v['iou'] for v in results.values()))


def projections(ctx, objects, outlines):
    """Evaluate the mesh once for all orthographic views, with world Z up."""
    coords, owners, names, bounds = _geometry(ctx, objects)
    coords = np.take_along_axis(coords, np.argsort(coords[:, :, 2], axis=1)[:, :, None], axis=1)
    for key, p in outlines.items():
        axis, sign = _AXES[key]
        projection = coords[:, :, [axis, 2]]
        projection[:, :, 0] *= sign
        yield key, p, projection, owners, names, bounds
