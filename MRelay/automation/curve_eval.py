# SPDX-License-Identifier: GPL-3.0-only
"""Sample static splines in local coordinates without baking display modifiers."""
from bisect import bisect_right
import math

import bpy
from mathutils import Vector


def _rational(spline):
    degree = spline.order_u - 1
    controls = []
    for p in spline.points:
        x, y, z, w = p.co
        if not w > 0:
            raise ValueError('Positive NURBS weights required')
        controls.append(Vector((x*w, y*w, z*w, p.radius*w, p.tilt*w, w)))
    if spline.use_bezier_u and degree>0:
        # A repeated knot of multiplicity degree joins two rational Bézier spans.
        n=len(controls)
        offset=0 if spline.use_endpoint_u else 1
        if spline.use_cyclic_u:
            if n%degree:
                raise ValueError('Cyclic Bézier knots require complete spans')
            controls.extend(controls[:offset+1])
        spans=(len(controls)-offset-1)//degree
        if spans<1:
            raise ValueError('Incomplete Bézier knot span')
        def rational_segment(t):
            i=min(int(t*spans),spans-1)
            u=t*spans-i
            start=offset+i*degree
            d=controls[start:start+degree+1]
            while len(d)>1:
                d=[a.lerp(b,u) for a,b in zip(d,d[1:])]
            return tuple(v/d[0][-1] for v in d[0][:5])
        return spans,rational_segment
    if len(controls) <= degree:
        raise ValueError('Choose valid uniform, endpoint or periodic NURBS knots')
    if spline.use_cyclic_u:
        controls.extend(controls[:1 if spline.use_endpoint_u else degree])
    n = len(controls)
    spans = n - degree
    if spline.use_endpoint_u:
        knots = [0]*degree + list(range(spans+1)) + [spans]*degree
    else:
        knots = list(range(-degree, n+1))

    def evaluate(t):
        u = t*spans
        i = min(int(u)+degree, n-1)
        d = controls[i-degree:i+1]
        for r in range(1, degree+1):
            for j in range(degree, r-1, -1):
                start = knots[i-degree+j]
                f = (u-start)/(knots[i+j-r+1]-start)
                d[j] = d[j-1].lerp(d[j], f)
        return tuple(c/d[-1][-1] for c in d[-1][:5])
    return spans, evaluate


def evaluator(spline):
    if spline.type == 'NURBS':
        return _rational(spline)
    bezier = spline.type == 'BEZIER'
    points = spline.bezier_points if bezier else spline.points
    spans = len(points) if spline.use_cyclic_u else len(points)-1
    if spans < 1:
        raise ValueError('At least two points required')

    def evaluate(t):
        i = min(int(t*spans), spans-1)
        s = t*spans-i
        a, b = points[i], points[(i+1) % len(points)]
        if bezier:
            left = a.co.lerp(a.handle_right, s)
            center = a.handle_right.lerp(b.handle_left, s)
            right = b.handle_left.lerp(b.co, s)
            xyz = left.lerp(center, s).lerp(center.lerp(right, s), s)
        else:
            xyz = a.co.xyz.lerp(b.co.xyz, s)
        return (*xyz, a.radius+(b.radius-a.radius)*s, a.tilt+(b.tilt-a.tilt)*s)
    return spans, evaluate


def curve_evaluate(ctx, target, spline=0, segments=32, spacing='arc', resolution=64, bake=False):
    """Return xyz, radius and tilt, or bake a dense POLY in place with snapshot."""
    from .curve_ops import lookup, check, result, _KEY
    obj = lookup(ctx, target)
    data = obj.data
    check(type(spline) is int and 0 <= spline < len(data.splines), 'Invalid spline')
    src = data.splines[spline]
    closed = src.use_cyclic_u
    check(type(segments) is int and (3 if closed else 1) <= segments <= 9999, 'Invalid segments')
    check(type(resolution) is int and 1 <= resolution <= 512, 'Invalid resolution')
    check(spacing in {'arc', 'parameter'} and type(bake) is bool, 'Invalid options')
    spans, evaluate = evaluator(src)
    count = spans * (1 if src.type == 'POLY' else resolution)
    check(count <= 200000, 'Reduce sampling resolution')
    lengths = [0.]
    last = evaluate(0)
    for i in range(1, count+1):
        p = evaluate(i/count)
        lengths.append(lengths[-1] + math.dist(p[:3], last[:3]))
        last = p
    length = lengths[-1]
    check(math.isfinite(length) and length > 0, 'Degenerate path')
    samples = []
    for k in range(segments + int(not closed)):
        t = k/segments
        if spacing == 'arc' and 0 < t < 1:
            value = length*t
            i = min(count-1, bisect_right(lengths, value)-1)
            t = (i + (value-lengths[i])/(lengths[i+1]-lengths[i]))/count
        samples.append(evaluate(t))
    if bake:
        copy = data.copy()
        try:
            dst = copy.splines[spline]
            dst.type = 'POLY'
            if len(dst.points) > len(samples):
                check(spline == len(copy.splines)-1, 'Increase segments to preserve other spline indices')
                copy.splines.remove(dst)
                dst = copy.splines.new('POLY')
                dst.use_cyclic_u, dst.use_smooth = closed, src.use_smooth
                dst.material_index = src.material_index
            dst.points.add(len(samples)-len(dst.points))
            for pt, (x, y, z, radius, tilt) in zip(dst.points, samples):
                pt.co = (x, y, z, 1.)
                pt.radius, pt.tilt = radius, tilt
                pt.select, pt.hide = True, False
            obj.data = copy
            obj[_KEY] = data.copy() if data.users else data
        except Exception:
            obj.data = data
            if not copy.users:
                bpy.data.curves.remove(copy)
            raise
    report = result(obj, 'evaluate')
    report['operation'].update(samples=samples, length=length, spacing=spacing, baked=bake)
    return report
