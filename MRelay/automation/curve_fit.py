# SPDX-License-Identifier: GPL-3.0-only
"""Fit a control cage to independent guides without changing its connectivity."""
import hashlib

import numpy as np
from mathutils.bvhtree import BVHTree

from .landmark_fit import _number, reference_landmarks


def _geometry(mesh, attribute):
    n = len(mesh.vertices)
    if not 0 < n <= 250000 or not mesh.polygons:
        raise ValueError('Expected a control cage with faces and up to 250000 vertices')
    ids = np.arange(n, dtype=np.int32)
    if attribute is not None:
        src = mesh.attributes.get(attribute)
        if not src or src.domain != 'POINT' or src.data_type != 'INT':
            raise ValueError('Expected a unique integer point attribute')
        src.data.foreach_get('value', ids)
        if len(np.unique(ids)) != n:
            raise ValueError('Duplicate point IDs')
    points = np.empty(n * 3, dtype=np.float32)
    mesh.vertices.foreach_get('co', points)
    edges = np.empty(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get('vertices', edges)
    edges = edges.reshape(-1, 2)
    # Fingerprint connectivity and the ID map, never coordinates or character names.
    digest = hashlib.sha256(ids.tobytes())
    digest.update(edges.tobytes())
    digest.update(np.asarray([len(f.vertices) for f in mesh.polygons], dtype=np.int32).tobytes())
    corners = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get('vertex_index', corners)
    digest.update(corners.tobytes())
    return points.reshape(-1, 3).astype(float), edges, ids, digest.hexdigest()


def _on_guide(obj, parameters):
    if obj.type != 'CURVE' or len(obj.data.splines) != 1:
        raise ValueError('Select a single independent 3D guide spline')
    path = obj.data.splines[0]
    if path.type not in ('BEZIER', 'POLY'):
        raise ValueError('Expected a Bezier or polyline guide')
    bezier = path.type == 'BEZIER'
    knots = path.bezier_points if bezier else path.points
    segments = len(knots) if path.use_cyclic_u else len(knots)-1
    for t in parameters:
        if not _number(t) or not 0 <= t <= segments or segments < 1:
            raise ValueError('Guide position is outside the spline')
        k = min(int(t), segments-1)
        a, b = knots[k], knots[(k+1) % len(knots)]
        u, v = t-k, 1-(t-k)
        if bezier:
            p = a.co*v**3 + a.handle_right*(3*v*v*u) + b.handle_left*(3*v*u*u) + b.co*u**3
        else:
            p = a.co.xyz.lerp(b.co.xyz, u)
        yield np.array(obj.matrix_world @ p)


def _constraints(ctx, bindings, ids, views):
    if not isinstance(bindings, list) or not 1 <= len(bindings) <= 256:
        raise ValueError('Expected 1 to 256 guide bindings')
    lookup = {int(v): i for i, v in enumerate(ids)}
    marks = reference_landmarks(ctx, views) if views is not None else None
    fixed = {}
    for row in bindings:
        if not isinstance(row, dict):
            raise ValueError('Expected a guide binding object')
        keys = row.get('vertices')
        if not isinstance(keys, list) or not 1 <= len(keys) <= 512 or any(
                type(k) is not int or k not in lookup for k in keys):
            raise ValueError('Invalid cage vertex IDs')
        if 'curve' in row:
            guide = ctx.view_layer.objects.get(row['curve'])
            params = row.get('positions', list(range(len(keys))))
            if not guide or 'landmarks' in row or not isinstance(params, list) or len(params) != len(keys):
                raise ValueError('Bind one spline position per ID')
            points = _on_guide(guide, params)
        else:
            labels = row.get('landmarks')
            if not marks or not isinstance(labels, list) or len(labels) != len(keys):
                raise ValueError('Bind one calibrated landmark per ID')
            points = []
            for label in labels:
                data = marks['points'].get(label)
                if not data or None in data['xyz'] or label in marks['conflicts']:
                    raise ValueError('Missing depth or conflicting views for '+str(label))
                points.append(np.asarray(data['xyz']))
        for key, world in zip(keys, points):
            i = lookup[key]
            if not np.isfinite(world).all() or (i in fixed and not np.allclose(
                    world, fixed[i], rtol=0., atol=1e-6)):
                raise ValueError('Conflicting targets at vertex '+str(key))
            fixed[i] = world
    return np.array(list(fixed)), np.stack(list(fixed.values()))


def _deform(vertices, edges, pins, goals, rings, seam, triangles):
    """Minimize variation and bending of displacement, with hard handles and a fixed outside."""
    n = len(vertices)
    a, b = np.vstack((edges, edges[:, ::-1])).T
    inside = np.zeros(n, dtype=bool)
    inside[pins] = True
    for _ in range(rings):
        inside[b[inside[a]]] = True
    degree = np.bincount(a, minlength=n)
    free = np.repeat(inside[:, None], 3, axis=1)
    free[pins] = False
    free[seam, 0] = False
    base = np.zeros_like(vertices)
    base[pins] = goals-vertices[pins]

    def laplace(x):
        adjacent = np.column_stack([np.bincount(a, weights=c[b], minlength=n) for c in x.T])
        return degree[:, None]*x-adjacent

    def energy_gradient(x):
        slope = laplace(x)
        g = .02*x + slope + .5*laplace(slope)
        g[~free] = 0
        return g

    # Matrix-free conjugate gradient. The update at every handle stays exactly zero.
    delta = base.copy()
    residual = -energy_gradient(base)
    direction = residual.copy()
    norm = np.sum(residual**2)
    limit = max(norm * 1e-14, 1e-26)
    for _ in range(180):
        if norm <= limit:
            break
        gradient = energy_gradient(direction)
        alpha = norm / np.sum(direction*gradient)
        delta += alpha * direction
        residual -= alpha * gradient
        new_norm = np.sum(residual**2)
        direction = residual + (new_norm / norm) * direction
        norm = new_norm
    if not np.isfinite(delta).all() or norm > limit:
        raise ValueError('Cage fit failed to converge')
    return _preserve_area(vertices, vertices+delta, triangles, free)


def _preserve_area(points, fitted, tri, free):
    """Project compressed triangles along the signed-area gradient. Never displace a handle."""
    active = np.any(free[tri], axis=(1, 2))
    tri = tri[active]
    if not len(tri):
        return fitted
    a, b, c = points[tri].transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    area = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(area[:, None], 1e-30)
    for _ in range(24):
        a, b, c = fitted[tri].transpose(1, 0, 2)
        height = np.sum(np.cross(b-a, c-a)*normals, axis=1)
        small = height < .35*area
        if not small.any():
            break
        index = tri[small]
        face = fitted[index]
        grad = np.cross(face[:, [1, 2, 0]]-face[:, [2, 0, 1]], normals[small, None, :])
        grad *= free[index]
        denom = np.sum(grad**2, axis=(1, 2))
        step = np.divide(.4*area[small]-height[small], denom,
                         out=np.zeros_like(denom), where=denom > 1e-25)
        # Adjacent triangles often share the same free corner. Average their corrections.
        count = np.bincount(index.ravel(), minlength=len(points))
        shifts = grad*step[:, None, None]/count[index, None]
        np.add.at(fitted, index.ravel(), shifts.reshape(-1, 3))
    return fitted


def _diagnose(tri, before, after):
    def area_vectors(x):
        a, b, c = x[tri].transpose(1, 0, 2)
        return np.cross(b-a, c-a)
    old, new = area_vectors(before), area_vectors(after)
    changed = np.any(before != after, axis=1)[tri].any(1)
    turns = (old*new).sum(1) <= 0
    flips = int((turns & changed).sum())
    def overlaps(x):
        tree = BVHTree.FromPolygons(x.tolist(), tri.tolist(), all_triangles=True)
        return {(i, j) for i, j in tree.overlap(tree)
                if i < j and (changed[i] or changed[j]) and not set(tri[i]).intersection(tri[j])}
    hits = overlaps(after)
    return flips, len(hits-overlaps(before)) if hits else 0


def reference_curve_fit(ctx, target, bindings, views=None, index_attribute=None,
                        topology=None, rings=5, apply=False):
    """Preview or apply fixed-topology fitting. positions use knot indices plus segment fractions."""
    obj = ctx.view_layer.objects.get(target)
    if not obj or obj.type != 'MESH' or obj.mode != 'OBJECT' or obj.data.is_editmode:
        raise ValueError('Expected an object-mode mesh')
    if type(rings) is not int or not 0 <= rings <= 32 or type(apply) is not bool:
        raise ValueError('Use 0 to 32 rings and a boolean apply flag')
    mesh = obj.data
    if apply and (mesh.users > 1 or mesh.shape_keys or not mesh.is_editable):
        raise ValueError('Apply to an editable single-user cage without shape keys')
    p, edges, ids, stamp = _geometry(mesh, index_attribute)
    if topology is not None and topology != stamp:
        raise ValueError('Topology or point IDs have changed since registration')
    pins, goals = _constraints(ctx, bindings, ids, views)
    mat = np.asarray(obj.matrix_world, dtype=float)
    try:
        inverse = np.linalg.inv(mat)
    except np.linalg.LinAlgError as exc:
        raise ValueError('Cage transform is singular') from exc
    dest = goals @ inverse[:3, :3].T + inverse[:3, 3]
    # Interpolation and Blender coordinates are single precision. A repeated fit on
    # an unchanged reference must not spread roundoff to more rows of the cage.
    eps = np.finfo(np.float32).eps * np.maximum(1., np.abs(p[pins])) * 2
    dest = np.where(np.abs(dest - p[pins]) <= eps, p[pins], dest)
    seam = np.zeros(len(p), dtype=bool)
    merge = None
    for mod in obj.modifiers:
        if mod.type == 'MIRROR' and mod.show_viewport and mod.use_mirror_merge:
            if mod.mirror_object or tuple(mod.use_axis) != (True, False, False):
                raise ValueError('Only a local X mirror is supported')
            merge = max(merge or 0., mod.merge_threshold)
            seam = np.abs(p[:, 0]) <= merge
            if np.any(np.abs(dest[seam[pins], 0]) > 1e-6):
                raise ValueError('Conflicting handle on the X seam')
            dest[seam[pins], 0] = p[pins[seam[pins]], 0]
    triangles = np.array([t.vertices[:] for t in mesh.loop_triangles])
    result = _deform(p, edges, pins, dest, rings, seam, triangles).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Non-finite fitted coordinates')
    if merge is not None and np.any(np.sign(p[~seam, 0])*result[~seam, 0] <= merge):
        raise ValueError('Fit crosses the mirror plane or enters its merge zone')
    flips, hits = _diagnose(triangles, p, result)
    passed = not flips and not hits
    def error(pts):
        distances = np.linalg.norm(pts[pins] @ mat[:3, :3].T + mat[:3, 3] - goals, axis=1)
        return dict(mean=float(distances.mean()), maximum=float(distances.max()))
    moved = int(np.any(p != result, axis=1).sum())
    if apply and passed and moved:
        mesh.vertices.foreach_set('co', result.ravel())
        mesh.update()
        ctx.view_layer.update()
    return dict(operation='reference_curve_fit', target=target, topology=stamp,
                handles=len(pins), moved=moved,
                before_world=error(p), after_world=error(result),
                flipped_triangles=flips, new_intersections=hits, passed=passed,
                applied=apply and passed)
