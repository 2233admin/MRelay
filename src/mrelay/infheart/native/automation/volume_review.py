# SPDX-License-Identifier: GPL-3.0-only
"""Inspect evaluated parts from additional angles without inventing reference scores."""
from collections import Counter
import colorsys
import math

import numpy as np

from . import surface_scan
from .layer_review import _depth
from .view_fit import _geometry


def _basis(yaw, pitch):
    a, b = math.radians(yaw), math.radians(pitch)
    s, c, t, u = math.sin(a), math.cos(a), math.sin(b), math.cos(b)
    return np.array([[c, s, 0], [-s*u, c*u, -t], [-s*t, c*t, u]])


def inspect_volume(ctx, objects, angles, preview=True):
    from .reference_review import _png
    if not isinstance(angles, list) or not 1 <= len(angles) <= 8:
        raise ValueError('Use 1 to 8 [yaw, elevation] pairs in degrees')
    for a in angles:
        if (not isinstance(a, list) or len(a) != 2 or
                not all(type(v) in (float, int) and -360 <= v <= 360 for v in a)
                or abs(a[1]) > 90):
            raise ValueError('Expected yaw +/-360 and elevation +/-90')
    if not isinstance(objects, list) or len(objects) > 32:
        raise ValueError('Isolate up to 32 meshes')
    rows = []
    triangles, owners, names, _ = _geometry(ctx, objects, scan_rows=rows)
    findings = {}

    def record(_, kind, unit, items, *args):
        if kind == 'pair_limit':
            findings[kind] = True
            return
        pairs = Counter(tuple(sorted((a[0], b[0]))) for a, b in items)
        findings[kind] = dict(count=len(items), unit=unit, examples=items[:8],
                              pairs=[dict(objects=k, count=v) for k, v in pairs.most_common(32)])

    surface_scan.analyze(rows, record, gap=.001 / ctx.scene.unit_settings.scale_length)
    points = triangles.reshape(-1, 3)
    center = (points.max(axis=0)+points.min(axis=0))*.5
    radius = float(np.linalg.norm(points-center, axis=1).max())*1.04
    if radius <= 0:
        raise ValueError('Meshes have no extent')
    region = (-radius, -radius, radius, radius)
    groups = [triangles[owners == i]-center for i in range(len(names))]
    palette = [colorsys.hsv_to_rgb((.54+.618*i)%1, .57, .93) for i in range(len(names))]
    images, frames = {}, []
    for index, angle in enumerate(angles):
        basis = _basis(*angle)
        z = np.full((384, 384), -np.inf)
        ids = np.full(z.shape, -1, dtype=np.int16)
        totals = []
        for i, group in enumerate(groups):
            depth = _depth(group @ basis.T, 'front', region, z.shape)
            totals.append(int(np.isfinite(depth).sum()))
            closer = depth > z
            ids[closer] = i
            z[closer] = depth[closer]
        visible = {n:round(float((ids == i).sum())/totals[i], 5) if totals[i] else None
                   for i, n in enumerate(names)}
        key = f'{index+1}: yaw {angle[0]} elevation {angle[1]}'
        frames.append(dict(angle=angle, visible_fraction=visible))
        if preview:
            # Shade the actual depth field and mark object boundaries.
            mask = ids >= 0
            dy, dx = np.gradient(np.where(mask, z, 0.)*192/radius)
            light = (.8+.25*dx+.4*dy)/np.sqrt(1+dx*dx+dy*dy)
            rgb = np.asarray(palette)[ids]*np.clip(.38+.74*light, .28, 1.08)[:, :, None]
            rgb[1:][ids[1:] != ids[:-1]] *= .55
            rgb[:, 1:][ids[:, 1:] != ids[:, :-1]] *= .55
            rgb[~mask] = [.95, .96, .98]
            images[key] = _png(rgb)
    return dict(operation='reference_review', mode='inspection', frames=frames,
                scan_complete=not findings.get('pair_limit', False), findings=findings,
                colors=dict(zip(names, palette)), previews=images, image_order=list(images),
                legend='Opaque part IDs at fixed scale. Visibility is relative to each isolated projection, not a fit score.')
