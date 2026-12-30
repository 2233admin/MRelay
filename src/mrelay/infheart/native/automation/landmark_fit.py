# SPDX-License-Identifier: GPL-3.0-only
"""Fit sparse landmarks in world units. No assumed height, symmetry or anatomy."""
import math
import numpy as np

from .view_fit import _AXES


def _number(v):
    return type(v) in (int, float) and -1e9 <= v <= 1e9


def _point(p, size):
    return isinstance(p, (tuple, list)) and len(p) == size and all(map(_number, p))


def _source_points(view):
    space = view.get('point_space', 'source')
    if space not in ('source', 'crop'):
        raise ValueError('Use source or crop for point_space')
    if space == 'crop':
        from .reference_review import _box
        _, (x, y, r, b) = _box(view)
        size = view.get('sample_size', [r-x, b-y])
        if not _point(size, 2) or min(size) <= 0:
            raise ValueError('Invalid crop sample_size')
        w, h = size
    for name, pixel in view['points'].items():
        if not isinstance(name, str) or not name or not _point(pixel, 2):
            raise ValueError('Expected named pixel pairs')
        if space == 'crop':
            u, v = pixel
            if not (0 <= u <= w and 0 <= v <= h):
                raise ValueError('Point outside crop: '+name)
            pixel = [x+u*(r-x)/w, y+v*(b-y)/h]
        yield name, pixel


def reference_landmarks(ctx, views, candidates=None, tolerance_px=3):
    """Anchor and scale always use source pixels, even for resized crop-local points."""
    if not isinstance(views, dict) or not views or set(views)-_AXES.keys():
        raise ValueError('Use front/back/right/left cameras')
    if not _number(tolerance_px) or tolerance_px < 0:
        raise ValueError('Invalid pixel tolerance')
    observations = {}
    for camera, view in views.items():
        scale, anchor, points = view['pixels_per_unit'], view['anchor'], view['points']
        if not _number(scale) or scale <= 1e-6 or not _point(anchor, 2):
            raise ValueError('Invalid scale or anchor')
        if view.get('origin') not in ('observed','inferred'):
            raise ValueError('Label the reference origin')
        if not isinstance(points, dict) or not 1 <= len(points) <= 256:
            raise ValueError('Expected 1 to 256 landmarks')
        axis, sign = _AXES[camera]
        for name, pixel in _source_points(view):
            observations.setdefault(name, []).append((camera, axis,
                sign*(pixel[0]-anchor[0])/scale, (anchor[1]-pixel[1])/scale))
    solved, conflicts = {}, []
    for name, obs in observations.items():
        coords = [[], [], []]
        for cam, axis, u, z in obs:
            coords[axis].append(u)
            coords[2].append(z)
        world = [sum(v)/len(v) if v else None for v in coords]
        # How far each view is from the one that disagrees with it most, in its own pixels.
        errors = {cam:max(math.hypot(u-q if axis == other else 0, z-h) for _, other, q, h in obs)
                  * views[cam]['pixels_per_unit'] for cam, axis, u, z in obs}
        if max(errors.values()) > tolerance_px:
            conflicts.append(name)
        solved[name] = dict(xyz=world, error_px=errors)
    if candidates is None:
        candidates = {}
    if not isinstance(candidates, dict) or len(candidates) > 128:
        raise ValueError('At most 128 named landmark sets')
    ranks, rejected = [], []
    for asset, points in candidates.items():
        if not isinstance(points, dict) or set(points) != set(solved) or not all(
                _point(p, 3) for p in points.values()):
            raise ValueError('Use the same named 3D landmarks for every candidate')
        # Fit a positive uniform scale and translation only, never stretch to hide errors.
        rows, dst = [], []
        for name, data in solved.items():
            for j, value in enumerate(data['xyz']):
                if value is not None:
                    rows.append([points[name][j], int(j==0), int(j==1), int(j==2)])
                    dst.append(value)
        mat = np.asarray(rows, dtype=float)
        fit, _, rank, _ = np.linalg.lstsq(mat, dst, rcond=None)
        if rank < 4 or fit[0] <= 0:
            rejected.append(dict(name=asset, reason='mirrored or upside down' if rank == 4 else
                                 'needs several points seen from the front and from the side'))
            continue
        errors = mat @ fit - dst
        ranks.append(dict(name=asset, scale=float(fit[0]), offset=fit[1:].tolist(),
                          rms_world=float(np.sqrt(np.mean(errors**2)))))
    return dict(operation='reference_landmarks', points=solved, conflicts=conflicts,
                origins={k:v['origin'] for k,v in views.items()},
                candidates=sorted(ranks, key=lambda r:r['rms_world']), rejected=rejected)
