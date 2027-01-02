# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Bend a quad cage from two silhouettes, in units of the chin-to-eye distance."""

import numpy as np

from . import outline, wires


def _fade(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _subdivide(p, faces):
    """One Catmull-Clark step, only for locating the visible surface."""
    n = len(p)
    a, b = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    keys = np.minimum(a, b) * n + np.maximum(a, b)
    edges, which, count = np.unique(keys, return_inverse=True, return_counts=True)
    ends = np.stack(divmod(edges, n), axis=1)
    mid = p[faces].mean(1)
    corners = mid.repeat(4, axis=0)
    pair = p[ends].sum(1)
    edge = pair.copy()
    np.add.at(edge, which, corners)
    edge /= 4
    val = np.maximum(np.bincount(a, minlength=n), 1)[:, None]
    total = np.zeros_like(p)
    np.add.at(total, a, corners + p[b])
    old = p + (total / val - 2 * p) / val
    if (count == 1).any():
        border = ends[count == 1]
        edge[count == 1] = pair[count == 1] / 2
        old[border] = p[border]
        np.add.at(old, border, (p[border[:, ::-1]] - p[border]) / 8)
    after = which.reshape(faces.shape) + n
    centre = np.broadcast_to(np.arange(len(faces))[:, None] + n + len(edges), faces.shape)
    cells = np.stack([faces, after, centre, np.roll(after, 1, axis=1)], axis=-1)
    return np.vstack([old, edge, mid]), cells.reshape(-1, 4)


def _sections(p, faces, levels):
    """Intersect mesh edges with each horizontal plane."""
    a, b = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    z = p[:, 2]
    lo, hi = np.minimum(z[a], z[b]), np.maximum(z[a], z[b])
    for i, h in enumerate(levels):
        cut = (lo < h) & (hi >= h)
        if cut.any():
            u, v = p[a[cut]], p[b[cut]]
            t = (h - u[:, 2]) / (v[:, 2] - u[:, 2])
            yield i, u + (v - u) * t[:, None]


def _cuts(p, faces, levels):
    """At each drawn height find the 3D contacts with the two view planes."""
    for i, line in _sections(p, faces, levels):
        yield i, line[line[:, 0].argmax()], line[:, 1].min(), line[:, 1].max()


def _spline(p, handles, gap, smooth, lateral):
    """Cubic radial spline with an affine tail. Mirror the width pulls across the midline."""
    h = np.array(handles)

    def kernel(x):
        r = ((x[:, None] - h) ** 2).sum(2)
        reflected = np.maximum(r + 4 * x[:, :1] * h[:, 0], 0)
        return r**1.5 - reflected**1.5 if lateral else (r**1.5 + reflected**1.5) / 2

    def linear(x):
        return x[:, :1] if lateral else np.column_stack([np.ones(len(x)), x[:, 1:]])

    k, a = kernel(h), linear(h)
    k.flat[:: len(k) + 1] += smooth
    system = np.block([[k, a], [a.T, np.zeros((a.shape[1], a.shape[1]))]])
    c = np.linalg.lstsq(system, np.r_[gap, np.zeros(a.shape[1])], rcond=None)[0]
    return kernel(p) @ c[: len(h)] + linear(p) @ c[len(h) :]


def _cap(adjacent, rim):
    """Cut a ring out of the graph. The smaller component is the ear or socket."""
    seen = set(rim)
    parts = []
    for i in rim:
        for j in adjacent[i]:
            if j in seen:
                continue
            part = [j]
            seen.add(j)
            for k in part:
                other = adjacent[k] - seen
                part.extend(other)
                seen.update(other)
            parts.append(part)
    return min(parts, key=len) if len(parts) == 2 else []


def _ear(p, faces, marks, adjacent):
    """Find the innermost cartilage ring and the span of the ear."""
    half = p.copy()
    half[:, 0] = np.abs(half[:, 0])
    x = abs(marks["eye"][0])
    # Ear loops lie beyond the eye and within one eye-to-ear span of the mark.
    near = (p[:, 0] > x) & (np.linalg.norm(p - marks["ear"], axis=1) < marks["ear"][0] - x)
    loops = [t for t, closed in wires.lines(faces) if closed and near[t].all()]
    if not loops:
        return [], np.ones(len(p)), (np.inf, np.inf)

    root = min(loops, key=lambda ring: p[ring, 0].mean())
    ear = p[root + _cap(adjacent, root)]
    distance = np.linalg.norm(half[:, None] - ear, axis=2).min(1)
    size = np.ptp(ear, axis=0).max()
    # Blend the rigid joint into the cheek over an ear radius.
    free = _fade(0, size / 2, distance)
    return root, free, (ear[:, 2].min(), ear[:, 2].max())


def _carry(p, out, root, free):
    """Least-squares rotation and translation of the attachment, mirrored for the other ear."""
    a, b = p[root], out[root]
    u, _, vt = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    sign = np.ones_like(p)
    sign[:, 0] = np.sign(p[:, 0])
    rigid = (p * sign - a.mean(0)) @ (u @ vt) + b.mean(0)
    # Keep room for the temple on a short skull. The nose and orbit stay at their old depth.
    rigid[:, 1] += max(0, (a[:, 1] - rigid[root, 1]).max())
    out += (rigid * sign - out) * (1 - free[:, None])


def _chin(side, mouth):
    """Locate the abrupt step from throat to chin, to the nearest half row."""
    levels, line = side[:2]
    # Search the chin half of the interval below the lip.
    near = np.abs(levels[:-1]) < mouth / 2
    slope = -np.diff(line) / np.diff(levels)
    # A run of four rows horizontally per row vertically is nearly horizontal.
    steps = np.flatnonzero(near & np.isfinite(slope) & (slope > 4))
    if not len(steps):
        return 0
    i = steps[slope[steps].argmax()]
    return (levels[i + 1] + levels[i]) / 2


def _height(p, skin, cells, marks, goal, lip):
    """Place the chin, seat the jaw on the neck and extend the dome from eye level."""
    eye = marks["eye"][2]
    mouth = marks["mouth"][2]
    chin = _chin(goal["side"], mouth)
    top = skin[:, 2].max()
    # A drawn crown ends between the last occupied row and the next.
    crowns = [
        outline.crown(g) + np.median(np.diff(g[0])) / 2
        for g in (goal["front"], goal["side"])
        if outline.crown(g) > eye
    ]
    lift = np.mean(crowns) - top if crowns else 0
    span = (top - eye) / 3
    # Align the neck/jaw transition before fitting widths there.
    front = goal["front"]
    up = front[0, front[0] < mouth]
    own = np.full((3, len(up)), np.nan)
    own[0] = up
    for i, line in _sections(skin, cells, up):
        own[1:, i] = line[:, 0].min(), line[:, 0].max()
    neck = outline.corner(own)
    drawn = outline.corner(front)
    # Limit the peak vertical strain of the cubic fade (max slope 3/2) to half.
    shift = np.clip(drawn - neck, -mouth / 3, mouth / 3) if neck and drawn else 0

    def change(points):
        x, _, z = points.T
        lower = chin * (1 - _fade(0, mouth, np.abs(z)))
        lower += shift * _fade(lip, mouth, abs(x)) * (1 - _fade(0, mouth, abs(z - neck)))
        if span <= 0:
            return lower
        # Ramp the stretch rate up linearly over the lower third, then keep it constant.
        above = z - eye
        t = np.clip(above / span, 0, 1)
        return lower + lift * t * (above - span * t / 2) / (top - eye - span / 2)

    skin[:, 2] += change(skin)
    return change(p)


def _width(cuts, front, marks, ears, radius, step):
    up, low, high = front
    bottom, top = ears
    pulls = []
    for i, right, _, _ in cuts:
        if bottom - step < up[i] < top + step:
            continue
        if np.isfinite(low[i] + high[i]):
            pulls.append((right, (high[i] - low[i]) / 2 - right[0]))
    # Hold the central features at their own width while the jaw spreads.
    jaw = min((fore for i, _, fore, _ in cuts if 0 < up[i] < radius), default=marks["mouth"][1])
    fixed = [marks["nose"][1:], marks["mouth"][1:], (jaw, 0)]
    return pulls, [([radius, y, z], 0) for y, z in fixed]


def _profile(cuts, side, rim, radius, step):
    up, low, high = side
    own = np.array([(up[i], y) for i, _, y, _ in cuts]).T
    nose, tip = outline._tip(own), outline._tip(side)
    if nose is None or tip is None:
        return [], []
    offset = nose - tip
    pulls, anchors = [], []
    throat = None
    for i, _, fore, back in cuts:
        z = up[i]
        if np.isfinite(high[i]):
            pulls.append(([0, back, z], high[i] + offset - back))
        # Don't interpolate between the throat and chin across the jump.
        if abs(z) > step and np.isfinite(low[i]):
            move = low[i] + offset - fore
            pulls.append(([0, fore, z], move))
            if z < 0:
                throat = fore, move
    if throat:
        # Carry both sides of the tight return under the jaw with the throat.
        y, move = throat
        for dy in (-2 * radius, 2 * radius):
            anchors.append(([0, y + dy, radius], move))
    if len(rim):
        # Keep the socket depth, including one lid height behind the outer corner.
        outer = rim[rim[:, 0].argmax()]
        behind = outer.copy()
        behind[1] += np.ptp(rim[:, 2])
        for point in (rim[rim[:, 0].argmin()], rim.mean(0), outer, behind):
            anchors.append((point, 0))
    return pulls, anchors


def _fit(p, faces, marks, goal, rim, lip, ears):
    # Match the two subdivision levels of the displayed skin, never change the cage.
    skin, cells = _subdivide(*_subdivide(p, faces))
    field = p.copy()
    field[:, 2] += _height(p, skin, cells, marks, goal, lip)
    out = field.copy()
    # Smooth the jaw over a lip half-width. The profile needs twice the detail.
    for axis, view, radius in ((0, "front", lip), (1, "side", lip / 2)):
        g = goal[view]
        step = np.median(np.diff(g[0]))
        # Near the horizontal crown tangent constrain height alone.
        levels = g[0, g[0] < outline.crown(g) - radius]
        cuts = list(_cuts(skin, cells, levels))
        if not cuts:
            continue
        if view == "front":
            pulls, anchors = _width(cuts, g, marks, ears, radius, step)
        else:
            pulls, anchors = _profile(cuts, g, rim, radius, step)
        if not pulls:
            continue
        sites, delta = zip(*(pulls + anchors), strict=True)
        # Along a line the fourth derivative of |r|^3 is 12 delta. Scale the
        # penalty with row spacing. Only the anatomical anchors are exact.
        smooth = np.zeros(len(sites))
        smooth[: len(pulls)] = 12 * radius**4 / step
        out[:, axis] += _spline(field, sites, delta, smooth, axis == 0)
    return out


def _eyes(p, out, rim, marks, eye, free):
    x, y, z = p.T
    x = np.abs(x)
    cx, cy, cz = (rim.min(0) + rim.max(0)) / 2
    w, _, h = np.ptp(rim, axis=0)
    # Include the socket wall, then fade to the front of the ear.
    temple = marks["ear"][1] - w / 2
    wall = rim[:, 1].max() + h
    front = 1 - _fade(wall, max(temple, wall + h), y)
    across = _fade(0, cx - w / 2, x)
    above = 1 - _fade(h / 2, h / 2 + w, np.abs(z - cz))
    weight = free * front * across * above
    # Share the space between the outer corner and the temple among its rings.
    brow = (z >= cz) & (y < temple)
    outer = cx + w / 2
    target = eye[0] + eye[2] / 2
    space = x[brow].max(initial=outer) - outer
    radius = np.abs(out[brow, 0]).max(initial=0)
    # Keep two thirds of the margin for the lid rings and cheek. Split any shortfall evenly
    # between centre and full width (only half the width reaches the temple).
    excess = max(0, target + space * 2 / 3 - radius) if space > 0 else 0
    scale = (eye[2] - excess * 2 / 3) / w
    target -= excess
    slope = min(scale, (radius - target) / space) if space > 0 else scale
    dx = target + (x - outer) * scale - np.abs(out[:, 0])
    dx += np.maximum(0, x - outer) * (slope - scale)
    # Outside the lids, translate the rings together to keep their spacing.
    dz = eye[1] - cz + (eye[3] - h) * np.clip((z - cz) / h, -0.5, 0.5)
    dz += z - out[:, 2]
    dx, dz = dx * weight, dz * weight
    # Slide on the cheek's fitted curve without losing the lid relief.
    u, v = np.abs(out[:, 0]), out[:, 2] - eye[1]
    dist = np.hypot(x - cx, z - cz)
    # Fit a band one eye radius wide. Allow two thirds of a width in depth for the turn to the temple.
    cheek = (dist < w) & (dist > w / 2) & (y < cy + w * 2 / 3)

    def patch(a, b):
        # An arc in x turns more steeply than a parabola near the temple.
        arc = radius - np.sqrt(np.maximum(0, radius**2 - a**2))
        return np.column_stack([np.ones(len(a)), a, b, arc, a * b, b * b])

    base = patch(u, v)
    coeff = np.linalg.lstsq(base[cheek], out[cheek, 1], rcond=None)[0]
    out[:, 0] += np.sign(p[:, 0]) * dx
    out[:, 1] += (patch(u + dx, v + dz) - base) @ coeff
    out[:, 2] += dz


def _relax(base, out, loops, free, adjacent):
    """Share the lid motion with the cheeks and relax the closed backs of the sockets."""
    fixed, inside = set(), []
    passes = 0
    for side in ("eye_L", "eye_R"):
        if not loops[side]:
            continue
        rim = loops[side][0][1]
        fixed.update(rim)
        for i in rim:
            fixed.update(adjacent[i])
        cap = _cap(adjacent, rim)
        fixed.update(cap)
        inside.extend(i for i in cap if adjacent[i].isdisjoint(rim))
        # Reach the outer ring. Diffusion across the socket takes about its radius squared in steps.
        passes = max(passes, len(loops[side]) - 1, int(np.ceil(len(cap) / np.pi)))

    count = np.array([len(row) for row in adjacent])
    a = np.repeat(np.arange(len(out)), count)
    b = np.array([j for row in adjacent for j in row], dtype=np.intp)
    degree = np.maximum(count[:, None], 1)

    def mean(values):
        total = np.zeros_like(out)
        np.add.at(total, a, values[b])
        return total / degree

    # Diffuse the displacements across the socket. On the cheek give equal
    # weight to staying on the fitted surface and to keeping the old curvature.
    delta = out - base
    cheek = (free > 0) & np.any(delta != 0, axis=1)
    cheek[list(fixed)] = False
    move = delta.copy()
    for _ in range(passes):
        smooth = mean(move)
        move[cheek] = ((delta + smooth) / 2)[cheek]
        move[inside] = smooth[inside]
    out[:] = base + move
    # A half step rounds the turn at the back without touching the support ring.
    out[inside] = (out[inside] + mean(out)[inside]) / 2


def _brow(out, faces, eye, free):
    """Ease a peaked forehead into a shallow arc, keeping the central profile."""
    cx, cz, w, h = eye
    # Sample above the lid where the orbit blends into the forehead.
    level = cz + max(h, w / 2)
    for _, line in _sections(out, faces, [level]):
        fore = line[:, 1].min()
        depth = np.ptp(line[:, 1]) / 2
        front = line[line[:, 1] < fore + depth]
        if not len(front) or front[:, 0].max() < cx:
            return
        front = front[front[:, 0].argsort()]
        # Aim the brow normals one eye width behind mid-depth for a broad forehead.
        rise = np.interp(cx, front[:, 0], front[:, 1]) - fore
        focus = depth + w
        excess = max(0, rise - (np.hypot(cx, focus) - focus))
        x, y, z = out.T
        # Quadratic near the bridge, level off at the temple. Gaussian sigma is half an eye.
        across = 2 * x**2 / (cx**2 + x**2)
        # Move the front third together, then fade to zero at the side.
        forward = 1 - _fade(fore + depth / 3, fore + depth, y)
        out[:, 1] -= free * excess * across * forward * np.exp(-2 * ((z - level) / w) ** 2)


def bend(points, quads, at, chin, far, goal):
    """Return new cage positions, leaving both the input mesh and drawing intact."""
    origin = np.array([0, 0, chin])
    p = (np.asarray(points, float) - origin) / far
    faces = np.asarray(quads, dtype=np.intp)
    goal = {view: np.asarray(goal[view], float) for view in ("front", "side", "eye")}
    marks = {k: (at[k] - origin) / far for k in ("eye", "mouth", "nose", "ear")}
    marks["chin"] = 0
    adjacent = [set() for _ in p]
    for a, b in zip(faces.ravel(), np.roll(faces, 1, axis=1).ravel(), strict=True):
        adjacent[a].add(b)
        adjacent[b].add(a)
    loops = wires.openings(p, faces, marks)
    rim = p[loops["eye_L"][0][1]] if loops["eye_L"] else p[:0]
    # Without a lip loop estimate its half-width from a quarter of the lower face.
    lip = loops["mouth"][0][0] if loops["mouth"] else marks["mouth"][2] / 4
    root, free, ears = _ear(p, faces, marks, adjacent)
    out = _fit(p, faces, marks, goal, rim, lip, ears)
    if root:
        _carry(p, out, root, free)
    if len(rim):
        base = out.copy()
        _eyes(p, out, rim, marks, goal["eye"], free)
        _relax(base, out, loops, free, adjacent)
        _brow(out, faces, goal["eye"], free)
    return out * far + origin
