# SPDX-License-Identifier: GPL-3.0-only
"""Trace a drawing: a few anchors per line, and the line snaps to the ink between them. No bpy."""

from __future__ import annotations

import heapq

import numpy as np

STEP = [(dy, dx, (dy * dy + dx * dx) ** 0.5) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]


def _blur(a, sigma):
    r = max(1, int(3 * sigma + 0.5))
    k = np.exp(-(np.arange(-r, r + 1) ** 2) / (2 * sigma * sigma))
    k /= k.sum()
    for axis in (0, 1):
        n = a.shape[axis]
        p = np.pad(a, [(r, r) if i == axis else (0, 0) for i in range(2)], mode="edge")
        rows = [p[i : i + n] if axis == 0 else p[:, i : i + n] for i in range(2 * r + 1)]
        a = k[r] * rows[r]
        for i in range(r):  # both sides weigh the same
            a += k[i] * (rows[i] + rows[-1 - i])
    return a


def enlarge(a, times):
    """Bilinear, sampled so that pixel centers keep their coordinates (x + 0.5) * times - 0.5."""
    out = a
    for axis in (0, 1):
        n = out.shape[axis]
        at = np.clip((np.arange(n * times) + 0.5) / times - 0.5, 0, n - 1)
        lo = np.minimum(at.astype(int), max(n - 2, 0))
        t = (at - lo).reshape([-1 if i == axis else 1 for i in range(out.ndim)])
        out = np.take(out, lo, axis) * (1 - t) + np.take(out, np.minimum(lo + 1, n - 1), axis) * t
    return out


def ink(grey, sigma=1.6, full=None):
    """0..1: how much a pixel sits on the middle of a dark stroke (largest second derivative across it). 1 is a stroke
    `full` darker than what lies round it and as wide as `sigma` looks for. Left out it is what the thin lines of an
    enlarged drawing come to, a fifth of the way from its darkest to its lightest place. It never goes by how much of the
    picture is ink: then a line would be strong in a small picture and gone in a large one."""
    g = _blur(grey.astype(float), sigma)
    gy, gx = np.gradient(g)
    gyy, gyx = np.gradient(gy)
    _, gxx = np.gradient(gx)
    curve = (gxx + gyy) / 2 + np.sqrt(((gxx - gyy) / 2) ** 2 + gyx**2)
    full = np.ptp(grey) / 5 if full is None else full
    # Across a stroke of twice that width, the one that answers most, the curve is 0.484 / sigma^2 of its darkness.
    return np.clip(curve * sigma * sigma / (0.484 * max(full, 0.01)), 0, 1)


def edge(rgb, sigma=1.2):
    """0..1: how strongly the color changes, for borders drawn without a line. 1 is two thirds of the way from the
    darkest to the lightest place of the picture, as the rim of an ink line has it."""
    total = 0
    for c in range(3):
        gy, gx = np.gradient(_blur(rgb[..., c].astype(float), sigma))
        total = total + gx * gx + gy * gy
    full = 0.67 * max(np.ptp(rgb, axis=(0, 1)).max(), 0.05)
    # The slope of a blurred step is its height / (sigma * sqrt(2 pi)).
    return np.clip(np.sqrt(total) * sigma * 2.5066 / full, 0, 1)


def path(strength, start, goal, corridor, guide=None, leash=8.0):
    """Cheapest way from start to goal over the strong pixels; leaving `guide` by `leash` costs as much as no ink."""
    (y0, x0), (y1, x1) = start, goal
    h, w = strength.shape
    top, left = max(0, min(y0, y1) - corridor), max(0, min(x0, x1) - corridor)
    bottom, right = min(h, max(y0, y1) + corridor + 1), min(w, max(x0, x1) + corridor + 1)
    cost = 0.03 + (1 - strength[top:bottom, left:right]) ** 3
    if guide is not None:
        yy, xx = np.mgrid[top:bottom, left:right]
        far = np.min((yy[..., None] - guide[:, 0]) ** 2 + (xx[..., None] - guide[:, 1]) ** 2, axis=-1)
        cost = cost + far / leash**2
    a, b = (y0 - top, x0 - left), (y1 - top, x1 - left)
    best = np.full(cost.shape, np.inf)
    back = {}
    best[a] = 0
    queue = [(0.0, a)]
    while queue:
        d, at = heapq.heappop(queue)
        if at == b:
            break
        if d > best[at]:
            continue
        for dy, dx, long in STEP:
            y, x = at[0] + dy, at[1] + dx
            if 0 <= y < cost.shape[0] and 0 <= x < cost.shape[1]:
                n = d + cost[y, x] * long
                if n < best[y, x]:
                    best[y, x] = n
                    back[y, x] = at
                    heapq.heappush(queue, (n, (y, x)))
    out = [b]
    while out[-1] != a:
        out.append(back[out[-1]])
    return [(y + top, x + left) for y, x in reversed(out)]


def nearest(strength, at, radius):
    """The strongest pixel around an anchor, preferring close ones."""
    y, x = at
    h, w = strength.shape
    y0, x0 = max(0, y - radius), max(0, x - radius)
    window = strength[y0 : min(h, y + radius + 1), x0 : min(w, x + radius + 1)]
    yy, xx = np.mgrid[: window.shape[0], : window.shape[1]]
    far = np.hypot(yy + y0 - y, xx + x0 - x) / max(radius, 1)
    i = np.unravel_index(np.argmax(window - 0.5 * far), window.shape)
    return int(i[0] + y0), int(i[1] + x0)


def smooth(points, sigma):
    """Take the pixel stairs out of a line; the ends stay."""
    p = np.asarray(points, float)
    if len(p) < 5:
        return p
    r = min(int(3 * sigma), len(p) - 1)
    k = np.exp(-(np.arange(-r, r + 1) ** 2) / (2 * sigma * sigma))
    k /= k.sum()
    wide = np.vstack([2 * p[0] - p[r:0:-1], p, 2 * p[-1] - p[-2 : -r - 2 : -1]])
    return np.stack([np.convolve(wide[:, c], k, "valid") for c in range(2)], axis=1)


def curve(points, closed=False, count=24):
    """Catmull-Rom through the points, one array of samples per gap."""
    p = np.asarray(points, float)
    ends = (p[-2:-1], p[1:2]) if closed else (2 * p[:1] - p[1:2], 2 * p[-1:] - p[-2:-1])
    q = np.vstack([ends[0], p, ends[1]])
    t = np.linspace(0, 1, count)[:, None]
    return [
        0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3)
        for a, b, c, d in zip(q, q[1:], q[2:], q[3:], strict=False)
    ]


def snap(strength, anchors, scale, *, pull=2.5, corridor=6, closed=False):
    """Anchors in drawing pixels to a snapped line in drawing pixels.

    Returns the line and how much of it really lies on the ink (0..1); a low value means the anchors are off.
    """
    grid = [
        nearest(
            strength, (round((y + 0.5) * scale - 0.5), round((x + 0.5) * scale - 0.5)), round(pull * scale)
        )
        for x, y in anchors
    ]
    if closed:
        grid.append(grid[0])
    line = [grid[0]]
    for a, b, guide in zip(grid[:-1], grid[1:], curve(grid, closed), strict=True):
        if a != b:
            line += path(strength, a, b, round(corridor * scale), guide, 2 * scale)[1:]
    on = float(np.mean([strength[p] > 0.25 for p in line]))
    fine = smooth(line, 1.5 * scale)
    return np.stack([(fine[:, 1] + 0.5) / scale - 0.5, (fine[:, 0] + 0.5) / scale - 0.5], axis=1), on


def thin(points, tolerance):
    """Fewest points that stay within `tolerance` of the line (Ramer-Douglas-Peucker)."""
    p = np.asarray(points, float)
    keep, stack = {0, len(p) - 1}, [(0, len(p) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        d = p[b] - p[a]
        n = np.hypot(*d)
        q = p[a + 1 : b] - p[a]
        off = np.abs(q[:, 0] * d[1] - q[:, 1] * d[0]) / n if n > 1e-9 else np.hypot(q[:, 0], q[:, 1])
        i = int(np.argmax(off))
        if off[i] > tolerance:
            keep.add(a + 1 + i)
            stack += [(a, a + 1 + i), (a + 1 + i, b)]
    return p[sorted(keep)]


def gap(a, b):
    """Distances from every point of line a to line b, both as dense point lists."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1)).min(1)


def kink(points, reach=3.0):
    """Sharpest turn of a line in degrees, looking `reach` pixels to both sides: a jump to a neighbour line shows here."""
    p = np.asarray(points, float)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    at = np.arange(reach, s[-1] - reach, 0.5)
    if not len(at):
        return 0.0, p[0]
    here, back, on = (
        np.stack([np.interp(at + d, s, p[:, c]) for c in (0, 1)], 1) for d in (0, -reach, reach)
    )
    a, b = here - back, on - here
    turn = np.degrees(np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))))
    i = int(np.argmax(turn))
    return float(turn[i]), here[i]


ZOOM = 3
CORNER = 45  # degrees; a sharper turn is either a real corner or a jump


def run(rgb, table, scale=4):
    """Snap every line of {name: {"view", "at", "closed"?, "map"?}}. Returns lines with points, and the doubtful ones."""
    points = np.vstack([np.asarray(t["at"], float) for t in table.values()])
    x0, y0 = np.maximum(points.min(0) - 20, 0).astype(int)
    x1, y1 = points.max(0).astype(int) + 21
    big = enlarge(rgb[y0:y1, x0:x1], scale)
    maps = {"ink": ink(big.mean(2)), "edge": edge(big)}
    lines, weak = {}, []
    for name, t in table.items():
        kind, closed = t.get("map", "ink"), bool(t.get("closed"))
        line, on = snap(maps[kind], np.asarray(t["at"], float) - [x0, y0], scale, closed=closed)
        line += np.array([x0, y0])
        turn, where = kink(line)
        if on < 0.65 or (turn > CORNER and not closed):
            weak.append(
                {
                    "name": name,
                    "on_ink": round(on, 2),
                    "turn": round(turn),
                    "at": [round(float(c)) for c in where],
                }
            )
        lines[name] = {"view": t["view"], "closed": closed,
                       "points": [[round(float(c), 2) for c in p] for p in thin(line, 0.12)]}  # fmt: skip
    return lines, weak


def dense(points, closed=False, step=1.0):
    p = np.asarray(points, float)
    if closed:
        p = np.vstack([p, p[:1]])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    at = np.linspace(0, s[-1], max(2, int(s[-1] / step) + 1))
    return np.stack([np.interp(at, s, p[:, c]) for c in (0, 1)], 1)


def overlay(rgb, lines, crop=True):
    """The picture in pale gray, enlarged, with the lines on it; returns it and its top left corner."""
    lines = list(lines)
    x0 = y0 = 0
    if crop:
        points = np.vstack([x["points"] for x in lines])
        x0, y0 = np.maximum(points.min(0) - 12, 0).astype(int)
        x1, y1 = points.max(0).astype(int) + 13
        rgb = rgb[y0:y1, x0:x1]
    pale = enlarge(rgb.mean(2), ZOOM) * 0.5 + 0.5
    out = np.repeat(pale[..., None], 3, axis=2)
    for line in lines:
        spots = (dense(line["points"], line.get("closed"), 0.2) - [x0, y0] + 0.5) * ZOOM - 0.5
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            x, y = (np.round(spots) + np.array([dx, dy])).astype(int).T
            ok = (x >= 0) & (y >= 0) & (x < out.shape[1]) & (y < out.shape[0])
            out[y[ok], x[ok]] = (0.85, 0.2, 0.1)
    return out, (int(x0), int(y0))


def model_lines(ids, depth, normal):
    """Pixels where a drawing of the model would have a line, and a clay picture. Depth in pixels."""
    marks = np.zeros(ids.shape, bool)
    spots = []
    for axis in (0, 1):
        cut = lambda a, lo, hi: np.take(a, range(lo, a.shape[axis] + hi), axis)  # noqa: B023, E731
        a, b = cut(ids, 0, -1), cut(ids, 1, 0)
        outside = (a < 0) != (b < 0)
        jump = np.abs(cut(depth, 0, -1) - cut(depth, 1, 0))
        fold = (cut(normal, 0, -1) * cut(normal, 1, 0)).sum(-1) < 0.85
        line = outside | (
            (a >= 0) & (b >= 0) & ((jump > 6) | (fold & (jump < 6)) | ((a != b) & (jump > 1.5)))
        )
        y, x = np.nonzero(line)
        half = [0.5 * (axis == 1), 0.5 * (axis == 0)]
        spots.append(np.stack([x + half[0], y + half[1]], 1))
        marks[y, x] = True
    light = np.array([-0.35, -0.75, 0.55])
    side = np.abs(normal[..., 0]).mean() > np.abs(normal[..., 1]).mean()
    light = light[[1, 0, 2]] * [-1, 1, 1] if side else light
    if normal[..., 1].mean() > 0 and not side:  # seen from the back
        light = light * [1, -1, 1]
    clay = np.where(ids < 0, 1.0, 0.35 + 0.5 * np.clip((normal * light).sum(-1), 0, 1))
    clay = np.where(marks & (ids >= 0), 0.1, clay)
    return np.vstack(spots), np.repeat(clay[..., None], 3, axis=2)
