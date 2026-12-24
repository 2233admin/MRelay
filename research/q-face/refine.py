"""补排以后修形：手、手腕、脖子和头的侧面。只动点，不动布线。由 loops.py 调用。

身体改的是极限曲面上的位置，再反求控制笼，所以看到的就是写下的数。
"""

import numpy as np

EAR = slice(373, 462)
# along a finger: share of its length, half width, half thickness (index finger; the others keep their own size)
TAPER = [
    (0.00, 0.0395, 0.0400), (0.14, 0.0385, 0.0390), (0.30, 0.0374, 0.0368), (0.43, 0.0376, 0.0366), (0.56, 0.0358, 0.0342),
    (0.71, 0.0345, 0.0322), (0.82, 0.0325, 0.0292), (1.00, 0.0300, 0.0262),
]  # fmt: skip
SIZE = (1.0, 1.02, 0.99, 0.88, 1.02)
KNUCKLE = (0.43, 0.71)


def ease(v, lo, hi):
    t = np.clip((v - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def bump(p, a, b, wide):
    """1 on the stretch from a to b, fading over `wide`."""
    a, b = np.array(a, float), np.array(b, float)
    t = np.clip((p - a) @ (b - a) / max((b - a) @ (b - a), 1e-12), 0, 1)
    return np.exp(-(((p - a - t[:, None] * (b - a)) ** 2).sum(1)) / wide**2)


def fair(p, beside, much, rounds, middle):
    """Swell and shrink in turn: takes out ripples, keeps the volume."""
    for i in range(rounds * 2):
        q = np.array([p[n].mean(0) for n in beside])
        q[middle, 0] = 0
        p = p + (0.5 if i % 2 == 0 else -0.52) * much[:, None] * (q - p)
    return p


def links(n, faces):
    beside = [set() for _ in range(n)]
    for f in faces:
        for i, v in enumerate(f):
            beside[v] |= {f[i - 1], f[(i + 1) % len(f)]}
    return [list(b) for b in beside]


def finger(q, frame, n, others, marks):
    """Taper, joints, a pad below. Every section is set outright, not scaled from what was there."""
    root, axis, across, up, length = frame
    droop = 0.02 if n == 4 else 0.10
    d = q - root
    t = d @ axis / length
    line = lambda t: root + np.outer(t * length, axis) - np.outer(droop * t * t * length, up)  # noqa: E731
    off = q - line(t)
    a, b = off @ across, off @ up
    away = np.hypot(a, b)
    ids = np.flatnonzero((t > (0.20 if n == 4 else 0.10)) & (away < 0.06) & (away < others))
    s, a, b, own = t[ids], a[ids], b[ids], SIZE[n]
    table = np.array(TAPER)
    own_marks = marks[ids]
    for mark, where in ((1, 0.905), (2, 0.965), (3, 1.0)):  # edge of the cap, ring inside it, middle point
        s = np.where(own_marks == mark, where, s)
    dome = np.clip(1 - (np.clip(s - 0.80, 0, 1) / 0.20) ** 2.4, 0, 1) ** (1 / 2.2)
    side, face = a / np.maximum(np.hypot(a, b), 1e-9), b / np.maximum(np.hypot(a, b), 1e-9)
    wide, thick = (np.interp(s, table[:, 0], table[:, c]) * own for c in (1, 2))
    back, belly = np.clip(face, 0, 1), np.clip(-face, 0, 1)
    for k in KNUCKLE:
        near = np.exp(-(((s - k) / 0.05) ** 2))
        thick = thick + near * (0.0009 * back - 0.0008 * belly)
    for k in (0.26, 0.57, 0.84):
        thick = thick + 0.0014 * np.exp(-(((s - k) / 0.08) ** 2)) * belly
    r = 1 / ((np.abs(side) / wide) ** 2.2 + (np.abs(face) / thick) ** 2.2) ** (1 / 2.2) * dome
    fade = ease(s, *((0.15, 0.40) if n == 4 else (0.08, 0.26)))
    a2, b2 = a + (side * r - a) * fade, b + (face * r - b) * fade
    curl = 0.045 * s**2 if n < 4 else 0.0 * s
    q[ids] = line(s) + np.outer(a2, across) + np.outer(b2 - curl * length, up)
    return ids


# What lies under the skin of a real body, softened for a doll. One side; from, to, reach, how far it lifts.
UNDER = [
    ((0.52, -0.02, 4.17), (0.62, 0.03, 4.15), 0.110, 0.014),  # deltoid
    ((0.80, 0.00, 4.14), (0.82, 0.00, 4.14), 0.070, -0.006),  # where it ends
    ((0.86, -0.15, 3.99), (1.02, -0.14, 3.99), 0.080, 0.008),  # biceps
    ((0.80, 0.15, 3.97), (0.98, 0.14, 3.97), 0.080, 0.007),  # triceps
    ((1.24, 0.12, 3.98), (1.25, 0.12, 3.98), 0.045, 0.010),  # point of the elbow
    ((0.24, 0.40, 2.50), (0.27, 0.38, 2.42), 0.170, 0.020),  # seat
    ((0.20, 0.31, 2.17), (0.36, 0.27, 2.17), 0.070, -0.012),  # fold below it
    ((0.00, 0.23, 3.18), (0.00, 0.27, 3.00), 0.110, -0.010),  # small of the back
    ((0.00, -0.33, 2.98), (0.00, -0.33, 2.99), 0.032, -0.010),  # navel
    ((0.00, -0.35, 3.80), (0.00, -0.33, 3.10), 0.040, -0.004),  # middle line
    ((0.17, 0.34, 3.92), (0.25, 0.32, 3.64), 0.075, 0.008),  # shoulder blade
    ((0.285, -0.20, 1.37), (0.285, -0.20, 1.34), 0.060, 0.012),  # kneecap
    ((0.17, -0.15, 1.36), (0.17, -0.15, 1.32), 0.050, -0.007),  # beside it
    ((0.41, -0.15, 1.36), (0.41, -0.15, 1.32), 0.050, -0.007),
    ((0.23, 0.17, 1.33), (0.35, 0.17, 1.33), 0.065, -0.008),  # back of the knee
    ((0.20, 0.20, 1.02), (0.22, 0.19, 0.86), 0.090, 0.010),  # calf, inner head hangs lower
    ((0.39, 0.18, 1.08), (0.38, 0.17, 0.96), 0.080, 0.008),
    ((0.29, 0.14, 0.52), (0.29, 0.15, 0.36), 0.060, -0.008),  # tendon above the heel
    ((0.17, 0.02, 0.37), (0.17, 0.02, 0.36), 0.065, 0.007),  # ankle bones, the inner one higher
    ((0.41, 0.04, 0.31), (0.41, 0.04, 0.30), 0.065, 0.007),
    ((0.29, 0.17, 0.13), (0.29, 0.17, 0.10), 0.090, 0.012),  # heel
    ((0.17, -0.12, 0.05), (0.18, -0.22, 0.05), 0.110, -0.018),  # arch, inner side of the foot
    ((0.13, -0.42, 0.07), (0.14, -0.45, 0.07), 0.060, 0.008),  # ball of the big toe
]  # fmt: skip
# along the arm: share by which it is wider or thinner there
SLEEVE = [(0.6, 1.0), (0.95, 1.02), (1.10, 0.985), (1.21, 0.95), (1.33, 1.05), (1.45, 1.06), (1.62, 0.99), (1.80, 0.96), (1.90, 1.0)]  # fmt: skip


# height: inner and outer side, front, back. The outer calf sits higher than the inner one, the leg is narrowest above the ankle.
LEG = [
    (0.10, 0.165, 0.424, -0.195, 0.150), (0.22, 0.170, 0.414, -0.160, 0.145), (0.32, 0.176, 0.410, -0.130, 0.142),
    (0.42, 0.186, 0.400, -0.119, 0.139), (0.52, 0.189, 0.398, -0.112, 0.140), (0.62, 0.177, 0.409, -0.114, 0.156),
    (0.76, 0.152, 0.437, -0.127, 0.190), (0.92, 0.126, 0.466, -0.144, 0.220), (1.04, 0.121, 0.474, -0.157, 0.215),
    (1.16, 0.123, 0.467, -0.176, 0.186), (1.28, 0.115, 0.466, -0.196, 0.164), (1.38, 0.105, 0.475, -0.207, 0.164),
    (1.50, 0.087, 0.493, -0.224, 0.188), (1.65, 0.064, 0.530, -0.262, 0.232), (1.80, 0.050, 0.555, -0.290, 0.265),
]  # fmt: skip


def smooth(at, value, where, wide=0.05):
    """A curve through a table, rounded over `wide`."""
    fine = np.arange(at[0], at[-1] + 1e-6, 0.01)
    k = np.exp(-(np.linspace(-2, 2, 2 * int(wide * 200) + 1) ** 2) / 2)
    pad = len(k) // 2
    v = np.interp(fine, at, value)
    v = np.concatenate([2 * v[0] - v[pad:0:-1], v, 2 * v[-1] - v[-2 : -pad - 2 : -1]])
    return np.interp(where, fine, np.convolve(v, k / k.sum(), "valid"))


def spans(p, pairs, axis, at):
    """Lowest and highest extent of the leg at every height."""
    a, b = p[pairs[:, 0]], p[pairs[:, 1]]
    rows = []
    for v in at + 1e-5:
        m = (a[:, 2] - v) * (b[:, 2] - v) < 0
        t = (v - a[m, 2]) / (b[m, 2] - a[m, 2])
        c = a[m, axis] + (b[m, axis] - a[m, axis]) * t
        rows.append((v, c.min(), c.max()))
    return np.array(rows)


def anatomy(half, q):
    """Joints narrow, muscles and bone just show: a person drawn short, not a tube."""
    x, z = q[:, 0].copy(), q[:, 2].copy()
    arm = ease(x, 0.60, 0.80) * (1 - ease(x, 1.78, 1.92)) * (z > 3.7)
    knots = np.array(SLEEVE)
    fine = np.arange(0.6, 1.91, 0.01)
    soft = np.convolve(np.pad(np.interp(fine, *knots.T), 6, mode="edge"), np.hanning(15)[1:-1] / np.hanning(15).sum(), "valid")
    size = 1 + (np.interp(x, fine, soft) - 1) * arm
    q[:, 1] *= size
    q[:, 2] = np.where(arm > 0, 3.99 + (z - 3.99) * size, z)
    # a heel is about as wide as the ankle above it
    heel = (x < 0.6) * ease(q[:, 1], -0.22, 0.06) * (1 - ease(z, 0.16, 0.34))
    q[:, 0] += heel * 0.13 * (0.292 - q[:, 0])
    leg = x < 0.62
    pairs = np.array(sorted({tuple(sorted((f[i - 1], f[i]))) for f in half.faces for i in range(4) if leg[f[i]] and leg[f[i - 1]]}))
    table = np.array(LEG)
    inner, outer, front, back = (smooth(table[:, 0], table[:, c], z) for c in range(1, 5))
    top = 1 - ease(z, 1.50, 1.70)
    for axis, low, high, w in ((0, inner, outer, ease(z, 0.14, 0.26) * top), (1, front, back, ease(z, 0.42, 0.54) * top)):
        have = spans(q, pairs, axis, np.arange(0.06, 1.75, 0.01))
        lo, hi = (np.interp(z, have[:, 0], have[:, c]) for c in (1, 2))
        want = low + (q[:, axis] - lo) / np.maximum(hi - lo, 1e-6) * (high - low)
        q[:, axis] += leg * w * (want - q[:, axis])
    ankle = leg * (q[:, 1] > -0.42) * ease(z, 0.07, 0.20) * (1 - ease(z, 0.45, 0.80))
    q = even(q, half.faces, ankle, 10.0)
    out = half.normals(q)
    lift = np.zeros(len(q))
    for a, b, wide, much in UNDER:
        lift += much * bump(q, a, b, wide)
    flat = q[:, 2].copy()
    q += lift[:, None] * out
    q[:, 2] = np.where(z < 0.12, np.maximum(q[:, 2], np.minimum(flat, z)), q[:, 2])  # nothing goes into the floor
    # the inner edge of the sole leaves the ground
    q[:, 2] += 0.024 * bump(q, (0.15, -0.10, 0.0), (0.17, -0.22, 0.0), 0.110) * (q[:, 2] < 0.12)
    return q


def body(half, frames, marks):
    q = half.limit()
    beside = links(len(q), half.faces)
    mid = half.middle

    # wrist: wider than thick, a small bump of bone on the little finger's side
    x = q[:, 0]
    arm = (q[:, 2] > 3.7) & (x > 0.5)
    w = arm * ease(x, 1.50, 1.86) * (1 - ease(x, 1.88, 2.14))
    q[:, 2] += w * -0.11 * (q[:, 2] - 3.992)
    q[:, 1] += w * -0.03 * q[:, 1]
    out = half.normals(q)
    q += (0.007 * bump(q, (1.82, 0.055, 4.045), (1.84, 0.055, 4.045), 0.04) * arm)[:, None] * out

    away = np.array([np.linalg.norm(np.cross(q - f[0], f[1]), axis=1) + 9 * ((q - f[0]) @ f[1] < 0) for f in frames])
    used = np.zeros(len(q), bool)
    for n, frame in enumerate(frames):
        others = np.delete(away, n, 0).min(0)
        used[finger(q, frame, n, others + 0.004, marks)] = True

    # palm: ball of the thumb, heel of the hand, hollow between them, knuckles on the back
    out = half.normals(q)
    palm = arm * ease(x, 1.84, 2.0) * ~used
    under, over = np.clip(-out[:, 2], 0, 1) * palm, np.clip(out[:, 2], 0, 1) * palm
    lift = 0.017 * under * bump(q, (1.99, -0.075, 3.93), (2.10, -0.105, 3.93), 0.055)
    lift += 0.010 * under * bump(q, (1.98, 0.080, 3.93), (2.12, 0.105, 3.93), 0.055)
    lift -= 0.008 * under * bump(q, (2.08, 0.005, 3.94), (2.13, 0.000, 3.94), 0.050)
    lift += 0.005 * under * bump(q, (2.17, -0.11, 3.95), (2.17, 0.10, 3.95), 0.028)
    for root, *_ in frames[:4]:
        lift += 0.0065 * over * bump(q, root + [-0.012, 0, 0.03], root + [0.006, 0, 0.03], 0.026)
    q += lift[:, None] * out
    root, axis, _, _, length = frames[4]
    web = arm * bump(q, root, root + axis * length * 0.20, 0.060)
    web = np.clip(1.5 * np.maximum(web, palm * bump(q, (2.08, -0.13, 3.98), (2.12, -0.14, 3.98), 0.05)), 0, 1)
    for _ in range(60):  # fill the pinch between thumb and hand, touch nothing that bulges
        out = half.normals(q)
        up = ((np.array([q[n].mean(0) for n in beside]) - q) * out).sum(1)
        q += (0.7 * web * np.maximum(up, 0))[:, None] * out
    q = fair(q, beside, web, 6, mid)

    q = anatomy(half, q)

    # neck: a clean column that runs into the shoulders, no rings at its foot
    foot = (np.abs(q[:, 0]) < 0.6) * ease(q[:, 2], 4.02, 4.12) * (1 - ease(q[:, 2], 4.42, 4.55))
    foot *= 1 - ease(q[:, 0], 0.38, 0.6)
    q = fair(q, beside, foot, 14, mid)
    out = half.normals(q)
    lift = 0.018 * bump(q, (0.12, 0.09, 4.33), (0.34, 0.06, 4.20), 0.105)  # the slope from neck to shoulder
    lift += 0.010 * bump(q, (0.11, 0.00, 4.55), (0.03, -0.14, 4.21), 0.050)  # neck muscle to the breastbone
    lift -= 0.010 * bump(q, (0.0, -0.13, 4.215), (0.0, -0.13, 4.22), 0.045)  # hollow of the throat
    lift += 0.007 * bump(q, (0.09, -0.20, 4.155), (0.40, -0.12, 4.185), 0.060)  # collarbone
    q += lift[:, None] * out
    q[mid, 0] = 0
    half.reach(q)


SKULL = (0.0, 0.32, 5.75), (1.08, 1.23, 1.215)  # middle and reach of the egg the nape lies on


KEEP = 4.0


def bend(p, faces):
    """How the surface bends at every point, as a matrix: cotangent weights, each quad split both ways."""
    n = len(p)
    out, area = np.zeros((n, n)), np.zeros(n)
    for a, b, c, d in faces:
        for i, j, k in ((a, b, c), (a, c, d), (a, b, d), (b, c, d)):
            size = np.linalg.norm(np.cross(p[j] - p[i], p[k] - p[i]))
            for u, v, w in ((i, j, k), (j, k, i), (k, i, j)):  # the angle at w faces the edge u, v
                cot = 0.25 * ((p[u] - p[w]) @ (p[v] - p[w])) / max(size, 1e-9)
                out[u, v] += cot
                out[v, u] += cot
                out[u, u] -= cot
                out[v, v] -= cot
                area[w] += size / 12
    return out, area


def even(p, faces, much, keep):
    """Move points along their normals until the skin between the fixed parts bends as evenly as it can."""
    free = np.flatnonzero(much > 0.01)
    normal = np.zeros_like(p)
    for f in faces:
        c = p[list(f)]
        normal[list(f)] += np.cross(c[2] - c[0], c[3] - c[1])
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-9)[:, None]
    lap, area = bend(p, faces)
    lap = (lap / np.maximum(area, 1e-9)[:, None]).T  # how the bend changes, not the bend: round stays round
    lap = bend(p, faces)[0] @ lap.T
    near = np.flatnonzero(np.abs(lap[:, free]).sum(1) > 0)
    near = near[much[near] > 0]
    root = 1 / np.sqrt(area[near])
    rows, goal = [], []
    for c in range(3):
        rows.append(lap[np.ix_(near, free)] * normal[free, c] * root[:, None])
        goal.append(-(lap[near] @ p[:, c]) * root)
    rows.append(np.diag(keep * (1.02 - much[free]) / 0.05))
    goal.append(np.zeros(len(free)))
    lift = np.linalg.lstsq(np.vstack(rows), np.concatenate(goal), rcond=None)[0]
    out = p.copy()
    out[free] += lift[:, None] * normal[free]
    return out


# Upper lid from the outer to the inner corner, x and z, traced from both eyes of Q.png: flat, cutting the iris off.
UPPER = [
    (0.705, 5.152), (0.637, 5.165), (0.567, 5.170), (0.512, 5.169), (0.457, 5.165), (0.405, 5.160), (0.355, 5.153),
    (0.316, 5.140), (0.291, 5.112), (0.280, 5.070),
]  # fmt: skip
IRIS = 0.464, 5.090, 0.153, 0.168, 2.3  # middle, half width, half height, squareness
PUPIL = 0.443, 5.092, 0.022, 0.044, 2.0
LIGHT = 0.443, 5.146, 0.018, 0.019, 2.0


def lids(obj, face, c):
    """Lay the upper lid flat over the iris; the loops round the eye follow."""
    p = np.array([v.co[:] for v in obj.data.vertices])
    ids = {k: list(v) for k, v in obj["parts"].items()}
    ring = ids["eye0"]
    step = np.zeros((len(ring), 2))
    step[10:] = np.array(UPPER) - p[ring[10:]][:, [0, 2]]
    for name, much in (("eye0", 1), ("eye1", 1), ("back", 1), ("eye2", 0.75), ("eye3", 0.35)):
        i = ids[name]
        old = p[i].copy()
        p[np.array(i)[:, None], [0, 2]] += step * much
        x, z = p[i, 0], p[i, 2]
        if name in ("eye2", "eye3"):
            p[i, 1] += face.skin(c, x, z) - face.skin(c, old[:, 0], old[:, 2])
        else:
            p[i, 1] = face.ball(c, x, z) + old[:, 1] - face.ball(c, old[:, 0], old[:, 2])
    # pressed flat, the loops must not run into each other
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from mrelay.character.face import apart

    rings = {n: p[ids[n]].copy() for n in ("eye0", "eye1", "eye2", "eye3", "back")}
    where, at = apart(rings, p, np.array([e.vertices[:] for e in obj.data.edges]), ids)
    old = p[where].copy()
    p[where[:, None], [0, 2]] = at[:, [0, 2]]
    p[where, 1] += face.skin(c, at[:, 0], at[:, 2]) - face.skin(c, old[:, 0], old[:, 2])
    return p


def disc(shape, n, low=-9.0, high=9.0):
    """A square grid pressed into a rounded outline; low and high cut it off level."""
    x, z, wide, tall, power = shape
    points = []
    for v in np.linspace(-1, 1, n):
        for u in np.linspace(-1, 1, n):
            far = max(abs(u), abs(v))
            turn = np.arctan2(v, u) if far else 0.0
            r = (abs(np.cos(turn)) ** power + abs(np.sin(turn)) ** power) ** (-1 / power) * far
            points.append((x + wide * r * np.cos(turn), z + tall * r * np.sin(turn)))
    q = np.array(points)
    top, bottom = (np.array([f(t) if callable(f) else f for t in q[:, 0]]) for f in (high, low))
    if np.any(top < 9) or np.any(bottom > -9):  # squeeze the rows between the outline and the cut
        half = tall * (1 - np.minimum(np.abs((q[:, 0] - x) / wide), 1) ** power) ** (1 / power)
        q = q.reshape(n, n, 2)
        t = np.linspace(0, 1, n)
        u = np.linspace(-0.985, 0.985, n)
        for i in range(n):
            a = x + wide * np.sign(u[i]) * abs(u[i]) ** 0.8
            half = tall * (1 - abs((a - x) / wide) ** power) ** (1 / power)
            lo = max(z - half, low(a) if callable(low) else low)
            hi = max(lo + 0.002, min(z + half, high(a) if callable(high) else high))
            q[:, i, 0], q[:, i, 1] = a, lo + (hi - lo) * t
        q = q.reshape(-1, 2)
    faces = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(n - 1) for i in range(n - 1)]
    return q, faces


def iris(bpy, face, c):
    """The layers of the iris, redrawn from Q.png: dark edge, body, shade under the lid, small pupil, one light on top
    of it, a pale crescent below, a tick either side. All on the eyeball, so they turn with it."""
    x, z, wide, tall, power = IRIS
    body = x, z, wide - 0.013, tall - 0.010, power
    left, right = (0.335, 5.072, 0.024, 0.0075, 2.0), (0.583, 5.068, 0.022, 0.0105, 2.0)
    layers = {
        "Iris": (0.002, [disc(IRIS, 11)]),
        "Amber": (0.004, [disc(body, 11)]),
        "Shade": (0.0055, [disc(body, 11, low=lambda a: 5.098 + 0.35 * (a - PUPIL[0]) ** 2)]),
        "Shine": (0.0055, [disc(body, 11, high=lambda a: 4.972 + 1.6 * (a - x) ** 2)]),
        "Pupil": (0.007, [disc(PUPIL, 9)]),
        "Spark": (0.009, [disc(LIGHT, 5)]),
        "Accent": (0.009, [disc(left, 5), disc(right, 5)]),
    }
    for name, (gap, pieces) in layers.items():
        points, faces = np.vstack([q for q, _ in pieces]), []
        for i, (_, f) in enumerate(pieces):
            faces += [tuple(v + sum(len(q) for q, _ in pieces[:i]) for v in g) for g in f]
        p = np.c_[points[:, 0], face.ball(c, points[:, 0], points[:, 1]), points[:, 1]]
        p = c + (p - c) * (1 + gap / face.BALL)
        for side, s in (("L", 1), ("R", -1)):
            obj = bpy.data.objects.get(f"Doll.{name}.{side}")
            like = obj or bpy.data.objects[f"Doll.Iris.{side}"]
            mesh = bpy.data.meshes.new(f"Doll.{name}.{side}")
            mesh.from_pydata((p * [s, 1, 1]).tolist(), [], [g[::s] for g in faces])
            mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
            mesh.materials.append(like.data.materials[0])
            if obj is None:
                obj = like.copy()
                obj.name = f"Doll.{name}.{side}"
                bpy.context.scene.collection.objects.link(obj)
            obj.data = mesh


def head(obj):
    """Upper lid, iris, ear, side of the face and nape. Nose, mouth, lashes and the front outline stay."""
    import bpy
    import face

    mesh = obj.data
    c = face.centre()
    p = lids(obj, face, c)
    iris(bpy, face, c)
    start = p.copy()
    faces = [tuple(f.vertices) for f in mesh.polygons]
    beside = links(len(p), faces)
    mid = p[:, 0] < 1e-6
    x, y, z = p.T
    hold = np.zeros(len(p), bool)
    hold[EAR] = True
    for name, ids in obj["parts"].items():  # lids, lips, inside of the mouth
        hold[list(ids)] = True
    for i in np.flatnonzero(hold):
        if EAR.start <= i < EAR.stop:
            hold[[j for j in beside[i] if not EAR.start <= j < EAR.stop]] = True  # the seam of the ear
    # under the lash's outer tip the skin must not move: the lash lies on it
    lash = np.exp(-((np.maximum(0, np.abs(x - 0.58) - 0.33) / 0.10) ** 2 + (np.maximum(0, np.abs(z - 5.2) - 0.14) / 0.10) ** 2))
    lash *= y < -0.22

    # the ear: a rim that stands up, a hollow in front of its lower half
    out = np.array([np.cos(np.radians(27)), -np.sin(np.radians(27)), 0])
    y0, z0 = p[EAR.start + 48 : EAR.start + 64, 1].mean(), p[EAR.start + 48 : EAR.start + 64, 2].mean()
    inside = np.arange(EAR.start + 64, EAR.stop)
    low = np.exp(-(((y[inside] - y0 + 0.03) / 0.075) ** 2) - ((z[inside] - z0 + 0.03) / 0.10) ** 2)
    p[inside] -= (0.030 * low)[:, None] * out
    p[EAR.start + 48 : EAR.start + 64] += 0.004 * out

    egg, reach = (np.array(v) for v in SKULL)
    d = p - egg
    on = egg + d / np.sqrt(((d / reach) ** 2).sum(1))[:, None]
    nape = 0.7 * ease(y, 0.45, 0.85) * (1 - ease(z, 5.25, 5.7)) * ~hold
    p = p + nape[:, None] * (on - p)
    back = ease(y, 0.25, 0.5) * ease(z, 4.42, 4.55) * (1 - ease(z, 5.5, 5.8)) * ~hold
    p = fair(p, beside, back, 18, mid)
    side = ease(x, 0.32, 0.60) * ease(y, -0.72, -0.45) * (1 - ease(y, 0.45, 0.85)) * ease(z, 4.36, 4.46)
    side *= (1 - ease(z, 5.15, 5.45)) * (1 - lash) * ~hold
    for _ in range(2):
        p = even(p, faces, side, KEEP)
    p[mid, 0] = 0
    step = p - start
    print(f"头：动了 {(np.linalg.norm(step, axis=1) > 1e-5).sum()} 点，最多 {np.linalg.norm(step, axis=1).max():.3f}")
    mesh.shape_keys.key_blocks[0].data.foreach_set("co", p.ravel())
    mesh.vertices.foreach_set("co", p.ravel())
    mesh.update()
    face.keys()  # blink and jaw as before, worked out again for the new lids
