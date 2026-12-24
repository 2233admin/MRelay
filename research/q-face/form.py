"""女孩素体：头、耳、躯干、腿、手臂按参考的比例和人体的起伏重新定截面，再从手腕接出五指手。
通用的比例调整是 character.proportion，这个脚本只负责做出原始素体。

从还没有手指的无指素体开始（#52 合并后的 doll.blend）：
blender -b 那一版doll.blend --python research/q-face/form.py -- 输出.blend
然后跑 lash.py 重贴睫毛，再跑 face.py 的 keys 重做形态键。
"""

import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector

EAR = slice(373, 462)
# Where the numbers come from: front view of Q.png for what it shows (waist, feet, arms, ears), a Nendoroid head
# (40 x 35 mm, 120 mm round) for the skull, GSC's own Nendoroid Doll measurements for what the dress hides.
WIDE = [(4.5, 0.6),
    (4.6, 0.70), (4.7, 0.825), (4.8, 0.93), (4.95, 0.995), (5.1, 1.03), (5.3, 1.06), (5.55, 1.078), (5.8, 1.08), (6.0, 1.062)]  # fmt: skip
CROWN = (0.0, 0.35, 5.62), (1.08, 1.19, 1.205), 2.12  # middle, reach, roundness of the top of the head
RISE = [
    (0.0, 0.0),
    (0.35, 0.35),
    (1.35, 1.23),
    (2.30, 2.13),
    (3.20, 3.25),
    (3.60, 3.62),
    (5.0, 5.0),
]  # height before, after
REACH = [
    (0.0, 0.0), (0.30, 0.315), (0.60, 0.615), (1.20, 1.21), (1.88, 1.89), (2.40, 2.41),
]  # shoulder and arm, sideways
# z: inner, outer, front, back
LEG = [
    (0.30, 0.160, 0.424, -0.195, 0.148), (0.42, 0.186, 0.398, -0.120, 0.138), (0.60, 0.170, 0.416, -0.122, 0.154),
    (0.80, 0.136, 0.450, -0.134, 0.202), (0.95, 0.120, 0.474, -0.146, 0.226), (1.08, 0.122, 0.470, -0.162, 0.206),
    (1.20, 0.122, 0.462, -0.188, 0.172), (1.30, 0.112, 0.466, -0.202, 0.160), (1.45, 0.092, 0.488, -0.218, 0.182),
    (1.65, 0.064, 0.530, -0.262, 0.232), (1.90, 0.040, 0.572, -0.306, 0.286), (2.10, 0.028, 0.590, -0.325, 0.320),
    (2.28, 0.016, 0.588, -0.340, 0.372),
]  # fmt: skip
# z: half width, front, back
TRUNK = [
    (2.13, 0.590, -0.318, 0.345), (2.38, 0.588, -0.345, 0.410), (2.60, 0.548, -0.358, 0.392), (2.80, 0.478, -0.352, 0.332),
    (3.00, 0.404, -0.332, 0.268), (3.20, 0.366, -0.316, 0.232), (3.40, 0.380, -0.328, 0.244), (3.60, 0.426, -0.354, 0.290),
    (3.78, 0.466, -0.350, 0.322), (3.95, 0.494, -0.310, 0.328), (4.10, 0.468, -0.244, 0.294), (4.20, 0.315, -0.170, 0.242),
    (4.30, 0.172, -0.120, 0.204), (4.42, 0.138, -0.124, 0.166), (4.60, 0.134, -0.132, 0.144), (4.72, 0.138, -0.132, 0.140),
]  # fmt: skip
# x: front, back, low, high
ARM = [
    (0.44, -0.225, 0.240, 3.715, 4.180), (0.58, -0.196, 0.202, 3.782, 4.178), (0.74, -0.170, 0.174, 3.820, 4.154),
    (0.92, -0.144, 0.150, 3.846, 4.128), (1.08, -0.136, 0.144, 3.854, 4.118), (1.28, -0.115, 0.128, 3.874, 4.100),
    (1.42, -0.126, 0.122, 3.868, 4.108), (1.66, -0.106, 0.100, 3.894, 4.088), (1.89, -0.086, 0.086, 3.922, 4.062),
    (1.99, -0.086, 0.086, 3.922, 4.062),
]  # fmt: skip

STRENGTH = 1.8
# What lies under the skin, one side: from, to, how wide, how far it lifts (+) or sinks (-) the surface.
UNDER = [
    ((0.07, -0.22, 4.13), (0.46, -0.11, 4.18), 0.075, 0.020),  # collarbone
    ((0.15, -0.12, 4.27), (0.30, -0.06, 4.25), 0.075, -0.014),  # hollow above it
    ((0.12, 0.02, 4.60), (0.03, -0.16, 4.20), 0.075, 0.010),  # neck muscle to the breastbone
    ((0.10, -0.33, 3.44), (0.32, -0.18, 3.24), 0.080, 0.007),  # edge of the ribs, barely there
    ((0.26, -0.32, 2.62), (0.48, -0.06, 2.84), 0.080, 0.009),  # rim of the pelvis
    ((0.00, 0.33, 4.00), (0.00, 0.27, 2.80), 0.075, -0.016),  # spine
    ((0.17, 0.34, 3.92), (0.26, 0.32, 3.62), 0.090, 0.013),  # shoulder blade
    ((0.285, -0.20, 1.28), (0.285, -0.19, 1.24), 0.080, 0.014),  # kneecap
    ((0.20, 0.18, 0.98), (0.21, 0.16, 0.82), 0.080, 0.009),  # calf, inner head
    ((0.38, 0.18, 1.04), (0.37, 0.15, 0.92), 0.080, 0.007),  # calf, outer head
    ((0.20, 0.10, 0.55), (0.21, 0.10, 0.42), 0.075, -0.010),  # beside the heel tendon
    ((0.37, 0.10, 0.55), (0.36, 0.10, 0.42), 0.075, -0.010),
    ((0.17, 0.00, 0.35), (0.17, 0.00, 0.33), 0.075, 0.016),  # ankle, inside a little higher
    ((0.41, 0.03, 0.31), (0.41, 0.03, 0.29), 0.075, 0.016),
    ((1.32, 0.12, 3.98), (1.34, 0.12, 3.98), 0.075, 0.012),  # elbow
    ((1.90, 0.05, 4.05), (1.92, 0.05, 4.05), 0.075, 0.008),  # wrist
]


def ease(v, lo, hi):
    t = np.clip((v - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def smooth(table, at, wide=0.05):
    table = np.asarray(table, float)
    fine = np.arange(table[0, 0], table[-1, 0] + 1e-6, 0.01)
    k = np.exp(-(np.linspace(-2, 2, 2 * int(wide * 200) + 1) ** 2) / 2)
    k /= k.sum()
    pad = len(k) // 2
    out = []
    for c in range(1, table.shape[1]):
        v = np.interp(fine, table[:, 0], table[:, c])
        ends = np.concatenate([2 * v[0] - v[pad:0:-1], v, 2 * v[-1] - v[-2 : -pad - 2 : -1]])
        out.append(np.interp(at, fine, np.convolve(ends, k, "valid")))
    return out


def cut(p, edges, axis, v, keep):
    """Where the mesh crosses a plane."""
    a, b = p[edges[:, 0]], p[edges[:, 1]]
    m = (a[:, axis] - v) * (b[:, axis] - v) < 0
    t = (v - a[m, axis]) / (b[m, axis] - a[m, axis])
    q = a[m] + (b[m] - a[m]) * t[:, None]
    return q[keep(q)]


def spans(p, edges, axis, at, keep, across):
    """Lowest and highest extent across the limb, at every station along it."""
    rows = []
    for v in at:
        q = cut(p, edges, axis, v + 1e-5, keep)
        rows.append([v] + [f(q[:, c]) for c in across for f in (np.min, np.max)])
    return np.array(rows)


def refit(value, have, want, station):
    """Linear map from the span it has to the span it should have."""
    lo, hi = (np.interp(station, have[:, 0], have[:, c]) for c in (1, 2))
    a, b = want
    return a + (value - lo) / (hi - lo) * (b - a)


def body(mesh):
    p = np.array([v.co[:] for v in mesh.vertices])
    edges = np.array([e.vertices[:] for e in mesh.edges])
    s = np.sign(p[:, 0])
    away = np.abs(p[:, 0])
    p[:, 0] += (
        s * (smooth(REACH, away)[0] - away) * ease(p[:, 2], 3.55, 3.8) * (1 - ease(p[:, 2], 4.22, 4.32))
    )
    p[:, 2] = smooth(RISE, p[:, 2], 0.12)[0]
    p[:, 1] *= 1 + 0.14 * (1 - ease(p[:, 2], 0.2, 0.4)) * ease(-p[:, 1], 0.0, 0.2)  # foot length
    q = p.copy()
    q[:, 0] = np.abs(p[:, 0])
    x, y, z = q.T.copy()
    side = lambda r: r[:, 0] > 0.0  # noqa: E731

    legs = spans(p, edges, 2, np.arange(0.28, 2.29, 0.02), side, (0, 1))
    inner, outer, front, back = smooth(LEG, z)
    w = ease(z, 0.3, 0.42) * (1 - ease(z, 2.03, 2.28))
    nx = refit(x, legs[:, [0, 1, 2]], (inner, outer), z)
    ny = refit(y, legs[:, [0, 3, 4]], (front, back), z)
    q[:, 0] += w * (nx - x)
    q[:, 1] += w * (ny - y)

    trunk = spans(
        p,
        edges,
        2,
        np.arange(2.13, 4.72, 0.02),
        lambda r: np.abs(r[:, 0]) < np.where(r[:, 2] < 3.6, 0.7, 0.5),
        (0, 1),
    )
    half, front, back = smooth(TRUNK, z, 0.06)
    w = ease(z, 2.03, 2.28) * (1 - ease(x, 0.48, 0.70) * ease(z, 3.55, 3.72))
    arms_on = ease(z, 3.6, 3.75) * (1 - ease(z, 4.2, 4.3))
    nx = refit(x, np.c_[trunk[:, 0], trunk[:, 1], trunk[:, 2]], (-half, half), z)
    ny = refit(y, trunk[:, [0, 3, 4]], (front, back), z)
    q[:, 0] += w * (1 - arms_on) * (nx - x)
    q[:, 1] += w * (ny - y)

    arms = spans(p, edges, 0, np.arange(0.44, 1.98, 0.02), lambda r: r[:, 2] > 3.66, (1, 2))
    front, back, low, high = smooth(ARM, x)
    w = ease(x, 0.48, 0.68) * (x < 1.99) * (z > 3.6)
    ny = refit(q[:, 1] * 0 + y, arms[:, [0, 1, 2]], (front, back), x)
    nz = refit(z, arms[:, [0, 3, 4]], (low, high), x)
    q[:, 1] = q[:, 1] * (1 - w) + ny * w
    q[:, 2] += w * (nz - z)

    q[:, 0] *= s
    q[p[:, 0] == 0, 0] = 0
    beside = [[] for _ in p]
    for a, b in edges:
        beside[a].append(b)
        beside[b].append(a)
    soft = ease(z, 0.35, 0.5) * (1 - ease(x, 1.8, 1.95)) * (1 - ease(z, 4.6, 4.7))
    joint = ease(z, 1.98, 2.13) * (1 - ease(z, 2.33, 2.53)) + ease(x, 0.38, 0.5) * (
        1 - ease(x, 0.78, 0.93)
    ) * (z > 3.5)
    soft *= 0.25 + 0.75 * np.clip(joint, 0, 1)
    for i in range(12):  # swell and shrink in turn: evens the surface without thinning it
        mean = np.array([q[n].mean(0) for n in beside])
        q += (0.5 if i % 2 == 0 else -0.52) * soft[:, None] * (mean - q)
    q[p[:, 0] == 0, 0] = 0
    mesh.vertices.foreach_set("co", q.ravel())
    mesh.update()
    out = np.array([v.normal[:] for v in mesh.vertices])
    at = q * [1, 1, 1]
    at[:, 0] = np.abs(at[:, 0])
    lift = np.zeros(len(q))
    for a, b, wide, much in UNDER:
        a, b = np.array(a), np.array(b)
        t = np.clip(((at - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        lift += much * np.exp(-(((at - a - t[:, None] * (b - a)) ** 2).sum(1)) / wide**2)
    q += STRENGTH * lift[:, None] * out
    q[p[:, 0] == 0, 0] = 0
    mesh.vertices.foreach_set("co", q.ravel())


def head(mesh):
    p = np.array([v.co[:] for v in mesh.vertices])
    edges = np.array([e.vertices[:] for e in mesh.edges])
    ears = np.zeros(len(p), bool)
    ears[EAR] = True
    skin = edges[~ears[edges].any(1)]
    middle = p[:, 0] < 1e-4
    deep = np.maximum(p[:, 1] - 0.2, 0)
    p[:, 1] += deep * 0.155 * ease(p[:, 2], 4.6, 4.95)  # deeper back of the head
    q = p.copy()
    x, y, z = p.T
    beside = [[] for _ in p]
    for a, b in edges:
        beside[a].append(b)
        beside[b].append(a)

    # Fill the temples, so that the front view runs from cheek to crown in one curve.
    at = np.arange(4.5, 6.0, 0.02)
    have = spans(p, skin, 2, at, lambda r: r[:, 0] > 0.3, (0,))
    half = np.interp(z, have[:, 0], have[:, 2])
    more = smooth(WIDE, z)[0] - half
    q[:, 0] += more * ease(x / half, 0.6, 1.0) * ease(z, 4.48, 4.65) * (1 - ease(z, 5.8, 6.0)) * ~ears

    # A round crown in place of the point.
    centre, reach, power = (np.array(v) for v in CROWN)
    q += (ease(z, 5.75, 6.2) * ~ears)[:, None] * (onto(q, centre, reach, power) - q)

    def mean_of(q):  # the middle line has its other neighbours in the mirror half
        out = []
        for i, n in enumerate(beside):
            r = q[n]
            if middle[i]:
                r = np.vstack([r, r[~middle[n]] * [-1, 1, 1]])
            out.append(r.mean(0))
        return np.array(out)

    free = np.maximum(ease(z, 5.5, 6.0), ease(y, -0.1, 0.4) * ease(z, 4.55, 4.75))
    free[ears] = 0
    root = np.arange(373, 389)
    around = np.array([j for i in root for j in beside[i] if not ears[j]])
    for i in range(24):
        step = (0.5 if i % 2 == 0 else -0.52) * free[:, None] * (mean_of(q) - q)
        step[around] = 0
        q += step

    round_ = np.maximum(ease(z, 5.75, 6.2), ease(y, 0.2, 0.8) * ease(z, 4.85, 5.75)) * ~ears
    settle(mesh, q, middle, lambda r: onto(r, centre, reach, power), round_)
    ear(q, root, around)
    near = 1 - ease(np.hypot((q[:, 1] - 0.4) / 1.3, q[:, 2] - 4.82), 0.3, 0.6)
    near *= (q[:, 0] > 0.45) * ~ears
    for _ in range(18):  # no fold where the ear meets jaw and nape
        q += 0.5 * near[:, None] * (mean_of(q) - q)
    q[middle, 0] = 0
    mesh.vertices.foreach_set("co", q.ravel())


def onto(q, centre, reach, power):
    d = q - centre
    size = (np.abs(d / reach) ** power).sum(1) ** (1 / power)
    return centre + d / np.maximum(size, 1e-6)[:, None]


def settle(mesh, q, middle, goal, much):
    """Move the cage until the subdivided surface, not the cage, lies on the goal."""
    n = len(q)
    twin = np.where(middle, np.arange(n), np.arange(n) + n)
    faces = [tuple(f.vertices) for f in mesh.polygons if len(f.vertices) == 4]
    faces += [tuple(twin[list(f)]) for f in faces]
    beside, across = [set() for _ in range(n)], [[] for _ in range(n)]
    for f in faces:
        for i, v in enumerate(f):
            if v < n:
                beside[v] |= {f[i - 1], f[(i + 1) % 4]}
                across[v].append(f[(i + 2) % 4])
    work = [i for i in range(n) if much[i] > 0]
    for _ in range(12):
        full = np.vstack([q, q * [-1, 1, 1]])
        for i in work:
            k = len(across[i])
            limit = (k * k * q[i] + 4 * full[list(beside[i])].sum(0) + full[across[i]].sum(0)) / (k * (k + 5))
            q[i] += much[i] * 0.8 * (goal(limit[None])[0] - limit)
        q[middle, 0] = 0


def ear(q, root, around):
    """A small ear: its front lies on the cheek, its back edge stands off the head, narrower toward the lobe."""
    y, z = q[around][:, 1], q[around][:, 2]
    flat = np.linalg.lstsq(np.c_[np.ones(len(y)), y, z, y**2, z**2], q[around, 0], rcond=None)[0]
    wall = lambda y, z: flat[0] + flat[1] * y + flat[2] * z + flat[3] * y * y + flat[4] * z * z  # noqa: E731
    t = np.radians(115 - 22.5 * np.arange(16))
    cy, cz = 0.40, 4.97
    lobe = 1 - 0.16 * ease(-np.sin(t), 0.0, 1.0)
    y, z = cy + 0.17 * np.cos(t) * lobe, cz + 0.225 * np.sin(t)
    q[root] = np.stack([wall(y, z) + 0.004, y, z], 1)
    out = np.radians(27)
    u, n = np.array([np.sin(out), np.cos(out), 0]), np.array([np.cos(out), -np.sin(out), 0])
    up = np.array([0, 0.1, 1.0])
    hub = np.array([wall(cy, cz), cy, cz]) + 0.05 * u

    def at(a, b, lift):
        r = hub + np.multiply.outer(a, u) + np.multiply.outer(b, up) + np.multiply.outer(lift, n)
        r[:, 0] = np.maximum(r[:, 0], wall(r[:, 1], r[:, 2]) + 0.006 + 0.3 * np.maximum(lift, 0))
        return r

    behind = ease(np.cos(t), -0.9, 0.5)
    for first, long, tall, lift in ((389, 0.182, 0.236, -0.004), (405, 0.200, 0.252, 0.018), (421, 0.170, 0.220, 0.034), (437, 0.124, 0.168, 0.012)):  # fmt: skip
        q[first : first + 16] = at(long * np.cos(t) * lobe, tall * np.sin(t), lift * (0.4 + 0.6 * behind))
    grid = {454: (0, 0.6), 453: (0.6, 0.5), 456: (0.75, 0), 459: (0.5, -0.5), 460: (0, -0.62), 461: (-0.5, -0.45),
            458: (-0.65, 0.05), 455: (-0.55, 0.45), 457: (0, 0)}  # fmt: skip
    for i, (a, b) in grid.items():
        q[i] = at(np.array([a * 0.08]), np.array([b * 0.112]), np.array([-0.002]))[0]


# Hand, palm down, thumb forward. The wrist is a ring of 20: 8 wide, 2 thick. Four fingers of 8 points leave the
# front of the palm, the thumb leaves its side, so everything stays quads.
FINGERS = [  # root across the palm, length, spread, thickness
    (-0.105, 0.235, -7.0, 0.037), (-0.035, 0.262, -1.5, 0.038), (0.035, 0.245, 4.0, 0.037), (0.102, 0.192, 10.0, 0.033),
]  # fmt: skip
JOINTS = (0.13, 0.36, 0.43, 0.50, 0.65, 0.71, 0.77, 0.90)  # loops along a finger, three at each knuckle
AROUND = [(-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0)]


def round_tube(k, wide, tall):
    a, b = AROUND[k]
    f = 0.76 if a and b else 1.0
    return a * f * wide, b * f * tall


def hand(mesh, wrists):
    """Cut the mitten off at the wrist and grow a palm and five fingers."""
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    rims = [[bm.verts[i] for i in ids] for ids in wrists]
    for side, rim in zip((1, -1), rims, strict=True):
        mid = sum((v.co for v in rim), Vector()) / 20
        gone = [v for v in bm.verts if v.is_valid and v.co.x * side > mid.x * side + 0.03 and v not in rim]
        slot = rim[0].link_faces[0].material_index
        turn = lambda v: np.degrees(np.arctan2(v.co.z - mid.z, v.co.y - mid.y)) % 360  # noqa: B023, E731
        order = sorted(rim, key=turn)
        start = min(range(20), key=lambda i: abs(turn(order[i]) - 162))
        ring = [
            order[(start - i) % 20] for i in range(20)
        ]  # over the back from thumb side to little finger, then under
        bmesh.ops.delete(bm, geom=gone, context="VERTS")
        x0, z0 = abs(mid.x), mid.z - 0.004

        def new(x, y, z, side=side):
            return bm.verts.new((side * x, y, z))

        def quad(a, b, c, d, side=side, slot=slot):
            f = bm.faces.new((a, b, c, d) if side > 0 else (d, c, b, a))
            f.smooth, f.material_index = True, slot

        # palm: 9 columns above, 9 below, one point on each edge
        def section(x, wide, thick, arch, middle):
            out = []
            for i in range(20):
                if i < 9 or 10 <= i < 19:
                    c = i / 4 - 1 if i < 9 else 1 - (i - 10) / 4
                    top = 1 if i < 9 else -1
                    y = middle + wide * np.sign(c) * abs(c) ** 0.92
                    z = z0 + top * thick * (1 - 0.42 * abs(c) ** 3) + arch * (1 - c * c)
                    out.append(new(x + (0.018 * (1 - c * c) if x > x0 + 0.2 else 0), y, z))
                else:
                    out.append(new(x, middle + (wide * 1.03 if i == 9 else -wide * 1.03), z0))
            return out

        steps = [(0.055, 0.100, 0.068, 0.0, 0.0), (0.110, 0.122, 0.064, 0.004, -0.002), (0.165, 0.134, 0.058, 0.008, 0.0), (0.225, 0.138, 0.050, 0.010, 0.0), (0.270, 0.139, 0.042, 0.010, 0.0)]  # fmt: skip
        rows = [ring] + [section(x0 + a, *b) for a, *b in steps]
        hole = {18, 19}
        for r in range(5):
            for i in range(20):
                j = (i + 1) % 20
                if r in (1, 2) and i in hole:
                    continue  # the thumb grows here
                quad(rows[r][j], rows[r][i], rows[r + 1][i], rows[r + 1][j])
        end = rows[5]
        over, under = end[:9], [end[18 - i] for i in range(9)]
        between = [end[19]] + [None] * 7 + [end[9]]
        for c in (2, 4, 6):
            between[c] = new(abs(over[c].co.x) - 0.012, over[c].co.y, (over[c].co.z + under[c].co.z) / 2)

        def tube(first, at, axis, across, up, length, thick, joints, droop, first_flip=False):
            last = first
            for t in joints:
                bend = droop * t * t
                c = at + axis * length * t - up * bend * length
                fat = (
                    thick * (1.0 - 0.20 * t) * (1.05 if any(abs(t - k) < 0.02 for k in (0.43, 0.71)) else 1.0)
                )
                now = []
                for k in range(8):
                    a, b = round_tube(k, fat, fat * 0.94)
                    q = c + across * a + up * b
                    now.append(new(*q))
                for k in range(8):
                    m = (k + 1) % 8
                    quad(last[m], last[k], now[k], now[m])
                last = now
            c = at + axis * length - up * droop * length
            fat = thick * 0.52
            cap = [new(*(c - axis * length * 0.015 + across * a * fat + up * b * fat)) for a, b in [(0, 0)]]
            for k in (0, 2, 4, 6):
                quad(last[k], last[(k - 1) % 8], cap[0], last[k + 1])

        up = np.array([0.0, 0.0, 1.0])
        for n, (root, length, spread, thick) in enumerate(FINGERS):
            c = 2 * n
            first = [
                over[c],
                over[c + 1],
                over[c + 2],
                between[c + 2],
                under[c + 2],
                under[c + 1],
                under[c],
                between[c],
            ]
            a = np.radians(spread)
            axis, across = np.array([np.cos(a), np.sin(a), 0.0]), np.array([-np.sin(a), np.cos(a), 0.0])
            at = np.array([x0 + 0.262, root, z0 + 0.006 - 0.004 * abs(n - 1)])
            tube(first, at, axis, across, up, length, thick, JOINTS, 0.10)
        # thumb: out of the 2 x 2 hole on the front edge
        r1, r2, r3 = rows[1], rows[2], rows[3]
        first = [r1[0], r2[0], r3[0], r3[19], r3[18], r2[18], r1[18], r1[19]]
        axis = np.array([0.76, -0.62, -0.20])
        axis /= np.linalg.norm(axis)
        across = np.array([0.63, 0.77, 0.0])
        across /= np.linalg.norm(across)
        lift = np.cross(axis, across)
        lift *= np.sign(lift[2])
        across = across - axis * (across @ axis)
        across /= np.linalg.norm(across)
        at = np.array([x0 + 0.095, -0.090, z0 - 0.006])
        tube(
            first,
            at,
            axis,
            across,
            lift,
            0.225,
            0.044,
            (0.22, 0.36, 0.43, 0.50, 0.66, 0.73, 0.80, 0.91),
            0.02,
        )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    palm = [v for v in bm.verts if 1.90 < abs(v.co.x) < 2.19]
    for _ in range(4):  # take the fold out of the roots of thumb and fingers
        bmesh.ops.smooth_vert(bm, verts=palm, factor=0.35, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    for v in bm.verts:  # a doll's hands are a little large
        x = abs(v.co.x) - 1.89
        if x > 0:
            grow = 1 + 0.1 * min(1, x / 0.08)
            v.co = Vector(((1.89 + x * grow) * (1 if v.co.x > 0 else -1), v.co.y * grow, 3.99 + (v.co.z - 3.99) * grow))
    loose = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bm.to_mesh(mesh)
    bm.free()


def main():
    for name, work in (("Doll.Body", body), ("Doll.Head", head)):
        obj = bpy.data.objects[name]
        if obj.data.shape_keys:
            obj.shape_key_clear()
        if name == "Doll.Body":
            x = np.array([v.co.x for v in obj.data.vertices])
            wrists = [np.flatnonzero(np.abs(x * k - 1.88) < 0.02).tolist() for k in (1, -1)]
            assert [len(w) for w in wrists] == [20, 20], "手已经做过了"
        work(obj.data)
        if name == "Doll.Body":
            hand(obj.data, wrists)
    dolls = {o for o in bpy.data.objects if o.name.startswith("Doll.")}
    bpy.data.libraries.write(sys.argv[-1], dolls, fake_user=True, compress=True)


main()
