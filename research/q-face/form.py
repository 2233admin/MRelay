"""素体修形：只移动点，布线不动。头、耳、躯干、腿、手臂按目标轮廓重新定截面，节状的棱和鼓包随之消失。

blender -b 上一版doll.blend --python research/q-face/form.py -- 输出.blend
然后跑 lash.py 重贴睫毛，再跑 face.py 的 keys 重做形态键。
"""

import sys

import bpy
import numpy as np

EAR = slice(373, 462)
# Half width of the head from the front, ears left out.
WIDE = [(4.8, 0.90), (4.95, 0.935), (5.1, 0.965), (5.3, 0.985), (5.55, 0.99), (5.8, 0.985), (6.0, 0.965)]
CROWN = (0.0, 0.27, 5.62), (0.99, 1.10, 1.205), 2.06  # middle, reach, roundness of the top of the head
# z: inner, outer, front, back
LEG = [
    (0.30, 0.155, 0.425, -0.200, 0.150), (0.42, 0.175, 0.405, -0.130, 0.145), (0.60, 0.165, 0.420, -0.135, 0.165),
    (0.90, 0.125, 0.460, -0.155, 0.215), (1.10, 0.115, 0.470, -0.165, 0.215), (1.35, 0.110, 0.468, -0.190, 0.180),
    (1.55, 0.098, 0.482, -0.215, 0.185), (1.85, 0.065, 0.520, -0.262, 0.240), (2.15, 0.042, 0.548, -0.305, 0.305),
    (2.45, 0.016, 0.552, -0.345, 0.370),
]  # fmt: skip
# z: half width, front, back
TRUNK = [
    (2.30, 0.552, -0.330, 0.345), (2.55, 0.548, -0.368, 0.425), (2.80, 0.512, -0.395, 0.410), (3.00, 0.450, -0.385, 0.340),
    (3.20, 0.395, -0.352, 0.285), (3.35, 0.392, -0.352, 0.285), (3.55, 0.430, -0.385, 0.325), (3.75, 0.465, -0.392, 0.360),
    (3.95, 0.470, -0.350, 0.360), (4.10, 0.470, -0.290, 0.315), (4.20, 0.330, -0.215, 0.250), (4.30, 0.195, -0.165, 0.205),
    (4.42, 0.170, -0.145, 0.185), (4.60, 0.168, -0.140, 0.185), (4.72, 0.170, -0.135, 0.180),
]  # fmt: skip
# x: front, back, low, high
ARM = [
    (0.42, -0.260, 0.265, 3.700, 4.215), (0.55, -0.222, 0.228, 3.775, 4.205), (0.70, -0.190, 0.195, 3.808, 4.175),
    (0.90, -0.160, 0.165, 3.836, 4.140), (1.20, -0.138, 0.142, 3.858, 4.120), (1.40, -0.138, 0.140, 3.862, 4.116),
    (1.65, -0.116, 0.116, 3.886, 4.094), (1.85, -0.104, 0.104, 3.898, 4.082), (1.95, -0.130, 0.130, 3.895, 4.085),
]  # fmt: skip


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
    q = p.copy()
    q[:, 0] = np.abs(p[:, 0])
    x, y, z = q.T.copy()
    side = lambda r: r[:, 0] > 0.0  # noqa: E731

    legs = spans(p, edges, 2, np.arange(0.28, 2.46, 0.02), side, (0, 1))
    inner, outer, front, back = smooth(LEG, z)
    w = ease(z, 0.3, 0.42) * (1 - ease(z, 2.2, 2.45))
    nx = refit(x, legs[:, [0, 1, 2]], (inner, outer), z)
    ny = refit(y, legs[:, [0, 3, 4]], (front, back), z)
    q[:, 0] += w * (nx - x)
    q[:, 1] += w * (ny - y)

    trunk = spans(
        p,
        edges,
        2,
        np.arange(2.3, 4.72, 0.02),
        lambda r: np.abs(r[:, 0]) < np.where(r[:, 2] < 3.6, 0.7, 0.5),
        (0, 1),
    )
    half, front, back = smooth(TRUNK, z, 0.06)
    w = ease(z, 2.2, 2.45) * (1 - ease(x, 0.42, 0.62) * ease(z, 3.55, 3.72))
    arms_on = ease(z, 3.6, 3.75) * (1 - ease(z, 4.2, 4.3))
    nx = refit(x, np.c_[trunk[:, 0], trunk[:, 1], trunk[:, 2]], (-half, half), z)
    ny = refit(y, trunk[:, [0, 3, 4]], (front, back), z)
    q[:, 0] += w * (1 - arms_on) * (nx - x)
    q[:, 1] += w * (ny - y)

    arms = spans(p, edges, 0, np.arange(0.42, 1.98, 0.02), lambda r: r[:, 2] > 3.68, (1, 2))
    front, back, low, high = smooth(ARM, x)
    w = ease(x, 0.44, 0.62) * (1 - ease(x, 1.82, 1.95)) * (z > 3.6)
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
    joint = ease(z, 2.15, 2.3) * (1 - ease(z, 2.5, 2.7)) + ease(x, 0.35, 0.45) * (1 - ease(x, 0.7, 0.85)) * (
        z > 3.5
    )
    soft *= 0.25 + 0.75 * np.clip(joint, 0, 1)
    for i in range(12):  # swell and shrink in turn: evens the surface without thinning it
        mean = np.array([q[n].mean(0) for n in beside])
        q += (0.5 if i % 2 == 0 else -0.52) * soft[:, None] * (mean - q)
    q[p[:, 0] == 0, 0] = 0
    mesh.vertices.foreach_set("co", q.ravel())


def head(mesh):
    p = np.array([v.co[:] for v in mesh.vertices])
    edges = np.array([e.vertices[:] for e in mesh.edges])
    ears = np.zeros(len(p), bool)
    ears[EAR] = True
    skin = edges[~ears[edges].any(1)]
    middle = p[:, 0] < 1e-4
    q = p.copy()
    x, y, z = p.T
    beside = [[] for _ in p]
    for a, b in edges:
        beside[a].append(b)
        beside[b].append(a)

    # Fill the temples, so that the front view runs from cheek to crown in one curve.
    at = np.arange(4.8, 6.0, 0.02)
    have = spans(p, skin, 2, at, lambda r: r[:, 0] > 0.5, (0,))
    half = np.interp(z, have[:, 0], have[:, 2])
    more = smooth(WIDE, z)[0] - half
    q[:, 0] += more * ease(x / half, 0.6, 1.0) * ease(z, 4.8, 5.0) * (1 - ease(z, 5.8, 6.0)) * ~ears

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

    settle(mesh, q, middle, lambda r: onto(r, centre, reach, power), ease(z, 5.75, 6.2) * ~ears)
    ear(q, root, around)
    near = 1 - ease(np.hypot(q[:, 1] - 0.3, q[:, 2] - 4.9), 0.3, 0.6)
    near *= (q[:, 0] > 0.45) * ~ears
    for _ in range(14):  # no fold where the ear meets jaw and nape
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
    cy, cz = 0.37, 5.0
    lobe = 1 - 0.16 * ease(-np.sin(t), 0.0, 1.0)
    y, z = cy + 0.15 * np.cos(t) * lobe, cz + 0.195 * np.sin(t)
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
    for first, long, tall, lift in ((389, 0.150, 0.186, -0.004), (405, 0.166, 0.200, 0.016), (421, 0.142, 0.176, 0.030), (437, 0.104, 0.136, 0.010)):  # fmt: skip
        q[first : first + 16] = at(long * np.cos(t) * lobe, tall * np.sin(t), lift * (0.4 + 0.6 * behind))
    grid = {454: (0, 0.6), 453: (0.6, 0.5), 456: (0.75, 0), 459: (0.5, -0.5), 460: (0, -0.62), 461: (-0.5, -0.45),
            458: (-0.65, 0.05), 455: (-0.55, 0.45), 457: (0, 0)}  # fmt: skip
    for i, (a, b) in grid.items():
        q[i] = at(np.array([a * 0.066]), np.array([b * 0.09]), np.array([-0.002]))[0]


def main():
    for name, work in (("Doll.Body", body), ("Doll.Head", head)):
        obj = bpy.data.objects[name]
        if obj.data.shape_keys:
            obj.shape_key_clear()
        work(obj.data)
    dolls = {o for o in bpy.data.objects if o.name.startswith("Doll.")}
    bpy.data.libraries.write(sys.argv[-1], dolls, fake_user=True, compress=True)


main()
