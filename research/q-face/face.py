"""素体脸型的候选：正面轮廓不变。脸只改前后深度，后脑修圆；眼、耳、嘴的形状不碰。

blender -b src/mrelay/character/assets/doll.blend --python research/q-face/face.py -- 幅度|doll 输出.blend

幅度只把嘴往回收；doll 按娃娃头的规律重定整张脸的前后：额头最靠前，眼眶贴在鼓起的脸面上，鼻子只有一个小尖。
"""

import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

doll = sys.argv[-2] == "doll"
amount, out = 1.0 if doll else float(sys.argv[-2]), sys.argv[-1]
# Middle of the face, height: how far back (+) or forward (-) at amount 1.
PROFILE = [(4.30, 0.0), (4.42, 0.055), (4.55, 0.115), (4.66, 0.145), (4.78, 0.14), (4.90, 0.09), (5.02, 0.02), (5.2, -0.03), (5.5, -0.06), (5.9, -0.05), (6.3, -0.015), (6.7, 0.0)]  # fmt: skip
WIDTH = [(4.3, 0.5), (4.5, 0.7), (4.7, 0.85), (5.0, 0.95), (5.5, 1.0), (6.2, 0.95), (6.7, 0.5)]


def coords(data):
    p = np.empty(len(data) * 3)
    data.foreach_get("co", p)
    return p.reshape(-1, 3)


def push(p):
    """One smooth field for skin, eyes and lashes alike, so nothing that touches comes apart."""
    x, y, z = p.T
    fine = np.linspace(4.2, 6.8, 261)
    bend = np.interp(fine, *zip(*PROFILE, strict=True))
    kernel = np.exp(-(np.linspace(-2, 2, 25) ** 2) / 2)
    bend = np.convolve(np.pad(bend, 12, mode="edge"), kernel / kernel.sum(), "valid")
    r = np.clip(np.abs(x) / np.interp(z, *zip(*WIDTH, strict=True)), 0, 1)
    socket = -0.045 * np.exp(-(((np.abs(x) - 0.47) / 0.3) ** 2) - ((z - 5.1) / 0.24) ** 2)
    step = np.interp(z, fine, bend) * (1 - r**2) ** 1.5 + socket
    return amount * step * np.clip((0.15 - y) / 0.25, 0, 1)


def ridge(obj):
    """Even out the edge from the forehead to the nose bridge, away from the lids and above the cheeks."""
    mesh = obj.data
    p = coords(mesh.vertices)
    beside = [[] for _ in p]
    for e in mesh.edges:
        a, b = e.vertices
        beside[a].append(b)
        beside[b].append(a)
    faces = {}
    for f in mesh.polygons:
        for k in f.edge_keys:
            faces[k] = faces.get(k, 0) + 1
    rim = [i for k, n in faces.items() if n == 1 for i in k if p[i, 0] > 0.2 and p[i, 1] < 0]
    far = np.sqrt(((p[:, None, ::2] - p[rim][None][:, :, ::2]) ** 2).sum(-1)).min(1)
    free = (
        np.clip((far - 0.05) / 0.12, 0, 1)
        * np.clip((0.1 - p[:, 1]) / 0.3, 0, 1)
        * np.clip((0.5 - p[:, 0]) / 0.25, 0, 1)
    )
    free *= np.clip((p[:, 2] - 4.88) / 0.22, 0, 1) * np.clip((6.0 - p[:, 2]) / 0.5, 0, 1)
    y = p[:, 1].copy()
    for _ in range(30):
        y += 0.5 * free * (np.array([y[n].mean() for n in beside]) - y)
    return p[:, 1] + (y - p[:, 1]) * min(1, amount * 1.3)


def skull(obj):
    """Lay the back of the head on an egg: round behind, drawn in toward the neck. Ears and front stay."""
    mesh = obj.data
    p = coords(mesh.vertices)
    start = p.copy()
    ease = lambda v, lo, hi: (lambda t: t * t * (3 - 2 * t))(np.clip((v - lo) / (hi - lo), 0, 1))  # noqa: E731
    free = ease(p[:, 1], 0.1, 0.8) * ease(p[:, 2], 4.5, 4.8)
    free[373:462] = 0
    middle = np.array([0, 0.28, 5.62])
    d = p - middle
    reach = np.stack([np.full(len(p), 1.0), np.full(len(p), 1.1), np.where(d[:, 2] > 0, 1.225, 1.12)], 1)
    egg = middle + d / np.sqrt(((d / reach) ** 2).sum(1))[:, None]
    p += free[:, None] * (egg - p)
    beside = [[] for _ in p]
    for e in mesh.edges:
        a, b = e.vertices
        beside[a].append(b)
        beside[b].append(a)
    crown = np.clip((p[:, 1] - 0.0) / 0.3, 0, 1) * ease(p[:, 2], 5.6, 6.3)
    soft = np.maximum(free * (1 - free) * 4, crown)
    soft[373:462] = 0
    for i in range(16):
        mean = np.array([p[n].mean(0) for n in beside])
        p += (0.5 if i % 2 == 0 else -0.52) * soft[:, None] * (mean - p)
    p[start[:, 0] < 1e-4, 0] = 0
    p[:, 2] = np.minimum(p[:, 2], start[:, 2].max())
    mesh.vertices.foreach_set("co", p.ravel())


def close_lids(head, ball):
    """Where the lid edge stands in front of the eyeball, run it back onto the ball. Nothing visible from outside."""
    tree = BVHTree.FromPolygons([v.co for v in ball.data.vertices], [f.vertices for f in ball.data.polygons])
    count = {}
    for f in head.data.polygons:
        for k in f.edge_keys:
            count[k] = count.get(k, 0) + 1
    for i in {i for k, n in count.items() if n == 1 for i in k}:
        v = head.data.vertices[i].co
        if v.x > 0.2 and v.y < 0:
            hit = tree.ray_cast(Vector((v.x, -3, v.z)), Vector((0, 1, 0)))[0] or tree.find_nearest(v)[0]
            v.y = max(v.y, hit.y + 0.02)


MIDDLE = [(4.36, -0.66), (4.44, -0.72), (4.52, -0.755), (4.6, -0.775), (4.72, -0.785), (4.86, -0.775), (5.0, -0.775), (5.15, -0.79), (5.35, -0.825), (5.6, -0.855), (5.85, -0.84), (6.1, -0.765), (6.35, -0.62)]  # fmt: skip
SIDE = [
    (4.42, 0.56),
    (4.6, 0.74),
    (4.8, 0.86),
    (5.0, 0.92),
    (5.3, 0.97),
    (5.7, 1.0),
    (6.1, 0.92),
    (6.35, 0.8),
]
EDGE = [
    (4.36, -0.5),
    (4.5, -0.38),
    (4.65, -0.22),
    (4.85, -0.02),
    (5.1, 0.15),
    (6.35, 0.15),
]  # depth where the front view's outline runs


def curve(table, z):
    fine = np.linspace(4.2, 6.6, 241)
    v = np.interp(fine, *zip(*table, strict=True))
    k = np.exp(-(np.linspace(-2, 2, 21) ** 2) / 2)
    return np.interp(z, fine, np.convolve(np.pad(v, 10, mode="edge"), k / k.sum(), "valid"))


def surface(x, z):
    """The doll's face as one swelling surface."""
    x = np.abs(x)
    front = curve(MIDDLE, z)
    r = np.clip(x / curve(SIDE, z), 0, 0.999)
    y = front + (curve(EDGE, z) - front) * (1 - (1 - r**2) ** 0.62)
    y -= 0.035 * np.exp(-(((x - 0.44) / 0.2) ** 2) - ((z - 4.74) / 0.14) ** 2)  # cheek
    y -= 0.05 * np.exp(-((x / 0.05) ** 2) - ((z - 4.80) / 0.045) ** 2)  # nose
    y -= 0.018 * np.exp(-((x / 0.09) ** 2) - ((z - 4.61) / 0.05) ** 2)  # mouth
    return y


def face(objects):
    ease = lambda v, lo, hi: (lambda t: t * t * (3 - 2 * t))(np.clip((v - lo) / (hi - lo), 0, 1))  # noqa: E731
    head = next(o for o in objects if o.name == "Doll.Head")
    p = coords(head.data.vertices)
    count = {}
    for f in head.data.polygons:
        for k in f.edge_keys:
            count[k] = count.get(k, 0) + 1
    rim = sorted({i for k, n in count.items() if n == 1 for i in k if p[i, 0] > 0.2 and p[i, 1] < 0})
    far = np.sqrt(((p[:, None, ::2] - p[rim][None][:, :, ::2]) ** 2).sum(-1)).min(1)
    goal = surface(p[:, 0], p[:, 2])
    # The eye goes along as one piece: a plane through how far its lid has to move.
    flat = np.stack([p[rim, 0], p[rim, 2], np.ones(len(rim))], 1)
    lid = np.linalg.lstsq(flat, goal[rim] + 0.012 - p[rim, 1], rcond=None)[0]
    shift = lambda q, k: np.abs(q[:, 0]) * k[0] + q[:, 2] * k[1] + k[2]  # noqa: E731
    lips = np.hypot(p[:, 0] / 1.3, p[:, 2] - 4.6)
    ring = (lips > 0.07) & (lips < 0.13) & (p[:, 1] < 0)
    mouth = float((goal - p[:, 1])[ring].mean())
    step = goal - p[:, 1]
    m = ease(lips, 0.05, 0.14)
    step = step * m + mouth * (1 - m)
    e = ease(far, 0.0, 0.075)
    step = step * e + shift(p, lid) * (1 - e)
    r = np.abs(p[:, 0]) / curve(SIDE, p[:, 2])
    step *= (
        (1 - ease(r, 0.72, 0.99))
        * ease(p[:, 2], 4.33, 4.72)
        * (1 - ease(p[:, 2], 6.0, 6.4))
        * ease(-p[:, 1], -0.12, 0.12)
    )
    p[:, 1] += step
    head.data.vertices.foreach_set("co", p.ravel())
    seen = {head.data}
    for o in objects:
        if o.data in seen or o.name in ("Doll.Head", "Doll.Body"):
            continue
        seen.add(o.data)
        q = coords(o.data.vertices)
        q[:, 1] += mouth if o.name == "Doll.Lip" else shift(q, lid)
        o.data.vertices.foreach_set("co", q.ravel())


done = set()
parts = [
    o for o in bpy.data.objects if o.name.startswith("Doll.") and o.type == "MESH" and o.name != "Doll.Body"
]
if doll:
    skull(bpy.data.objects["Doll.Head"])
    face(parts)
for obj in [] if doll else parts:
    if obj.data in done:
        continue
    done.add(obj.data)
    if obj.name == "Doll.Head":
        skull(obj)
        y = ridge(obj)
        for v, d in zip(obj.data.vertices, y, strict=True):
            v.co.y = d
    p = coords(obj.data.vertices)
    p[:, 1] += push(p)
    obj.data.vertices.foreach_set("co", p.ravel())
close_lids(bpy.data.objects["Doll.Head"], bpy.data.objects["Doll.Sclera.L"])
dolls = {o for o in bpy.data.objects if o.name.startswith("Doll.")}
bpy.data.libraries.write(out, dolls, fake_user=True, compress=True)
