"""素体的脸：型照黏土人（眼睛处宽而浅的凹，脸颊和鼻子连成宽台），结构按动画资产来。

眼洞是开的，眼皮有厚度，眼球是真球面，绕球心转就是看向别处；嘴有口腔、上下牙和舌头。
正面轮廓不变，只改前后。

从提交 0b8d12d 里的 doll.blend 开始，现在的 doll.blend 就是这里的结果：
blender -b 原来的doll.blend --python research/q-face/face.py -- shape 输出.blend
（然后跑 lash.py 重贴睫毛）
blender -b 输出.blend --python research/q-face/face.py -- keys 输出.blend      加 eyeBlink、jawOpen 两个形态键
"""

import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector

FRONT = [(4.35, -0.58), (4.42, -0.715), (4.5, -0.79), (4.6, -0.84), (4.7, -0.868), (4.8, -0.875), (4.9, -0.86), (5.02, -0.825), (5.15, -0.795), (5.3, -0.795), (5.5, -0.825), (5.75, -0.855), (6.0, -0.835), (6.28, -0.74)]  # fmt: skip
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
EDGE = [(4.36, -0.5), (4.5, -0.38), (4.65, -0.22), (4.85, -0.02), (5.1, 0.15), (6.35, 0.15)]
ROUND = [
    (4.35, 2.0),
    (4.55, 2.2),
    (4.78, 2.6),
    (5.0, 2.5),
    (5.4, 2.2),
    (6.3, 2.0),
]  # higher = flatter in front
LAYERS = {"Iris": 0.002, "Amber": 0.004, "Pupil": 0.006, "Shine": 0.008, "Spark": 0.008, "Accent": 0.008}
BALL = 0.6  # radius of the eyeball
TURN = 0.45  # the eye opens a little outward
LID = 0.028  # how far the lid stands in front of it
EARS = slice(373, 462)
LIPS = (
    647,
    638,
    629,
    620,
    611,
    602,
)  # first point of each loop round the mouth, 9 points each, top to bottom


def ease(v, lo, hi):
    t = np.clip((v - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def coords(data):
    p = np.empty(len(data) * 3)
    data.foreach_get("co", p)
    return p.reshape(-1, 3)


def neighbours(mesh):
    beside = [[] for _ in mesh.vertices]
    for e in mesh.edges:
        a, b = e.vertices
        beside[a].append(b)
        beside[b].append(a)
    return beside


def skull(mesh):
    """Lay the back of the head on an egg: round behind, drawn in toward the neck. Ears and front stay."""
    p = coords(mesh.vertices)
    start = p.copy()
    free = ease(p[:, 1], 0.1, 0.8) * ease(p[:, 2], 4.5, 4.8)
    free[EARS] = 0
    middle = np.array([0, 0.28, 5.62])
    d = p - middle
    reach = np.stack([np.full(len(p), 1.0), np.full(len(p), 1.1), np.where(d[:, 2] > 0, 1.225, 1.12)], 1)
    egg = middle + d / np.sqrt(((d / reach) ** 2).sum(1))[:, None]
    p += free[:, None] * (egg - p)
    beside = neighbours(mesh)
    soft = np.maximum(free * (1 - free) * 4, np.clip(p[:, 1] / 0.3, 0, 1) * ease(p[:, 2], 5.6, 6.3))
    soft[EARS] = 0
    for i in range(16):
        mean = np.array([p[n].mean(0) for n in beside])
        p += (0.5 if i % 2 == 0 else -0.52) * soft[:, None] * (mean - p)
    p[start[:, 0] < 1e-4, 0] = 0
    p[:, 2] = np.minimum(p[:, 2], start[:, 2].max())
    mesh.vertices.foreach_set("co", p.ravel())


def curve(table, z):
    fine = np.linspace(4.2, 6.6, 241)
    v = np.interp(fine, *zip(*table, strict=True))
    k = np.exp(-(np.linspace(-2, 2, 13) ** 2) / 2)
    return np.interp(z, fine, np.convolve(np.pad(v, 6, mode="edge"), k / k.sum(), "valid"))


def surface(x, z):
    x = np.abs(x)
    front = curve(FRONT, z)
    r = np.clip(x / curve(SIDE, z), 0, 0.999)
    y = front + (curve(EDGE, z) - front) * (1 - (1 - r ** curve(ROUND, z)) ** 0.6)
    y += 0.085 * np.exp(-(((x - 0.45) / 0.25) ** 2) - ((z - 5.16) / 0.21) ** 2)  # the dent the eye sits in
    y -= 0.03 * np.exp(-(((x - 0.45) / 0.24) ** 2) - ((z - 4.72) / 0.16) ** 2)  # cheek
    y -= 0.036 * np.exp(-((x / 0.06) ** 2) - ((z - 4.79) / 0.055) ** 2)  # nose
    return y


def loop(mesh):
    """The eye opening, in order, starting at the inner end of its lower side."""
    count = {}
    for f in mesh.polygons:
        for k in f.edge_keys:
            count[k] = count.get(k, 0) + 1
    p = coords(mesh.vertices)
    beside = {}
    for a, b in (k for k, n in count.items() if n == 1 and all(p[i, 0] > 0.2 and p[i, 1] < 0 for i in k)):
        beside.setdefault(a, []).append(b)
        beside.setdefault(b, []).append(a)
    inner = min(beside, key=lambda i: p[i, 0])
    down = min(beside[inner], key=lambda i: p[i, 2])
    ring = [inner, down]
    while len(ring) < len(beside):
        ring.append(next(i for i in beside[ring[-1]] if i not in ring))
    return ring[1:] + ring[:1]


def rings(mesh):
    """The eye opening and the three loops round it, matched point for point."""
    first = loop(mesh)
    beside = neighbours(mesh)
    out, used = [first], set(first)
    for _ in range(3):
        out.append([next(j for j in beside[i] if j not in used) for i in out[-1]])
        used.update(out[-1])
    return out


def ball_at(mesh, eye):
    """Centre of the sphere: straight behind the middle of the opening, just deep enough to lie under the face."""
    p = coords(mesh.vertices)[eye[0]]
    x, z = ((p[:, i].min() + p[:, i].max()) / 2 for i in (0, 2))
    c = np.array([x - BALL * np.sin(TURN), 0.0, z])
    c[1] = np.mean(surface(p[:, 0], p[:, 2]) + LID - ball(c, p[:, 0], p[:, 2]))
    return c


def ball(c, x, z):
    """Front of the eyeball; its widest part where there is none."""
    left = BALL**2 - (np.abs(x) - c[0]) ** 2 - (z - c[2]) ** 2
    return c[1] - np.sqrt(np.maximum(left, 0))


def skin(c, x, z):
    """The face, pushed out by the eyeball where that needs room."""
    a, b, k = surface(x, z), ball(c, x, z) - LID, 0.012
    low = np.minimum(a, b)
    return low - k * np.log(np.exp(-(a - low) / k) + np.exp(-(b - low) / k))


def shape(mesh, eye, c):
    p = coords(mesh.vertices)
    ahead = np.array([-v.normal.y for v in mesh.vertices])
    r = np.abs(p[:, 0]) / curve(SIDE, p[:, 2])
    free = (1 - ease(r, 0.78, 1.0)) * ease(p[:, 2], 4.34, 4.5) * (1 - ease(p[:, 2], 6.0, 6.4))
    free *= np.where(p[:, 2] < 4.55, ease(ahead, 0.05, 0.45), 1)  # not the underside of the jaw
    free *= ease(-p[:, 1], -0.12, 0.12)
    beside = neighbours(mesh)
    hold = p[:, 1] > 0.3
    for _ in range(6):
        free = np.where(hold, 0, np.array([free[n].mean() for n in beside]) * 0.5 + free * 0.5)
    p[:, 1] += free * (skin(c, p[:, 0], p[:, 2]) - p[:, 1])
    for ring, gap in zip(eye[:2], (0.011, 0.02), strict=False):
        p[ring, 1] = ball(c, p[ring, 0], p[ring, 2]) - gap
    mesh.vertices.foreach_set("co", p.ravel())


def paint(name, color):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.diffuse_color = (*color, 1)
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*color, 1)
    return m


def inside(mesh, eye, c):
    """The parts that only show in motion: the back of the lids and the mouth."""
    mesh.materials.append(paint("Doll.Mouth", (0.32, 0.05, 0.05)))
    slot = len(mesh.materials) - 1
    p = coords(mesh.vertices)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    v = list(bm.verts)

    def bridge(a, b, closed, material):
        n = len(a)
        for i in range(n if closed else n - 1):
            j = (i + 1) % n
            f = bm.faces.new((a[i], a[j], b[j], b[i]))
            f.smooth, f.material_index = True, material

    rim = [v[i] for i in eye[0]]
    middle = p[eye[0]].mean(0)
    back = []
    for i in eye[0]:
        q = p[i] + (p[i] - middle) * [0.22, 0, 0.45]
        back.append(
            bm.verts.new((q[0], ball(c, q[0], q[2]) + 0.02, q[2]))
        )  # ends inside the ball: no light gets by
    bridge(rim, back, True, 0)

    lips = [v[i] for i in range(LIPS[0], LIPS[0] + 9)]
    for i in (656, 657, 658):
        bm.verts.remove(v[i])
    half = 4
    top, low = p[LIPS[0] : LIPS[0] + 5], p[LIPS[0] + 4 : LIPS[0] + 9][::-1]
    for i in range(half + 1):  # the lips meet on one line
        z = (top[i, 2] + low[i, 2]) / 2
        for q, side in ((lips[i], 0.0008), (lips[8 - i], -0.0008)):
            q.co = (top[i, 0], surface(top[i, 0], z) + 0.008, z + (side if i < half else 0))
    turn = np.linspace(np.pi / 2, -np.pi / 2, 9)
    last = lips
    bag = []
    for wide, high, deep in (
        (None, None, 0.045),
        (0.16, 0.085, 0.075),
        (0.19, 0.105, 0.2),
        (0.15, 0.085, 0.33),
    ):
        now = []
        for i, t in enumerate(turn):
            if wide is None:
                q = lips[i].co + Vector((0, deep, 0))
            else:
                q = Vector((wide * np.cos(t), surface(wide * np.cos(t), 4.59) + deep, 4.6 + high * np.sin(t)))
            if i in (0, 8):
                q.x = 0
            now.append(bm.verts.new(q))
        bridge(last, now, False, slot)
        bag.append(now)
        last = now
    spine = (
        [last[0]]
        + [bm.verts.new((0, last[0].co.y + 0.03, 4.6 + 0.085 * h)) for h in (0.6, 0.0, -0.6)]
        + [last[8]]
    )
    side = [bm.verts.new((0.075, last[0].co.y + 0.03, 4.6 + 0.085 * h)) for h in (0.6, 0.0, -0.6)]
    for quad in (
        (last[0], last[1], side[0], spine[1]), (last[1], last[2], last[3], side[0]), (side[0], last[3], last[4], side[1]),
        (side[1], last[4], last[5], side[2]), (side[2], last[5], last[6], last[7]), (last[7], last[8], spine[3], side[2]),
        (spine[1], side[0], side[1], spine[2]), (spine[2], side[1], side[2], spine[3]),
    ):  # fmt: skip
        f = bm.faces.new(quad)
        f.smooth, f.material_index = True, slot
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.verts.index_update()
    ids = {
        "back": [q.index for q in back],
        "lips": [q.index for q in lips],
        "bag": [[q.index for q in r] for r in bag],
    }
    bm.to_mesh(mesh)
    bm.free()
    return ids


def part(name, points, faces, material):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(map(float, q)) for q in points], [], faces)
    mesh.materials.append(material)
    for f in mesh.polygons:
        f.use_smooth = True
    old = bpy.data.objects.get(name)
    if old:
        bpy.data.objects.remove(old)
    obj = bpy.data.objects.new(name, mesh)
    obj.modifiers.new("Subdivision", "SUBSURF").levels = 2
    bpy.context.scene.collection.objects.link(obj)
    return obj


def teeth():
    """Two bent bars and a tongue, all waiting behind the closed lips."""
    white, pink = paint("Doll.Teeth", (0.9, 0.88, 0.84)), paint("Doll.Tongue", (0.75, 0.25, 0.25))
    for name, low, high in (("Doll.Teeth.Upper", 4.605, 4.65), ("Doll.Teeth.Lower", 4.525, 4.565)):
        n, points, faces = 9, [], []
        for x in np.linspace(-0.105, 0.105, n):
            y = float(surface(0.0, 4.59)) + 0.085 + 5 * x * x
            points += [(x, y, low), (x, y, high), (x, y + 0.025, high), (x, y + 0.025, low)]
        for i in range(n - 1):
            a, b = i * 4, i * 4 + 4
            faces += [(a + k, b + k, b + (k + 1) % 4, a + (k + 1) % 4) for k in range(4)]
        faces += [(0, 1, 2, 3), (4 * n - 1, 4 * n - 2, 4 * n - 3, 4 * n - 4)]
        part(name, points, faces, white)
    n, points, faces = 6, [], []
    for j, y in enumerate(np.linspace(-0.72, -0.5, n)):
        wide = 0.075 * (1 - 0.35 * (1 - j / (n - 1)) ** 2)
        for t in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            points.append((wide * np.cos(t), y, 4.535 + 0.02 * np.sin(t)))
    for j in range(n - 1):
        faces += [
            (j * 8 + k, j * 8 + (k + 1) % 8, (j + 1) * 8 + (k + 1) % 8, (j + 1) * 8 + k) for k in range(8)
        ]
    for o in (0, (n - 1) * 8):
        q = [(o, o + 1, o + 6, o + 7), (o + 1, o + 2, o + 5, o + 6), (o + 2, o + 3, o + 4, o + 5)]
        faces += q if o == 0 else [f[::-1] for f in q]
    part("Doll.Tongue", points, faces, pink)


def eyes(c):
    """Eyeball as the front of a true sphere; iris and lights lie on it, so all turn about one centre."""
    n = 14
    t = np.radians(np.linspace(-38, 38, n))
    out = TURN
    for side, s in (("L", 1), ("R", -1)):
        u, w = np.meshgrid(np.tan(t / 2), np.tan(t / 2))
        d = np.stack([2 * u, -(1 - u**2 - w**2), 2 * w], -1).reshape(-1, 3) / (1 + u**2 + w**2).reshape(-1, 1)
        turn = np.array([[np.cos(out), -np.sin(out), 0], [np.sin(out), np.cos(out), 0], [0, 0, 1]])
        q = (c + BALL * d @ turn.T) * [s, 1, 1]
        faces = [
            (j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i)[::s]
            for j in range(n - 1)
            for i in range(n - 1)
        ]
        white = bpy.data.objects[f"Doll.Sclera.{side}"]
        mesh = bpy.data.meshes.new(white.name)
        mesh.from_pydata(q.tolist(), [], faces)
        for m in white.data.materials:
            mesh.materials.append(m)
        for f in mesh.polygons:
            f.use_smooth = True
        white.data = mesh
        white.matrix_world.identity()
        for name, gap in LAYERS.items():
            obj = bpy.data.objects[f"Doll.{name}.{side}"]
            obj.data = obj.data.copy()
            obj.data.transform(obj.matrix_world)
            obj.matrix_world.identity()
            q = coords(obj.data.vertices)
            q[:, 1] = ball(c, q[:, 0], q[:, 2])
            middle = c * [s, 1, 1]
            q = middle + (q - middle) * (1 + gap / BALL)
            obj.data.vertices.foreach_set("co", q.ravel())
    lip = bpy.data.objects["Doll.Lip"]
    q = coords(lip.data.vertices)
    q[:, 1] = surface(q[:, 0], q[:, 2]) - 0.006
    lip.data.vertices.foreach_set("co", q.ravel())


def centre(side="L"):
    """The eyeball is an exact sphere, so its centre can always be read back from its points."""
    q = coords(bpy.data.objects[f"Doll.Sclera.{side}"].data.vertices)
    return np.linalg.lstsq(np.c_[2 * q, np.ones(len(q))], (q**2).sum(1), rcond=None)[0][:3]


def blink(p, edge, only_upper=False):
    """Both lids to one smooth line near the lower lid. p: points at rest, edge: the opening at rest."""
    a = int(np.argmin(edge[:, 0]))
    ring = np.roll(edge, -a, 0)
    b = int(np.argmax(ring[:, 0]))
    one, two = ring[: b + 1], np.vstack([ring[b:], ring[:1]])[::-1]
    high, low = (one, two) if one[:, 2].mean() > two[:, 2].mean() else (two, one)
    left, right = ring[0, 0], ring[b, 0]
    fine = np.linspace(left, right, 40)
    top, bottom = (np.interp(fine, e[:, 0], e[:, 2]) for e in (high, low))
    line = np.polyfit(fine, bottom + 0.3 * (top - bottom), 2)
    if only_upper:  # a flat lid drops steeply at its inner end; the lash on it must stay one smooth stroke
        top = np.polyval(np.polyfit(fine, top, 2), fine)
    x, z = np.abs(p[:, 0]), p[:, 2]
    at = np.clip(x, left, right)
    top, bottom, meet = np.interp(at, fine, top), np.interp(at, fine, bottom), np.polyval(line, at)
    side = (1 - ease(left - x, 0.02, 0.14)) * (1 - ease(x - right, 0.0, 0.16))
    upper = np.ones(len(p), bool) if only_upper else z > (top + bottom) / 2
    down = (meet - 0.004 - top) * (1 - ease(z - top, 0.03, 0.3))
    rise = (meet + 0.004 - bottom) * (1 - ease(bottom - z, 0.03, 0.18))
    return np.where(upper, down, rise) * side


def jaw(p):
    high = 4.62 + 0.3 * ease(np.abs(p[:, 0]), 0.12, 0.5)  # stops at the lips, fades out over the cheeks
    return -0.08 * (1 - ease(p[:, 2], 4.42, high)) * np.clip((0.25 - p[:, 1]) / 0.7, 0, 1)


def key(obj, name, points):
    if not obj.data.shape_keys:
        obj.shape_key_add(name="Basis")
    old = obj.data.shape_keys.key_blocks.get(name)
    if old:
        obj.shape_key_remove(old)
    new = obj.shape_key_add(name=name, from_mix=False)
    new.data.foreach_set("co", points.ravel())
    new.value = 0


def keys():
    c = centre()
    head = bpy.data.objects["Doll.Head"]
    mesh = head.data
    ids = {k: list(v) for k, v in head["parts"].items()}
    eye = [ids[f"eye{i}"] for i in range(4)]
    p = coords(mesh.vertices)
    edge = p[eye[0]]

    q = p.copy()
    near = (p[:, 0] > 0.1) & (p[:, 1] < 0.1) & (p[:, 2] > 4.75) & (p[:, 2] < 5.7)
    step = np.where(near, blink(p, edge), 0)
    for ring in (*eye[1:], ids["back"]):  # the lid moves as one piece
        step[ring] = step[eye[0]]
    gap = {}
    for i in (*eye[0], *eye[1], *ids["back"]):
        gap[i] = ball(c, p[i : i + 1, 0], p[i : i + 1, 2])[0] - p[i, 1]
    q[:, 2] += step
    q[:, 1] += skin(c, q[:, 0], q[:, 2]) - skin(c, p[:, 0], p[:, 2])
    for i, g in gap.items():
        q[i, 1] = ball(c, q[i : i + 1, 0], q[i : i + 1, 2])[0] - g
    key(head, "eyeBlink", q)
    for name in ("Lash", "Crease"):
        for side in "LR":
            obj = bpy.data.objects[f"Doll.{name}.{side}"]
            a = coords(obj.data.vertices)
            b = a.copy()
            b[:, 2] += blink(a, edge, only_upper=True)
            b[:, 1] += skin(c, b[:, 0], b[:, 2]) - skin(c, a[:, 0], a[:, 2])
            b[:, 1] -= 0.022 * ease(a[:, 2] - b[:, 2], 0, 0.08)  # the closed lid bulges over the ball
            key(obj, "eyeBlink", b)

    q = p.copy()
    q[:, 2] += jaw(p)
    lips = ids["lips"]
    u = np.linspace(0, 1, 5)
    goal = np.zeros((9, 2))
    goal[:5] = np.stack([0.12 * u, 4.628 - 0.012 * u**2], 1)
    t = np.linspace(0, np.pi / 2, 5)
    goal[4:] = np.stack([0.12 * np.cos(t) ** 0.8, 4.616 - 0.146 * np.sin(t)], 1)
    extra = goal - q[lips][:, ::2]
    for start, much in zip(LIPS, (1, 0.96, 0.86, 0.68, 0.38, 0.1), strict=True):
        ring = np.arange(start, start + 9)
        q[ring[:, None], [0, 2]] += extra * much
        down = q[ring, 2] - p[ring, 2]
        q[ring, 1] += surface(q[ring, 0], q[ring, 2] - np.minimum(jaw(p[ring]), 0) * (down < 0)) - surface(
            p[ring, 0], p[ring, 2]
        )
    for i, much in enumerate((1, 0.4, 0, 0)):
        ring = ids[f"bag{i}"]
        q[np.array(ring)[:, None], [0, 2]] += extra * much
        if i == 0:
            q[ring, 1] = q[lips, 1] + 0.045
    key(head, "jawOpen", q)
    for name in ("Doll.Teeth.Lower", "Doll.Tongue"):
        obj = bpy.data.objects[name]
        a = coords(obj.data.vertices)
        b = a.copy()
        b[:, 2] += jaw(np.tile([0, -0.8, 4.5], (len(a), 1)))
        key(obj, "jawOpen", b)
    line = bpy.data.objects["Doll.Lip"]
    a = coords(line.data.vertices)
    b = a.copy()
    k = np.clip(a[:, 0] / 0.045, 0, 1)
    b[:, 0] = 0.12 * k
    b[:, 2] = 4.63 - 0.012 * k**2 + (a[:, 2] - np.interp(a[:, 0], p[lips[:5], 0], p[lips[:5], 2])) * 0.5
    b[:, 1] = surface(b[:, 0], b[:, 2]) - 0.006
    key(line, "jawOpen", b)


def save(out):
    dolls = {o for o in bpy.data.objects if o.name.startswith("Doll.")}
    bpy.data.libraries.write(out, dolls, fake_user=True, compress=True)


def main():
    todo, out = sys.argv[-2:]
    if todo == "keys":
        keys()
        return save(out)
    head = bpy.data.objects["Doll.Head"]
    if "parts" in head:
        raise SystemExit("这个头已经做过了，要从 0b8d12d 里的 doll.blend 开始")
    skull(head.data)
    eye = rings(head.data)
    c = ball_at(head.data, eye)
    shape(head.data, eye, c)
    ids = inside(head.data, eye, c)
    ids |= {f"eye{i}": r for i, r in enumerate(eye)} | {f"bag{i}": r for i, r in enumerate(ids.pop("bag"))}
    # Three points in the middle of the lips are gone, so everything after them moved up.
    fix = lambda i: i - 3 if i > 658 else i  # noqa: E731
    head["parts"] = {k: [fix(i) for i in v] if k.startswith("eye") else v for k, v in ids.items()}
    eyes(c)
    teeth()
    save(out)


if __name__ == "__main__":
    main()
