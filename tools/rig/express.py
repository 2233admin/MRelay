# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""把脸做到头，专门想把它弄坏：python express.py 成品.blend [图.png]

动画一开始就会这么用：眼睛闭死、只闭一只、嘴张到最大、又闭又张。每个表情量三样，有一样不过就退出码 1。
不看平常的样子，平常的样子看不出毛病。"""

import itertools
import os
import sys

import bpy
import home  # noqa: F401  (before mrelay)
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

# isort: split
import face

LOOKS = {
    "闭眼": {"eyeBlinkL": 1, "eyeBlinkR": 1},
    "单眼": {"eyeBlinkL": 1},
    "张大嘴": {"jawOpen": 1},
    "又闭又张": {"eyeBlinkL": 1, "eyeBlinkR": 1, "jawOpen": 1},
}
LONG = 4.0  # an edge pulled further than this shows as a smear
TORN = 0.02  # of the edges that move
OVER = 0.02  # of the faces that move may turn over, in the corners of the mouth
SEEN = 0.02  # of the eye still to be seen when it is shut
WAVE = 0.012  # of the width of the eye: how far the lashes of a shut eye may leave one smooth arc
FOLD = 0.01  # of the edges that move may be folded sharp


class Part:
    """一件的点和每个表情挪多少，全在 numpy 里加。"""

    def __init__(self, o):
        m = np.array(o.matrix_world)
        self.name = o.name
        self.p = face.points(o)
        self.keys = {}
        for k in o.data.shape_keys.key_blocks[1:]:
            q = np.empty(len(self.p) * 3, "f")
            k.data.foreach_get("co", q)
            self.keys[k.name] = q.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3] - self.p
        o.data.calc_loop_triangles()
        self.faces = np.array([t.vertices[:] for t in o.data.loop_triangles])
        self.edges = np.array([e.vertices[:] for e in o.data.edges])
        role = np.zeros(len(self.p), "f")
        layer = o.data.attributes.get(face.ROLE)
        if layer:
            layer.data.foreach_get("value", role)
        self.role = np.rint(role).astype(int)

    def at(self, look):
        return self.p + sum((v * self.keys[k] for k, v in look.items() if k in self.keys), 0 * self.p)


def normals(p, faces):
    a, b, c = p[faces.T]
    n = np.cross(b - a, c - a)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def eyes_seen(parts, look, side):
    """从正面看，这一边的眼睛还露着平时的几成。"""
    eye = face.ROLES.index("Eye")
    counts = []
    spots = np.concatenate([s.p[(s.role == eye) & (s.p[:, 0] * side > 0)] for s in parts])
    low, high = spots.min(0), spots.max(0)
    for now in ({}, look):
        points, faces, kind = [], [], []
        for s in parts:
            faces.append(s.faces + sum(len(q) for q in points))
            points.append(s.at(now))
            kind.append((s.role[s.faces] == eye).all(1))
        points, kind = np.concatenate(points), np.concatenate(kind)
        tree = BVHTree.FromPolygons(points.tolist(), np.concatenate(faces).tolist())
        front = points[:, 1].min() - 1
        hits = [
            tree.ray_cast(Vector((x, front, z)), Vector((0, 1, 0)))[2]
            for x in np.linspace(low[0], high[0], 50)
            for z in np.linspace(low[2], high[2], 50)
        ]
        counts.append(sum(h is not None and bool(kind[h]) for h in hits))
    return counts[1] / max(counts[0], 1)


def wave(parts, look, side):
    """闭上的睫毛离一条平滑弧线最多多远，按眼睛的宽算。"""
    lash = face.ROLES.index("Lash")
    q = np.concatenate([s.at(look)[(s.role == lash) & (s.p[:, 0] * side > 0)] for s in parts])
    wide = np.ptp(q[:, 0])
    cut = np.linspace(q[:, 0].min(), q[:, 0].max(), 15)[1:-1]
    spots = []
    for a, b in itertools.pairwise(cut):
        here = q[(q[:, 0] >= a) & (q[:, 0] < b)]
        if len(here) > 3:
            spots.append(((a + b) / 2, np.median(here[:, 2])))
    x, z = np.array(spots).T
    x = (x - x.mean()) / wide
    off = z - np.polyval(np.polyfit(x, z, 3), x)
    return float(np.sqrt((off**2).mean()) / wide)


def visible(parts, look):
    """从正面和左右 45 度，能看见的点。眼窝里面、嘴里面翻了折了都没关系，看不见。返回一个判断位置的函数。"""
    points = [s.at(look) for s in parts]
    base = np.cumsum([0, *map(len, points)])
    faces = np.concatenate([s.faces + n for s, n in zip(parts, base, strict=False)])
    tree = BVHTree.FromPolygons(np.concatenate(points).tolist(), faces.tolist())
    ways = [Vector((np.sin(a), -np.cos(a), 0)) for a in np.radians((-45, 0, 45))]

    def seen(spot):
        spot = Vector(spot)
        for way in ways:
            hit = tree.ray_cast(spot + way * 2, -way)
            if hit[0] is not None and hit[3] > 2 - 5e-4:
                return True
        return False

    return seen


def folds(s, q, moved):
    """动了以后才出现的硬褶：相邻两个面本来差不多平，现在折过 60 度。返回查了多少条边、折了的边在哪。"""
    sides = {}
    for n, f in enumerate(s.faces):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            sides.setdefault((min(f[a], f[b]), max(f[a], f[b])), []).append(n)
    here = moved & (s.role == 0)
    both = [(e, v) for e, v in sides.items() if len(v) == 2]
    pair = [(e, v) for e, v in both if here[list(e)].any() and not s.role[list(e)].any()]
    if not pair:
        return 1, np.empty((0, 3))
    edge, two = np.array([e for e, _ in pair]), np.array([v for _, v in pair])
    was, now = (np.einsum("ij,ij->i", *normals(k, s.faces)[two.T]) for k in (s.p, q))
    return len(pair), q[edge[(was > 0.87) & (now < 0.5)]].mean(1)


def faults(s, q, moved):
    """三种坏法：(说法, 一共多少, 坏了的在哪, 最多能有几成)。"""
    a, b = s.edges[moved[s.edges].any(1) & (s.role[s.edges] == 0).all(1)].T
    old = np.maximum(np.linalg.norm(s.p[a] - s.p[b], axis=1), 2e-4)
    long = np.linalg.norm(q[a] - q[b], axis=1) / old > LONG
    yield f"的边拉过 {LONG:g} 倍", len(a), (q[a] + q[b])[long] / 2, TORN
    f = s.faces[moved[s.faces].any(1) & (s.role[s.faces] == 0).all(1)]
    over = (normals(s.p, f) * normals(q, f)).sum(1) < -0.2
    yield "的面翻了过去", len(f), q[f[over]].mean(1), OVER
    many, spots = folds(s, q, moved)
    yield "的边折出硬褶", many, spots, FOLD


def judge(parts):
    wrong = []
    for name, look in LOOKS.items():
        seen = visible(parts, look)
        for s in parts:
            q = s.at(look)
            moved = np.linalg.norm(q - s.p, axis=1) > 1e-5
            if not moved.any():
                continue
            for words, many, spots, most in faults(s, q, moved):
                bad = np.array([spot for spot in spots if seen(spot)])
                share = len(bad) / max(many, 1)
                print(f"@ 量 {name} {s.name} {share:.2%} {words}（看不见的另有 {len(spots) - len(bad)}）")
                if share > most:
                    at = "、".join(f"{x:.2f}" for x in np.median(bad, axis=0))
                    wrong.append(f"{name}：{s.name} 有 {share:.1%} {words}，中心在 ({at})")
        for key, side, word in (("eyeBlinkL", 1, "左"), ("eyeBlinkR", -1, "右")):
            if look.get(key) != 1:
                continue
            if (left := eyes_seen(parts, look, side)) > SEEN:
                wrong.append(f"{name}：她的{word}眼闭上以后还露着 {left:.0%}，眼皮没合到一起")
            if (off := wave(parts, look, side)) > WAVE:
                wrong.append(f"{name}：她的{word}眼睫毛是波浪，离平滑的弧线差到眼宽的 {off:.1%}")
    return wrong


def shoot(objects, tall, image, size=420):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gate"))
    import sheet

    camera, _, _ = sheet.studio(size)
    rig = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    eye = face.ROLES.index("Eye")
    spots = []
    for o in objects:
        s = Part(o)
        spots.append(s.p[s.role == eye])
    at = Vector(np.concatenate(spots).mean(0)) - Vector((0, 0, 0.03 * tall))
    at.x = 0
    camera.data.ortho_scale = 0.3 * tall
    bpy.context.scene.display.shading.color_type = "TEXTURE"
    shots = []
    for o in bpy.context.scene.objects:  # the fringe would hide what this is about
        if o.type == "MESH" and "Hair" in o.name:
            o.hide_render = True
    for turn in (0, 50):
        for look in ({}, *LOOKS.values()):
            for o in objects:
                for k in o.data.shape_keys.key_blocks[1:]:
                    k.value = look.get(k.name, 0)
            a = np.radians(turn)
            way = Vector((np.sin(a), -np.cos(a), 0.05))
            camera.location = at + way * 4 * tall
            camera.rotation_euler = (-way).to_track_quat("-Z", "Y").to_euler()
            shots.append(sheet.photo(image + ".格.png", size))
    sheet.pasted(shots, 1 + len(LOOKS), image)
    print("@ 图（平常，" + "，".join(LOOKS) + f"）：{image}", rig.name)


def main(path, image=None):
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(path), load_ui=False)
    objects = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.data.shape_keys]
    have = {k.name for o in objects for k in o.data.shape_keys.key_blocks}
    lost = {k for look in LOOKS.values() for k in look} - have
    if lost:
        print("@ 没有这些表情：" + "、".join(sorted(lost)))
        return True
    parts = [Part(o) for o in objects]
    wrong = judge(parts)
    left = sorted({k.name for o in objects for k in o.data.shape_keys.key_blocks[1:] if abs(k.value) > 1e-3})
    if left:
        wrong.append("平常：这些表情存的时候没归零，一出场就带着：" + "、".join(left))
    for line in wrong:
        print("@ " + line)
    print(f"@ {len(wrong)} 处不过" if wrong else f"@ 都过：{len(LOOKS)} 个做到头的表情")
    if image:
        tall = max((o.matrix_world @ Vector(c)).z for o in objects for c in o.bound_box)
        shoot(objects, tall, os.path.abspath(image))
    return bool(wrong)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
