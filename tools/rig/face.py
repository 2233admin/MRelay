# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""眨眼和张嘴。怎么动用 `mrelay.character.expression`；眼皮圈和嘴唇圈从模型上看出来。

眼皮圈：从正面看，没被皮肤挡住的那一块眼睛的边。嘴唇圈：口腔材质和皮肤的交界。"""

import heapq

import home  # noqa: F401  (before mrelay)
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

# isort: split
from mrelay.character import expression

ROLE = "face_role"  # 每个点是什么，合并和省面以后还留着
BELOW = "face_below"  # 嘴边的点归哪片嘴唇：1 下唇，-1 上唇，0 离得远，看高低
ROLES = ("skin", "Lash", "LashLow", "Crease", "Eye", "TeethLower", "Brow", "Still")


def points(o):
    p = np.empty(len(o.data.vertices) * 3, "f")
    o.data.vertices.foreach_get("co", p)
    m = np.array(o.matrix_world)
    return p.reshape(-1, 3).astype(float) @ m[:3, :3].T + m[:3, 3]


def mark(o, role):
    layer = o.data.attributes.get(ROLE) or o.data.attributes.new(ROLE, "FLOAT", "POINT")
    layer.data.foreach_set("value", np.full(len(o.data.vertices), ROLES.index(role), "f"))


def lips_apart(body, wet, dry, p):
    """嘴边每个点归上唇还是下唇：从唇缝那一圈沿着布线往外走，先碰到哪片算哪片。

    不能看高低：嘴唇的内侧卷进去，上唇的内侧比唇缝还低。"""
    both = wet & dry
    sides, near = {}, {}
    for f in body.data.polygons:
        inside = f.vertices[0] in wet and all(v in wet for v in f.vertices)
        for a, b in f.edge_keys:
            sides.setdefault((a, b), set()).add(inside)
            near.setdefault(a, set()).add(b)
            near.setdefault(b, set()).add(a)
    seam = {}
    for (a, b), kinds in sides.items():
        if a in both and b in both and len(kinds) == 2:
            seam.setdefault(a, []).append(b)
            seam.setdefault(b, []).append(a)
    ends = min(seam, key=lambda v: p[v, 0]), max(seam, key=lambda v: p[v, 0])
    runs = []
    for step in seam[ends[0]][:2]:
        run, last = [step], ends[0]
        while run[-1] not in ends and len(run) <= len(seam):
            last, run = run[-1], [*run, next(v for v in seam[run[-1]] if v not in {last, run[-1]})]
        runs.append(run[:-1])

    def up(run):
        return np.mean([p[w, 2] - p[v, 2] for v in run for w in near[v] if w not in wet])

    label = np.zeros(len(p), "f")
    wide = p[ends[1], 0] - p[ends[0], 0]
    queue, done = (
        [(0.0, v, 1.0 if up(run) < max(map(up, runs)) else -1.0) for run in runs for v in run],
        set(ends),
    )
    heapq.heapify(queue)
    while queue:
        d, v, side = heapq.heappop(queue)
        if v in done:
            continue
        done.add(v)
        label[v] = side
        for w in near[v] - done:
            far = d + float(np.linalg.norm(p[w] - p[v]))
            if far < 0.6 * wide:
                heapq.heappush(queue, (far, w, side))
    layer = body.data.attributes.get(BELOW) or body.data.attributes.new(BELOW, "FLOAT", "POINT")
    layer.data.foreach_set("value", label)


def rings(body, eyes, mouth, head, neck_ring):
    """她左眼的眼皮圈、嘴唇圈、脖子一圈，和一份长度（半张脸宽）。"""
    p = points(body)
    skin = BVHTree.FromPolygons(p.tolist(), [f.vertices[:] for f in body.data.polygons])
    q = np.concatenate([points(o) for o in eyes])
    q = q[q[:, 0] > 0]
    balls = [BVHTree.FromPolygons(points(o).tolist(), [f.vertices[:] for f in o.data.polygons]) for o in eyes]
    low, high, front = q.min(0), q.max(0), p[:, 1].min() - 1
    top, bottom = [], []
    for x in np.linspace(low[0], high[0], 60):
        seen = []
        for z in np.linspace(low[2], high[2], 60):
            start = Vector((x, front, z))
            first = min((h[3] for b in balls if (h := b.ray_cast(start, Vector((0, 1, 0))))[0]), default=None)
            hit = skin.ray_cast(start, Vector((0, 1, 0)))
            if first is not None and (hit[0] is None or hit[3] > first):
                seen.append((x, front + first, z))
        if seen:
            bottom.append(seen[0])
            top.append(seen[-1])
    lid = np.array(bottom + top[::-1])
    inner = {n for n, m in enumerate(body.data.materials) if m and mouth in m.name}
    wet, dry = set(), set()
    for f in body.data.polygons:
        (wet if f.material_index in inner else dry).update(f.vertices)
    ids = list(wet & dry)
    lips_apart(body, wet, dry, p)
    lips = p[ids]
    turn = np.arctan2(lips[:, 2] - lips[:, 2].mean(), lips[:, 0])
    face = p[p[:, 2] > head[2] + 0.1 * np.ptp(p[:, 2])]
    return lid, lips[np.argsort(turn)], neck_ring, float(np.abs(face[:, 0]).max())


def add(o, marks):
    """在这一件上写 eyeBlink 左右两个和 jawOpen。没有哪个点动的就不写。"""
    lid, lips, neck, unit = marks
    layer = o.data.attributes.get(ROLE)
    role = np.zeros(len(o.data.vertices), "f")
    if layer:
        layer.data.foreach_get("value", role)
    role = np.rint(role).astype(int)
    p = points(o) / unit
    lid, lips, neck = lid / unit, lips / unit, neck / unit
    flip = np.array([-1, 1, 1])
    found = {}
    for name, turn in (("eyeBlinkL", 1), ("eyeBlinkR", flip)):
        q, out = p * turn, p * turn
        for n, kind in enumerate(ROLES):
            mine = (role == n) & (q[:, 0] > 0)
            if kind in {"Brow", "TeethLower", "Still"} or not mine.any():
                continue
            out[mine] = (
                shut(q[mine], lid) if kind == "Eye" else expression.blink(q[mine], lid, None, None, kind)
            )
        found[name] = out * turn
    below = np.zeros(len(p), "f")
    if o.data.attributes.get(BELOW):
        o.data.attributes[BELOW].data.foreach_get("value", below)
    drop = expression.DROP * 0.6  # a small mouth opens less
    out = p.copy()
    for n, kind in enumerate(ROLES):
        mine = role == n
        if kind == "skin" and mine.any():
            out[mine] = expression.jaw(p[mine], lips, neck, drop, below[mine])
        elif kind == "TeethLower":
            out[mine] -= np.array([0, 0, 0.8 * drop])
    found["jawOpen"] = out
    back = np.linalg.inv(np.array(o.matrix_world))
    made = []
    for name, q in found.items():
        if np.abs(q - p).max() < 1e-4:
            continue
        if o.data.shape_keys is None:
            o.shape_key_add(name="Basis", from_mix=False)
        key = o.shape_key_add(name=name, from_mix=False)
        key.value = 0  # Blender makes it 1, and she would come into the engine with her eyes shut
        world = q * unit
        key.data.foreach_set("co", (world @ back[:3, :3].T + back[:3, 3]).astype("f").ravel())
        made.append(name)
    return made


def shut(p, lid):
    """眼珠跟着眼皮收成一条缝，往里退一点，不会从闭上的眼皮里顶出来。"""
    x, _, _, meet, _, _ = expression.closed(lid)
    line = np.interp(np.clip(p[:, 0], x[0], x[-1]), x, meet)
    out = p.copy()
    out[:, 2] = line + 0.04 * (p[:, 2] - line)
    out[:, 1] += 0.04
    return out
