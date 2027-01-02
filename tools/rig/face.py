# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""眨眼和张嘴。怎么动用 `mrelay.character.expression`；眼皮圈和嘴唇圈从模型上看出来。

眼皮圈：从正面看，没被皮肤挡住的那一块眼睛的边。嘴唇圈：口腔材质和皮肤的交界。"""

import home  # noqa: F401  (before mrelay)
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

# isort: split
from mrelay.character import expression
from mrelay.character.head import _sphere

ROLE = "face_role"  # 每个点是什么，合并和省面以后还留着
ROLES = ("skin", "Lash", "LashLow", "Crease", "Eye", "TeethLower", "Brow")


def points(o):
    p = np.empty(len(o.data.vertices) * 3, "f")
    o.data.vertices.foreach_get("co", p)
    m = np.array(o.matrix_world)
    return p.reshape(-1, 3).astype(float) @ m[:3, :3].T + m[:3, 3]


def mark(o, role):
    layer = o.data.attributes.get(ROLE) or o.data.attributes.new(ROLE, "FLOAT", "POINT")
    layer.data.foreach_set("value", np.full(len(o.data.vertices), ROLES.index(role), "f"))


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
    size = 0.6 * np.ptp(lid[:, 0])
    ball = _sphere(lid, size)
    flip = np.array([-1, 1, 1])
    found = {}
    for name, turn in (("eyeBlinkL", 1), ("eyeBlinkR", flip)):
        q, out = p * turn, p * turn
        for n, kind in enumerate(ROLES):
            mine = (role == n) & (q[:, 0] > 0)
            if kind in {"Brow", "TeethLower"} or not mine.any():
                continue
            out[mine] = (
                shut(q[mine], lid) if kind == "Eye" else expression.blink(q[mine], lid, ball, size, kind)
            )
        found[name] = out * turn
    drop = expression.DROP * 0.6  # a small mouth opens less
    out = p.copy()
    for n, kind in enumerate(ROLES):
        mine = role == n
        if kind == "skin" and mine.any():
            out[mine] = expression.jaw(p[mine], lips, neck, drop)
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
        world = q * unit
        key.data.foreach_set("co", (world @ back[:3, :3].T + back[:3, 3]).astype("f").ravel())
        made.append(name)
    return made


def shut(p, lid):
    """眼珠跟着眼皮收成一条缝，往里退一点，不会从闭上的眼皮里顶出来。"""
    x, top, low = expression._halves(lid)
    meet = low + 0.18 * (top - low)
    line = np.interp(np.clip(p[:, 0], x[0], x[-1]), x, meet)
    out = p.copy()
    out[:, 2] = line + 0.04 * (p[:, 2] - line)
    out[:, 1] += 0.04
    return out
