# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""绑好没有：每个关节弯一遍，量拉坏的、穿进身体的、左右不一样的。

python check.py 绑.blend [素体]      有一样不过就报错退出，说清哪件、哪个姿势、差多少"""

import json
import os
import sys

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

LONG = 1.6  # 一条边被拉到这么多倍，算拉坏
TORN = 0.02  # 一件里允许这么多边拉坏
DEEP = 0.02  # 一件里允许多出这么多点穿进身体
MOST = 4
INNER = {"upperarm_l", "lowerarm_l", "hand_l", "thigh_l", "calf_l", "foot_l", "neck_01", "spine_02"}
INNER = {"upperarm_l", "lowerarm_l", "hand_l", "thigh_l", "calf_l", "foot_l", "neck_01", "spine_02"}
BENDS = {  # 平常动作会到的角度，绕世界的 X、Y、Z
    "抬左手": {"upperarm_l": (0, -45, 0)},
    "手往前": {"upperarm_l": (-50, 0, 0), "upperarm_r": (-50, 0, 0)},
    "弯肘": {"lowerarm_l": (-70, 0, 0), "lowerarm_r": (-70, 0, 0)},
    "握拳": {f"{f}_0{i}_{s}": (0, 30 if s == "l" else -30, 0)
            for f in ("index", "middle", "ring", "pinky") for i in (1, 2, 3) for s in "lr"},
    "抬左腿": {"thigh_l": (-35, 0, 0)},
    "弯膝": {"calf_l": (45, 0, 0), "calf_r": (45, 0, 0)},
    "弯腰": {"spine_01": (10, 0, 0), "spine_02": (10, 0, 0)},
    "转头": {"head": (0, 0, 35)},
    "低头": {"head": (15, 0, 0)},
}  # fmt: skip


class Skin:
    """一件的点、边、权重，自己在 numpy 里弯，不等 Blender 一件件重算。"""

    def __init__(self, o, bones):
        m = np.array(o.matrix_world)
        p = np.empty(len(o.data.vertices) * 3, "f")
        o.data.vertices.foreach_get("co", p)
        self.name, self.p = o.name, p.reshape(-1, 3).astype(float) @ m[:3, :3].T + m[:3, 3]
        self.edges = np.array([e.vertices for e in o.data.edges])
        o.data.calc_loop_triangles()
        self.faces = [tuple(t.vertices) for t in o.data.loop_triangles]
        names = {g.index: bones[g.name] for g in o.vertex_groups if g.name in bones}
        self.w = np.zeros((len(self.p), len(bones)))
        for v in o.data.vertices:
            for g in v.groups:
                if g.group in names:
                    self.w[v.index, names[g.group]] = g.weight

    def at(self, moves):
        used = np.nonzero(self.w.any(0))[0]
        h = np.c_[self.p, np.ones(len(self.p))]
        return np.einsum("nb,bij,nj->ni", self.w[:, used], moves[used], h)[:, :3]


def moves(rig, turns):
    """每根骨头把点带到哪里：[骨头, 4, 4]。父骨头动，下面的跟着。"""
    out = {}
    for b in rig.data.bones:  # parents first
        before = out[b.parent.name] if b.parent else Matrix.Identity(4)
        if b.name in turns:
            head = Matrix.Translation(before @ b.head_local)
            spin = Euler([np.radians(v) for v in turns[b.name]]).to_matrix().to_4x4()
            before = head @ spin @ head.inverted() @ before
        out[b.name] = before
    return np.array([np.array(out[b.name]) for b in rig.data.bones])


def inside(points, tree, far):
    out = np.zeros(len(points), bool)
    for n, p in enumerate(points):
        spot, way, _, gap = tree.find_nearest(Vector(p), far)
        out[n] = spot is not None and gap > 0.06 * far and (Vector(p) - spot).dot(way) < 0
    return out


def main(path, name="素体"):
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(path), load_ui=False)
    rig = bpy.data.objects["骨架"]
    bones = {b.name: i for i, b in enumerate(rig.data.bones)}
    parts = [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render]
    skins = [Skin(o, bones) for o in parts]
    body = next(s for s in skins if s.name == name)
    wrong = []
    for s in skins:
        total, many = s.w.sum(1), (s.w > 0).sum(1)
        if np.abs(total - 1).max() > 0.01:
            wrong.append(f"{s.name}：{int((np.abs(total - 1) > 0.01).sum())} 个点的权重加起来不是 1")
        if many.max() > MOST:
            wrong.append(f"{s.name}：有的点跟着 {many.max()} 根骨头，最多 {MOST} 根")
    tree = BVHTree.FromPolygons(body.p.tolist(), body.faces)
    for b in rig.data.bones:
        spot, way, _, _ = tree.find_nearest(b.head_local)
        if b.name in INNER and (b.head_local - spot).dot(way) > 0:
            wrong.append(f"关节 {b.name} 露在身体外面")
        if b.name.endswith("_l") and b.name[:-2] + "_r" in bones:
            other = rig.data.bones[b.name[:-2] + "_r"].head_local * Vector((-1, 1, 1))
            if (other - b.head_local).length > 0.004 * body.p[:, 2].max():
                wrong.append(f"左右关节不对称：{b.name}")
    size = float(np.ptp(body.p[:, 2]))
    worn = [s for s in skins if s is not body and np.ptp(s.p, axis=0).max() > 0.02 * size]
    start = {s.name: inside(s.p, tree, 0.03 * size) for s in worn}
    tied = {b.name for b in rig.pose.bones if b.constraints}
    loose = [i for n, i in bones.items() if tied and n not in tied and n != "root"]
    table = {}
    for pose, turns in BENDS.items():
        move = moves(rig, {k: v for k, v in turns.items() if k in bones})
        now = BVHTree.FromPolygons(body.at(move).tolist(), body.faces)
        for s in skins:
            p = s.at(move)
            if np.allclose(p, s.p, atol=1e-5):
                continue
            a, b = s.edges.T
            old, new = np.linalg.norm(s.p[a] - s.p[b], axis=1), np.linalg.norm(p[a] - p[b], axis=1)
            torn = float((new > LONG * np.maximum(old, 1e-4 * size)).mean())
            sunk = float((inside(p, now, 0.03 * size) & ~start[s.name]).mean()) if s.name in start else 0.0
            table[f"{pose}/{s.name}"] = round(torn, 3), round(sunk, 3)
            if torn > TORN:
                worst = float((new / np.maximum(old, 1e-4 * size)).max())
                wrong.append(
                    f"{pose}：{s.name} 有 {torn:.0%} 的边被拉长，最多 {worst:.1f} 倍；跟错了骨头，或缺过渡"
                )
            if sunk > DEEP and not s.w[:, loose].any():  # what hangs is kept out by the colliders
                wrong.append(f"{pose}：{s.name} 有 {sunk:.0%} 的点新穿进身体")
    with open(os.path.splitext(os.path.abspath(path))[0] + "_检查.json", "w", encoding="utf8") as file:
        json.dump(table, file, ensure_ascii=False, indent=0)
    for line in wrong[:30]:
        print("@ " + line)
    print(f"@ {len(wrong)} 处不过" if wrong else f"@ 都过：{len(parts)} 件，{len(BENDS)} 个姿势")
    return bool(wrong)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
