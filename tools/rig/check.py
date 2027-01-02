# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""绑好没有：每个关节弯一遍，量拉坏的、穿进身体的、左右不一样的。

python check.py 绑.blend [素体]      有一样不过就报错退出，说清哪件、哪个姿势、差多少"""

import copy
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import home  # noqa: F401

# isort: split
from mrelay.asset import twist

LONG = 1.6  # 一条边被拉到这么多倍，算拉坏
TORN = 0.02  # 一件里允许这么多边拉坏
DEEP = 0.02  # 一件里允许多出这么多点穿进身体
MOST = 4
INNER = {"upperarm_l", "lowerarm_l", "hand_l", "thigh_l", "calf_l", "foot_l", "neck_01", "spine_02"}
POSES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../src/mrelay/asset/bind_pose.json")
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
    "翻手掌": {"hand_l": 80, "hand_r": -80},  # 一个数：绕骨头自己转多少度
    "扭上臂": {"upperarm_l": 60, "upperarm_r": -60},
    "脚尖朝外": {"thigh_l": 40, "thigh_r": -40},
    "蹲下": {"thigh_l": (-80, 0, 0), "thigh_r": (-80, 0, 0), "calf_l": (90, 0, 0), "calf_r": (90, 0, 0)},
    "肘弯到底": {"lowerarm_l": (-90, 0, 0), "lowerarm_r": (-90, 0, 0)},
}  # fmt: skip
LOST = 0.06  # 陷进去这么多，外面看不见也不行：是跟错了骨头，不是夹在关节窝里
STRONG = {"蹲下", "肘弯到底"}  # 弯到这么狠，布挤在关节窝里是对的，只看皮肤露没露出来
CREASE = 8  # 关节窝最里面允许露这么几个点，从外面看不到
PARTS = {"upperarm": "lowerarm", "lowerarm": "hand", "thigh": "calf", "calf": "foot"}
THIN = 0.75  # 扭的时候，一圈皮肤至少剩这么多截面
FOLD = 0.55  # 弯的时候：只靠权重，一个关节弯 90 度最好也只有 0.71


def outward(p, faces):
    """每个点的皮肤朝哪边。"""
    a, b, c = p[np.array(faces).T]
    flat, out = np.cross(b - a, c - a), np.zeros_like(p)
    for corner in np.array(faces).T:
        np.add.at(out, corner, flat)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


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
        self.out = outward(self.p, self.faces)
        names = {g.index: bones[g.name] for g in o.vertex_groups if g.name in bones}
        held = sorted({names[g.group] for v in o.data.vertices for g in v.groups if g.group in names})
        self.used = np.array(
            held, int
        )  # of hundreds of bones a part knows a few: the rest would fill the memory
        column = {k: i for i, k in enumerate(held)}
        self.w = np.zeros((len(self.p), len(held)))
        for v in o.data.vertices:
            for g in v.groups:
                if g.group in names:
                    self.w[v.index, column[names[g.group]]] = g.weight

    def posed(self, moves):
        """弯过以后的同一件。"""
        other = copy.copy(self)
        other.p = self.at(moves)
        other.out = outward(other.p, self.faces)
        return other

    def held(self, these):
        """每个点有多少权重在这几根骨头上。"""
        return self.w[:, np.isin(self.used, these)].sum(1)

    def at(self, moves):
        h = np.c_[self.p, np.ones(len(self.p))]
        return np.einsum("nb,bij,nj->ni", self.w, moves[self.used], h)[:, :3]


def moves(rig, turns):
    """每根骨头把点带到哪里：[骨头, 4, 4]。父骨头动，下面的跟着。"""
    out = {}
    for b in rig.data.bones:  # parents first
        before = out[b.parent.name] if b.parent else Matrix.Identity(4)
        if b.name in turns:
            head = Matrix.Translation(before @ b.head_local)
            turn = turns[b.name]
            if isinstance(turn, tuple):
                spin = Euler([np.radians(v) for v in turn]).to_matrix().to_4x4()
            else:
                way = before.to_3x3() @ (b.tail_local - b.head_local)
                spin = Matrix.Rotation(np.radians(turn), 4, way)
            before = head @ spin @ head.inverted() @ before
        out[b.name] = before
    for name, (part, lead, share, _) in twist.table(out).items():
        if name not in rig.data.bones:
            continue
        rest, above = rig.data.bones[lead].matrix_local, rig.data.bones[lead].parent
        own = rest.inverted() @ (out[above.name].inverted() if above else Matrix()) @ out[lead] @ rest
        b = rig.data.bones[name]
        spin = Matrix.Rotation(share * twist.about(own.to_3x3()), 4, b.tail_local - b.head_local)
        out[name] = out[part] @ Matrix.Translation(b.head_local) @ spin @ Matrix.Translation(-b.head_local)
    return np.array([np.array(out[b.name]) for b in rig.data.bones])


WAYS = [Vector(w).normalized() for w in ((1, 0.31, 0.17), (-0.23, 1, 0.41), (0.13, -0.37, 1))]


def under(p, tree):
    """从这个点往外射，穿过单数层皮就是在里面。三个方向里两个说了算。"""
    votes = 0
    for way in WAYS:
        at, through = p, 0
        while (hit := tree.ray_cast(at, way))[0] is not None and through < 64:
            at, through = hit[0] + way * 1e-5, through + 1
        votes += through % 2
    return votes >= 2


def inside(points, tree, far):
    """哪些点在皮下面，贴着皮的不算。离得最近的面在折角上时朝向靠不住，所以还要数穿过几层皮。"""
    out = np.zeros(len(points), bool)
    for n, p in enumerate(points):
        p = Vector(p)
        spot, way, _, gap = tree.find_nearest(p, far)
        out[n] = spot is not None and gap > 0.06 * far and (p - spot).dot(way) < 0 and under(p, tree)
    return out


def shows(body, s, size):
    """皮肤刚好盖在这件衣服外面的点：从皮肤往里走一点点就碰到衣服。返回是哪些点。"""
    tree = BVHTree.FromPolygons(s.p.tolist(), s.faces)
    low, high = s.p.min(0) - 0.01 * size, s.p.max(0) + 0.01 * size
    near = np.nonzero(((body.p > low) & (body.p < high)).all(1))[0]
    return [
        k for k in near if tree.ray_cast(Vector(body.p[k]), Vector(-body.out[k]), 0.006 * size)[0] is not None
    ]


def naked(body, s, skins, move, size):
    """弯过以后，真有几点皮肤从这件里露到外面：被别的衣服、被自己另一半胳膊挡住的不算。"""
    skin = body.posed(move)
    bare = shows(skin, s.posed(move), size)
    if not bare:
        return 0
    over = [BVHTree.FromPolygons(c.at(move).tolist(), c.faces) for c in skins if c.faces]
    out = 0
    for k in bare:
        way = Vector(skin.out[k])
        at = Vector(skin.p[k]) + way * 0.002 * size
        out += all(t.ray_cast(at, way, 0.1 * size)[0] is None for t in over)
    return out


def posture(rig):
    """初始姿势是不是标准的 A 姿或 T 姿：不是的话，引擎里成批套动作时每个角色都要单独修。"""
    with open(POSES, encoding="utf8") as file:
        poses = json.load(file)
    off = {}
    for name in ("A", "T"):
        off[name] = {}
        for bone in ("upperarm_l", "lowerarm_l", "hand_l"):
            b = rig.data.bones[bone]
            way = Vector(poses[name][bone])
            off[name][bone] = math.degrees((b.tail_local - b.head_local).angle(way))
    name = min(off, key=lambda n: max(off[n].values()))
    return [f"初始姿势不标准：{k} 离 {name} 姿差 {v:.0f} 度" for k, v in off[name].items() if v > 4]


def squeezed(s, move, rig, bones):
    """弯了、扭了以后，哪一段肢体瘪得最厉害：(剩多少截面, 哪一段, 离根多远)。"""
    now, worst = s.at(move), (1.0, "", 0.0)
    for part, end in PARTS.items():
        for side in "lr":
            if f"{part}_{side}" not in bones or f"{end}_{side}" not in bones:
                continue
            a, b = (np.array(rig.data.bones[f"{n}_{side}"].head_local) for n in (part, end))
            held = [i for n, i in bones.items() if n.endswith(f"_{side}") and n.startswith((part, end))]
            for at, ring in twist.rings(s.p, s.held(held), a, b):
                worst = min(worst, (twist.section(s.p[ring], now[ring], b - a), f"{part}_{side}", at))
    return worst


def driven(rig, size):
    """转控制器，游戏骨头要跟着走同样多：不能少，也不能把转动算两遍。"""
    ties = {b.name: c for b in rig.pose.bones for c in b.constraints if c.type == "COPY_TRANSFORMS"}
    if not ties:
        return []
    control = next(iter(ties.values())).target
    wrong = []
    for name, turn in (("torso", (0.4, 0, 0)), ("chest", (0, 0.3, 0)), ("head", (0.3, 0, 0))):
        handle = control.pose.bones.get(name)
        if handle is None:
            continue
        handle.rotation_mode = "XYZ"
        handle.rotation_euler = turn
        bpy.context.view_layer.update()
        worst, which = 0.0, None
        for bone, tie in ties.items():
            lead = control.pose.bones[tie.subtarget].parent
            carried = lead.matrix @ lead.bone.matrix_local.inverted() @ rig.data.bones[bone].head_local
            off = (carried - rig.pose.bones[bone].head).length
            if off > worst:
                worst, which = off, bone
        if worst > 0.005 * size:
            wrong.append(f"转控制器 {name}：{which} 走偏了 {worst * 100:.1f} 厘米")
        handle.rotation_euler = (0, 0, 0)
    bpy.context.view_layer.update()
    return wrong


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
    wrong += posture(rig) + driven(rig, size)
    worn = [s for s in skins if s is not body and np.ptp(s.p, axis=0).max() > 0.02 * size]
    hair = [
        i
        for n, i in bones.items()
        if n == "head" or any(b.name == "head" for b in rig.data.bones[n].parent_recursive)
    ]
    for s in worn:
        if s.held(hair).mean() < 0.5:  # hair grows out of the skin, that is no fault
            bare = shows(body, s, size)
            if len(bare) > 3:
                at = "、".join(f"{x:.2f}" for x in body.p[bare].mean(0))
                wrong.append(f"站着不动：皮肤从 {s.name} 里露出来 {len(bare)} 点，中心在 ({at})")
    start = {s.name: inside(s.p, tree, 0.03 * size) for s in worn}
    tied = {b.name for b in rig.pose.bones if b.constraints}
    loose = [i for n, i in bones.items() if tied and n not in tied and n != "root" and "_twist_" not in n]
    table = {}
    for pose, turns in BENDS.items():
        move = moves(rig, {k: v for k, v in turns.items() if k in bones})
        now = BVHTree.FromPolygons(body.at(move).tolist(), body.faces)
        left, part, at = squeezed(body, move, rig, bones)
        table[f"{pose}/截面"] = round(left, 2)
        if left < (FOLD if any(isinstance(v, tuple) for v in turns.values()) else THIN):
            wrong.append(f"{pose}：{part} 离根 {at:.0%} 的地方瘪到只剩 {left:.0%} 的截面")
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
            # cloth caught in the crease of a joint is right, as long as no skin comes out and it is not much
            if sunk > DEEP and (pose in STRONG or sunk < LOST):
                sunk = sunk if naked(body, s, skins, move, size) > (CREASE if pose in STRONG else 0) else 0.0
            if sunk > DEEP and not s.held(loose).any():  # what hangs is kept out by the colliders
                wrong.append(f"{pose}：{s.name} 有 {sunk:.0%} 的点新穿进身体")
    with open(os.path.splitext(os.path.abspath(path))[0] + "_检查.json", "w", encoding="utf8") as file:
        json.dump(table, file, ensure_ascii=False, indent=0)
    for line in wrong[:30]:
        print("@ " + line)
    print(f"@ {len(wrong)} 处不过" if wrong else f"@ 都过：{len(parts)} 件，{len(BENDS)} 个姿势")
    return bool(wrong)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
