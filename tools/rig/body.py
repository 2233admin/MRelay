# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""把解剖不对的身体换成标准素体：python body.py 换身.json

标准素体自带骨头和权重。每根骨头挪到这个角色的关节上，长短、粗细分开缩，手按给定的朝向转；
露到衣服外面的收回去；最后和原来的头接成一张网。头和脸一个点都不动。"""

import json
import os
import re
import sys

import bpy  # brings bmesh and mathutils along

# isort: split
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import home  # noqa: F401
from stand import put

from mrelay.tailor.dress import outside

NEXT = {  # 每根骨头指向哪里，没写的跟着上一根走
    "Root_M": "Spine1_M", "Spine1_M": "Spine2_M", "Spine2_M": "Chest_M", "Chest_M": "Neck_M",
    "Neck_M": "Head_M",
    "Scapula_L": "Shoulder_L", "Shoulder_L": "Elbow_L", "Elbow_L": "Wrist_L", "Wrist_L": "MiddleFinger1_L",
    "Hip_L": "Knee_L", "Knee_L": "Ankle_L", "Ankle_L": "Toes_L", "Toes_L": "ToeEnd_L",
}  # fmt: skip
ROOM = 0.87  # the body fills this much of a tight cloth: packed full it gets dents, much less is a stick
TORSO = "Root", "Spine", "Chest", "breast", "Scapula"
GAME = {  # 标准素体的骨头叫什么，到了游戏骨架里叫什么
    "Root_M": "pelvis", "Spine1_M": "spine_01", "Spine2_M": "spine_02", "Chest_M": "spine_03",
    "Neck_M": "neck_01",
    "Head_M": "head", "Scapula_L": "clavicle_l", "Shoulder_L": "upperarm_l", "Elbow_L": "lowerarm_l",
    "Wrist_L": "hand_l", "Hip_L": "thigh_l", "Knee_L": "calf_l", "Ankle_L": "foot_l", "Toes_L": "ball_l",
    "ToeEnd_L": "toe_l",
}  # fmt: skip
POSES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../src/mrelay/asset/bind_pose.json")
FLIP = np.array([-1.0, 1, 1])


def unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def frame(along, side):
    """一组互相垂直的方向：沿着骨头、朝一侧、朝上。"""
    a = unit(along)
    s = unit(np.asarray(side, float) - a * np.dot(side, a))
    return np.stack([a, s, np.cross(a, s)], 1)


def bones_of(rig):
    m = np.array(rig.matrix_world)
    return {b.name: np.array(b.head_local) @ m[:3, :3].T + m[:3, 3] for b in rig.data.bones}


def weights(o, names):
    w = np.zeros((len(o.data.vertices), len(names)))
    of = {g.index: names.index(g.name) for g in o.vertex_groups if g.name in names}
    for v in o.data.vertices:
        for g in v.groups:
            if g.group in of:
                w[v.index, of[g.group]] = g.weight
    return w / np.maximum(w.sum(1, keepdims=True), 1e-9)


def moved(p, w, names, parents, src, plan):
    """带缩放的蒙皮。`plan`：target 关节去哪里，thick 每根骨头粗细乘多少，hand 手的朝向。"""
    to, thick = {k: np.array(v, float) for k, v in plan["target"].items()}, plan["thick"]
    done = {}

    def turn(name):
        if name in done:
            return done[name]
        if name not in NEXT or name not in to:
            up = parents.get(name)
            if up is None:
                done[name] = np.zeros(3), np.zeros(3), np.eye(3)
                first = next(n for n in ("Root_M",) if n in to)
                done[name] = turn(first)
                return done[name]
            a, b, m = turn(up)
            at = b + m @ (src[name] - a)
            wide = thick.get(re.sub(r"M?\d?_[LRM]$", "", name))
            if wide is not None:  # a finger: it keeps how it lies in the hand, and gets its own size
                left, _, right = np.linalg.svd(m)
                r = left @ right
                tip = next((n for n in names if parents.get(n) == name), None)
                way = unit(src[tip] - src[name]) if tip else unit(src[name] - src[up])
                m = r @ (wide[1] * np.eye(3) + (wide[0] - wide[1]) * np.outer(way, way))
                if name.startswith("Thumb") and name.endswith("1_L"):
                    m = spin(m, r, plan.get("thumb", 0))
            done[name] = src[name], at, m
            return done[name]
        a, a2, b, b2 = src[name], src[NEXT[name]], to[name], to[NEXT[name]]
        side = np.array([0, -1.0, 0]) if abs(unit(a2 - a)[1]) < 0.9 else np.array([1.0, 0, 0])
        before = frame(a2 - a, side)
        if name == "Wrist_L":
            before = frame(a2 - a, src["IndexFinger1_L"] - src["PinkyFinger1_L"])
            after = frame(b2 - b, plan["hand"])
        else:
            after = frame(b2 - b, side)
        wide = np.broadcast_to(np.asarray(thick[name.split("_")[0]], float), 2)
        long = np.linalg.norm(b2 - b) / np.linalg.norm(a2 - a)
        done[name] = a, b, after @ np.diag([long, *wide]) @ before.T
        return done[name]

    def twist(q):
        """前臂从肘到腕一点点转过去，不把转动全挤在手腕上。"""
        a, b = to["Elbow_L"], to["Wrist_L"]
        axis = unit(b - a)
        hand = turn("Wrist_L")[2]
        now = turn("Elbow_L")[2]
        side = unit(src["IndexFinger1_L"] - src["PinkyFinger1_L"])
        x, y = (unit(v - axis * (v @ axis)) for v in (now @ side, hand @ side))
        angle = np.arctan2(np.cross(x, y) @ axis, x @ y)
        t = ((q - a) @ axis / np.linalg.norm(b - a)).clip(0, 1) * angle
        v = q - a
        return a + (
            v * np.cos(t)[:, None]
            + np.cross(axis, v) * np.sin(t)[:, None]
            + np.outer(v @ axis, axis) * (1 - np.cos(t))[:, None]
        )

    def spin(m, r, angle):
        """大拇指再张开一点：绕手背的方向转。"""
        axis = unit(np.cross(to["MiddleFinger1_L"] - to["Wrist_L"], plan["hand"]))
        c, s, k = np.cos(np.radians(angle)), np.sin(np.radians(angle)), axis
        skew = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return (c * np.eye(3) + s * skew + (1 - c) * np.outer(k, k)) @ m

    out = np.zeros_like(p)
    for i, name in enumerate(names):
        if not w[:, i].any():
            continue
        other = name.endswith("_R")
        a, b, m = turn(name[:-1] + "L" if other else name)
        q = p * FLIP if other else p
        q = b + (q - a) @ m.T
        if name.startswith("Elbow"):
            q = twist(q)
        out += w[:, i : i + 1] * (q * FLIP if other else q)
    return out, {n: turn(n)[1] for n in names if not n.endswith("_R")}


def round_of(tree, at, way, far):
    """从骨头往四周看，皮肤或衣服有多远（中位数）；一半以上看不见就是 None。"""
    x = np.cross(way, [0, 1, 0] if abs(way[1]) < 0.9 else [1, 0, 0])
    x = unit(x)
    y = np.cross(way, x)
    seen = []
    for a in np.linspace(0, 2 * np.pi, 24, endpoint=False):
        hit = tree.ray_cast(Vector(at), Vector(x * np.cos(a) + y * np.sin(a)), far)
        seen.append(hit[3] if hit[0] is not None else np.nan)
    return None if np.isnan(seen).mean() > 0.5 else float(np.nanmedian(seen))


def tree_of(points, faces):
    return BVHTree.FromPolygons(np.asarray(points).tolist(), [list(f) for f in faces])


def fill(make, thick, inside, cloth, rounds=5):
    """把身体撑到衣服该有的样子：量空隙，调粗细，再量，到误差小于 5% 为止。

    只照真人的比例做，放进大头和蓬起来的衣服里会太瘦。结构听解剖的，粗细听衣服的。`make` 按粗细摆一次身体。
    """
    thick = {k: np.broadcast_to(np.asarray(v, float), 2).copy() for k, v in thick.items()}
    walls = []
    for worn in inside:
        for o in cloth:
            if any(k in o.name for k in worn["parts"]):
                spots = [o.matrix_world @ v.co for v in o.data.vertices]
                walls.append((worn, tree_of(spots, [f.vertices for f in o.data.polygons])))
    worst = {}
    done = 0
    while done < rounds:
        done += 1
        q, at, faces = make(thick)
        body = tree_of(q, faces)
        worst = {}
        for bone in {b for worn in inside for b in worn["bones"]}:
            name = next((n for n in NEXT if n.startswith(bone) and NEXT[n] in at), None)
            if name is None:
                continue
            a, b = at[name], at[NEXT[name]]
            gaps = []
            for t in (0.15, 0.4, 0.65, 0.9):
                spot, far = a + (b - a) * t, 2.5 * np.linalg.norm(b - a) + 0.05
                mine = round_of(body, spot, unit(b - a), far)
                near = [
                    (w, worn.get("slack", 0.0015))
                    for worn, tree in walls
                    if bone in worn["bones"] and (w := round_of(tree, spot, unit(b - a), far))
                ]
                if mine and near:
                    wall, ease = min(near)
                    gaps.append((wall - ease) * ROOM / mine)
            if gaps:
                worst[bone] = float(np.median(gaps))
        if not worst or max(abs(v - 1) for v in worst.values()) < 0.05:
            break
        for bone, much in worst.items():  # a little less than asked, so that it settles instead of swinging
            thick[bone] *= np.clip(much, 0.7, 1.5) ** 0.85
    print("@ 撑满衣服：", done, "轮，还差", {k: f"{v - 1:+.0%}" for k, v in worst.items()}, flush=True)
    return thick


def over(body, parts, off):
    """松的布搭在皮肤上：皮肤顶到的地方，让布往外让，不去压细身体。"""
    for o in bpy.context.scene.objects:
        if o.type != "MESH" or not any(k in o.name for k in parts):
            continue
        o.data.calc_loop_triangles()
        m = np.array(o.matrix_world)
        was = np.array([v.co for v in o.data.vertices]) @ m[:3, :3].T + m[:3, 3]
        now = outside(was, np.array([t.vertices for t in o.data.loop_triangles]), body, off)
        far = np.linalg.norm(now - was, axis=1)
        if far.max() > 1e-5:
            put(o, now)
            print(f"@ {o.name}：皮肤顶开了 {(far > 1e-5).mean():.0%} 的布，最多 {far.max() * 1000:.1f} 毫米")


def middles(p, w, names, at):
    """每个点对着骨头上的哪一处。"""
    main = w.argmax(1)
    middle = np.zeros_like(p)
    for i in np.unique(main):
        name = "Chest_M" if names[i].startswith("breast") else names[i]
        other = name.endswith("_R")
        left = name[:-1] + "L" if other else name
        a, b = at[left], at.get(NEXT.get(left, ""), at[left] + [0, 0, 1e-3])
        if other:
            a, b = a * FLIP, b * FLIP
        mine = main == i
        t = ((p[mine] - a) @ (b - a) / max(((b - a) ** 2).sum(), 1e-12)).clip(0, 1)
        middle[mine] = a + t[:, None] * (b - a)
    return middle


def tapered(p, edges, w, names, at, much):
    """一根骨头只有一头要粗：`much` 是 {骨头: 尾端的倍数}，从三成处慢慢变过去，和邻居抹匀。"""
    if not much:
        return p
    middle = middles(p, w, names, at)
    grow = np.ones(len(p))
    main = w.argmax(1)
    for i, name in enumerate(names):
        k = name.split("_")[0]
        if k not in much or name[:-1] + "L" not in at:
            continue
        a, b = (
            at[x] * (FLIP if name.endswith("_R") else 1) for x in (name[:-1] + "L", NEXT[name[:-1] + "L"])
        )
        mine = main == i
        t = (((p[mine] - a) @ (b - a) / ((b - a) ** 2).sum() - 0.3) / 0.5).clip(0, 1)
        grow[mine] = 1 + (much[k] - 1) * t * t * (3 - 2 * t)
    count = np.maximum(np.bincount(edges.ravel(), minlength=len(p)), 1)
    for _ in range(12):
        sums = np.zeros(len(p))
        np.add.at(sums, edges[:, 0], grow[edges[:, 1]])
        np.add.at(sums, edges[:, 1], grow[edges[:, 0]])
        grow = sums / count
    return middle + (p - middle) * grow[:, None]


def within(p, edges, w, names, at, cloth, slack, only):
    """从骨头往外看，比衣服还远的点要收到几成才在衣服里面。没露出来的是 1。"""
    points, faces = [], []
    for o in cloth:
        n = len(points)
        points += [o.matrix_world @ v.co for v in o.data.vertices]
        faces += [[n + i for i in f.vertices] for f in o.data.polygons]
    tree = BVHTree.FromPolygons(points, faces)
    scale = np.ones(len(p))
    middle = middles(p, w, names, at)
    hold = ["Chest_M" if n.startswith("breast") else n for n in names]
    asked = np.array([any(k in n for k in only) for n in hold])[w.argmax(1)]
    for k in np.nonzero(asked)[0]:
        way = p[k] - middle[k]
        far = np.linalg.norm(way)
        if far < 1e-6:
            continue
        hit = tree.ray_cast(Vector(middle[k]), Vector(way / far), far + slack)
        if hit[0] is not None:
            scale[k] = max((hit[3] - slack) / far, 0.35)
    for _ in range(5):  # without a step where the cloth begins; a few rings, or one point starves the limb
        low = scale.copy()
        np.minimum.at(low, edges[:, 0], scale[edges[:, 1]] + 0.1)
        np.minimum.at(low, edges[:, 1], scale[edges[:, 0]] + 0.1)
        scale = low
    count = np.maximum(np.bincount(edges.ravel(), minlength=len(p)), 1)
    asked = scale
    for _ in range(3):  # and without a crease: only ever further in
        sums = np.zeros(len(p))
        np.add.at(sums, edges[:, 0], scale[edges[:, 1]])
        np.add.at(sums, edges[:, 1], scale[edges[:, 0]])
        scale = np.minimum(asked, sums / count)
    return scale


def welded(p, w, faces):
    """导出时拆开的同一个点焊回一个。"""
    _, first, back = np.unique(np.round(p, 5), axis=0, return_index=True, return_inverse=True)
    back = back.ravel()
    faces = [[int(back[i]) for i in f] for f in faces]
    faces = list({tuple(sorted(f)): f for f in faces if len(set(f)) == len(f)}.values())
    return p[first], w[first], faces


def skin(p, at, colour, blush, torso, under):
    """肤色，指尖和指节微红，躯干是打底衣的颜色。"""
    c = np.tile(np.array(colour, float), (len(p), 1))
    c = c * (1 - torso[:, None]) + np.array(under) * torso[:, None]
    for name, spot in at.items():
        if re.match(r"(Index|Middle|Ring|Pinky|Thumb)Finger[13]_L", name):
            for place in (spot, spot * FLIP):
                near = np.exp(-((np.linalg.norm(p - place, axis=1) / 0.006) ** 2))[:, None] * 0.55
                c = c * (1 - near) + np.array(blush) * near
    return c


def drum(q, trunk, where):
    """`where` 那一片照四周躯干的弧面重新铺：衣服下面的打底身体，胸前是一整片平顺的面，没有褶。"""
    t = np.nonzero(trunk)[0]
    size = np.ptp(q[t, 2])
    z = q[t, 2]
    near = np.exp(-(((z[:, None] - z[None]) / (0.08 * size)) ** 2))
    middle = near @ q[t, 1] / near.sum(1)
    d = np.stack([q[t, 0], q[t, 1] - middle], 1)
    far = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
    turn = np.arctan2(d[:, 0], -d[:, 1])
    gap = np.abs((turn[:, None] - turn[None] + np.pi) % (2 * np.pi) - np.pi)
    close = np.exp(-(((z[:, None] - z[None]) / (0.13 * size)) ** 2) - (gap / 0.45) ** 2)
    close = close * (1.05 - where[t])[None]
    smooth = close @ far / close.sum(1)
    much = where[t]
    out = q.copy()
    out[t, :2] += d / far[:, None] * ((smooth - far) * much)[:, None]
    return out


def calm(q, w, names, edges, soft=0):
    """胸前收平；手臂和躯干一起拉的地方抹匀，不留腋下的蹼；`soft` 是把肌肉、膝盖这些起伏放浅多少轮。

    放浅时一轮往里收、一轮往外放，体积不变：结构都在，只是浅。手和脚不动。
    """
    count = np.maximum(np.bincount(edges.ravel(), minlength=len(q)), 1)[:, None]

    def spread(x):
        out = np.zeros_like(x)
        np.add.at(out, edges[:, 0], x[edges[:, 1]])
        np.add.at(out, edges[:, 1], x[edges[:, 0]])
        return out / count

    def of(*words):
        return w[:, [i for i, k in enumerate(names) if any(t in k for t in words)]].sum(1)[:, None]

    bust = of("breast")
    for _ in range(14):  # the flat part has no edge of its own
        bust = np.maximum(bust, 0.97 * spread(bust))
    trunk = of(*TORSO)
    for turns, much in ((60, bust.clip(0, 1)), (8, 4 * trunk * (1 - trunk))):
        for _ in range(turns):
            q = q + (spread(q) - q) * much * 0.6
    q = drum(q, (trunk * (1 - of("Shoulder"))).ravel() > 0.5, bust.ravel().clip(0, 1))
    fine = 1 - (of("Finger", "Wrist", "Ankle", "Toes") + 0.7 * of("Knee")).clip(0, 1)
    for _ in range(soft):
        for much in (0.5, -0.53):
            q = q + (spread(q) - q) * much * fine
    return q


def game(name):
    """这根骨头归游戏骨架里的哪一根；半截的、胸前的归它上面那根。"""
    left = re.sub("_R$", "_L", name)
    finger = re.match(r"(Thumb|Index|Middle|Ring|Pinky)Finger([123])_L", left)
    if finger:
        out = f"{finger[1].lower()}_0{finger[2]}_l"
    elif left.startswith("breast"):
        out = "spine_03"
    else:
        out = GAME.get(re.sub(r"Part\d", "", left), "pelvis")
    return out[:-2] + "_r" if name.endswith("_R") and out.endswith("_l") else out


def standing(target, pose):
    """手臂摆成标准姿势以后，各关节在哪里。骨头长短不变。"""
    out = {k: np.array(v, float) for k, v in target.items()}
    for a, b, bone in (
        ("Shoulder_L", "Elbow_L", "upperarm_l"),
        ("Elbow_L", "Wrist_L", "lowerarm_l"),
        ("Wrist_L", "MiddleFinger1_L", "hand_l"),
    ):
        long = np.linalg.norm(np.array(target[b]) - target[a])
        out[b] = out[a] + unit(pose[bone]) * long
    return out


def sites(at, q, w, names, toe):
    """{游戏骨架的关节: 位置}，指尖从皮肤上量。"""
    out = {"toe_l": toe}
    for name, spot in at.items():
        if name in GAME or "Finger" in name:
            out[GAME.get(name) or game(name)] = spot
    for f in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
        a, b = at[f"{f}Finger2_L"], at[f"{f}Finger3_L"]
        mine = q[w[:, names.index(f"{f}Finger3_L")] > 0.5]
        out[f"{f.lower()}_tip_l"] = b + unit(b - a) * float(((mine - b) @ unit(b - a)).max())
    return out


def posed(part, plan, cloth):
    """一具标准素体，摆到这个角色的关节上：衣服现在的姿势一份，标准姿势一份。"""
    with bpy.data.libraries.load(os.path.abspath(part["base"]), link=False) as (have, want):
        want.objects = [n for n in have.objects if n == part["body"]]
    base = want.objects[0]
    bpy.context.scene.collection.objects.link(base)
    rig = base.find_armature()
    if rig.name not in bpy.context.scene.collection.objects:
        bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.update()  # a loaded object has no place of its own before
    plan = {**plan, "thick": {**plan["thick"], **part.get("thick", {})}}
    src = bones_of(rig)
    src["ToeEnd_L"] = src["Toes_L"] + np.array(part["toe"], float)
    names = [b.name for b in rig.data.bones]
    parents = {b.name: b.parent.name if b.parent else None for b in rig.data.bones}
    m = np.array(base.matrix_world)
    p = np.array([v.co for v in base.data.vertices]) @ m[:3, :3].T + m[:3, 3]
    p, w, faces = welded(p, weights(base, names), [list(f.vertices) for f in base.data.polygons])
    edges = np.unique(np.sort([(f[i - 1], f[i]) for f in faces for i in range(len(f))], 1), axis=0)
    with open(POSES, encoding="utf8") as file:
        pose = json.load(file)[plan.get("pose", "A")]

    def make(thick):
        q, at = moved(p, w, names, parents, src, {**plan, "thick": thick})
        q = tapered(q, edges, w, names, at, plan.get("taper"))
        return calm(q, w, names, edges, plan.get("soft", 0)), at, faces

    thick = fill(make, plan["thick"], plan["fill"], cloth)
    for bone, others in plan.get(
        "like", {}
    ).items():  # nothing tight is worn there: as full as its neighbours
        grown = [thick[k][0] / np.broadcast_to(plan["thick"][k], 2)[0] for k in others]
        thick[bone] = np.broadcast_to(plan["thick"][bone], 2) * np.mean(grown)
    plan = {**plan, "thick": thick}
    q, at, _ = make(thick)
    drawn = np.ones(len(q))
    for worn in plan["inside"]:
        tight = [o for o in cloth if any(k in o.name for k in worn["parts"])]
        mine = within(q, edges, w, names, at, tight, worn.get("slack", 0.0015), worn["bones"])
        middle = middles(q, w, names, at)
        q = middle + (q - middle) * mine[:, None]
        drawn *= mine
    print(f"@ {part['body']}：{len(q)} 点，露出衣服收回去 {int((drawn < 0.999).sum())} 点", flush=True)
    still = {**plan, "target": standing(plan["target"], pose)}
    axis, side = unit(pose["hand_l"]), np.array(pose["手的大拇指那边"])
    still["hand"] = unit(side - axis * (side @ axis))
    still["thumb"] = plan.get("thumb_still", plan.get("thumb", 0))
    z, at_still = moved(p, w, names, parents, src, still)
    z = tapered(z, edges, w, names, at_still, plan.get("taper"))
    z = calm(z, w, names, edges, plan.get("soft", 0))
    middle = middles(z, w, names, at_still)  # as far in as in the pose it was drawn in
    z = middle + (z - middle) * drawn[:, None]
    owners = [game(n) for n in names]
    bones = list(dict.fromkeys(owners))
    share = np.zeros((len(q), len(bones)))
    for i, n in enumerate(owners):
        share[:, bones.index(n)] += w[:, i]
    torso = w[:, [i for i, n in enumerate(names) if any(k in n for k in TORSO)]].sum(1)
    for o in {base, rig, *rig.children}:
        bpy.data.objects.remove(o)
    toe = plan["target"]["ToeEnd_L"]
    return {
        "q": q, "off": z - q, "faces": faces, "at": at, "torso": (torso > 0.5) * 1.0, "bones": bones,
        "share": share, "sites": sites(at, q, w, names, toe), "still": sites(at_still, z, w, names, toe),
    }  # fmt: skip


def cut(bm, z, keep_above):
    """在这个高度切平，只留一边。"""
    geom = [*bm.verts, *bm.edges, *bm.faces]
    bmesh.ops.bisect_plane(
        bm,
        geom=geom,
        plane_co=(0, 0, z),
        plane_no=(0, 0, 1),
        clear_outer=not keep_above,
        clear_inner=keep_above,
    )


def rings(bm, z):
    """开着口的圈，按左右分开。"""
    edges = [e for e in bm.edges if e.is_boundary and all(abs(v.co.z - z) < 1e-5 for v in e.verts)]
    out = {}
    for e in edges:
        x = (e.verts[0].co.x + e.verts[1].co.x) / 2
        out.setdefault(0 if z > 0.5 else (1 if x > 0 else -1), []).append(e)
    return out


def main(path):
    with open(path, encoding="utf8") as file:
        plan = json.load(file)
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(plan["model"]), load_ui=False)
    old = bpy.data.objects[plan["body"]]
    shown = [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render]
    cloth = [o for o in shown if o != old]
    graph = bpy.context.evaluated_depsgraph_get()
    head = bpy.data.meshes.new_from_object(
        old.evaluated_get(graph), preserve_all_data_layers=True, depsgraph=graph
    )
    head.transform(old.matrix_world)
    assert head.color_attributes["Apricot"].domain == "POINT"
    old.modifiers.clear()
    old.data = head  # the names of the groups live on the mesh
    old.matrix_world.identity()
    old.vertex_groups.clear()
    whole = bmesh.new()
    whole.from_mesh(head)
    paint = whole.verts.layers.float_color["Apricot"]
    neck = plan["neck"]
    ring = [v for v in whole.verts if abs(v.co.z - neck[0]) < 0.006]
    colour = np.median([v[paint] for v in ring], 0)
    cut(whole, neck[0], True)
    joins = [(neck[1], neck[0])]
    off = whole.verts.layers.float_vector.new("站直")
    deform = whole.verts.layers.deform.verify()
    paint = whole.verts.layers.float_color["Apricot"]  # a layer added later moves the ones before it
    off = whole.verts.layers.float_vector["站直"]
    groups = {n: old.vertex_groups.new(name=n).index for n in ("neck_01", "head")}
    for v in whole.verts:
        v[deform].clear()
        v[deform][groups["head"]] = 1.0
    sites_now, sites_still = {}, {}
    for part in plan["parts"]:
        got = posed(part, plan, cloth)
        low, high = part["from"], part["to"]
        if high is None or high > 0.5:
            sites_now, sites_still = got["sites"], got["still"]
        tint = skin(got["q"], got["at"], colour, [*plan["blush"], 1.0], got["torso"], [*plan["under"], 1.0])
        bm = bmesh.new()
        bm.verts.layers.float_color.new("Apricot")
        bm.verts.layers.float_vector.new("站直")
        share = bm.verts.layers.deform.verify()
        layer, move = bm.verts.layers.float_color["Apricot"], bm.verts.layers.float_vector["站直"]
        for n in got["bones"]:
            if n not in groups:
                groups[n] = old.vertex_groups.new(name=n).index
        number = [groups[n] for n in got["bones"]]
        fresh = [bm.verts.new(x) for x in got["q"]]
        for v, c, d, row in zip(fresh, tint, got["off"], got["share"], strict=True):
            v[layer], v[move] = c, d
            for k in np.nonzero(row > 1e-4)[0]:
                v[share][number[k]] = float(row[k])
        for f in got["faces"]:
            bm.faces.new([fresh[i] for i in f])
        bmesh.ops.join_triangles(
            bm, faces=bm.faces[:], angle_face_threshold=0.9, angle_shape_threshold=0.9, topology_influence=1.0
        )
        if high is not None:
            cut(bm, high, False)
        if low is not None:
            cut(bm, low, True)
            joins.append((part["below"], low))
        twin = {}
        for v in bm.verts:
            twin[v] = new = whole.verts.new(v.co)
            new[paint], new[off] = v[layer], v[move]
            for k, x in v[share].items():
                new[deform][k] = x
        for f in bm.faces:
            face = whole.faces.new([twin[v] for v in f.verts])
            face.smooth, face.material_index = True, plan.get("material", 3)
        bm.free()
    for low, high in joins:
        lower, upper = rings(whole, low), rings(whole, high)
        for side in upper:
            made = bmesh.ops.bridge_loops(whole, edges=lower[side] + upper[side])
            for f in made["faces"]:
                f.smooth, f.material_index = True, plan.get("material", 3)
            print(f"@ 接口 {high}：{len(lower[side])} 对 {len(upper[side])}")
        near = low - 0.006, high + 0.006
        seam = [v for v in whole.verts if near[0] < v.co.z < near[1] and abs(v.co.x) < 0.1]
        every = {"use_axis_x": True, "use_axis_y": True, "use_axis_z": True}
        for _ in range(4):
            bmesh.ops.smooth_vert(whole, verts=seam, factor=0.5, **every)
    bmesh.ops.recalc_face_normals(whole, faces=whole.faces[:])
    open_edges = sum(e.is_boundary for e in whole.edges)
    kinds = [len(f.verts) for f in whole.faces]
    whole.to_mesh(head)
    whole.free()
    flat = {
        name: {k: np.round(np.asarray(v, float), 6).tolist() for k, v in which.items()}
        for name, which in (("现在", sites_now), ("标准", sites_still))
    }
    old["关节"] = json.dumps(flat, ensure_ascii=False)
    for laid in plan.get("over", ()):
        over(old, laid["parts"], laid.get("off", 0.0015))
    quads = kinds.count(4) / len(kinds)
    print(f"@ 接好了：{len(head.vertices)} 点，四边面 {quads:.0%}，还开口的边 {open_edges}")
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(plan["out"]), compress=True)


if __name__ == "__main__":
    main(sys.argv[1])
