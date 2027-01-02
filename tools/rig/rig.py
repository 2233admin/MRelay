# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""给做完的角色量关节、装骨架、上权重。用法见 README.md。

身体用 Blender 的热力权重；衣服照贴着的那块身体走；头发和裙子有自己的骨链；硬的饰品整件跟着它挂着的地方。"""

import json
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import control
import home  # noqa: F401
import stand

# isort: split
from mrelay.asset import chains, joints, twist

ARM = "lowerarm", "hand", "thumb", "index", "middle", "ring", "pinky"
MOST = 4  # 一个点最多跟几根骨头：手机和多数引擎的上限


def shape(o):
    """修改器都算完以后的点（世界坐标）和三角面。"""
    done = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = done.to_mesh()
    mesh.calc_loop_triangles()
    p = np.empty(len(mesh.vertices) * 3, "f")
    mesh.vertices.foreach_get("co", p)
    m = np.array(o.matrix_world)
    p = p.reshape(-1, 3).astype(float) @ m[:3, :3].T + m[:3, 3]
    f = np.array([t.vertices for t in mesh.loop_triangles])
    done.to_mesh_clear()
    return p, f


def own(o):
    p = np.empty(len(o.data.vertices) * 3, "f")
    o.data.vertices.foreach_get("co", p)
    m = np.array(o.matrix_world)
    return p.reshape(-1, 3).astype(float) @ m[:3, :3].T + m[:3, 3]


def armature(bones):
    data = bpy.data.armatures.new("骨架")
    rig = bpy.data.objects.new("骨架", data)
    bpy.context.scene.collection.objects.link(rig)
    grow(rig, bones)
    return rig


def grow(rig, bones):
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for name, parent, head, tail in bones:
        b = rig.data.edit_bones.new(name)
        b.head, b.tail = Vector(head), Vector(tail)
        if parent:
            b.parent = rig.data.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")


def follow_round(rig):
    """扭转骨跟着手、脚、上臂、大腿自己转：只取绕骨头自己那一圈，抬起放下不算。"""
    for name, (_, lead, share, _) in twist.table(rig.data.bones).items():
        bone = rig.pose.bones[name]
        bone.rotation_mode = "XYZ"
        driver = bone.driver_add("rotation_euler", 1).driver
        turn = driver.variables.new()
        turn.name, turn.type = "turn", "TRANSFORMS"
        target = turn.targets[0]
        target.id, target.bone_target = rig, lead
        target.transform_type, target.transform_space = "ROT_Y", "LOCAL_SPACE"
        target.rotation_mode = "SWING_TWIST_Y"
        driver.expression = f"turn * {share:.4f}"


def heat(body, rig, skip):
    """身体的权重：{骨头: 每个点多少}。在细分完的网上算，再取回原来的点。"""
    p, f = shape(body)
    mesh = bpy.data.meshes.new("t")
    mesh.from_pydata(p.tolist(), [], f.tolist())
    o = bpy.data.objects.new("t", mesh)
    bpy.context.scene.collection.objects.link(o)
    for b in rig.data.bones:
        b.use_deform = b.name not in skip
    for other in bpy.context.selected_objects:
        other.select_set(False)
    o.select_set(True)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    names = [g.name for g in o.vertex_groups]
    w = np.zeros((len(p), len(names)))
    for v in mesh.vertices:
        for g in v.groups:
            w[v.index, g.group] = g.weight
    bpy.data.objects.remove(o)
    lost = int((w.sum(1) < 1e-4).sum())
    return p, f, names, w, lost


def borrowed(p, body, faces, w, near=None, wide=1.0):
    """衣服上的点借身体上近处的权重：贴身的借一小片，离得远的借得宽，才不会在腋下突然换骨头。
    `near` 是只许借的那些三角。"""
    use = faces if near is None else faces[near]
    a, b, c = (body[use[:, i]] for i in range(3))
    size = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    middle, held = (a + b + c) / 3, w[use].mean(1)
    tree = BVHTree.FromPolygons(body.tolist(), use.tolist())
    tall = np.ptp(body[:, 2])
    out = np.zeros((len(p), w.shape[1]))
    for n, v in enumerate(p):
        at, _, i, gap = tree.find_nearest(Vector(v))
        reach = (0.012 * tall + gap) * wide
        far = ((middle - np.array(at)) ** 2).sum(1)
        some = np.nonzero(far < (2 * reach) ** 2)[0]
        much = size[some] * np.exp(-2 * far[some] / reach**2)
        out[n] = much @ held[some] / much.sum() if much.sum() > 0 else held[i]
    return out


def calm(w, edges, rounds):
    """沿着网抹匀，借来的权重才没有台阶。"""
    many = np.maximum(np.bincount(edges.ravel(), minlength=len(w)), 1)[:, None]
    for _ in range(rounds):
        total = np.zeros_like(w)
        np.add.at(total, edges[:, 0], w[edges[:, 1]])
        np.add.at(total, edges[:, 1], w[edges[:, 0]])
        w = 0.5 * w + 0.5 * total / many
    return w


def weigh(o, rig, names, w):
    """写上权重：每点最多 MOST 根，加起来是 1。"""
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
    keep = np.argsort(-w, axis=1)[:, :MOST]
    few = np.zeros_like(w)
    np.put_along_axis(few, keep, np.take_along_axis(w, keep, 1), 1)
    few[few < 0.004] = 0
    total = few.sum(1, keepdims=True)
    assert (total > 0).all(), f"{o.name} 有 {int((total <= 0).sum())} 个点没有骨头带"
    few /= total
    o.vertex_groups.clear()
    for k in np.nonzero(few.any(0))[0]:
        group = o.vertex_groups.new(name=names[k])
        for value in np.unique(np.round(few[few[:, k] > 0, k], 3)):
            group.add(np.nonzero(np.round(few[:, k], 3) == value)[0].tolist(), float(value), "REPLACE")
    o.modifiers.new("骨架", "ARMATURE").object = rig
    o.parent = rig


def islands(o):
    """一件里不相连的几块，每块是点号。"""
    return chains.pieces(len(o.data.vertices), np.array([e.vertices for e in o.data.edges]))


def main(path):
    with open(path, encoding="utf8") as file:
        plan = json.load(file)
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(plan["model"]), load_ui=False)
    parts = [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render]
    for o in parts:
        if o.data.users > 1:
            o.data = o.data.copy()

    def called(words):
        return [o for o in parts if any(k in o.name for k in words)]

    body = next(o for o in parts if o.name == plan["body"])
    p, f = shape(body)
    known = json.loads(body["关节"]) if "关节" in body else None
    if known:  # a body from body.py brings its joints and its weights along: nothing to guess
        sets = {}
        for when in ("现在", "标准"):
            at = {k: np.array(v) for k, v in known[when].items()}
            at["head_top"] = np.array([0, at["head"][1], p[:, 2].max()])
            sets[when] = {"joints": at, "bones": joints.skeleton(at)}
        bones = sets["现在"]["bones"]
    else:
        bones = joints.skeleton(joints.measure(p, f))
    rig = armature(bones)
    print(f"@ 关节 {len(bones)} 根", "随身体带来" if known else "量出来", flush=True)
    if known:
        names, lost = [b[0] for b in bones], 0
        w = np.zeros((len(p), len(names)))
        column = {g.index: names.index(g.name) for g in body.vertex_groups}
        for v in body.data.vertices:
            for g in v.groups:
                w[v.index, column[g.group]] = g.weight
    else:
        p, f, names, w, lost = heat(body, rig, {"root"})
    print(f"@ 身体 {len(p)} 点，没算出权重的 {lost} 点", flush=True)
    if lost:
        have = w.sum(1) > 1e-4
        solid = f[have[f].all(1)]
        w[~have] = borrowed(p[~have], p, solid, w)
    w /= w.sum(1, keepdims=True)
    top, tall = next(b for b in bones if b[0] == "head")[2][2], np.ptp(p[:, 2])
    up = ((p[:, 2] - top) / (0.02 * tall) + 0.5).clip(0, 1)[:, None]  # above the neck it is all skull
    w = w * (1 - up) + np.eye(len(names))[names.index("head")] * up
    neck = next(b for b in bones if b[0] == "head")[2]
    elbow, arm = (next(b for b in bones if b[0] == f"{k}_l")[2] for k in ("lowerarm", "upperarm"))
    armpit = arm[2] - 0.25 * (arm[2] - elbow[2])
    head_of = {b[0]: np.array(b[2]) for b in bones}
    arms = [
        (head_of[f"{a}_{side}"], head_of[f"{b}_{side}"])
        for side in "lr"
        for a, b in (("upperarm", "lowerarm"), ("lowerarm", "hand"))
    ]
    names = list(names)
    index = {n: i for i, n in enumerate(names)}

    swing = {}  # {一组会甩的件: 它的链}
    for group in plan.get("swing", ()):
        made = []
        for o in called(group["parts"]):
            q = own(o)
            for k, piece in enumerate(islands(o)):
                line = chains.middle(q[piece], group.get("down", True), group["bones"] + 1)
                if line is not None:
                    made.append((f"{group['name']}_{o.name}_{k}", o.name, piece, line))
        swing[group["name"]] = group, made
    skirt = plan.get("skirt")
    if skirt:
        around = chains.around(
            np.concatenate([own(o) for o in called(skirt["parts"])]), skirt["chains"], skirt["bones"]
        )
        extra = []
        for i, line in enumerate(around):
            for j in range(len(line) - 1):
                parent = "pelvis" if j == 0 else f"skirt_{i:02d}_{j - 1}"
                extra.append((f"skirt_{i:02d}_{j}", parent, line[j], line[j + 1]))
        grow(rig, extra)
        for n, *_ in extra:
            index[n] = len(names)
            names.append(n)
    hair = []
    for group, made in swing.values():
        for n, (_, *_, line) in enumerate(made):
            for j in range(len(line) - 1):
                own_name = f"{group['name']}_{n:02d}_{j}"
                hair.append(
                    (
                        own_name,
                        group["on"] if j == 0 else f"{group['name']}_{n:02d}_{j - 1}",
                        line[j],
                        line[j + 1],
                    )
                )
    grow(rig, hair)
    for n, *_ in hair:
        index[n] = len(names)
        names.append(n)
    w = np.pad(w, ((0, 0), (0, len(names) - w.shape[1])))

    done, told = set(), {}
    weigh_later = {}
    for group, made in swing.values():
        for n, (_, owner, piece, line) in enumerate(made):
            o = bpy.data.objects[owner]
            if owner not in weigh_later:
                weigh_later[owner] = np.zeros((len(o.data.vertices), len(names)))
            share = chains.shares(own(o)[piece], line)
            table = weigh_later[owner]
            table[piece, index[group["on"]]] = share[:, 0]
            for j in range(len(line) - 1):
                table[piece, index[f"{group['name']}_{n:02d}_{j}"]] = share[:, j + 1]
            told[owner] = "自己的链"
    if skirt:
        for o in called(skirt["parts"]):
            q = own(o)
            ring = chains.ring(q, around)
            table = np.zeros((len(q), len(names)))
            table[:, index["pelvis"]] = ring[:, 0, 0]
            for i in range(len(around)):
                for j in range(len(around[i]) - 1):
                    table[:, index[f"skirt_{i:02d}_{j}"]] = ring[:, i, j + 1]
            weigh_later[o.name] = table
            told[o.name] = "裙骨"
    skirts = called(skirt["parts"]) if skirt else []
    surface = [own(o) for o in skirts]
    for o in parts:
        if o.name in weigh_later or o == body:
            continue
        q = own(o)
        table = np.zeros((len(q), len(names)))
        if o in called(plan["stiff"]):  # 整件硬的：每一块跟着它挂着的那一处，自己不变形
            for piece in [np.arange(len(q))] if o in called(plan.get("whole", ())) else islands(o):
                top = piece[np.argsort(-q[piece, 2])[: max(3, len(piece) // 12)]]
                if q[top, 2].mean() > neck[2]:
                    table[piece, index["head"]] = 1
                    continue
                gaps = [np.linalg.norm(s - q[top].mean(0), axis=1).min() for s in surface]
                bare = np.linalg.norm(p - q[top].mean(0), axis=1)
                if gaps and min(gaps) < bare.min():
                    s = int(np.argmin(gaps))
                    at = np.linalg.norm(surface[s] - q[top].mean(0), axis=1).argmin()
                    table[piece] = weigh_later[skirts[s].name][at]
                else:
                    table[piece] = w[bare.argmin()]
            told[o.name] = "硬的"
        elif q[:, 2].mean() > neck[2] + 0.02 and q[:, 2].min() > neck[2] - 0.05:
            table[:, index["head"]] = 1
            told[o.name] = "头"
        else:
            limb = next((v for k, v in plan.get("only", {}).items() if k in o.name), None)

            def made(points, kept, wide=0.5 if limb else 1):
                """只向主要跟着这些骨头的皮肤借。"""
                near = np.nonzero(w[f][:, :, kept].sum(2).min(1) > 0.5)[0]
                return borrowed(points, p, f, w, near, wide)

            if limb:
                table = made(q, [i for n, i in index.items() if n.startswith(tuple(limb))])
            else:  # lying near a forearm is not being worn on it
                table = borrowed(q, p, f, w)
                for piece in islands(o):
                    # what ends below the armpits goes around the waist, however close an arm hangs to it
                    waist = q[piece, 2].max() < armpit and not any(twist.worn(q[piece], *way) for way in arms)
                    for bones_of, least in ((("upperarm", *ARM), 0.9 if waist else 0.2), (ARM, 0.5)):
                        held = [i for n, i in index.items() if n.startswith(bones_of)]
                        if 0 < table[np.ix_(piece, held)].sum(1).mean() < least:
                            table[piece] = made(q[piece], [i for i in range(len(names)) if i not in held])
                            table[np.ix_(piece, held)] = 0
                            break
            table = calm(
                table, np.array([e.vertices for e in o.data.edges]), plan.get("calm", 8) * (3 if limb else 1)
            )
            told[o.name] = "跟身体"
        weigh_later[o.name] = table
    grow(rig, twist.bones(bones))
    every = [*names, *twist.table([b[0] for b in bones])]
    for o in parts:
        q = own(o)
        full = weigh_later.get(o.name, w)
        if o == body and len(q) != len(p):
            full = borrowed(q, p, f, w)
        if told.get(o.name) == "硬的":  # one place for the whole piece, or it would bend
            for piece in [np.arange(len(q))] if o in called(plan.get("whole", ())) else islands(o):
                q[piece] = q[piece].mean(0)
        weigh(o, rig, every, twist.split(full, names, q, bones, MOST))
        done.add(o.name)
    print(
        "@ "
        + "；".join(
            f"{k}：{'、'.join(n for n, v in told.items() if v == k)}" for k in dict.fromkeys(told.values())
        )
    )
    print(f"@ 骨头一共 {len(rig.data.bones)} 根，{len(done)} 件")
    for m in (m for o in parts for m in o.modifiers if m.type == "ARMATURE"):
        m.use_deform_preserve_volume = False  # 引擎里都是线性的，在这里就看见真样子
    rig.matrix_world = Matrix.Identity(4)
    if known:
        far = stand.stand(rig, parts, body, sets["现在"], sets["标准"], bones)
        print(f"@ 摆到标准姿势，衣服最多挪了 {far * 100:.1f} 厘米")
    follow_round(rig)  # standing clears what drives the bones, so this comes after it
    print(f"@ Rigify 控制器 {len(control.add(rig).data.bones)} 根")
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(plan["out"]), compress=True)


if __name__ == "__main__":
    main(sys.argv[1])
