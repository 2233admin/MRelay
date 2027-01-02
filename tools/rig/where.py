# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""关节该在哪：画、衣服、人体一起解，不手填。

python where.py solve 对点.json 换身.json    解出来写进换身.json 的 target
python where.py settle 对点.json 新.blend    衣服零件没放在画里的地方，先沿着胳膊平滑地挪过去，左右一起
python where.py check 绑.blend 对点.json     放原画姿势，每个点说清是画的错、我们的错，还是画里没有

对点.json：
{"plan": "稿.json", "model": "合.blend",
 "points": {"Wrist_L": {"bone": "hand_l", "at": [[0, [391, 458]], [286, [1733, 458], true]]},
            "袖口": {"parts": ["左袖口"], "at": [[0, [387, 456]], [71, [779, 458]]]}},
 "cloth":  {"Wrist_L": {"parts": ["左袖口"], "fine": 0.01}},
 "through": [{"parts": ["左泡泡袖"], "line": ["Shoulder_L", "Elbow_L"], "fine": 0.008}],
 "ratios": [["Elbow_L", "Wrist_L", 0.87, "Shoulder_L", "Elbow_L"]],
 "keep":   {"Shoulder_L": 0.008},
 "hand":   ["小指根", "食指根"],
 "settle": {"from": "Shoulder_L", "parts": ["左袖", "左袖口"], "by": ["袖口"]}}

at 里第三个值写 true，说的是右手，照镜子算成左手。
read 是这个点在画上能读多准（像素，不写是 2）。fine 是准到几米。"""

import json
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import stand

from mrelay.asset import residual

ACTION = "原画姿势"


def read(path):
    with open(path, encoding="utf8") as file:
        return json.load(file)


def beside(path, name):
    return os.path.join(os.path.dirname(os.path.abspath(path)), name)


def points_of(o, mesh=None):
    m = np.array(o.matrix_world)
    return np.array([v.co for v in (mesh or o.data).vertices]) @ m[:3, :3].T + m[:3, 3]


def middle(words):
    """这几件合在一起的正中，摆着什么姿势就按什么姿势算。"""
    low, high, graph = [], [], bpy.context.evaluated_depsgraph_get()
    for o in bpy.context.scene.objects:
        if o.type == "MESH" and any(w in o.name for w in words):
            p = points_of(o, o.evaluated_get(graph).data)
            low.append(p.min(0))
            high.append(p.max(0))
    assert low, f"没有叫 {words} 的零件"
    return (np.min(low, axis=0) + np.max(high, axis=0)) / 2


def heart(words):
    """这几件的点的平均位置。喇叭口的外框正中偏向大的那头，平均位置才在管子里。"""
    return np.concatenate(
        [
            points_of(o)
            for o in bpy.context.scene.objects
            if o.type == "MESH" and any(w in o.name for w in words)
        ]
    ).mean(0)


def lines(asked):
    return [(heart(v["parts"]), *v["line"], v["fine"]) for v in asked.get("through", ())]


def sure(asked):
    return {k: v["read"] for k, v in asked["points"].items() if "read" in v}


def told(asked, now):
    """对点.json 里写的，变成 residual 要的。"""
    points = {
        k: [(a[0], a[1], len(a) > 2 and a[2]) for a in v.get("at", ())] for k, v in asked["points"].items()
    }
    hints = [(k, middle(v["parts"]), v["fine"]) for k, v in asked.get("cloth", {}).items()]
    hints += [(k, now[k], fine) for k, fine in asked.get("keep", {}).items()]
    return points, hints, asked.get("ratios", ())


def along(p, nodes, moves):
    """沿着一条折线的每个点要挪多少：两个节点之间匀着过渡，第一个节点不动，过了最后一个照最后一个挪。"""
    way = nodes[-1] - nodes[0]
    t = (nodes - nodes[0]) @ way
    at = (p - nodes[0]) @ way
    return np.stack([np.interp(at, t, moves[:, k]) for k in range(3)], 1)


def settle(path, out):
    asked = read(path)
    bpy.ops.wm.open_mainfile(filepath=beside(path, asked["model"]), load_ui=False)
    drawing, todo = read(beside(path, asked["plan"])), asked["settle"]
    now = {k: middle(asked["points"][k]["parts"]) for k in todo["by"]}
    points, _, _ = told({**asked, "cloth": {}, "keep": {}}, now)
    rows = residual.judge(drawing, {k: points[k] for k in now}, now, read=sure(asked))
    for v in rows:
        print("@ " + residual.told(v, drawing["scale"]))
    nodes = np.array([asked["points"][todo["from"]]["start"], *now.values()], float)
    moves = np.array([np.zeros(3), *(v.move for v in rows)])
    for o in bpy.context.scene.objects:
        other = o.name.replace("右", "左")
        if o.type != "MESH" or not any(w in other for w in todo["parts"]):
            continue
        flip = residual.MIRROR if other != o.name else np.ones(3)
        p = points_of(o) * flip
        stand.put(o, (p + along(p, nodes, moves)) * flip)
        print("@ 挪了", o.name)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)


def solve(path, plan_path):
    asked, plan = read(path), read(plan_path)
    bpy.ops.wm.open_mainfile(filepath=beside(path, asked["model"]), load_ui=False)
    now = {
        k: middle(v["parts"]) if "parts" in v else np.array(plan["target"].get(k, v.get("start")), float)
        for k, v in asked["points"].items()
    }
    drawing = read(beside(path, asked["plan"]))
    points, hints, ratios = told(asked, now)
    rows = residual.judge(drawing, points, now, hints, ratios, lines(asked), sure(asked))
    for v in rows:
        print("@ " + residual.told(v, drawing["scale"]))
        if v.name in plan["target"]:
            plan["target"][v.name] = [round(float(x), 4) for x in v.target]
        else:
            print(f"@    {v.name} 在 {[round(float(x), 4) for x in v.target]}")
    if "hand" in asked:  # which way the knuckles lie is read from the drawing too
        spot = {v.name: v.target for v in rows}
        way = spot[asked["hand"][1]] - spot[asked["hand"][0]]
        plan["hand"] = [round(float(x), 3) for x in way / np.linalg.norm(way)]
        print("@ 手掌从小指到食指朝", plan["hand"])
    with open(plan_path, "w", encoding="utf8", newline="\n") as file:
        json.dump(plan, file, ensure_ascii=False, indent=1)


def check(model, path):
    asked = read(path)
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(model), load_ui=False)
    rig = bpy.data.objects["骨架"]
    rig.animation_data_create()
    act = rig.animation_data.action = bpy.data.actions[ACTION]
    rig.animation_data.action_slot = act.slots[0]
    for b in rig.pose.bones:  # the controls would pull the bones out of the pose
        for c in b.constraints:
            c.mute = True
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    now = {}
    for k, v in asked["points"].items():
        if "parts" in v:
            now[k] = middle(v["parts"])
            continue
        bone = rig.pose.bones[v["bone"]]
        now[k] = np.array(rig.matrix_world @ (bone.tail if v.get("tail") else bone.head))
    drawing = read(beside(path, asked["plan"]))
    points, _, ratios = told({**asked, "cloth": {}, "keep": {}}, now)
    rows = residual.judge(drawing, points, now, (), ratios, read=sure(asked))
    for v in rows:
        print("@ " + residual.told(v, drawing["scale"]))
    bad = [v for v in rows if v.kind == residual.OURS]
    print(f"@ {len(bad)} 个点是我们做错的" if bad else "@ 都过：剩下的差是画自己的，或者画里没有")
    return bool(bad)


if __name__ == "__main__":
    sys.exit({"settle": settle, "solve": solve, "check": check}[sys.argv[1]](*sys.argv[2:]))
