# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""四个方向的外轮廓都和原画比，正面合了侧面也不许扁：python around.py 绑.blend 稿.json [动作]

先摆成原画的姿势再量。同一条边正面和背面各画一次，两张不一样就取中间，不单追一张。说清哪个方向、离地多高、
哪一件、往里还是往外、差几毫米。有就退出码 1。

稿.json：`drawing` 一张图，几个视图从左到右排；`views` 每个写 `turn`（0 正面，90 她的左侧，180 背面）。
查清楚是画自己矛盾的，在 `known` 里写明 `turn`、`side`、`from`、`to`（离地几米）和 `why`。
以后放行，但每次都会念出来。"""

import json
import os
import sys

import bpy
import home  # noqa: F401  (before mrelay)
import numpy as np

# isort: split
from mrelay.asset import rim, views
from mrelay.vision import photo

OFF = 0.02  # of the height: an outline further away than this is seen at once
RUN = 3  # places one above the other (each 3 % of the height) that have to be off the same way


def parts_of(action):
    """{件: (点, 三角)}，摆成 `action` 的样子。"""
    rig = next(
        (o for o in bpy.context.scene.objects if o.type == "ARMATURE" and "pelvis" in o.data.bones), None
    )
    if rig and action in bpy.data.actions:
        for b in rig.pose.bones:
            for c in b.constraints:
                c.mute = True
        rig.animation_data_create().action = bpy.data.actions[action]
        bpy.context.scene.frame_set(int(bpy.data.actions[action].frame_range[0]))
    graph, out = bpy.context.evaluated_depsgraph_get(), {}
    for o in bpy.context.scene.objects:
        if o.type != "MESH" or o.hide_render:
            continue
        mesh = o.evaluated_get(graph).to_mesh()
        mesh.calc_loop_triangles()
        p, f = np.empty(len(mesh.vertices) * 3, "f"), np.empty(len(mesh.loop_triangles) * 3, "i")
        mesh.vertices.foreach_get("co", p)
        mesh.loop_triangles.foreach_get("vertices", f)
        m = np.array(o.matrix_world)
        out[o.name] = p.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3], f.reshape(-1, 3)
    return out


def other(turn, side, height, got):
    """同一侧从对面看差多少；没有正对面的视图就没有。"""
    for t, view in got.items():
        if abs((t - turn) % 360 - 180) < 1:
            row = min(view["sides"], key=lambda q: abs(q[0] - height))
            return row[2 if side == 1 else 1]
    return None


def settled(got):
    """同一条边正面和背面各画一次，说法不会完全一样。两张都有的取中间：只追一张，另一张就毁了。

    返回 {视图: [[离地, 左边差, 右边差, 左边是哪件, 右边是哪件, 左边两张差多少, 右边两张差多少]]}。"""
    out = {}
    for turn, view in got.items():
        rows = []
        for q in view["sides"]:
            row = [q[0], q[1], q[2], q[3], q[4], 0.0, 0.0]
            for side in (1, 2):
                back = other(turn, side, q[0], got)
                if back is not None:
                    row[side], row[side + 4] = (q[side] + back) / 2, abs(q[side] - back)
            rows.append(row)
        out[turn] = rows
    return out


def runs(got, tall):
    """[(视图, 哪边, 从多高, 到多高, 差多少, 哪件, 正反两张差多少)]，差多少：正的是画里更靠外。"""
    out = []
    for turn, rows in settled(got).items():
        for side in (1, 2):
            now = []
            for q in [*rows, None]:
                off = q is not None and abs(q[side]) > OFF * tall
                if off and (not now or (q[side] > 0) == (now[-1][side] > 0)):
                    now.append(q)
                    continue
                if len(now) >= RUN:
                    gap, split = (float(np.median([r[k] for r in now])) for k in (side, side + 4))
                    names = [r[side + 2] for r in now]
                    low, high = sorted((now[0][0], now[-1][0]))
                    out.append((turn, side, low, high, gap, max(set(names), key=names.count), split))
                now = [q] if off else []
    return sorted(out, key=lambda q: -abs(q[4]))


def main(model, plan, action="原画姿势"):
    with open(plan, encoding="utf8") as file:
        sheet = json.load(file)
    path = os.path.join(os.path.dirname(os.path.abspath(plan)), sheet["drawing"])
    found = views.figures(photo.load(path)[..., :3])
    turns = [float(v["turn"]) for v in sheet["views"]]
    if len(found) != len(turns):
        print(f"@ 图上有 {len(found)} 个人，稿里写了 {len(turns)} 个视图")
        return True
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(model), load_ui=False)
    parts = parts_of(action)
    got, mean = rim.gaps({t: m for t, (m, _) in zip(turns, found, strict=True)}, parts)
    every = np.concatenate([p for p, _ in parts.values()])
    tall = float(np.ptp(every[:, 2]))
    print("@ 外轮廓平均差：" + "，".join(f"{t:g} 度 {v * 1000:.0f} 毫米" for t, v in mean.items()))
    apart = [(max(r[5], r[6]), r[0], t) for t, rows in settled(got).items() for r in rows if t < 180]
    if apart and max(apart)[0] > OFF * tall:
        most, high, _ = max(apart)
        print(
            f"@ 画自己对不上：正面和背面的轮廓最多差 {most * 1000:.0f} 毫米，在离地 {high * 1000:.0f}，取中间"
        )
    bad = 0
    for turn, side, low, high, gap, name, _ in runs(got, tall):
        edge = "左" if side == 1 else "右"
        where = f"{turn:g} 度{edge}边离地 {low * 1000:.0f}–{high * 1000:.0f} 毫米"
        said = f"{where}：{name} 要往{'外' if gap > 0 else '里'} {abs(gap) * 1000:.0f} 毫米"
        middle = (low + high) / 2
        known = (
            k["why"]
            for k in sheet.get("known", [])
            if k["turn"] == turn and k["side"] == edge and k["from"] <= middle <= k["to"]
        )
        why = next(known, None)
        bad += why is None
        print("@ " + said if why is None else f"@ 放行 {said}。理由：{why}")
    print(f"@ {bad} 处要改" if bad else "@ 四个方向的外轮廓都过")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
