# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""只沿前后挪，让侧面也合上，正面一点不变：python fore.py 前后.json

{"model": "合.blend", "sheet": "稿.json", "out": "新.blend",
 "hang": [{"part": "右长鬓发", "turn": 71, "side": "左", "from": 0.42, "to": 0.72}],
 "lay": [{"parts": ["左裙结", "左裙花"], "on": ["主裙", "左外罩裙"]}]}

`hang`：从 `turn` 度看，这件的 `side` 那条边从离地 `from` 到 `to` 米该落在画的外轮廓上。碰到衣服就停。
`soft` 是多高的一段里慢慢挪完，长头发写大些（0.1），不然会拐弯。
几件连着的写 `parts`，一起挪。正面和背面的画都说它该在别处，才写 `"way": "左右"`。
`lay`：这一组一起贴到后面那几层布上，各件的前后次序不变；`deep` 是最多鼓出来几米，再厚的按比例压扁。
从里层往外层写，后一组可以贴在前一组上。零件写全名。"""

import json
import os
import sys

import around
import bpy
import home  # noqa: F401  (before mrelay)
import numpy as np
import stand
from mathutils import Vector
from mathutils.bvhtree import BVHTree

# isort: split
from mrelay.asset import fore, rim, views
from mrelay.vision import photo

FAR = 1.0


def tree_of(parts, names):
    points, faces, n = [], [], 0
    for name in names:
        p, f = parts[name]
        points.append(p)
        faces.append(f + n)
        n += len(p)
    return BVHTree.FromPolygons(np.concatenate(points).tolist(), np.concatenate(faces).tolist())


def room(tree, points):
    """每个点往前、往后各能走多远。"""
    out = np.empty((len(points), 2))
    for n, p in enumerate(points):
        for k, way in enumerate((Vector((0, -1, 0)), Vector((0, 1, 0)))):
            hit = tree.ray_cast(Vector(p), way, FAR)
            out[n, k] = FAR if hit[0] is None else max(hit[3] - fore.NEAR, 0)
    return out


def behind(tree, points):
    """从正前方看过去，每个点那里的布在多前面；没有布是 nan。"""
    hits = [tree.ray_cast(Vector((p[0], -FAR * 2, p[2])), Vector((0, 1, 0)))[0] for p in points]
    return np.array([np.nan if h is None else h.y for h in hits])


def names_of(job):
    return job.get("parts") or [job["part"]]


def base(o):
    p = np.empty(len(o.data.vertices) * 3, "f")
    o.data.vertices.foreach_get("co", p)
    m = np.array(o.matrix_world)
    return p.reshape(-1, 3).astype(float) @ m[:3, :3].T + m[:3, 3]


def main(plan):
    here = os.path.dirname(os.path.abspath(plan))
    with open(plan, encoding="utf8") as file:
        plan = json.load(file)
    with open(os.path.join(here, plan["sheet"]), encoding="utf8") as file:
        sheet = json.load(file)
    image = photo.load(os.path.join(here, os.path.dirname(plan["sheet"]), sheet["drawing"]))[..., :3]
    drawn = {float(v["turn"]): m for v, (m, _) in zip(sheet["views"], views.figures(image), strict=True)}
    bpy.ops.wm.open_mainfile(filepath=os.path.join(here, plan["model"]), load_ui=False)
    parts = around.parts_of(None)
    floor = min(p[:, 2].min() for p, _ in parts.values())
    loose = {n for job in plan.get("hang", []) for n in names_of(job)}
    solid = tree_of(
        parts, [n for n in parts if n not in loose and not any(w in n for w in plan.get("soft", ["发"]))]
    )
    for job in plan.get("lay", []):
        groups = {n: base(bpy.data.objects[n]) for n in job["parts"]}
        cloth = tree_of(parts, job["on"])
        surface = {n: behind(cloth, p) for n, p in groups.items()}
        for n, move in fore.lay(groups, surface, deep=job.get("deep")).items():
            stand.put(bpy.data.objects[n], groups[n] + np.outer(move, [0, 1, 0]))
            print(f"@ 贴上去 {n}：往后 {np.median(move) * 1000:.0f} 毫米")
        parts = around.parts_of(None)  # the next group may lie on this one
    soft = plan.get("soft", ["发"])
    solid = tree_of(parts, [n for n in parts if n not in loose and not any(w in n for w in soft)])
    for job in plan.get("hang", []):
        group, turn = [bpy.data.objects[n] for n in names_of(job)], float(job["turn"])
        points, axis = [base(o) for o in group], ("左右", "前后").index(job.get("way", "前后"))
        move = fore.hang(
            np.concatenate(points) - [0, 0, floor],
            rim.drawn_edges(drawn[turn], parts, turn),
            turn,
            {"左": -1, "右": 1}[job["side"]],
            job["from"],
            job["to"],
            room(solid, np.concatenate(points)) if axis else None,
            axis=axis,
            soft=job.get("soft", fore.SOFT),
        )
        for o, p, far in zip(
            group, points, np.split(move, np.cumsum([len(p) for p in points])[:-1]), strict=True
        ):
            stand.put(o, p + np.outer(far, np.eye(3)[axis]))
            less, more = -far.min() * 1000, far.max() * 1000
            said = ("往她右边", "往她左边") if axis == 0 else ("往前", "往后")
            print(f"@ 垂着的 {o.name}：{said[0]}最多 {less:.0f}，{said[1]}最多 {more:.0f} 毫米")
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(here, plan["out"]), compress=True)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
