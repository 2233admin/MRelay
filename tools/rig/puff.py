# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""照画把一截布撑成鼓起来、再收住的样子：python puff.py 鼓.json

{"model": "合.blend", "sheet": "稿.json", "out": "新.blend",
 "puff": [{"part": "右泡泡袖", "mirror": "左泡泡袖", "turn": 0,
           "left":  [[215, 300], [135, 395], [140, 412], [175, 430]],
           "right": [[335, 320], [310, 470], [285, 480], [248, 480]],
           "bands": [false, true], "folds": 9, "rows": 2}]}

`left`、`right` 是这一截在图上的两条边，从上口到下口，点数一样多，第几个点就和对面第几个点在同一圈。
布垂下来盖住收口的，边就先往下再折回来写。前后有多厚，图上看不出，按圆的算；`round` 是厚和宽的比。
`bands` 上口、下口各收没收紧：收紧的地方打褶，鼓起来的地方褶子散开。`folds` 一圈几道褶，`deep` 褶有多深。
`rows` 先把每圈之间再分几份，弯得才圆；`columns` 把一圈再分几份，一道褶至少要 5 个点。
`mirror` 是照镜子的另一件。`like` 是颜色照哪一件（画上是素的，旧贴图却带花纹时用）。
零件要是两头开口、全是四边面的一截圆筒。"""

import json
import os
import sys

import bpy
import home  # noqa: F401  (before mrelay)
import numpy as np

# isort: split
import bmesh  # only there once bpy is

from mrelay.asset import puff, residual


def points_of(o):
    m = np.array(o.matrix_world)
    p = np.empty(len(o.data.vertices) * 3, "f")
    o.data.vertices.foreach_get("co", p)
    return p.reshape(-1, 3).astype(float) @ m[:3, :3].T + m[:3, 3]


def put(o, points):
    m = np.linalg.inv(np.array(o.matrix_world))
    o.data.vertices.foreach_set("co", (points @ m[:3, :3].T + m[:3, 3]).astype("f").ravel())
    o.data.update()


def faces_of(o):
    return [list(f.vertices) for f in o.data.polygons]


def finer(o, rows, columns):
    """每两圈之间再分 `rows` 份，一圈里每格再分 `columns` 份，贴图坐标跟着分。"""
    for many, round_ in ((rows, False), (columns, True)):
        if many < 2:
            continue
        rings = puff.rings(faces_of(o), points_of(o))
        ring = {int(v): k for k, r in enumerate(rings) for v in r}
        b = bmesh.new()
        b.from_mesh(o.data)
        edges = [e for e in b.edges if (ring[e.verts[0].index] == ring[e.verts[1].index]) == round_]
        bmesh.ops.subdivide_edges(b, edges=edges, cuts=many - 1, use_grid_fill=True)
        b.to_mesh(o.data)
        b.free()


def in_space(edge, deep, seen):
    """图上的点回到空间里：前后取 `deep`，左右高低由相机定。"""
    a, b = seen
    flat = np.linalg.inv(a[:, [0, 2]])
    return np.array(
        [[*(flat @ (np.array(q, float) - b - a[:, 1] * y))] for q, y in zip(edge, deep, strict=True)]
    )


def main(path):
    with open(path, encoding="utf8") as file:
        plan = json.load(file)
    home_of = os.path.dirname(os.path.abspath(path))
    with open(os.path.join(home_of, plan["sheet"]), encoding="utf8") as file:
        sheet = json.load(file)
    bpy.ops.wm.open_mainfile(filepath=os.path.join(home_of, plan["model"]), load_ui=False)
    for n, job in enumerate(plan["puff"]):
        turn = job.get("turn", 0)
        if abs(np.sin(np.radians(turn))) > 0.2:
            raise SystemExit("@ 只认正面或背面的图：侧面看，左右和前后分不开")
        for name, flip in ((job["part"], 1.0), (job.get("mirror"), -1.0)):
            if not name:
                continue
            o = bpy.data.objects[name]
            finer(o, job.get("rows", 1), job.get("columns", 1))
            p = points_of(o) * [flip, 1, 1]
            rings = puff.rings(faces_of(o), p)
            was = p[rings].mean(1)[:, 1]
            edges = []
            for side in ("left", "right"):
                share = np.linspace(0, 1, len(job[side]))
                deep = np.interp(share, np.linspace(0, 1, len(was)), np.linspace(was[0], was[-1], len(was)))
                spot = in_space(job[side], deep, residual.camera(sheet, turn))
                edges.append(np.c_[spot[:, 0], deep, spot[:, 1]])
            if len(edges[0]) != len(edges[1]):
                raise SystemExit(f"@ {name}：两条边的点数不一样")
            more = {k: job[k] for k in ("deep", "calm") if k in job}
            new = puff.lay(
                p, rings, *edges, (0, 1, 0), tuple(job.get("bands", (True, True))), job.get("folds", 9),
                round_=job.get("round", 1.0), seed=n, **more,
            )  # fmt: skip
            put(o, new * [flip, 1, 1])
            if "like" in job:
                for slot in o.material_slots:
                    slot.material = bpy.data.objects[job["like"]].material_slots[0].material
            wide = np.linalg.norm(edges[1] - edges[0], axis=1)
            print(
                f"@ {name}：{len(rings)} 圈，最宽 {wide.max() * 1000:.0f} 毫米，收口 {wide.min() * 1000:.0f}"
            )
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(home_of, plan["out"]), compress=True)


if __name__ == "__main__":
    main(sys.argv[1])
