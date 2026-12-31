# SPDX-License-Identifier: GPL-3.0-only
"""`groom.sight`: what lies on what at a place of the drawing, from the eye inwards.

A picture shows the front layer only. Which lock is at a pixel, what it covers and how close they are has to be
known before one can be pushed behind the other, and guessing it from pictures costs a round every time.
"""

from __future__ import annotations

import itertools
import json

import numpy as np

from ...core.ops import REGISTRY, Operation, Param, Result
from . import live, look, store

_FAR = 6.0  # head units in front of the head: outside of any hair
_CLOSE = 0.03  # nearer than this, two layers show through each other as soon as one moves
_MOST = 60


def _trees(scene, where):
    from mathutils.bvhtree import BVHTree

    hair, out = {o.name for o in live.hair(scene)}, []
    for obj in scene.objects:
        if obj.type != "MESH" or not len(obj.data.polygons) or not obj.visible_get():
            continue
        world, faces = store.world(obj)
        points = (world - where.middle) * where.scale + store.MIDDLE
        names = None
        if obj.name in hair:
            meta = store.read(obj)[5]
            names = [meta["name"][k] for k in meta["face"]]
        tree = BVHTree.FromPolygons(points.tolist(), [list(f) for f in faces])
        out.append((obj.name, tree, names))
    return out


def through(trees, start, way):
    """Everything a ray meets, each lock once, with the depth of its outside: [(object, lock or "", depth)]."""
    met = {}
    for name, tree, names in trees:
        at, gone = np.array(start, float), 0.0
        for _ in range(64):
            _hit, _normal, face, far = tree.ray_cast(at.tolist(), way.tolist())
            if face is None:
                break
            gone += far
            met.setdefault((name, names[face] if names else ""), gone)
            gone += 1e-4
            at = start + gone * way
    return sorted(((*k, d) for k, d in met.items()), key=lambda m: m[2])


def _places(told, every):
    points = np.array(told, float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("points 写成 [[x, y], ...]，原图像素")
    if every > 0 and len(points) > 1:
        legs = [
            np.linspace(a, b, max(int(np.linalg.norm(b - a) // every), 1), endpoint=False)
            for a, b in itertools.pairwise(points)
        ]
        points = np.concatenate([*legs, points[-1:]])
    if not 1 <= len(points) <= _MOST:
        raise ValueError(f"一次查 1 到 {_MOST} 个点，现在是 {len(points)} 个；把 every 写大些")
    return points


def _sight(context, values):
    scene = context.scene
    seen, _ = look._calibrated(scene)
    view = seen.get(values["view"])
    if view is None:
        raise ValueError(f"没有叫 {values['view']} 的视图；有：{'、'.join(seen)}")
    places = _places(json.loads(values["points"]), values["every"])
    live.leave_edit(scene)
    where = live.place(scene)[1]
    trees = _trees(scene, where)
    rows, tight = [], {}
    for place in places:
        met = through(trees, np.asarray(view.plane(place)).reshape(3) + _FAR * view.eye, -view.eye)
        stack = [{"object": o, "lock": n, "behind": round(d - met[0][2], 3)} for o, n, d in met]
        rows.append({"at": place.round(1).tolist(), "stack": stack})
        for a, b in itertools.pairwise(stack):
            if a["lock"] and b["behind"] - a["behind"] < _CLOSE:
                pair = f"{a['lock']} 和 {b['lock'] or b['object']}"
                tight[pair] = tight.get(pair, 0) + 1

    def told(row):
        inner = " > ".join(
            (s["lock"] or s["object"]) + (f"(+{s['behind']})" if s["behind"] else "")
            for s in row["stack"][:5]
        )
        return f"({row['at'][0]:.0f},{row['at'][1]:.0f}) {inner or '空'}"

    said = "；".join(told(r) for r in rows[:12])
    if len(rows) > 12:
        said += f"；其余 {len(rows) - 12} 个点看 places"
    if tight:
        said += "。贴得太近，一动就会互相戳穿：" + "、".join(f"{k}（{n} 个点）" for k, n in tight.items())
    return Result(True, said, {"places": rows, "tight": tight})


REGISTRY.add(
    Operation(
        id="groom.sight",
        label="看这几个点上谁压着谁",
        description="给原图上的几个点（或一条线），从眼睛往里报出每个点上依次是哪一束、差多深（头单位），最后是脸和身体。"
        "改前后关系、找是哪一束挡住了眼睛、查发片有没有贴得太近，先用它，不用看着图猜。只读，不改东西",
        params=(
            Param("view", "str", "哪张标定过的图，例如 front"),
            Param("points", "str", "JSON：[[x, y], ...]，原图像素"),
            Param(
                "every",
                "float",
                "大于 0 时把 points 当成一条线，每隔这么多像素查一个点",
                default=0.0,
                min=0.0,
            ),
        ),
        run=_sight,
        undo=False,
        effect="readonly",
    )
)
