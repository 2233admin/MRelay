# SPDX-License-Identifier: GPL-3.0-only
"""What broad locks of finished hair have and a cut sheet lacks.

  groom.groove  a drawn line inside a lock becomes a valley that deepens towards the place where the lock forks
  groom.layer   hair lying on hair: the upper piece gives way along the line of sight, so its drawn outline stays

Both only move points. How many lines and layers there are comes from the drawing.
"""

from __future__ import annotations

import json

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ...core.ops import REGISTRY, Operation, Param, Result
from . import block, even, live, look, sprout, store, views
from .guide import unit


def _triangles(faces):
    return np.array([(f[0], f[k], f[k + 1]) for f in faces for k in range(1, len(f) - 1)], int)


def _normals(points, tri):
    n = np.zeros_like(points)
    a, b, c = points[tri].transpose(1, 0, 2)
    for k in range(3):
        np.add.at(n, tri[:, k], np.cross(b - a, c - a))
    return unit(n)


def _pairs(faces):
    return np.unique(np.sort([(f[k - 1], f[k]) for f in faces for k in range(len(f))], 1), axis=0)


# ---------------------------------------------------------------- valleys
def valley(pixels, line, wide, start=0.0, *, finite=False):
    """0 to 1 for every pixel: across, a smooth hollow `wide` to each side; along, nothing at the first point of the line
    (`start` there) and everything at its last. Beyond the last point it stays open: that is where the lock parts."""
    line = np.asarray(line, float)
    step = np.diff(line, axis=0)
    size = np.linalg.norm(step, axis=1)
    if (size < 1e-9).any():
        raise ValueError("线上有两个点重合了")
    before = np.r_[0, np.cumsum(size)]
    best, along = np.full(len(pixels), np.inf), np.zeros(len(pixels))
    for k in range(len(step)):
        raw = (pixels - line[k]) @ step[k] / size[k] ** 2
        t = raw.clip(0, 1 if finite or k < len(step) - 1 else None)
        far = np.linalg.norm(pixels - line[k] - t[:, None] * step[k], axis=1)
        closer = far < best
        best[closer], along[closer] = far[closer], (before[k] + t * size[k])[closer] / before[-1]
    deep = start + (1 - start) * store.ease(along.clip(0, 1))
    return np.where(best < wide, (1 + np.cos(np.pi * (best / wide).clip(0, 1))) / 2, 0) * deep


def _column(net, one):
    """A path on the actual sheet, including the two named end rows."""
    if "view" in one or "points" in one:
        raise ValueError("沿网格压沟只写 lock、column 和 rows，去掉 view 和 points")
    q = net.lines[net.at(one["lock"])]
    column, rows = one.get("column"), one.get("rows")
    if type(column) is not int or not -len(q) <= column < len(q):
        raise ValueError(f"column 从 0 到 {len(q) - 1}，右边也可以写 -1")
    if (
        not isinstance(rows, list)
        or len(rows) != 2
        or not all(type(r) is int for r in rows)
        or not 0 <= rows[0] < rows[1] < q.shape[1]
    ):
        raise ValueError(f"rows 写 [起排, 末排]，从第 0 到第 {q.shape[1] - 1} 排，末排要大于起排")
    return q[column, rows[0] : rows[1] + 1]


def _groove(context, values):
    scene, name = context.scene, values["object"]
    obj = scene.objects.get(name)
    if obj is None or obj.type != "MESH":
        raise ValueError(f"没有叫 {name} 的网格")
    told = json.loads(values["lines"])
    if not isinstance(told, list) or not told or not all(isinstance(one, dict) for one in told):
        raise ValueError("lines 每条写 view 和 points，或 lock、column 和 rows，再写 wide 和 deep")
    seen, _ = look._calibrated(scene, need=any("lock" not in one for one in told))
    live.leave_edit(scene)
    where = live.place(scene)[1]
    world, faces = store.world(obj)
    points = (world - where.middle) * where.scale + store.MIDDLE
    normal = _normals(points, _triangles(faces))
    moved, thin = np.zeros_like(points), []
    along_net = any("lock" in one for one in told)
    if along_net:
        net = block._read(block._have(context, name), where)
        if net.thick or net.open:
            raise ValueError("沿网格压沟要在加厚和开口之前")
        piece = sprout.bodies(faces, len(points))
        depth = np.zeros(len(points))
    for i, one in enumerate(told, 1):
        wide, deep, start = one.get("wide"), one.get("deep"), one.get("start", 0)
        if not all(views._number(v) and v > 0 for v in (wide, deep)):
            unit_name = "头单位" if "lock" in one else "像素"
            raise ValueError(f"第 {i} 条线的 wide（半宽）和 deep（深度）要大于零，单位是{unit_name}")
        if not views._number(start) or not 0 <= start <= 1:
            raise ValueError(f"第 {i} 条线的 start 写 0 到 1，表示起头有多深")
        if "lock" in one:
            ids = _column(net, one)
            fall = valley(points, points[ids], wide, start, finite=True)
            depth = np.maximum(depth, np.where(piece == piece[ids[0]], fall, 0) * deep)
            continue
        view = seen.get(one.get("view"))
        if view is None:
            raise ValueError(f"第 {i} 条线的 view 没标定过；有：{'、'.join(seen)}")
        line = np.asarray(one.get("points", []), float)
        if line.ndim != 2 or line.shape[1] != 2 or len(line) < 2 or not np.isfinite(line).all():
            raise ValueError(f"第 {i} 条线至少写两个 [列, 行]，从发根写到分叉的地方")
        pixels, near = view.pixels(points), normal @ view.eye > 0.1
        # a valley needs a row of points at its bottom, or it cannot be seen
        u = np.linspace(0, len(line) - 1, 40)
        k = u.astype(int).clip(0, len(line) - 2)
        way = line[k] + (u - k)[:, None] * (line[k + 1] - line[k])
        gap = (
            np.linalg.norm(pixels[near][None] - way[:, None], axis=2).min(1)
            if near.any()
            else np.full(40, np.inf)
        )
        covered = np.mean(gap < wide / 2)
        if covered < 0.7:
            need = 2 * np.quantile(gap, 0.7, method="inverted_cdf")
            hint = f"半宽至少试 {int(need) + 1} 像素" if np.isfinite(need) else "图里看不到正面"
            thin.append(f"第 {i} 条（{covered:.0%} 的线旁有点，要到 70%，{hint}）")
            continue
        fall = valley(pixels, line, wide, start)
        moved -= normal * (np.where(near, fall, 0) * deep / view.scale)[:, None]
    if thin:
        raise ValueError(
            "这里点太稀，压不出沟：" + "、".join(thin) + "。先加密，或把沟写宽；也查线是不是画在这件头发上"
        )
    if along_net:
        moved -= normal * depth[:, None]
    m = np.array(obj.matrix_world)
    local = (world + moved / where.scale - m[:3, 3]) @ np.linalg.inv(m[:3, :3]).T
    store.put(obj.data, local)
    even.shade(obj.data)
    obj.data.update()
    most = float(np.linalg.norm(moved, axis=1).max())
    return Result(True, f"{name} 上压了 {len(told)} 条沟，最深 {most:.3f} 头单位", {"most": most})


# ---------------------------------------------------------------- one over another
def _hit(tree, start, way, most):
    at, _, face, far = tree.ray_cast(Vector(start), Vector(way), most)
    return None if at is None else (far, face)


def give_way(points, faces, lower, way, gap, most, tuck=0.0, passes=4):
    """How far every point of the upper piece goes along its `way` to lie `gap` above `lower` (points, triangles).

    Neighbours follow, so no single point sticks out. Points covered deeper than `most` stay: they are on the far side."""
    tri, pairs = _triangles(faces), _pairs(faces)
    below = BVHTree.FromPolygons(lower[0].tolist(), lower[1].tolist())
    up = points[:, 2]
    share = (up.max() - up) / max(np.ptp(up), 1e-9)
    free = np.ones(len(points)) if tuck <= 0 else store.ease((share / tuck).clip(0, 1))
    total = np.zeros(len(points))
    count = np.bincount(pairs.ravel(), minlength=len(points)).clip(1)
    for _ in range(passes):
        now = points + total[:, None] * way
        need = np.zeros(len(points))
        for i, p in enumerate(now):
            got = _hit(below, p + way[i] * most, -way[i], most + gap)
            if got:
                need[i] = most - got[0] + gap
        above = BVHTree.FromPolygons(now.tolist(), tri.tolist())
        for p, w in zip(lower[0], _ways(lower[0], way, points), strict=True):
            got = _hit(above, p, -w, most)
            if got:
                need[tri[got[1]]] = np.maximum(need[tri[got[1]]], got[0] + gap)
        need *= free
        if need.max() < gap * 0.05:
            break
        want = total + need
        soft = want.copy()
        for _ in range(12):
            mean = np.zeros(len(points))
            np.add.at(mean, pairs[:, 0], soft[pairs[:, 1]])
            np.add.at(mean, pairs[:, 1], soft[pairs[:, 0]])
            soft = np.maximum(want, mean / count * free)
        total = soft
    return total


def _ways(lower, way, points):
    """The way of the upper piece where a lower point is: the same for all, or outward from the middle."""
    if np.allclose(way, way[0]):
        return np.broadcast_to(way[0], lower.shape)
    out = lower - store.MIDDLE
    out[:, 2] = 0
    return unit(out)


def buried(points, faces, lower, way, most):
    """Share of the points of the upper piece that `lower` covers."""
    below = BVHTree.FromPolygons(lower[0].tolist(), lower[1].tolist())
    return float(
        np.mean([_hit(below, p + w * 1e-5, w, most) is not None for p, w in zip(points, way, strict=True)])
    )


def _layer(context, values):
    scene = context.scene
    text = values["order"]
    names = (
        json.loads(text)
        if text.lstrip().startswith("[")
        else [n.strip() for n in text.split(",") if n.strip()]
    )
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("order 从里到外写至少两件，不能重复")
    objects = [scene.objects.get(n) for n in names]
    if odd := [n for n, o in zip(names, objects, strict=True) if o is None or o.type != "MESH"]:
        raise ValueError(f"没有这些网格：{'、'.join(odd)}")
    keep = values["keep"]
    view = None
    if keep:
        seen, _ = look._calibrated(scene)
        if keep not in seen:
            raise ValueError(f"keep 写要保住轮廓的图；有：{'、'.join(seen)}")
        view = seen[keep]
    live.leave_edit(scene)
    where = live.place(scene)[1]
    rows, below = [], []
    for obj in objects:
        world, faces = store.world(obj)
        points = (world - where.middle) * where.scale + store.MIDDLE
        tri = _triangles(faces)
        if below:
            if view is not None:
                way = np.broadcast_to(view.eye, points.shape)
            else:
                way = points - store.MIDDLE
                way[:, 2] = 0
                way = unit(way)
            start = np.cumsum([0, *(len(p) for p, _ in below)])
            lower = (
                np.concatenate([p for p, _ in below]),
                np.concatenate([t + s for (_, t), s in zip(below, start[:-1], strict=True)]),
            )
            before = buried(points, faces, lower, way, values["most"])
            far = give_way(points, faces, lower, way, values["gap"], values["most"], values["tuck"])
            points = points + far[:, None] * way
            after = buried(points, faces, lower, way, values["most"])
            rows.append({"name": obj.name, "moved": float(far.max()), "before": before, "after": after})
            m = np.array(obj.matrix_world)
            world = (points - store.MIDDLE) / where.scale + where.middle
            store.put(obj.data, (world - m[:3, 3]) @ np.linalg.inv(m[:3, :3]).T)
            even.shade(obj.data)
            obj.data.update()
        below.append((points, tri))
    said = "；".join(
        f"{r['name']} 被盖住的点 {r['before']:.0%} → {r['after']:.0%}，最多挪 {r['moved']:.3f}" for r in rows
    )
    return Result(True, said + (f"。{keep} 里的轮廓没动" if keep else ""), {"pieces": rows})


REGISTRY.add(
    Operation(
        id="groom.groove",
        label="发片上压沟",
        description="Press the lines drawn inside a broad lock into it as valleys. A line runs from the root side to "
        "where the lock forks: shallow at first, deepest at its end. For lines that die inside a lock and for the run-up "
        "to a fork; a line between two locks is a cut or a layer. The mesh has to be dense enough, so press after "
        "the shape is right. With no drawing for this side, follow a column of a lock before thickening. "
        "Use head units there. Overlapping column grooves keep the greater depth.",
        params=(
            Param("object", "str", "哪件头发"),
            Param(
                "lines",
                "str",
                "JSON 数组。每条写 view、points（像素），或 lock、column、rows（[起排, 末排]，从 0 数）。"
                "wide 是半宽，deep 是最深处，画线用像素，沿网格用头单位。start 是起头占最深的几成，默认 0",
            ),
        ),
        run=_groove,
    )
)
REGISTRY.add(
    Operation(
        id="groom.layer",
        label="一层压一层",
        description="Hair on hair: names from the innermost out. Every piece gives way to those under it, its neighbours "
        "follow smoothly. With `keep` it only moves along the line of sight of that drawing, so the outline there stays. "
        "`tuck` leaves the top of a piece under the one below, as roots are. Says how much was covered before and after.",
        params=(
            Param("order", "str", "从里到外的名字，逗号分开；名字里有逗号就写 JSON 列表"),
            Param("keep", "str", "保住哪张图里的轮廓，如 front；空着就从头的中间往外让", default=""),
            Param("gap", "float", "两层之间留多少，头单位", default=0.02, min=0.0005, max=0.5),
            Param("most", "float", "最多让多远，再远的算背面，不管", default=0.6, min=0.01, max=5.0),
            Param("tuck", "float", "最上面几成允许埋着", default=0.0, min=0.0, max=0.9),
        ),
        run=_layer,
    )
)
