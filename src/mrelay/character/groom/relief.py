# SPDX-License-Identifier: GPL-3.0-only
"""What broad locks of finished hair have and a cut sheet lacks.

  groom.groove  a drawn line inside a lock becomes a valley that deepens towards the place where the lock forks
  groom.layer   hair lying on hair: the upper piece gives way along the line of sight, so its drawn outline stays

Both only move points. How many lines and layers there are comes from the drawing.
"""

from __future__ import annotations

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ...core.ops import REGISTRY, Operation, Param, Result
from . import author, block, even, live, look, store, views
from .guide import tree_of, unit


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


def _sheet(context, name):
    obj = block._have(context, name)
    head, where, seen = block._start(context)
    net = block._read(obj, where)
    if net.thick or net.open:
        raise ValueError("这一步要在 groom.finish 加厚、groom.open 开口之前做")
    return obj, net, head, where, seen


def _parts(net, names):
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError("locks 和 on 都写成发束名字的列表")
    return sorted({i for name in names for i in net.parts(name)})


# ---------------------------------------------------------------- valleys
def valley(pixels, line, wide, start=0.0):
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
        t = raw.clip(0, None if k == len(step) - 1 else 1)
        far = np.linalg.norm(pixels - line[k] - t[:, None] * step[k], axis=1)
        closer = far < best
        best[closer], along[closer] = far[closer], (before[k] + t * size[k])[closer] / before[-1]
    deep = start + (1 - start) * store.ease(along.clip(0, 1))
    return np.where(best < wide, (1 + np.cos(np.pi * (best / wide).clip(0, 1))) / 2, 0) * deep


def seam_valleys(net, locks, width, depth):
    """Follow the shared edges, fading out at the fork. Width is a fraction of each neighbour's columns."""
    p = net.points
    moved = np.zeros(len(p))
    seams = []
    for i in locks:
        j = net.beside(i)[1]
        end = net.joined(i)[1]
        if j not in locks or end < 2:
            continue
        seam = p[net.lines[i][-1, : end + 1]]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seam, axis=0), axis=1))]
        s /= max(s[-1], 1e-9)
        along = store.ease((s - 0.08) / 0.70) * store.ease((1 - s) / 0.18)
        for q in (net.lines[i][::-1], net.lines[j]):
            u = np.linspace(0, 1, len(q))
            cross = (1 + np.cos(np.pi * (u / width).clip(0, 1))) / 2
            np.maximum.at(moved, q[:, : end + 1], depth * cross[:, None] * along)
        seams.append([net.names[i], net.names[j]])
    if not moved.any():
        raise ValueError("选相邻且共边的束，分叉前至少要两排面，太少先用 groom.finish 加密")
    net.points = p - moved[:, None] * net._normals(p)
    return {"seams": seams, "most": float(moved.max())}


def _seams(context, values):
    spec = author._json(values["seams"], "seams", dict)
    width, depth = spec.get("width", 0.5), spec.get("depth")
    if (
        set(spec) - {"locks", "width", "depth"}
        or not views._number(width)
        or not 0 < width <= 1
        or not views._number(depth)
        or depth <= 0
    ):
        raise ValueError(
            "seams 写 locks（相邻的束名列表）、width（单侧占束宽的份额，大于 0 到 1）、depth（头单位，正数）"
        )
    obj, net, head, where, seen = _sheet(context, values["object"])
    result = seam_valleys(net, _parts(net, spec.get("locks")), width, depth)
    block._write(context, obj, net, head, where, seen)
    text = f"{obj.name} 沿共边压了 {len(result['seams'])} 条沟，最深 {result['most']:.3f} 头单位"
    return Result(True, text, result)


def _groove(context, values):
    if values.get("seams"):
        if values.get("lines"):
            raise ValueError("沿共边压沟写 seams，照图压沟写 lines，一次用一种")
        return _seams(context, values)
    if not values.get("lines"):
        raise ValueError("照图压沟写 lines，沿罩子共边压沟写 seams")
    scene, name = context.scene, values["object"]
    obj = scene.objects.get(name)
    if obj is None or obj.type != "MESH":
        raise ValueError(f"没有叫 {name} 的网格")
    seen, _ = look._calibrated(scene)
    told = author._json(values["lines"], "lines", list)
    if not told or not all(isinstance(line, dict) for line in told):
        raise ValueError(
            'lines 写 [{"view": "front", "points": [[列, 行], ...], "wide": 像素, "deep": 像素}]'
        )
    live.leave_edit(scene)
    where = live.place(scene)[1]
    world, faces = store.world(obj)
    points = (world - where.middle) * where.scale + store.MIDDLE
    normal = _normals(points, _triangles(faces))
    moved, thin = np.zeros_like(points), []
    for i, one in enumerate(told, 1):
        view = seen.get(one.get("view"))
        if view is None:
            raise ValueError(f"第 {i} 条线的 view 没标定过；有：{'、'.join(seen)}")
        line = np.asarray(one.get("points", []), float)
        if line.ndim != 2 or line.shape[1] != 2 or len(line) < 2:
            raise ValueError(f"第 {i} 条线至少写两个 [列, 行]，从发根写到分叉的地方")
        wide, deep = float(one.get("wide", 0)), float(one.get("deep", 0))
        if wide <= 0 or deep <= 0:
            raise ValueError(f"第 {i} 条线要写 wide（沟的半宽）和 deep（最深处），都是像素")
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
        fall = valley(pixels, line, wide, float(one.get("start", 0)))
        moved -= normal * (np.where(near, fall, 0) * deep / view.scale)[:, None]
    if thin:
        raise ValueError(
            "这里点太稀，压不出沟：" + "、".join(thin) + "。先加密，或把沟写宽；也查线是不是画在这件头发上"
        )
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


def _floors(trees, samples, eye, gap, most):
    """Along a fixed view ray the support height never changes. Cast just once, even for coarse faces."""
    floor = np.full(len(samples), -np.inf)
    direction = (-eye).tolist()
    for i, start in enumerate(samples + most * eye):
        for tree in trees:
            hit = tree.ray_cast(start.tolist(), direction, 2 * most)
            if hit[0] is not None:
                floor[i] = max(floor[i], most - hit[3] + gap)
    return floor


def settle(net, locks, trees, eye, gap, most):
    """Relax depth between the pins. A high edge midpoint or face centre lifts only its free corners.
    Report any clearance the pins and the travel limit make impossible."""
    p = net.points
    cells = block._cells(net, locks)
    ids, edges = np.unique(cells), _pairs(cells)
    free = np.zeros(len(p), bool)
    free[ids] = True
    for i, q in enumerate(net.lines):
        if i not in locks:
            free[q] = False
        free[q[:, [0, -1]]] = False
        end = net.joined(i)[1]
        if end >= 0:
            free[q[-1, end]] = False

    z = p @ eye
    need = _floors(trees, p[ids], eye, gap, most)
    low, high = z - most, z + most
    low[ids] = np.maximum(low[ids], z[ids] + need)
    high[~free] = low[~free] = z[~free]
    target = z.copy()
    hit = ids[np.isfinite(need)]
    target[hit] = low[hit]
    limits = []
    for corners in (edges, cells):
        mid = p[corners].mean(1)
        floor = mid @ eye + _floors(trees, mid, eye, gap, most)
        movable = free[corners].mean(1)
        limits.append((corners, floor, np.where(movable > 0, movable, 1)))

    # Short edges have more say in the slope. Where the ray misses, keep the drawn depth as the target.
    a, b = np.vstack([edges, edges[:, ::-1]]).T
    weight = 1 / np.linalg.norm(p[a] - p[b], axis=1).clip(1e-3)
    total = np.bincount(a, weight, len(p)).clip(1e-9)
    x = z.copy()
    for _ in range(60):
        mean = np.bincount(a, x[b] * weight, len(p)) / total
        x = (0.5 * x + 0.38 * mean + 0.05 * z + 0.07 * target).clip(low, high)
        for corners, floor, movable in limits:
            bump = np.zeros(len(p))
            np.maximum.at(bump, corners, ((floor - x[corners].mean(1)) / movable)[:, None])
            x = np.minimum(high, x + bump)
    move = x - z
    net.points = p + np.outer(move, eye)
    checks = [(ids[:, None], need - move[ids])]
    checks.extend((q, floor - x[q].mean(1)) for q, floor, _ in limits)
    corners, short = max(checks, key=lambda check: check[1].max())
    result = {
        "inward": float(-move.min()),
        "outward": float(move.max()),
        "short": sum(int((d > 1e-4).sum()) for _, d in checks),
        "missing": float(short.max(initial=0)),
    }
    if result["short"]:
        worst = corners[short.argmax()]
        result["point"] = net.points[worst].mean(0)
        result["fixed"] = not free[worst].any()
    return result


def _drape(context, objects, view, values):
    if view is None or values["tuck"]:
        raise ValueError("贴合时用 keep 指定视图，根和叉口自动固定，去掉 tuck")
    spec = author._json(values["drape"], "drape", dict)
    if (
        not spec.get("locks")
        or set(spec) - {"locks", "on", "reverse"}
        or type(spec.get("reverse", False)) is not bool
    ):
        raise ValueError('drape 写 {"locks":["要贴的束"], "on":["同片的下层束"]}，从反面贴可加 reverse=true')
    obj, net, head, where, seen = _sheet(context, objects[-1].name)
    locks, lower = _parts(net, spec["locks"]), _parts(net, spec.get("on", []))
    if set(locks) & set(lower):
        raise ValueError("同一束不能既是上层又是下层，检查 locks 和 on")
    trees = [t for t in (head.tree, head.body) if t is not None]
    for support in objects[:-1]:
        world, faces = store.skin(support)
        trees.append(tree_of((world - where.middle) * where.scale + store.MIDDLE, faces))
    if lower:
        trees.append(tree_of(net.points, block._cells(net, lower)))
    eye = -view.eye if spec.get("reverse") else view.eye
    result = settle(net, locks, trees, eye, values["gap"], values["most"])
    block._write(context, obj, net, head, where, seen)
    text = (
        f"{obj.name} 贴了 {len(locks)} 束，往里最多 {result['inward']:.3f}，往外最多 {result['outward']:.3f}"
    )
    if result["short"]:
        result["at"] = view.pixels(result.pop("point")).round(1).tolist()
        why = "这里固定了，查根、尖或叉口" if result["fixed"] else "查 most 和附近的固定点"
        text += (
            f"。{result['short']} 处间距不够，最多差 {result['missing']:.3f}，{why}。"
            f"用 groom.sight 查 {values['keep']} 图的 {result['at']}"
        )
    return Result(True, text, result)


def _layer(context, values):
    scene = context.scene
    text = values["order"]
    names = (
        author._json(text, "order", list)
        if text.lstrip().startswith("[")
        else [n.strip() for n in text.split(",") if n.strip()]
    )
    if not all(isinstance(n, str) and n.strip() for n in names):
        raise ValueError("order 里每一项都写网格名字")
    if values.get("drape") and (not names or len(set(names)) != len(names)):
        raise ValueError("order 最后写要贴合的罩子，前面可加支撑它的网格，不能重复")
    if not values.get("drape") and (len(names) < 2 or len(set(names)) != len(names)):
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
    if values.get("drape"):
        return _drape(context, objects, view, values)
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
        "the shape is right. Lines need groom.views. For a hood without a drawing of that side, use seams "
        "instead to follow shared edges before thickening, leaving the root and fork in place.",
        params=(
            Param("object", "str", "哪件头发"),
            Param(
                "lines",
                "str",
                'JSON：[{"view": "front", "points": [[列, 行], ...], "wide": 半宽像素, "deep": 最深像素, "start": 起头占最深的几成，默认 0}]',
                default="",
            ),
            Param(
                "seams",
                "str",
                '加厚前沿共边压沟，如 {"locks":["甲","乙"],"width":0.5,"depth":0.04}。宽度按每侧的束宽算，深度用头单位',
                default="",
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
        "`tuck` leaves the top of a piece under the one below, as roots are. With drape, before thickening, relax "
        "only the named locks of the last sheet onto the head, body, earlier meshes and optional same-sheet locks. "
        "Set gap for the future thickness. Roots, tips, forks and the projection in keep stay fixed.",
        params=(
            Param("order", "str", "从里到外的名字，逗号分开；名字里有逗号就写 JSON 列表"),
            Param("keep", "str", "保住哪张图里的轮廓，如 front；空着就从头的中间往外让", default=""),
            Param("gap", "float", "两层之间留多少，头单位", default=0.02, min=0.0005, max=0.5),
            Param("most", "float", "最多让多远，再远的算背面，不管", default=0.6, min=0.01, max=5.0),
            Param(
                "drape",
                "str",
                '加厚前贴合，如 {"locks":["外束"],"on":["同片里束"]}。order 末尾是罩子，头和身体自动算。须写 keep，反面加 reverse=true',
                default="",
            ),
            Param("tuck", "float", "最上面几成允许埋着", default=0.0, min=0.0, max=0.9),
        ),
        run=_layer,
    )
)
