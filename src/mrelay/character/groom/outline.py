# SPDX-License-Identifier: GPL-3.0-only
"""Fit coarse hair sheets together. A sewn vertex has one unknown even across a fork.
A drawing constrains two directions, overlap constrains the third only where the gap is too small.
"""

from __future__ import annotations

import numpy as np
from mathutils.bvhtree import BVHTree

from ...core.ops import REGISTRY, Operation, Param, Result
from . import author, block, look, relief, views


class _System:
    """Sparse weighted least squares, with the last rows one-sided (A x >= b)."""

    def __init__(self):
        self.rows, self.cols, self.a, self.b = [], [], [], []

    def add(self, ids, weights, axis, goal, strength):
        """One equation per sample, relating one or more points along a direction."""
        row = np.broadcast_to(np.arange(len(goal)) + len(self.b), (len(ids), len(goal))).T
        scale = np.broadcast_to(np.sqrt(strength), len(goal))
        for j, d in enumerate(axis):
            if abs(d) < 1e-9:
                continue
            self.rows.append(row.ravel())
            self.cols.append((3 * np.column_stack(ids) + j).ravel())
            self.a.append((d * np.broadcast_to(np.column_stack(weights), row.shape) * scale[:, None]).ravel())
        self.b.extend(goal * scale)

    def solve(self, at, split):
        row, col, a = map(np.concatenate, (self.rows, self.cols, self.a))
        b = np.array(self.b)
        x = at.ravel()
        # Absolute row sums give a diagonal upper bound on A.T A even as contacts switch on and off.
        bound = np.bincount(col, np.abs(a) * np.bincount(row, np.abs(a))[row])
        z = x
        for i in range(100):
            r = np.bincount(row, a * z[col]) - b
            r[split:] = np.minimum(r[split:], 0)
            y = z - np.bincount(col, a * r[row]) / bound
            z = y + i / (i + 3) * (y - x)
            x = y
        return x.reshape(-1, 3)


def _even(system, p, lines):
    """Keep displacements small, close across short edges and smooth along both axes of each strip."""

    def keep(ids, weights, goal, strength):
        for axis in np.eye(3):
            system.add(ids, weights, axis, goal @ axis, strength)

    keep([np.arange(len(p))], [1], p, 0.2)
    for strips in (lines, [q.T for q in lines]):
        pairs = np.concatenate([np.stack([q[:-1], q[1:]], -1).reshape(-1, 2) for q in strips])
        i, j = np.unique(pairs, axis=0).T
        length = np.linalg.norm(p[i] - p[j], axis=1)
        keep([i, j], [1, -1], p[i] - p[j], np.clip(0.055 / (length + 0.004), 0.2, 6))
        three = np.concatenate([np.stack([q[:-2], q[1:-1], q[2:]], -1).reshape(-1, 3) for q in strips])
        if len(three):
            i, j, k = three.T
            prev = np.linalg.norm(p[i] - p[j], axis=1)
            post = np.linalg.norm(p[k] - p[j], axis=1)
            f = (post + 0.005) / (prev + post + 0.01)
            delta = f[:, None] * p[i] + (1 - f)[:, None] * p[k] - p[j]
            keep([i, j, k], [f, -np.ones_like(f), 1 - f], delta, 3.6)


def _contacts(p, top, under, eye, gap, reach):
    """Sample both meshes. Opposite triangle barycentrics distribute the reaction, except at sewn seams."""
    for src, dst, sign in ((top, under, 1), (under, top, -1)):
        tree = BVHTree.FromPolygons(p.tolist(), dst.tolist(), all_triangles=True)
        hits = []
        for i in np.setdiff1d(src, dst):
            hit, _, j, _ = tree.ray_cast(p[i] + sign * reach * eye, -sign * eye, reach * 2)
            if hit is None:
                continue
            a, b, c = dst[j]
            ab, ac, v = p[b] - p[a], p[c] - p[a], np.array(hit) - p[a]
            n = np.cross(ab, ac)
            if n @ n < 1e-16:
                continue
            u, w = np.cross(v, ac) @ n / (n @ n), np.cross(ab, v) @ n / (n @ n)
            hits.append((i, a, b, c, sign, sign * (u + w - 1), -sign * u, -sign * w))
        if hits:
            h = np.array(hits).T
            yield h[:4].astype(int), h[4:], eye, np.full(len(hits), gap)


def _solve(p, lines, targets, layers):
    x = p.copy()
    tips = [q[:, -1] for q in lines if np.linalg.norm(p[q[0, -1]] - p[q[-1, -1]]) <= block.TIP * 2.1]
    for _ in range(5 if layers else 1):
        system = _System()
        _even(system, p, lines)
        for view, ids, pixels, weight in targets:
            goal = view.plane(pixels)
            for axis in (view.right, np.array([0, 0, 1])):
                system.add([ids], [1], axis, goal @ axis, weight)
        split = len(system.b)
        for layer in layers:
            for contact in _contacts(x, *layer):
                system.add(*contact, 7)
        x = system.solve(x, split)
        for ids in tips:
            x[ids] = p[ids] + (x[ids] - p[ids]).mean(0)
    return x


def _edge(s, lines):
    name, lock = s["object"], s.get("lock")
    if not isinstance(lock, str) or lock not in lines[name]:
        raise ValueError(f"{name} 的 lock 写一束的全名，分叉后要带编号。现有：{'、'.join(lines[name])}")
    q = lines[name][lock]
    column, row = s.get("column"), s.get("row", 0)
    if type(column) is not int or not -len(q) <= column < len(q):
        raise ValueError(f"{lock} 的 column 从 0 到 {len(q) - 1}，右边也可以写 -1")
    if type(row) is not int or not 0 <= row < q.shape[1]:
        raise ValueError(f"{lock} 的 row 从 0 到 {q.shape[1] - 1}")
    return q[column, row:]


def _targets(strokes, lines, seen):
    result = []
    for s in strokes:
        ids = _edge(s, lines)
        lock = s["lock"]
        points = s.get("points")
        if (
            not isinstance(points, list)
            or not points
            or any(
                not isinstance(pt, list) or len(pt) != 2 or not all(views._number(x) for x in pt)
                for pt in points
            )
        ):
            raise ValueError(f"{lock} 的 points 每排写一个 [列, 行]，单位是像素")
        if len(points) > len(ids):
            raise ValueError(f"{lock} 从第 {s.get('row', 0)} 排起一排一个点，最多写 {len(ids)} 个")
        weight = s.get("weight", 2)
        if not views._number(weight) or weight <= 0:
            raise ValueError(f"{lock} 的 weight 要大于零")
        result.append((seen[s["view"]], ids[: len(points)], np.asarray(points), weight))
    return result


def _layers(told, nets, lines, seen):
    def triangles(path):
        name, *locks = path
        net = nets[name]
        strips = [lines[name][net.names[i]] for lock in locks or net.names for i in net.parts(lock)]
        return relief._triangles(
            np.concatenate(
                [
                    np.stack([q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]], -1).reshape(-1, 4)
                    for q in strips
                ]
            )
        )

    layers = []
    for s in told:
        gap, reach = s.get("gap"), s.get("reach", 0.35)
        if not views._number(gap) or not views._number(reach) or not 0 <= gap < reach:
            raise ValueError("层间距 gap 从零起，要小于查找深度 reach，都是头单位")
        over, under = triangles(s["over"]), triangles(s["under"])
        if len(np.intersect1d(over, under)) and np.isin(over, under).all(axis=1).any():
            raise ValueError("一束不能压在自己上面，分开写 over 和 under")
        layers.append((over, under, seen[s["view"]].eye, gap, reach))
    return layers


def _deviations(before, after, strokes, targets):
    report = {}
    for s, (view, ids, pixels, _) in zip(strokes, targets, strict=True):
        old, now = (np.linalg.norm(view.pixels(p[ids]) - pixels, axis=1) for p in (before, after))
        row = report.setdefault(s["view"], dict(n=0, before=0.0, after=0.0, worst=-1.0))
        row["n"] += len(ids)
        row["before"] += float(old.sum())
        row["after"] += float(now.sum())
        if now.max() > row["worst"]:
            i = int(now.argmax())
            row.update(
                worst=float(now[i]),
                object=s["object"],
                lock=s["lock"],
                column=s["column"],
                row=s.get("row", 0) + i,
                target=pixels[i].tolist(),
                actual=view.pixels(after[ids[i]]).round(2).tolist(),
            )
    for row in report.values():
        for key in ("before", "after"):
            row[key] = round(row[key] / row["n"], 2)
        row["worst"] = round(row["worst"], 2)
    return report


def _spacing(after, layers, told, seen):
    """Locate each shortfall on its own drawing, in the same coordinates as groom.sight."""
    rows, worst = [], 0.0
    for layer, order in zip(layers, told, strict=True):
        view = seen[order["view"]]
        places, contacts = [], 0
        for ids, weights, axis, gap in _contacts(after, *layer):
            contacts += len(gap)
            actual = np.sum((after[ids] @ axis) * weights, axis=0)
            missing = gap - actual
            worst = max(worst, float(missing.max()))
            for i in np.flatnonzero(missing > 1e-5):
                at = view.pixels(after[ids[0, i]]).round(2).tolist()
                places.append(dict(at=at, actual=round(float(actual[i]), 5)))
        places.sort(key=lambda p: p["actual"])
        rows.append(dict(order, contacts=contacts, places=places))
    return dict(
        layers=rows,
        contacts=sum(r["contacts"] for r in rows),
        short=sum(len(r["places"]) for r in rows),
        worst_gap=round(worst, 5),
    )


def _outline(context, values):
    head, where, seen = block._start(context)
    strokes = author._json(values["lines"], "lines", list)
    told = author._json(values.get("layers") or "[]", "layers", list)
    if not strokes:
        raise ValueError("lines 至少写一条发束边线")
    available = look.unheld(context.scene, seen)
    for s in strokes + told:
        if not isinstance(s, dict) or not isinstance(s.get("view"), str) or s["view"] not in available:
            raise ValueError(
                f"view 写标定过且没留作验收的视图。可用：{'、'.join(available) or '无，先用 groom.views 标定'}"
            )
    paths = [[s.get("object")] for s in strokes] + [s.get(key) for s in told for key in ("over", "under")]
    if any(
        not isinstance(path, list) or not path or not all(isinstance(k, str) and k for k in path)
        for path in paths
    ):
        raise ValueError('边线写 object，层次的 over 和 under 写 ["物体名", "束名", ...]，省略束名就是整件')
    objects = {n: block._have(context, n) for n in dict.fromkeys(path[0] for path in paths)}
    nets = {n: block._read(obj, where) for n, obj in objects.items()}
    lines, offset = {}, 0
    for name, net in nets.items():
        if net.open or net.thick:
            raise ValueError(f"{name} 已经开口或加厚了，先在粗网上贴线，再加厚、开口")
        lines[name] = {k: q + offset for k, q in zip(net.names, net.lines, strict=True)}
        offset += len(net.points)
    before = np.vstack([net.points for net in nets.values()])
    if values.get("project"):
        projected = [
            dict(s, points=seen[s["view"]].pixels(before[_edge(s, lines)]).round(2).tolist()) for s in strokes
        ]
        return Result(
            True, "已列出各排在图上的位置，粗网没动。按画改 lines 里的 points 再贴线", {"lines": projected}
        )
    targets, layers = _targets(strokes, lines, seen), _layers(told, nets, lines, seen)
    solved = _solve(before, [q for group in lines.values() for q in group.values()], targets, layers)
    offset = 0
    for net in nets.values():
        net.points = solved[offset : offset + len(net.points)]
        block._kept_out(net, head)
        offset += len(net.points)
    report = dict(points=len(before), views=_deviations(before, solved, strokes, targets))
    report.update(_spacing(solved, layers, told, seen))
    for name, obj in objects.items():
        block._write(context, obj, nets[name], head, where, seen)
    text = "；".join(
        f"{v} 平均偏差 {r['before']} → {r['after']} 像素，最远 {r['lock']} 第 {r['row']} 排差 {r['worst']}"
        for v, r in report["views"].items()
    )
    text += f"。层间距不足 {report['short']}/{report['contacts']} 处"
    if report["short"]:
        text += f"，最多差 {report['worst_gap']} 头单位。位置看 layers 里的 places"
    return Result(True, f"一起贴了 {len(nets)} 件。{text}", report)


REGISTRY.add(
    Operation(
        id="groom.outline",
        label="整头一起贴线",
        description="开口、加密和加厚前，把几件粗网一起贴到各张图。共边一起走，尽量保住层次和线的顺滑，报每张图还差多少。",
        params=(
            Param(
                "lines",
                "str",
                "JSON 数组，每条写 object、lock、view、column（左 0 右 -1）、row（起排，默认 0）、points（每排一个 [列,行]）、weight（默认 2）",
                required=True,
            ),
            Param(
                "layers",
                "str",
                "JSON 数组，每条写 view、over 和 under（[物体名, 束名, ...]）、gap（层间距，头单位）、reach（查多远，默认 0.35）",
            ),
            Param(
                "project",
                "bool",
                "只查位置。lines 省略 points，返回从 row 到末排的原图坐标，不改网",
                default=False,
            ),
        ),
        run=_outline,
    )
)
