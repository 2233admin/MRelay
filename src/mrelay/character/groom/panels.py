# SPDX-License-Identifier: GPL-3.0-only
"""An outline in two drawings. Each row gives both edges, so neither taper nor depth needs guessing."""

from __future__ import annotations

import numpy as np

from . import author, block, hood, live, store, views
from .guide import unit

_CLEAR = 0.05  # of a head unit, between the skin and a sheet whose depth nobody drew


def _stations(rows):
    """Centre, then signed spans in both pictures and optional rise from left to right."""
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError("stations 至少画两排")
    result = []
    for i, row in enumerate(rows):
        if not isinstance(row, list) or not all(views._number(x) for x in row):
            raise ValueError("stations 每排只写数字")
        if len(row) == 3 and i == len(rows) - 1:
            result.append(row)
            continue
        if len(row) not in (5, 6):
            raise ValueError(
                "stations 每排写两列、一行、两张图的有向宽度，可再写两边的行差。尖上只写两列一行"
            )
        p = np.array(row[:3], float)
        half = np.array([*row[3:5], row[5] if len(row) == 6 else 0]) / 2
        result.append([*(p - half), *(p + half)])
    return result


def _mirror(net, spec):
    if not isinstance(spec, dict):
        raise ValueError('mirror 写成 {"suffix":"镜","join":3}，join 可不写')
    suffix = spec.get("suffix", "镜")
    join = spec.get("join", -1)
    if not isinstance(suffix, str) or not suffix.strip():
        raise ValueError("suffix 是镜像一侧的名字后缀，不能为空")
    if type(join) is not int or join == 0 or join < -1 or join >= net.lines[-1].shape[1]:
        raise ValueError("mirror 的 join 写最后一束在哪一排与镜像分开，从 1 数，分开写 -1")
    reflected = net.points.copy()
    reflected[:, 0] = 2 * store.MIDDLE[0] - reflected[:, 0]
    last = len(net.lines) - 1
    extra = [q[::-1] + len(net.points) for q in reversed(net.lines)]
    for name in net.names[::-1]:
        root, dot, tail = name.rpartition(".")
        other = root + suffix + dot + tail if dot and tail.isdigit() else name + suffix
        if other in net.names:
            raise ValueError(f"镜像出来的 {other} 重名了，换个 suffix")
        net.names.append(other)
    net.lines.extend(extra)
    net.points = np.concatenate([net.points, reflected])
    if join > 0:
        net.zip(last, join)
        net.tidy()


def _strip(first, second, rows, columns, bow=None):
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError("从根到尖至少画两排")
    for i, row in enumerate(rows):
        if (
            not isinstance(row, list)
            or len(row) not in ((3, 6) if i == len(rows) - 1 else (6,))
            or not all(views._number(x) for x in row)
        ):
            raise ValueError(
                "一排写左右两点，每点是两张图的列和第一张图的行，一共六个数；最后一排可以只写尖上一个点"
            )
    tip = len(rows[-1]) == 3
    edges = views.paired(first, second, np.array(rows[:-1] if tip else rows).reshape(-1, 2, 3))
    if np.any(np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1) < 1e-6):
        raise ValueError("左右两点重合了，发尖只写一个点")
    if tip:
        end = views.paired(first, second, rows[-1])
        off = unit(edges[-1, 1] - edges[-1, 0]) * block.TIP
        edges = np.concatenate([edges, [[end - off, end + off]]])
    if bow is not None and (
        not isinstance(bow, list) or len(bow) != len(rows) or not all(views._number(x) for x in bow)
    ):
        raise ValueError("bow 每排写一个数，表示中间鼓起来多少像素")
    return _sheet(edges, columns, None if bow is None else np.asarray(bow) / first.scale)


def _sheet(edges, columns, height=None):
    """Columns of points between two edges, the middle raised by `height`."""
    left, right = edges[:, 0], edges[:, 1]
    across = right - left
    normal = unit(np.cross(np.gradient(edges.mean(1), axis=0), across))
    if height is None:
        height = np.linalg.norm(across, axis=1) * 0.13
    t = np.asarray(columns)[:, None, None]
    return left + t * across + 4 * t * (1 - t) * normal * height[:, None]


def _fall(view, pixels, skin, back):
    """How far towards the eye hair lies over these pixels, from its root down: on the skin where there is some, and never
    nearer to the middle again than it has been, as hair that hangs from the head does not swing in under it."""
    sign, far, out = -1.0 if back else 1.0, 20.0, []
    for p in view.plane(pixels):
        best = np.nan
        for tree in skin:
            hit = tree.ray_cast((p + sign * far * view.eye).tolist(), (-sign * view.eye).tolist(), 2 * far)
            if hit[0] is not None:
                best = np.nanmax([best, sign * float((np.array(hit[0]) - store.MIDDLE) @ view.eye)])
        out.append(best)
    out = np.array(out)
    if np.isnan(out).all():
        return None
    out[: np.flatnonzero(~np.isnan(out))[0]] = 0.0  # a root above the outline of the head stands on top of it
    out = np.maximum.accumulate(np.where(np.isnan(out), -np.inf, out))
    soft = out.copy()
    for _ in range(12):
        soft[1:-1] = (soft[:-2] + 2 * soft[1:-1] + soft[2:]) / 4
    return np.maximum(soft, out) + _CLEAR


def _stroke(view, name, spec, skin):
    """One line down the middle of a lock in the only drawing there is; how deep it lies follows from the body."""
    told, back = spec["stroke"], spec.get("lie", "back") == "back"
    if spec.get("lie", "back") not in ("front", "back"):
        raise ValueError(f"{name} 的 lie 写 front 垂在身前，或 back 垂在身后")
    if (
        not isinstance(told, list)
        or len(told) < 2
        or not all(isinstance(q, list) and len(q) in (3, 4) and all(map(views._number, q)) for q in told)
        or any(q[2] < 0 for q in told)
    ):
        raise ValueError(
            f"{name} 的 stroke 从根到尖至少两点，每点 [列, 行, 宽]，可再写比贴着身体远出多少像素"
        )
    rows = spec.get("rows", 10)
    if type(rows) is not int or not 3 <= rows <= 64:
        raise ValueError(f"{name} 的 rows 写 3 到 64")
    q = np.array([[*p, 0.0][:4] for p in told], float)
    round_ = np.vstack([2 * q[0] - q[1], q, 2 * q[-1] - q[-2]])  # a smooth curve through what was drawn
    t = np.linspace(0, 1, 24, endpoint=False)[:, None]
    fine = [
        0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3)
        for a, b, c, d in zip(round_, round_[1:], round_[2:], round_[3:], strict=False)
    ]
    fine = np.vstack([*fine, q[-1:]])
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fine[:, :2], axis=0), axis=1))]
    if run[-1] < 1e-6:
        raise ValueError(f"{name} 的 stroke 几个点重合了")
    even = np.linspace(0, 1, 121)
    fine = np.stack([np.interp(even * run[-1], run, c) for c in fine.T], 1)
    way = np.gradient(fine[:, :2], axis=0)
    way /= np.maximum(np.linalg.norm(way, axis=1), 1e-9)[:, None]
    half = np.maximum(fine[:, 2:3], 2 * block.TIP * view.scale) / 2 * np.stack([-way[:, 1], way[:, 0]], 1)
    middle = _fall(view, fine[:, :2], skin, back)
    middle = np.zeros(len(fine)) if middle is None else middle
    t, out = np.linspace(0, 1, rows), []
    at = t - 0.6 * np.sin(2 * np.pi * t) / (
        2 * np.pi
    )  # closer together over the crown and where the tip bends
    for side in (half, -half) if back else (-half, half):  # from left to right for who looks at its outside
        pixels = fine[:, :2] - side
        deep = _fall(view, pixels, skin, back)
        deep = (
            middle
            if deep is None
            else np.clip(deep, middle - np.linalg.norm(half, axis=1) / view.scale, middle)
        )
        deep = deep + fine[:, 3] / view.scale
        edge = view.plane(pixels) + (-1 if back else 1) * deep[:, None] * view.eye
        out.append(np.stack([np.interp(at, even, c) for c in edge.T], 1))
    return np.stack(out, 1)


def outline(seen, told, skin=()):
    locks = told.get("locks")
    if not isinstance(locks, dict) or not locks:
        raise ValueError("panels 里要有 locks，每束写 body 里的左右两条边")
    kinds = ("body", "stations", "stroke")
    if all(isinstance(s, dict) and "stroke" in s for s in locks.values()):  # one drawing is enough
        name = next(iter(told.get("views") or seen), None)
        if name not in seen:
            raise ValueError(f"没有标定过 {name}，先用 groom.views")
        first, second = seen[name], None
    else:
        first, second = views.pair(seen, told.get("views"))
    names, lines, pieces, joins = [], [], [], []
    count = 0
    for name, spec in locks.items():
        if not name.strip() or not isinstance(spec, dict) or sum(k in spec for k in kinds) != 1:
            raise ValueError(f"{name} 要写名字，body、stations、stroke 选一种")
        drawn = _stroke(first, name, spec, skin) if "stroke" in spec else None
        if drawn is not None and spec.get("branches"):
            raise ValueError(f"{name} 用 stroke 画，分叉就另写一束，用 join 和它连着")
        rows = None if drawn is not None else spec["body"] if "body" in spec else _stations(spec["stations"])
        branches = spec.get("branches", [])
        if not isinstance(branches, list):
            raise ValueError(f"{name} 的 branches 是每个尖各画几排")
        many = max(len(branches), 1)
        cols = spec.get("columns", 2)
        join = spec.get("join", -1)
        if type(cols) is not int or not 1 <= cols <= 64 or type(join) is not int or join == 0 or join < -1:
            raise ValueError(
                f"{name} 的 columns 写 1 到 64，join 写与上一束共用到第几排（从 0 数，至少一条边），分开写 -1"
            )
        bounds = np.linspace(0, 1, many + 1)
        if many > 1 and "split" in spec:
            cut = spec["split"]
            cut = cut if isinstance(cut, list) else [cut]
            if (
                len(cut) != many - 1
                or not all(views._number(x) for x in cut)
                or min(np.diff([0, *cut, 1])) <= 0
            ):
                raise ValueError(f"{name} 有 {many} 股，split 按顺序写 {many - 1} 个介于 0 和 1 之间的分界")
            bounds[1:-1] = cut
        across = np.interp(np.arange(many * cols + 1) / cols, np.arange(many + 1), bounds)
        body = (
            _strip(first, second, rows, across, spec.get("bow")) if drawn is None else _sheet(drawn, across)
        )
        if branches and len(rows[-1]) == 3:
            raise ValueError(f"{name} 分叉前的末排也要画宽度")
        for k, branch in enumerate(branches or [None]):
            title = name if many == 1 else f"{name}.{k + 1}"
            if title in names:
                raise ValueError(f"{title} 重名了")
            part = body[k * cols : (k + 1) * cols + 1]
            if branches:
                end = _strip(first, second, branch, np.linspace(0, 1, cols + 1))
                part = np.concatenate([part, end], axis=1)
            joins.append(body.shape[1] - 1 if k else join)
            names.append(title)
            lines.append(np.arange(part.size // 3).reshape(part.shape[:2]) + count)
            count += part.size // 3
            pieces.append(part.reshape(-1, 3))
    net = block.Net(names, lines, np.concatenate(pieces), outlined=True, round=0)
    if "shoulder" in told:
        if told["shoulder"] not in ("front", "back"):
            raise ValueError("shoulder 写 front 让头发垂在肩前，或 back 垂在背后")
        net.shoulder = told["shoulder"]
    if "protect" in told:
        view = told["protect"]
        if view not in (told.get("views") or [view]) or view not in seen:
            raise ValueError("protect 写要保住轮廓的视图，须在 views 里")
        net.eye = seen[view].eye.tolist()
    for i, n in enumerate(joins):
        if n > 0:
            if len(lines) < 2 or n >= min(lines[i - 1].shape[1], lines[i].shape[1]):
                raise ValueError(f"{names[i]} 的 join 超过了相邻两束能共用的排数")
            net.zip((i - 1) % len(lines), n)
    net.tidy()
    if "mirror" in told:
        if joins[0] > 0:
            raise ValueError("镜像前先把第一束和最后一束分开，第一束不写 join")
        _mirror(net, told["mirror"])
    return net


def draw(context, values):
    if any(values.get(k) for k in ("locks", "values", "remove")):
        raise ValueError("panels 整张重画，不能再一起写 locks、values 或 remove")
    head, where, seen = block._start(context)
    net = outline(seen, author._json(values["panels"], "panels", dict), block._skin(head))
    block._kept_out(net, head)
    name = "Hair." + (values.get("group") or "罩子")
    obj = context.scene.objects.get(name)
    if obj is not None and (block.KEY not in obj or live.RULER in obj or author.MINE in obj):
        raise ValueError(f"已经有一个叫 {name} 的物体，换个名字")
    ruler = []
    for old in author._names(values.get("form") or ""):
        other = context.scene.objects.get(old)
        if other is None or other == obj or not store.is_hair(other):
            raise ValueError(f"{old} 不是另一件头发，不能当大形")
        ruler.append(other)
    with hood._aside(ruler):
        obj = obj or author._object(context, name)
        said = block._write(context, obj, net, head, where, seen)
    return block._shown(
        context, values, "沿两张图的边画好了，可以接着用 groom.cut 剪开", obj, net, said, seen
    )
