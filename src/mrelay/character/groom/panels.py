# SPDX-License-Identifier: GPL-3.0-only
"""An outline in two drawings. Each row gives both edges, so neither taper nor depth needs guessing."""

from __future__ import annotations

import numpy as np

from . import author, block, hood, live, store, views
from .guide import unit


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
    left, right = edges[:, 0], edges[:, 1]
    across = right - left
    normal = unit(np.cross(np.gradient(edges.mean(1), axis=0), across))
    if bow is None:
        height = np.linalg.norm(across, axis=1) * 0.13
    else:
        if not isinstance(bow, list) or len(bow) != len(rows) or not all(views._number(x) for x in bow):
            raise ValueError("bow 每排写一个数，表示中间鼓起来多少像素")
        height = np.asarray(bow) / first.scale
    t = np.asarray(columns)[:, None, None]
    return left + t * across + 4 * t * (1 - t) * normal * height[:, None]


def outline(seen, told):
    first, second = views.pair(seen, told.get("views"))
    locks = told.get("locks")
    if not isinstance(locks, dict) or not locks:
        raise ValueError("panels 里要有 locks，每束写 body 里的左右两条边")
    names, lines, pieces, joins = [], [], [], []
    count = 0
    for name, spec in locks.items():
        if not name.strip() or not isinstance(spec, dict) or ("body" in spec) == ("stations" in spec):
            raise ValueError(f"{name} 要写名字，body 和 stations 选一种")
        rows = spec["body"] if "body" in spec else _stations(spec["stations"])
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
        body = _strip(first, second, rows, across, spec.get("bow"))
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
        if view not in told["views"]:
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
    net = outline(seen, author._json(values["panels"], "panels", dict))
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
