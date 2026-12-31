# SPDX-License-Identifier: GPL-3.0-only
"""Solid locks over a plain lining, from the drawn spines and the order in groom.plan."""

from __future__ import annotations

import numpy as np

from ...core.ops import REGISTRY, Operation, Param
from . import author, block, plan, store, strand, under, views
from .guide import Guide, catmull, polar, tree_of, unit

_LINING = 0.022 * store.HEAD


def _tiers(told, strokes, chin):
    """Lay supports first. Among peers the long fall goes under short hair at the nape."""
    levels = {}
    pending = {name: set(told[name].get("over", ())) & strokes.keys() for name in strokes}
    ends = {name: view.plane(stroke)[:, 2].min() for name, (view, stroke, _) in strokes.items()}
    while pending:
        ready = {
            name: 1 + max((levels[k] for k in below), default=-1)
            for name, below in pending.items()
            if below <= levels.keys()
        }
        if not ready:
            raise ValueError(f"这几束互相压住了，改 groom.plan 的 over：{'、'.join(sorted(pending))}")
        name = min(ready, key=lambda k: (ends[k] >= chin, ready[k], ends[k], k))
        levels[name] = ready[name]
        del pending[name]
    return levels


def _lining(head):
    """One closed rim with a high hairline on the forehead and a lower one at the nape."""
    guide = Guide(head, dict(offset=_LINING, fit_x=0.7, fit_y=0.9, clear=0))
    angles = np.linspace(-180, 180, 33)[:, None]
    back = block._soft((0.85 - np.cos(np.radians(angles))) / 0.65)
    bottom = head.top - (0.25 + 0.61 * back) * (head.top - head.bottom)
    down = np.linspace(0, 1, 101)
    z = guide.put(polar(angles, down).reshape(-1, 2))[:, 2].reshape(len(angles), -1)
    end = down[np.argmin(np.abs(z - bottom), axis=1)]
    q = polar(angles, np.linspace(block.CROWN, end, 11).T)
    p = guide.put(q[:-1].reshape(-1, 2))
    lines = np.arange(len(p)).reshape(len(q) - 1, -1)
    net = block.Net(["发根底"], [np.vstack([lines, lines[0]])], p, thick=_LINING * 0.45, round=0)
    block._kept_out(net, head)
    return net


def _stroke(name, points, size):
    if (
        not isinstance(points, list)
        or len(points) < 2
        or not all(isinstance(p, list) and len(p) == size and all(map(views._number, p)) for p in points)
    ):
        row = "[列, 行, 宽]" if size == 3 else "[列, 行]"
        raise ValueError(f"{name} 至少画两点，每点写 {row}")
    p = np.asarray(points, float)
    if np.any(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1) < 1e-6):
        raise ValueError(f"{name} 相邻两点重合了")
    if size == 3 and (np.min(p[:, 2]) < 0 or np.max(p[:, 2]) <= 0):
        raise ValueError(f"{name} 宽要有正数，不能写负数")
    return p


def _by_length(p, value, t):
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return np.stack([np.interp(t * run[-1], run, c) for c in value.T], 1)


def _ease(p, times):
    p = p.copy()
    for _ in range(times):
        p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
    return p


def _fall(view, side, places, profile):
    """A common profile down the length. Match by height in space, even if the two drawings have different scales."""
    line = side.plane(profile)
    across = np.interp(-places[:, 2], -line[:, 2], (line - store.MIDDLE) @ side.right)
    return (across - (places - store.MIDDLE) @ side.right) / (view.eye @ side.right)


def _spine(guide, view, stroke, profile, level, thick):
    """Lay the roots on the scalp. Below the widest part, let long hair leave the head."""
    head = guide.head
    t = np.linspace(0, 1, 81)
    fine = catmull(stroke, np.linspace(0, 1, len(stroke) * 32))
    fine = _by_length(fine[:, :2], fine, t)
    places = view.plane(fine[:, :2])
    height = head.top - head.bottom
    # A bob grazing the chin should not jump onto a shoulder-length profile.
    fall = block._soft((head.bottom - places[:, 2].min()) / (0.2 * height))
    near = places.copy()
    near[:, 2] = np.maximum(near[:, 2], head.bottom + fall * 0.15 * height)
    hits = np.array([guide.meet(p, view.eye) for p in near])
    q, _, _ = guide.locate(hits)
    # The crown seen in projection is the parting, not the front lip of the dome.
    crown = block._soft((places[0, 2] - head.top + 0.1 * height) / (0.1 * height))
    q -= crown * (1 - block._soft(t / 0.33))[:, None] * (q[0] @ view.eye[:2]) * view.eye[:2]
    if fall:
        x = (places - head.middle) @ view.right
        across = 0.55 * height + np.maximum(0, head.middle[2] - places[:, 2]) * 0.28
        bend = np.clip(x / across, -1, 1)
        depth = 0.49 * height
        if profile is not None:
            side, line = profile
            depth = _fall(view, side, places, line)
        depth = depth - height * 0.33 * bend**2 + (level - 1) * thick * 2.2
        away = places + view.eye * depth[:, None]
        if profile is not None:
            anchor, _, _ = guide.locate(away)
            adjust = fall * block._soft((head.middle[2] - places[:, 2] + 0.21 * height) / (0.21 * height))
            q += (anchor - q) * adjust[:, None]
    q = _ease(q, 28)
    if crown:
        q += crown * 0.45 * (q[10] - q[0]) * (1 - block._soft(t / 0.22))[:, None]
    out = guide.out(q)
    foot = guide.put(q, _LINING - guide.params["offset"])
    off = thick * (1.45 + level * 1.25)
    lift = off * block._soft(t / 0.28)
    path = foot + out * lift[:, None]
    if fall:
        depart = (
            fall
            * block._soft((head.middle[2] - places[:, 2] + 0.1 * height) / (0.5 * height))
            * block._soft(t / 0.15)
        )
        path += depart[:, None] * (away - path)
        out += depart[:, None] * (view.eye + view.right * 0.68 * bend[:, None] - out)
    path = _ease(path, 12)
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    if length < 2 * block.TIP:
        raise ValueError("这一笔太短，沿发束从根画到尖")
    rows = int(np.clip(round(9 * length / height), 10, 32))
    at = np.linspace(0, 1, rows + 1)
    line = _by_length(path, np.c_[path, out, fine[:, 2] / view.scale], at)
    return line[:, :3], unit(line[:, 3:6]), line[:, 6]


def _prism(p, out, wide):
    """A ridged section in the local tangent plane, tapered at both ends."""
    _, normal, left = strand._frames(p, out)
    t = np.linspace(0, 1, len(wide))
    taper = np.minimum(0.1 + 4 * t, 4.3 * (1 - t))
    wide = np.maximum(np.minimum(wide, taper * wide.max()), 2 * block.TIP)
    half = -left * wide[:, None] / 2
    return np.stack([p - half, p + normal * wide[:, None] * 0.12, p + half])


def _rest(net, directions, cap):
    """Lift where the underside would cut a supporting lock. Fade the correction along the spine."""
    support = [block._cells(cap) + len(net.points)]
    reach = 0.32 * store.HEAD
    for i, (q, way) in enumerate(zip(net.lines, directions, strict=True)):
        tree = tree_of(np.vstack([net.points, cap.points]), np.concatenate(support))
        grid = net.points[q]
        width = np.linalg.norm(grid[-1] - grid[0], axis=1)
        clearance = net.thick * (0.25 + np.minimum(1, width / (2 * net.thick)) ** 0.6)
        offset = np.zeros(q.shape[1])
        rows = np.concatenate([grid, (grid[:-1] + grid[1:]) / 2])
        for j, n in enumerate(way):
            for p in rows[:, j]:
                hit = tree.ray_cast((p + n * reach).tolist(), (-n).tolist(), reach + 2 * net.thick)
                if hit[0] is not None:
                    offset[j] = max(offset[j], reach - hit[3] + clearance[j])
        for _ in range(6):
            offset[1:-1] = np.maximum(offset[1:-1], 0.46 * (offset[:-2] + offset[2:]))
        net.points[q] += way[None] * offset[None, :, None]
        support.append(block._cells(net, [i]))


def _fork(net, name, view, stroke, tips):
    """Keep one common ridged root. Turn the last third into independently tapered points."""
    if not isinstance(tips, list) or len(tips) not in (1, 2):
        raise ValueError(f"{name} 的 tips 写一两个额外的尖，每个写 [列, 行]")
    targets = _stroke(name, [stroke[-1, :2].tolist(), *tips], 2)
    if len(np.unique(targets, axis=0)) != len(targets):
        raise ValueError(f"{name} 的尖重合了")
    i = net.at(name)
    p = net.points[net.lines[i]]
    side = unit(p[-1] - p[0])
    shift = view.plane(targets) - view.plane(targets[0])
    order = np.argsort(shift @ side[-1])
    children = [f"{name}.{k + 1}" for k in range(len(order))]
    if set(children) & set(net.names):
        raise ValueError(f"{name} 分叉的名字已经用过了，换个束名")
    row = round(0.69 * (p.shape[1] - 1))
    net.fork(i, children, row)
    weight = np.where(order == 0, 2.0, 1.0)
    edge = np.r_[0, np.cumsum(weight / weight.sum())]
    u = np.linspace(0, 1, p.shape[1] - row)[:, None]
    for j, k in enumerate(order):
        q = net.lines[i + j]
        x = np.linspace(edge[j], edge[j + 1], 3)[:, None, None]
        grid = p[0] + x * (p[-1] - p[0]) + 2 * np.minimum(x, 1 - x) * (p[1] - (p[0] + p[-1]) / 2)
        leaf = grid[:, row:]
        # Open the seam on the way to the new tip and raise a ridge on each tine.
        across = leaf[-1] - leaf[0]
        top = leaf[1] - (leaf[0] + leaf[-1]) / 2
        normal = unit(np.cross(np.gradient(leaf[1], axis=0), across))
        leaf[0] += 0.12 * u * across
        leaf[-1] -= 0.12 * u * across
        leaf[1] += block._soft(3 * u) * (normal * np.linalg.norm(across, axis=1)[:, None] * 0.12 - top)
        leaf += u**2 * shift[k]
        net.points[q] = grid


def _profile(seen, key, name, other):
    if not isinstance(other, dict) or len(other) != 1:
        raise ValueError(f'{name} 的 profile 写成 {{"right": [[列, 行], ...]}}')
    title, line = next(iter(other.items()))
    _, side = views.pair(seen, [key, title])
    line = _stroke(name, line, 2)
    if np.any(np.diff(line[:, 1]) <= 0):
        raise ValueError(f"{name} 的 profile 从上向下画，每一点都要比前一点低")
    return side, line


def _strokes(seen, told, locks, profiles):
    if not locks or not told:
        raise ValueError("先用 groom.plan 写每束的名字和谁压着谁，再用 locks 画线")
    if wrong := profiles.keys() - seen.keys():
        raise ValueError(f"profiles 里没有标定过的图：{'、'.join(sorted(wrong))}")
    shared = {k: _profile(seen, k, k, spec) for k, spec in profiles.items()}
    strokes = {}
    for name, spec in locks.items():
        if not name.strip():
            raise ValueError("每束都要有名字")
        if name not in told:
            raise ValueError(f"{name} 还没写在 groom.plan 里")
        if not isinstance(spec, dict) or len(spec.keys() - {"profile", "tips", "mirror"}) != 1:
            raise ValueError(f"{name} 选一张图画中线，可以再写侧面的 profile")
        key = next(iter(spec.keys() - {"profile", "tips", "mirror"}))
        if key not in seen:
            raise ValueError(f"没有标定过 {key}，先用 groom.views")
        profile = _profile(seen, key, name, spec["profile"]) if "profile" in spec else shared.get(key)
        strokes[name] = seen[key], _stroke(name, spec[key], 3), profile
        if spec.get("mirror"):
            other = profile and (profile[0].mirrored(), profile[1])
            strokes[name + "镜"] = seen[key].mirrored(), strokes[name][1], other
    return strokes


def _twins(told, locks, strokes):
    """The plan and the drawn lines with every mirrored lock written out: it lies over the twins of what its own lies on."""
    told, locks = dict(told), dict(locks)
    for name in strokes.keys() - locks.keys():
        own = name.removesuffix("镜")
        over = [k + "镜" if k + "镜" in strokes else k for k in told[own].get("over", ())]
        told[name], locks[name] = {**told[own], "over": over}, locks[own]
    return told, locks


def _lay(head, told, locks, strokes):
    levels = _tiers(told, strokes, head.bottom - 0.1 * store.HEAD)
    cap = _lining(head)
    wide = np.median([stroke[:, 2].max() / v.scale for v, stroke, _ in strokes.values()])
    thick = float(np.clip(0.105 * wide, 0.012 * store.HEAD, 0.03 * store.HEAD))
    guide = Guide(head, dict(offset=_LINING + 2.95 * thick, fit_y=0.45, clear=0))
    lines, pieces, directions = [], [], []
    count = 0
    for name in levels:
        view, stroke, profile = strokes[name]
        p, out, width = _spine(guide, view, stroke, profile, levels[name], thick)
        grid = _prism(p, out, width)
        line = np.arange(grid.size // 3).reshape(grid.shape[:2])
        points = grid.reshape(-1, 3)
        if head.body is not None and p[:, 2].min() < head.bottom:
            cells = block._cells(block.Net([name], [line], points))
            push = block._toward(points, cells, head.body, view.eye, thick + 0.04, spread=True)
            avoid = np.max(push[line] @ view.eye, axis=0)
            grid += np.maximum(avoid, _ease(avoid, 4))[:, None] * view.eye
        directions.append(out)
        pieces.append(points)
        lines.append(line + count)
        count += len(points)
    net = block.Net(levels, lines, np.concatenate(pieces), outlined=True, thick=thick, round=0)
    block._kept_out(net, head)
    _rest(net, directions, cap)
    net.even(0.4, most=0.035)
    for name in levels:
        spec = locks[name]
        if "tips" in spec:
            _fork(net, name, *strokes[name][:2], spec["tips"])
    net.tidy()
    return net, cap, levels


def _locks(context, values):
    head, where, seen = block._start(context)
    name = values.get("name") or "Hair.叠束"
    base = name + ".里层"
    if len(base.encode("utf8")) > 63 or not name.strip():
        raise ValueError("给这组头发起个短名字，连同 .里层 最多 63 字节")
    obj, lining = (context.blend_data.objects.get(k) for k in (name, base))
    if any(o is not None and o.name not in context.scene.objects for o in (obj, lining)):
        raise ValueError(f"别的场景里已有 {name} 或 {base}，换个名字")
    if (obj is not None and block.LAID not in obj) or (lining is not None and lining.get(under.MARK) != name):
        raise ValueError(f"{name} 或 {base} 已经用过了，换个名字")
    locks = author._json(values.get("locks") or "{}", "locks", dict)
    profiles = author._json(values.get("profiles") or "{}", "profiles", dict)
    told = plan.read(context.scene)
    strokes = _strokes(seen, told, locks, profiles)
    told, locks = _twins(told, locks, strokes)
    net, cap, levels = _lay(head, told, locks, strokes)
    obj = obj or author._object(context, name)
    lining = lining or author._object(context, base)
    obj[block.LAID] = True
    lining[under.MARK] = name
    block._write(context, lining, cap, head, where, seen)
    said = block._write(context, obj, net, head, where, seen)
    result = block._shown(
        context,
        values,
        f"贴着头皮垫好底，按计划叠了 {len(locks)} 束。深度是推的，转到侧面看",
        obj,
        net,
        said,
        seen,
    )
    result.outputs.update(tiers=levels, lining=lining.name)
    return result


REGISTRY.add(
    Operation(
        id="groom.locks",
        label="沿画里的线叠发束",
        description="用 groom.plan 的 over 定前后。贴头垫底，每束从根弯到尖，按宽度起脊、加厚。重画时写全，再用 groom.finish 加密。",
        params=(
            Param(
                "locks",
                "str",
                'JSON：{"额心":{"front":[[列,行,宽],...]}}。从根画到尖。分叉用 "tips":[[列,行]] 多画一两个尖。左右对称的加 "mirror":true，另一边多出一束“镜”。长发可加 "profile":{"right":[[列,行],...]} 画侧面的走向。',
            ),
            Param(
                "profiles", "str", '同一面画的长发共用侧线，例如 {"back":{"right":[[列,行],...]}}', default=""
            ),
            Param("name", "str", "整组的物体名，重画会替换这组和里层", default="Hair.叠束"),
            Param("look", "bool", "画完出对照图", default=True),
        ),
        run=_locks,
    )
)
