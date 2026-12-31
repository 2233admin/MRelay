# SPDX-License-Identifier: GPL-3.0-only
"""The whole head of hair at once from the calibrated pictures: `groom.whole`.

`picked` counts the locks and lays them; this gives it the pictures and makes a net (`block.Net`) of every group, so
`groom.cut`, `groom.bend`, `groom.finish` and `groom.open` go on from there."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ...core.ops import REGISTRY, Operation, Param, Result
from . import author, block, look, ops, picked, store

HOW = {
    "垂": "falls round the head",
    "拢": "drawn to a tie",
    "披": "falls loose behind",
    "尾": "a tail",
    "簇": "a tuft",
    "束": "single locks",
}


def _plan(told, key="parts"):
    text = str(told or "").strip()
    if not text:
        raise ValueError("要给 plan：一个 JSON 文件，或直接写 JSON；格式见说明")
    if not text.startswith("{"):
        from ...blender.prefs import project_root

        path = Path(look.project_path(text, project_root()))
        if not path.is_file():
            raise ValueError(f"找不到文件 {text}")
        text = path.read_text(encoding="utf-8")
    try:
        plan = json.loads(text)
    except ValueError as e:
        raise ValueError(f"plan 不是合法的 JSON：{e}") from None
    if not isinstance(plan, dict) or not isinstance(plan.get(key), dict) or not plan[key]:
        raise ValueError(f'plan 要写成 {{"{key}": {{名字: {{"do": ...}}}}}}，别的键见说明')
    return plan


ALIKE = 0.08  # closer than that, two colours of a drawing are the same thing


class Seen:
    """The calibrated pictures: what is told in pixels, in head units."""

    def __init__(self, seen):
        self.seen, self.sheets = seen, {}

    def eye(self, name):
        if name not in self.seen:
            raise ValueError(f"还没有标定视图 {name}；现有：{'、'.join(self.seen) or '无，先用 groom.views'}")
        v = self.seen[name]
        return picked.Eye(v.turn, v.x, v.y, v.scale * store.HEAD, np.asarray(store.MIDDLE) / store.HEAD)

    def sheet(self, name):
        self.eye(name)
        path = self.seen[name].path
        if path not in self.sheets:
            self.sheets[path] = np.asarray(look._sheet(path), float)[..., :3]
        return self.sheets[path]

    def line(self, name, points):
        """Pixels of a picture -> (across, up)."""
        return np.stack(self.eye(name).place(np.asarray(points, float)[:, :2]), -1)


class _Pictures(Seen):
    """The same with the colours of hair and of everything else."""

    def __init__(self, seen, plan):
        super().__init__(seen)
        self.hair, self.other = (self._colours(plan, k) for k in ("hair", "other"))
        for i, c in enumerate(
            self.other
        ):  # a spot on the wrong thing makes holes that look like a bad picture
            if (off := min(np.linalg.norm(c - h) for h in self.hair)) < ALIKE:
                raise ValueError(
                    f"other 的第 {i + 1} 个点和 hair 的颜色几乎一样（差 {off:.2f}），多半点在头发上了"
                )

    def _colours(self, plan, key):
        told, out = plan.get(key), []
        if not isinstance(told, dict) or not told:
            what = "头发" if key == "hair" else "不是头发的地方（脸、底色）"
            raise ValueError(f'{key} 要点几个{what}的像素：{{"front": [[x, y], ...]}}')
        for name, spots in told.items():
            rgb = self.sheet(name)
            for x, y in np.asarray(spots, float).reshape(-1, 2).round().astype(int):
                if not (0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0]):
                    raise ValueError(f"{key} 的点 [{x}, {y}] 在 {name} 图外面")
                out.append(rgb[max(y - 1, 0) : y + 2, max(x - 1, 0) : x + 2].reshape(-1, 3).mean(0))
        return out

    def zones(self, part, **more):
        """{view: (what was read, its outline)} of a group."""
        out = {}
        for name in ("front", "right", "back", "left"):
            spec = part.get(name)
            if not isinstance(spec, dict) or "zone" not in spec:
                continue
            if "root" not in spec:
                raise ValueError(f'{name} 圈了范围，还要给发根点 "root": [x, y]')
            rgb, eye = self.sheet(name), self.eye(name)
            if part.get("lines"):  # the locks are told, only the outline is read
                zone = SimpleNamespace(eye=eye, start=eye.place(np.asarray(spec["root"], float)))
                out[name] = (zone, *picked.outline(rgb, spec["zone"], eye, self.hair, self.other))
                continue
            fine = {
                k: float(spec[k])
                for k in ("gap", "short", "reach", "tie", "broad", "loose", "hook")
                if k in spec
            }
            opt = {"blot": spec.get("marks") or (), "whole": bool(spec.get("whole"))} | more | fine
            zone = picked.Zone(rgb, spec["zone"], spec["root"], eye, self.hair, self.other, **opt)
            rows, ends, gap = picked.outline(rgb, spec["zone"], eye, self.hair, self.other)
            if spec.get("from") is not None:  # above that row something else lies over it
                k = min(int(np.searchsorted(rows, float(spec["from"]))), len(rows) - 1)
                ends[:k] = ends[k]
            out[name] = (zone, rows, ends, gap)
        return out


def _side(part, what):
    for name in ("right", "left"):
        if name in part:
            return name
    raise ValueError(f"{what} 要在一张侧面图（right 或 left）上写")


def _back(pictures, part):
    """The line of the back of the head, [(up, back)], if it was told."""
    if not (told := part.get("back_of_head")):
        return None
    name = _side(told, "back_of_head")
    return [(z, y) for y, z in pictures.line(name, told[name])]


def _falls(pictures, part):
    zones = pictures.zones(part, gap=0.022, reach=0.022, broad=0.16, loose=0.3, few=True)
    if part.get("lines"):
        return _combed(pictures, part, zones, back=_back(pictures, part), front=True)
    sheet, said = picked.hanging(zones, _back(pictures, part))
    return [sheet], said


def _skull(pictures, part):
    """The head with what lies close on it, from its outline drawn from behind and from the side."""
    told = part.get("outline") or {}
    side = _side(told, "outline")
    front = "back" if "back" in told else "front"
    if front not in told:
        raise ValueError('outline 要两张图上各一圈：{"back": [[x, y], ...], "right": [[x, y], ...]}')
    rows, out = None, []
    for name in (front, side):
        p = pictures.line(name, told[name])
        z = np.linspace(p[:, 1].min(), p[:, 1].max(), 60)[1:-1] if rows is None else rows
        q = np.concatenate([p, p[:1]])
        ends = []
        for h in z:
            a, b = q[:-1], q[1:]
            cut = (a[:, 1] <= h) != (b[:, 1] <= h)
            t = (h - a[cut, 1]) / (b[cut, 1] - a[cut, 1])
            u = a[cut, 0] + t * (b[cut, 0] - a[cut, 0])
            ends.append((u.min(), u.max()) if len(u) else (np.nan, np.nan))
        ends, i = np.array(ends), np.arange(len(z))
        good = np.isfinite(ends[:, 0])
        out.append([np.interp(i, i[good], ends[good, k]) for k in (0, 1)])
        rows = z
    return picked.Form(rows, *out[0], *out[1], 2.1)


def _drawn(pictures, part):
    skull = _skull(pictures, part)
    tie, hem = part.get("tie") or {}, part.get("hem") or {}
    side = _side(tie, "tie")
    turn = pictures.eye(side).turn
    u, z = pictures.line(side, [tie[side]])[0]
    p = pictures.line(_side(hem, "hem"), hem[_side(hem, "hem")])
    many = int(part.get("locks") or 30)
    return [picked.drawn_back(skull, skull.put(turn, u, z), skull.put(turn, p[:, 0], p[:, 1]), many)], {
        "locks": many
    }


def _told(pictures, lines):
    """[(view, across, up, wide)] of locks told in pixels: {view: [[[x, y, width], ...], ...]}."""
    out = []
    for name, many in (lines or {}).items():
        for i, points in enumerate(many):
            points = np.asarray(points, float)
            if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
                raise ValueError(f"{name} 的第 {i + 1} 束要写至少三个 [x, y, 宽]")
            u, z = pictures.line(name, points).T
            out.append((name, u, z, points[:, 2] / pictures.eye(name).px))
    return out


def _combed(pictures, part, zones, **more):
    """Locks told one by one: `lines`, `strays`, and `apart`, {view: [x, y]}, down to where they hang together."""
    apart = part.get("apart")
    if apart is not None:
        ((view, spot),) = apart.items()
        apart = float(pictures.line(view, [spot])[0, 1])
    return picked.combed(zones, *(_told(pictures, part.get(k)) for k in ("lines", "strays")), apart, **more)


def _loose(pictures, part):
    zones = pictures.zones(part, gap=0.05, tie=0.16, broad=0.3, loose=0.65, few=True)
    if part.get("lines"):
        return _combed(pictures, part, zones)
    return picked.falling(zones)


def _tail(pictures, part):
    return picked.tail(
        pictures.zones(part, gap=0.06, tie=0.16, broad=0.3, loose=0.5, few=True), 1 if "right" in part else -1
    )


def _tuft(pictures, part):
    tie = part.get("tie") or {}
    side = _side(tie, "tie")
    if "front" not in tie:
        raise ValueError('簇的 tie 要两张图上各一点：{"front": [x, y], "right": [x, y]}')
    x, z = pictures.line("front", [tie["front"]])[0]
    y, _ = pictures.line(side, [tie[side]])[0]
    zones = pictures.zones(part, gap=0.04, short=0.12)
    sheet, said = picked.tuft(zones, (x, y, z), float(part.get("reach") or 0.3), 1 if side == "right" else -1)
    return [sheet], said


def _singles(pictures, part):
    """Locks drawn one by one: [[x, y, width], ..] from in front, and where they run from the side."""
    locks = []
    for told in part.get("lines") or []:
        side = _side(told, "单独的束")
        if "front" not in told:
            raise ValueError('单独的束两张图都要画：{"front": [[x, y, 宽], ...], "right": [[x, y], ...]}')
        a, b = pictures.line("front", told["front"]), pictures.line(side, told[side])
        t = np.linspace(0, 1, 24)
        fa, fb = picked.run(a), picked.run(b)
        front = picked.along(a, fa / fa[-1], t)
        y = np.interp(t, fb / fb[-1], b[:, 0])
        wide = np.asarray(told["front"], float)
        wide = np.interp(t, fa / fa[-1], wide[:, 2]) / pictures.eye("front").px if wide.shape[1] > 2 else 0.07
        locks.append(picked.Lock(picked.calm(np.stack([front[:, 0], y, front[:, 1]], 1), 1), wide))
    if not locks:
        raise ValueError('束要写 lines：[{"front": [[x, y, 宽], ...], "right": [[x, y], ...]}]')

    def away(p):
        out = (p - np.array([0, 0.05, 0])) * [
            1,
            1,
            0,
        ]  # away from the middle of the head; on top of it, to the front
        return np.where(p[:, 2:] > 0.95, [[0.0, -1.0, 0.2]], out)

    return [picked.tufts(locks, away, 14)], {"locks": len(locks)}


MAKE = {"垂": _falls, "披": _loose, "拢": _drawn, "尾": _tail, "簇": _tuft, "束": _singles}


def net(name, sheet):
    """The net of what was laid, in head units."""
    names = [f"{name}{i + 1}" for i in range(len(sheet.lines))]
    return block.Net(
        names,
        sheet.lines,
        sheet.points * store.HEAD,
        thick=sheet.thick * store.HEAD,
        round=0.0,
        swell=dict(zip(names, sheet.swell, strict=True)),
        layer={n: v * store.HEAD for n, v in zip(names, sheet.layer, strict=True) if v},
    )


def nets(pictures, parts):
    """{name: net} and {group: what was read} of all groups."""
    out, said = {}, {}
    for name, part in parts.items():
        do = part.get("do") if isinstance(part, dict) else None
        if do not in MAKE:
            raise ValueError(f"{name} 的 do 要写 {'、'.join(MAKE)} 里的一个")
        try:
            sheets, said[name] = MAKE[do](pictures, part)
        except (ValueError, KeyError, IndexError) as e:
            raise ValueError(f"{name}：{e}") from e
        for i, sheet in enumerate(sheets):
            label = name + ("", "里层", "碎发")[i]
            if part.get("mirror"):
                out[f"{label}左"], out[f"{label}右"] = net(label, sheet), net(label, sheet.mirrored())
            else:
                out[label] = net(label, sheet)
    return out, said


def outside(net, tree, gap=0.03, rounds=3):
    """Hair never runs through the head: points of the net that lie in it come out to `gap` over the skin, and what hangs
    on them comes along a little, so no dent is left. Gives how many lay inside. `tree`: a BVH tree of the head."""
    p, gap = np.array(net.points, float), gap + max(net.thick, 0)
    pairs = []
    for q in net.lines:
        q = np.atleast_2d(np.asarray(q, int))
        for a, b in ((q[1:], q[:-1]), (q[:, 1:], q[:, :-1])):
            a, b = a.ravel(), b.ravel()
            ok = (a >= 0) & (b >= 0) & (a != b)
            pairs.append(np.stack([a[ok], b[ok]], 1))
    a, b = np.unique(np.sort(np.concatenate(pairs), 1), axis=0).T
    many = np.maximum(np.bincount(a, minlength=len(p)) + np.bincount(b, minlength=len(p)), 1)[:, None]
    inside = 0
    for turn in range(rounds):
        push = np.zeros_like(p)
        for i, at in enumerate(p.tolist()):
            hit, normal, _, _ = tree.find_nearest(at)
            if hit is None:
                continue
            hit, normal = np.array(hit), np.array(normal)
            deep = (p[i] - hit) @ normal
            if deep < gap:
                push[i] = hit + normal * gap - p[i]
                inside += turn == 0 and deep < 0
        if not push.any():
            break
        for _ in range(0 if turn == rounds - 1 else 8):
            near = np.zeros_like(p)
            np.add.at(near, a, push[b])
            np.add.at(near, b, push[a])
            near /= many
            more = (near**2).sum(1) > (push**2).sum(1)
            push[more] = 0.9 * near[more]
        p += push
    net.points = p
    return int(inside)


def _whole(context, values):
    plan = _plan(values.get("plan"))
    head, where, seen = block._start(context)
    only = {n.strip() for n in str(values.get("only") or "").split(",") if n.strip()}
    if lost := only - set(plan["parts"]):
        raise ValueError(f"plan 里没有 {'、'.join(sorted(lost))}")
    parts = {k: v for k, v in plan["parts"].items() if not only or k in only}
    made, said = nets(_Pictures(seen, plan), parts)
    objects = {}
    for name, n in made.items():
        title = f"Hair.{name}"
        obj = context.scene.objects.get(title)
        if obj is not None and block.KEY not in obj:
            raise ValueError(f"已经有一个叫 {title} 的物体，不是罩子；先改名")
        obj = obj or author._object(context, title)
        objects[title] = {"locks": len(n.lines), "faces": 0}
        objects[title]["in the head"] = outside(n, head.tree)
        block._write(context, obj, n, head, where, seen)
        objects[title]["faces"] = len(obj.data.polygons)
    ops._refill(context)
    total = sum(o["locks"] for o in objects.values())
    text = f"照图做出 {len(objects)} 片、{total} 束；不对的那一片改 plan 后用 only 重做，或用 groom.cut / groom.bend 接着改"
    return Result(True, text, {"objects": objects, "read": said})


REGISTRY.add(
    Operation(
        id="groom.whole",
        label="照图做出整头",
        description="看图的人只圈出每组头发在哪、发根在哪；多少束、怎么走、哪里分开、发尖在哪都从图上自动读，"
        "正面和侧面同一束自动配对。每组是一张剪开的网，之后可以用 groom.cut、groom.bend、groom.finish 接着改。"
        "先用 groom.views 标定图",
        params=(
            Param(
                "plan",
                "str",
                'JSON 或 JSON 文件：{"hair": {"front": [[x, y], ...]}, "other": {...}, "parts": {名字: {"do": ...}}}。'
                "hair、other 各点几个头发和不是头发的像素。do 有五种："
                "垂（刘海和脸侧，front/right/left 各写 zone 一圈和 root 发根点，back_of_head 写侧面图上后脑的线）；"
                "拢（贴着头拢到扎发点，outline 写 back 和 right 的头廓，tie 扎发点，hem 从后颈到额头的发际线）；"
                "尾（马尾，front/right/back 写 zone 和 root，front 的 from 是从哪一行起没被别的头发挡住）；"
                "簇（发包这类四面散开的，tie 写 front 和 right 两点）；"
                "束（lines 里一束一束画，front 带宽度，right 只画走向）。mirror 为 true 时另一边照镜像做",
            ),
            Param("only", "str", "只做哪几组，逗号隔开；空着全做"),
        ),
        run=_whole,
    )
)
