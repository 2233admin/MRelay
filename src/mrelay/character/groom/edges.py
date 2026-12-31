# SPDX-License-Identifier: GPL-3.0-only
"""`groom.edges`: locks from their two edges, each edge known by one name in every picture it can be seen in.

A drawing has no middle lines, it has edges, and two locks side by side share one. An edge marked in two pictures is a
curve in space and nothing about it is guessed: the front says how far to the side, the side how far to the front. An
edge seen in one picture only takes its depth from the ones around it that are known. The edges stay on the object, so
that whatever moves the hair later can be held against the drawing: `off` says which lock got too thick, too thin or left
its place, in every picture both its edges were marked in.

Giving one edge the same name in two pictures, and refusing a lock whose middle is too thick in any of them, follow
WaifuInTheLoop (azunyaa-factory, MIT). Nothing of its code is used, and these locks have a thickness.
"""

from __future__ import annotations

import json

import numpy as np

from ...core.ops import REGISTRY, Operation, Param
from ...vision import strokes
from . import author, block, locks, look, store, views
from .guide import Guide, unit

KEY = "mrelay_edges"  # what was marked, kept on the hair made from it
_ACROSS = 9
_NEAR = 0.45, 0.7  # how far across and up a known edge still says something about the depth, in head units
THICK, THIN, LEAST = 1.18, 0.7, 3.0  # times the drawn width, and pixels that have to be missing as well
EDGE_ON = 0.6  # of its broadest view
ASTRAY = 0.05  # of the height of a head: so far a lock may lie beside its drawn place


class Depth:
    """How far out hair lies at a place of one picture: so far off the head as the known edges around it."""

    def __init__(self, head, view, known):
        self.net, self.view = Guide(head, {"height": 2.0, "offset": 0.1}), view
        p = np.concatenate([q[::8] for q in known]) if known else np.zeros((0, 3))
        # only what this eye sees: the far side of the head knows nothing about the near one
        p = p[(p - store.MIDDLE) @ view.eye > -0.1 * store.HEAD]
        self.at, self.all, self.weight = self._flat(p), 0.0, np.zeros(len(p))
        if len(p):
            off = self.net.locate(p)[1]
            self.all = np.median(off)  # far from every known edge hair stands off as much as it does here
            near = self._kernel(self.at, self.at)
            self.weight = np.linalg.solve(near + 0.05 * np.eye(len(p)), off - self.all)

    def _flat(self, p):
        return np.c_[(p - store.MIDDLE) @ self.view.right, (p - store.MIDDLE) @ self.view.up]

    @staticmethod
    def _kernel(a, b):
        return np.exp(-0.5 * (((a[:, None] - b[None]) / _NEAR) ** 2).sum(2))

    def __call__(self, line):
        p = np.array([self.net.meet(q, self.view.eye) for q in self.view.plane(line)])
        want = self.all + self._kernel(self._flat(p), self.at) @ self.weight
        low, high = np.full(len(p), -0.2 * store.HEAD), np.full(len(p), 0.8 * store.HEAD)
        for _ in range(16):  # along the line of sight until it is as far off the head as it has to be
            half = (low + high) / 2
            near = self.net.locate(p + half[:, None] * self.view.eye)[1] < want
            low, high = np.where(near, half, low), np.where(near, high, half)
        return p + ((low + high) / 2)[:, None] * self.view.eye


def in_space(told, seen, head):
    """{edge: points in space} and {edge: how far its pictures disagree about its height}."""
    marked = {n: views.told_lines(lines, seen) for n, lines in told.items()}
    out, apart, one = {}, {}, []
    for n, lines in marked.items():
        if any(q.shape[1] != 2 for q in lines.values()):
            raise ValueError(f"边线 {n} 每点只写 [列, 行]，不写宽")
        if views.crosses(seen, list(lines)):
            out[n], far = views.in_space(None, seen, lines)
            apart[n] = max(far)
        else:
            one.append(n)
    known, depths = list(out.values()), {}
    for n in one:
        name, line = next(iter(marked[n].items()))
        if name not in depths:
            depths[name] = Depth(head, seen[name], known)
        out[n] = locks._ease(depths[name](views.even(line)), 6)
    return out, apart


def onto(told, seen, sheets, reach):
    """The marked edges drawn onto the lines of the pictures: ({edge: {view: line}}, {edge: {view: (moved, on a line)}}).
    `reach` in heights of a head; both numbers in pixels and as a share."""
    out, said, pulls = {}, {}, {}
    for n, lines in told.items():
        out[n], said[n] = {}, {}
        for v, line in views.told_lines(lines, seen).items():
            path = seen[v].path
            if path not in pulls:
                pulls[path] = strokes.Pull(sheets[path])
            far = reach * store.HEAD * seen[v].scale
            new, sure = pulls[path](line[:, :2], max(far, 1.5))
            old = views.even(line[:, :2], len(new))
            out[n][v] = new.round(2).tolist()
            moved = np.linalg.norm(new - old, axis=1)
            said[n][v] = {"moved": round(float(moved.mean()), 1), "on": round(float((sure > 0.3).mean()), 2)}
    return out, said


def _grid(left, right, rows, bulge, lift, middle):
    """Rows of points from the left edge to the right one, round in between. The edges stay exactly where they are."""
    t = np.linspace(0, 1, rows + 1)
    a, b = (np.stack([np.interp(t, np.linspace(0, 1, len(q)), c) for c in q.T], 1) for q in (left, right))
    centre, half = (a + b) / 2, (b - a) / 2
    size = np.linalg.norm(half, axis=1)
    if size[-1] < 0.35 * size.max():  # they run together: a point
        half[-1] *= block.TIP / max(size[-1], 1e-9)
        size[-1] = block.TIP
    small = size < block.TIP
    if small.any():
        way = unit(half[np.argmax(size)])
        half[small] = way * block.TIP
        size = np.maximum(size, block.TIP)
    away = centre - middle
    away[:, 2] *= 0.5  # hair that hangs down turns to the side, not to the floor
    along = unit(np.gradient(centre, axis=0))
    up = unit(np.cross(half, along))
    up *= np.where((up * away).sum(1) < 0, -1, 1)[:, None]
    # one side all the way down: a lock does not turn inside out where it swings past the head
    up = unit(locks._ease(up, 4))
    high = np.minimum(bulge * 2 * size, 0.12 * store.HEAD)
    raised = lift * block._soft(t / 0.3)
    return np.stack(
        [
            centre + half * s + up * (high * (1 - abs(s) ** 2.5) + raised)[:, None]
            for s in np.linspace(-1, 1, _ACROSS)
        ]
    )


def middle_of(left, right):
    """[[column, row, width], ..] of the lock between two marked edges, from the root to the point."""
    a, b = views.even(left), views.even(right)
    middle = (a + b) / 2
    way = unit(np.gradient(middle, axis=0))
    side = np.c_[-way[:, 1], way[:, 0]]
    return np.c_[middle, np.abs(((b - a) * side).sum(1))]


def off(obj, x, points, seen):
    """What is wrong with the locks made from marked edges: [{lock, view, wide, far, text}]. `points` in head units."""
    out = []
    if KEY not in obj:
        return out
    told = json.loads(obj[KEY])
    names = x[5]["name"]
    for n, spec in told["locks"].items():
        if n not in names:
            continue
        left, right = (told["edges"][spec[k]] for k in ("left", "right"))
        both = {
            v: middle_of(np.array(left[v], float), np.array(right[v], float))
            for v in seen
            if v in left and v in right
        }
        wide = {v: np.median(q[:, 2]) / seen[v].scale for v, q in both.items()}
        for v, drawn in both.items():
            made = views.lock_in(seen[v], x, points, names.index(n))
            if len(made) < 3 or drawn[:, 2].max() < 2 * LEAST:
                continue
            made = views.even(made)
            half = slice(views.FINE // 4, 3 * views.FINE // 4)
            want, have = np.median(drawn[half, 2]), np.median(made[half, 2])
            far = views.apart(drawn, made)["mean"]
            said = []
            if wide[v] < EDGE_ON * max(wide.values()):
                pass  # seen from the side it has no width of its own, only its belly
            elif have > THICK * want and have - want > LEAST:
                said.append(f"太粗，是画的 {have / want:.2f} 倍")
            elif have < THIN * want and want - have > LEAST:
                said.append(f"太细，只有画的 {have / want:.2f} 倍")
            if far > ASTRAY * store.HEAD * seen[v].scale:
                said.append(f"偏了 {far:.0f} 像素")
            row = {"lock": n, "view": v, "wide": round(float(have / want), 2), "far": round(far, 1)}
            out.append(row | {"text": f"{v}图里" + "，".join(said) if said else ""})
    return out


def problems(obj, x, points, seen):
    """The same as `groom.check` wants it."""
    found = []
    for row in off(obj, x, points, seen):
        if row["text"]:
            own = np.array(
                [
                    v
                    for f, o in zip(x[1], x[5]["face"], strict=False)
                    for v in f
                    if o == x[5]["name"].index(row["lock"])
                ]
            )
            found.append(
                {
                    "kind": "粗细位置不对",
                    "lock": row["lock"],
                    "text": row["text"],
                    "at": points[own].mean(0).tolist(),
                }
            )
    return found


def _edges(context, values):
    head, where, seen = block._start(context)
    name = values.get("name") or "Hair.边线"
    old = context.blend_data.objects.get(name)
    if old is not None and KEY not in old:
        raise ValueError(f"{name} 已经用过了，换个名字")
    told = author._json(values["edges"], "edges", dict)
    wanted = author._json(values["locks"], "locks", dict)
    if not wanted:
        raise ValueError('locks 写 {"刘海1":{"left":"边1","right":"边2"}}')
    for n, spec in wanted.items():
        if (
            not isinstance(spec, dict)
            or not {"left", "right"} <= spec.keys()
            or spec.keys() - {"left", "right", "level", "bulge"}
        ):
            raise ValueError(f'{n} 写成 {{"left":"边1","right":"边2"}}，还可以写 level、bulge')
        if lost := [spec[k] for k in ("left", "right") if spec[k] not in told]:
            raise ValueError(f"{n} 用到的边线 {'、'.join(lost)} 没有画")
    pulled = {}
    if values.get("reach", 0) > 0:
        paths = {seen[v].path for lines in told.values() for v in views.told_lines(lines, seen)}
        told, pulled = onto(told, seen, {p: look._sheet(p) for p in paths}, values["reach"])
    lines, apart = in_space(told, seen, head)
    grids, height = [], head.top - head.bottom
    for spec in wanted.values():
        a, b = lines[spec["left"]], lines[spec["right"]]
        long = np.linalg.norm(np.diff((a + b) / 2, axis=0), axis=1).sum()
        rows = int(np.clip(round(12 * long / height), 10, 48))
        grids.append(
            _grid(
                a,
                b,
                rows,
                float(spec.get("bulge", 0.22)),
                float(spec.get("level", 0)) * 0.02 * store.HEAD,
                store.MIDDLE,
            )
        )
    index, count = [], 0
    for g in grids:
        index.append(np.arange(count, count + g.shape[0] * g.shape[1]).reshape(g.shape[:2]))
        count += g.shape[0] * g.shape[1]
    wide = np.median([np.linalg.norm(g[-1] - g[0], axis=1).max() for g in grids])
    net = block.Net(
        list(wanted),
        index,
        np.concatenate([g.reshape(-1, 3) for g in grids]),
        outlined=True,
        thick=0.08 * wide,
        round=0,
    )
    obj = old or author._object(context, name)
    obj[block.LAID] = True
    said = block._write(context, obj, net, head, where, seen)
    obj[KEY] = json.dumps({"edges": told, "locks": wanted}, ensure_ascii=False)
    x = store.read(obj)
    rows = off(obj, x, where.into(obj, x[0]), seen)
    if lost := [f"{n}（{v}）" for n, each in pulled.items() for v, r in each.items() if r["on"] < 0.4]:
        said = [*said, f"这几条边大半不在画的线上：{'、'.join(lost)}，放大再看一遍描在哪"]
    both = sum(len(q) > 1 for q in told.values())
    text = f"{len(wanted)} 束，{len(told)} 条边，其中 {both} 条在两张图上都画了"
    if bad := [
        f"{n}（差 {far / store.HEAD:.0%} 头高）" for n, far in apart.items() if far > 0.06 * store.HEAD
    ]:
        text += f"；这几条边两张图的高低对不上：{'、'.join(bad)}，看看是不是同一条"
    if bad := [f"{r['lock']}在{r['text']}" for r in rows if r["text"]]:
        text += "；" + "；".join(bad)
    out = block._shown(context, values, text, obj, net, said, seen)
    out.outputs["pulled"] = pulled
    out.outputs["widths"] = [{k: v for k, v in r.items() if k != "text"} for r in rows]
    return out


REGISTRY.add(
    Operation(
        id="groom.edges",
        label="照两条边做发束",
        description="照原画描每束左右两条边，做成有厚度的发束。同一条边在正面、侧面用同一个名字：正面定左右，侧面定前后，深度不用猜；"
        "相邻两束可以共用一条边，中间就没有缝。做完逐束逐图报宽度和偏差",
        params=(
            Param(
                "edges",
                "str",
                'JSON，从根到尖：{"边1":{"front":[[列,行],...],"right":[[列,行],...]},"边2":{"front":[...]}}。只有一张图看得到的边，深度跟着旁边的边走',
            ),
            Param(
                "locks",
                "str",
                '{"刘海1":{"left":"边1","right":"边2","level":1,"bulge":0.22}}。level 大的压在外面；bulge 是鼓起多高，按宽度算',
            ),
            Param(
                "reach",
                "float",
                "描的线最多往旁边挪多远去贴原画的线，按头高算；0 是一点不挪。返回里 pulled 写每条边挪了几个像素、有多少落在线上",
                default=0.02,
                min=0.0,
                max=0.1,
            ),
            Param("name", "str", "这组头发的名字", default=""),
            block._LOOK,
        ),
        run=_edges,
    )
)
