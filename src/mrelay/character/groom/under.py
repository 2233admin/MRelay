# SPDX-License-Identifier: GPL-3.0-only
"""`groom.under`: the layer inside. Long hair is not one shell cut into strips: between the strips one would see through
to the neck. kensyouen_Y first lays an inner mass and leaves it whole, then cuts the outer layer over it. No drawing
shows that inner mass, so it is taken from the layer it carries: the same flow, further in, a little shorter, and never
through the skin.
"""

from __future__ import annotations

import json

import numpy as np

from ...core.ops import REGISTRY, Operation, Param
from . import apart, author, block, live, store
from .guide import tree_of, unit

MARK = "mrelay_under"  # on the object: which one it lies under


def _along(line, many, start, end):
    """The line again at `many` places, from one share of its length to another."""
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    at = np.linspace(start, end, many) * far[-1]
    return np.stack([np.interp(at, far, line[:, k]) for k in range(3)], 1)


def run_of(net, wanted=()):
    """The locks to be lined, side by side round the head: the ones told, or all that hang down behind."""
    many = len(net.lines)
    if wanted:
        pick = np.zeros(many, bool)
        for name in wanted:
            pick[net.parts(name)] = True
    else:
        chin = store.MIDDLE[2] - store.HEAD / 2
        middle = np.array([net.points[q].mean(0)[[len(q[0]) // 2, -1]] for q in net.lines])
        side = np.degrees(np.arctan2(middle[:, 0, 0], store.MIDDLE[1] - middle[:, 0, 1]))
        pick = (np.abs(side) > 60) & (middle[:, 1, 2] < chin)
    if not pick.any():
        raise ValueError("后面没有垂到下巴以下的束，不用垫里层；要垫别处就用 locks 写束名")
    if pick.all():
        return list(range(many)), True
    first = [i for i in np.nonzero(pick)[0] if not pick[i - 1]]
    runs = []
    for i in first:
        run = [int(i)]
        while pick[(run[-1] + 1) % many]:
            run.append((run[-1] + 1) % many)
        runs.append(run)
    if wanted and len(runs) > 1:
        raise ValueError("locks 要挨着，中间不能隔开别的束")
    return max(runs, key=len), False


def _lined(net, i, others):
    """Other hair already lies under most of the hanging part of lock `i`."""
    q = net.lines[i]
    line = net.points[q[len(q) // 2]]
    line = line[len(line) // 2 :]
    out = line - store.MIDDLE
    out[:, 2] = 0
    found = 0
    for p, w in zip(line, unit(out), strict=True):
        found += any(t.ray_cast(p.tolist(), (-w).tolist(), 0.25 * store.HEAD)[0] is not None for t in others)
    return found >= 0.35 * len(line)


def _outside(grid):
    """Outward normals of a grid of points (columns, rows, 3)."""
    out = unit(np.cross(np.gradient(grid, axis=0), np.gradient(grid, axis=1)))
    away = grid - store.MIDDLE
    return out if (out * away).sum() >= 0 else -out


def lining(net, run, closed, skin, gap=0.03, thick=0.04, start=0.12, long=0.88, rows=8):
    """The inner layer of the locks `run` of `net`, as a net of its own that is not cut anywhere."""
    # its tips hang in the gaps of the outer locks, where they are seen, and not behind the locks
    p, columns, short = net.points, [], 0.8 * long
    for k, i in enumerate(run):
        q = net.lines[i]
        before = net.lines[run[k - 1]] if k or closed else None
        edge = _along(p[q[0]], rows + 1, start, long)
        if before is not None:
            edge = (edge + _along(p[before[-1]], rows + 1, start, long)) / 2
        columns += [edge, _along(p[q[len(q) // 2]], rows + 1, start, short)]
    if not closed:
        columns.append(_along(p[net.lines[run[-1]][-1]], rows + 1, start, long))
    grid = np.array(columns)
    ends = grid[:, -2:].copy()
    for _ in range(3):  # neighbours of different length must not leave steps in it
        near = (np.roll(grid, 1, 0) + np.roll(grid, -1, 0)) / 2
        inner = slice(None) if closed else slice(1, -1)
        grid[inner] = (grid[inner] + near[inner]) / 2
    grid[:, -2:] = (grid[:, -2:] + 2 * ends) / 3

    out = _outside(grid)
    flat, way = grid.reshape(-1, 3), out.reshape(-1, 3)
    want, room = max(net.thick, 0.02) + gap, np.full(len(flat), np.inf)
    for tree in skin:
        for n, (a, w) in enumerate(zip(flat, way, strict=True)):
            hit = tree.ray_cast((a + 0.1 * w).tolist(), (-w).tolist())
            if hit[0] is not None:
                room[n] = min(room[n], hit[3] - 0.1)  # below nought: it is in the skin
    # where the skin is near they share what there is: the inner one becomes the thinner
    flat = (
        flat
        - way
        * np.minimum(want, np.maximum(room - thick - 0.015, np.minimum(0.4 * room, room - 0.02)))[:, None]
    )

    at, many = np.arange(len(flat)).reshape(len(grid), rows + 1), len(grid)
    lines = [at[[2 * k, 2 * k + 1, (2 * k + 2) % many]] for k in range(len(run))]
    made = block.Net([f"里{net.names[i]}" for i in run], lines, flat, thick=thick, outlined=True, round=0.2)
    made.denser()
    return made


def _under(context, values):
    head, where, seen = block._start(context)
    hoods = [o for o in live.hair(context.scene) if block.KEY in o and MARK not in o]
    if name := values.get("name"):
        obj = block._have(context, name)
    elif hoods:
        obj = max(hoods, key=lambda o: sum(_hangs(block._read(o, where))))
    else:
        raise ValueError("还没有外层，先用 groom.cap 或 groom.hood 做出来")
    told = json.loads(values["locks"]) if values.get("locks") else []
    if not isinstance(told, list):
        raise ValueError('locks 写成列表，如 ["后左","后右"]')
    outer = block._read(obj, where)
    run, closed = run_of(outer, told)
    shown = [o for o in live.hair(context.scene) if o.visible_get() and o.get(MARK) != obj.name]
    others = [(where.into(o, x[0]), x[1], x[5]["face"]) for o in shown for x in [store.read(o)]]
    if not told and not closed:  # at the sides another piece may already do this
        below = [tree_of(at, f) for o, (at, f, _) in zip(shown, others, strict=True) if o != obj]
        while run and _lined(outer, run[0], below):
            run = run[1:]
        while run and _lined(outer, run[-1], below):
            run = run[:-1]
        if not run:
            raise ValueError("后面的束下面都已经有一层了，不用再垫")
    size = {k: float(values.get(k, v)) for k, v in {"gap": 0.03, "long": 0.88}.items()}
    skin = block._skin(head)
    thick = float(values.get("thick") or 0) or 0.7 * max(outer.thick, 0.04)
    net = lining(outer, run, closed, skin, thick=thick, **size)
    title = f"{obj.name}.里层"
    own = context.scene.objects.get(title)
    if own is None:
        own = author._object(context, title)
        smooth = own.modifiers.new("细分", "SUBSURF")
        smooth.levels, smooth.render_levels = 0, 2
    elif own.get(MARK) != obj.name:
        raise ValueError(f"已经有一个叫 {title} 的物体，先给它改名")
    own[MARK] = obj.name
    before, after, _ = apart.apart(net, others, skin)
    said = block._write(context, own, net, head, where, seen)
    said.append(f"和外层互相穿过的地方 {before} → {after}")
    text = f"{obj.name} 下面垫了一整张里层，托着 {len(run)} 束；外层再改长短或弯，就再跑一次"
    return block._shown(context, values, text, own, net, said, seen)


def _hangs(net):
    try:
        return [1] * len(run_of(net)[0])
    except ValueError:
        return [0]


REGISTRY.add(
    Operation(
        id="groom.under",
        label="垫里层",
        description="在后面的长发下面垫一整张不剪开的里层：走向跟外层，往里收，短一点，不穿皮肤。束和束之间不再露脖子。"
        "画里看不到里层，所以不用画线。外层剪开、弯好、加厚以后用；外层改过就再跑一次，原来那张会换掉",
        params=(
            Param("name", "str", "给哪件外层垫，空着就挑后面垂得最多的一件", default=""),
            Param(
                "locks", "str", "JSON 列表：只垫这几束下面，要挨着。空着就是后面垂过下巴的全部", default=""
            ),
            Param("gap", "float", "离外层多远，头单位（头高 2.6）", default=0.03, min=0.0, max=0.3),
            Param("long", "float", "长到外层的几成", default=0.88, min=0.3, max=1.0),
            Param("thick", "float", "里层多厚，0 按外层的七成", default=0.0, min=0.0, max=0.3),
            Param("look", "bool", "做完顺便出图", default=True),
        ),
        run=_under,
    )
)
