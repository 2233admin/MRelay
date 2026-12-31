# SPDX-License-Identifier: GPL-3.0-only
"""Long hair as one mass that hangs from the head and only comes apart on its way down.

Hair is not a row of boards. It leaves the scalp side by side with no room between, falls as one body as thick as the
silhouettes show, and divides: the body into groups, a group into strands, a strand into its tip. So no width is asked
for at the root. The groups share it out between them, and what a group holds is what its strands hold together.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from ...core.ops import REGISTRY, Operation, Param
from . import author, block, locks, plan, store, views
from .guide import catmull, unit

_ROWS = 26
_COLUMNS = 13, 7  # points across a group, and across a strand that leaves it
_TUCK = 0.55  # how deep the roots go in, in widths of the group
_ROUND = 0.35  # how much of the way round the body a group goes with where it swings
_LAP = 1.25  # a group reaches this far under the ones beside it


class Body:
    """How deep the whole fall is at each height, from its two edges in the side view."""

    def __init__(self, view, side, back, front, half):
        self.view, self.half = view, half
        self.way = side.right * np.sign(view.eye @ side.right)  # out of the back of the fall
        self.edges = []
        for line in (back, front):
            p = side.plane(line)
            down = np.argsort(-p[:, 2])
            self.edges.append((-p[down, 2], ((p - store.MIDDLE) @ self.way)[down]))

    def depth(self, z):
        back, front = (np.interp(-z, down, far) for down, far in self.edges)
        return (back + front) / 2, np.maximum(back - front, 1e-3) / 2

    def turn(self, across, front=False):
        """The angle round the fall: 0 in the middle of the back, a quarter turn at the sides."""
        a = np.arcsin(np.clip(across / self.half, -1, 1))
        return np.where(np.asarray(front), np.sign(a) * np.pi - a, a)

    def around(self, a, z):
        """How long the oval is from one angle to the next at height `z`."""
        _, depth = self.depth(np.array([z]))
        fine = np.linspace(a[0], a[1], 65)
        return np.linalg.norm(
            np.diff(np.c_[self.half * np.sin(fine), depth * np.cos(fine)], axis=0), axis=1
        ).sum()

    def at(self, across, z, front=False, deep=1.0, open_=0.0):
        """Points and the way out, on an oval as wide as the roots and as deep as the silhouettes."""
        middle, depth = self.depth(z)
        a = self.turn(across, front)
        a = a[0] + _ROUND * (
            a - a[0]
        )  # what is rooted at the back stays at the back, however far it swings aside
        p = np.asarray(store.MIDDLE) + across[:, None] * self.view.right
        p = p + (middle + depth * deep * np.cos(a))[:, None] * self.way
        p[:, 2] = z
        a = a * (
            1 - 0.6 * open_
        )  # hair that has swung out lies on the back and arms, it does not stand on its edge
        out = (np.sin(a) / self.half)[:, None] * self.view.right + (np.cos(a) / depth)[:, None] * self.way
        return p, unit(out)


def _shares(turns):
    """Where one group's roots stop and the next one's start: half way. The two at the ends reach out as far as in."""
    between = (turns[1:] + turns[:-1]) / 2
    return np.r_[2 * turns[0] - between[0], between, 2 * turns[-1] - between[-1]]


def _along(line, t):
    return np.stack([np.interp(t, np.linspace(0, 1, len(line)), c) for c in line.T], 1)


def _apart(z, split):
    return np.clip((split - z) / max(split - z.min(), 1e-6), 0, 1)


def _aside(q, far):
    way = np.gradient(q, axis=0)
    way /= np.maximum(np.linalg.norm(way, axis=1), 1e-9)[:, None]
    return q + np.c_[-way[:, 1], way[:, 0]] * far[:, None]


def _group(line, wide, many, split, fan):
    """The group itself, then the strands that leave it: (line, width, how far apart) for each.

    Above the split there is one body. Below it the body spreads, so it gets flatter, and the strands come out from
    under it one after another, each to its own side and its own length.
    """
    t = np.linspace(0, 1, _ROWS + 1)
    q = _along(line, t)
    apart = _apart(q[:, 1], split)
    full = wide * _LAP * (1 + (fan - 1) * block._soft(apart / 0.6))
    found = [(q, full * np.minimum(1, 1.03 - block._soft((t - 0.5) / 0.5) ** 1.3), apart)]
    start = t[np.argmax(apart > 0)] if apart.any() else 0.5
    for k in range(1, many):
        hand = 1 if k % 2 else -1
        ahead = start + (1 - start) * 0.12 * (k - 1)
        end = 1 - 0.07 * k
        s = np.linspace(0, 1, _ROWS + 1)
        q = _along(line, ahead + (end - ahead) * s)
        q = _aside(q, hand * wide * fan * (0.22 + 0.16 * (k // 2) + 0.42 * s**1.6))
        own = (
            wide
            * fan
            * (0.62 - 0.08 * k)
            * block._soft(s / 0.6)
            * np.minimum(1, 1.03 - block._soft((s - 0.45) / 0.55))
        )
        found.append((q, own, _apart(q[:, 1], split)))
    return found


def _round(p, out, wide, body, grooves=(), apart=0.0):
    """A round back whose edges turn in, so that two side by side meet in a clean furrow.

    As much hair in every section: where it spreads it lies flatter. `grooves` are where a body shows the strands it
    is made of, across it from -1 to 1: shallow where it is held together, deeper as it comes apart.
    """
    wide = np.maximum(wide, 2 * block.TIP)
    way = unit(np.gradient(p, axis=0))
    left = unit(np.cross(out, way))
    up = np.cross(way, left)
    thick = np.minimum(wide, body**2 / wide)
    rows = []
    for s in np.linspace(-1, 1, _COLUMNS[0] if len(grooves) else _COLUMNS[1]):
        high = 0.24 * (1 - s**2) - 0.16 * s**6
        for at in grooves:
            high = high - (0.08 + 0.12 * apart) * np.exp(-(((s - at) / 0.13) ** 2))
        rows.append(p + left * (wide * s / 2)[:, None] + up * (thick * high)[:, None])
    return np.stack(rows)


def _grooves(i):
    """Two or three, never evenly spaced and never the same in the group beside it."""
    return ((-0.42, 0.2), (-0.15, 0.5), (-0.5, -0.08, 0.42))[i % 3]


def _fall(context, values):
    head, where, seen = block._start(context)
    name = values.get("name") or "Hair.垂发"
    if (old := context.blend_data.objects.get(name)) is not None and block.LAID not in old:
        raise ValueError(f"{name} 已经用过了，换个名字")
    key, groups = values["view"], author._json(values.get("groups") or "{}", "groups", dict)
    edges = author._json(values.get("edges") or "{}", "edges", dict)
    if key not in seen or len(edges) != 1 or (title := next(iter(edges))) not in seen:
        raise ValueError('先用 groom.views 标定，再写 edges={"right":{"back":[[列,行],...],"front":[...]}}')
    if len(groups) < 2:
        raise ValueError("至少两组，从一边到另一边按顺序写")
    view, side = views.pair(seen, [key, title])
    told = plan.read(context.scene) or {}
    lines = {}
    for n, spec in groups.items():
        if (
            not isinstance(spec, dict)
            or "line" not in spec
            or spec.keys() - {"line", "strands", "level", "split", "front", "fan"}
        ):
            raise ValueError(
                f'{n} 写成 {{"line":[[列,行],...],"strands":3}}，还可以写 level、split、fan、front'
            )
        if told and n not in told:
            raise ValueError(f"{n} 还没写在 groom.plan 里")
        q = view.plane(locks._stroke(n, spec["line"], 2))
        flat = np.c_[(q - store.MIDDLE) @ view.right, q[:, 2]]
        fine = catmull(flat, np.linspace(0, 1, 32 * len(flat)))
        lines[n] = locks._by_length(fine, fine, np.linspace(0, 1, 129))
    both = [locks._stroke(e, edges[title][e], 2) for e in ("back", "front")]
    body = Body(view, side, *both, max(abs(q[0, 0]) for q in lines.values()) * 1.04)
    turns = {n: float(body.turn(lines[n][0, 0], groups[n].get("front", False))) for n in lines}
    order = sorted(lines, key=turns.get)
    share = _shares(np.array([turns[n] for n in order]))
    names, grids = [], []

    def grow(n, found, wide, front, deep, lift, i=None):
        for k, (q, own, apart) in enumerate(found):
            p, out = body.at(q[:, 0], q[:, 1], front, deep, apart)
            s = np.linspace(0, 1, len(q))
            far = lift * block._soft(s / 0.3) - 0.1 * wide * k
            if k:  # loose ends part front to back as well as sideways
                far = far + (1 if k % 2 else -1) * 0.55 * wide * s**1.8
            else:  # the first of it is under what holds the hair: a braid, a band, the hair above
                far = far - _TUCK * wide * (1 - block._soft(s / 0.12))
            if i is not None:  # it swings out and back in once it is free, each group in its own time
                far = far + 0.4 * wide * apart * np.sin(np.pi * (1.5 * apart + 0.35 * (i % 3)))
            p = p + out * far[:, None]
            grids.append(_round(p, out, own, wide, _grooves(i) if i is not None and not k else (), apart))
            names.append(f"{n}.{k}" if k else n)

    for i, n in enumerate(order):
        spec, line = groups[n], lines[n]
        many = int(spec.get("strands", 3))
        if not 1 <= many <= 6:
            raise ValueError(f"{n} 的 strands 写 1 到 6")
        at = view.plane(np.array([[0.0, spec.get("split", values["split"])]]))[0, 2]
        wide = body.around(share[i : i + 2], line[0, 1])
        found = _group(line, wide, many, at, float(spec.get("fan", 1.5)))
        rise = float(spec.get("level", 0)) * 0.2 * wide
        grow(n, found, wide, spec.get("front", False), 1.0, rise, i)
    low = np.median([lines[n][:, 1].min() for n in order])
    split = view.plane(np.array([[0.0, values["split"]]]))[0, 2]
    top = min(lines[n][0, 1] for n in order)
    for i in range(
        int(values["inner"])
    ):  # the hair under it: what is seen between the groups and from the front
        for j, (a, b) in enumerate(pairwise(np.linspace(-1.35, 1.35, 6 - i))):
            s = np.linspace(0, 1, 129)
            x = body.half * np.sin((a + b) / 2) * 0.95
            x = x + 0.3 * body.half * s**2 * np.sin(2.6 * np.pi * s) * (np.sign(x) or 1)
            z = top + (low - (0.12 - 0.14 * (j % 2)) * abs(split - low) - top) * s
            wide = body.around((a, b), top)
            deep = 0.55 - 0.5 * i - 0.12 * (j % 2)  # neighbours at two depths, so their edges do not meet
            grow(f"里{i + 1}{j + 1}", _group(np.c_[x, z], wide, 2, split, 1.15), wide, False, deep, 0)
    count, index = 0, []
    for g in grids:
        index.append(np.arange(count, count + g.shape[0] * g.shape[1]).reshape(g.shape[:2]))
        count += g.shape[0] * g.shape[1]
    own = np.median([np.linalg.norm(g[-1, 0] - g[0, 0]) for g in grids])
    net = block.Net(
        names,
        index,
        np.concatenate([g.reshape(-1, 3) for g in grids]),
        outlined=True,
        thick=0.1 * own,
        round=0,
    )
    if head.body is not None:
        cells = block._cells(net)
        net.points += block._toward(net.points, cells, head.body, view.eye, net.thick + 0.03, spread=True)
    obj = old or author._object(context, name)
    obj[block.LAID] = True
    said = block._write(context, obj, net, head, where, seen)
    return block._shown(
        context, values, f"{len(order)} 组分成 {len(names)} 股，上面连成一整股", obj, net, said, seen
    )


REGISTRY.add(
    Operation(
        id="groom.fall",
        label="垂下来的长发",
        description="整股头发从头上垂下来，越往下越分：整股分成组，组分成股，股收成尖。上端按宽度分满，不留缝也不留尖头",
        params=(
            Param(
                "groups",
                "str",
                'JSON，从一边到另一边：{"左":{"line":[[列,行],...],"strands":3,"level":1}}。line 是这组的中线，从头上画到发尾；'
                "level 大的压在外面；从耳后绕到前面的写 front:true；fan 是散开后变宽几倍（默认 1.5）。不用写宽，上端由相邻的组平分",
            ),
            Param(
                "edges",
                "str",
                '侧面图里整股的后边和前边：{"right":{"back":[[列,行],...],"front":[[列,行],...]}}',
            ),
            Param("split", "float", "从哪一行开始分开（line 那张图的行）"),
            Param("view", "str", "line 画在哪张图上", default="back"),
            Param("inner", "int", "里面垫几层直的", default=1, min=0, max=2),
            Param("name", "str", "这组头发的名字", default=""),
            block._LOOK,
        ),
        run=_fall,
    )
)
