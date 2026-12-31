# SPDX-License-Identifier: GPL-3.0-only
"""Hair that comes out of an opening in the hair it grows from, the way kensyouen_Y lifts small locks out of the big form.

A strip of the outside, two faces wide, is lifted: its sides stay where they are, its middle rises more and more towards
the lip, and at the lip it leaves the hair it lies on. The lock is drawn on out of the gap under the lip. So its root is
the big form itself, there is no hole and no plug in it (x.com/kensyouen_Y/status/2126241967948611995, from 2:20 on), and
  - the hair stays one body, whose small locks are held by what they grow from when it is bound to bones or simulated;
  - every face still has four sides, every edge two faces.
The rings are numbered on from the row of the opening, as the rows of the sheet are: see `store.mark`.
"""

from __future__ import annotations

import numpy as np

from .guide import catmull, tree_of, unit
from .sheet import EDGE, Line, _smooth, _thick, lock_of, small
from .strand import _frames, _places

LIFTED = 2  # how many rows of faces rise towards the lip, if there are as many
EASE = 0.22  # the part of the lock over which the hole's width and place go over into the drawn ones


def _outside(x):
    """{number of a face on the outside: (lock, column, row, corners: upper left, lower left, lower right, upper right)}."""
    where = {}
    for lock, lines in enumerate(x[5]["lines"]):
        for c in range(len(lines) - 1):
            for r in range(len(lines[0]) - 1):
                q = (lines[c][r], lines[c][r + 1], lines[c + 1][r + 1], lines[c + 1][r])
                if min(q) >= 0 and len(set(q)) == 4:
                    where[frozenset(q)] = (lock, c, r, q)
    return {n: where[frozenset(f)] for n, f in enumerate(x[1]) if len(f) == 4 and frozenset(f) in where}


def _opening(x, root, out, source, name):
    """The two faces side by side whose middle is nearest to the root, first the left one."""
    points, tips = np.asarray(x[0], float), set(x[4])
    faces = _outside(x)
    if source:
        known = {lock_of(n) for n in x[5]["name"]}
        if source not in known:
            raise ValueError(f"{name}要从{source}破出来，但没有这一束；现有：{'、'.join(sorted(known))}")
    left = {(q[0], q[1]): n for n, (*_, q) in faces.items()}  # by its left edge, the upper corner first
    best, far = None, np.inf
    for n, (lock, _, r, q) in faces.items():
        other = left.get((q[3], q[2]))
        if other is None or r < 1 or (tips & {*q, *faces[other][3]}):
            continue
        if source and source not in (lock_of(x[5]["name"][k]) for k in (lock, faces[other][0])):
            continue
        a, b = points[q[3]], points[q[2]]
        normal = np.cross(b - a, points[faces[other][3][3]] - points[q[0]])
        off = np.linalg.norm((a + b) / 2 - root)
        if normal @ out < 0:  # the other side of the head, or of a thin lock
            off += 0.5
        if lock != faces[other][0]:  # over the edge between two locks only if there is no room beside it
            off += 0.35
        if off < far:
            best, far = (n, other), off
    if best is None:
        raise ValueError(f"{name}找不到能开口的面：换个起点，或把那一束的段数加多")
    return best, far, faces


def _strip(x, faces, n, other, up):
    """The three columns of points from the hinge to the lip, the faces between them, and the row of the lip."""
    lines, found = x[5]["lines"], {(w, c, r): k for k, (w, c, r, _) in faces.items()}
    (a, ca, r, _), (b, cb, rb, _) = faces[n], faces[other]
    step, rows = (1 if up else -1), [r]
    while len(rows) < LIFTED:
        k = rows[-1] + step
        both = found.get((a, ca, k)), found.get((b, cb, k + rb - r))
        if k < 1 or None in both or lines[a][ca + 1][k] != lines[b][cb][k + rb - r]:
            break
        rows.append(k)
    rows.reverse()  # from the hinge on
    along = [k + (1 if up else 0) for k in rows] + [r + (0 if up else 1)]
    columns = [
        [lines[a][ca][k] for k in along],
        [lines[a][ca + 1][k] for k in along],
        [lines[b][cb + 1][k + rb - r] for k in along],
    ]
    cells = [(found[a, ca, k], found[b, cb, k + rb - r]) for k in rows]
    if up:  # seen from the other end right and left change places
        columns.reverse()
        cells = [c[::-1] for c in cells]
    return columns, [f for c in cells for f in c], along[-1]


def _lift(line, v, strip, out, own):
    """Raise the strip and open its lip, which is as wide as the lock wants to be: the strip runs together towards it. New
    points: the three of the lip and the middle one just before it."""
    many = len(strip[0]) - 1
    high = max(1.6 * float(_thick(line, np.array([0.4]))[0][0]), 0.02)
    left, middle, right = strip
    v = v.copy()
    begin = len(v)
    lip = [begin, begin + 1, begin + 2]
    low = v[[left[-1], middle[-1], right[-1]]]
    before = low - v[[left[-2], middle[-2], right[-2]]]
    half = 0.5 * np.linalg.norm(low[2] - low[0])
    if isinstance(line, FreeLine):
        outward = unit(np.cross(before[1], low[2] - low[0]))
        out = unit((outward if outward @ out >= 0 else -outward) + 0.2 * out)
        high = min(high, 0.8 * half, 0.45 * np.linalg.norm(before[1]))
    size = np.clip(1.25 * own / max(half, 1e-9), 0.45, 1)
    new = low[1] + (low - low[1]) * size + 0.18 * before + np.outer([EDGE * high, high, EDGE * high], out)
    raised = low[1] + out * high * 0.85
    for k in range(1, many):
        v[middle[k]] += out * high * _smooth(np.array([k / (many + 1)]))[0]
    inner = [*middle[:-1], begin + 3]
    changed = []
    for k in range(many):
        changed.append((left[k], left[k + 1], inner[k + 1], inner[k]))
        changed.append((inner[k], inner[k + 1], right[k + 1], right[k]))
    extra = [(left[-1], lip[0], lip[1], inner[-1]), (inner[-1], lip[1], lip[2], right[-1])]
    ring = [*lip, right[-1], middle[-1], left[-1]]
    return np.concatenate([v, new, raised[None]]), ring, changed, extra


class FreeLine:
    """A lock off the guide. Follow its measured centre and half-width by arc length, even past a turn."""

    def __init__(self, points, half, out, hair):
        self.points, self.half, self.out, self.hair = points, half, out, hair
        self.t = np.linspace(0, 1, 16 * len(points))
        steps = np.diff(catmull(points, self.t), axis=0)
        self.s = np.r_[0, np.cumsum(np.linalg.norm(steps, axis=1))]
        self.long = float(self.s[-1])

    def middle(self, s):
        return catmull(self.points, np.interp(s, self.s, self.t))

    def own(self, s):
        return np.maximum(0, catmull(self.half, np.interp(s, self.s, self.t)))

    def frame(self, s):
        return None, np.broadcast_to(self.out, (len(s), 3))


def grow(guide, x, name, points, hair, under=None, source=""):
    """The mesh `x` with one more lock, drawn on the guide like any other, coming out of an opening where it begins."""
    return grow_line(x, name, Line(guide, name, points, hair, under), source)


def _turned(v, a, b):
    """`v` turned the way that takes direction `a` to `b`."""
    axis, c = np.cross(a, b), float(a @ b)
    if c < -0.999:
        return v
    return v * c + np.cross(axis, v) + axis * (axis @ v) / (1 + c)


def _rooted(mouth, rows, down, lead, out, tree, part=0.3):
    """The rows from the opening to the drawn line. They leave along `lead`, turn into the line in one curve and roll
    evenly from the lie of the mouth to that of the line, so nothing is hooked or wrung; over the hair they come out
    of they keep above it. Rows further down than `part` stay where they were drawn."""
    rows = np.array(rows)
    m = int(np.clip(np.searchsorted(down, part), 2, len(rows) - 3))
    middle = lambda r: (r[:3] + r[:2:-1]).mean(0) / 2  # noqa: E731
    first, last = middle(mouth), middle(rows[m])
    end = unit(middle(rows[m + 1]) - middle(rows[m - 1]))
    out, lead, long = unit(np.asarray(out, float)), unit(lead), np.linalg.norm(last - first)
    # the first row lies past the lower edge of the opening, or the underside would have to turn back
    begin = float(np.clip(1.3 * np.linalg.norm(mouth[4] - mouth[1]) / max(long, 1e-9), 0.1, 0.6))
    share = np.linspace(0, 1, m + 1)
    u = (begin + (1 - begin) * share)[:, None]
    way = (2 * u**3 - 3 * u**2 + 1) * first + (u**3 - 2 * u**2 + u) * long * lead
    way += (3 * u**2 - 2 * u**3) * last + (u**3 - u**2) * long * end
    run = unit(np.gradient(np.concatenate([first[None], way]), np.r_[0, u[:, 0]], axis=0))

    def frame(across, along):
        a = unit(across - (across @ along) * along)
        return a, np.cross(a, along)

    across = [frame(mouth[2] - mouth[0], lead)[0]]
    before = lead
    for r in run[1:]:
        across.append(frame(_turned(across[-1], before, r), r)[0])
        before = r

    def hand(ring, along):
        return np.cross(ring[2] - ring[0], along) @ (ring[1] - ring[4])

    if (
        hand(mouth, lead) * hand(rows[m], end) < 0
    ):  # wound the other way round, it would have to pass through itself
        rows = rows[:, [2, 1, 0, 5, 4, 3]]
    a, n = frame(across[-1], run[-1])
    own = rows[m][2] - rows[m][0]
    if own @ a < 0:  # the lie of the line is the other way up: half a turn less to go
        rows = rows[:, [3, 4, 5, 0, 1, 2]]
        own = rows[m][2] - rows[m][0]
    roll = float(np.arctan2(own @ n, own @ a))
    ends = []
    for ring, c, side, along in ((mouth, first, across[0], lead), (rows[m], last, unit(own), end)):
        a, n = frame(side, along)
        ends.append(np.stack([(ring - c) @ a, (ring - c) @ n, (ring - c) @ along], 1))
    made, lift = [], []
    for k in range(m):
        t = float(_smooth(share[k]))  # the first row still lies as the mouth does
        a, n = frame(across[k + 1], run[k + 1])
        a, n = a * np.cos(roll * t) + n * np.sin(roll * t), n * np.cos(roll * t) - a * np.sin(roll * t)
        flat = ends[0] * (1 - t) + ends[1] * t
        made.append(way[k] + flat[:, :1] * a + flat[:, 1:2] * n + flat[:, 2:] * run[k + 1])
        need = 0.5 * np.ptp(flat[:, 1]) * min(1.0, (k + 1) / 2)
        # only what it lies on: hair that hangs over the opening is further off
        hit = tree.ray_cast((way[k] + 0.08 * out).tolist(), (-out).tolist(), 0.16)
        lies = hit[0] is not None and hit[1].dot(out.tolist()) > 0.3
        lift.append((max(need - 0.08 + hit[3], 0) if lies else 0) * out)
    lift = np.array([np.zeros(3), *lift, np.zeros(3)])
    for _ in range(2):
        lift[1:-1] = np.where(
            np.linalg.norm(lift[1:-1], axis=1)[:, None]
            >= np.linalg.norm(lift[:-2] + lift[2:], axis=1)[:, None] / 2,
            lift[1:-1],
            (lift[:-2] + lift[2:]) / 2,
        )
    rows[:m] = np.array(made) + lift[1:-1, None]
    return rows


def grow_line(x, name, line, source, *, clear=None):
    """Lift the same two-face lip for a line on the guide or a free curve in space."""
    s0 = line.middle(np.array([0.0]))[0]
    out = line.frame(np.array([0.0]))[1][0]
    (n, other), _, faces = _opening(x, s0, out, source, name)
    v = np.asarray(x[0], float)
    q = faces[n][3]
    early = line.middle(np.array([0.0, 0.3 * line.long]))
    up = (early[1] - early[0]) @ (v[q[2]] - v[q[3]]) < 0  # it goes up: then the upper edge is the lip
    strip, cells, row = _strip(x, faces, n, other, up)
    v, ring, changed, extra = _lift(line, v, strip, out, float(line.own(np.array([0.3 * line.long]))[0]))
    upper, lower = v[ring[:3]], v[ring[:2:-1]]

    many = max(4, round(line.hair["smoothness"]))
    # the first ring lies past the lower edge of the hole, or the underside would have to turn back
    first = min(1.2 * float(np.linalg.norm(lower[1] - upper[1])), 0.35 * line.long)
    fine = np.linspace(first, line.long, 97)
    s = first + _places(line.middle(fine), fine - first, many - 1) * (line.long - first)
    ease = 1 - _smooth(s / (EASE * line.long))
    middle = line.middle(np.r_[0, s])
    middle += (upper[1] - middle[0]) * np.r_[1, ease][:, None]
    _, up = line.frame(np.r_[0, s])
    _, up, left = _frames(middle, up)
    across = -left
    if across[1] @ (upper[2] - upper[0]) < 0:
        across = -across
    hole = 0.5 * np.linalg.norm(upper[2] - upper[0])
    own = line.own(s)
    wide = own + (hole - own) * ease
    middle[1:] += up[1:] * (0.8 * _thick(line, s)[1] * ease)[:, None]  # it comes out over what it grows from
    shape = np.maximum(own / max(own.max(), 1e-9), 0) ** 0.6
    outer, inner = _thick(line, s + 0.4)  # as thick from the start as a lock is that begins under the skin
    rows = []
    for k in range(many):
        m, a, w = middle[k + 1], across[k + 1], up[k + 1]
        at = []
        for side, high in ((-1, EDGE), (0, 1), (1, EDGE)):
            at.append(m + a * side * wide[k] + w * high * outer[k] * shape[k])
        for side, high in ((1, EDGE), (0, 1), (-1, EDGE)):
            at.append(m + a * side * wide[k] - w * high * inner[k] * shape[k])
        rows.append(np.array(at))
    rows[-1] = small(rows)
    if isinstance(line, FreeLine):
        # Carry all six edges out of the lip before turning into the drawing's frame.
        forward = unit(lower[1] - x[0][strip[1][-2]])
        lead = unit(forward + 0.3 * unit(upper[1] - lower[1]))
        rows = _rooted(v[ring], rows, s / line.long, lead, out, tree_of(v, x[1]))
    if clear is not None:
        rows = clear(np.asarray(rows))

    begin, net = len(v), np.array([ring] + [[len(v) + 6 * k + c for c in range(6)] for k in range(many)])
    kept, owner = list(x[1]), list(x[5]["face"])
    was = kept[n]  # the hair it grows from may be wound the other way round, then so are all the new faces
    way = 1 if was[(was.index(q[0]) + 1) % 4] == q[1] else -1
    for cell, f in zip(cells, changed, strict=True):
        kept[cell] = f[::way]
    me = len(x[5]["name"])
    kept += [f[::way] for f in extra]
    owner += [me] * len(extra)
    for r in range(many):
        for c in range(6):
            d = (c + 1) % 6
            kept.append((int(net[r, c]), int(net[r + 1, c]), int(net[r + 1, d]), int(net[r, d]))[::way])
            owner.append(me)
    meta = dict(x[5])
    meta["name"] = [*meta["name"], name]
    meta["split"] = [*meta["split"], (row, row)]
    meta["lines"] = [*meta["lines"], [[-1] * row + net[:, c].tolist() for c in range(3)]]
    meta["face"] = owner
    at = [(me, c, row) for c in (0, 1, 2, 1)]
    at += [(me, c, row + 1 + k) for k in range(many) for c in range(6)]
    meta["at"] = np.concatenate([np.asarray(meta["at"], int), np.array(at, int)])
    tips = [*x[4], *range(begin + 6 * (many - 1), begin + 6 * many)]
    return np.concatenate([v, *rows]), kept, None, x[3], tips, meta


def bodies(faces, many):
    """Which body every point belongs to, for points that hang together by faces: numbers from 0."""
    up = np.arange(many)

    def top(i):
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i

    for f in faces:
        a = top(f[0])
        for b in f[1:]:
            b = top(b)
            if a != b:
                up[max(a, b)] = min(a, b)
                a = min(a, b)
    at = np.array([top(i) for i in range(many)], int)
    return np.unique(at, return_inverse=True)[1]


def loose(meshes):
    """[[names of the locks of one body], ..] over all meshes, the biggest first. A lock is a stroke with all its points."""
    out = []
    for x in meshes.values():
        body = bodies(x[1], len(x[0]))
        found: dict = {}
        for f, own in zip(x[1], x[5]["face"], strict=False):
            found.setdefault(int(body[f[0]]), {})[lock_of(x[5]["name"][own])] = True
        out += [list(q) for q in found.values()]
    return sorted(out, key=len, reverse=True)


def said(meshes):
    """What there is to say about hair that lies about in pieces, and how to do it otherwise; nothing when it is whole."""
    whole = loose({k: x for k, x in meshes.items() if any(x[5]["lines"])})
    alone = [q[0] for q in whole if len(q) == 1]
    if len(alone) < 2:
        return ""
    some = "、".join(alone[:4]) + ("…" if len(alone) > 4 else "")
    return (
        f"头发碎成 {len(whole)} 张网，{len(alone)} 束各是各的（{some}）：绑骨骼和解算时会散开。"
        "用 groom.hood 画成一张罩子，碎发写 from，从破口里长出来"
    )
