# SPDX-License-Identifier: GPL-3.0-only
"""The guide: a net round any head that hair is drawn on. Every group of hair has one of its own.

What it can do follows the hair guide of VRoid Studio (height, offset, fit to head front/back and left/right, points to
drag, move / turn / scale); the code is our own. It is measured from the head mesh it is given and knows no character.

A place on it is (x, y, lift): x, y as seen from above with the crown at 0 and the lower rim at distance 1, -y the face;
lift is the distance over the net. As an angle: 0 is the front, 90 the side of +x, 180 the back.
All lengths are head units (store.HEAD is the height of the head).
"""

from __future__ import annotations

import numpy as np
from mathutils.bvhtree import BVHTree

from .store import HEAD, unit
from .store import slider as _p

ASIDE, ROOM = 1.0, 0.08  # how far the net gives way to the body at most, and how far off it then hangs
CLOSER = 1.7  # steps lie closer near the crown, where a tail turns sharply
ROUND, DOWN = 96, 64  # the net: columns round the head, steps from crown to rim
AT = (np.arange(DOWN + 1) / DOWN) ** CLOSER  # how far down each step is, from 0 to 1
COLUMNS, ROWS = 8, 6  # the points to drag: every 45 degrees, five rows below the crown


PARAMS = {
    "height": _p("网往下多长，1 是一个头高", 0.1, 5, 1.0),
    "offset": _p("离头多远", 0, 1, 0.05),
    "fit_y": _p("前后贴头，0 从最宽处直垂，1 跟着头收进去", 0, 1, 0),
    "fit_x": _p("左右贴头", 0, 1, 0),
    "flare": _p("下摆往外张，负数往里收", -0.5, 1, 0),
    "tie_down": _p("扎在头上多低的地方，0 不扎（罩着整个头），0.5 约在最宽处", 0, 1, 0),
    "tie_angle": _p("扎在哪一边，度；90 角色左边，180 正后", -360, 360, 180),
    "tie_out": _p("扎起来以后离头多远，0 贴着头", 0, 3, 0),
    "clear": _p("碰到肩膀和后背时让开，0 直着穿过去", 0, 1, 1),
    "move_x": _p("整张左右移", -5, 5, 0),
    "move_y": _p("整张前后移，负数往脸前", -5, 5, 0),
    "move_z": _p("整张上下移", -8, 5, 0),
    "turn_x": _p("整张前后倾，度", -180, 180, 0),
    "turn_y": _p("整张左右倾，度", -180, 180, 0),
    "turn_z": _p("整张水平转，度", -180, 180, 0),
    "size_x": _p("左右缩放", 0.05, 4, 1),
    "size_y": _p("前后缩放", 0.05, 4, 1),
    "size_z": _p("上下缩放", 0.05, 4, 1),
}


def tree_of(points, faces):
    """A tree to shoot at. Numbers from numpy have to become plain ones first."""
    return BVHTree.FromPolygons(np.asarray(points, float).tolist(), [tuple(map(int, f)) for f in faces])


def polar(angle, down):
    """(degrees, 0..1) -> x, y of the net seen from above."""
    a = np.radians(angle)
    return np.stack([np.sin(a) * down, -np.cos(a) * down], -1)


def catmull(points, t, closed=False):
    """A smooth curve through points at even steps; t in 0..1."""
    p = np.asarray(points, float)
    n = len(p) if closed else len(p) - 1
    if n < 1:
        return np.repeat(p, len(t), 0)
    s = np.clip(np.asarray(t, float) * n, 0, n - 1e-9)
    i = s.astype(int)
    u = (s - i).reshape(-1, *[1] * (p.ndim - 1))
    if closed:
        a, b, c, d = (p[(i + k) % n] for k in (-1, 0, 1, 2))
    else:
        q = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
        a, b, c, d = (q[i + k] for k in range(4))
    return 0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u**2 + (3 * b - a - 3 * c + d) * u**3)


class Head:
    """The head as a smooth form: how far out it goes, for every way round and every step from the crown to under the
    chin. Nose, ears and lashes are averaged away; the solver keeps the hair out of those.
    `body`: (points, faces) of what long hair has to hang clear of."""

    def __init__(self, points, faces, body=None, blur=0.13):
        self.body = None
        if body is not None:
            self.body = tree_of(*body)
        points = np.asarray(points, float)
        low, high = points.min(0), points.max(0)
        self.top, self.bottom = float(high[2]), float(low[2])
        tall = high[2] - low[2]
        front = (points[:, 1] < low[1] + 0.45 * (high[1] - low[1])) & (points[:, 2] < low[2] + 0.75 * tall)
        self.face = points[front].min(0), points[front].max(0)  # chin to forehead, without the ears
        skull = points[points[:, 2] > low[2] + 0.45 * tall]
        middle = (skull.min(0) + skull.max(0)) / 2
        self.middle = np.array([middle[0], middle[1], low[2] + 0.55 * tall])
        self.tree = tree = tree_of(points, faces)
        n = 2400
        z = 1 - 2 * (np.arange(n) + 0.5) / n
        a = np.pi * (1 + 5**0.5) * np.arange(n)
        ways = np.c_[np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z]
        reach = 4 * float(np.linalg.norm(high - low))
        far = np.full(n, np.nan)
        for i, w in enumerate(ways):
            hit = tree.ray_cast((self.middle + w * reach).tolist(), (-w).tolist())[0]
            if hit is not None:
                far[i] = (np.array(hit) - self.middle) @ w
        ok = np.isfinite(far) & (far > 0)
        if ok.sum() < n / 3:
            raise ValueError("量不出头的形状：头的网格要大致包住自己的中心")
        steep = np.linspace(0, np.pi * 0.86, 70)
        round_ = np.arange(ROUND) * 2 * np.pi / ROUND
        s, c = np.sin(steep)[None], np.cos(steep)[None]
        grid = np.stack(
            [s * np.sin(round_)[:, None], -s * np.cos(round_)[:, None], np.repeat(c, ROUND, 0)], -1
        )
        weight = np.exp((grid.reshape(-1, 3) @ ways[ok].T - 1) / blur**2)
        smooth = (weight @ far[ok] / weight.sum(1)).reshape(ROUND, -1)
        self.out, self.up = smooth * s, self.middle[2] + smooth * c
        self.up = np.minimum.accumulate(self.up, 1)


class Guide:
    def __init__(self, head: Head, params=None, points=None):
        g = {k: float((params or {}).get(k, p["start"])) for k, p in PARAMS.items()}
        self.params, self.head = g, head
        round_ = np.arange(ROUND) * 2 * np.pi / ROUND
        fit = g["fit_x"] * np.sin(round_) ** 2 + g["fit_y"] * np.cos(round_) ** 2
        rim = head.top - g["height"] * HEAD
        hold = head.bottom + 0.22 * (head.top - head.bottom)  # under this the head is chin and neck
        net = np.empty((ROUND, DOWN + 1, 3))
        for i, a in enumerate(round_):
            on = head.up[i] >= hold
            out, up = head.out[i][on], head.up[i][on]
            widest = np.maximum.accumulate(out)
            out = widest + (out - widest) * fit[i]
            low = min(rim, hold) - 1.0
            out, up = (
                np.append(out, np.full(24, out[-1])),
                np.append(up, np.linspace(up[-1], low, 25)[1:]),
            )
            line = np.stack([out, up], 1)
            way = unit(np.gradient(line, axis=0))
            line = line + np.stack([-way[:, 1], way[:, 0]], 1) * g["offset"]
            line[0, 0] = 0  # all columns meet at the crown
            under = np.maximum(0, head.middle[2] - line[:, 1])
            line[:, 0] = np.maximum(0.02 * (np.arange(len(line)) > 0), line[:, 0] + g["flare"] * under)
            n = 1 + int(np.argmax(line[1:, 1] <= rim))
            t = (line[n - 1, 1] - rim) / max(line[n - 1, 1] - line[n, 1], 1e-9)
            line = np.vstack([line[:n], line[n - 1] + (line[n] - line[n - 1]) * np.clip(t, 0, 1)])
            far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
            at = AT * far[-1]
            o, u = np.interp(at, far, line[:, 0]), np.interp(at, far, line[:, 1])
            net[i] = np.stack([head.middle[0] + np.sin(a) * o, head.middle[1] - np.cos(a) * o, u], 1)
        net[:, 0] = net[:, 0].mean(0)
        if points:
            net = net + self._dragged(points)
        pivot = net[0, 0].copy()  # the crown stays where it is
        net = (net - pivot) * [g["size_x"], g["size_y"], g["size_z"]]
        turn = np.eye(3)
        for axis, key in enumerate(("turn_x", "turn_y", "turn_z")):
            a = np.radians(g[key])
            m, (j, k) = np.eye(3), [q for q in range(3) if q != axis]
            m[j, j] = m[k, k] = np.cos(a)
            m[j, k], m[k, j] = (-np.sin(a), np.sin(a)) if axis != 1 else (np.sin(a), -np.sin(a))
            turn = m @ turn
        net = net @ turn.T
        self.turn, self.size = turn, np.array([g["size_x"], g["size_y"], g["size_z"]])
        if g["tie_down"]:
            # the whole net stands beside the head: its crown level with the place it is tied, its near side `tie_out` off
            whole = Guide(head, {"offset": 0.03, "fit_x": 1, "fit_y": 1, "clear": 0})
            place = whole.put(polar(g["tie_angle"], g["tie_down"])[None])[0]
            a = np.radians(g["tie_angle"])
            way = np.array([np.sin(a), -np.cos(a), 0])
            pivot = place + way * (g["tie_out"] - float((net[:, AT <= 0.5] @ way).min()))
        self.net = net + pivot + [g["move_x"], g["move_y"], g["move_z"]]
        if g["clear"] and head.body is not None:
            self._clear(way if g["tie_down"] else None)
        # the way from crown to rim, on average
        self.reach = float(np.linalg.norm(np.diff(self.net, axis=1), axis=-1).sum(1).mean())
        self._normals()
        self._tree = None
        self.axis = None
        if g[
            "tie_down"
        ]:  # tied hair hangs round a middle of its own, from where the net is as wide as it is deep
            middle = self.net.mean(0)
            wide = np.linalg.norm(self.net - middle, axis=-1).mean(0)
            deep = np.linalg.norm(middle - middle[0], axis=1)
            self.axis = middle[min(int(np.argmax(deep >= wide)), DOWN - 8) :: 4].tolist()

    def _clear(self, tied):
        """Hang over the shoulders and not through them. A tail gives way as a whole, a net round the head where it has to."""
        head, net = self.head, self.net
        way = net - head.middle if tied is None else np.broadcast_to(tied, net.shape)
        way = unit(way * [1, 1, 0])
        need = np.zeros(net.shape[:2])
        for i, j in np.argwhere(net[:, :, 2] < head.middle[2]):
            w = way[i, j]
            hit = head.body.ray_cast((net[i, j] + w * ASIDE).tolist(), (-w).tolist(), ASIDE + ROOM)
            # a hit from the inside: the body goes on further than that (an arm held out), nothing to get round
            if hit[0] is not None and hit[1].dot((-w).tolist()) < 0:
                need[i, j] = ASIDE + ROOM - hit[3]
        if not need.any():
            return
        if tied is not None:
            need[:] = need.max(0)
        need = np.maximum.accumulate(need, 1)  # what hangs over an edge falls straight from there
        for axis, wide in ((0, 5), (1, 7)):
            if axis == 0 and tied is not None:
                continue
            row = np.arange(-2 * wide, 2 * wide + 1)
            weight = np.exp(-((row / wide) ** 2))
            pad = np.pad(
                need,
                [(2 * wide,) * 2 if k == axis else (0, 0) for k in (0, 1)],
                mode="edge" if axis else "wrap",
            )
            pad = np.stack([np.roll(pad, k, axis) for k in range(-wide, wide + 1)]).max(0)
            need = np.apply_along_axis(np.convolve, axis, pad, weight / weight.sum(), "valid")
        self.net = net + way * (self.params["clear"] * need)[..., None]

    @staticmethod
    def _dragged(points):
        """{"column,row": [x, y, z]} -> a move for every point of the net. Row 0 is the crown, one point for all columns."""
        d = np.zeros((COLUMNS, ROWS, 3))
        for key, move in points.items():
            c, r = map(int, key.split(","))
            d[slice(None) if r == 0 else c, r] = move
        d = catmull(d, np.arange(ROUND) / ROUND, closed=True)
        return np.swapaxes(catmull(np.swapaxes(d, 0, 1), AT), 0, 1)

    def fitted(self, tree, sink=0.0, far=1.2):
        """The points to drag so that this net takes the outer form of what `tree` holds, `sink` under it. Where there is
        nothing to follow it goes on as it does beside it."""
        turn, down = np.arange(COLUMNS) * 360 / COLUMNS, np.arange(ROWS) / (ROWS - 1)
        move = np.full((COLUMNS, ROWS), np.nan)
        for c, r in np.ndindex(COLUMNS, ROWS):
            a, d = np.meshgrid(
                turn[c] + np.linspace(-14, 14, 5), np.clip(down[r] + np.linspace(-0.07, 0.07, 5), 0, 1)
            )
            q = polar(a.ravel(), d.ravel())
            found = []
            for p, w in zip(self.put(q), self.out(q), strict=True):
                hit = tree.ray_cast((p + w * far).tolist(), (-w).tolist(), 1.6 * far)
                if hit[0] is not None:
                    found.append(far - hit[3])
            if len(found) > 8:
                move[c, r] = np.quantile(found, 0.6) - sink
        if not np.isfinite(move).any():
            raise ValueError("引导面四周没有找到可以贴的头发")
        gap = ~np.isfinite(move)
        for _ in range(60):  # what is missing spreads in from its neighbours
            pad = np.pad(
                np.pad(move, ((1, 1), (0, 0)), mode="wrap"), ((0, 0), (1, 1)), constant_values=np.nan
            )
            near = np.stack([pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]])
            have = np.isfinite(near)
            mean = np.where(have, near, 0).sum(0) / np.maximum(have.sum(0), 1)
            move = np.where(gap & have.any(0), mean, move)
        move[:, 0] = move[:, 0].mean()
        out = self.out(polar(np.repeat(turn, ROWS), np.tile(down, COLUMNS))).reshape(COLUMNS, ROWS, 3)
        d = out * np.nan_to_num(move)[..., None]
        return {f"{c},{r}": d[c, r].round(4).tolist() for c, r in np.ndindex(COLUMNS, ROWS) if r or not c}

    def _normals(self):
        n = self.net
        along = np.gradient(n, axis=1)
        around = np.roll(n, -1, 0) - np.roll(n, 1, 0)
        out = np.cross(along, around)
        out[:, 0] = unit(out[:, 1]).mean(0)
        self.normal = unit(out)

    def _mix(self, table, q):
        q = np.asarray(q, float)
        down = np.clip(np.linalg.norm(q, axis=-1), 0, 1) ** (1 / CLOSER) * DOWN
        a = (np.arctan2(q[..., 0], -q[..., 1]) / (2 * np.pi) % 1) * ROUND
        i, j = np.minimum(a.astype(int), ROUND - 1), np.minimum(down.astype(int), DOWN - 1)
        u, v = (a - i)[..., None], (((down / DOWN) ** CLOSER - AT[j]) / (AT[j + 1] - AT[j]))[..., None]
        k = (i + 1) % ROUND
        return (table[i, j] * (1 - u) + table[k, j] * u) * (1 - v) + (
            table[i, j + 1] * (1 - u) + table[k, j + 1] * u
        ) * v

    def out(self, q):
        return unit(self._mix(self.normal, q))

    def put(self, q, lift=0.0):
        """Beyond the rim the hair goes on the way it was going."""
        q = np.asarray(q, float)
        far = np.linalg.norm(q, axis=-1, keepdims=True)
        over = np.maximum(far - 1, 0)
        rim = q / np.maximum(far, 1e-9)
        place = self._mix(self.net, q)
        if over.any():
            step = self._mix(self.net, rim) - self._mix(self.net, rim * (1 - 2 / DOWN))
            place = place + step * over * DOWN / 2
        return place + self.out(q) * np.asarray(lift, float)[..., None]

    def mesh(self):
        """The net as points and faces, crown first."""
        n = self.net
        points = np.concatenate([n[:1, 0], n[:, 1:].reshape(-1, 3)])
        at = 1 + np.arange(ROUND)[:, None] * DOWN + np.arange(DOWN)[None]
        nxt = np.roll(at, -1, 0)
        faces = [(0, int(a), int(b)) for a, b in zip(at[:, 0], nxt[:, 0], strict=True)]
        faces += np.stack([at[:, :-1], at[:, 1:], nxt[:, 1:], nxt[:, :-1]], -1).reshape(-1, 4).tolist()
        return points, faces

    def _search(self):
        if self._tree is None:
            points_, faces = self.mesh()
            tri = [t for f in faces for t in ((f,) if len(f) == 3 else (f[:3], (f[0], f[2], f[3])))]
            self._tri = np.array(tri, int)
            self._at = points_
            a, r = np.meshgrid(np.arange(ROUND) * 360 / ROUND, AT[1:], indexing="ij")
            self._flat = np.concatenate([np.zeros((1, 2)), polar(a, r).reshape(-1, 2)])
            self._tree = BVHTree.FromPolygons(points_.tolist(), self._tri.tolist())
        return self._tree

    def meet(self, place, eye, behind=False):
        """Where the line of sight through `place` meets the net, on the side of the eye or on the far one. A line that
        passes the net by ends beside it, where it comes nearest."""
        tree, place, eye = self._search(), np.asarray(place, float), np.asarray(eye, float)
        way = eye if behind else -eye
        hit = tree.ray_cast((place - way * 4 * HEAD).tolist(), way.tolist(), 8 * HEAD)[0]
        if hit is not None:
            return np.array(hit)
        reach, at = 2.0 * HEAD, 0.0
        for _ in range(3):
            steps = at + np.linspace(-reach, reach, 81)
            far = [tree.find_nearest((place + eye * s).tolist())[3] for s in steps]
            at, reach = steps[int(np.argmin(far))], reach / 40
        return place + eye * at

    def locate(self, points):
        """Places in space -> (x, y of the nearest place on the net, distance over it, the way out there). The other way
        round from `put`, beyond the rim as well."""
        self._search()
        points = np.asarray(points, float).reshape(-1, 3)
        near, face = np.empty((len(points), 3)), np.empty(len(points), int)
        for i, p in enumerate(points.tolist()):
            hit = self._tree.find_nearest(p)
            near[i], face[i] = hit[0], hit[2]
        t = self._tri[face]
        a, b, c = (self._at[t[:, k]] for k in range(3))
        u, v, w = b - a, c - a, near - a
        uu, uv, vv, wu, wv = ((x * y).sum(1) for x, y in ((u, u), (u, v), (v, v), (w, u), (w, v)))
        size = uu * vv - uv * uv + 1e-18
        s, r = (vv * wu - uv * wv) / size, (uu * wv - uv * wu) / size
        q = (self._flat[t] * np.stack([1 - s - r, s, r], 1)[..., None]).sum(1)
        way = self.out(q)
        off = points - near
        far = np.linalg.norm(q, axis=1)
        past = np.nonzero(far > 1 - 1e-4)[0]
        if len(past):  # it goes on beyond the rim the way it was going
            rim = q[past] / far[past, None]
            step = (self._mix(self.net, rim) - self._mix(self.net, rim * (1 - 2 / DOWN))) * DOWN / 2
            over = np.maximum((off[past] * step).sum(1) / ((step * step).sum(1) + 1e-12), 0)
            q[past] = rim * (1 + over)[:, None]
            off[past] -= step * over[:, None]
        return q, (off * way).sum(1), way
