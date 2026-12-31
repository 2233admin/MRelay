# SPDX-License-Identifier: GPL-3.0-only
"""Operators for cartoon hair made of mesh locks, to be stacked in any order. They know nothing about one character.

The set follows the operators of a groom plug-in (Ornatrix; only what its manual says they do, none of its code). There an
operator moves thin strands; here every lock has one guide, the middle of its rings. An operator bends the guide and the
rings ride along: turned with it, never sheared. A lock is only bent below the fork where it leaves its sheet; above it the
points belong to its neighbours as well.

Every operator also takes `group`, `lock` and `side` ("左" x > 0, "右" x < 0) for which locks, and `from` (0..1), how far
down it begins. Lengths are in units of a head 2.6 high, see store.py.
"""

from __future__ import annotations

import zlib

import numpy as np

from .store import MIDDLE, lock_of, slider, unit
from .store import ease as smooth


def _p(text, lo, hi, start, step=0.01):
    return slider(text, lo, hi, start) | {"step": step}


OPS = {
    "长度": {
        "id": "LENGTH",
        "like": "Length",
        "text": "整束加长或剪短",
        "params": {"amount": _p("倍数", 0.3, 2, 1.15), "random": _p("各束差异", 0, 0.5, 0)},
    },
    "重力": {
        "id": "GRAVITY",
        "like": "Gravity",
        "text": "发根不动，越往下越垂",
        "params": {"amount": _p("力度", -1, 1, 0.4)},
    },
    "卷曲": {
        "id": "CURL",
        "like": "Curl",
        "text": "平波或螺旋卷",
        "params": {
            "amount": _p("幅度", 0, 0.5, 0.12),
            "turns": _p("卷几下", 0.5, 4, 1, 0.25),
            "spiral": _p("螺旋（0 平波，1 螺旋）", 0, 1, 0),
            "phase": _p("起点", 0, 1, 0),
            "random": _p("各束错开", 0, 1, 0.2),
        },
    },
    "成束": {
        "id": "CLUMP",
        "like": "Clump",
        "text": "正数往一起收，负数散开",
        "params": {"amount": _p("力度", -1, 1, 0.4), "size": _p("几束一撮", 2, 8, 3, 1)},
    },
    "粗细": {
        "id": "WIDTH",
        "like": "Change Width",
        "text": "沿着一束改宽窄，发尖不变",
        "params": {
            "root": _p("上段", 0.3, 2, 1),
            "mid": _p("中段", 0.3, 2, 1.2),
            "tip": _p("下段", 0.3, 2, 1),
        },
    },
    "旋转": {
        "id": "TWIST",
        "like": "Rotate Strands",
        "text": "绕自己的中心线扭",
        "params": {"amount": _p("角度", -180, 180, 40, 5)},
    },
    "变化": {
        "id": "NOISE",
        "like": "Noise / Frizz",
        "text": "让各束不那么整齐",
        "params": {
            "amount": _p("幅度", 0, 0.3, 0.06),
            "turns": _p("起伏多少", 0.5, 3, 1, 0.25),
            "seed": _p("换一种", 0, 50, 1, 1),
        },
    },
    "捋顺": {
        "id": "ALIGN",
        "like": "Normalize Strands",
        "text": "方向跟旁边的头发走齐",
        "params": {"amount": _p("力度", 0, 1, 0.5), "reach": _p("看多远", 0.1, 1, 0.35)},
    },
    "平顺": {
        "id": "SMOOTH",
        "like": "Surface Comb（只取弯度）",
        "text": "去掉中心线上的疙瘩",
        "params": {"times": _p("次数", 1, 20, 4, 1)},
    },
    "对称": {
        "id": "SYMMETRY",
        "like": "Symmetry",
        "text": "把一边的走向照到另一边",
        "params": {"amount": _p("力度", 0, 1, 1), "to": _p("照到（1 左，-1 右）", -1, 1, -1, 2)},
    },
    "绕头滑": {
        "id": "SLIDE",
        "like": "Move Strands（绕着头）",
        "text": "整束绕头滑，保住正面时要再查和脸的间距",
        "params": {
            "root": _p("上段几度", -60, 60, 0, 1),
            "mid": _p("中段几度", -60, 60, 5, 1),
            "tip": _p("下段几度，正数往她的左手边", -60, 60, 10, 1),
            "front": _p("保住正面轮廓", 0, 1, 0),
        },
    },
}
NOTES = {"卷曲": "圈数不够，卷得比设定的少", "对称": "另一边没有对应的"}


AXIS = MIDDLE * [1, 1, 0]  # upright through the middle of the head


class Lock:
    """One guide. `middle`: the middle of every ring; `across`: the way over the lock; `ids`: the points of every ring;
    `free`: the first ring that may move."""

    def __init__(self, key, x, points, i, mine):
        meta = x[5]
        self.key, self.name = key, meta["name"][i]
        self.group = (meta.get("groups") or {i: meta["group"]})[i]
        lines = meta["lines"][i]
        ring = np.asarray(meta["at"])[mine, 2]
        count, split = len(lines[0]), max(meta["split"][i])
        ids = [mine[ring == r] for r in range(count)]
        # rings that were taken out leave their numbers behind: keep only those that are there
        have = [r for r in range(count) if len(ids[r])]
        self.free = max(1, sum(r < split + 1 for r in have)) if split else 1
        self.ids = [ids[r] for r in have]
        self.middle = np.array([points[q].mean(0) for q in self.ids])
        a = np.zeros((len(have), 3))
        for n, r in enumerate(have):
            if min(lines[0][r], lines[-1][r]) >= 0:
                a[n] = points[lines[-1][r]] - points[lines[0][r]]
            if n and np.linalg.norm(a[n]) < 1e-3:
                a[n] = a[n - 1]
        self.across = unit(a)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self.middle, axis=0), axis=1))])
        self.s = s / max(s[-1], 1e-9)

    def below(self, start):
        """0 up to where it may bend, 1 at the tip."""
        a = max(start, self.s[min(self.free, len(self.s)) - 1])
        return np.clip((self.s - a) / max(1 - a, 1e-6), 0, 1)

    def at(self, s):
        return np.stack([np.interp(s, self.s, self.middle[:, c]) for c in range(3)], -1)


def locks(key, x, points=None):
    points = np.asarray(x[0] if points is None else points, float)
    mine = [set() for _ in x[5]["name"]]
    for f, w in zip(x[1], x[5]["face"], strict=False):
        mine[w].update(f)
    return [Lock(key, x, points, i, np.array(sorted(m))) for i, m in enumerate(mine) if x[5]["lines"][i]]


def _turn(a, b):
    """The smallest turn that brings direction a to b."""
    a, b = unit(a), unit(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.9999:
        return np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def _ride(points, lock, middle, wide=None, twist=None):
    """The rings follow their guide; `wide` and `twist` per ring."""
    if len(middle) < 2:
        return
    a, b = np.gradient(lock.middle, axis=0), np.gradient(middle, axis=0)
    for r in range(lock.free, len(middle)):
        m = _turn(a[r], b[r])
        if twist is not None:
            d = unit(b[r])
            k = np.array([[0, -d[2], d[1]], [d[2], 0, -d[0]], [-d[1], d[0], 0]])
            m = (np.eye(3) + np.sin(twist[r]) * k + (1 - np.cos(twist[r])) * k @ k) @ m
        size = 1 if wide is None else wide[r]
        points[lock.ids[r]] = middle[r] + (points[lock.ids[r]] - lock.middle[r]) @ m.T * size


def _chain(lock, way):
    """The guide put together again from new directions: every piece keeps its length."""
    out = lock.middle.copy()
    step = np.linalg.norm(np.diff(lock.middle, axis=0), axis=1)
    for r in range(lock.free, len(out)):
        out[r] = out[r - 1] + unit(way[r - 1]) * step[r - 1]
    return out


def _luck(lock, seed=0):
    return np.random.default_rng(zlib.crc32(lock.name.encode()) + int(seed))


def _stems(pick, size):
    """Tufts of up to `size` neighbours, and the middle line each of their locks heads for."""
    rest, out = sorted(pick, key=lambda k: tuple(k.at(0.6))), {}
    while rest:
        a = rest.pop(0)

        def far(q, a=a):
            return np.linalg.norm(q.at(0.6) - a.at(0.6))

        near = sorted((q for q in rest if q.group == a.group and far(q) < 0.6), key=far)[: size - 1]
        rest = [q for q in rest if q not in near]
        if near:
            for k in (a, *near):
                out[id(k)] = np.mean([q.at(k.s) for q in (a, *near)], 0)
    return out


def _align(lock, every, way, w, g):
    middle = (lock.middle[1:] + lock.middle[:-1]) / 2
    add = np.zeros_like(way)
    for q in every:
        if q is lock or q.group != lock.group:
            continue
        other = (q.middle[1:] + q.middle[:-1]) / 2
        far = np.linalg.norm(middle[:, None] - other[None], axis=2)
        add += (
            unit(np.diff(q.middle, axis=0))[far.argmin(1)]
            * np.maximum(0, 1 - far.min(1) / g["reach"])[:, None]
        )
    share = g["amount"] * w[1:, None] * (np.linalg.norm(add, axis=1, keepdims=True) > 1e-6)
    return _chain(lock, way * (1 - share) + unit(add) * share)


def _mirror(lock, every, w, g):
    if (lock.middle[:, 0].mean() > 0) != (g["to"] > 0):
        return lock.middle, True
    s = np.linspace(0, 1, 9)
    far = [
        (np.linalg.norm(q.at(s) * [-1, 1, 1] - lock.at(s), axis=1).mean(), i)
        for i, q in enumerate(every)
        if q.group == lock.group and (q.middle[:, 0].mean() > 0) != (g["to"] > 0)
    ]
    own = np.linalg.norm(lock.at(s) * [-1, 1, 1] - lock.at(s), axis=1).mean()
    if own < min(far, default=(0.4,))[0]:  # it runs down the middle and is its own other side
        return lock.middle, True
    if not far or min(far)[0] > 0.4:
        return lock.middle, False
    twin = every[min(far)[1]].at(lock.s) * [-1, 1, 1]
    return lock.middle + (twin - lock.middle) * g["amount"] * w[:, None], True


def chosen(lock, op):
    return (
        (not op.get("group") or lock.group == op["group"])
        and (not op.get("lock") or op["lock"] in (lock.name, lock_of(lock.name)))
        and (not op.get("side") or (lock.middle[:, 0].mean() > 0) == (op["side"] == "左"))
        and lock.free < len(lock.middle)
    )


def run(meshes, op, points=None):
    """One operator over {name: (V, F, .., meta)}; `points` are newer points for them. Gives {name: V} and a note."""
    out = {k: np.array(x[0] if points is None else points[k], float) for k, x in meshes.items()}
    every = [q for k, x in meshes.items() for q in locks(k, x, out[k])]
    kind, note = op["tool"], []
    g = {n: float(op.get(n, p["start"])) for n, p in OPS[kind]["params"].items()}
    pick = [k for k in every if chosen(k, op)]
    stems = _stems(pick, int(g["size"])) if kind == "成束" else {}
    for k in pick:
        t = k.below(float(op.get("from", 0)))
        w = smooth(t)
        step = np.diff(k.middle, axis=0)
        outward = unit(np.cross(np.gradient(k.middle, axis=0), k.across))
        middle, wide, twist = k.middle, None, None
        if kind == "长度":
            size = max(0.1, g["amount"] * (1 + _luck(k).uniform(-1, 1) * g["random"]))
            middle = k.middle.copy()
            for r in range(k.free, len(middle)):
                middle[r] = middle[r - 1] + step[r - 1] * (size if t[r] > 0 else 1.0)
        elif kind == "重力":
            p = np.clip(g["amount"] * t[1:], -1, 1)[:, None]
            middle = _chain(k, unit(step) * (1 - np.abs(p)) + np.array([0, 0, -1.0]) * p)
        elif kind == "卷曲":
            turns = min(g["turns"], max(0.5, (t > 0).sum() / 4))  # a bend needs four rings
            if turns < g["turns"]:
                note.append(k.name)
            begin = 2 * np.pi * (g["phase"] + _luck(k).uniform(-0.5, 0.5) * g["random"])
            a = 2 * np.pi * turns * t + begin
            size = g["amount"] * np.minimum(1, w * 2)[:, None]
            wave = (np.sin(a) - np.sin(begin) * (1 - t))[:, None] * k.across
            middle = k.middle + size * (wave + g["spiral"] * np.cos(a)[:, None] * outward)
        elif kind == "成束":
            if id(k) not in stems:
                continue
            middle = k.middle + (stems[id(k)] - k.middle) * g["amount"] * w[:, None]
        elif kind == "粗细":
            wide = np.interp(t, [0, 0.15, 0.5, 0.9, 1], [1, g["root"], g["mid"], g["tip"], 1])
        elif kind == "旋转":
            twist = np.radians(g["amount"]) * w
        elif kind == "变化":
            a, b = _luck(k, g["seed"]).uniform(0, 2 * np.pi, 2)
            wave = 2 * np.pi * g["turns"] * t
            sway = np.sin(wave + a)[:, None] * k.across + 0.5 * np.sin(wave + b)[:, None] * outward
            middle = k.middle + g["amount"] * w[:, None] * sway
        elif kind == "捋顺":
            middle = _align(k, every, unit(step), w, g)
        elif kind == "平顺":
            middle, first = k.middle.copy(), max(k.free, 1)
            for _ in range(int(g["times"])):
                pull = (middle[first - 1 : -2] + middle[first + 1 :]) / 2 - middle[first:-1]
                middle[first:-1] += 0.5 * np.minimum(1, 4 * w[first:-1, None]) * pull
        elif kind == "绕头滑":
            for r in range(k.free, len(k.ids)):
                a = np.radians(np.interp(t[r], [0, 0.15, 0.5, 1], [0, g["root"], g["mid"], g["tip"]]))
                turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
                ring = out[k.key][k.ids[r]]
                turned = (ring - AXIS) @ turn.T + AXIS
                turned[:, 0] = (1 - g["front"]) * turned[:, 0] + g["front"] * ring[:, 0]
                out[k.key][k.ids[r]] = turned
            continue
        elif kind == "对称":
            middle, found = _mirror(k, every, w, g)
            if not found:
                note.append(k.name)
        _ride(out[k.key], k, middle, wide, twist)
    text = ""
    if note:
        text = f"{NOTES[kind]}：{'、'.join(note[:3])}" + (f" 等 {len(note)} 束" if len(note) > 3 else "")
    return out, {"locks": len(pick), "note": text}


def wrong(op, table=None):
    """Why an operator cannot run, or nothing. `table`: the sliders it has."""

    def number(v):
        return isinstance(v, int | float) and not isinstance(v, bool)

    for n, p in (table or OPS[op["tool"]]["params"]).items():
        v = op.get(n, p["start"])
        if not number(v) or not p["lo"] - 1e-6 <= v <= p["hi"] + 1e-6:
            return f"{op['tool']}的{p['text']}要在 {p['lo']} 到 {p['hi']} 之间"
    if not number(op.get("from", 0)) or not 0 <= op.get("from", 0) < 1:
        return "从哪里开始要在 0 到 1 之间"
    return None
