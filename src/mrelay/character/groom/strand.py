# SPDX-License-Identifier: GPL-3.0-only
"""One stroke on a guide becomes one lock: rings of points from root to tip, four-sided faces, the tip a ring scaled down.

The sliders are those of a hair in VRoid Studio (width, thickness, twist, smoothness, cross section, curve of five points);
the code is our own. Lengths are head units.
"""

from __future__ import annotations

import numpy as np

from .guide import Guide, catmull, unit
from .store import ease
from .store import slider as _p

SMALL = 0.002  # radius of a tip: a ring scaled down, never one point
TURN, CLOSE = 0.7, 4.0  # rings are closer where a lock turns, but not more than so many times


CURVES = {
    "蓬松": (0.55, 0.85, 1.0, 0.72, 0.0),
    "齐切": (0.6, 0.85, 1.0, 1.0, 0.9),
    "中段鼓": (0.25, 0.6, 1.0, 0.6, 0.0),
    "下段鼓": (0.35, 0.55, 0.8, 1.0, 0.0),
    "尖细": (1.0, 0.8, 0.55, 0.28, 0.0),
    "两头尖": (0.0, 0.8, 1.0, 0.75, 0.0),
}
# column by column round the ring: how far across (-1..1), how far out (ridge = 1), how far in; `outer` columns are seen
SECTIONS = {
    "叶形": {
        "ring": ((-1, 0), (-0.56, 0.78), (0, 1), (0.56, 0.78), (1, 0), (0, -1)),
        "outer": 5,
        "closed": True,
    },
    "菱形": {"ring": ((-1, 0), (0, 1), (1, 0), (0, -1)), "outer": 3, "closed": True},
    "三角": {"ring": ((-1, 0), (0, 1), (1, 0)), "outer": 3, "closed": True},
    "无底三角": {"ring": ((-1, 0), (0, 1), (1, 0)), "outer": 3, "closed": False},
    "平片": {"ring": ((-1, 0), (1, 0)), "outer": 2, "closed": False},
}
PARAMS = {
    "width": _p("宽", 0.01, 2, 0.36),
    "width_ratio": _p("宽的倍率", 0.05, 4, 1),
    "thickness": _p("厚", 0, 1, 0.1),
    "thickness_ratio": _p("厚的倍率", 0, 4, 1),
    "ridge": _p("厚度有多少在外侧", 0, 1, 0.7),
    "wrap": _p("宽的头发绕着头弯多少", 0, 1, 1),
    "twist": _p("从根到梢扭几圈", -5, 5, 0),
    "twist_place": _p("扭转的起始角，1 是一圈", -1, 1, 0),
    "smoothness": _p("沿发长分几段", 3, 80, 12),
    "shift_x": _p("绕头横挪，度", -180, 180, 0),
    "shift_y": _p("沿发长挪", -1, 1, 0),
    "lift": _p("离引导面多高", -0.5, 2, 0),
    "root_in": _p("发根往头皮扎回多少，1 贴到头皮", 0, 1, 1),
    "root_long": _p("发根多长一段升到引导面，1 约是半个头高", 0.05, 2, 0.7),
    "tuck": _p("画到头以后再往下藏多长：被别的发束盖住、图上看不见的那一段", 0, 1, 0),
    "curve": {"text": "沿发长的粗细：预设名，或从根到梢五个 0 到 1.5 的数", "start": "蓬松"},
    "section": {"text": "截面（各是各的头发才用）", "start": "叶形", "choices": tuple(SECTIONS)},
    # hair cut out of one sheet, see sheet.py
    "join": _p("和两边的头发连成一片到哪里，0 各是各的，0.6 到六成才剪开", 0, 0.9, 0),
    "open": _p("破口照画的宽度走：1 是两束挨不着的地方就剪开，最多连到 join；0 只看 join", 0, 1, 0),
    "groove": _p("连着的一段，两束之间的沟多深，0 是光滑一片", 0, 1, 0.25),
    "layer": _p("剪开以后隔一束垫高多少", 0, 0.3, 0),
    "swell": _p("剪开以后先鼓宽多少再收", 0, 0.6, 0.08),
    "taper": _p("收尖的快慢，1.2 细长，4 饱满", 1, 5, 1.7),
    "sweep": _p("尖往一边撇，1 是半个束宽", -2, 2, 0),
    "tips": _p("末端分几个尖", 1, 5, 1),
    "fork": _p("从哪里分尖", 0.2, 0.95, 0.68),
    "tip_uneven": _p("几个尖粗细差多少", 0, 1, 0.5),
    "tip_side": _p("大的尖在哪边，-1 或 1；写了 sweep 就跟着它", -1, 1, 1),
    "stagger": _p("几个尖长短差多少", 0, 0.6, 0.14),
    "spread": _p("几个尖往两边散开多少", -0.5, 2, 0.35),
    "hook": _p("末端往外勾几度，负数往里勾", -360, 360, 0),
    "hook_side": _p("末端往一边勾几度", -360, 360, 0),
    "hook_long": _p("勾占多长一段", 0.1, 0.9, 0.4),
}


def curve_of(value):
    return np.array(CURVES[value] if isinstance(value, str) else value, float)


def settings(*layers):
    """Defaults, then the group, then the lock itself; the later one wins."""
    out = {k: p["start"] for k, p in PARAMS.items()}
    for layer in layers:
        out.update(layer or {})
    return out


def wide_at(curve, t):
    """The curve of five points between its points, without overshoot below nothing."""
    c = curve_of(curve)
    return np.clip(catmull(c[:, None], t)[:, 0], 0, max(c.max(), 1e-6))


def width_at(hair, s, long):
    """The curve by length. It was read off the part one sees; what is tucked in below goes on from there to a point."""
    seen = long - min(hair["tuck"], 0.6 * long)
    wide = wide_at(hair["curve"], np.clip(s / seen, 0, 1))
    if seen < long:
        u = np.clip((s - seen) / (long - seen), 0, 1)
        end = max(
            float(wide_at(hair["curve"], np.array([0.9]))[0]),
            float(wide_at(hair["curve"], np.array([1.0]))[0]),
        )
        # a lock that is covered does not end where the line ends, so the point drawn there is not its point
        wide = np.maximum(wide, end * np.clip(4 * (s / seen - 0.75), 0, 1)) * (1 - u) ** 0.7
    return wide


def _frames(place, out):
    """Along, out and across for every step. Where the hair runs straight out of the net the frame before is carried on."""
    along = unit(np.gradient(place, axis=0))
    n = np.empty_like(along)
    last = None
    for i, t in enumerate(along):
        flat = out[i] - t * (out[i] @ t)
        size = np.linalg.norm(flat)
        flat = flat / max(size, 1e-9)
        if last is None:
            if size < 1e-3:
                flat = unit(np.cross(t, [1.0, 0, 0] if abs(t[0]) < 0.9 else [0, 1.0, 0]))
            n[i] = flat
        else:
            kept = unit(last - t * (last @ t))
            share = np.clip(size * 2 - 0.3, 0, 1) * (flat @ kept > -0.2)
            n[i] = unit(flat * share + kept * (1 - share))
        last = n[i]
    return along, n, unit(np.cross(along, n))


def _places(place, far, many):
    """Where the rings go, 0..1 along the lock: closer where it turns, half a turn gets as many as TURN of the length."""
    t = np.linspace(0, 1, 4 * many + 1)
    p = np.stack([np.interp(t * far[-1], far, place[:, k]) for k in range(3)], 1)
    step = unit(np.diff(p, axis=0))
    turned = np.r_[0, np.arccos(np.clip((step[1:] * step[:-1]).sum(1), -1, 1)), 0]
    p = np.pad(turned, 2, mode="edge")
    turned = sum(w * p[k : len(p) - 4 + k] for k, w in enumerate((1, 4, 6, 4, 1))) / 16
    dense = np.minimum(1 + TURN / np.pi * turned * 4 * many, CLOSE)
    share = np.r_[0, np.cumsum((dense[1:] + dense[:-1]) / 2)]
    return np.interp(np.linspace(0, share[-1], many + 1), share, t)


def _slimmer(size, bend, share=0.7):
    """`size` kept under a share of the radius of the bend, eased along the lock."""
    room = share / np.maximum(bend, 1e-6)
    p = np.pad(room, 1, mode="edge")
    room = np.minimum(np.minimum(p[:-2], p[2:]), room)
    share = np.pad(np.minimum(1, room / np.maximum(size, 1e-9)), 1, mode="edge")
    return size * np.minimum(share[1:-1], (share[:-2] + 2 * share[1:-1] + share[2:]) / 4)


def _onward(guide, p, long):
    """The point `long` further on than the last one, the way the line was going."""
    way = p[-1, :2] - p[-2, :2]
    way /= np.linalg.norm(way) + 1e-12
    step = np.linspace(0, 1.5 * long, 25)
    at = guide.put(p[-1, :2] + step[:, None] * way, np.full(25, p[-1, 2]))
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(at, axis=0), axis=1))]
    return np.r_[p[-1, :2] + np.interp(long, far, step) * way, p[-1, 2]]


def stroke(guide: Guide, points, hair, many=12):
    """The middle line of a lock, finely: (x, y, lift) on the guide, places in space, and the length up to there."""
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2:
        raise ValueError("一笔至少两个点，每个点是 (x, y, 离网高度)")
    turn = np.radians(hair["shift_x"])
    x, y = p[:, 0] * np.cos(turn) - p[:, 1] * np.sin(turn), p[:, 0] * np.sin(turn) + p[:, 1] * np.cos(turn)
    down = np.hypot(x, y)
    size = np.maximum(down + hair["shift_y"], 0) / np.maximum(down, 1e-9) if hair["shift_y"] else 1.0
    p = np.stack([x * size, y * size, p[:, 2] + hair["lift"]], 1)

    if hair["tuck"]:
        p = np.vstack([p, _onward(guide, p, hair["tuck"])])
    fine = np.linspace(0, 1, 32 * max(many, len(p)) + 1)
    line = catmull(p, fine)
    place = guide.put(line[:, :2], line[:, 2])
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(place, axis=0), axis=1))]
    if far[-1] < 1e-4:
        raise ValueError("这一笔太短")
    if (
        hair["root_in"] and guide.params["offset"]
    ):  # the net may stand off the head, the hair still grows out of it
        sink = (
            hair["root_in"] * guide.params["offset"] * (1 - ease(far / min(hair["root_long"], 0.4 * far[-1])))
        )
        line[:, 2] -= sink
        place = guide.put(line[:, :2], line[:, 2])
        far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(place, axis=0), axis=1))]
    return line, place, far


def rings(guide: Guide, points, hair):
    """points: (x, y, lift) on the guide from root to tip. Gives (rings, columns, 3) and which rings are scaled down."""
    many = max(3, round(hair["smoothness"]))
    line, place, far = stroke(guide, points, hair, many)
    t = _places(place, far, many)
    at = np.stack([np.interp(t * far[-1], far, line[:, k]) for k in range(3)], 1)
    place = np.stack([np.interp(t * far[-1], far, place[:, k]) for k in range(3)], 1)
    along, n, across = _frames(place, guide.out(at[:, :2]))

    size = width_at(hair, t * far[-1], far[-1])
    wide = 0.5 * hair["width"] * hair["width_ratio"] * size
    thick = hair["thickness"] * hair["thickness_ratio"] * size
    spin = 2 * np.pi * (hair["twist"] * t + hair["twist_place"])
    across, n = (
        across * np.cos(spin)[:, None] + n * np.sin(spin)[:, None],
        n * np.cos(spin)[:, None] - across * np.sin(spin)[:, None],
    )
    # where it turns sharply it has to be slimmer than the turn, or its faces fold over
    turn = np.gradient(along, axis=0) / np.gradient(t * far[-1])[:, None]
    wide = _slimmer(wide, np.abs((turn * across).sum(1)))
    thick = _slimmer(thick, np.abs((turn * n).sum(1)))
    section = SECTIONS[hair["section"]]["ring"]
    flat = hair["wrap"] * np.cos(spin) ** 2  # an edge that stands on end has nothing to lie on
    net = np.empty((len(t), len(section), 3))
    for c, (side, out) in enumerate(section):
        q = place + across * (side * wide)[:, None]
        if side and hair["wrap"]:
            _, lift, way = guide.locate(q)
            # never drawn further than the lock is wide: a stroke far off the net stays as it is
            q = q + way * (np.clip(at[:, 2] - lift, -1.2 * wide, 1.2 * wide) * flat)[:, None]
        net[:, c] = q + n * (thick * (hair["ridge"] * out if out > 0 else (1 - hair["ridge"]) * out))[:, None]

    def shrink(ring):
        middle = place_of(ring)
        way = ring - middle
        return middle + way * (SMALL / max(np.linalg.norm(way, axis=1).max(), 1e-9))

    def place_of(ring):
        return (ring[0] + ring[-1 if len(ring) < 4 else SECTIONS[hair["section"]]["outer"] - 1]) / 2

    small = []
    if size[0] < 0.03:
        net[0] = shrink(net[1] - place[1] + place[0])
        small.append(0)
    if size[-1] < 0.03:
        net[-1] = shrink(net[-2] - place[-2] + place[-1])
    else:  # a blunt end is closed by one more ring, scaled down in place
        net = np.concatenate([net, shrink(net[-1])[None]])
    small.append(len(net) - 1)
    return net, small


def mesh(locks, group, axis=None):
    """[(name, rings, small, section)] -> the same tuple the rest of the hair tools work on: (V, F, None, creases, tips, meta)."""
    points, faces, owner, tips, at, lines, count = [], [], [], [], [], [], 0
    for i, (_, net, small, section) in enumerate(locks):
        kind = SECTIONS[section]
        r, k = net.shape[:2]
        ids = count + np.arange(r * k).reshape(r, k)
        points.append(net.reshape(-1, 3))
        nxt = np.roll(ids, -1, 1) if kind["closed"] else ids[:, 1:]
        here = ids if kind["closed"] else ids[:, :-1]
        # the columns run round against the clock seen from the root: wound this way the faces look out
        quads = np.stack([here[:-1], nxt[:-1], nxt[1:], here[1:]], -1).reshape(-1, 4)
        faces += [tuple(q) for q in quads.tolist()]
        owner += [i] * len(quads)
        tips += ids[small].ravel().tolist()
        ring = np.zeros((r * k, 3), int)
        ring[:, 0], ring[:, 1], ring[:, 2] = i, np.tile(np.arange(k), r), np.repeat(np.arange(r), k)
        at.append(ring)
        lines.append(ids[:, : kind["outer"]].T.tolist())
        count += r * k
    meta = {
        "group": group,
        "name": [q[0] for q in locks],
        "split": [(0, 0)] * len(locks),
        "lines": lines,
        "face": owner,
        "at": np.concatenate(at) if at else np.zeros((0, 3), int),
    }
    if axis is not None:
        meta["axis"] = axis
    return np.concatenate(points) if points else np.zeros((0, 3)), faces, None, {}, tips, meta
