# SPDX-License-Identifier: GPL-3.0-only
"""Build a head from numbers: a new quad mesh with loops round the eyes and the mouth, not a changed copy of another.

Half the face width is 1. x to the side, y back from the front of the forehead, z up from the chin.
A box-shaped grid is laid on the surface; the blocks of eye, mouth, ear and neck are cut out and filled with rings.
"""

from __future__ import annotations

import numpy as np

COLS, ROWS, DEEP = 12, 22, 12
EYE, MOUTH, EAR, NECK = (3, 10, 6, 12), (0, 4, 2, 6), (4, 7, 6, 11), (0, 5, 4, 10)
CENTRE = np.array([0, 0.95, 1.25])


def _spline(points, n, closed=False):
    """n points evenly along a smooth curve."""
    p = np.array(points, float)
    p = np.vstack([p[-1], p, p[:2]]) if closed else np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.linspace(0, 1, 40, endpoint=False)[:, None]
    fine = []
    for a, b, c, d in zip(p, p[1:], p[2:], p[3:], strict=False):
        fine.append(
            0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3)
        )
    fine = np.vstack([*fine, p[-2]])
    far = np.r_[0, np.linalg.norm(np.diff(fine, axis=0), axis=1).cumsum()]
    at = np.linspace(0, far[-1], n + 1)[:-1] if closed else np.linspace(0, far[-1], n)
    return np.stack([np.interp(at, far, fine[:, k]) for k in range(3)], 1)


class Surface:
    """Distance from the centre of the head in every direction, smooth through the given points."""

    # PROTECTED-FITTING-HOOK: BEGIN head_surface_init
    def __init__(self, points, ease=0.008):
        from ..fitting.surface_opt import solve_rbf_weights

        p = np.array(points, float) - CENTRE
        p = np.vstack([p, p[p[:, 0] > 1e-6] * [-1, 1, 1]])
        far = np.maximum(np.linalg.norm(p, axis=1), 1e-12)
        self.at, self.w, self.cond = solve_rbf_weights(p / far[:, None], far, ease=ease)

    # PROTECTED-FITTING-HOOK: END head_surface_init

    def _reach(self, q):
        return np.sqrt(((q[:, None] - self.at[None]) ** 2).sum(2) + 0.004)

    def __call__(self, q):
        """Move points along their ray from the centre onto the surface."""
        d = q - CENTRE
        d = d / np.linalg.norm(d, axis=1, keepdims=True)
        far = self._reach(d) @ self.w[:-4] + np.c_[np.ones(len(d)), d] @ self.w[-4:]
        return CENTRE + d * far[:, None]


class _Mesh:
    def __init__(self):
        self.points, self.faces, self.held = [], [], set()

    def add(self, p, held=False):
        self.points.append(np.array(p, float))
        if held:
            self.held.add(len(self.points) - 1)
        return len(self.points) - 1

    def loop(self, points, held=True):
        return [self.add(p, held) for p in points]

    def bridge(self, one, two, closed=True, flip=False):
        n = len(one)
        for i in range(n if closed else n - 1):
            j = (i + 1) % n
            quad = [one[i], one[j], two[j], two[i]]
            self.faces.append(quad[::-1] if flip else quad)


def _coons(bottom, top, left, right):
    """Fill the net between four borders. Index [across][up]."""
    n, m = len(bottom), len(left)
    u, v = np.linspace(0, 1, n)[:, None, None], np.linspace(0, 1, m)[None, :, None]
    b, t, le, r = bottom[:, None], top[:, None], left[None], right[None]
    return (
        (1 - v) * b + v * t + (1 - u) * le + u * r
        - ((1 - u) * (1 - v) * bottom[0] + u * (1 - v) * bottom[-1] + (1 - u) * v * top[0] + u * v * top[-1])
    )  # fmt: skip


def _rim(block, half=False):
    """Grid places round a block, against the clock seen from outside; `half`: open at x = 0."""
    a, b, c, d = block
    low = [(i, c) for i in range(a, b)]
    side = [(b, j) for j in range(c, d)]
    high = [(i, d) for i in range(b, a, -1)]
    back = [(a, j) for j in range(d, c, -1)]
    return [*low, *side, *high, (a, d)] if half else low + side + high + back


def _match(loop, rim):
    """Turn, and if needed reverse, a closed loop so that its points face those of the rim."""
    rim = rim - rim.mean(0)
    flat = loop - loop.mean(0)
    size = np.abs(rim).max(0) / np.maximum(np.abs(flat).max(0), 1e-3)
    best = min(
        (float(np.linalg.norm(np.roll(flat[::way], k, 0) * size - rim, axis=1).sum()), way, k)
        for way in (1, -1)
        for k in range(len(loop))
    )
    return np.roll(loop[:: best[1]], best[2], axis=0)


def build(n):
    """`n`: the numbers of a head (assets/heads/*.json). Half a head: points, quads, and which points are what."""
    eye = _spline(n["eye"], 26, closed=True)
    lips = np.array(n["lips"], float)
    surface = Surface([*n["surface"], *eye[::2], *lips])
    m = _Mesh()

    e = {k: surface(_spline(v, k_n)) for k, v, k_n in (
        ("jaw", n["edges"]["jaw"], COLS + 1), ("brow", n["edges"]["crown"], COLS + 1), ("mid", n["edges"]["middle"], ROWS + 1),
        ("temple", n["edges"]["temple"], ROWS + 1), ("ear_low", n["edges"]["ear_low"], DEEP + 1), ("ear_high", n["edges"]["ear_high"], DEEP + 1),
        ("back", n["edges"]["back"], ROWS + 1), ("nape", n["edges"]["nape"], COLS + 1), ("back_high", n["edges"]["back_high"], COLS + 1),
        ("back_mid", n["edges"]["back_middle"], ROWS + 1), ("top_mid", n["edges"]["top_middle"], DEEP + 1), ("chin_mid", n["edges"]["under_middle"], DEEP + 1),
    )}  # fmt: skip
    nets = {
        "front": _coons(e["jaw"], e["brow"], e["mid"], e["temple"]),
        "side": _coons(e["ear_low"], e["ear_high"], e["temple"], e["back"]),
        "back": _coons(e["nape"][::-1], e["back_high"][::-1], e["back"], e["back_mid"]),
        "top": _coons(e["brow"], e["back_high"], e["top_mid"], e["ear_high"]),
        "under": _coons(e["nape"], e["jaw"], e["chin_mid"][::-1], e["ear_low"][::-1]),
    }
    seen, ids = {}, {}
    blocks = {"front": [EYE, MOUTH], "side": [EAR], "under": [NECK]}
    for name, net in nets.items():
        grid = np.full(net.shape[:2], -1)
        holes = blocks.get(name, [])
        inside = lambda i, j, holes=holes: any(  # noqa: E731
            (a < i or a == 0 == i) and i < b and c_ < j < d for a, b, c_, d in holes
        )
        for i in range(net.shape[0]):
            for j in range(net.shape[1]):
                if inside(i, j):
                    continue
                key = tuple(np.round(net[i, j], 5))
                if key not in seen:
                    seen[key] = m.add(net[i, j])
                grid[i, j] = seen[key]
        for i in range(net.shape[0] - 1):
            for j in range(net.shape[1] - 1):
                if not any(a <= i < b and c_ <= j < d for a, b, c_, d in holes):
                    m.faces.append([grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]])
        ids[name] = grid

    parts = {}

    def rings(name, block, loop, steps, half=False):
        rim = [ids[name][k] for k in _rim(block, half)]
        inner = m.loop(loop)
        last = rim
        a = np.array([m.points[k] for k in rim])
        for t in steps:
            ring = m.loop(a + (np.array(loop) - a) * t, held=False)
            m.bridge(last, ring, closed=not half)
            last = ring
        m.bridge(last, inner, closed=not half)
        return inner

    eye = _match(eye, np.array([m.points[ids["front"][k]] for k in _rim(EYE)]))
    lid = rings("front", EYE, eye, (0.3, 0.58, 0.8))
    mid = eye.mean(0)
    behind = m.loop(eye + np.array([0, 0.035, 0]))
    m.bridge(lid, behind)
    socket = m.loop(mid + (eye - mid) * [1.18, 1, 1.3] + [0, 0.17, 0])
    m.bridge(behind, socket)
    parts["lid"] = lid

    lip = rings("front", MOUTH, lips, (0.35, 0.65, 0.87), half=True)
    last, inside = lip, []
    for back, wide, tall in ((0.05, 0.95, 1.0), (0.12, 1.15, 9.0), (0.30, 1.2, 13.0), (0.55, 0.9, 9.0)):
        ring = m.loop((lips - [0, 0, 0.4]) * [wide, 1, tall] * [1, 1, 1] + [0, back, 0.4])
        m.bridge(last, ring, closed=False)
        last = ring
        inside += ring
    k = len(last) // 2
    core = m.loop([(m.points[last[i]] + m.points[last[-1 - i]]) / 2 + [0, 0.05, 0] for i in range(k)])
    for i in range(k - 1):
        m.faces += [
            [last[i], last[i + 1], core[i + 1], core[i]],
            [core[i], core[i + 1], last[-2 - i], last[-1 - i]],
        ]
    m.faces.append([last[k - 1], last[k], last[k + 1], core[k - 1]])
    parts["lips"], parts["inside"] = lip, [*inside, *core]

    rim = [ids["side"][k] for k in _rim(EAR)]
    base = np.array([m.points[k] for k in rim])
    ear = np.array(n["ear"]["outline"], float)
    ear = _match(_spline(ear, len(rim), closed=True), base)
    out, heart = np.array(n["ear"]["out"], float), ear.mean(0)
    out /= np.linalg.norm(out)
    last = rim
    for size, off in ((0.72, -0.07), (0.98, -0.02), (1.0, 0.03), (0.86, 0.045), (0.72, 0.0), (0.5, -0.05)):
        ring = m.loop(heart + (ear - heart) * size + out * off)
        m.bridge(last, ring)
        last = ring
    w, h = EAR[1] - EAR[0], EAR[3] - EAR[2]
    places = {k: v for k, v in zip(_rim((0, w, 0, h)), last, strict=True)}
    for i in range(1, w):
        for j in range(1, h):
            u, v = i / w, j / h
            p = lambda *k: m.points[places[k]]  # noqa: E731
            q = 0.5 * ((1 - u) * p(0, j) + u * p(w, j) + (1 - v) * p(i, 0) + v * p(i, h)) - out * 0.02
            places[i, j] = -1
            places[i, j] = m.add(q, True)
    for i in range(w):
        for j in range(h):
            m.faces.append([places[i, j], places[i + 1, j], places[i + 1, j + 1], places[i, j + 1]])

    neck = [ids["under"][k] for k in _rim(NECK, half=True)]
    angle = np.linspace(np.pi, 0, len(neck))
    middle, rx, ry = np.array(n["neck"]["centre"], float), *n["neck"]["radius"]
    for k, t in zip(neck, angle, strict=True):
        m.points[k] = middle + np.array([rx * np.sin(t), -ry * np.cos(t), n["neck"]["slope"] * -np.cos(t)])
        m.held.add(k)
    parts["neck"] = neck

    p, faces = np.array(m.points), np.array(m.faces)
    p = _relax(p, faces, m.held, surface)
    p[np.abs(p[:, 0]) < 1e-4, 0] = 0
    return p, faces, parts


# PROTECTED-FITTING-HOOK: BEGIN head_relax_sphere
def _relax(p, faces, held, surface, turns=60):
    """Even out the net without leaving the surface using edge-length-weighted tangential relaxation."""
    from ..fitting.surface_opt import relax_mesh_weighted

    return relax_mesh_weighted(p, faces, held, surface, turns=turns)


def _sphere(points, size):
    """Centre of a ball of this size that passes through the points, bulging to the front (Gauss-Newton)."""
    from ..fitting.surface_opt import fit_sphere_gn

    return fit_sphere_gn(points, size)


# PROTECTED-FITTING-HOOK: END head_relax_sphere


def _disc(ball, size, middle, wide, tall, rings, n=24, lift=0.0):
    """Round patch on the front of a ball."""
    points, faces = [], []
    angle = np.linspace(0, 2 * np.pi, n, endpoint=False)
    for t in np.linspace(1, 0, rings, endpoint=False):
        x, z = middle[0] + wide * t * np.cos(angle), middle[1] + tall * t * np.sin(angle)
        deep = np.sqrt(np.maximum((size + lift) ** 2 - (x - ball[0]) ** 2 - (z - ball[2]) ** 2, 1e-4))
        points.append(np.stack([x, ball[1] - deep, z], 1))
    for r in range(rings - 1):
        for i in range(n):
            j = (i + 1) % n
            faces.append([r * n + i, r * n + j, (r + 1) * n + j, (r + 1) * n + i])
    last = (rings - 1) * n
    half = n // 2
    for i in range(half - 1):
        faces.append([last + i, last + i + 1, last + n - 2 - i, last + n - 1 - i])
    return np.vstack(points), faces


def _band(line, wide, thick, up):
    """One closed piece along a line: `wide` across (towards `up`), `thick` to the front, both per point."""
    n = len(line)
    out = np.array([0, -1.0, 0])
    rows = [
        line,
        line + out * thick[:, None],
        line + up * wide[:, None] + out * thick[:, None] * 0.8,
        line + up * wide[:, None],
    ]
    faces = [
        [r * n + i, r * n + i + 1, (r + 1) % 4 * n + i + 1, (r + 1) % 4 * n + i]
        for r in range(4)
        for i in range(n - 1)
    ]
    faces += [[0, n, 2 * n, 3 * n], [n - 1, 4 * n - 1, 3 * n - 1, 2 * n - 1]]
    return np.vstack(rows), faces


def features(n, p, parts):
    """Eyeball, iris, lashes, brow and teeth that belong to the built head. Name: points, quads, colour."""
    f, lid = n["features"], p[parts["lid"]]
    ball = _sphere(lid + np.array([0, 0.035, 0]), f["ball"])
    middle = (lid.max(0) + lid.min(0)) / 2
    span = np.ptp(lid, axis=0)
    out = {
        "Sclera": (
            *_disc(ball, f["ball"], middle[[0, 2]], span[0] * 0.54, span[2] * 0.72, 5),
            (0.93, 0.93, 0.95),
        ),
        "Iris": (*_disc(ball, f["ball"], f["iris"][:2], *f["iris"][2:], 5, lift=0.004), f["colour"]),
        "Pupil": (
            *_disc(ball, f["ball"], f["iris"][:2], f["iris"][2] * 0.42, f["iris"][3] * 0.5, 3, lift=0.008),
            (0.03, 0.03, 0.06),
        ),
        "Shine": (
            *_disc(ball, f["ball"], f["shine"][:2], f["shine"][2], f["shine"][2] * 1.3, 2, 12, lift=0.012),
            (1, 1, 1),
        ),
    }
    inner, outer = int(lid[:, 0].argmin()), int(lid[:, 0].argmax())
    way = np.roll(lid, -inner, axis=0)
    end = (outer - inner) % len(lid)
    one, two = way[: end + 1], np.vstack([way[end:], way[:1]])[::-1]
    upper, lower = (one, two) if one[:, 2].mean() > two[:, 2].mean() else (two, one)
    tip = np.array(f["wing"], float)
    line = _spline(
        np.vstack([upper - np.array([0, 0.004, 0.004]), upper[-1] + tip * 0.5, upper[-1] + tip]), 20
    )
    t = np.linspace(0, 1, 20)
    wide = np.interp(t, *zip(*f["lash"], strict=True))
    lean = np.stack([0.25 * t, -0.25 + 0 * t, 1 + 0 * t], 1)
    out["Lash"] = (
        *_band(line, wide, np.interp(t, [0, 0.2, 0.8, 1], [0.012, 0.035, 0.045, 0.004]), lean),
        (0.05, 0.03, 0.05),
    )
    # Single hairs stand out of the band towards the temple.
    points, quads = [], []
    for at, long in ((0.5, 0.45), (0.66, 0.6), (0.8, 0.7)):
        i = round(at * 19)
        edge = line[i] + lean[i] * wide[i] * 0.8 + [0, -0.02, 0]
        along = (line[i + 1] - line[i - 1]) / np.linalg.norm(line[i + 1] - line[i - 1])
        long *= max(wide)
        foot, end = 0.35 * long * along, edge + long * (0.8 * along + [0, -0.1, 0.75])
        k = 4 * len(points)
        points.append(np.array([edge - foot, edge + foot, end + 0.03 * foot, end - 0.03 * foot]))
        quads.append([k, k + 1, k + 2, k + 3])
    out["LashTips"] = np.vstack(points), quads, (0.05, 0.03, 0.05)
    if "crease" in f:
        fold = _spline(f["crease"], 14)
        k = np.linspace(0, 1, 14)
        out["Crease"] = (
            *_band(fold, 0.002 + 0.011 * np.sin(np.pi * k) ** 0.7, 0.004 + 0 * k, np.array([[0, 0, 1.0]])),
            (0.3, 0.12, 0.12),
        )
    k = np.linspace(0, 1, 12)
    under = _spline(lower[len(lower) // 4 : -len(lower) // 4] - np.array([0, 0.004, 0]), 12)
    out["LashLow"] = (*_band(under, -0.012 * np.sin(np.pi * np.clip(k + 0.1, 0, 1)) - 0.002, 0.008 + 0 * k, np.array([[0, -0.2, 1.0]])), (0.12, 0.06, 0.08))  # fmt: skip
    brow = _spline(f["brow"], 14)
    k = np.linspace(0, 1, 14)
    out["Brow"] = (
        *_band(
            brow, np.interp(k, [0, 0.25, 1], [0.012, 0.026, 0.003]), 0.01 + 0 * k, np.array([[0, 0, 1.0]])
        ),
        (0.16, 0.1, 0.12),
    )
    lips = p[parts["lips"]]
    seam = lips[
        : int(lips[:, 0].argmax()) + 1
    ]  # from the middle to the corner: closed lips are a line, not a slit
    k = np.linspace(0, 1, len(seam))
    out["LipLine"] = (
        *_band(seam - [0, 0.002, 0.003], 0.014 - 0.006 * k, 0.008 + 0 * k, np.array([[0, 0, 1.0]])),
        (0.35, 0.16, 0.16),
    )
    shift = lips[:, 2].mean() - 0.4  # the teeth stay behind the mouth, wherever a face has it
    back = lips[:, 1].min() - 0.045
    for name, z, down in (("TeethUpper", 0.43 + shift, -1), ("TeethLower", 0.33 + shift, 1)):
        a = np.linspace(0, 1.15, 7)
        arc = np.stack([0.125 * np.sin(a), 0.30 + back - 0.125 * np.cos(a), z + 0 * a], 1)
        out[name] = (
            *_band(arc, 0.045 * down + 0 * a, 0.02 + 0 * a, np.array([[0, 0, 1.0]])),
            (0.95, 0.94, 0.92),
        )
    return out
