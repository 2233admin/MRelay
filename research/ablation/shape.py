# SPDX-License-Identifier: GPL-3.0-only
"""Measures between two heads, and of the wires of one. numpy only, no Blender.

Nothing here comes from src/mrelay/asset: a tool must not win because it was tuned to the same gates. The idea of the
F-score of two surfaces and of "nearer to its own answer than to another head" is from BlenderFaceBench (arXiv
2611.36353), the share of the surface on closed loops from QuadLoom (arXiv 2612.09587); the code is our own."""

from __future__ import annotations

import sys
import types
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if "mrelay" not in sys.modules:  # the plain modules of the add-on, without its __init__, which needs Blender
    package = types.ModuleType("mrelay")
    package.__path__ = [str(REPO / "src" / "mrelay")]
    sys.modules["mrelay"] = package
from mrelay.vision import raster  # noqa: E402

NEAR, FAR = 0.005, 0.02  # of the diagonal of the answer: how close counts as met
MANY = 30000  # samples over a surface
LOOKS = [(yaw, pitch) for pitch in (-35, 0, 40) for yaw in (-110, -70, -35, 0, 35, 70, 110)]  # not from behind
HELD = [(yaw, pitch) for pitch in (-20, 25) for yaw in (-75, -20, 20, 65, 120)]  # no drawing is from any of these
STILL = 0.001  # of the diagonal: a place off by less than this has not been moved
SPOILT = 0.02  # of the rest: so much moved, and a repair earns nothing
SEEN = 0.01  # of the diagonal: this far behind what is in front still counts as seen


# ---------------------------------------------------------------- meshes


def flat(faces):
    """The corners of polygons as triangles, and the polygon each came from."""
    tris, whose = [], []
    for n, face in enumerate(faces):
        for i in range(1, len(face) - 1):
            tris.append((face[0], face[i], face[i + 1]))
            whose.append(n)
    return np.array(tris, int).reshape(-1, 3), np.array(whose, int)


def diagonal(points):
    return float(np.linalg.norm(np.ptp(points, axis=0)))


def area(corners):
    return np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2


def normals(corners):
    turn = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    return turn / (np.linalg.norm(turn, axis=1)[:, None] + 1e-30)


def sampled(corners, many, seed):
    """(points spread evenly over the surface, the triangle each lies on)."""
    luck, size = np.random.default_rng(seed), area(corners)
    steps = (np.arange(many) + luck.random(many)) / many  # one in each equal share of the surface: less noise
    which = np.searchsorted(np.cumsum(size) / size.sum(), steps).clip(0, len(corners) - 1)
    a, b = luck.random((2, many))
    a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
    p = corners[which]
    return p[:, 0] + a[:, None] * (p[:, 1] - p[:, 0]) + b[:, None] * (p[:, 2] - p[:, 0]), which


def turned(points, yaw, pitch):
    """As a camera sees them: x to the right, y away from it, z up. Yaw 0 is the front, -90 the character's left."""
    a, b = np.radians((yaw, pitch))
    x = points[..., 0] * np.cos(a) - points[..., 1] * np.sin(a)
    y = points[..., 0] * np.sin(a) + points[..., 1] * np.cos(a)
    z = points[..., 2]
    return np.stack([x, y * np.cos(b) - z * np.sin(b), y * np.sin(b) + z * np.cos(b)], -1)


def _drawn(corners, yaw, pitch, middle, scale, size):
    p = turned(corners - middle, yaw, pitch)
    return np.stack([p[..., 0] * scale + size / 2, size / 2 - p[..., 2] * scale, p[..., 1]], -1)


def visible(points, corners, long, size=500):
    """Which points of a surface can be seen from outside, from the front, the sides, above or below."""
    low, high = corners.reshape(-1, 3).min(0), corners.reshape(-1, 3).max(0)
    middle, scale = (low + high) / 2, 0.95 * size / max(np.linalg.norm(high - low), 1e-9)
    out = np.zeros(len(points), bool)
    for look in LOOKS:
        deep = raster.frontmost(_drawn(corners, *look, middle, scale, size), size, size)[1]
        p = _drawn(points, *look, middle, scale, size)
        x, y = (np.floor(p[:, i] + 0.5).astype(int).clip(0, size - 1) for i in (0, 1))
        out |= p[:, 2] <= deep[y, x] + SEEN * long
    return out


# ---------------------------------------------------------------- distance


def _squared(points, t):
    """Squared distance of every point to every triangle."""
    best = np.full((len(points), len(t)), np.inf)
    turn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    size = np.einsum("ij,ij->i", turn, turn)
    within = size > 1e-30
    within = np.broadcast_to(within, best.shape).copy()
    for i in range(3):
        a, e = t[:, i], t[:, (i + 1) % 3] - t[:, i]
        w = points[:, None] - a
        share = (np.einsum("pti,ti->pt", w, e) / (np.einsum("ij,ij->i", e, e) + 1e-30)).clip(0, 1)
        off = w - share[..., None] * e
        best = np.minimum(best, np.einsum("pti,pti->pt", off, off))
        within &= np.einsum("pti,ti->pt", w, np.cross(turn, e)) >= 0
    up = np.einsum("pti,ti->pt", points[:, None] - t[:, 0], turn)
    return np.where(within, up**2 / (size + 1e-30), best)


def nearest(points, corners, leaf=16):
    """(distance to the surface, the triangle that is nearest) of every point, exact: points are taken in small heaps,
    and only the triangles that can be nearest to one of a heap are looked at."""
    far, which = np.empty(len(points)), np.empty(len(points), int)
    centre = corners.mean(1)
    reach = np.linalg.norm(corners - centre[:, None], axis=2).max(1)
    todo = [np.arange(len(points))] if len(points) else []
    while todo:
        heap = todo.pop()
        p = points[heap]
        if len(heap) > leaf:
            axis = np.ptp(p, axis=0).argmax()
            order = heap[p[:, axis].argsort()]
            todo += [order[: len(order) // 2], order[len(order) // 2 :]]
            continue
        middle = (p.min(0) + p.max(0)) / 2
        wide = np.linalg.norm(p - middle, axis=1).max()
        away = np.linalg.norm(centre - middle, axis=1)
        able = np.flatnonzero(away - reach <= (away + reach).min() + 2 * wide)
        d = np.concatenate([_squared(p, corners[q]) for q in np.array_split(able, len(able) // 4000 + 1)], 1)
        k = d.argmin(1)
        far[heap], which[heap] = np.sqrt(d[np.arange(len(heap)), k]), able[k]
    return far, which


def regions(points, marks):
    """{name: which points lie there}. `marks` are places on the answer; the unit is its eye to chin."""
    unit = marks["eye"][2] - marks["chin"]
    eye, nose, mouth, ear = (np.array(marks[q], float) for q in ("eye", "nose", "mouth", "ear"))
    x, y, z = np.abs(points[:, 0]), points[:, 1], points[:, 2]

    def within(at, wide, front, back, low, high):
        return (
            (abs(x - at[0]) < wide * unit) & (y > at[1] - front * unit) & (y < at[1] + back * unit)
            & (z > at[2] + low * unit) & (z < at[2] + high * unit)
        )  # fmt: skip

    return {
        "eyes": within(eye, 0.42, 0.3, 0.3, -0.24, 0.3),
        "nose": within(nose, 0.24, 0.2, 0.5, -0.14, 0.35),
        "mouth": within(mouth, 0.36, 0.25, 0.3, -0.15, 0.15),
        "jaw": (z < mouth[2] - 0.15 * unit) & (z > marks["chin"] - unit / 2),
        "ears": within(ear, 0.3, 0.4, 0.4, -0.55, 0.5),
    }


class Surface:
    """Triangles with evenly spread samples of what can be seen of them."""

    def __init__(self, corners, long, seed=0, many=MANY):
        self.corners = corners[area(corners) > 0]
        if not len(self.corners):
            raise ValueError("no surface")
        points, which = sampled(self.corners, many, seed)
        seen = visible(points, self.corners, long)
        self.points, self.which = points[seen], which[seen]
        self.normals = normals(self.corners)[self.which]


def f_score(mine, theirs, long):
    """{precision, recall, f} at both distances: `mine` are the distances of the handed in head to the answer."""
    out = {}
    for name, limit in (("0.5%", NEAR), ("2%", FAR)):
        p, r = (float((q <= limit * long).mean()) if len(q) else 0.0 for q in (mine, theirs))
        out[name] = {"precision": p, "recall": r, "f": 2 * p * r / (p + r) if p + r else 0.0}
    return out


def silhouettes(one, two, long, size=360):
    """Overlap of the outlines over views nobody was shown, each and the mean; one frame for both."""
    points = two.reshape(-1, 3)
    middle, scale = (points.min(0) + points.max(0)) / 2, 0.75 * size / long
    out = []
    for look in HELD:
        a, b = (raster.covered(_drawn(q, *look, middle, scale, size), size, size) for q in (one, two))
        out.append(float((a & b).sum() / max((a | b).sum(), 1)))
    return float(np.mean(out)), out


def compared(made, answer, marks, seed=0, many=MANY):
    """How near the surface of a head (triangles, world) is to that of the answer."""
    long = diagonal(answer.reshape(-1, 3))
    mine, theirs = Surface(made, long, 2 * seed, many), Surface(answer, long, 2 * seed + 1, many)
    out_, _ = nearest(mine.points, theirs.corners)
    back, which = nearest(theirs.points, mine.corners)
    angle = np.degrees(
        np.arccos(np.abs((theirs.normals * normals(mine.corners)[which]).sum(1)).clip(0, 1))
    )  # without sign: which way a face is wound says nothing of its shape
    out = {"head": f_score(out_, back, long) | {"normal": float(angle.mean()), "off": float(back.mean() / long)}}
    there, here = regions(theirs.points, marks), regions(mine.points, marks)
    for name in there:
        out[name] = f_score(out_[here[name]], back[there[name]], long)
        out[name]["normal"] = float(angle[there[name]].mean())
        out[name]["off"] = float(back[there[name]].mean() / long)
    out["silhouette"], out["silhouettes"] = silhouettes(mine.corners, theirs.corners, long)
    return out


def mended(made, start, answer, amount, long, seed=0, many=MANY, wired=None):
    """Of a repair: how much of the fault is gone, and how much of the rest was harmed. `made`, `start`, `answer` are
    triangles, `amount` how much of the fault each triangle of the answer had.

    fixed  1 - error left / error at the start, where the fault was; `wired` takes its place for a fault of the wires
    moved  share of the rest that is off by more than a quarter of a percent of the diagonal
    harm   error everywhere else, in units of the error the fault was at the start
    net    fixed - 2 harm, from -1 to 1: 1 is perfect, 0 nothing done. Mending counts less the more of the rest was
           moved, and nothing from SPOILT on: whoever mends and spoils stands below whoever did not touch it
    """
    theirs = Surface(answer, long, 2 * seed + 1, many)
    amount = amount[area(answer) > 0]

    def errors(corners):
        """The sum over the surface of how far it is off, (at the fault, elsewhere), and the share of the rest moved."""
        mine = Surface(corners, long, 2 * seed, many)
        out, whose = nearest(mine.points, theirs.corners)
        back = nearest(theirs.points, mine.corners)[0]
        total, rest = np.zeros(2), []
        for far, where, all_ in (
            (out, amount[whose], corners),
            (back, amount[theirs.which], answer),
        ):
            each = area(all_).sum() / many
            bad = np.where(far > STILL * long, far, 0)
            total += bad[where > 0].sum() * each / 2, bad[where <= 0].sum() * each / 2
            rest.append(far[where <= 0] > NEAR / 2 * long)
        return total, float(np.concatenate(rest).mean())

    (before, there), fringe = errors(start)
    (left, spoilt), moved = errors(made)
    spoilt = max(spoilt - there, 0)  # a place that was pulled may lie nearest to one beside it
    if wired is None:
        fixed = 1 - left / max(before, 1e-30)
    else:  # nothing was moved: weigh harm against half a percent of the diagonal over a tenth of the head
        fixed, before = wired, NEAR * long * area(answer).sum() / 10
        spoilt += left
    harm = spoilt / max(before, 1e-30)
    moved = max(moved - fringe, 0.0)
    earned = fixed * (np.clip(1 - moved / SPOILT, 0, 1) if fixed > 0 else 1)
    net = float(np.clip(earned - 2 * harm, -1, 1))
    return {"fixed": float(fixed), "harm": float(harm), "moved": moved, "net": net}


def itself(made, answer, others, many=8000):
    """{own, other, margin} of F at 0.5%: is it this head, or only some head? The others are moved to stand where the
    answer stands, so that only their shape speaks."""
    long, heads = diagonal(answer.reshape(-1, 3)), [answer]
    middle = (answer.reshape(-1, 3).min(0) + answer.reshape(-1, 3).max(0)) / 2
    for other in others:
        heads.append(other + middle - (other.reshape(-1, 3).min(0) + other.reshape(-1, 3).max(0)) / 2)
    mine, scores = Surface(made, long, 0, many), []
    for head in heads:
        own = Surface(head, long, 1, many)
        ways = nearest(mine.points, own.corners)[0], nearest(own.points, mine.corners)[0]
        scores.append(f_score(*ways, long)["0.5%"]["f"])
    return {"own": scores[0], "other": max(scores[1:]), "margin": scores[0] - max(scores[1:])}


def gained(before, after):
    """Share of what was left to gain from the head at the start: 1 all of it, 0 none, below 0 it got worse. None if
    there was nothing to gain."""
    return (after - before) / (1 - before) if before < 1 - 1e-6 else None


def copied(points, answer, long):
    """Share of the points of the answer that the handed in cage has in exactly the same place."""
    cells = {tuple(q) for q in np.round(points / (1e-5 * long)).astype(int)}
    near = [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)]
    own = np.round(answer / (1e-5 * long)).astype(int)
    return sum(any((a + x, b + y, c + z) in cells for x, y, z in near) for a, b, c in own) / max(len(own), 1)


# ---------------------------------------------------------------- wires


def loops(faces):
    """Which faces lie on a closed simple loop of quads."""
    on = np.zeros(len(faces), bool)
    for chain in closed(faces):
        on[chain] = True
    return on


def closed(faces):
    """The closed simple loops of quads, each as its faces in order: go in at one side, out at the opposite one, and
    come back to where it began without crossing a face twice."""
    beside = defaultdict(list)
    for n, face in enumerate(faces):
        for i, (a, b) in enumerate(zip(face, (*face[1:], face[0]), strict=True)):
            beside[(a, b) if a < b else (b, a)].append((n, i))
    across = {}
    for two in beside.values():
        if len(two) == 2 and two[0][0] != two[1][0]:
            across[two[0]], across[two[1]] = two[1], two[0]
    out, used = [], set()
    for n, face in enumerate(faces):
        for way in (0, 1):
            if len(face) != 4 or (n, way) in used:
                continue
            chain, (at, side) = [], (n, way)
            while True:
                chain.append(at)
                used.add((at, side % 2))
                after = across.get((at, side))
                if after is None or len(faces[after[0]]) != 4:
                    break
                at, side = after[0], (after[1] + 2) % 4
                if (at, side) == (n, way):
                    if len(set(chain)) == len(chain):
                        out.append(chain)
                    break
                if (at, side % 2) in used:
                    break
    return out


def rings(points, faces, marks, long):
    """{eyes: closed loops of quads that go once round an eye, of the eye with fewer; mouth}, seen from the front. One
    counts if it stays on its own side of the face and most of it can be seen: not in a socket, not round the head."""
    unit, tris = marks["eye"][2] - marks["chin"], flat(faces)[0]
    middle = np.array([points[f].mean(0) for f in faces])
    seen, chains = visible(middle, points[tris], long), closed(faces)
    wide = marks["eye"][0]

    def count(x, z, reach):
        # a little higher and lower too: a loop close round a slit misses its mark easily
        return max(around(x, z + off * unit, reach) for off in (-0.06, 0, 0.06))

    def around(x, z, reach):
        many = 0
        for chain in chains:
            q = middle[chain][:, [0, 2]] - (x, z)
            if (np.abs(q) > np.array(reach)).any() or seen[chain].mean() < 0.5:
                continue
            angle = np.arctan2(q[:, 1], q[:, 0])
            step = (np.diff(np.append(angle, angle[0])) + np.pi) % (2 * np.pi) - np.pi
            many += bool(abs(abs(step.sum()) - 2 * np.pi) < 0.1)
        return many

    eyes = [count(x, marks["eye"][2], (wide, 0.7 * unit)) for x in (wide, -wide)]
    return {"eyes": min(eyes), "mouth": count(0, marks["mouth"][2], (0.7 * unit, 0.5 * unit))}


def wiring(points, faces, long):
    """Of the cage as it is wired. Only faces that can be seen count, so that nothing hidden inside helps."""
    tris, whose = flat(faces)
    size = np.bincount(whose, area(points[tris]), len(faces))
    middle = np.array([points[f].mean(0) for f in faces])
    seen = visible(middle, points[tris], long)
    quad, sides, at = np.array([len(f) == 4 for f in faces]), defaultdict(int), defaultdict(set)
    shown = defaultdict(bool)
    for n, face in enumerate(faces):
        for a, b in zip(face, (*face[1:], face[0]), strict=True):
            edge = (a, b) if a < b else (b, a)
            sides[edge] += 1
            at[a].add(edge)
            at[b].add(edge)
            shown[a] |= bool(seen[n])
    odd = [len(e) != (3 if any(sides[q] == 1 for q in e) else 4) for v, e in at.items() if shown[v]]
    total = max(size[seen].sum(), 1e-30)
    return {
        "faces": len(faces),
        "quads": float(size[seen & quad].sum() / total),
        "on_loops": float(size[seen & loops(faces)].sum() / total),
        "irregular": float(np.mean(odd)) if odd else 1.0,
        "non_manifold": sum(q > 2 for q in sides.values()),
        "open": sum(q == 1 and shown[a] and shown[b] for (a, b), q in sides.items()),
    }


def closed_at(points, faces, answer, its_faces, where):
    """Share of the surface on closed loops at a place: that of the faces `where` of the answer."""
    tris, whose = flat(faces)
    size = np.bincount(whose, area(points[tris]), len(faces))
    theirs, of = flat(its_faces)
    middle = np.array([points[f].mean(0) for f in faces])
    here = where[of[nearest(middle, answer[theirs])[1]]]
    return float(size[here & loops(faces)].sum() / max(size[here].sum(), 1e-30))


def movement(rest, moved, faces):
    """Share of the surface that turns inside out or tears when points go from `rest` to `moved` (jaw open, lids
    closed). Only for a movement the handed in head brings along: see README, 动作."""
    tris, _ = flat(faces)
    size = area(rest[tris])
    goes = (np.linalg.norm(moved - rest, axis=1) > 1e-6 * diagonal(rest))[tris].any(1) & (size > 0)
    if not goes.any():
        return None
    a, b = rest[tris][goes], moved[tris][goes]
    over = (normals(a) * normals(b)).sum(1) < 0
    long = [np.linalg.norm(q - np.roll(q, -1, 1), axis=2) for q in (a, b)]
    torn = (long[1] / (long[0] + 1e-30)).max(1) > 4
    share = size[goes] / size[goes].sum()
    return {"over": float(share[over].sum()), "torn": float(share[torn].sum())}
