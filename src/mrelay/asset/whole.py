# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""What a picture of a whole figure does not tell: a part or a layer that is not there, a ball that stands in for
a bow, cloth that comes out through the cloth over it, a flower that hangs in the air. The list of parts says what
has to be there; the meshes say what is. Needs mathutils and nothing else of Blender."""

from __future__ import annotations

import fnmatch

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from .hands import fingers

ROUND = 0.03  # a piece whose points stay this near to an ellipsoid or a box, in shares of its size, is one
LEAST = {"球": 0.008, "方块": 0.03}  # smaller than this share of the height they are beads and cut stones
FULL = 12  # fewer points than this say nothing about round
NEAR = 0.02  # cloth that comes out lies no further before the one over it than this share of the height
AIR = 0.002  # closer than this share of the height is attached
RAYS = 60  # along either side of every view
VIEWS = tuple((a, t) for t in (0, 25, -25) for a in range(0, 360, 30))

KEYS = {"objects", "over", "round", "loose", "on", "of", "note", "fingers"}


def listed(told, there):
    """{part: {"objects": [...], "over": [...], "round", "loose", "on"}} with the names of objects spelled out; `told`
    may use * in them, and a part that names none is the objects called after it: 花, 花.001, 花.瓣. "on" is the part
    it hangs from or is sewn to, "of" the thing it comes off with: a hairpin is flower, bow, ribbon and tassel. Without a list every object is a part of its own."""
    if not told:
        return {
            n: {"objects": [n], "over": [], "round": False, "loose": False, "on": "", "of": "", "fingers": 0}
            for n in there
        }
    out = {}
    for part, q in told.items():
        if not isinstance(q, dict):
            q = {"objects": q}
        if set(q) - KEYS:
            raise ValueError(
                f"{part}：不认识 {'、'.join(sorted(set(q) - KEYS))}，只有 {'、'.join(sorted(KEYS))}"
            )
        names, over = (
            ([v] if isinstance(v, str) else list(v))
            for v in (q.get("objects", [part, f"{part}.*"]), q.get("over", ()))
        )
        found = [n for n in there if any(fnmatch.fnmatchcase(n, p) for p in names)]
        out[part] = {"objects": found, "over": over} | {k: bool(q.get(k)) for k in ("round", "loose")}
        out[part] |= {k: q.get(k, "") for k in ("on", "of")}
        out[part]["fingers"] = int(q.get("fingers", 0))
    for part, q in out.items():
        if wrong := [o for o in q["over"] if o not in out or o == part]:
            raise ValueError(f"{part} 盖在 {'、'.join(wrong)} 外面，可是表里没有这一件")
    _hangs(out)
    return out


def _hangs(parts):
    """Refuse a list in which a part hangs on nothing, or two parts lie each over the other."""
    if any(q["on"] for q in parts.values()):
        for part, q in parts.items():
            if q["on"] and q["on"] not in parts:
                raise ValueError(f"{part} 挂在 {q['on']} 上，可是表里没有这一件")
        if len(free := [n for n, q in parts.items() if not q["on"]]) != 1:
            raise ValueError(f"只有身体可以不写挂在哪（on），现在有 {len(free)} 件没写：{'、'.join(free)}")
    for what, said in (("on", "挂来挂去挂回了自己"), ("over", "一层压一层压回了自己")):
        left = {n: {q["on"]} - {""} if what == "on" else set(q["over"]) for n, q in parts.items()}
        while done := {n for n, under in left.items() if not under & left.keys()}:
            left = {n: under for n, under in left.items() if n not in done}
        if left:
            raise ValueError(f"{'、'.join(left)}：{said}")
    if any(q["of"] for q in parts.values()):
        if lost := [n for n, q in parts.items() if not q["of"]]:
            raise ValueError(f"{'、'.join(lost)}：没写属于哪一整件（of）")
        for thing, own in things(parts).items():
            held = [n for n in own if parts[n]["on"] not in own]
            if len(held) != 1:
                raise ValueError(
                    f"{thing} 拿下来不是一整件：{'、'.join(held)} 各挂各的。一样东西只有一处固定在别的东西上，"
                    "其余的都挂在它自己身上；不然就是两样东西"
                )


def things(parts):
    """{thing: its parts}"""
    out = {}
    for part, q in parts.items():
        if q["of"]:
            out.setdefault(q["of"], []).append(part)
    return out


def pieces(points, triangles, near):
    """Which connected piece every triangle belongs to. Points in one place are one: files split them at seams."""
    points, triangles = np.asarray(points, float), np.asarray(triangles, int)
    _, one = np.unique(np.round(points / near).astype(np.int64), axis=0, return_inverse=True)
    t = one.ravel()[triangles]
    label = np.arange(t.max() + 1)
    ends = np.concatenate([t[:, [0, 1]], t[:, [1, 2]]])
    while True:
        low = label.copy()
        least = np.minimum(label[ends[:, 0]], label[ends[:, 1]])
        for k in (0, 1):
            np.minimum.at(low, ends[:, k], least)
        low = low[low]
        if (low == label).all():
            return np.unique(label[t[:, 0]], return_inverse=True)[1].ravel()
        label = low


def plain(points):
    """("球" or "方块" or "", how far the points are from it at most, nearly): any ellipsoid, however flat, and any
    box count."""
    p = np.unique(np.round(points, 9), axis=0)
    if len(p) < 8:
        return "", 1.0
    p = p - p.mean(0)
    axes = np.linalg.svd(p, full_matrices=False)[2]
    p = p @ axes.T
    half = np.ptp(p, axis=0) / 2
    if half.min() < 1e-3 * half.max():
        return "", 1.0  # a flat sheet
    p = (p - (p.max(0) + p.min(0)) / 2) / half
    off = {}
    if len(p) >= FULL:
        off["球"] = float(np.quantile(np.abs(np.linalg.norm(p, axis=1) - 1), 0.9))
    off["方块"] = float(np.quantile(1 - np.abs(p).max(1), 0.9))
    what = min(off, key=off.get)
    return (what if off[what] < ROUND else ""), off[what]


def standins(part, tall):
    """(share of the surface that is balls and boxes, how many of them, where the largest is) of one part, given
    as [(points, triangles, piece of every triangle)]."""
    whole = ball = 0.0
    many, most, at = 0, 0.0, None
    for points, triangles, piece in part:
        a, b, c = (points[triangles[:, k]] for k in range(3))
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        whole += area.sum()
        for k in range(piece.max() + 1):
            own = points[np.unique(triangles[piece == k])]
            what = plain(own)[0]
            if not what or np.ptp(own, axis=0).max() < LEAST[what] * tall:
                continue
            size = area[piece == k].sum()
            ball, many = ball + size, many + 1
            if size > most:
                most, at = size, own.mean(0).tolist()
    return ball / max(whole, 1e-12), many, at


def _tree(part):
    points, triangles, n = [], [], 0
    for p, t, _ in part:
        points += p.tolist()
        triangles += (t + n).tolist()
        n += len(p)
    return BVHTree.FromPolygons(points, triangles, all_triangles=True)


def _box(part):
    p = np.concatenate([q[0][np.unique(q[1])] for q in part])
    return p.min(0), p.max(0)


def _looks(low, high):
    """Rays from all round the figure onto a box: (starts, way) per view."""
    middle, r = (low + high) / 2, np.linalg.norm(high - low) / 2
    grid = (np.arange(RAYS) + 0.5) / RAYS * 2 - 1
    for turn, tilt in np.radians(VIEWS):
        way = -np.array([np.cos(turn) * np.cos(tilt), np.sin(turn) * np.cos(tilt), np.sin(tilt)])
        side = np.array([-np.sin(turn), np.cos(turn), 0.0])
        up = np.cross(side, way)
        corners = np.array(
            [[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]
        )
        wide, tall = (np.abs((corners - middle) @ v).max() for v in (side, up))
        u, v = np.meshgrid(grid * wide, grid * tall)
        yield middle - way * 2 * r + u.ravel()[:, None] * side + v.ravel()[:, None] * up, way


def out_through(outer, inner, tall):
    """{"share": of what is seen of `outer` where `inner` has come out through it, "deep": how far, nearly the most,
    "gap": how far apart they lie as a rule, "at": where} or None if they have no place in common.
    Where they are the wrong way round all over, it is all of it."""
    low, high = _box(outer)
    a, b = _tree(outer), _tree(inner)
    seen = []  # (how far `inner` lies behind, where on `outer`, its side one looks at, which way, where on `inner`)
    for starts, way in _looks(low, high):
        w = Vector(way)
        for s in starts.tolist():
            one = a.ray_cast(s, w)
            if one[0] is None:
                continue
            two = b.ray_cast(s, w)
            if two[0] is None:
                continue
            lean = abs(one[1].dot(w))
            if lean < 0.3:  # along the cloth one sees round its edge
                continue
            apart = (two[3] - one[3]) * lean
            if apart > -NEAR * tall:
                seen.append((apart, one[0], one[1] if one[1].dot(w) < 0 else -one[1], w, two[0]))
    if not seen:
        return None
    # under the hem one looks at the inside, where the inner cloth comes first as it should. The outside is the side
    # that is seen from more places, whichever of the two lies there
    near = KDTree(len(seen))
    for k, q in enumerate(seen):
        near.insert(q[1], k)
    near.balance()
    seen = [q for q in seen if sum(seen[k][2].dot(q[3]) for _, k, _ in near.find_n(q[1], 15)) < 0]
    over = [q[0] for q in seen if q[0] > 0]
    under, spots = np.array([-q[0] for q in seen if q[0] <= 0]), [q[4] for q in seen if q[0] <= 0]
    if not seen:
        return None
    told = {"share": len(under) / len(seen), "deep": 0.0, "at": None}
    told["gap"] = float(np.median(over)) / tall if over else 0.0
    if len(under):
        far = float(np.quantile(under, 0.95))
        told |= {"deep": far / tall, "at": list(spots[int(np.abs(under - far).argmin())])}
    return told


def adrift(parts, tall):
    """[(part, how far from the rest in shares of the height, where)] of what hangs in the air, the furthest first.
    What touches only its own kind hangs as well; the largest piece with all that is attached to it is the figure."""
    points, triangles, owner, names, n = [], [], [], [], 0
    for name, part in parts.items():
        for p, t, piece in part:
            points.append(p)
            triangles.append(t + n)
            owner.append(piece + len(names))
            names += [name] * (piece.max() + 1)
            n += len(p)
    points, triangles, owner = np.concatenate(points), np.concatenate(triangles), np.concatenate(owner)
    tree = BVHTree.FromPolygons(points.tolist(), triangles.tolist(), all_triangles=True)
    up = np.arange(len(names))

    def root(i):
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i

    cut = np.array(tree.overlap(tree), int).reshape(-1, 2)
    for i, j in np.unique(owner[cut], axis=0):
        up[root(i)] = root(j)
    own = [np.unique(triangles[owner == k]) for k in range(len(names))]
    for k in range(len(names)):
        few = own[k][np.unique(np.linspace(0, len(own[k]) - 1, 400).astype(int))]
        for p in points[few].tolist():
            for hit in tree.find_nearest_range(p, AIR * tall):
                i, j = root(k), root(owner[hit[2]])
                if i != j:
                    up[i] = j
    roots = np.array([root(k) for k in range(len(names))])
    size = [np.linalg.norm(np.ptp(points[q], axis=0)) for q in own]
    body = roots[int(np.argmax(size))]
    out = []
    for r in np.unique(roots[roots != body]):
        mine = np.isin(owner, np.flatnonzero(roots == r))
        rest = BVHTree.FromPolygons(points.tolist(), triangles[~mine].tolist(), all_triangles=True)
        spots = points[np.unique(triangles[mine])]
        far = min(rest.find_nearest(p)[3] for p in spots.tolist())
        for name in sorted({names[k] for k in np.flatnonzero(roots == r)}):
            out.append((name, float(far / tall), spots.mean(0).tolist()))
    return sorted(out, key=lambda q: -q[1])


def measured(told, meshes):
    """([(code, value, part, where)] for asset.checks, {part: what was measured}) of a figure, from the list of its
    parts and {object: (points in the world, triangles)}."""
    parts = listed(told, list(meshes))
    used = [n for q in parts.values() for n in q["objects"]]
    if not used:
        raise ValueError("零件表里的对象一个都不在场景里")
    points = np.concatenate([meshes[n][0][np.unique(meshes[n][1])] for n in dict.fromkeys(used)])
    tall = float(np.ptp(points[:, 2]))
    cut = {n: (*meshes[n], pieces(*meshes[n], 1e-5 * tall)) for n in dict.fromkeys(used)}
    solid = {k: [cut[n] for n in q["objects"]] for k, q in parts.items()}
    found, notes = [], {}
    for part, q in parts.items():
        note = notes[part] = {"objects": q["objects"]}
        found.append(("PART_MISSING", float(not q["objects"]), part, None))
        if not q["objects"]:
            continue
        shared = [o for o in parts if o != part and set(parts[o]["objects"]) & set(q["objects"])]
        found.append(("LAYER_SHARED", float(len(shared)), part, None))
        if shared:
            note["shared"] = shared
        if not q["round"]:
            share, many, at = standins(solid[part], tall)
            note["balls"] = {"share": round(share, 3), "many": many}
            found.append(("PART_BALL", share, part, at))
        if q["fingers"]:
            p, t = max((meshes[n] for n in q["objects"]), key=lambda m: np.ptp(m[0][:, 2]))
            note["fingers"] = {}
            for side, hand in ((1, "左手"), (-1, "右手")):
                long = fingers(p, t, side)
                note["fingers"][hand] = [round(v / long[0], 2) for v in long]
                found.append(("HAND_FINGERS", float(abs(len(long) - q["fingers"])), f"{part} {hand}", None))
                if len(long) > 2:
                    found.append(("HAND_EVEN", 1 - long[1] / long[0], f"{part} {hand}", None))
        for other in q["over"]:
            if not solid[other] or other in shared:
                continue
            one = out_through(solid[part], solid[other], tall)
            note.setdefault("over", {})[other] = one
            if one:
                found.append(("LAYER_OUT", one["share"], f"{other} 从 {part}", one["at"]))
    others = {
        n: (*q, pieces(*q, 1e-5 * tall)) for n, q in meshes.items() if n not in cut
    }  # they may hold a part up
    hung, seen = {}, {"": list(others.values())} if others else {}
    for name in cut:
        part = next(k for k, q in parts.items() if name in q["objects"])
        seen.setdefault(part, []).append(cut[name])
    for part, far, at in adrift(seen, tall):
        hung.setdefault(part, (far, at))
    for part, q in parts.items():
        if q["objects"] and not q["loose"]:
            far, at = hung.get(part, (0.0, None))
            notes[part]["air"] = round(far, 4)
            found.append(("PART_AIR", far, part, at))
    return found, notes
