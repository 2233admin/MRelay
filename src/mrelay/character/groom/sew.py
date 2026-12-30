# SPDX-License-Identifier: GPL-3.0-only
"""Loose locks sewn into the hair they lie on, so that a head somebody built out of pieces becomes one net.

The form stays: nothing is laid anew.
  - Where a hole of the right size is to be had the lock is sewn on all round: its buried end is cut off, faces are taken
    out of the surface below until the hole has as many corners as the cut, and the two edges are joined. It is what
    `sprout.grow` does for a lock that is being drawn.
  - Mostly the faces below are far bigger than the lock, and such a seam would gape. Then it gets a stitch: a small window
    in a face of its underside, one in the face below that looks at it, and a short tube between the two. No point there
    was before moves and nobody sees it, but it holds.
"""

from __future__ import annotations

import json
from itertools import pairwise

import bmesh
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from . import live, mend, solver, sprout, store
from .store import lock_of
from .store import unit as _unit

FAR = 0.08  # head units: a hole whose corners are further than this from the cut on average would gape
STITCH = 0.4  # a stitch is hidden and may be longer
FACES = 60  # how many places nearest to the cut are tried
INNER = 1  # up to this layer the hair lies on the head on its own and is not part of the net one sees


def candidates(scene):
    """The hair one sees that was not made here: what is made here is sewn by drawing it with `from`."""
    from .author import MINE

    layers = {**solver.LAYER, **{g.name: g.layer for g in scene.mrelay_groom.groups}}
    return [
        o
        for o in live.hair(scene)
        if MINE not in o and layers.get(json.loads(o[store.KEY])["group"], 2) > INNER
    ]


def join(context, objects):
    """One object out of several. Every lock remembers the group it came from."""
    objects = sorted(objects, key=lambda o: -len(o.data.polygons))
    main = objects[0]
    for o in objects:
        if o.data.users > 1:  # two objects on one mesh would be numbered on twice
            o.data = o.data.copy()
    for o in objects[
        1:
    ]:  # joining moves the points only, not what is written on them in the space of the object
        m = np.array(main.matrix_world.inverted() @ o.matrix_world)
        for n in ("hair_rest", "hair_done"):
            if n in o.data.attributes:
                p = store._get(o.data, n, "vector", 3) @ m[:3, :3].T + m[:3, 3]
                store._put(o.data, n, "FLOAT_VECTOR", "POINT", "vector", np.asarray(p, np.float32))
        if np.linalg.det(m[:3, :3]) < 0:
            o.data.flip_normals()
    head: dict = {"name": [], "split": [], "groups": [], "pieces": {}}
    for o in objects:
        x = store.read(o)
        body, many = sprout.bodies(x[1], len(x[0])), len(set(head["pieces"].values())) + 1
        old = x[5].get("pieces")
        for f, w in zip(x[1], x[5]["face"], strict=True):
            name = lock_of(x[5]["name"][w])
            head["pieces"].setdefault(name, many + (old[name] if old else int(body[f[0]])))
        one = json.loads(o[store.KEY])
        data = o.data.attributes["hair_lock"].data
        lock = np.empty(len(data), np.int32)
        data.foreach_get("value", lock)
        data.foreach_set("value", lock + len(head["name"]))
        head["name"] += one["name"]
        head["split"] += one["split"]
        head["groups"] += one.get("groups") or [one["group"]] * len(one["name"])
    if len(objects) > 1:
        with context.temp_override(
            active_object=main, object=main, selected_objects=objects, selected_editable_objects=objects
        ):
            bpy.ops.object.join()
    main[store.KEY] = json.dumps({**json.loads(main[store.KEY]), **head}, ensure_ascii=False)
    return main


def _beside(x, body):
    """{(piece, row): {point: its neighbours in that row}}, read once for all pieces."""
    ring, whose, out = np.asarray(x[5]["at"])[:, 2].tolist(), body.tolist(), {}
    for f in x[1]:
        for a, b in zip(f, (*f[1:], f[0]), strict=False):
            if ring[a] == ring[b]:
                near = out.setdefault((whose[a], ring[a]), {})
                near.setdefault(a, set()).add(b)
                near.setdefault(b, set()).add(a)
    return out


def _ring_loops(x, body, k, row, beside):
    """The closed walk along row `row` of a piece, or None where the piece is cut open already."""
    ring = np.asarray(x[5]["at"])[:, 2]
    near = beside.get((k, row), {})
    every = np.nonzero((body == k) & (ring == row))[0]
    if len(near) != len(every) or any(len(q) != 2 for q in near.values()) or len(every) < 4:
        return None
    loop = [int(every[0])]
    while (
        step := next((q for q in near[loop[-1]] if q not in loop[-2:] and q != loop[0]), None)
    ) is not None:
        loop.append(int(step))
        if len(loop) > len(every):
            return None
    return loop if len(loop) == len(every) else None


def _cuts(x, body, k, tree, beside):
    """Where the loose piece can be cut: [(row, loop)], from the first row that is out of the hair below it on."""
    points, ring = np.asarray(x[0]), np.asarray(x[5]["at"])[:, 2]
    last = int(ring[body == k].max())
    found = []
    for row in range(1, max(2, int(0.6 * last))):
        if (loop := _ring_loops(x, body, k, row, beside)) is None:
            continue
        middle = points[loop].mean(0)
        spot, normal, _, _ = tree.find_nearest(middle.tolist())
        high = (middle - np.array(spot)) @ np.array(normal) if spot is not None else 0.0
        found.append((row, loop, high))
    if not found:
        return []
    first = next((i for i, q in enumerate(found) if q[2] > 0), len(found) - 1)
    return [(row, loop) for row, loop, _ in found[max(first - 1, 0) : first + 2]]


def _patches(faces, at, n, wide, high):
    """The numbers of `high` rows of `wide` faces with face n as the upper left one, and the way round their edge."""
    left, top = at
    rows, begin = [], n
    for _ in range(high):
        row = [begin]
        while len(row) < wide:
            q = faces[row[-1]][3]
            step = left.get((q[3], q[2]))
            if step is None or step in row:
                return None
            row.append(step)
        rows.append(row)
        q = faces[begin][3]
        begin = top.get((q[1], q[2]))
        if begin is None and len(rows) < high:
            return None
    for a, b in pairwise(rows):  # the rows must lie under each other all along
        if any(
            faces[i][3][1] != faces[j][3][0] or faces[i][3][2] != faces[j][3][3]
            for i, j in zip(a, b, strict=True)
        ):
            return None
    edge = [faces[i][3][0] for i in rows[0]] + [faces[rows[0][-1]][3][3]]
    edge += [faces[r[-1]][3][2] for r in rows]
    edge += [faces[i][3][1] for i in reversed(rows[-1])]
    edge += [faces[r[0]][3][0] for r in reversed(rows[1:])]
    flat = [i for r in rows for i in r]
    return (flat, edge) if len(set(edge)) == len(edge) == 2 * (wide + high) else None


def _look(corners):
    """The middle of faces and the way they look."""
    way = np.cross(corners[..., 2, :] - corners[..., 0, :], corners[..., 3, :] - corners[..., 1, :])
    return corners.mean(-2), _unit(way)


class _Host:
    """The outside of the hair below, where holes may be cut. What does not depend on the cut is only worked out once."""

    def __init__(self, x, faces, allowed):
        self.points, tips = np.asarray(x[0]), set(x[4])
        self.use = {n: v for n, v in faces.items() if n in allowed and not tips & set(v[3])}
        self.at = (
            {(q[0], q[1]): n for n, (*_, q) in self.use.items()},
            {(q[0], q[3]): n for n, (*_, q) in self.use.items()},
        )
        self.numbers = np.array(list(self.use), int)
        corners = np.array([x[1][n] for n in self.use], int).reshape(-1, 4)
        self.middle, self.out = _look(self.points[corners])
        self.whole = BVHTree.FromPolygons(self.points.tolist(), x[1])
        self.known: dict = {}

    def patch(self, n, wide, high):
        key = n, wide, high
        if key not in self.known:
            self.known[key] = _patches(self.use, self.at, n, wide, high)
        return self.known[key]

    def best(self, loop):
        """The hole that fits the cut best: (how far, faces to take out, edge of the hole in the order of the cut)."""
        if not self.use:
            return None
        want, many = self.points[loop], len(loop)
        half = many // 2
        off = np.linalg.norm(self.middle - want.mean(0), axis=1)
        near = self.numbers[np.argsort(off, kind="stable")[:FACES]].tolist()
        found = [
            (n, *hole)
            for high in range(1, min(half, 4))
            for n in near
            if (hole := self.patch(n, half - high, high)) is not None
        ]
        if not found:
            return None
        ways = np.array([way for *_, edge in found for way in (edge, edge[::-1])])
        turn = (np.arange(many)[:, None] + np.arange(many)) % many
        far = np.linalg.norm(self.points[ways[:, turn]] - want, axis=3).mean(2)
        way, k = np.unravel_index(int(far.argmin()), far.shape)
        n, flat, _ = found[way // 2]
        return float(far[way, k]), flat, ways[way][turn[k]].tolist(), self.use[n][2]


def _join(obj, x, body, k, row, loop, hole, unit):
    """Cut off the buried end, open the hair below, bridge the two edges."""
    _, flat, edge, host_row = hole
    ring = np.asarray(x[5]["at"])[:, 2]
    mine = sorted({x[5]["face"][n] for n, f in enumerate(x[1]) if body[f[0]] == k})
    names = json.loads(obj[store.KEY])
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        v_ring = bm.verts.layers.int["hair_ring"]
        verts = [bm.verts[i] for i in loop], [bm.verts[i] for i in edge]
        gone = [
            f for f in bm.faces if body[f.verts[0].index] == k and any(ring[v.index] < row for v in f.verts)
        ]
        gone += [bm.faces[n] for n in flat]
        net = mend.Net(bm, unit, names["name"])
        like = [
            next(f for f in v.link_faces if f not in gone and all(ring[q.index] >= row for q in f.verts))
            for v in verts[0]
        ]
        shift = host_row + 2 - row
        for v in bm.verts:
            if body[v.index] == k:
                v[v_ring] += shift
        for i in range(len(loop)):
            j = (i + 1) % len(loop)
            mend._face(net, (verts[1][i], verts[1][j], verts[0][j], verts[0][i]), like[i])
        bmesh.ops.delete(bm, geom=gone, context="FACES")
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        for _ in range(3):  # the seam runs from the one form into the other
            bmesh.ops.smooth_vert(
                bm, verts=verts[0], factor=0.5, use_axis_x=True, use_axis_y=True, use_axis_z=True
            )
        bm.normal_update()
        mend.turn_out(net, quiet=True)
        bm.to_mesh(obj.data)
    finally:
        bm.free()
    for i in mine:
        names["split"][i] = [max(int(s) + shift, host_row + 1) for s in names["split"][i]]
    obj[store.KEY] = json.dumps(names, ensure_ascii=False)
    obj.data.update()


def _stitches(x, body, k, host):
    """[(face of the piece, face of the hair below, how their corners go together)], at most one for every lock."""
    points, ring, tips = np.asarray(x[0]), np.asarray(x[5]["at"])[:, 2], set(x[4])
    last = max(int(ring[body == k].max()), 1)

    def look(n):
        return _look(points[list(x[1][n])])

    pairs = []
    for n, f in enumerate(x[1]):
        if body[f[0]] != k or len(f) != 4 or tips & set(f):
            continue
        down = float(ring[list(f)].max()) / last
        if down > 0.6:
            continue
        middle, way = look(n)
        d = host.middle - middle
        far = np.linalg.norm(d, axis=1)
        d /= far[:, None] + 1e-12
        good = (far < STITCH) & (d @ way > 0.3) & (-(d * host.out).sum(1) > 0.3)
        for i in np.nonzero(good)[0]:
            pairs.append((far[i] + 0.1 * down, x[5]["face"][n], n, int(host.numbers[i])))
    found, locks, used = [], set(), set()

    def clear(n, m):
        """Nothing between the two, not even at the rim of the tube."""
        (a, _), (b, _) = look(n), look(m)
        for p in (a, *(a + 0.3 * (points[v] - a) for v in x[1][n])):
            way = b - p
            far = float(np.linalg.norm(way))
            hit = host.whole.ray_cast((p + 1e-4 * way).tolist(), way.tolist(), 0.999 * far)
            if hit[2] is not None and hit[2] not in (n, m):
                return False
        return True

    for _, lock, n, m in sorted(pairs):
        if lock in locks or used & {*x[1][n], *x[1][m]} or not clear(n, m):
            continue
        locks.add(lock)
        used |= {*x[1][n], *x[1][m]}
        a, b = list(x[1][n]), list(x[1][m])[::-1]
        turn = min(range(4), key=lambda t: np.linalg.norm(points[a] - points[b[t:] + b[:t]], axis=1).sum())
        found.append((n, m, a, b[turn:] + b[:turn]))
    return found


def _window(net, face, wide, towards):
    """Four new points round the middle of a face, or as near to `towards` as fits, and four faces around them."""
    corners = list(face.verts)
    middle = face.calc_center_median()
    size = min((corners[i].co - corners[i - 1].co).length for i in range(4))
    share = min(0.5, wide / max(size, 1e-9))
    off = towards - middle
    off -= face.normal * off.dot(face.normal)
    room = 0.3 * (1 - share) * size
    middle += off * min(1.0, room / max(off.length, 1e-9))
    base = face.calc_center_median()
    new = [net.bm.verts.new(middle + share * (v.co - base), v) for v in corners]
    for i in range(4):
        j = (i + 1) % 4
        mend._face(net, (corners[i], corners[j], new[j], new[i]), face)
    return dict(zip(corners, new, strict=True)), share * size


def _stitch(obj, stitches, unit):
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        net = mend.Net(bm, unit, json.loads(obj[store.KEY])["name"])
        every = [
            (bm.faces[n], bm.faces[m], [bm.verts[i] for i in a], [bm.verts[i] for i in b])
            for n, m, a, b in stitches
        ]
        bm.normal_update()
        for mine, other, a, b in every:
            size = min(min(f.edges, key=lambda e: e.calc_length()).calc_length() for f in (mine, other))
            up, wide = _window(net, mine, 0.25 * size, other.calc_center_median())
            down, _ = _window(net, other, max(0.25 * size, wide), mine.calc_center_median())
            a, b = [up[v] for v in a], [down[v] for v in b]
            for i in range(4):
                j = (i + 1) % 4
                f = mend._face(net, (b[i], b[j], a[j], a[i]), mine)
                for q in f.loops:  # it is on the inside: no line of the lock runs over it
                    q[net.line] = -1
        gone = [f for one in every for f in one[:2]]
        bmesh.ops.delete(bm, geom=gone, context="FACES_ONLY")
        bm.normal_update()
        mend.turn_out(net, quiet=True)
        bm.to_mesh(obj.data)
    finally:
        bm.free()
    obj.data.update()


def sew(obj, unit, into):
    """Sew every loose piece of `obj` into the biggest one. `into(points)`: to head units. Gives (sewn, left with why)."""
    sewn, far = [], {}
    # a mirrored object shows its faces from behind: mirrored back they look out again, and only distances matter here
    way = [-1 if obj.matrix_world.determinant() < 0 else 1, 1, 1]
    while True:
        x = store.read(obj)
        x = (into(x[0]) * way, *x[1:])
        body = sprout.bodies(x[1], len(x[0]))
        many = np.bincount([body[f[0]] for f in x[1]])
        main = int(many.argmax())
        own = {}
        for f, w in zip(x[1], x[5]["face"], strict=True):
            own.setdefault(int(body[f[0]]), {})[x[5]["name"][w]] = True
        todo = [k for k in own if k != main and k not in far]
        if not todo:
            return sewn, [(lock_of(n), "离旁边的头发太远，够不着") for n in far.values()]
        faces = sprout._outside(x)
        allowed = {n for n in faces if body[x[1][n][0]] == main}
        tree = _tree(x, allowed)
        best, host, beside = None, _Host(x, faces, allowed), _beside(x, body)
        for k in todo:
            for row, loop in _cuts(x, body, k, tree, beside):
                # a hole this near has a corner within that distance, so a cut far from all hair needs no look
                if len(loop) % 2 or all(tree.find_nearest(p, FAR)[0] is None for p in x[0][loop].tolist()):
                    continue
                if (hole := host.best(loop)) is None:
                    continue
                if best is None or hole[0] < best[0][0]:
                    best = hole, k, row, loop
        if best is None or best[0][0] > FAR:
            gap = {k: min(tree.find_nearest(p)[3] for p in x[0][body == k].tolist()) for k in todo}
            for k in sorted(todo, key=gap.get):
                if found := _stitches(x, body, k, host):
                    _stitch(obj, found, unit)
                    sewn.append(tuple(dict.fromkeys(map(lock_of, own[k]))))
                    far.clear()  # the numbers of the points are others now, and the net reaches further
                    break
                far[k] = next(iter(own[k]))
            continue
        hole, k, row, loop = best
        _join(obj, x, body, k, row, loop, hole, unit)
        sewn.append(tuple(dict.fromkeys(map(lock_of, own[k]))))
        far.clear()


def _tree(x, allowed):
    return BVHTree.FromPolygons(np.asarray(x[0]).tolist(), [x[1][n] for n in allowed])
