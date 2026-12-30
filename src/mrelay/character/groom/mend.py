# SPDX-License-Identifier: GPL-3.0-only
"""Faults of the net itself, as opposed to how the hair lies: found and put right in one go.

Finding and mending are the same code, once on a copy that is thrown away and once on the mesh. So whatever the check calls
mendable has been mended once already. It works on a bmesh, because that carries weights, UVs and the lock data along.
"""

from __future__ import annotations

import json

import bmesh
from mathutils import Vector

from . import store
from .strand import SMALL

NEAR = 2e-4  # head units: points of two edges this near to each other were meant to be one
NONE = 1e-5  # an edge of this length has none

SHEET = "mrelay_sheet"  # on an object: its hair is one layer that gets its thickness later, see `block`


class Net:
    """A bmesh with what is known about locks, whether it is hair already or just a mesh somebody modelled."""

    def __init__(self, bm, unit, names=None):
        self.bm, self.unit, self.names, self.rows = bm, unit, names, []
        self.sheet = False  # hair without a thickness yet: its rim is no hole
        i, v = bm.faces.layers.int, bm.verts.layers.int
        self.lock, self.line = i.get("hair_lock"), bm.loops.layers.int.get("hair_line")
        self.ring, self.tip = v.get("hair_ring"), v.get("hair_tip")
        self.hair = None not in (self.lock, self.line, self.ring, self.tip) and bool(names)

    def name(self, face):
        return self.names[face[self.lock]] if self.hair and face is not None else ""

    def say(self, kind, text, at, face=None, mended=True):
        self.rows.append(
            {"kind": kind, "lock": self.name(face), "text": text, "at": tuple(at), "mended": mended}
        )

    def border(self):
        return [e for e in self.bm.edges if len(e.link_faces) == 1]


def _litter(net):
    """Points and edges that belong to no face, faces that are there twice."""
    bm = net.bm
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        net.say("散点", f"{len(loose)} 个点不属于任何面", loose[0].co)
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    wires = [e for e in bm.edges if not e.link_faces]
    if wires:
        net.say("散边", f"{len(wires)} 条边不属于任何面", wires[0].verts[0].co)
        bmesh.ops.delete(bm, geom=wires, context="EDGES")
    seen, twice = set(), []
    for f in bm.faces:
        key = frozenset(v.index for v in f.verts)
        if key in seen:
            twice.append(f)
        seen.add(key)
    if twice:
        net.say("重复的面", f"{len(twice)} 个面叠了两份", twice[0].calc_center_median(), twice[0])
        bmesh.ops.delete(bm, geom=twice, context="FACES_ONLY")


def _seams(net):
    """Edges that lie on each other without being joined."""
    verts = list({v for e in net.border() for v in e.verts})
    found = bmesh.ops.find_doubles(net.bm, verts=verts, dist=NEAR * net.unit)["targetmap"]
    # the points of one small ring are near each other because they should be
    pairs = {a: b for a, b in found.items() if not any(b in e.verts for e in a.link_edges)}
    if not pairs:
        return
    face = next(iter(pairs)).link_faces[0]
    net.say("裂缝", f"{len(pairs)} 对点叠在一起却没连上", next(iter(pairs)).co, face)
    bmesh.ops.weld_verts(net.bm, targetmap=pairs)


def _poles(net):
    """A point of hair that was drawn together into one vertex: it becomes a small ring again."""
    bm, r = net.bm, SMALL * net.unit
    for v in list(bm.verts):
        faces = v.link_faces
        if (
            len(faces) < 4
            or any(len(f.verts) != 3 for f in faces)
            or any(len(e.link_faces) != 2 for e in v.link_edges)
        ):
            continue
        round_ = [e.other_vert(v) for e in v.link_edges]
        middle = sum((q.co for q in round_), Vector()) / len(round_)
        wide = max((a.co - b.co).length for a in round_ for b in round_)
        if (middle - v.co).length < (
            0.1 if net.hair else 0.3
        ) * wide:  # it lies flat between them and is no point
            continue
        if (
            net.hair
        ):  # hair in triangles: only at the end of a lock all neighbours lie in rings on one side of it
            rings = [q[net.ring] for q in round_]
            if v[net.ring] in rings or min(rings) < v[net.ring] < max(rings):
                continue
        net.say("发尖并成一点", f"{len(faces)} 个三角面收在一个点上，布料和细分都会出错", v.co, faces[0])
        new = {}
        for q in round_:
            new[q] = bm.verts.new(v.co + (q.co - middle).normalized() * r, v)
            if net.hair:
                new[q][net.tip] = 1
        for f in list(faces):
            a, b = (w for w in _turned(f, v)[1:])
            _face(net, (a, b, new[b], new[a]), f)
        bm.verts.remove(v)


def _turned(face, first):
    verts = list(face.verts)
    i = verts.index(first)
    return verts[i:] + verts[:i]


def _face(net, verts, like):
    """A new face that belongs where its neighbour `like` belongs; the lines run on through it."""
    known = {}
    if net.hair:
        for v in verts:
            for q in v.link_loops:
                if q.face[net.lock] == like[net.lock]:
                    known[v] = max(known.get(v, -1), q[net.line])
    f = net.bm.faces.new(verts, like)
    f.smooth, f.material_index = like.smooth, like.material_index
    if net.hair:
        for q in f.loops:
            q[net.line] = known.get(q.vert, -1)
    return f


def _points(net):
    """Rings without any size: cloth divides by the length of an edge."""
    bm, left = net.bm, {v for e in net.bm.edges if e.calc_length() < NONE * net.unit for v in e.verts}
    spots = []
    while left:
        ring, todo = set(), [left.pop()]
        while todo:
            v = todo.pop()
            ring.add(v)
            for e in v.link_edges:
                q = e.other_vert(v)
                if q in left and e.calc_length() < NONE * net.unit:
                    left.discard(q)
                    todo.append(q)
        spots.append(ring)
    if not spots:
        return
    first = next(iter(spots[0]))
    net.say("边长是零", f"{len(spots)} 处边长是零，布料会整个不动", first.co, first.link_faces[0])
    weld = {}
    for ring in spots:
        before = {v: [e.other_vert(v) for e in v.link_edges if e.other_vert(v) not in ring] for v in ring}
        if len(ring) < 3 or not all(before.values()):
            keep = next(iter(ring))
            weld.update({v: keep for v in ring if v is not keep})
            continue
        middle = sum((v.co for v in ring), Vector()) / len(ring)
        base = sum((q[0].co for q in before.values()), Vector()) / len(ring)
        for v, q in before.items():
            way = q[0].co - base
            v.co = middle + way.normalized() * SMALL * net.unit
    if weld:
        bmesh.ops.weld_verts(bm, targetmap=weld)


def _loops(edges):
    near, out = {}, []
    for e in edges:
        for a, b in (e.verts, reversed(e.verts)):
            near.setdefault(a, []).append(b)
    left = {v for v, q in near.items() if len(q) == 2}
    while left:
        loop = [left.pop()]
        while (step := next((q for q in near[loop[-1]] if q in left), None)) is not None:
            loop.append(step)
            left.discard(step)
        if loop[0] in near[loop[-1]] and len(loop) > 2:
            out.append(loop)
    return out


def _holes(net):
    """Openings that are neither the root nor the point of a lock. Only hair knows which those are."""
    if not net.hair or net.sheet:
        return
    loops, ends = _loops(net.border()), {}
    for f in net.bm.faces if loops else ():
        rings = [v[net.ring] for v in f.verts]
        low, high = ends.get(f[net.lock], (rings[0], rings[0]))
        ends[f[net.lock]] = min(low, *rings), max(high, *rings)
    for loop in loops:
        rings = {v[net.ring] for v in loop}
        if len(rings) == 1 and (rings == {0} or all(v[net.tip] for v in loop) or _is_end(net, loop)):
            continue
        owners = {
            f[net.lock] for v in loop for e in v.link_edges if len(e.link_faces) == 1 for f in e.link_faces
        }
        if any(rings.issuperset(ends[w]) for w in owners):
            continue  # from the root to the point and back: the outline of a flat lock
        n = len(loop)
        edge = next(e for e in loop[0].link_edges if loop[1] in e.verts)
        like = edge.link_faces[0]
        if edge.link_loops[0].vert is loop[0]:  # the new faces walk the rim the other way than the old ones
            loop.reverse()
        # rungs of a ladder over the hole, laid so that they are as short as can be
        best = min(
            range(n),
            key=lambda k: sum(
                (loop[(k + i) % n].co - loop[(k - 1 - i) % n].co).length for i in range(n // 2)
            ),
        )
        q, before = [loop[(best + i) % n] for i in range(n)], len(net.bm.faces)
        for i in range((n - 1) // 2):
            four = list(dict.fromkeys((q[i], q[i + 1], q[n - 2 - i], q[n - 1 - i])))
            if len(four) > 2 and not net.bm.faces.get(four):  # a face that hangs on nothing is no hole
                _face(net, four, like)
        if len(net.bm.faces) == before:
            continue
        text = f"一个 {n} 条边的洞" + ("，补完剩一个三角面" if n % 2 else "")
        net.say("破洞", text, sum((v.co for v in loop), Vector()) / n, like)


def _is_end(net, loop):
    """The open end of a tube: all its points have but one neighbour further up or down."""
    inside = {v for v in loop}
    return all(sum(e.other_vert(v) not in inside for e in v.link_edges) == 1 for v in loop) and all(
        v[net.ring] >= max(e.other_vert(v)[net.ring] for e in v.link_edges) for v in loop
    )


def turn_out(net, quiet=False):
    """All faces of a piece look the same way, and that way is out."""
    bm = net.bm
    left, turned, spot = set(bm.faces), 0, None
    while left:
        first = left.pop()
        piece, flip, todo = [first], {first: False}, [first]
        while todo:
            f = todo.pop()
            for q in f.loops:
                if len(q.edge.link_faces) != 2:
                    continue
                other = q.link_loop_radial_next
                if other.face in flip:
                    continue
                # neighbours that agree walk their common edge in opposite directions
                flip[other.face] = flip[f] ^ (other.vert is q.vert)
                left.discard(other.face)
                piece.append(other.face)
                todo.append(other.face)
        middle = sum((f.calc_center_median() for f in piece), Vector()) / len(piece)
        volume = sum(
            (-1 if flip[f] else 1) * f.calc_area() * f.normal.dot(f.calc_center_median() - middle)
            for f in piece
        )
        rim = sum(e.calc_length() for f in piece for e in f.edges if len(e.link_faces) == 1)
        area = sum(f.calc_area() for f in piece)
        if rim * rim > 9 * area:
            # a flat lock (4 pi and more, however it curls) holds no volume: there the side most faces show is the right one
            volume = sum((-1 if flip[f] else 1) * f.calc_area() for f in piece) or 1
        bad = [f for f in piece if flip[f] == (volume > 0)]
        if bad and volume:
            turned, spot = turned + len(bad), bad[0]
            for f in bad:
                f.normal_flip()
    if turned and not quiet:
        net.say("面朝反了", f"{turned} 个面朝里", spot.calc_center_median(), spot)


def _corners(net):
    """Two triangles side by side become one face with four corners."""
    before = [f for f in net.bm.faces if len(f.verts) == 3]
    if not before:
        return
    at, face = before[0].calc_center_median(), before[0]
    name = net.name(face)
    if net.hair:
        by = {}
        for f in before:
            by.setdefault(f[net.lock], []).append(f)
    else:
        by = {0: before}
    for faces in by.values():
        bmesh.ops.join_triangles(
            net.bm, faces=faces, angle_face_threshold=0.9, angle_shape_threshold=0.9, cmp_seam=False
        )
    left = sum(len(f.verts) != 4 for f in net.bm.faces)
    done = left < len(before)
    text = f"{len(before)} 个三角面" + (f"，并成四边面后还剩 {left} 个" if done and left else "")
    net.rows.append({"kind": "三角面", "lock": name, "text": text, "at": tuple(at), "mended": not left})


def _forks(net):
    """An edge with three faces is no surface. Which of them is too many, only the one who made it knows."""
    bad = [e for e in net.bm.edges if len(e.link_faces) > 2]
    if bad:
        e = bad[0]
        net.say("三个面共一条边", f"{len(bad)} 处", e.verts[0].co, e.link_faces[0], mended=False)


STEPS = (_litter, _seams, _poles, _points, _corners, _holes, turn_out, _forks)


def mend(obj, unit, write=False):
    """[{kind, lock, text, at, mended}] of one mesh object, `at` in its own space. With `write` they are put right."""
    names = json.loads(obj[store.KEY])["name"] if store.is_hair(obj) else None
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        net = Net(bm, unit, names)
        net.sheet = bool(obj.get(SHEET))
        for step in STEPS:
            bm.verts.index_update()
            bm.normal_update()
            step(net)
        if write and net.rows:
            bm.to_mesh(obj.data)
            obj.data.update()
        return net.rows
    finally:
        bm.free()
