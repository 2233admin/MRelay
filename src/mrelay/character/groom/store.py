# SPDX-License-Identifier: GPL-3.0-only
"""What makes a Blender mesh a set of locks, kept on the mesh itself so that it survives editing, copying and saving.

  face    hair_lock   which lock
  point   hair_ring   which ring down the lock, 0 at the root; hair_tip: belongs to a ring scaled to nothing
  corner  hair_line   which line across the lock (0 one edge, .. the other edge), -1 for the inner side
  point   hair_rest   where the point is before the stack; hair_done: where the last run left it
  object  mrelay_hair {"group", "name": [..], "split": [[rings shared with the lock before, with the one after], ..],
                       "axis": the middle line of a tail in head units, only for hair that is tied}

Positions are read in head units: the head is 2.47 high and sits where it does on the character these numbers were found
on, faces -Y and stands along Z. So every distance in the operators and the solver holds for a character of any size.
"""

from __future__ import annotations

import json
from contextlib import contextmanager

import numpy as np

KEY = "mrelay_hair"
HEAD, MIDDLE = 2.472, np.array([0.0, 0.302, 5.589])
_known: dict = {}
MARK = "·尖"  # `name·尖2` is the second point of the end of a lock


# ---------------------------------------------------------------- what all parts use, without Blender
def lock_of(name):
    """The stroke a point of an end belongs to."""
    return name.split(MARK)[0]


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def ease(t):
    """0 to 1 without a corner at either end."""
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def slider(text, lo, hi, start):
    return {"text": text, "lo": lo, "hi": hi, "start": start}


def is_hair(obj):
    return obj is not None and obj.type == "MESH" and KEY in obj and "hair_lock" in obj.data.attributes


def _get(mesh, name, kind, width=1):
    data = mesh.attributes[name].data
    out = np.empty(len(data) * width, {"value": np.int32, "vector": np.float32}.get(kind, np.float32))
    data.foreach_get(kind, out)
    return out if width == 1 else out.reshape(-1, width)


def _put(mesh, name, kind, domain, field, values):
    old = mesh.attributes.get(name)
    if old is not None and (old.data_type != kind or old.domain != domain):
        mesh.attributes.remove(old)
        old = None
    (old or mesh.attributes.new(name, kind, domain)).data.foreach_set(field, np.asarray(values).ravel())


def mark(obj, x):
    """Write what `x` knows about its locks onto the mesh. Points and faces must be the same."""
    mesh, meta = obj.data, x[5]
    if len(mesh.vertices) != len(x[0]) or len(mesh.polygons) != len(x[1]):
        raise ValueError(f"{obj.name} 的点或面和发束数据对不上")
    line = np.full(len(mesh.loops), -1, np.int32)
    where = [{v: j for j, c in enumerate(lines) for v in c if v >= 0} for lines in meta["lines"]]
    corner = 0
    for f, lock in zip(x[1], meta["face"], strict=False):
        for v in f:
            line[corner] = where[lock].get(v, -1)
            corner += 1
    tip = np.zeros(len(x[0]), np.int32)
    tip[list(x[4])] = 1
    _put(mesh, "hair_lock", "INT", "FACE", "value", np.asarray(meta["face"], np.int32))
    _put(mesh, "hair_ring", "INT", "POINT", "value", np.asarray(meta["at"])[:, 2].astype(np.int32))
    _put(mesh, "hair_line", "INT", "CORNER", "value", line)
    _put(mesh, "hair_tip", "INT", "POINT", "value", tip)
    split = [[int(a) for a in s] for s in meta["split"]]
    head = {"group": meta["group"], "name": list(meta["name"]), "split": split}
    if meta.get("axis") is not None:
        head["axis"] = np.round(meta["axis"], 4).tolist()
    obj[KEY] = json.dumps(head, ensure_ascii=False)


def read(obj):
    """(V, F, None, creases, tips, meta) of a marked mesh, points in the mesh's own space."""
    mesh = obj.data
    points = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", points)
    points = points.reshape(-1, 3).astype(float)
    corners = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    lock, ring = _get(mesh, "hair_lock", "value"), _get(mesh, "hair_ring", "value")
    line, tip = _get(mesh, "hair_line", "value"), _get(mesh, "hair_tip", "value")
    crease = mesh.attributes.get("crease_edge")
    sharp = np.zeros(0, np.float32)
    if crease is not None:
        sharp = np.empty(len(crease.data), np.float32)
        crease.data.foreach_get("value", sharp)
    key = (*tuple(hash(a.tobytes()) for a in (corners, lock, ring, line, tip, sharp)), obj[KEY])
    if key in _known:
        return points, *_known[key]
    head = json.loads(obj[KEY])
    faces, start = [], 0
    for p in mesh.polygons:
        faces.append(tuple(corners[start : start + p.loop_total].tolist()))
        start += p.loop_total
    if len(lock) and (lock.min() < 0 or lock.max() >= len(head["name"])):
        raise ValueError(f"{obj.name} 里有面不属于任何一束，请重新识别")
    lines = [{} for _ in head["name"]]
    start = 0
    for f, w in zip(faces, lock.tolist(), strict=False):
        for i, v in enumerate(f):
            if line[start + i] >= 0:
                lines[w][int(line[start + i]), int(ring[v])] = v
        start += len(f)
    full = []
    for at in lines:
        if not at:
            full.append([])
            continue
        across, down = (max(k[i] for k in at) + 1 for i in (0, 1))
        full.append([[at.get((j, r), -1) for r in range(down)] for j in range(across)])
    creases = {}
    for i in np.nonzero(sharp)[0]:
        creases[tuple(mesh.edges[int(i)].vertices)] = float(sharp[i])
    at = np.zeros((len(points), 3), int)
    at[:, 2] = ring
    meta = {
        **head,
        "split": [tuple(s) for s in head["split"]],
        "face": lock.tolist(),
        "lines": full,
        "at": at,
    }
    rest = faces, None, creases, np.nonzero(tip)[0].tolist(), meta
    if len(_known) > 40:
        _known.clear()
    _known[key] = rest
    return points, *rest


def rest_points(obj, now):
    """The points before the stack. What was moved by hand since the last run is carried over to them."""
    mesh = obj.data
    if "hair_rest" not in mesh.attributes or "hair_done" not in mesh.attributes:
        return now
    rest, done = (_get(mesh, n, "vector", 3).astype(float) for n in ("hair_rest", "hair_done"))
    by_hand = now - done
    return rest + np.where(np.abs(by_hand) > 1e-6, by_hand, 0)


def put(mesh, points):
    """New places for all points. Shape keys hold places of their own, and those are what one sees: all make the same move."""
    points = np.asarray(points, np.float32).reshape(-1, 3)
    if mesh.shape_keys is not None:
        old = np.empty(points.size, np.float32)
        mesh.vertices.foreach_get("co", old)
        for key in mesh.shape_keys.key_blocks:
            at = np.empty(points.size, np.float32)
            key.data.foreach_get("co", at)
            key.data.foreach_set("co", at + (points.ravel() - old))
    mesh.vertices.foreach_set("co", points.ravel())


def write(obj, points, rest):
    mesh = obj.data
    points = np.asarray(points, np.float32)
    put(mesh, points)
    _put(mesh, "hair_rest", "FLOAT_VECTOR", "POINT", "vector", np.asarray(rest, np.float32))
    _put(mesh, "hair_done", "FLOAT_VECTOR", "POINT", "vector", points)
    mesh.update()


def moved_from(obj, points):
    """What lies between `points` and where the hair is now counts as moved by hand: it stays when the stack runs again."""
    _put(obj.data, "hair_done", "FLOAT_VECTOR", "POINT", "vector", np.asarray(points, np.float32))


def world(obj):
    """Points and faces of any mesh in world space."""
    mesh = obj.data
    p = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", p)
    m = np.array(obj.matrix_world)
    return p.reshape(-1, 3).astype(float) @ m[:3, :3].T + m[:3, 3], [tuple(q.vertices) for q in mesh.polygons]


_STILL: dict | None = None


@contextmanager
def still():
    """While only the hair changes, the head and the body are read once and not dozens of times."""
    global _STILL
    outer, _STILL = _STILL, _STILL if _STILL is not None else {}
    try:
        yield
    finally:
        _STILL = outer


def once(key, make):
    if _STILL is None:
        return make()
    if key not in _STILL:
        _STILL[key] = make()
    return _STILL[key]


def skin(obj):
    return once(("skin", obj.name), lambda: _skin(obj))


def _skin(obj):
    """Points and faces of a head or a body in world space as they are seen, with the modifiers: half a head with a mirror
    is a whole head."""
    import bpy

    seen = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = seen.to_mesh()
    try:
        p = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", p)
        m = np.array(seen.matrix_world)
        way = -1 if np.linalg.det(m[:3, :3]) < 0 else 1  # a mirrored object has its faces the other way round
        return p.reshape(-1, 3).astype(float) @ m[:3, :3].T + m[:3, 3], [
            tuple(q.vertices)[::way] for q in mesh.polygons
        ]
    finally:
        seen.to_mesh_clear()


class Frame:
    """From a mesh's own space to head units and back."""

    def __init__(self, low, high):
        self.scale = HEAD / max(float(high[2] - low[2]), 1e-9)
        self.middle = (np.asarray(low, float) + high) / 2

    def into(self, obj, points):
        m = np.array(obj.matrix_world)
        return (points @ m[:3, :3].T + m[:3, 3] - self.middle) * self.scale + MIDDLE

    def out(self, obj, points):
        m = np.array(obj.matrix_world)
        return (self.place(points) - m[:3, 3]) @ np.linalg.inv(m[:3, :3]).T

    def place(self, points):
        return (np.asarray(points, float) - MIDDLE) / self.scale + self.middle
