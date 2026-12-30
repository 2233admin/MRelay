# SPDX-License-Identifier: GPL-3.0-only
"""The subdivided hair as a table of weights, read off Blender's own modifier once per net.

Subdivision is linear: every fine point is a fixed mix of cage points. Cage points that never meet in one mix may be
probed together, so a few evaluations give the whole table, and it is exact, creases included.
"""

from __future__ import annotations

import bpy
import numpy as np

_known: dict = {}


def _object(x, levels):
    mesh = bpy.data.meshes.new("groom_probe")
    mesh.from_pydata([tuple(map(float, p)) for p in x[0]], [], [tuple(map(int, f)) for f in x[1]])
    sharp = mesh.attributes.new("crease_edge", "FLOAT", "EDGE")
    at = {tuple(sorted(e.vertices)): e.index for e in mesh.edges}
    for pair, value in x[3].items():
        if (e := at.get(tuple(sorted(pair)))) is not None:  # or it is an edge without a face
            sharp.data[e].value = value
    corner = mesh.attributes.new("crease_vert", "FLOAT", "POINT")
    for v in x[4]:
        corner.data[v].value = 1
    obj = bpy.data.objects.new("groom_probe", mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.modifiers.new("s", "SUBSURF").levels = levels
    return obj


def _fine(obj, points=None):
    if points is not None:
        obj.data.vertices.foreach_set("co", np.asarray(points, np.float32).ravel())
        obj.data.update()
    bpy.context.view_layer.update()
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    out = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", out)
    return out.reshape(-1, 3).astype(float), mesh


def stencil(x, levels=1):
    """(row, column, weight, fine faces): fine points = sum of weight * cage points. Fine faces are quads, those of cage
    face 0 first, as many as it has corners (four times that for every further level), then those of face 1, and so on."""
    key = (levels, len(x[0]), tuple(map(tuple, x[1])), tuple(sorted(x[3].items())), tuple(x[4]))
    if key in _known:
        return _known[key]
    used = np.unique(np.array([v for f in x[1] for v in f], int))
    if len(used) < len(x[0]):  # points without a face hang on nothing: the table is that of the others
        new = {v: i for i, v in enumerate(used.tolist())}
        sharp = {(new[a], new[b]): s for (a, b), s in x[3].items() if a in new and b in new}
        less = np.asarray(x[0])[used], [[new[v] for v in f] for f in x[1]], None, sharp
        rows, cols, weights, quads = stencil((*less, [new[v] for v in x[4] if v in new]), levels)
        _known[key] = rows, used[cols], weights, quads
        return _known[key]
    n = len(x[0])
    around = [set() for _ in range(n)]
    for f in x[1]:
        for v in f:
            around[v].update(f)
    # A fine point hangs on the faces round one cage face. Two cage points in one such patch need different probes.
    rival = [set() for _ in range(n)]
    for f in x[1]:
        patch = set().union(*(around[v] for v in f))
        for v in patch:
            rival[v] |= patch
    colour = np.full(n, -1)
    for v in sorted(range(n), key=lambda v: -len(rival[v])):
        used = {colour[r] for r in rival[v]}
        colour[v] = next(c for c in range(n) if c not in used)
    render = bpy.context.scene.render
    if simple := render.use_simplify:  # it would hold the modifier down; to set it at all updates the scene
        render.use_simplify = False
    obj = _object(x, levels)
    try:
        _, mesh = _fine(obj)
        quads = np.empty(len(mesh.loops), np.int32)
        mesh.loops.foreach_get("vertex_index", quads)
        quads = quads.reshape(-1, 4)
        # the patch every fine point lies in: cage face -> its points by colour
        count = int(colour.max()) + 1
        owner = np.repeat(np.arange(len(x[1])), [len(f) * 4 ** (levels - 1) for f in x[1]])
        face_of = np.empty(len(mesh.vertices), int)
        face_of[quads.ravel()] = np.repeat(owner, 4)
        who = np.full((len(x[1]), count), -1)
        for i, f in enumerate(x[1]):
            for v in set().union(*(around[v] for v in f)):
                who[i, colour[v]] = v
        rows, cols, weights = [], [], []
        for c in range(0, count, 3):
            probe = np.stack([colour == c + a for a in range(3)], 1).astype(float)
            fine, _ = _fine(obj, probe)
            for a in range(min(3, count - c)):
                r = np.nonzero(np.abs(fine[:, a]) > 1e-6)[0]
                rows.append(r)
                cols.append(who[face_of[r], c + a])
                weights.append(fine[r, a])
    finally:
        if simple:
            render.use_simplify = True
        mesh = obj.data
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
    out = np.concatenate(rows), np.concatenate(cols), np.concatenate(weights), quads
    if (out[1] < 0).any():
        raise ValueError("细分权重没有读全，网格里可能有孤立或重叠的面")
    if len(_known) > 24:
        _known.clear()
    _known[key] = out
    return out
