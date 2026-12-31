# SPDX-License-Identifier: GPL-3.0-only
"""`geometry.wiring`: is the net of these meshes fit for use, not only for a picture."""

from __future__ import annotations

import itertools
import json

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ..core.ops import REGISTRY, Operation, Param, Result
from . import wiring

LOOKS = 200  # points of a piece that are tried; more changes the share by less than it matters
WAYS = [Vector(v).normalized() for v in ((0.31, 0.77, 0.55), (-0.62, 0.21, 0.75), (0.1, -0.83, -0.54))]


def _wires(ob):
    mesh, n = ob.data, len(ob.data.vertices)
    points = np.empty(n * 3, np.float32)
    mesh.vertices.foreach_get("co", points)
    corners = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    start = np.empty(len(mesh.polygons), np.int32)
    total = start.copy()
    mesh.polygons.foreach_get("loop_start", start)
    mesh.polygons.foreach_get("loop_total", total)
    turn = np.array(ob.matrix_world)
    return wiring.Wires(points.reshape(-1, 3) @ turn[:3, :3].T + turn[:3, 3], corners, start, total)


def _pieces(wires):
    """Every connected piece on its own: points and faces."""
    root = wiring.islands(len(wires.points), wires.edges)
    first = np.r_[0, np.cumsum(wires.total)[:-1]].astype(int)
    owner = root[wires.corners[first]]
    for r in np.unique(owner):
        faces = np.flatnonzero(owner == r)
        if len(faces) < 6:
            continue
        rows = [wires.corners[first[f] : first[f] + wires.total[f]] for f in faces]
        used, new = np.unique(np.concatenate(rows), return_inverse=True)
        cut = np.split(new, np.cumsum([len(q) for q in rows])[:-1])
        yield wires.points[used], [q.tolist() for q in cut]


def _inside(tree, point, small):
    votes = 0
    for way in WAYS:
        at, hits = Vector(point), 0
        while hits < 64:
            hit = tree.ray_cast(at, way)[0]
            if hit is None:
                break
            hits, at = hits + 1, hit + way * small
        votes += hits % 2
    return votes >= 2


def _joins(pieces):
    """The share of the faces that lie inside another piece, and how many pairs run through each other."""
    if len(pieces) < 2:
        return 0.0, 0
    trees = [BVHTree.FromPolygons(p.tolist(), f) for p, f in pieces]
    low, high = np.array([p.min(0) for p, _ in pieces]), np.array([p.max(0) for p, _ in pieces])
    small, dice = float((high.max(0) - low.min(0)).max()) * 1e-6, np.random.default_rng(0)
    hidden, crossings = 0.0, 0
    for i, (points, faces) in enumerate(pieces):
        near = np.flatnonzero((low < high[i]).all(1) & (low[i] < high).all(1))
        near = near[near != i]
        some = points[dice.permutation(len(points))[:LOOKS]]
        deep = 0
        for p in some:
            may = near[((low[near] <= p) & (p <= high[near])).all(1)]
            deep += any(_inside(trees[j], p, small) for j in may)
        hidden += deep / len(some) * len(faces)
        crossings += sum(bool(trees[i].overlap(trees[j])) for j in near if j > i)
    return hidden / sum(len(f) for _, f in pieces), crossings


def _wiring(context, values):
    said = values["objects"].strip()  # a list is for names with a comma in them
    names = json.loads(said) if said.startswith("[") else [n.strip() for n in said.split(",") if n.strip()]
    if names:
        gone = [n for n in names if n not in bpy.data.objects]
        if gone:
            raise ValueError(f"场景里没有：{'、'.join(gone)}")
        chosen = [bpy.data.objects[n] for n in names]
    else:
        chosen = list(context.selected_objects)
    chosen = [o for o in chosen if o.type == "MESH" and len(o.data.polygons)]
    if not chosen:
        raise ValueError("先选中网格，或者在 objects 里写名字")
    places = json.loads(values["at"]) if values["at"] else {}
    if places and values["across"] <= 0:
        if len(places) < 2:
            raise ValueError("只给一个位置时，要用 across 写明环线最宽多少")
        spots = [np.asarray(p, float) for p in places.values()]
        values["across"] = 1.5 * min(np.linalg.norm(a - b) for a, b in itertools.combinations(spots, 2))
    parts, pieces, rings = {}, [], []
    for ob in chosen:
        wires = _wires(ob)
        parts[ob.name] = wiring.measure(wires)
        pieces += _pieces(wires)
        if places:
            rings += wires.rings()
    faces = sum(p["faces"] for p in parts.values())
    told = {k: sum(p[k] for p in parts.values()) for k in ("faces", "pieces", "torn", "open", "flipped")}
    told |= {
        k: round(sum(p[k] * p["faces"] for p in parts.values()) / faces, 4)
        for k in ("quads", "flat", "poles")
    }
    told["fan"] = max(p["fan"] for p in parts.values())
    buried, told["crossings"] = _joins(pieces)
    told["buried"] = round(buried, 4)
    if places:
        told["rings"] = {n: wiring.around(rings, p, values["across"]) for n, p in places.items()}
    told["faults"] = wiring.faults(told, values["most"])
    worst = sorted(parts, key=lambda n: -parts[n]["faces"])[:12]
    told["parts"] = {n: parts[n] for n in worst}
    text = f"{faces} 面，{told['pieces']} 块，"
    text += "布线没查出毛病" if not told["faults"] else "要改：" + "；".join(told["faults"])
    return Result(True, text, told)


REGISTRY.add(
    Operation(
        id="geometry.wiring",
        label="查布线",
        description="Is the wiring of these meshes fit for use, not only for a picture? Reports faces, pieces, edges that "
        "shape nothing (`flat`), points where too many lines meet (`fan`), hair or parts stuck through each other "
        "(`buried`, `crossings`), closed edge loops around the eyes and the mouth (`rings`), and `faults` with what to do. "
        "Run it on the low mesh before adding density and again on the finished one. Reads only.",
        params=(
            Param(
                "objects",
                "str",
                "网格的名字，逗号分开；名字里有逗号就写成 JSON 列表；空着就查选中的",
                default="",
            ),
            Param("most", "int", "定好的面数上限；0 是没定", default=0, min=0, max=100_000_000),
            Param(
                "at",
                "str",
                'JSON：要有环线的位置，世界坐标，例如 {"左眼": [x, y, z], "嘴": [x, y, z]}',
                default="",
            ),
            Param("across", "float", "环线最宽多少；0 是按各位置的间距算", default=0.0, min=0.0),
        ),
        run=_wiring,
        effect="readonly",
    )
)
