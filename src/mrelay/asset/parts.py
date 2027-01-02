# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Parts of a step: where each one is on the mesh, what it measures, and a close-up of it. Works without a GPU."""

from __future__ import annotations

import hashlib

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from ..character import garment, shape, standard, trace
from ..character import ops as character
from . import logic

PANE = 340  # pixels along the longer side of one view
# across, its sign, up, depth, looking along it
VIEWS = {
    "front": (0, 1, 2, 1, 1),
    "left": (1, -1, 2, 0, -1),
    "back": (0, -1, 2, 1, -1),
    "top": (0, 1, 1, 2, -1),
}


def regions(step, objects):
    """Part id to (object, its point numbers)."""
    if step.id not in logic.REGIONS:
        found = {}
        for obj in objects:
            if obj.type == "MESH":
                found.setdefault(logic.plain(obj.name), []).append((obj, None))
        return found
    rest = dict(zip(("Doll.Body", "Doll.Head"), character._rest(), strict=True))
    tall = max(r[:, 2].max() for r in rest.values())
    by_name = {o.name: o for o in objects}
    if missing := [n for n in rest if n not in by_name]:
        raise ValueError(f"没有 {'、'.join(missing)}")
    now = max(_world(by_name[n])[:, 2].max() for n in rest)
    found = {}
    for name, home in rest.items():
        points = _world(by_name[name])
        same = np.arange(len(home))
        if len(points) != len(home):  # edge flow was edited: take the part of the nearest shipped point
            tree = _near(home)
            same = np.array([tree.find(p * tall / now)[1] for p in points])
        kind = np.full(len(home), -1)
        across = np.abs(home) * [1, 0, 0] + home * [0, 1, 1]
        mine = [(k, p) for k, p in enumerate(logic.REGIONS[step.id]) if p["object"] == name]
        for k, part in reversed(mine):
            if part["box"] == "EAR":
                kind[shape.EAR] = k
            else:
                lo, hi = np.array(part["box"], float).T
                kind[((across >= lo) & (across <= hi)).all(1)] = k
        for k, part in mine:
            found[part["id"]] = [(by_name[name], np.flatnonzero(kind[same] == k))]
    return {k: found[k] for k in logic.BREAKDOWN["order"]}  # large before small


def _near(points):
    tree = KDTree(len(points))
    for i, p in enumerate(points):
        tree.insert(p, i)
    tree.balance()
    return tree


def _world(obj):
    points = character._coords(obj.data.vertices)
    matrix = np.array(obj.matrix_world)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def _faces(mesh, index):
    if index is None:
        return list(mesh.polygons)
    inside = np.zeros(len(mesh.vertices), bool)
    inside[index] = True
    return [f for f in mesh.polygons if inside[list(f.vertices)].all()]


def prints(region):
    """What tells whether a part changed: exact points, edge flow, and its box for small moves."""
    exact, flow = hashlib.sha256(), hashlib.sha256()
    corners = []
    for obj, index in region:
        points = _world(obj)
        for f in _faces(obj.data, index):
            flow.update(np.array(f.vertices, np.int32).tobytes() + b"|")
        points = points if index is None else points[index]
        if not len(points):
            raise ValueError(f"{obj.name} 上找不到这个部位")
        exact.update(np.round(points, 5).tobytes())
        corners += [points.min(0), points.max(0)]
    corners = np.array(corners)
    box = [*corners.min(0), *corners.max(0)]
    return {
        "exact": hashlib.sha256((exact.hexdigest() + flow.hexdigest()).encode()).hexdigest()[:16],
        "flow": flow.hexdigest()[:16],
        "box": [round(float(x), 4) for x in box],
    }


def measure(part, pass_id, region, objects):
    """(numbers, what is wrong). Edge flow is only judged from the pass that settles it."""
    wrong, numbers = [], {}
    count = quads = poles = 0
    for obj, index in region:
        work = bmesh.new()
        try:
            work.from_mesh(obj.data)
            work.verts.ensure_lookup_table()
            verts = work.verts if index is None else [work.verts[i] for i in index]
            faces = {f for v in verts for f in v.link_faces}
            count += len(faces)
            quads += sum(len(f.verts) == 4 for f in faces)
            poles += sum(len(v.link_edges) > 5 for v in verts)
            if any(len(e.link_faces) > 2 for v in verts for e in v.link_edges):
                wrong.append("有一条边连着三个面")
            if part.get("object") == "Doll.Body":
                all_points = _world(obj)
                mine = all_points[index]
                tree = _near(all_points)
                off = max(tree.find((-p[0], p[1], p[2]))[2] for p in mine)
                size = np.ptp(all_points[:, 2])
                numbers["左右差"] = round(float(off / size), 4)
                if off > 0.003 * size:
                    wrong.append(f"左右不对称，差身高的 {off / size:.1%}")
        finally:
            work.free()
    numbers |= {"面": count, "四边面": round(quads / max(count, 1), 3), "六边以上的点": poles}
    if logic.PASSES.index(pass_id) >= logic.PASSES.index("flow"):
        if quads < count:
            wrong.append(f"{count - quads} 个面不是四边面")
        if poles:
            wrong.append(f"{poles} 个点连着六条以上的边")
        if place := part.get("place"):
            body = next(o for o in objects if o.name == "Doll.Body")
            points = _world(body)
            size = np.ptp(character._rest()[0][:, 2]) / np.ptp(points[:, 2])
            bones = {n: (head, tail) for n, _, head, tail in garment.skeleton(1.0)}
            rows, _ = standard.check(
                points * size, [tuple(f.vertices) for f in body.data.polygons], bones, "film"
            )
            row = next(r for r in rows if r["place"] == place)
            numbers["film 档"] = row
            if not row["ok"]:
                wrong.append(f"{place}的布线不够 film 档，要 {row['need']}")
    return numbers, wrong


def _polygons(objects, wire):
    """Points and polygons in world space: the control cage, or the smooth surface."""
    points, polygons, start = [], [], 0
    graph = bpy.context.evaluated_depsgraph_get()
    for obj in objects:
        mesh = character._cage(obj) if wire else obj.evaluated_get(graph).to_mesh()
        co = character._coords(mesh.vertices)
        matrix = np.array(obj.matrix_world)
        points.append(co @ matrix[:3, :3].T + matrix[:3, 3])
        polygons += [tuple(start + i for i in f.vertices) for f in mesh.polygons]
        start += len(co)
        if wire:
            bpy.data.meshes.remove(mesh)
        else:
            obj.evaluated_get(graph).to_mesh_clear()
    return np.concatenate(points), polygons


def closeup(part, region, around, wire):
    """The part from three sides. What lies outside its box is cut off, so nothing hides it."""
    boxes = np.array([prints([r])["box"] for r in region])
    low, high = boxes[:, :3].min(0), boxes[:, 3:].max(0)
    if part.get("one_side"):
        low[0] = min(np.abs(_world(o)[i][:, 0]).min() for o, i in region)
    elif part.get("object"):
        low[0] = -high[0]
    pad = 0.12 * float((high - low).max())
    low, high = low - pad, high + pad
    points, polygons = _polygons(around, wire)
    inside = ((points >= low) & (points <= high)).all(1)
    polygons = [f for f in polygons if any(inside[i] for i in f)]
    tree = BVHTree.FromPolygons([tuple(p) for p in points], polygons)
    unit = float((high - low).max()) / PANE
    panes = []
    for across, sign, up, depth, looking in (VIEWS[n] for n in part.get("views", ("front", "left", "back"))):
        rows, columns = int((high - low)[up] / unit), int((high - low)[across] / unit)
        ids, deep = np.full((rows, columns), -1), np.full((rows, columns), 1e3)
        normal = np.zeros((rows, columns, 3))
        way, at = Vector((0, 0, 0)), Vector((0, 0, 0))
        way[depth] = looking
        at[depth] = (low if looking > 0 else high)[depth] - looking * pad
        middle = (low + high)[across] / 2
        for y in range(rows):
            at[up] = high[up] - (y + 0.5) * unit
            for x in range(columns):
                at[across] = middle + (x + 0.5 - columns / 2) * unit * sign
                _, n, face, far = tree.ray_cast(at, way)
                if face is not None:
                    ids[y, x], deep[y, x] = face, far / unit
                    n = n if n[depth] * looking < 0 else -n
                    normal[y, x] = n[across] * sign, n[depth] * looking, n[up]  # as seen from the front
        if wire:
            pane = np.where(np.repeat(ids[..., None], 3, axis=2) < 0, 1.0, 0.82)
            line = np.zeros(ids.shape, bool)
            line[:, 1:] |= ids[:, 1:] != ids[:, :-1]
            line[1:] |= ids[1:] != ids[:-1]
            pane[line] = 0.12
        else:
            pane = trace.model_lines(np.where(ids < 0, -1, 0), deep, normal)[1]
        tall = PANE - rows
        panes.append(np.pad(pane, ((tall // 2, tall - tall // 2), (6, 6), (0, 0)), constant_values=1))
    return np.concatenate(panes, axis=1)
