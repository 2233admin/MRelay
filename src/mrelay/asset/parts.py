# SPDX-License-Identifier: GPL-3.0-only
"""Parts of a step: where each one is on the mesh, what it measures, and a close-up of it. Works without a GPU."""

from __future__ import annotations

import hashlib

import bmesh
import bpy
import numpy as np
from mathutils.kdtree import KDTree

from ..character import garment, shape, standard
from ..character import ops as character
from . import anatomy, logic, picture

CAMERA = logic.BREAKDOWN["camera"]
VIEWS = CAMERA["views"]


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


def human(objects):
    """The body as asset.anatomy reads it, or nothing when its edge flow is not the shipped one."""
    body = next((o for o in objects if o.name == "Doll.Body"), None)
    home = character._rest()[0]
    if body is None or len(body.data.vertices) != len(home):
        return None
    cage = _world(body)
    size = np.ptp(home[:, 2]) / np.ptp(cage[:, 2])
    points, polygons = _polygons([body], False)
    pairs = np.array([e.vertices[:] for e in body.data.edges])
    return anatomy.Body(points * size, polygons, cage * size, home, pairs, garment.skeleton(1.0))


def on_sheet(sheet, objects):
    """The traced sheet with the scale at which this figure stands on it: crown on crown, soles on the ground."""
    marks = sheet.get("marks", {})
    if not {"crown", "ground"} <= set(marks):
        return None
    points = np.concatenate([_world(o) for o in objects if o.name in ("Doll.Body", "Doll.Head")])
    low, high = points[:, 2].min(), points[:, 2].max()
    unit = float((high - low) / (marks["ground"][1] - marks["crown"][1]))
    return {**sheet, "unit": unit, "ground": marks["ground"][1] + low / unit}


def against(step, ident, sheet, objects):
    """Rows of traced line, how far the model is from it, and how far it may be. sheet: from on_sheet."""
    rule = logic.BREAKDOWN["match"].get(step.id, {}).get(ident)
    if not rule or not sheet:
        return []
    names = {n for line in rule["lines"] for n in (line, f"{line}.L", f"{line}.R")}
    lines = {k: x for k, x in sheet["lines"].items() if k in names and x["view"] == "front"}
    if not lines:
        return []
    most = rule["limit"] * (sheet["marks"]["cheek.L"][0] - sheet["marks"]["cheek.R"][0])
    face = [o for o in objects if o.type == "MESH" and o.name.startswith("Doll.") and o.name != "Doll.Body"]
    found, _ = character.line_gaps(face, sheet, "front", lines)
    return [
        {"line": k, "pixels": r["mean"], "most": round(most, 1), "ok": r["mean"] <= most}
        for k, r in found.items()
    ]


def measure(part, pass_id, region, objects, body=None):
    """(numbers, what is wrong). Anatomy is judged from the build pass on, edge flow from the pass that settles it."""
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
    if body and logic.PASSES.index(pass_id) >= logic.PASSES.index("build"):
        rows = anatomy.check(body, part["id"])
        if rows:
            numbers["人体"] = rows
        for row in rows:
            if not row["ok"]:
                have = row.get("problem") or row["value"]
                wrong.append(
                    f"{row['what']}：{have}，人体是 {row['range'][0]}–{row['range'][1]}。{row['fix']}"
                )
    numbers |= {"面": count, "四边面": round(quads / max(count, 1), 3), "六边以上的点": poles}
    if logic.PASSES.index(pass_id) >= logic.PASSES.index("flow"):
        if quads < count:
            wrong.append(f"{count - quads} 个面不是四边面")
        if poles > part.get("poles", 0):
            wrong.append(f"{poles} 个点连着六条以上的边，这里最多 {part.get('poles', 0)} 个")
        if place := part.get("place"):
            level = part.get("level", "film")
            skin = next(o for o in objects if o.name == "Doll.Body")
            points = _world(skin)
            size = np.ptp(character._rest()[0][:, 2]) / np.ptp(points[:, 2])
            bones = {n: (head, tail) for n, _, head, tail in garment.skeleton(1.0)}
            if body:  # the joints are where this figure has them
                bones |= {n: tuple(map(tuple, ends)) for n, ends in body.bones.items()}
            rows, _ = standard.check(
                points * size, [tuple(f.vertices) for f in skin.data.polygons], bones, level
            )
            row = next(r for r in rows if r["place"] == place)
            numbers[f"{level} 档"] = row
            if not row["ok"]:
                wrong.append(f"{place}的布线不够 {level} 档，要 {row['need']}")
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


def frame(part, region):
    """The box a part is shown in."""
    boxes = np.array([prints([r])["box"] for r in region])
    low, high = boxes[:, :3].min(0), boxes[:, 3:].max(0)
    if part.get("one_side"):
        low[0] = min(np.abs(_world(o)[i][:, 0]).min() for o, i in region)
    elif part.get("object"):
        low[0] = -high[0]
    pad = CAMERA["pad"] * float((high - low).max())
    return low - pad, high + pad


def closeup(part, region, around, wire, sheet=None, paper=None):
    """The part from its sides; what lies outside its box is cut off, so nothing hides it. With a traced sheet and its
    picture, the same place of the picture comes first. Arms are held differently there, so they have no such place."""
    low, high = frame(part, region)
    points, polygons = _polygons(around, wire)
    inside = ((points >= low) & (points <= high)).all(1)
    polygons = [f for f in polygons if any(inside[i] for i in f)]
    pane = CAMERA["pane"]
    unit = float((high - low).max()) / pane
    looks = part.get("views", ("front", "left", "back"))
    panes = [picture.view(points, polygons, VIEWS[n], low, high, unit, wire) for n in looks]
    if (
        sheet
        and paper is not None
        and not part.get("posed")
        and "front" in looks
        and "front" in sheet["views"]
    ):
        box = place(low, high, sheet)
        panes.insert(0, picture.scaled(picture.crop(paper, box), panes[looks.index("front")].shape[0]))
    return np.concatenate(
        [np.pad(picture.fit(p, pane), ((0, 0), (6, 6), (0, 0)), constant_values=1) for p in panes], axis=1
    )


def place(low, high, sheet):
    """Where a box of the scene lies on the picture, seen from the front: left, top, right, bottom."""
    middle, unit, ground = sheet["views"]["front"], sheet["unit"], sheet["ground"]
    return [
        round(middle + low[0] / unit), round(ground - high[2] / unit),
        round(middle + high[0] / unit), round(ground - low[2] / unit),
    ]  # fmt: skip


INK, GREY, RED, GREEN = (0.07, 0.07, 0.07), (0.45, 0.45, 0.45), (0.78, 0.12, 0.1), (0.1, 0.5, 0.2)


def board(cells, columns=3):
    """Every part on one sheet. cells: (title, state, problems, clay picture, wire picture)."""
    head, gap, room = 34, 10, 22
    wide = max(max(c.shape[1], w.shape[1]) for *_, c, w in cells) + 2 * gap
    tall = head + room * 2 + max(c.shape[0] + w.shape[0] for *_, c, w in cells) + 2 * gap
    rows = -(-len(cells) // columns)
    sheet, items = np.ones((rows * tall, columns * wide, 3)), []
    for k, (title, state, problems, clay, wire) in enumerate(cells):
        x, y = k % columns * wide, k // columns * tall
        sheet[y : y + 2, x : x + wide] = 0.75
        items.append((x + gap, y + 26, 22, INK, title))
        items.append((x + gap + 24 * len(title) + 16, y + 26, 17, RED if problems else GREEN, state))
        for n, text in enumerate(problems[:2]):
            most = (wide - 2 * gap) // 15
            items.append(
                (
                    x + gap,
                    y + head + 15 + n * room,
                    15,
                    RED,
                    text if len(text) <= most else text[: most - 1] + "…",
                )
            )
        at = y + head + room * 2
        for p in (clay, wire):
            sheet[at : at + p.shape[0], x + gap : x + gap + p.shape[1]] = p
            at += p.shape[0] + gap
    return picture.write(sheet, items)
