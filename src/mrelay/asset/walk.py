# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""A whole figure, step by step: cover all of it at once, then replace the covers, looking at all of it each time."""

from __future__ import annotations

import hashlib
import json

import bpy
import numpy as np

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result
from ..vision import photo, pixels, raster, sheaf, stack
from . import checks, cover, given, steps, tries
from .ops import _folder

PART, COVER = "mrelay_part", "mrelay_cover"
ASSET = "mrelay_asset"  # on a scene: whose parts are in it
VIEWS = (("front", 0), ("left", -90), ("back", 180), ("front45", -40))
PANE = 880, 720  # pixels of one view, high and wide
FILL = 0.92  # of the height of a pane is the figure
NEEDS = "object", "mirror_object", "target"  # other objects a modifier may point to
BEND = 0.5  # cosine of the angle from which a fold reads as a line
STEP = 0.008  # of the height of the figure: a step in depth that reads as a line
NEAR = 720  # pixels of one view of the close picture, square
CLOSE = {"front": "face", "left": "faceleft"}  # the larger drawings of the head; its height is their unit
LIGHT = np.array([-0.35, -0.75, 0.55]) / np.linalg.norm([-0.35, -0.75, 0.55])


replaying = False  # while the steps of a history are run again


def _pack(path):
    folder = prefs.project_file(path)
    folder = folder if folder.is_dir() else folder.parent
    try:
        told = json.loads((folder / "manifest.json").read_text("utf-8"))
        assert told["views"]["front"]["parts"] and told["cards"]
    except (OSError, KeyError, AssertionError, json.JSONDecodeError):
        raise ValueError("pack 要是 vision.pack 打好的素材包文件夹，里面有正面") from None
    return folder, told


def _wanted(told):
    """The parts that stand on their own on the figure; the small things of the face go with the head."""
    return [
        n
        for n in told["cards"]
        if any(n in told["views"].get(v, {"parts": ()})["parts"] for v in ("front", "left", "back", "right"))
    ]


def _tagged():
    """({part: its objects}, the parts that are still covers)."""
    have = {}
    for obj in bpy.context.scene.objects:
        if PART in obj and obj.type in {"MESH", "CURVE"}:
            have.setdefault(obj[PART], []).append(obj)
    return have, [p for p, objs in have.items() if all(COVER in o for o in objs)]


def _paint(name, colour):
    material = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    rgb = np.array([int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)])
    line = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    material.diffuse_color = (*line, 1)
    for node in material.node_tree.nodes if material.node_tree else ():
        if "Base Color" in node.inputs:
            node.inputs["Base Color"].default_value = (*line, 1)
    return material


def _drop(obj):
    data = obj.data
    bpy.data.objects.remove(obj)
    if data is not None and not data.users:
        bpy.data.batch_remove([data])


def _with_needs(objects):
    """These objects and all they hang on or are shaped by."""
    out, todo = list(objects), list(objects)
    while todo:
        obj = todo.pop()
        for other in (obj.parent, *(getattr(m, q, None) for m in obj.modifiers for q in NEEDS)):
            if other is not None and other not in out:
                out.append(other)
                todo.append(other)
    return out


def _started(ctx, v, home, have, covers):
    """Keeps a figure that somebody liked from being started over by mistake: (the parts that are there, those that
    are covers, how many moments there were if this is a new start)."""
    from . import moments, moments_ops  # it draws with this module

    path = home / "walk.json"
    if not path.is_file():
        return have, covers, None
    state = json.loads(path.read_text("utf-8"))
    if replaying:  # the history itself is being done again: nothing is lost, and nobody has to be asked
        for obj in [o for q in have.values() for o in q] if v["anew"] else ():
            _drop(obj)
        return ({}, [], None) if v["anew"] else (have, covers, None)
    if not v["anew"]:
        good = moments.good(moments.read(home), tries.read(home), state.get("anew", 0))
        if good and len(covers) == len(have):
            raise ValueError(
                f"{v['name']} 第 {good} 步有人说过好，从那里接着做：asset.back name={v['name']} number={good}，"
                "会把它放进这个场景。人要求从零做才带 anew=true，以前的步都留着"
            )
        return have, covers, None
    if have:
        ctx.view_layer.update()
        moments_ops.keep(home, state, "从零开始之前自动存的")
    for obj in [o for q in have.values() for o in q]:
        _drop(obj)
    return {}, [], len(moments.read(home))


def _cover(ctx, v):
    folder, told = _pack(v["pack"])
    state = _folder(v["name"])
    views = {}
    for side in ("front", "left", "right", "back"):
        if "exr" in told["views"].get(side, {}):
            views[side] = sheaf.Sheaf((folder / side / f"{side}.exr").read_bytes())
    have, covers = _tagged()
    have, covers, anew = _started(ctx, v, state, have, covers)
    collection = bpy.data.collections.get("Cover") or bpy.data.collections.new("Cover")
    if collection.name not in ctx.scene.collection.children:
        ctx.scene.collection.children.link(collection)
    made, lacks = [], []
    for part in _wanted(told):
        if part in have and part not in covers:
            continue  # the real thing is there
        across = next((views[q] for q in ("front", "back") if q in views and part in views[q].order), None)
        sides = ("right", "left") if part.endswith("_R") else ("left", "right")
        along = next((views[q] for q in sides if q in views and part in views[q].order), None)
        if across is None or along is None:
            lacks.append(part)
            continue
        masks = []
        for seen in (across, along):
            c = seen.channels
            there = c[f"{part}.A"] > 0.5
            if steps.step_of(part) == "hair" and f"{part}.lock" in c:
                there = cover.plain(there)
            row = c["P.X"] if "P.X" in c else c["P.Y"]
            masks.append((there, row[0].astype(float), c["P.Z"][:, 0].astype(float)))
        corners, quads = cover.body(*masks)
        for obj in have.get(part, ()):
            _drop(obj)
        mesh = bpy.data.meshes.new(f"Cover.{part}")
        mesh.from_pydata((corners * v["height"]).tolist(), [], quads.tolist())
        mesh.shade_smooth()
        mesh.materials.append(_paint(f"Cover.{part}", told["cards"][part]["colours"]["paints"][0]["base"]))
        obj = bpy.data.objects.new(f"Cover.{part}", mesh)
        obj[PART], obj[COVER] = part, True
        collection.objects.link(obj)
        made.append(part)
    state.mkdir(parents=True, exist_ok=True)
    sheet = steps.new() | {"pack": str(folder), "height": v["height"], "lacks": lacks, "kind": v["kind"]}
    path = state / "walk.json"
    if path.is_file():
        sheet = json.loads(path.read_text("utf-8")) | {
            q: sheet[q] for q in ("pack", "height", "lacks", "kind")
        }
    if anew is not None:
        sheet |= steps.new() | {"anew": anew}
        for key in ("only", "drawn"):
            sheet.pop(key, None)
    ctx.scene[ASSET] = v["name"]
    path.write_text(json.dumps(sheet, ensure_ascii=False, indent=1), "utf-8")
    said = f"罩出 {len(made)} 件。用 asset.walk 看整个人，再一步步换成真做的"
    if lacks:
        said += f"；{'、'.join(lacks)}只有一个方向的图，罩不出来，照图手搭"
    return Result(True, said, {"made": made, "lacks": lacks})


def _own_edges(obj, mesh):
    """Which edges of the smoothed mesh run along an edge that was modelled; all of them if that cannot be told.
    Blender puts those first: every modelled edge in 2**levels pieces, then the ones inside the faces."""
    every = np.ones(len(mesh.edges), bool)
    at_work = [m for m in obj.modifiers if m.show_viewport]
    if not at_work or at_work[-1].type != "SUBSURF" or at_work[-1].levels < 1:
        return every
    pieces = 2 ** at_work[-1].levels
    sides = len(mesh.polygons) / (pieces / 2) ** 2 * pieces  # of the small faces, those along modelled edges
    first = len(mesh.edges) - (4 * len(mesh.polygons) - sides) / 2
    if 4 * len(mesh.polygons) != len(mesh.loops) or first <= 0 or first % pieces:
        return every
    every[int(first) :] = False
    return every


def _gathered(objects):
    """What the objects look like as triangles: (corners, plain colour, number of the object, which of the three
    edges are edges of a face)."""
    graph = bpy.context.evaluated_depsgraph_get()
    shapes, paints, things, edges = [], [], [], []
    for number, obj in enumerate(objects):
        own = obj.evaluated_get(graph)
        mesh = own.to_mesh()
        if mesh is None:
            continue
        mesh.calc_loop_triangles()
        n = len(mesh.loop_triangles)
        spots, index, kind = np.empty(len(mesh.vertices) * 3), np.empty(n * 3, int), np.empty(n, int)
        loops, start = np.empty(n * 3, int), np.empty(len(mesh.polygons), int)
        mesh.vertices.foreach_get("co", spots)
        mesh.loop_triangles.foreach_get("vertices", index)
        mesh.loop_triangles.foreach_get("loops", loops)
        mesh.loop_triangles.foreach_get("material_index", kind)
        mesh.polygons.foreach_get("loop_start", start)
        turn = np.array(own.matrix_world)
        world = spots.reshape(-1, 3) @ turn[:3, :3].T + turn[:3, 3]
        shapes.append(world[index].reshape(-1, 3, 3))
        materials = [s.material for s in own.material_slots] or [None]
        kind = np.clip(kind, 0, len(materials) - 1)
        colour = np.array([_plain(m) for m in materials])[kind]
        for i, material in enumerate(materials):
            if (own_colour := _painted(mesh, material, index, loops)) is not None:
                colour[kind == i] = own_colour[kind == i]
        paints.append(colour)
        things.append(np.full(n, number))
        after = np.arange(len(mesh.loops)) + 1
        after[np.append(start[1:], len(mesh.loops)) - 1] = start
        a = loops.reshape(-1, 3)
        b = np.roll(a, -1, 1)
        line = np.empty(len(mesh.loops), int)
        mesh.loops.foreach_get("edge_index", line)
        modelled = _own_edges(obj, mesh)[line]
        edges.append(((after[a] == b) & modelled[a]) | ((after[b] == a) & modelled[b]))
        own.to_mesh_clear()
    return tuple(np.concatenate(q) for q in (shapes, paints, things, edges))


def _plain(material):
    """The colour of a material without light, as it is seen on a screen."""
    if material is None:
        return [0.8, 0.8, 0.8]
    colour = material.diffuse_color[:3]
    if material.node_tree:
        for node in material.node_tree.nodes:
            socket = node.inputs.get("Base Color")
            if socket and not socket.is_linked:
                colour = socket.default_value[:3]
    return _screen(np.array(colour))


def _painted(mesh, material, index, loops):
    """The colours painted on the vertices, one for each triangle, if the material uses them."""
    for node in material.node_tree.nodes if material and material.node_tree else ():
        name = {"VERTEX_COLOR": "layer_name", "ATTRIBUTE": "attribute_name"}.get(node.type)
        layer = mesh.color_attributes.get(getattr(node, name)) if name else None
        if layer is None:
            continue
        colours = np.empty(len(layer.data) * 4)
        layer.data.foreach_get("color", colours)
        if layer.domain == "CORNER":
            index = loops
        return _screen(colours.reshape(-1, 4)[index.reshape(-1, 3), :3].mean(1))
    return None


def _screen(q):
    return np.where(q <= 0.0031308, q * 12.92, 1.055 * np.maximum(q, 0) ** (1 / 2.4) - 0.055).clip(0, 1)


def _whole():
    """What a picture shows: (x, y, z of its middle, pixels to the height of the figure, pixels high, wide)."""
    return 0, 0, 0.5, PANE[0] * FILL, *PANE


def _close(cards, parts):
    """The same for a close look at some parts; None if none of them has a place on the figure."""
    boxes = []
    for card in (cards[p] for p in parts if p in cards):
        if card.get("unit") == "身高":
            boxes.append(
                [[card["at"].get(a, 0) + e * card["size"].get(a, 0) / 2 for a in "xyz"] for e in (-1, 1)]
            )
    if not boxes:
        return None
    boxes = np.array(boxes)
    low, high = boxes[:, 0].min(0), boxes[:, 1].max(0)
    return *((low + high) / 2), NEAR / (1.15 * (high - low).max()), NEAR, NEAR


def _aside(frame, angle):
    """How far right of the middle line of the figure the middle of the picture is, seen from this side."""
    a = np.radians(angle)
    return np.cos(a) * frame[0] - np.sin(a) * frame[1]


def _seen(figure, frame):
    """The figure from every side. {colour, clay, lines: where a viewer sees an edge, wires: the edges of the faces,
    top: which triangle is seen at each pixel}, each a list with one picture for a side."""
    shapes, paints, things, edges = figure
    _, _, level, k, high, wide = frame
    if not len(shapes):  # nothing of it is there yet: one face far outside the picture
        shapes, paints = np.array([[[9, 9, 9], [9, 9, 10], [10, 9, 9]]], float), np.ones((1, 3))
        things, edges = np.zeros(1, int), np.zeros((1, 3), bool)
    out = {q: [] for q in ("colour", "clay", "lines", "wires", "top")}
    y, x = np.mgrid[:high, :wide]
    for _, angle in VIEWS:
        a = np.radians(angle)
        turned = shapes @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
        normal = np.cross(turned[:, 1] - turned[:, 0], turned[:, 2] - turned[:, 0])
        normal /= np.linalg.norm(normal, axis=1)[:, None] + 1e-12
        across = (turned[..., 0] - _aside(frame, angle)) * k + wide / 2
        flat = np.stack([across, high / 2 + (level - turned[..., 2]) * k, turned[..., 1]], 2)
        top, deep = raster.frontmost(flat, high, wide)
        there = top >= 0
        light = np.clip(0.62 + 0.38 * normal @ LIGHT, 0.35, 1)[:, None]
        # the colours are to be compared with the drawing: less shade on them than on the clay
        for q, lit in (("colour", paints * (0.65 + 0.35 * light)), ("clay", 0.8 * light.repeat(3, 1))):
            out[q].append(np.where(there[..., None], lit[top], 0.96))
        thing = np.where(there, things[top], -1)
        deep = np.where(there, deep, 9.0)
        line = np.zeros_like(there)
        for axis in (0, 1):
            one, two = [slice(None, -1) if i == axis else slice(None) for i in (0, 1)], None
            two = [slice(1, None) if i == axis else slice(None) for i in (0, 1)]
            one, two = tuple(one), tuple(two)
            bent = (normal[top[one]] * normal[top[two]]).sum(-1) < BEND
            edge = (thing[one] != thing[two]) | (abs(deep[one] - deep[two]) > STEP) | (bent & there[one])
            line[one] |= edge
        out["lines"].append(line)
        p = flat[top][..., :2]
        q = np.roll(p, -1, 2) - p
        far = abs(q[..., 0] * (y[..., None] - p[..., 1]) - q[..., 1] * (x[..., None] - p[..., 0]))
        far = np.where(edges[top], far / (np.hypot(q[..., 0], q[..., 1]) + 1e-9), 9)
        out["wires"].append(there & (far.min(-1) < 0.6))
        out["top"].append(top)
    return out


def _flat(home, folder, told, side):
    """(number of the part at each pixel, strength of the drawn line, where the whole bare head is) of a view; 0 is
    paper, -1 is drawn but belongs to no part. Kept beside the walk: the file with everything takes seconds to read."""
    source, kept = folder / told["views"][side]["exr"], home / "drawn" / f"{side}.npz"
    mark = np.array([source.stat().st_mtime_ns, source.stat().st_size])
    if kept.is_file():
        with np.load(kept) as q:
            if (q["mark"] == mark).all():
                return q["ids"], q["line"], q["skin"]
    seen = sheaf.Sheaf(source.read_bytes()).channels
    ids = np.where((seen["id.part"] == 0) & (seen["A"] > 0.5), -1, seen["id.part"]).astype(np.int16)
    line = np.asarray(seen.get("line", np.zeros(ids.shape)), np.float32).clip(0, 1)
    bare = next((seen[f"{n}.A"] for n in ("head", "face") if f"{n}.A" in seen), np.zeros(ids.shape))
    skin = np.asarray(bare) > 0.5
    kept.parent.mkdir(parents=True, exist_ok=True)
    np.savez(kept, ids=ids, line=line, skin=skin, mark=mark)
    return ids, line, skin


def _head_at(home, folder, told):
    """{side: (height of the head, height of its chin over the ground, shift to the right)} in heights of the figure:
    where the larger drawing of the bare head lies on the figure. The head cut out of the figure has a neck, and
    perhaps a collar, so it is not measured but laid on: same crown, the size at which the outlines agree best.
    From the side the tip of the nose is laid on; how deep the back of the head is drawn differs."""
    if not {"front", CLOSE["front"]} <= set(told["views"]):
        return {}
    at, near = told["views"]["front"]["frame"], told["views"][CLOSE["front"]]["frame"]
    body, face = (_flat(home, folder, told, q)[2] for q in ("front", CLOSE["front"]))
    if not (body.any() and face.any()):
        return {}
    crown = np.flatnonzero(body.any(1))[0]
    column = np.arange(body.shape[1]) + 0.5 - at["middle"]
    best = 0, 0
    for size in np.linspace(0.06, 0.5, 221):
        k = near["high"] / (size * at["high"])  # pixels of the large drawing to one of the small
        own = body[crown : crown + int(size * at["high"])]
        row = (near["top"] + (np.arange(len(own)) + 0.5) * k).astype(int).clip(0, len(face) - 1)
        x = np.floor(near["middle"] + column * k).astype(int)
        laid = face[row][:, x.clip(0, face.shape[1] - 1)] & (x >= 0) & (x < face.shape[1])
        best = max(best, ((laid & own).sum() / max((laid | own).sum(), 1), size))
    size = float(best[1])
    chin = float((at["ground"] - crown) / at["high"] - size)
    out = {"front": (size, chin, 0.0)}
    if {"left", CLOSE["left"]} <= set(told["views"]):
        nose = []
        for q, unit in (("left", 1), (CLOSE["left"], size)):
            skin, at = _flat(home, folder, told, q)[2], told["views"][q]["frame"]
            if skin.any():
                nose.append((np.flatnonzero(skin.any(0))[0] - at["middle"]) / at["high"] * unit)
        if len(nose) == 2:
            out["left"] = size, chin, float(nose[0] - nose[1])
    return out


def _drawings(home, folder, told, frame, head=None):
    """The drawings of the same sides at the same scale, and their lines; empty where there is none. `head`: where
    the larger drawings of the bare head lie, to take those."""
    _, _, level, k, high, wide = frame
    row, lines = [], []
    for side, angle in VIEWS:
        pane, line = np.full((high, wide, 3), 0.96), np.zeros((high, wide))
        unit, foot, aside = 1, 0, _aside(frame, angle)
        if head:
            unit, foot, shift = head.get(side, (1, 0, 0))
            side, aside = CLOSE.get(side) if side in head else None, aside - shift
        view = told["views"].get(side)
        if view and view.get("frame"):
            at = view["frame"]
            sheet = photo.on_paper(photo.load(folder / view["picture"]))
            more = k * unit / at["high"]

            def put(layer, at=at, more=more, foot=foot, aside=aside):
                down = (level - foot) * k - (at["ground"] - layer.shape[0] / 2) * more
                right = (layer.shape[1] / 2 - at["middle"]) * more - aside * k
                return stack.moved(layer, more, down, right, (high, wide))

            moved = put(np.dstack([sheet, np.ones(sheet.shape[:2])]))
            pane = moved[..., :3] * moved[..., 3:] + pane * (1 - moved[..., 3:])
            if "exr" in view:
                ink = _flat(home, folder, told, side)[1]
                if more < 1:  # thin lines would fall between the pixels
                    ink = np.maximum(ink, pixels.grown(ink > 0.5, 1))
                line = put(np.dstack([np.zeros((*ink.shape, 3)), ink]))[..., 3]
        row.append(pane)
        lines.append(line)
    return np.concatenate(row, 1).clip(0, 1), lines


def _laid_over(clay, lines, drawn):
    """The lines of the drawing over the clay: red where the model has no edge there, grey where it has one.
    Blue are edges of the model that are not drawn. And for each side the share of the drawn lines that is met,
    None where nothing is drawn."""
    out, met = [], []
    for body, own, ink in zip(clay, lines, drawn, strict=True):
        pane = 0.55 + 0.45 * body
        pane[own & ~pixels.grown(ink > 0.3, 3)] = 0.35, 0.5, 0.95
        there, line = pixels.grown(own, 3), ink > 0.3
        pane = (
            pane * (1 - ink[..., None]) + np.where(there[..., None], 0.35, [0.9, 0.05, 0.05]) * ink[..., None]
        )
        out.append(pane)
        met.append(round(float((there & line).sum() / line.sum()), 3) if line.any() else None)
    return np.concatenate(out, 1), met


def _parts_drawn(home, folder, told, frame):
    """{side: the number of the part drawn at each pixel}, as in `_flat`."""
    _, _, level, k, high, wide = frame
    out = {}
    for side, angle in VIEWS:
        view = told["views"].get(side, {})
        if "exr" not in view:
            continue
        ids = _flat(home, folder, told, side)[0]
        at, way = view["frame"], _aside(frame, angle)
        down = at["ground"] - (level - (np.arange(high) + 0.5 - high / 2) / k) * at["high"]
        right = at["middle"] + (way + (np.arange(wide) + 0.5 - wide / 2) / k) * at["high"]
        r, c = np.floor(down).astype(int), np.floor(right).astype(int)
        inside = ((r >= 0) & (r < ids.shape[0]))[:, None] & ((c >= 0) & (c < ids.shape[1]))
        out[side] = ids[r.clip(0, ids.shape[0] - 1)][:, c.clip(0, ids.shape[1] - 1)] * inside
    return out


def _found(home, folder, told, state, have, rest):
    """What is measured on the parts that are being made at this step; None while covers are left among them."""
    if state["step"] not in steps.MADE or rest:
        return None
    from . import wires_ops  # it draws with this module

    own = [p for p in have if p in told["ids"] and steps.step_of(p) == state["step"]]
    own = [p for p in own if any(not o.hide_render for o in have[p])]
    return wires_ops.measure(home, folder, told, state["height"], {p: have[p] for p in own})


def _taken(real):
    """From now on these objects are the parts, {part: objects}; a cover that they stand for goes."""
    for part, objects in real.items():
        for obj in _tagged()[0].get(part, ()):
            if COVER in obj and obj not in objects:
                _drop(obj)
        for obj in objects:
            obj[PART] = part
            if COVER in obj:  # the cover itself was worked on until it is the thing
                del obj[COVER]


def _walk(ctx, v):
    home = _folder(v["name"])
    path = home / "walk.json"
    if not path.is_file():
        raise ValueError("先用 asset.cover 把整个人罩出来")
    state = json.loads(path.read_text("utf-8"))
    folder, told = _pack(state["pack"])
    try:
        handed = json.loads(v["made"] or "{}")
        handed = {k: [q] if isinstance(q, str) else list(q) for k, q in handed.items()}
    except (AttributeError, TypeError, json.JSONDecodeError):
        raise ValueError('made 写成 {"零件": ["物体名", ...]}') from None
    wanted = _wanted(told)
    if strange := [k for k in handed if k not in wanted]:
        raise ValueError(f"素材包里没有 {'、'.join(strange)}；有 {'、'.join(wanted)}")
    real = {k: [ctx.scene.objects.get(n) for n in q] for k, q in handed.items()}
    if lost := [n for k, q in handed.items() for n, o in zip(q, real[k], strict=True) if o is None]:
        raise ValueError(f"场景里没有 {'、'.join(lost)}")
    if empty := [k for k, q in real.items() if not q or any(o.type not in {"MESH", "CURVE"} for o in q)]:
        raise ValueError(f"{'、'.join(empty)}要给网格或曲线")
    _taken(real)
    ctx.view_layer.update()
    have, covers = _tagged()
    shown = [o for q in have.values() for o in q if not o.hide_render]
    if not shown:
        raise ValueError("场景里一件都没有，先用 asset.cover")
    here = [p for p, q in have.items() if p in told["ids"] and any(not o.hide_render for o in q)]
    missing, rest = steps.missing(wanted, here), steps.left(state["step"], covers)
    many = [_gathered([o for o in have[p] if not o.hide_render]) for p in here]
    ahead = np.cumsum([0, *(len(have[p]) for p in here)])
    figure = [np.concatenate(q) for q in zip(*many, strict=True)]
    figure[0] = figure[0] / state["height"]
    figure[2] = np.concatenate([q[2] + n for q, n in zip(many, ahead, strict=False)])
    shapes, paints = figure[:2]
    owner = np.repeat([told["ids"][p] for p in here], [len(q[0]) for q in many])
    print_ = hashlib.sha256(shapes.round(5).tobytes() + paints.round(3).tobytes()).hexdigest()[:16]
    out = {"missing": missing, "covers": covers, "left": rest}
    found = _found(home, folder, told, state, have, rest) if given.has("checks") else None
    if found is not None:
        kind = state.get("kind", "anime")
        out |= {"wires": checks.judged(found, kind), "checks": checks.row(found)}
        last = next((t["checks"] for t in reversed(tries.read(home)) if t.get("checks")), {})
        out["worse"] = checks.worse(last, out["checks"])
    if v["seen"]:
        if out.get("wires"):
            raise ValueError(
                f"布线还不对，先改布线再调形状：{'；'.join(out['wires'])}。用 asset.wires 对着参考看"
            )
        if missing or rest:
            raise ValueError(
                f"{steps.told(state).split('：')[0]}还没完："
                + "；".join(
                    f"{what} {'、'.join(q)}" for what, q in (("缺", missing), ("还是罩子", rest)) if q
                )
            )
        state = steps.on(state, v["seen"], print_, state.get("drawn"))
        said = f"看过了。接着做{steps.told(state)}"
    else:
        number = state.get("pictures", 0) + 1
        frame = _whole()
        coloured = state["step"] in steps.COLOURED

        def sheet(figure, frame, head=None, wires=False):
            seen = _seen(figure, frame)
            drawing, ink = _drawings(home, folder, told, frame, head)
            laid, met = _laid_over(seen["clay"], seen["lines"], ink)
            rows = [drawing, *([np.concatenate(seen["colour"], 1)] if coloured else [])]
            rows += [np.concatenate(seen["clay"], 1), *([laid] if given.has("pictures") else [])]
            if wires:
                rows.append(
                    np.concatenate(
                        [
                            np.where(w[..., None], 0.15, c)
                            for w, c in zip(seen["wires"], seen["clay"], strict=True)
                        ],
                        1,
                    )
                )
            return np.concatenate(rows, 0), seen["top"], met

        picture, tops, met = sheet(figure, frame)
        drawn = _parts_drawn(home, folder, told, frame)
        made = {side: np.where(top >= 0, owner[top], 0) for (side, _), top in zip(VIEWS, tops, strict=True)}
        out["off"] = steps.off({n: told["ids"][n] for n in here}, drawn, made, frame[3])[:12]
        file = home / "walk" / f"{number:03d}_{state['step']}.png"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(photo.encode_png(picture, color=True))
        state |= {"pictures": number, "drawn": print_}
        out["picture"] = str(file)
        row = {
            "try": number,
            "step": state["step"],
            "round": state.get("round", 0),
            "met": met,
            "off": out["off"],
        }
        row |= {
            "wires": out.get("wires", []),
            "checks": out.get("checks", {}),
            "covers": len(covers),
            "missing": len(missing),
            "faces": len(shapes),
        }
        look = [p.strip() for p in v["near"].split(",") if p.strip()] or steps.near(
            state["step"], wanted, out["off"]
        )
        if given.has("pictures") and (close := _close(told["cards"], look)):
            head = _head_at(home, folder, told) if all(steps.step_of(p) == "head" for p in look) else None
            bare = np.isin(owner, [told["ids"][p] for p in look]) if head else slice(None)
            beside = file.with_name(f"{file.stem}_near.png")
            picture, _, close_met = sheet([q[bare] for q in figure], close, head, wires=True)
            beside.write_bytes(photo.encode_png(picture, color=True))
            out |= {"near": str(beside), "near_parts": look}
            row |= {"near": look, "near_met": close_met}
        tries.add(home, row)
        words = _kept(ctx, home, state, v, number, out) if given.has("history") else ""
        said = f"现在是{steps.told(state)}"
        said += f"。还缺 {'、'.join(missing)}" if missing else "。全身都在"
        said += f"。这一步还要换掉罩子：{'、'.join(rest)}" if rest else ""
        said += f"。布线不对：{'；'.join(out['wires'])}" if out.get("wires") else ""
        said += f"。比上次差了：{'；'.join(out['worse'])}" if out.get("worse") else ""
        said += words
        from . import wires_ops  # it draws with this module

        if where := wires_ops.views_of(home)[0]:
            said += f"。轮廓离画多远改由 asset.around 对 {where} 里的四视图量；图上的红线是素材包里的旧画，不一样时以四视图为准"
        said += "。先看图，改掉最显眼的毛病，再带 seen 跑一次进下一步"
    path.write_text(json.dumps(state, ensure_ascii=False, indent=1), "utf-8")
    return Result(True, said, out | {"step": state["step"]})


def _kept(ctx, home, state, v, number, out):
    """Keeps a moment of this look, adds to `out` what the history has to say, and returns it in words."""
    from . import loop, moments, moments_ops  # it draws with this module

    ctx.scene[ASSET] = v["name"]
    if v["rounds"]:
        state["budget"] = {"rounds": v["rounds"], "from": len(tries.read(home))}
    loop.reply(home, v["reply"])
    aim = {"aim": v["aim"]} if v["aim"] else {}
    kept = moments_ops.keep(
        home,
        state,
        state["seen"][-1]["seen"] if state.get("seen") else "",
        **aim,
        **{"try": number, "checks": out.get("checks", {}), "kind": state.get("kind", "anime")},
    )
    out |= moments_ops.news(home, state)
    at = moments.here(home, moments.read(home))["number"]
    if kept is None and not moments.find(moments.read(home), at).get("checks") and out.get("checks"):
        moments.measured(  # it was kept before it was looked at
            home, at, out["checks"], **{"try": number, "kind": state.get("kind", "anime")}
        )
    left = moments_ops.measure_again(home, state, at)
    went = (kept or moments.find(moments.read(home), at)).get("moved")  # kept just before the look: as it was
    words, fields = loop.news(home, went, v["aim"], state.get("budget"), at)
    out |= fields
    said = moments_ops.say(out) + words
    return said + (f"。检查换过，还有 {left} 步没重量完，下次接着量" if left else "")


def _join(ctx, v):
    """The parts made apart from each other, put into this scene."""
    files = [prefs.project_file(q.strip()) for q in v["files"].split(",") if q.strip()]
    if lost := [f.name for f in files if not f.is_file()]:
        raise ValueError(f"找不到 {'、'.join(lost)}")
    came, owner = [], {}
    try:
        for file in files:
            before = set(bpy.data.objects)
            with bpy.data.libraries.load(str(file)) as (source, target):
                target.objects = list(source.objects)
            new = set(bpy.data.objects) - before
            came.append(new)
            for part in {o[PART] for o in new if PART in o and COVER not in o}:
                if part in owner:
                    raise ValueError(
                        f"{part} 在 {owner[part].name} 和 {file.name} 里都有，一件只能由一个人做"
                    )
                owner[part] = file
        if not owner:
            raise ValueError("这些文件里没有做好的零件，先在各自的场景里用 asset.walk 的 made 报上")
    except ValueError:
        bpy.data.batch_remove([o for q in came for o in q])
        raise
    for part in owner:
        for obj in _tagged()[0].get(part, ()):  # the cover, or an older one
            _drop(obj)
    made, spare = {}, []
    for new in came:
        keep = {o for o in new if PART in o and COVER not in o}
        keep = {o for o in _with_needs(keep) if o in new}  # what they hang on or are mirrored by comes too
        for obj in keep:
            ctx.scene.collection.objects.link(obj)
            if PART in obj and COVER not in obj:
                made.setdefault(obj[PART], []).append(obj.name)
        spare += new - keep
    bpy.data.batch_remove(spare)
    ctx.view_layer.update()
    return Result(True, f"拼进 {len(made)} 件：{'、'.join(made)}。用 asset.walk 看接缝和穿插", {"made": made})


def _said(ctx, v):
    row = tries.judge(_folder(v["name"]), v["number"], v["good"], v["words"])
    return Result(True, f"第 {row['try']} 次记下：{'可以' if v['good'] else '不行'}", row)


_NAME = Param("name", "str", "资产名", required=True)
for operation in (
    Operation(
        id="asset.cover",
        label="罩出整个人的大形",
        description="First step of a whole character. From a package of vision.pack it builds every part as one plain closed "
        "body with the outline it has in front and from the side, in its place and colour: the whole figure in seconds. "
        "Later steps replace these covers. Parts that are already real stay. Not a finished model. If a person liked a moment "
        "of this figure it refuses: go on from there with asset.back.",
        params=(
            _NAME,
            Param("pack", "path", "素材包文件夹", required=True),
            Param("height", "float", "整个人多高，米，算到图里最高处", default=1.7, min=0.1, max=10.0),
            Param(
                "kind",
                "enum",
                "动漫脸还是写实脸；参考和检查按它来",
                default="anime",
                choices=("anime", "real"),
            ),
            Param("anew", "bool", "人要求从零做：已有说好的步也重新开始，以前的都留着", default=False),
        ),
        run=_cover,
    ),
    Operation(
        id="asset.walk",
        label="一步步做完整个人",
        description="Walk through the whole figure: cover, head, hair, clothes, extras, surface, last; the four that make "
        "parts go three rounds, big shape, layers, detail. Without `seen` it draws the figure from four sides in one scale "
        "with the drawings. Rows: drawing, clay, the drawn lines over the clay (red: no edge of the model there; grey: met; "
        "blue: an edge that is not drawn). Colour is shown only from `surface` on, so the clay has to be right by itself. "
        "`near` is the same close up, with the wires below. It tells what is missing, still a cover, or not where the "
        "drawings show it. Pass `made` when a part has been modelled: its cover goes. Mend what a viewer notices first, call "
        "again, then pass `seen` with what you saw to go on. Numbers and lines only show where to look.",
        params=(
            _NAME,
            Param("made", "str", '做好的零件：{"hair_front": ["物体名"]}', default=""),
            Param("seen", "str", "看图后写看到了什么，才进下一步；空着只出图", default=""),
            Param("near", "str", "近景看哪几件，用逗号隔开；空着按这一步自己选", default=""),
            Param(
                "aim",
                "str",
                "这次要改哪里：额头、眼睛、鼻子、嘴、下巴和脸颊、耳朵、脖子，或零件名；没动到会说",
                default="",
            ),
            Param("reply", "str", "人刚说的话，你怎么做", default=""),
            Param("rounds", "int", "从现在起最多做几轮，到了会提醒停下给人看；0 是不变", default=0, min=0),
        ),
        run=_walk,
        effect="writes_files",
    ),
    Operation(
        id="asset.join",
        label="把分头做的零件拼起来",
        description="After asset.cover every part has its place and size, so several agents can each make other parts, each in "
        "its own copy of the scene. This brings the parts they have handed in with `made` from their .blend files into "
        "this scene and takes the covers away. No part may be in two files. Look at the seams afterwards.",
        params=(Param("files", "str", "各自的 .blend，用逗号隔开", required=True),),
        run=_join,
    ),
    Operation(
        id="asset.said",
        label="记下人说像不像",
        description="What a person said about one picture of asset.walk, in their own words, kept beside the numbers of that "
        "try. Only for the words of a person; never for an agent's own opinion.",
        params=(
            _NAME,
            Param("number", "int", "第几次出图", required=True, min=1),
            Param("good", "bool", "可以还是不行", required=True),
            Param("words", "str", "原话", required=True),
        ),
        run=_said,
        effect="writes_files",
    ),
):
    REGISTRY.add(operation)
