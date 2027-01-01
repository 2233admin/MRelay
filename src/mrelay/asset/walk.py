# SPDX-License-Identifier: GPL-3.0-only
"""A whole figure, step by step: cover all of it at once, then replace the covers, looking at all of it each time."""

from __future__ import annotations

import hashlib
import json

import bpy
import numpy as np

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result
from ..vision import photo, raster, sheaf, stack
from . import cover, steps
from .ops import _folder

PART, COVER = "mrelay_part", "mrelay_cover"
VIEWS = (("front", 0), ("left", -90), ("back", 180), ("front45", -40))
PANE = 880, 720  # pixels of one view, high and wide
FILL = 0.92  # of the height of a pane is the figure
NEAR = 720  # pixels of one view of the close picture, square
CLOSE = {"front": "face", "left": "faceleft"}  # the larger drawings of the head; its height is their unit
LIGHT = np.array([-0.35, -0.75, 0.55]) / np.linalg.norm([-0.35, -0.75, 0.55])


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
    mesh = obj.data
    bpy.data.objects.remove(obj)
    if not mesh.users:
        bpy.data.meshes.remove(mesh)


def _cover(ctx, v):
    folder, told = _pack(v["pack"])
    state = _folder(v["name"])
    views = {}
    for side in ("front", "left", "right", "back"):
        if "exr" in told["views"].get(side, {}):
            views[side] = sheaf.Sheaf((folder / side / f"{side}.exr").read_bytes())
    have, covers = _tagged()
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
    sheet = steps.new() | {"pack": str(folder), "height": v["height"], "lacks": lacks}
    path = state / "walk.json"
    if path.is_file():
        sheet = json.loads(path.read_text("utf-8")) | {q: sheet[q] for q in ("pack", "height", "lacks")}
    path.write_text(json.dumps(sheet, ensure_ascii=False, indent=1), "utf-8")
    said = f"罩出 {len(made)} 件。用 asset.walk 看整个人，再一步步换成真做的"
    if lacks:
        said += f"；{'、'.join(lacks)}只有一个方向的图，罩不出来，照图手搭"
    return Result(True, said, {"made": made, "lacks": lacks})


def _gathered(objects):
    """Triangles of the objects as they are drawn, with the plain colour of each."""
    graph = bpy.context.evaluated_depsgraph_get()
    shapes, paints = [], []
    for obj in objects:
        own = obj.evaluated_get(graph)
        mesh = own.to_mesh()
        if mesh is None:
            continue
        mesh.calc_loop_triangles()
        n = len(mesh.loop_triangles)
        spots, index, kind = np.empty(len(mesh.vertices) * 3), np.empty(n * 3, int), np.empty(n, int)
        mesh.vertices.foreach_get("co", spots)
        mesh.loop_triangles.foreach_get("vertices", index)
        mesh.loop_triangles.foreach_get("material_index", kind)
        turn = np.array(own.matrix_world)
        world = spots.reshape(-1, 3) @ turn[:3, :3].T + turn[:3, 3]
        shapes.append(world[index].reshape(-1, 3, 3))
        materials = [s.material for s in own.material_slots] or [None]
        kind = np.clip(kind, 0, len(materials) - 1)
        colour = np.array([_plain(m) for m in materials])[kind]
        for i, material in enumerate(materials):
            if (own_colour := _painted(mesh, material, index)) is not None:
                colour[kind == i] = own_colour[kind == i]
        paints.append(colour)
        own.to_mesh_clear()
    return np.concatenate(shapes), np.concatenate(paints)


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


def _painted(mesh, material, index):
    """The colours painted on the vertices, one for each triangle, if the material uses them."""
    for node in material.node_tree.nodes if material and material.node_tree else ():
        name = {"VERTEX_COLOR": "layer_name", "ATTRIBUTE": "attribute_name"}.get(node.type)
        layer = mesh.color_attributes.get(getattr(node, name)) if name else None
        if layer is None:
            continue
        colours = np.empty(len(layer.data) * 4)
        layer.data.foreach_get("color", colours)
        if layer.domain == "CORNER":
            index = np.empty(len(mesh.loop_triangles) * 3, int)
            mesh.loop_triangles.foreach_get("loops", index)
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


def _seen(shapes, paints, frame):
    """The figure from every side, in its colours and in clay, and which triangle is seen at each pixel."""
    _, _, level, k, high, wide = frame
    rows, tops = ([], []), []
    for _, angle in VIEWS:
        a = np.radians(angle)
        turned = shapes @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
        normal = np.cross(turned[:, 1] - turned[:, 0], turned[:, 2] - turned[:, 0])
        normal /= np.linalg.norm(normal, axis=1)[:, None] + 1e-12
        across = (turned[..., 0] - _aside(frame, angle)) * k + wide / 2
        first, _ = raster.frontmost(
            np.stack([across, high / 2 + (level - turned[..., 2]) * k, turned[..., 1]], 2), high, wide
        )
        light = np.clip(0.62 + 0.38 * normal @ LIGHT, 0.35, 1)[:, None]
        # the colours are to be compared with the drawing: less shade on them than on the clay
        for row, lit in zip(rows, (paints * (0.65 + 0.35 * light), 0.8 * light.repeat(3, 1)), strict=True):
            row.append(np.where((first >= 0)[..., None], lit[first], 0.96))
        tops.append(first)
    return [np.concatenate(row, 1) for row in rows], tops


def _drawings(folder, told, frame, head=False):
    """The drawings of the same sides at the same scale; empty where there is none. `head`: take the larger
    drawings of the head where the package has them."""
    _, _, level, k, high, wide = frame
    row = []
    for side, angle in VIEWS:
        pane = np.full((high, wide, 3), 0.96)
        view, unit, foot, aside = told["views"].get(side), 1, 0, _aside(frame, angle)
        if head and told["views"].get(CLOSE.get(side), {}).get("frame"):
            view, unit = told["views"][CLOSE[side]], told["cards"]["head"]["size"]["z"]
            foot = told["cards"]["head"]["at"]["z"] - unit / 2
        if view and view.get("frame"):
            at = view["frame"]
            sheet = photo.on_paper(photo.load(folder / view["picture"]))
            more = k * unit / at["high"]
            moved = stack.moved(
                np.dstack([sheet, np.ones(sheet.shape[:2])]),
                more,
                (level - foot) * k - (at["ground"] - sheet.shape[0] / 2) * more,
                (sheet.shape[1] / 2 - at["middle"]) * more - aside * k,
                (high, wide),
            )
            pane = moved[..., :3] * moved[..., 3:] + pane * (1 - moved[..., 3:])
        row.append(pane)
    return np.concatenate(row, 1).clip(0, 1)


def _parts_drawn(folder, told, frame):
    """{side: the number of the part drawn at each pixel}: 0 is paper, -1 is drawn but belongs to no part."""
    _, _, level, k, high, wide = frame
    out = {}
    for side, angle in VIEWS:
        view = told["views"].get(side, {})
        if "exr" not in view:
            continue
        seen = sheaf.Sheaf((folder / view["exr"]).read_bytes()).channels
        ids = np.where((seen["id.part"] == 0) & (seen["A"] > 0.5), -1, seen["id.part"]).astype(int)
        at, way = view["frame"], _aside(frame, angle)
        down = at["ground"] - (level - (np.arange(high) + 0.5 - high / 2) / k) * at["high"]
        right = at["middle"] + (way + (np.arange(wide) + 0.5 - wide / 2) / k) * at["high"]
        r, c = np.floor(down).astype(int), np.floor(right).astype(int)
        inside = ((r >= 0) & (r < ids.shape[0]))[:, None] & ((c >= 0) & (c < ids.shape[1]))
        out[side] = ids[r.clip(0, ids.shape[0] - 1)][:, c.clip(0, ids.shape[1] - 1)] * inside
    return out


def _walk(ctx, v):
    home = _folder(v["name"])
    path = home / "walk.json"
    if not path.is_file():
        raise ValueError("先用 asset.cover 把整个人罩出来")
    state = json.loads(path.read_text("utf-8"))
    folder, told = _pack(state["pack"])
    try:
        given = json.loads(v["made"] or "{}")
        given = {k: [q] if isinstance(q, str) else list(q) for k, q in given.items()}
    except (AttributeError, TypeError, json.JSONDecodeError):
        raise ValueError('made 写成 {"零件": ["物体名", ...]}') from None
    wanted = _wanted(told)
    if strange := [k for k in given if k not in wanted]:
        raise ValueError(f"素材包里没有 {'、'.join(strange)}；有 {'、'.join(wanted)}")
    real = {k: [ctx.scene.objects.get(n) for n in q] for k, q in given.items()}
    if lost := [n for k, q in given.items() for n, o in zip(q, real[k], strict=True) if o is None]:
        raise ValueError(f"场景里没有 {'、'.join(lost)}")
    if empty := [k for k, q in real.items() if not q or any(o.type not in {"MESH", "CURVE"} for o in q)]:
        raise ValueError(f"{'、'.join(empty)}要给网格或曲线")
    for part, objects in real.items():
        for obj in _tagged()[0].get(part, ()):
            if COVER in obj and obj not in objects:
                _drop(obj)
        for obj in objects:
            obj[PART] = part
            if COVER in obj:  # the cover itself was worked on until it is the thing
                del obj[COVER]
    ctx.view_layer.update()
    have, covers = _tagged()
    shown = [o for q in have.values() for o in q if not o.hide_render]
    if not shown:
        raise ValueError("场景里一件都没有，先用 asset.cover")
    here = [p for p, q in have.items() if p in told["ids"] and any(not o.hide_render for o in q)]
    missing, rest = steps.missing(wanted, here), steps.left(state["step"], covers)
    many = [_gathered([o for o in have[p] if not o.hide_render]) for p in here]
    shapes, paints = (np.concatenate(q) for q in zip(*many, strict=True))
    shapes = shapes / state["height"]
    owner = np.repeat([told["ids"][p] for p in here], [len(q[0]) for q in many])
    print_ = hashlib.sha256(shapes.round(5).tobytes() + paints.round(3).tobytes()).hexdigest()[:16]
    out = {"missing": missing, "covers": covers, "left": rest}
    label = {k: (a, b) for k, a, b in steps.STEPS}
    if v["seen"]:
        if missing or rest:
            raise ValueError(
                f"{label[state['step']][0]}还没完："
                + "；".join(
                    f"{what} {'、'.join(q)}" for what, q in (("缺", missing), ("还是罩子", rest)) if q
                )
            )
        before = state["step"]
        state = steps.on(state, v["seen"], print_, state.get("drawn"))
        said = f"{label[before][0]}看过了，下一步：{label[state['step']][0]}。{label[state['step']][1]}"
    else:
        number = state.get("pictures", 0) + 1
        frame = _whole()
        rows, tops = _seen(shapes, paints, frame)
        picture = np.concatenate([_drawings(folder, told, frame), *rows], 0)
        drawn = _parts_drawn(folder, told, frame)
        made = {side: np.where(top >= 0, owner[top], 0) for (side, _), top in zip(VIEWS, tops, strict=True)}
        out["off"] = steps.off({n: told["ids"][n] for n in here}, drawn, made, frame[3])[:12]
        file = home / "walk" / f"{number:03d}_{state['step']}.png"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(photo.encode_png(picture, color=True))
        state |= {"pictures": number, "drawn": print_}
        out["picture"] = str(file)
        look = [p.strip() for p in v["near"].split(",") if p.strip()] or steps.near(
            state["step"], wanted, out["off"]
        )
        if close := _close(told["cards"], look):
            head = all(steps.step_of(p) == "head" for p in look)
            rows, _ = _seen(shapes, paints, close)
            beside = file.with_name(f"{file.stem}_near.png")
            picture = np.concatenate([_drawings(folder, told, close, head), *rows], 0)
            beside.write_bytes(photo.encode_png(picture, color=True))
            out |= {"near": str(beside), "near_parts": look}
        said = f"现在是{label[state['step']][0]}：{label[state['step']][1]}"
        said += f"。还缺 {'、'.join(missing)}" if missing else "。全身都在"
        said += f"。这一步还要换掉罩子：{'、'.join(rest)}" if rest else ""
        said += "。先看图，改掉最显眼的毛病，再带 seen 跑一次进下一步"
    path.write_text(json.dumps(state, ensure_ascii=False, indent=1), "utf-8")
    return Result(True, said, out | {"step": state["step"]})


_NAME = Param("name", "str", "资产名", required=True)
for operation in (
    Operation(
        id="asset.cover",
        label="罩出整个人的大形",
        description="First step of a whole character. From a package of vision.pack it builds every part as one plain closed "
        "body with the outline it has in front and from the side, in its place and colour: the whole figure in seconds. "
        "Later steps replace these covers. Parts that are already real stay. Not a finished model.",
        params=(
            _NAME,
            Param("pack", "path", "素材包文件夹", required=True),
            Param("height", "float", "整个人多高，米，算到图里最高处", default=1.7, min=0.1, max=10.0),
        ),
        run=_cover,
    ),
    Operation(
        id="asset.walk",
        label="一步步做完整个人",
        description="Walk through the whole figure: cover, head, hair, clothes, extras, surface, last. Without `seen` it draws "
        "the figure from four sides beside the drawings, in colour and in clay, and tells what is missing, still a cover, or "
        "not where the drawings show it. A second picture, `near`, is a close look at what the step is about. Pass `made` when a part has been modelled: its cover goes. Look at the picture, mend what a viewer "
        "notices first, call again, then pass `seen` with what you saw to get to the next step. The numbers only catch gross "
        "errors; whether it looks good is for the eye.",
        params=(
            _NAME,
            Param("made", "str", '做好的零件：{"hair_front": ["物体名"]}', default=""),
            Param("seen", "str", "看图后写看到了什么，才进下一步；空着只出图", default=""),
            Param("near", "str", "近景看哪几件，用逗号隔开；空着按这一步自己选", default=""),
        ),
        run=_walk,
        effect="writes_files",
    ),
):
    REGISTRY.add(operation)
