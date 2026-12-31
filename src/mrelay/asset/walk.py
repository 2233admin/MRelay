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
        looks = np.array([_plain(s.material) for s in own.material_slots] or [[0.8, 0.8, 0.8]])
        paints.append(looks[np.clip(kind, 0, len(looks) - 1)])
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
    q = np.array(colour)
    return np.where(q <= 0.0031308, q * 12.92, 1.055 * np.maximum(q, 0) ** (1 / 2.4) - 0.055).clip(0, 1)


def _seen(shapes, paints, height):
    """The figure from every side, in its colours and in clay."""
    high, wide = PANE
    k = high * FILL / height
    rows = [], []
    for _, angle in VIEWS:
        a = np.radians(angle)
        turned = shapes @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
        normal = np.cross(turned[:, 1] - turned[:, 0], turned[:, 2] - turned[:, 0])
        normal /= np.linalg.norm(normal, axis=1)[:, None] + 1e-12
        flat = np.stack([turned[..., 0] * k + wide / 2, high * 0.96 - turned[..., 2] * k, turned[..., 1]], 2)
        first, _ = raster.frontmost(flat, high, wide)
        light = np.clip(0.62 + 0.38 * normal @ LIGHT, 0.35, 1)[:, None]
        for row, colour in zip(rows, (paints, np.full_like(paints, 0.8)), strict=True):
            row.append(np.where((first >= 0)[..., None], (colour * light)[first], 0.96))
    return [np.concatenate(row, 1) for row in rows]


def _drawings(folder, told):
    """The drawings of the same sides at the same scale; empty where there is none."""
    high, wide = PANE
    row = []
    for side, _ in VIEWS:
        pane = np.full((high, wide, 3), 0.96)
        view = told["views"].get(side)
        if view and view.get("frame"):
            at = view["frame"]
            sheet = photo.on_paper(photo.load(folder / view["picture"]))
            k = high * FILL / at["high"]
            whole = np.dstack([sheet, np.ones(sheet.shape[:2])])
            moved = stack.moved(
                whole,
                k,
                high * 0.46 - (at["ground"] - sheet.shape[0] / 2) * k,
                (sheet.shape[1] / 2 - at["middle"]) * k,
                (high, wide),
            )
            pane = moved[..., :3] * moved[..., 3:] + pane * (1 - moved[..., 3:])
        row.append(pane)
    return np.concatenate(row, 1).clip(0, 1)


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
    here = {p for p, q in have.items() if any(not o.hide_render for o in q)}
    missing, rest = steps.missing(wanted, here), steps.left(state["step"], covers)
    shapes, paints = _gathered(shown)
    print_ = hashlib.sha256(shapes.round(5).tobytes() + paints.round(3).tobytes()).hexdigest()[:16]
    boxes = {}
    for part in here:
        q = _gathered([o for o in have[part] if not o.hide_render])[0].reshape(-1, 3) / state["height"]
        boxes[part] = q.min(0), q.max(0)
    away = steps.off(told["cards"], boxes)
    out = {"missing": missing, "covers": covers, "left": rest, "off": away[:12]}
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
        colour, clay = _seen(shapes, paints, state["height"])
        picture = np.concatenate([_drawings(folder, told), colour, clay], 0)
        file = home / "walk" / f"{number:03d}_{state['step']}.png"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(photo.encode_png(picture, color=True))
        state |= {"pictures": number, "drawn": print_}
        out["picture"] = str(file)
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
        "off in place or size. Pass `made` when a part has been modelled: its cover goes. Look at the picture, mend what a viewer "
        "notices first, call again, then pass `seen` with what you saw to get to the next step. The numbers only catch gross "
        "errors; whether it looks good is for the eye.",
        params=(
            _NAME,
            Param("made", "str", '做好的零件：{"hair_front": ["物体名"]}', default=""),
            Param("seen", "str", "看图后写看到了什么，才进下一步；空着只出图", default=""),
        ),
        run=_walk,
        effect="writes_files",
    ),
):
    REGISTRY.add(operation)
