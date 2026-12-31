# SPDX-License-Identifier: GPL-3.0-only
"""Build a whole character from what was read off her drawings: no ready body, no ready face."""

from __future__ import annotations

import json

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result, project_path
from ..vision import same
from . import expression, figure, portrait, recognise, trace, tresses
from . import head as heads
from .ops import ASSETS, _shade
from .ops import _drawing as drawing
from .ops import _picture as picture


def _read(path):
    try:
        told = json.loads(project_path(path, prefs.project_root()).read_text(encoding="utf-8"))
    except OSError as e:
        raise ValueError(f"打不开 {path}：{e.strerror}") from None
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} 不是 JSON：第 {e.lineno} 行 {e.msg}") from None
    if not isinstance(told, dict):
        raise ValueError(f"{path} 最外层要是 {{}}")
    return told


def _need(told, keys, where):
    if missing := [k for k in keys if k not in told]:
        raise ValueError(f"{where} 缺 {'、'.join(missing)}")
    return [told[k] for k in keys]


def _painted(name, rgb):
    """Rows of 0..1 rgb, lowest first, as an image that lies in the file."""
    tall, wide = rgb.shape[:2]
    image = bpy.data.images.new(name, wide, tall)
    image.pixels.foreach_set(np.dstack([rgb, np.ones((tall, wide))]).astype(np.float32).ravel())
    image.pack()
    return image


def _object(collection, name, points, faces, color, image=None, uv=None, keys=()):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points.tolist(), [], [[int(i) for i in f] for f in faces])
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    if uv is not None:
        corner = np.empty(len(mesh.loops), int)
        mesh.loops.foreach_get("vertex_index", corner)
        mesh.uv_layers.new(name="UVMap").uv.foreach_set("vector", uv[corner].astype(np.float32).ravel())
    material = bpy.data.materials.new(name)
    shader = _shade(material, [float(c) for c in color], 0.6)
    if image is not None:
        node = material.node_tree.nodes.new("ShaderNodeTexImage")
        node.image, node.extension = image, "EXTEND"
        material.node_tree.links.new(node.outputs["Color"], shader.inputs["Base Color"])
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    for title, moved in keys:
        if not obj.data.shape_keys:
            obj.shape_key_add(name="Basis")
        key = obj.shape_key_add(name=title, from_mix=False)
        key.value = 0  # a new key starts fully on
        key.data.foreach_set("co", moved.astype(np.float32).ravel())
    size = float(np.ptp(points, axis=0).max())
    mirror = obj.modifiers.new("Mirror", "MIRROR")
    mirror.use_clip, mirror.merge_threshold = True, 1e-4 * size
    smooth = obj.modifiers.new("Subdivision", "SUBSURF")
    smooth.levels = smooth.render_levels = 2
    return obj


def _mouth(head, inside, color):
    """The inside of the mouth is dark, else an open one looks like a dent."""
    material = bpy.data.materials.new(f"{head.name}.Mouth")
    _shade(material, [0.45 * float(c) for c in color], 0.8)
    head.data.materials.append(material)
    inside = set(inside)
    for face in head.data.polygons:
        if inside.issuperset(face.vertices):
            face.material_index = 1


def _linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _face(told, rounds):
    """(numbers, what is off, where the head goes, colours) for the face on its own sheet."""
    traced = _read(_need(told, ("lines",), "face")[0])
    told = traced | told  # what character.sheet_read wrote holds all of it
    marks, unit, ground = _need(told, ("marks", "unit", "ground"), "face")
    _need(marks, ("chin", "crown", "half"), "face.marks")
    base = json.loads((ASSETS / "heads" / "anime.json").read_text(encoding="utf-8"))
    numbers, off, drawn = portrait.solve(base, traced, marks, rounds)
    seen = portrait.colours(drawing(told["sheet"]), drawn) if told.get("sheet") else {}
    place = {"size": marks["half"] * unit, "chin": (ground - marks["chin"]) * unit, "drawn": drawn}
    return numbers, off, place | {"ears": told.get("ears", True)}, seen


def seated(face, seat):
    """Where the face of its own sheet lies in the picture of the whole figure: {"half", "chin", "crown", "middle"} in
    pixels there. Measured, not told, so the head is as large as it is drawn. seat: {"sheet", "front", "like"}, `like`
    the same face as on its sheet, with the hair, if that sheet shows it bare."""
    sheet, front = _need(seat, ("sheet", "front"), "seat")
    marks, views = _need(face, ("marks", "views"), "face")
    like, middle = seat.get("like") or _need(face, ("sheet",), "face")[0], views["front"]
    chin, crown, half = _need(marks, ("chin", "crown", "half"), "face.marks")
    high = chin - crown
    box = (middle - 0.85 * half, crown + 0.4 * high, middle + 0.85 * half, chin + 0.015 * high)
    k, x, y, score = same.found(drawing(like), box, drawing(sheet), front)
    at = {"half": half / k, "chin": y + chin / k, "crown": y + crown / k, "middle": x + middle / k}
    return {name: round(float(q), 2) for name, q in at.items()} | {"score": round(score, 3)}


def _sheet_read(ctx, v):
    told = _read(v["boxes"])
    sheet, unit, ground, _, front, _ = _need(
        told, ("sheet", "unit", "ground", "views", "front", "skin"), v["boxes"]
    )
    _need(front, ("face", "mouth"), "front")
    for side in ("L", "R"):
        if side in front:
            _need(front[side], ("eye", "corners"), f"front.{side}")
    if not ({"L", "R"} & set(front)):
        raise ValueError("front 里至少要有一只眼睛：L 是她的左眼，在图的右边")
    rgb = drawing(sheet)
    found = {"sheet": sheet, "unit": unit, "ground": ground} | recognise.read(rgb, told)
    out = project_path(v["out"], prefs.project_root())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(found, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    drawn, corner = trace.overlay(rgb, found["lines"].values())
    text = f"认出 {len(found['lines'])} 条线"
    if found["missing"]:
        text += f"；没认出 {'、'.join(found['missing'])}：看看框是不是太紧，或者那里被头发挡住了"
    if found["one_side"]:
        text += f"；左右不一样，只留了一边：{'、'.join(found['one_side'])}"
    apart = None
    if "profile" in found["lines"]:
        apart = (found["lines"]["profile"]["points"][-1][1] - found["marks"]["chin"]) * unit * 1000
        text += f"；侧面的下巴比正面{'低' if apart > 0 else '高'} {abs(apart):.1f} mm"
    return Result(
        True,
        text,
        {
            "out": v["out"], "marks": found["marks"], "missing": found["missing"], "one_side": found["one_side"],
            "chin_apart_mm": apart, "hair": found["hair"], "picture": picture(drawn), "picture_corner": list(corner),
        },
    )  # fmt: skip


def _need_file(name):
    path = project_path(name, prefs.project_root())
    if not path.is_file():
        raise ValueError(f"没有这个文件：{name}")
    return path


def _make(ctx, v):
    told = _read(v["reading"])
    unit, ground, middle = _need(told, ("unit", "ground", "middle"), v["reading"])
    start = f"{v['label']}." if v["label"] else ""
    if f"{start}Doll.Body" in bpy.data.objects:
        raise ValueError(f"已有 {start}Doll.Body；换一个 label，或者先删掉旧的")
    numbers, off, place, seen = _face(*_need(told, ("face",), v["reading"]), v["rounds"])
    if told.get("seat"):
        seat = seated(_read(told["face"]["lines"]) | told["face"], told["seat"])
        place |= {"size": seat["half"] * unit, "chin": (ground - seat["chin"]) * unit}
    size, chin = place["size"], place["chin"] - told.get("lower", 0.0)
    body = figure.read(told, unit, ground, middle, told.get("side"))
    # The neck of the head is the end of the neck of the body.
    side = told.get("side") or {}
    deep = (
        (side["head"] - side["axis"]) * unit
        if "head" in side and "axis" in side
        else body["joints"]["neck"][1]
    )
    neck = numbers["neck"]
    neck["radius"] = [body["neck"][0] / size, (body["neck"][1] + body["neck"][2]) / 2 / size]
    points, faces, marks = heads.build(numbers)
    if "nose" in side and "axis" in side:  # the side view tells how far the face stands before the neck
        centre = deep / size - (side["nose"] - side["axis"]) * unit / size
        nose = points[(points[:, 0] < 0.05) & (points[:, 2] > 0.3)][:, 1].min()
        numbers = portrait.nape(numbers, nose + centre)
        neck = numbers["neck"]
        points, faces, marks = heads.build(numbers)
    points = portrait.crisp(points, faces, place["drawn"])
    if told.get("ear") or told.get("ears") is False or not place["ears"]:
        points = portrait.earless(numbers, points, faces)
    move = np.array([0, deep - size * neck["centre"][1], chin])
    edge = points[marks["neck"]] * size + move
    rim = edge[:, 2].mean()
    edge = edge[np.argsort(edge[:, 1])]
    body["rim"] = [[float(y), float(z + 0.08 * size)] for _, y, z in edge]
    body["joints"]["head"] = [0, deep, float(rim + 0.12 * size)]
    body["joints"]["crown"] = [0, deep, float(chin + numbers["high"] * size)]
    body["neck"] = [r * 0.985 for r in body["neck"]]  # it ends inside the neck of the head
    p, quads, _ = figure.build(body)
    skin = _linear(seen.get("skin", (0.95, 0.85, 0.8)))
    collection = bpy.data.collections.new(f"{start}Figure")
    ctx.scene.collection.children.link(collection)
    trunk = _object(collection, f"{start}Doll.Body", p, quads, skin)
    trunk["mrelay_joints"] = json.dumps(figure.bones(body))
    made = [trunk.name]
    pieces = {"Head": (points, faces, skin), **heads.features(numbers, points, marks)}
    moves = expression.keys(numbers, points, marks, {k: x[0] for k, x in pieces.items()})
    inside = marks["inside"]
    if told.get("ear") and told.get("ears") is not False:  # a finished ear, sewn into the head
        with np.load(_need_file(told["ear"])) as cut:
            keep, whole, polygons = portrait.graft(numbers, points, faces, cut["points"], cut["faces"])
        pieces["Head"] = (whole, polygons, skin)
        moves["Head"] = [
            (k, whole + np.pad((m - points)[keep], ((0, len(whole) - len(keep)), (0, 0))))
            for k, m in moves.get("Head", ())
        ]
        inside = np.flatnonzero(np.isin(keep, inside)).tolist()
    paint = {
        "Lash": "lash",
        "LashLow": "lash",
        "Brow": "brow",
        "LipLine": "mouth",
        "LashTips": "lash",
        "Crease": "lash",
    }
    for title, (q, polygons, color) in pieces.items():
        if title in ("Pupil", "Shine") and "iris" in seen:
            continue  # they are in the picture of the iris
        if paint.get(title) in seen:
            color = _linear(seen[paint[title]])
        image = uv = None
        if title == "Iris" and "iris" in seen:
            x, z, rx, rz = numbers["features"]["iris"]
            uv = np.stack([(q[:, 0] - x) / rx, (q[:, 2] - z) / rz], 1) * 0.49 + 0.5
            image = _painted(f"{start}Iris", seen["iris"])
        if title == "Sclera" and "white" in seen:
            low, high = seen["white_span"]
            uv = np.stack([0 * q[:, 0] + 0.5, np.clip((q[:, 2] - low) / (high - low), 0.01, 0.99)], 1)
            image = _painted(f"{start}Sclera", seen["white"])
        keys = [(name, moved * size + move) for name, moved in moves.get(title, ())]
        obj = _object(
            collection, f"{start}Doll.New.{title}", q * size + move, polygons, color, image, uv, keys
        )
        made.append(obj.name)
        if title == "Head":
            _mouth(obj, inside, _linear(seen["mouth"]) if "mouth" in seen else skin * [0.4, 0.12, 0.12])
    head = [0.0, deep, chin + 0.5 * numbers["high"] * size]
    ctx.scene["mrelay_figure"] = json.dumps({"head": head, "half": size, "high": numbers["high"] * size})
    far = {k: round(x * size * 1000, 2) for k, x in off.items()}
    text = "、".join(f"{k} {x} mm" for k, x in far.items())
    return Result(True, f"从零生成 {len(made)} 件；脸和原图最多差：{text}", {"objects": made, "off_mm": far})


def _strands(tones, dip=None, wide=512, tall=256, seed=3):
    """Painted hair: soft streaks in the colours read off the sheet, darker where it starts, a light band above the middle."""
    rng, x = np.random.default_rng(seed), np.linspace(0, 1, wide, endpoint=False)
    line = np.zeros(wide)
    for waves in (5, 9, 17, 31, 53):
        line += np.sin(2 * np.pi * (waves * x + rng.random())) * rng.uniform(0.5, 1) / waves**0.35
    line = np.argsort(np.argsort(line)) / wide  # every tone gets its share
    v = np.linspace(0, 1, tall)[:, None]  # from the tip up
    level = (
        0.18
        + 0.62 * line[None]
        + 0.22 * np.exp(-(((v - 0.62) / 0.1) ** 2))
        - 0.35 * np.clip((v - 0.86) / 0.14, 0, 1)
    )
    share = np.cumsum([t["share"] for t in tones]) - np.array([t["share"] for t in tones]) / 2
    rgb = np.stack([np.interp(level, share, [t["rgb"][c] for t in tones]) for c in range(3)], 2)
    if dip:  # hair of another colour towards the tips, with the same light and dark in it
        other = np.asarray(dip["rgb"]) * (rgb.mean(2) / rgb.mean())[..., None]
        k = np.clip((dip["from"] - v) / max(dip["from"] - dip.get("to", 0), 1e-6), 0, 1)[..., None]
        rgb = np.clip(rgb + (other - rgb) * k, 0, 1)
    return rgb


COLOURS = (
    (0.85, 0.2, 0.1),
    (0.1, 0.55, 0.2),
    (0.15, 0.3, 0.9),
    (0.75, 0.1, 0.7),
    (0.8, 0.5, 0.0),
    (0.0, 0.55, 0.6),
)
CLEAR = 1.3  # below this a line is hardly stronger than what lies around it


def _hair_borders(ctx, v):
    told = _read(v["groups"])
    sheet, groups = _need(told, ("sheet", "groups"), v["groups"])
    for name, group in groups.items():
        _need(group, ("cuts", "tips"), name)
    rgb = drawing(sheet)
    found, seen = recognise.locks(rgb, groups)
    out = project_path(v["out"], prefs.project_root())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(told | {"groups": found}, ensure_ascii=False, indent=1), encoding="utf-8")
    lines, colors, weak = [], {}, []
    for k, (name, group) in enumerate(found.items()):
        colors[name] = COLOURS[k % len(COLOURS)]
        for i, (cut, (_, clear)) in enumerate(zip(group["cuts"], seen[name], strict=True)):
            if clear < CLEAR:
                weak.append(f"{name} 第 {i + 1} 条")
            lines.append({"points": cut, "color": colors[name] if clear >= CLEAR else (0.3, 0.3, 0.3)})
        for i, tip in enumerate(group["tips"]):
            a, b = group["cuts"][i][-1], group["cuts"][i + 1][-1]
            lines.append({"points": [a, tip[-1], b], "color": colors[name]})
    drawn, corner = trace.overlay(rgb, lines)
    count = sum(len(s) for s in seen.values())
    most = max(m for s in seen.values() for m, _ in s)
    text = f"{len(found)} 组 {count} 条分界线贴到图上，最多挪了 {most} 像素"
    if weak:
        text += f"；图上看不清、要人看的（灰线）：{'、'.join(weak)}"
    return Result(
        True,
        text,
        {
            "out": v["out"], "lines": seen, "weak": weak, "colors": colors, "picture": picture(drawn),
            "picture_corner": list(corner),
        },
    )  # fmt: skip


def _hair_sheets(ctx, v):
    told = _read(v["groups"])
    unit, ground, views, groups = _need(told, ("unit", "ground", "views", "groups"), v["groups"])
    start = f"{v['label']}." if v["label"] else ""
    head = bpy.data.objects.get(f"{start}Doll.New.Head")
    if head is None:
        raise ValueError(f"没有 {start}Doll.New.Head：先用 character.figure_make 生成人物")
    p = np.array([head.matrix_world @ q.co for q in head.data.vertices])
    low, high = p[:, 2].min(), p[:, 2].max()
    top = p[p[:, 2] > low + 0.62 * (high - low)]
    middle_z = low + 0.62 * (high - low)
    skull = tresses.Skull(
        [0, (top[:, 1].min() + top[:, 1].max()) / 2, middle_z],
        [np.abs(top[:, 0]).max(), np.ptp(top[:, 1]) / 2, high - middle_z],
    )

    def world(points, view):
        if view not in views:
            raise ValueError(f"views 里没有 {view}")
        q = np.asarray(points, float)
        return np.stack([(q[:, 0] - views[view]) * unit, (ground - q[:, 1]) * unit], 1)

    def beside(points, view, seen):
        """A line of the second view as [(z, depth in the first view), ...]."""
        h, z = world(points, seen).T
        side = {"front": -1, "back": 1, "right": 1, "left": -1}[
            view
        ]  # which way of the other picture is towards us
        return np.stack([z, h * side * (-1 if seen in ("left", "back") else 1)], 1)

    tones = told.get("tones") or [{"rgb": [0.5, 0.5, 0.55], "share": 1.0}]
    if isinstance(tones, str):
        tones = _read(tones)["hair"]
    if f"{start}Hair.Paint" in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[f"{start}Hair.Paint"])
    image = _painted(f"{start}Hair.Paint", _strands(tones))
    color = _linear(tones[len(tones) // 2]["rgb"])
    title = f"{start}Hair"
    collection = bpy.data.collections.get(title) or bpy.data.collections.new(title)
    if title not in ctx.scene.collection.children:
        ctx.scene.collection.children.link(collection)
    for old in [o for o in collection.objects if o.get("mrelay_tress")]:
        bpy.data.objects.remove(old)
    made = {}

    def add(name, points, quads, uv, body, mirrored, dip=None):
        paint = image
        if dip:
            _need(dip, ("rgb", "from"), f"{name}.dip")
            title = f"{start}Hair.Paint.{name}"
            if title in bpy.data.images:
                bpy.data.images.remove(bpy.data.images[title])
            paint = _painted(title, _strands(tones, dip))
        obj = _object(collection, f"{start}Hair.{name}", points, quads, color, paint, uv)
        obj["mrelay_tress"] = True
        obj.modifiers.remove(obj.modifiers["Mirror"])
        if not body:  # a sheet gets its thickness inwards, before it is rounded
            solid = obj.modifiers.new("Thickness", "SOLIDIFY")
            solid.thickness, solid.offset = 0.022 * float(skull.size[0]) * 2, -1
            with ctx.temp_override(object=obj, active_object=obj):
                bpy.ops.object.modifier_move_to_index(modifier="Thickness", index=0)
        if mirrored:
            twin = obj.copy()
            twin.data = obj.data.copy()
            twin.data.transform(Matrix.Scale(-1, 4, (1, 0, 0)))
            twin.data.flip_normals()
            twin.name = f"{obj.name}.R"
            collection.objects.link(twin)
            made[twin.name] = len(quads)
        made[obj.name] = len(quads)

    if told.get("hairline"):
        line = [[a, (ground - row) * unit] for a, row in told["hairline"]]
        points, quads, uv = tresses.cap(skull, line, np.vstack([p, p * [-1, 1, 1]]))
        add("Under", points, quads, uv, False, False)
    for name, group in groups.items():
        view, cuts, tips = _need(group, ("view", "cuts", "tips"), name)
        ready = {k: group[k] for k in ("lift", "arch", "tip") if k in group}
        ready |= {
            "view": view,
            "cuts": [world(c, view) for c in cuts],
            "tips": [world(t, view) for t in tips],
        }
        for key in ("line", "near", "far"):
            if key in group:
                ready[key] = beside(group[key], view, group.get("seen", "right"))
        if "ends" in group:
            seen = group.get("seen", "right")
            ready["ends"] = [
                None if col is None else float(beside([[col, 0]], view, seen)[0, 1]) for col in group["ends"]
            ]
        try:
            points, quads, uv, _ = tresses.build(ready, skull)
        except ValueError as e:
            raise ValueError(f"{name}：{e}") from None
        add(name, points, quads, uv, "near" in group, bool(group.get("mirror")), group.get("dip"))
    return Result(True, f"{len(made)} 组头发，{sum(made.values())} 个面", {"objects": list(made)})


REGISTRY.add(
    Operation(
        id="character.hair_borders",
        label="头发分界线贴图",
        description="Lay the lines between locks, drawn by eye in a groups file for character.hair_sheets (which also "
        "names its sheet), on the lines of the drawing. Writes the groups with the moved lines, tells how far each moved "
        "and which ones the drawing does not show, and returns the picture with every group in its own colour.",
        params=(
            Param("groups", "path", "目测的分组 JSON", required=True),
            Param("out", "path", "写到哪个 JSON", required=True),
        ),
        run=_hair_borders,
        effect="writes_files",
    )
)
REGISTRY.add(
    Operation(
        id="character.hair_sheets",
        label="按组做头发",
        description="Build hair as groups read off the sheet. A group is one connected surface: neighbours share their points "
        "from the root down to the notch and only part there. groups is a JSON file: unit, ground, views {front, right, "
        "back: column of the middle}, tones (the file character.sheet_read wrote), hairline [[degrees from the face, row], "
        "...], groups {name: {view, cuts: [[[x, y], ...], ...] from the root to each notch, first and last are the outline, "
        "tips: [[[x, y], ...], ...] one fewer, each the way to a tip, seen: the second view, line: [[x, y], ...] its front "
        "there, or near and far: both sides of a full tail there, ends: the column of each tip there or null, lift, arch, mirror, "
        "dip: {rgb, from, to} another colour from this height of the lock (1 root, 0 tip) down}}. Run again to replace it.",
        params=(
            Param("groups", "path", "分组 JSON", required=True),
            Param("label", "str", "人物的名字前缀", default=""),
        ),
        run=_hair_sheets,
        effect="undoable",
    )
)
REGISTRY.add(
    Operation(
        id="character.sheet_read",
        label="圈区域认五官",
        description="You say where each feature is, this finds its line. boxes is a JSON file in the project: sheet (picture), "
        "unit (metres a pixel), ground (row of the floor), views {front: column of the middle, right or left: column}, "
        "skin and hair [[x, y], ...] (flat spots, light and dark), front {face, mouth: box, crown: row of the bare skull, "
        "L and R: {eye: box of the opening, corners [[x, y], [x, y]], iris, lash, brow, crease: box}}, right {face: box}. A "
        "box is [left, top, right, bottom]; L is her left eye, on the right of the picture. Writes the lines "
        "character.figure_make builds from, five hair colours, and a picture with the lines on it: look at it.",
        params=(
            Param("boxes", "path", "圈好的区域 JSON", required=True),
            Param("out", "path", "认出的线写到哪", required=True),
        ),
        run=_sheet_read,
        effect="writes_files",
    )
)
REGISTRY.add(
    Operation(
        id="character.figure_make",
        label="照图从零生成人物",
        description="Build body and face from what you read off the front and side views; no ready body is used. reading is "
        "a JSON file in the project: unit (metres a pixel), ground (row of the floor), middle (column between the feet), "
        "joints {neck, shoulder, elbow, wrist, tip, hip, knee, ankle: [column, row]} on her left, the right of the "
        "picture; side {axis, head, nose, joint names: column} in the side view that faces the left; trunk [[row, half width, "
        "front, back]], arm and leg [[0 start .. 1 middle joint .. 2 end, half width, front, back]], neck [half width, "
        "front, back], heel, foot (its length); pixels, null keeps the usual measure. face {sheet, lines (written by "
        "character.sheet_read, then nothing else is needed, or by character.trace), marks {chin, crown: rows, half: half the "
        "width of the face}, unit, ground}. Answers how far "
        "the built face is from the traced lines. Then character.rig puts the bones at the joints that were read.",
        params=(
            Param("reading", "path", "读图结果 JSON", required=True),
            Param("label", "str", "名字前缀；一个场景放几个人时用", default=""),
            Param("rounds", "int", "脸量了再改几轮", default=3, min=0, max=8),
        ),
        run=_make,
        effect="undoable",
    )
)
