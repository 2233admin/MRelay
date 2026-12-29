# SPDX-License-Identifier: GPL-3.0-only
"""Character modeling: a subdivision-ready base body, reference sheets, and the OpenSubdiv readiness check."""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result, project_path
from . import garment, hair, logic, metahuman, plate, shape, standard, survey, trace
from . import head as heads

ASSETS = Path(__file__).parent / "assets"
DOLL_HEIGHT = 6.84
VIEWS = ("front", "right", "back", "left")


def add_mesh(ctx, name, verts, faces, collection=None):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    work = bmesh.new()
    try:
        work.from_mesh(mesh)
        bmesh.ops.recalc_face_normals(work, faces=work.faces)
        work.to_mesh(mesh)
    finally:
        work.free()
    mesh.shade_smooth()
    obj = bpy.data.objects.new(name, mesh)
    (collection or ctx.scene.collection).objects.link(obj)
    return obj


def add_subdivision(obj, levels=2):
    modifier = obj.modifiers.new("Subdivision", "SUBSURF")
    modifier.levels = modifier.render_levels = levels
    modifier.use_creases = True
    modifier.use_limit_surface = True
    return modifier


def _base(ctx, v):
    """The doll from research/q-face: quad body with joint loops, half head mirrored, eyes and brows as separate cards."""
    if any(o.name.startswith("Doll.") for o in ctx.scene.objects):
        raise ValueError("场景里已有 Doll 素体")
    with bpy.data.libraries.load(str(ASSETS / "doll.blend")) as (source, target):
        target.objects = [n for n in source.objects if v["face"] or n in ("Doll.Body", "Doll.Head")]
    collection = bpy.data.collections.new("Doll")
    ctx.scene.collection.children.link(collection)
    size = Matrix.Scale(v["height"] / DOLL_HEIGHT, 4)
    for obj in target.objects:
        collection.objects.link(obj)
        obj.hide_render = obj.hide_viewport = obj.show_wire = obj.show_all_edges = False
        for modifier in obj.modifiers:
            if modifier.type == "MIRROR":
                modifier.merge_threshold *= v["height"] / DOLL_HEIGHT
            elif modifier.type == "SUBSURF":
                modifier.levels = modifier.render_levels = 2
                modifier.show_viewport = modifier.show_render = True
    for mesh in {obj.data for obj in target.objects}:  # left and right share meshes
        mesh.transform(size, shape_keys=True)
        mesh.update()
    names = sorted(o.name for o in target.objects)
    return Result(True, f"娃娃素体：{len(names)} 件", {"objects": names, "height": v["height"]})


def _bodies() -> dict[str, Path]:
    return {p.stem: p for p in sorted((ASSETS / "bodies").glob("*.json"))}


def _coords(data):
    p = np.empty(len(data) * 3)
    data.foreach_get("co", p)
    return p.reshape(-1, 3)


def _rest():
    """Body and head as shipped: they tell which part of the figure a point is."""
    with bpy.data.libraries.load(str(ASSETS / "doll.blend")) as (_, target):
        target.objects = ["Doll.Body", "Doll.Head"]
    out = []
    for obj in target.objects:
        mesh = obj.data
        out.append(_coords(mesh.vertices))
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
    return out


def _figure(ctx, label=""):
    parts, _ = _parts(ctx, label)
    rest = _rest()
    pair = parts["Doll.Body"], parts["Doll.Head"]
    if [len(o.data.vertices) for o in pair] != [len(r) for r in rest]:
        raise ValueError("这个素体的布线改过，量不了比例；用 character.base 重新载入")
    return parts, pair, rest


def _ratios(pair, rest):
    return shape.measure(*(_coords(o.data.vertices) for o in pair), *rest)


def _form(name):
    """Sections of another kind of figure; empty: keep the chibi's own."""
    if not name:
        return None
    path = ASSETS / "forms" / f"{name}.json"
    if not path.is_file():
        raise ValueError(f"没有人体截面 {name}，现有 {sorted(p.stem for p in path.parent.glob('*.json'))}")
    return json.loads(path.read_text(encoding="utf-8"))


def _targets(v):
    """Ratios to reach: a preset, with single values from `ratios` on top."""
    want = {}
    if v["preset"]:
        known = _bodies()
        if v["preset"] not in known:
            raise ValueError(f"没有体型 {v['preset']}，现有 {sorted(known)}")
        want = json.loads(known[v["preset"]].read_text(encoding="utf-8"))["ratios"]
    want |= json.loads(v["ratios"])
    if unknown := set(want) - set(shape.RATIOS):
        raise ValueError(f"没有比例 {sorted(unknown)}，可用 {shape.RATIOS}")
    if not all(isinstance(n, (int, float)) and 0.02 < n < 12 for n in want.values()):
        raise ValueError("比例要是正数")
    return want


def _against(have, want):
    return [
        {"name": k, "means": shape.RATIOS[k], "model": have[k], "reference": want[k], "off": round(have[k] / want[k] - 1, 3)}
        for k in sorted(want, key=lambda k: -abs(have[k] / want[k] - 1))
    ]  # fmt: skip


def _measure(ctx, v):
    _, pair, rest = _figure(ctx, v["label"])
    have, want = _ratios(pair, rest), _targets(v)
    rows = _against(have, want)
    bad = [r for r in rows if abs(r["off"]) > 0.04]
    text = (
        "，".join(f"{r['name']} {r['off']:+.0%}" for r in bad) or "都在 4% 以内"
        if want
        else "没有给参考，只报模型"
    )
    return Result(True, text, {"ratios": have, "means": shape.RATIOS, "compare": rows})


def _new_head(ctx, name, pair, rest, start):
    """Build a head of its own on the body; the chibi head only told the size."""
    numbers = json.loads((ASSETS / "heads" / f"{name}.json").read_text(encoding="utf-8"))
    p, faces, marks = heads.build(numbers)
    skull = _coords(pair[1].data.vertices)
    size = float(skull[np.abs(rest[1][:, 2] - 5.7) < 0.35, 0].max())
    neck = _coords(pair[0].data.vertices)[rest[0][:, 2] > 4.6]
    move = np.array(
        [0, neck[:, 1].mean() - size * numbers["neck"]["centre"][1], skull[rest[1][:, 2] < 4.6, 2].min()]
    )
    pieces = {"Head": (p, faces, (0.8, 0.66, 0.58)), **heads.features(numbers, p, marks)}
    for title, (points, quads, color) in pieces.items():
        mesh = bpy.data.meshes.new(f"{start}Doll.New.{title}")
        mesh.from_pydata((points * size + move).tolist(), [], np.asarray(quads).tolist())
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh)
        bm.free()
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        material = pair[0].data.materials[0] if title == "Head" and pair[0].data.materials else None
        if material is None:
            material = bpy.data.materials.new(mesh.name)
            _shade(material, color, 0.6)
        mesh.materials.append(material)
        obj = bpy.data.objects.new(mesh.name, mesh)
        pair[0].users_collection[0].objects.link(obj)
        obj.parent, obj.matrix_world = pair[0].parent, pair[0].matrix_world
        mirror = obj.modifiers.new("Mirror", "MIRROR")
        mirror.use_clip, mirror.merge_threshold = True, 1e-4 * size
        smooth = obj.modifiers.new("Subdivision", "SUBSURF")
        smooth.levels = smooth.render_levels = 2
    return name


def _proportion(ctx, v):
    parts, pair, rest = _figure(ctx, v["label"])
    start = _parts(ctx, v["label"])[1]
    for name in [n for n in parts if n.startswith("Doll.New.")]:
        bpy.data.meshes.remove(parts.pop(name).data)
    if any(m.type == "ARMATURE" for o in pair for m in o.modifiers) or any(o.parent_bone for o in pair):
        raise ValueError("已经绑定了，先定比例再绑定")
    want = _targets(v)
    if not want:
        raise ValueError("给 preset 或 ratios")
    form = _form(
        v["form"]
        or (
            json.loads(_bodies()[v["preset"]].read_text(encoding="utf-8")).get("form", "")
            if v["preset"]
            else ""
        )
    )
    body, skull = pair
    face = [o for n, o in parts.items() if n.startswith("Doll.") and n != "Doll.Body"]
    meshes = {o.data for o in face}

    def every(change):
        for mesh in meshes:
            blocks = mesh.shape_keys.key_blocks if mesh.shape_keys else [mesh.vertices]
            for block in blocks:
                data = block.data if mesh.shape_keys else block
                data.foreach_set("co", change(_coords(data)).ravel())
            if mesh.shape_keys:
                mesh.vertices.foreach_set("co", _coords(mesh.shape_keys.key_blocks[0].data).ravel())

    def tall():
        top = float(_coords(skull.data.vertices)[:, 2].max())
        return top - float(_coords(body.data.vertices)[:, 2].min())

    size = v["height"] or tall()
    first = _ratios(pair, rest)
    unit = tall() / DOLL_HEIGHT
    for mesh in meshes | {body.data}:
        mesh.transform(Matrix.Scale(1 / unit, 4), shape_keys=True)
    for turn in range(8):
        have = _ratios(pair, rest)
        f = {k: 1.0 if k not in want else want[k] / have[k] for k in shape.RATIOS}
        every(lambda p, f=f: shape.move_head(p, f))
        if f["head_height"] != 1:
            have = _ratios(pair, rest)
            f |= {k: want[k] / have[k] for k in want if k not in ("head_height", "head_depth")}
        p = _coords(body.data.vertices)
        if "heads" in want:
            low = p[:, 2].min()
            head = _coords(skull.data.vertices)
            chin = head[rest[1][:, 2] < 4.6, 2].min()
            p, rise = shape.heads(p, chin, head[:, 2].max() - chin, want["heads"])
            every(lambda q, rise=rise: q + np.array([0, 0, rise]))
            body.data.vertices.foreach_set("co", (p - [0, 0, p[:, 2].min() - low]).ravel())
            have = _ratios(pair, rest)
            f |= {k: want[k] / have[k] for k in want if k not in ("heads", "head_height", "head_depth")}
            p = _coords(body.data.vertices)
        p = shape.move_body(p, rest[0], f)
        if form and turn == 1:
            faces = np.array([tuple(g.vertices) for g in body.data.polygons])
            wide = 2 * float(_coords(skull.data.vertices)[np.abs(rest[1][:, 2] - 5.7) < 0.35, 0].max())
            low = float(_coords(skull.data.vertices)[rest[1][:, 2] < 4.6, 2].min())
            p = shape.anatomy(p, rest[0], faces, form, wide, low)
        body.data.vertices.foreach_set("co", p.ravel())
    grow = Matrix.Scale(size / tall(), 4)
    for mesh in meshes | {body.data}:
        mesh.transform(grow, shape_keys=True)
        mesh.update()
    rows = _against(_ratios(pair, rest), want)
    worst = max(abs(r["off"]) for r in rows)
    note = ""
    if form:
        for obj in face:
            obj.hide_viewport = obj.hide_render = True
        note = f"；头 {_new_head(ctx, form['head'], pair, rest, start)}"
    return Result(
        True,
        f"比例已调，最大差 {worst:.1%}{note}",
        {"before": first, "compare": rows, "ratios": _ratios(pair, rest)},
    )


def _survey(ctx, v):
    path = project_path(v["file"], prefs.project_root())
    if path.suffix.lower() != ".pmx":
        raise ValueError("只读 .pmx；其他格式先用自己的软件转")
    found = survey.survey(path, v["crown"], v["head_width"])
    text = f"{found['points']} 点，{found['triangles']} 三角面，{len(found['ratios'])} 项比例"
    return Result(True, text, found)


def _quads(ctx, v):
    """Every connected piece of a PMX as its own quad object, with UV and texture, at the wanted height."""
    path = project_path(v["file"], prefs.project_root())
    if path.suffix.lower() != ".pmx":
        raise ValueError("只读 .pmx；其他格式先用自己的软件转")
    p, _, faces, _, parts, uv, skins = survey.read_pmx(path, looks=True)
    p = p * (v["height"] / np.ptp(p[:, 2]))
    title = v["label"] or path.stem
    if title in bpy.data.collections:
        raise ValueError(f"已有 {title}")
    root = bpy.data.collections.new(title)
    ctx.scene.collection.children.link(root)
    made, four, total = [], 0, 0
    for name, which in parts.items():
        used, index = np.unique(faces[which][:, [0, 2, 1]], return_inverse=True)
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(p[used].tolist(), [], index.reshape(-1, 3).tolist())
        mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", uv[used][index.ravel()].ravel())
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=v["height"] * 5e-6)
        layer = bm.loops.layers.uv.active
        for edge in bm.edges:
            if len(edge.link_loops) == 2:
                a, b = edge.link_loops
                pair = (a, b.link_loop_next), (a.link_loop_next, b)
                edge.seam = any((x[layer].uv - y[layer].uv).length > 1e-4 for x, y in pair)
        bmesh.ops.join_triangles(
            bm, faces=bm.faces, cmp_seam=True, angle_face_threshold=math.radians(60),
            angle_shape_threshold=math.radians(70), topology_influence=1.2,
        )  # fmt: skip
        material = bpy.data.materials.new(f"{title}.{name}")
        image = path.parent / skins[name].replace("\\", "/")
        if skins[name] and image.resolve().is_relative_to(path.parent.resolve()) and image.is_file():
            material.use_nodes = True
            node = material.node_tree.nodes.new("ShaderNodeTexImage")
            node.image = bpy.data.images.load(str(image), check_existing=True)
            shader = next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            material.node_tree.links.new(node.outputs[0], shader.inputs["Base Color"])
        four += sum(len(f.verts) == 4 for f in bm.faces)
        total += len(bm.faces)
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(material)
        obj = bpy.data.objects.new(f"{title}.{name}", mesh)
        root.objects.link(obj)
        made.append(obj.name)
    share = 2 * four / (four + total) if total else 0
    return Result(
        True,
        f"{len(made)} 件，{total} 面，四边面占 {share:.0%}",
        {"objects": made, "faces": total, "quads": four},
    )


def _standard(ctx, v):
    body = _parts(ctx, v["label"])[0]["Doll.Body"]
    points = _coords(body.data.vertices)
    size = np.ptp(_rest()[0][:, 2]) / np.ptp(points[:, 2])
    bones = {name: (head, tail) for name, _, head, tail in garment.skeleton(1.0)}
    rows, found = standard.check(
        points * size, [tuple(f.vertices) for f in body.data.polygons], bones, v["level"]
    )
    short = [r["place"] for r in rows if not r["ok"]]
    text = "全部达标" if not short else f"不够：{'、'.join(short)}"
    return Result(True, text, {"rows": rows, "short": short, **found})


def _library(ctx, v):
    """The user's own .blend files, kept on this machine only."""
    folder = prefs.project_root() / "references"
    files = {p.stem: p for p in sorted(folder.rglob("*.blend"))} if folder.is_dir() else {}
    if not v["name"]:
        return Result(True, f"{len(files)} 个本地资产", {"assets": sorted(files), "folder": str(folder)})
    if v["name"] not in files:
        raise ValueError(f"没有 {v['name']}，现有 {sorted(files)}")
    with bpy.data.libraries.load(str(files[v["name"]])) as (source, target):
        target.objects = list(source.objects)
    collection = bpy.data.collections.new(v["name"])
    ctx.scene.collection.children.link(collection)
    for obj in target.objects:
        collection.objects.link(obj)
    return Result(True, f"载入 {len(target.objects)} 件", {"objects": [o.name for o in target.objects]})


def _limit(obj, ctx):
    """The cage with mirror applied, every point moved onto the smooth surface, shape keys included."""
    keys = obj.data.shape_keys.key_blocks[1:] if obj.data.shape_keys else []
    smooth = [m for m in obj.modifiers if m.type == "SUBSURF"]
    before = [(k, k.value) for k in keys], [(m, m.show_viewport, m.levels) for m in smooth]

    def points(active, fine):
        for k in keys:
            k.value = float(k == active)
        for m in smooth:
            m.show_viewport, m.levels = fine, 2
        ctx.view_layer.update()
        graph = ctx.evaluated_depsgraph_get()
        return bpy.data.meshes.new_from_object(obj.evaluated_get(graph), depsgraph=graph)

    try:
        cage = points(None, False)
        spots = {}
        for k in [None, *keys]:
            fine = points(k, bool(smooth))
            spots[k.name if k else ""] = _coords(fine.vertices)[: len(cage.vertices)]
            bpy.data.meshes.remove(fine)
    finally:
        for k, value in before[0]:
            k.value = value
        for m, shown, levels in before[1]:
            m.show_viewport, m.levels = shown, levels
    cage.vertices.foreach_set("co", spots.pop("").ravel())
    return cage, spots


def _precision(ctx, v):
    parts, start = _parts(ctx, v["label"])
    parts = {n: o for n, o in parts.items() if not n.startswith("Game.") and not o.hide_render}
    count = lambda mesh: sum(len(f.vertices) - 2 for f in mesh.polygons)  # noqa: E731
    if v["level"] == "animation":
        total = 0
        for obj in parts.values():
            for m in obj.modifiers:
                if m.type == "SUBSURF":
                    m.levels = m.render_levels = 2
                    m.show_viewport = m.show_render = True
            obj.hide_viewport = obj.hide_render = False
        ctx.view_layer.update()
        graph = ctx.evaluated_depsgraph_get()
        for obj in parts.values():
            total += count(obj.evaluated_get(graph).data)
        return Result(
            True, f"动画精度：细分 2 级，{total} 三角面", {"triangles": total, "objects": sorted(parts)}
        )
    collection = bpy.data.collections.get(f"{start}Game") or bpy.data.collections.new(f"{start}Game")
    if collection.name not in ctx.scene.collection.children:
        ctx.scene.collection.children.link(collection)
    made, total = [], 0
    for name, obj in sorted(parts.items()):
        mesh, keys = _limit(obj, ctx)
        title = f"{start}Game.{name}"
        if old := bpy.data.objects.get(title):
            bpy.data.objects.remove(old)
        new = bpy.data.objects.new(title, mesh)
        new.matrix_world = obj.matrix_world
        collection.objects.link(new)
        if keys:
            new.shape_key_add(name="Basis", from_mix=False)
            for key, spot in keys.items():
                block = new.shape_key_add(name=key, from_mix=False)
                block.data.foreach_set("co", spot.ravel())
                block.value = 0
        made.append(title)
        total += count(mesh)
    note = "" if total <= v["budget"] else f"，超出预算 {v['budget']}"
    return Result(
        True,
        f"游戏精度：{len(made)} 件，{total} 三角面{note}",
        {"triangles": total, "objects": made, "fits": total <= v["budget"]},
    )


def _styles() -> dict[str, Path]:
    return {p.stem: p for p in sorted((ASSETS / "hair").glob("*.json"))}


def _hairstyle(ctx, v):
    styles = _styles()
    if v["style"] not in styles:
        raise ValueError(f"没有发型 {v['style']}，现有 {sorted(styles)}")
    style = json.loads(styles[v["style"]].read_text(encoding="utf-8"))
    pieces = hair.restyle(style, **{k: v[k] for k in ("length", "volume", "curl", "uneven", "seed")})
    made, errors = [], []
    for name, piece in pieces.items():
        args = {"name": name, "piece": json.dumps(piece), "center": json.dumps(style["center"])}
        result = _hair(ctx, {**args, "stage": "mesh", "collection": "Hair"})
        obj = bpy.data.objects[name]
        lines = bpy.data.objects[f"{name}.Lines"]
        data = lines.data
        bpy.data.objects.remove(lines)
        bpy.data.curves.remove(data)
        obj.data.transform(Matrix.Scale(v["height"] / style["height"], 4))
        shade = style["colors"].get(name, 1.0)
        color = [v[c] * shade for c in ("red", "green", "blue")]
        code = "".join(f"{round(c * 255):02x}" for c in color)
        obj.data.materials.append(_paint(f"{name}.{code}", color))
        made.append(name)
        errors.append(result.outputs["line_error"]["mean"])
    return Result(True, f"发型 {v['style']}：{len(made)} 片", {"objects": made, "line_error": max(errors)})


def _paint(name, color, roughness=0.45):
    material = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    _shade(material, color, roughness)
    return material


def _color(text, label="color"):
    try:
        value = [float(x) for x in json.loads(text)]
        if len(value) != 3 or not all(0 <= x <= 1 for x in value):
            raise ValueError
    except (ValueError, TypeError):
        raise ValueError(f"{label} 是 [r,g,b]，每个 0 到 1") from None
    return value


def _cloth(ctx, v, verts, faces, creases, outer, flow=None):
    """Mesh object with subdivision, cloth material, lining on the inner faces, and the hem trim."""
    collection = bpy.data.collections.get("Clothes") or bpy.data.collections.new("Clothes")
    if collection.name not in ctx.scene.collection.children:
        ctx.scene.collection.children.link(collection)
    mesh = bpy.data.meshes.new(v["name"])
    mesh.from_pydata([tuple(p) for p in verts], [], faces)
    work = bmesh.new()
    try:
        work.from_mesh(mesh)
        layer = work.edges.layers.float.new("crease_edge")
        for edge in work.edges:
            edge[layer] = creases.get(tuple(sorted(x.index for x in edge.verts)), 0.0)
        if flow is not None:
            uv = work.loops.layers.uv.new("Flow")
            for face in work.faces:
                for loop in face.loops:
                    loop[uv].uv = flow[loop.vert.index]
        bmesh.ops.recalc_face_normals(work, faces=work.faces)
        work.to_mesh(mesh)
    finally:
        work.free()
    mesh.shade_smooth()
    color = _color(v["color"])
    paint = bpy.data.materials.get(v["name"]) or bpy.data.materials.new(v["name"])
    _shade(paint, color, 0.6)
    if v["trim"] > 0 and flow is not None:
        _trim(paint, color, _color(v["trim_color"], "trim_color"), v["trim"])
    mesh.materials.append(paint)
    if v["lining"]:
        inside = bpy.data.materials.new(f"{v['name']}.Lining")
        _shade(inside, _color(v["lining"], "lining"), 0.6)
        mesh.materials.append(inside)
        for face in mesh.polygons[outer : outer * 2]:
            face.material_index = 1
    obj = _put(ctx, collection, v["name"], mesh)
    obj["mrelay_bones"] = v["bones"]
    add_subdivision(obj)
    return obj


def _shade(material, color, roughness):
    material.use_nodes = True
    shader = next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = roughness
    material.diffuse_color = (*color, 1)
    return shader


def _trim(material, color, band, width):
    """A band along the hem, read from the Flow UV map, so it follows any cut."""
    tree = material.node_tree
    shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    uv = tree.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "Flow"
    split = tree.nodes.new("ShaderNodeSeparateXYZ")
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    ramp.color_ramp.elements[0].color = (*color, 1)
    ramp.color_ramp.elements[1].position = 1 - width
    ramp.color_ramp.elements[1].color = (*band, 1)
    last = ramp.color_ramp.elements.new(1 - width * 0.35)
    last.color = (*color, 1)
    tree.links.new(uv.outputs["UV"], split.inputs[0])
    tree.links.new(split.outputs["Y"], ramp.inputs["Fac"])
    tree.links.new(ramp.outputs["Color"], shader.inputs["Base Color"])


def _garment(ctx, v):
    try:
        shape = json.loads(v["shape"])
        points, radii = shape.pop("points"), shape.pop("radii")
    except (ValueError, KeyError, TypeError, AttributeError):
        raise ValueError('shape 是 JSON 对象，至少有 "points" 和 "radii"') from None
    allowed = {"rows", "sides", "folds", "wave", "start", "end", "hem", "thickness", "edge", "front"}
    if set(shape) - allowed:
        raise ValueError(f"不认识的字段：{sorted(set(shape) - allowed)}；可用 {sorted(allowed)}")
    if shape.get("rows", 8) > 60 or shape.get("sides", 24) > 200 or shape.get("folds", 0) > 80:
        raise ValueError("rows 最多 60，sides 最多 200，folds 最多 80")
    verts, faces, creases, outer, flow = garment.loft(points, radii, **shape)
    made = []
    for side in (1, -1) if v["mirror"] else (1,):
        name = v["name"] + ("" if not v["mirror"] else ".L" if side > 0 else ".R")
        obj = _cloth(ctx, {**v, "name": name}, verts * [side, 1, 1], faces, creases, outer, flow)
        made.append(obj.name)
    return Result(True, f"{v['name']}：{len(faces)} 面", {"objects": made, "faces": len(faces)})


def _plate(ctx, v):
    try:
        shape = json.loads(v["shape"])
        on = json.loads(v["on"])
        if not {"top", "low"} <= set(shape) <= {"top", "low", "spurs", "columns", "rows"}:
            raise ValueError
        points, quads, thick, height, pins = plate.net(**shape)
    except (KeyError, TypeError, json.JSONDecodeError):
        raise ValueError(
            'shape 是 {"top": [[x,z],...], "low": [...], "spurs": [{"side": "top|low", "left", "right", "tip"}]}'
        ) from None
    surfaces = [bpy.data.objects.get(n) for n in on]
    if not surfaces or None in surfaces:
        raise ValueError("on 要列出它贴着的物体，如头和眼白")
    ctx.view_layer.update()
    corners = _triangles(surfaces)
    tree = BVHTree.FromPolygons(
        [tuple(p) for p in corners.reshape(-1, 3)], [(i, i + 1, i + 2) for i in range(0, 3 * len(corners), 3)]
    )
    start, way = float(corners[..., 1].min()) - 1, Vector((0, 1, 0))

    def skin(p):
        return np.array(
            [h.y if (h := tree.ray_cast(Vector((x, start, z)), way)[0]) else np.nan for x, z in p]
        )

    gap = v["gap"]
    # Look at the surface between the points too: a cage point can clear it while the middle of its face does not.
    hits = np.array(
        [
            [*skin(points)],
            *(
                [
                    skin(points + np.array(d) * v["thickness"])
                    for d in ((0.4, 0), (-0.4, 0), (0, 0.4), (0, -0.4))
                ]
            ),
        ]
    )
    with np.errstate(all="ignore"):
        wanted = np.where(
            np.isnan(hits).all(0), np.nan, np.nanmin(np.where(np.isnan(hits), np.inf, hits), axis=0)
        )
    y = plate.drape(quads, wanted, gap, pins)
    sheet = np.stack([points[:, 0], y, points[:, 1]], 1)
    flat = bpy.data.meshes.new("plate")
    flat.from_pydata([tuple(p) for p in sheet], [], quads)
    normals = np.array([n.vector[:] for n in flat.vertex_normals])
    bpy.data.meshes.remove(flat)
    normals *= np.where(normals[:, 1:2] > 0, -1, 1)
    verts, faces, creases = plate.thicken(sheet, quads, normals, thick * v["thickness"])
    collection = surfaces[0].users_collection[0]
    made, sunk, off = [], 0.0, 0.0
    for sign in (1, -1) if v["mirror"] else (1,):
        name = v["name"] + ("" if not v["mirror"] else ".L" if sign > 0 else ".R")
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(sign * a, b, c) for a, b, c in verts], [], faces)
        work = bmesh.new()
        try:
            work.from_mesh(mesh)
            layer = work.edges.layers.float.new("crease_edge")
            for edge in work.edges:
                edge[layer] = creases.get(tuple(sorted(x.index for x in edge.verts)), 0.0)
            bmesh.ops.recalc_face_normals(work, faces=work.faces)
            work.to_mesh(mesh)
        finally:
            work.free()
        mesh.shade_smooth()
        obj = _put(ctx, collection, name, mesh)
        add_subdivision(obj)
        lid = obj.vertex_groups.new(name="Lid")  # 1 on the edge that sits on the lid, 0 at the far side
        for i, h in enumerate([*height, *height]):
            lid.add([i], float(h), "REPLACE")
        mesh.materials.append(_paint(name if not v["mirror"] else v["name"], _color(v["color"])))
        made.append(obj.name)
        if sign > 0:
            ctx.view_layer.update()
            done = _triangles([obj]).reshape(-1, 3)
            deep = done[:, 1] - skin(done[:, [0, 2]])
            sunk = float(np.nanmax(np.nan_to_num(deep, nan=-1)))
            off = max(tree.find_nearest(Vector(p))[3] for p in sheet)
    return Result(
        True,
        f"{v['name']}：一件，{len(faces)} 面" + (f"，有 {sunk:.4f} 陷进表面" if sunk > 0 else "，没有穿插"),
        {"objects": made, "faces": len(faces), "sunk": round(max(sunk, 0), 5), "off": round(off, 5)},
    )


def _fitted(ctx, v):
    source = bpy.data.objects.get(v["body"])
    if source is None or source.type != "MESH":
        raise ValueError(f"没有网格 {v['body']}")
    try:
        low, high = (np.array(x, float) for x in json.loads(v["box"]))
    except (ValueError, TypeError):
        raise ValueError("box 是 [[x,y,z],[x,y,z]]") from None
    mesh = source.data
    points = np.array([source.matrix_world @ x.co for x in mesh.vertices])
    normals = np.array([source.matrix_world.to_3x3() @ x.normal for x in mesh.vertices])
    inside = ((points >= low) & (points <= high)).all(1)
    faces = [tuple(p.vertices) for p in mesh.polygons if inside[list(p.vertices)].all()]
    if not faces:
        raise ValueError("box 里没有完整的面")
    used = sorted({i for f in faces for i in f})
    index = {old: new for new, old in enumerate(used)}
    faces = [tuple(index[i] for i in f) for f in faces]
    skin, out = points[used], normals[used]
    outer = skin + out * v["gap"]
    if v["heel"]:  # raise the back of the foot, fading out toward the top of the boot
        tall = np.ptp(outer[:, 2])
        back = np.clip((outer[:, 1] + tall * 0.32) / (tall * 0.36), 0, 1)
        fade = np.clip(1 - (outer[:, 2] - outer[:, 2].min()) / tall, 0, 1)
        outer[:, 2] += v["heel"] * back**2 * (3 - 2 * back) * fade
    creases = {}
    solid = hair.close(faces, len(used), creases, 0.5)
    verts = np.concatenate([outer, outer - out * min(v["thickness"], v["gap"] * 0.8)])
    drop = (outer[:, 2].max() - outer[:, 2]) / max(np.ptp(outer[:, 2]), 1e-6)
    flow = np.tile(np.column_stack([np.zeros(len(used)), drop]), (2, 1))
    obj = _cloth(ctx, v, verts, solid, creases, len(faces), flow)
    if v["cover"]:
        group = source.vertex_groups.get("Covered") or source.vertex_groups.new(name="Covered")
        rim = {i for key in creases for i in key if i < len(used)}
        group.add([used[i] for i in range(len(used)) if i not in rim], 1.0, "REPLACE")
        if "Covered" not in source.modifiers:
            mask = source.modifiers.new("Covered", "MASK")
            mask.vertex_group, mask.invert_vertex_group = "Covered", True
            with ctx.temp_override(object=source, active_object=source):
                bpy.ops.object.modifier_move_to_index(modifier=mask.name, index=0)
    return Result(True, f"{obj.name}：{len(solid)} 面", {"objects": [obj.name], "faces": len(solid)})


GROUPS = {
    "head": ("head",),
    "torso": ("hips", "spine", "chest", "neck", "shoulder.L", "shoulder.R"),
    "hips": ("hips",),
    "chest": ("chest",),
    "arm": ("shoulder", "upper_arm", "forearm", "hand"),
    "leg": ("thigh", "shin", "foot"),
}


def _weights(points, bones, allowed):
    """Nearest bones, blended over the joints; at most four per vertex."""
    names = [b[0] for b in bones if b[0] in allowed or b[0][:-2] in allowed]  # .L .R or _l _r
    ends = {b[0]: (np.array(b[2]), np.array(b[3])) for b in bones}
    gaps = []
    for name in names:
        head, tail = ends[name]
        axis = tail - head
        t = np.clip(((points - head) @ axis) / (axis @ axis), 0, 1)
        gap = np.linalg.norm(points - (head + t[:, None] * axis), axis=1)
        if name.endswith((".L", ".R", "_l", "_r")):
            wrong = points[:, 0] * (1 if name.endswith((".L", "_l")) else -1) < 0
            gap = np.where(wrong, gap + 100, gap)
        gaps.append(gap)
    gaps = np.array(gaps).T
    near = gaps.min(1, keepdims=True)
    weight = np.maximum(near, 1e-5) ** 6 / np.maximum(gaps, 1e-5) ** 6
    order = np.argsort(-weight, axis=1)[:, 4:]
    np.put_along_axis(weight, order, 0, axis=1)
    weight[weight < 0.02] = 0
    return names, weight / weight.sum(1, keepdims=True)


def _parts(ctx, label):
    """Meshes of one character by their plain names; `label` is the asset name a recipe gave it."""
    start = f"{label}." if label else ""
    found = {
        o.name[len(start) :]: o for o in ctx.scene.objects if o.type == "MESH" and o.name.startswith(start)
    }
    if "Doll.Body" not in found:
        raise ValueError(f"没有 {start}Doll.Body；按配方生成的角色要填 label")
    return found, start


@contextmanager
def _neutral(ctx, rig):
    """The character at rest while exporting; yields the matrix from the world to its own spot, size kept."""
    before = rig.data.pose_position
    rig.data.pose_position = "REST"
    ctx.view_layer.update()
    try:
        place, turn, _ = rig.matrix_world.decompose()
        yield Matrix.LocRotScale(place, turn, None).inverted()
    finally:
        rig.data.pose_position = before
        ctx.view_layer.update()


def _rig(ctx, v):
    parts, start = _parts(ctx, v["label"])
    body = parts["Doll.Body"]
    if f"{start}Doll.Rig" in bpy.data.objects:
        raise ValueError(f"已有 {start}Doll.Rig")
    ctx.view_layer.update()
    scale = max(x.co.z for x in body.data.vertices) / 4.72
    bones = garment.skeleton(scale)
    standard = v["names"] == "metahuman"
    if standard:
        bones = metahuman.skeleton(bones)
    data = bpy.data.armatures.new(f"{start}Doll.Rig")
    rig = bpy.data.objects.new(f"{start}Doll.Rig", data)
    body.users_collection[0].objects.link(rig)
    root = body.parent
    if root is not None:
        rig.parent = root
    ctx.view_layer.update()
    local = rig.matrix_world.inverted()
    rig.show_in_front = True
    ctx.view_layer.objects.active = rig
    with ctx.temp_override(object=rig, active_object=rig, selected_objects=[rig]):
        bpy.ops.object.mode_set(mode="EDIT")
        for name, parent, head, tail in bones:
            bone = data.edit_bones.new(name)
            bone.head, bone.tail = head, tail
            if parent:
                bone.parent = data.edit_bones[parent]
        bpy.ops.object.mode_set(mode="OBJECT")
    everything = tuple(b[0] for b in bones if b[0] != "root")
    centers = {b[0]: (np.array(b[2]) + np.array(b[3])) / 2 for b in bones if b[0] != "root"}
    report = {}
    for name, obj in parts.items():
        points = np.array([local @ obj.matrix_world @ x.co for x in obj.data.vertices])
        if name == "Doll.Body":
            allowed = tuple(b for b in everything if b != "head")
        elif name.startswith(("Doll.", "Hair.")):
            allowed = GROUPS["head"]
        elif obj.get("mrelay_bones") in GROUPS:
            allowed = GROUPS[obj["mrelay_bones"]]
        else:  # an ornament follows one bone
            middle = points.mean(0)
            near = min(centers, key=lambda n: np.linalg.norm(centers[n] - middle))
            allowed = ("head",) if middle[2] > 4.35 * scale else (near,)
        if standard:
            allowed = tuple(j for a in allowed for j in metahuman.joints(a))
        if len(allowed) == 1 and standard:
            # A weight instead of a bone parent: USD and game engines only move what is skinned.
            if obj.data.users > 1:  # weights live in the mesh, and its twin may follow another bone
                obj.data = obj.data.copy()
            group = obj.vertex_groups.get(allowed[0]) or obj.vertex_groups.new(name=allowed[0])
            group.add(range(len(obj.data.vertices)), 1.0, "REPLACE")
            obj.modifiers.new(
                "Rig", "ARMATURE"
            ).object = rig  # last: a stiff part moves after its other modifiers
            matrix = obj.matrix_world.copy()
            obj.parent = rig
            obj.matrix_world = matrix
            report[obj.name] = allowed[0]
            continue
        if len(allowed) == 1:
            matrix = obj.matrix_world.copy()
            obj.parent, obj.parent_type, obj.parent_bone = rig, "BONE", allowed[0]
            ctx.view_layer.update()
            obj.matrix_world = matrix
            report[obj.name] = allowed[0]
            continue
        names, weight = _weights(points, bones, allowed)
        covered = obj.vertex_groups.get("Covered")
        for group in [g for g in obj.vertex_groups if g != covered]:
            obj.vertex_groups.remove(group)
        groups = [obj.vertex_groups.new(name=n) for n in names]
        for i, k in zip(*np.nonzero(weight), strict=True):
            groups[k].add([int(i)], float(weight[i, k]), "REPLACE")
        modifier = obj.modifiers.new("Rig", "ARMATURE")
        modifier.object = rig
        with ctx.temp_override(object=obj, active_object=obj):
            bpy.ops.object.modifier_move_to_index(modifier=modifier.name, index=0)
        matrix = obj.matrix_world.copy()
        obj.parent = rig
        obj.matrix_world = matrix
        report[obj.name] = len(names)
    return Result(True, f"骨骼 {len(bones)} 根，绑定 {len(report)} 件", {"rig": rig.name, "bound": report})


def _pose(ctx, v):
    rig = bpy.data.objects.get(f"{v['label']}.Doll.Rig" if v["label"] else "Doll.Rig")
    if rig is None:
        raise ValueError("先用 character.rig 绑定")
    try:
        turns = json.loads(v["turns"])
        assert isinstance(turns, dict) and all(len(t) == 3 for t in turns.values())
    except (ValueError, TypeError, AssertionError):
        raise ValueError('turns 是 {"骨骼": [绕X, 绕Y, 绕Z 度数]}，按世界轴') from None
    names = {b.name for b in rig.pose.bones}
    # The doll's own names also work on a MetaHuman rig: the first joint of the chain carries the rest.
    turns = {k if k in names else metahuman.joints(k)[0]: t for k, t in turns.items()}
    unknown = set(turns) - names
    if unknown:
        raise ValueError(f"没有骨骼 {sorted(unknown)}，可用 {[b.name for b in rig.pose.bones]}")
    if v["reset"]:
        for bone in rig.pose.bones:
            bone.matrix_basis.identity()
    for bone in rig.pose.bones:  # parents come first
        if bone.name not in turns:
            continue
        ctx.view_layer.update()
        turn = Euler([math.radians(a) for a in turns[bone.name]]).to_matrix().to_4x4()
        at = bone.matrix.translation.copy()
        bone.matrix = Matrix.Translation(at) @ turn @ Matrix.Translation(-at) @ bone.matrix
    ctx.view_layer.update()
    return Result(True, f"摆好 {len(turns)} 根骨骼", {"posed": sorted(turns)})


def _merged(ctx, objects):
    """The finished surfaces of all parts as one temporary mesh, with their materials and the Atlas UVs."""
    ctx.view_layer.update()
    depsgraph = ctx.evaluated_depsgraph_get()
    work, slots = bmesh.new(), []
    try:
        for obj in objects:
            source = obj.evaluated_get(depsgraph)
            mesh = bpy.data.meshes.new_from_object(source, preserve_all_data_layers=True, depsgraph=depsgraph)
            mesh.transform(obj.matrix_world)
            if obj.matrix_world.is_negative:
                mesh.flip_normals()
            base = len(slots)
            slots.extend(obj.data.materials)
            first = len(work.faces)
            work.from_mesh(mesh)
            work.faces.ensure_lookup_table()
            for face in work.faces[first:]:
                face.material_index = min(base + face.material_index, len(slots) - 1)
            bpy.data.meshes.remove(mesh)
        merged = bpy.data.meshes.new("mrelay_bake")
        work.to_mesh(merged)
    finally:
        work.free()
    for material in slots:
        merged.materials.append(material)
    merged.uv_layers.active = merged.uv_layers["Atlas"]
    merged.uv_layers["Atlas"].active_render = True
    whole = bpy.data.objects.new("mrelay_bake", merged)
    ctx.scene.collection.objects.link(whole)
    ctx.view_layer.objects.active = whole
    for obj in ctx.view_layer.objects:
        obj.select_set(obj is whole)
    return whole


def _bake(ctx, v):
    parts, start = _parts(ctx, v["label"])
    root = prefs.project_root()
    folder = project_path(v["folder"], root)
    folder.mkdir(parents=True, exist_ok=True)
    objects = [o for o in parts.values() if o.data.materials and any(o.data.materials)]
    singles = list({o.data: o for o in objects}.values())  # shared meshes unwrap once
    for obj in singles:
        layers = obj.data.uv_layers
        layer = layers.get("Atlas") or layers.new(name="Atlas")
        layers.active = layer
        layer.active_render = True
    with ctx.temp_override(
        object=singles[0],
        active_object=singles[0],
        selected_objects=singles,
        selected_editable_objects=singles,
    ):
        ctx.view_layer.objects.active = singles[0]
        for obj in ctx.view_layer.objects:
            obj.select_set(obj in singles)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.0)
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.average_islands_scale()
        bpy.ops.uv.pack_islands(margin=0.002, rotate=True)
        bpy.ops.object.mode_set(mode="OBJECT")
    materials = {m for o in objects for m in o.data.materials if m}
    images = {
        k: bpy.data.images.new(f"{start}{k}", v["size"], v["size"], alpha=False) for k in ("Color", "AO")
    }
    images["AO"].colorspace_settings.name = "Non-Color"
    shaders, metals = {}, {}
    for material in materials:
        material.use_nodes = True
        tree = material.node_tree
        node = tree.nodes.new("ShaderNodeTexImage")
        node.name = "mrelay_bake"
        shader = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if shader is not None:
            shaders[material] = shader
            metals[material] = shader.inputs["Metallic"].default_value
            shader.inputs["Metallic"].default_value = 0  # metal has no diffuse color to bake
    scene = ctx.scene
    before = scene.render.engine, scene.cycles.samples
    scene.render.engine = "CYCLES"
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    reach = scene.world.light_settings.distance
    scene.world.light_settings.distance = 0.03 * parts["Doll.Body"].dimensions.z  # creases, not whole shadows
    whole = _merged(ctx, singles)  # one object bakes in one pass; many would rebuild the scene each time
    hidden = {o: o.hide_render for o in scene.objects if o is not whole}
    try:
        for obj in hidden:
            obj.hide_render = True
        with ctx.temp_override(object=whole, active_object=whole, selected_objects=[whole]):
            for kind, samples in (("Color", 8), ("AO", v["samples"])):
                scene.cycles.samples = samples
                for material in materials:
                    node = material.node_tree.nodes["mrelay_bake"]
                    node.image = images[kind]
                    material.node_tree.nodes.active = node
                how = {"type": "DIFFUSE", "pass_filter": {"COLOR"}} if kind == "Color" else {"type": "AO"}
                bpy.ops.object.bake(**how, margin=6, use_clear=kind == "Color")
    finally:
        scene.render.engine, scene.cycles.samples = before
        scene.world.light_settings.distance = reach
        for obj, value in hidden.items():
            obj.hide_render = value
        data = whole.data
        bpy.data.objects.remove(whole)
        bpy.data.meshes.remove(data)
        for material in materials:
            material.node_tree.nodes.remove(material.node_tree.nodes["mrelay_bake"])
        for material, value in metals.items():
            shaders[material].inputs["Metallic"].default_value = value
    size = v["size"] * v["size"] * 4
    color, shade = np.empty(size, np.float32), np.empty(size, np.float32)
    images["Color"].pixels.foreach_get(color)
    images["AO"].pixels.foreach_get(shade)
    color, shade = color.reshape(-1, 4), shade.reshape(-1, 4)
    color[:, :3] *= 1 - v["shade"] * (1 - np.clip(shade[:, :1], 0, 1))
    images["Color"].pixels.foreach_set(color.ravel())
    path = folder / f"{start}color.png"
    images["Color"].filepath_raw = str(path)
    images["Color"].file_format = "PNG"
    images["Color"].save()
    bpy.data.images.remove(images["AO"])
    baked = {}
    for metal in (False, True):
        material = bpy.data.materials.new(f"{start}Baked{'.Metal' if metal else ''}")
        shader = _shade(material, [0.8, 0.8, 0.8], 0.35 if metal else 0.55)
        shader.inputs["Metallic"].default_value = 0.6 if metal else 0.0
        node = material.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = images["Color"]
        material.node_tree.links.new(node.outputs["Color"], shader.inputs["Base Color"])
        baked[metal] = material
    for obj in singles:
        for slot in range(len(obj.data.materials)):
            old = obj.data.materials[slot]
            obj.data.materials[slot] = baked[metals.get(old, 0) > 0.3]
    return Result(
        True,
        f"UV 与贴图：{len(objects)} 件，{v['size']} 像素",
        {"texture": path.relative_to(root).as_posix(), "objects": len(objects), "materials": 2},
    )


def _put(ctx, collection, name, obj_data):
    old = bpy.data.objects.get(name)
    if old is not None:
        if old.name not in collection.objects:
            raise ValueError(f"已有同名物体 {name}，不在 {collection.name} 里，换个名字")
        bpy.data.objects.remove(old)
    obj = bpy.data.objects.new(name, obj_data)
    collection.objects.link(obj)
    return obj


def _panel(p):
    """Flow lines and group sizes to edge lines; hand-written `tips` and `splits` win over the groups."""
    p = dict(p)
    p.pop("id", None)
    how = {k: p.pop(k) for k in ("deep", "shallow", "uneven", "flick", "lean", "seed") if k in p}
    if "groups" in p:
        tips, splits = hair.rhythm(p.pop("groups"), **how)
        p = {"tips": tips, "splits": splits} | p
    if "seams" in p:
        p["seams"] = {int(k): x for k, x in p["seams"].items()}
    own = {k: p.pop(k) for k in ("ridge", "crest", "thickness", "rows") if k in p}
    return hair.panel(**p) | {"shape": own}


def _hair(ctx, v):
    try:
        spec = json.loads(v["piece"])
        center = [float(x) for x in json.loads(v["center"])]
        sheets, locks = spec.get("sheets", [spec] if "lines" in spec else []), spec.get("locks", [])
        whole = [p for p in spec.get("panels", []) if p.get("whole")]
        sheets = sheets + [_panel(p) for p in spec.get("panels", []) if not p.get("whole")]
        if len(center) != 3 or not sheets + locks + whole or len(sheets) > 12 or len(locks) > 120:
            raise ValueError
        if sum(len(s["clumps"]) for s in sheets) > 80:
            raise ValueError
    except (ValueError, TypeError, KeyError):
        raise ValueError(
            'piece 是 {"panels": [...]}、{"locks": [...]} 或 {"lines", "clumps"}；最多 12 片、80 个尖、120 根；center 是 [x,y,z]'
        ) from None
    allowed = {"rows", "ridge", "sink", "thickness", "crest"}
    shape = {
        k: x
        for k, x in spec.items()
        if k not in ("sheets", "panels", "locks", "lines", "clumps", "weld", "seams")
    }
    if set(shape) - allowed:
        raise ValueError(f"不认识的字段：{sorted(set(shape) - allowed)}；可用 {sorted(allowed)}")
    if v["stage"] == "form":
        if not spec.get("panels"):
            raise ValueError("form 只出整片的大形，要用 panels；单根的 locks 和手画的 lines 从 cut 开始")
        sheets, locks, whole = [], [], spec["panels"]
    built = [
        hair.piece(s["lines"], s["clumps"], center=center, seams=s.get("seams"), **shape | s.get("shape", {}))
        for s in sheets
    ]
    built += [
        hair.plate(p["guides"], center=center, thickness=p.get("thickness", shape.get("thickness", 0.06)))
        for p in whole
    ]
    for k in locks:
        own = {"rows": 16, "ridge": 0.2, "sink": 0.12, "thickness": 0.05, "crest": 0.0}
        own |= {n: x for n, x in (shape | k).items() if n in own}
        sheet = hair.lock(center, **{n: x for n, x in k.items() if n not in own and n != "id"})
        built.append(hair.piece(sheet["lines"], sheet["clumps"], center=center, **own))
    if not built:
        return Result(True, f"{v['name']}：大形阶段没有它的事", {})
    collection = bpy.data.collections.get(v["collection"]) or bpy.data.collections.new(v["collection"])
    if collection.name not in ctx.scene.collection.children:
        ctx.scene.collection.children.link(collection)
    curve = bpy.data.curves.new(f"{v['name']}.Lines", "CURVE")
    curve.dimensions = "3D"
    for *_, edges in built:
        for path in (side for pair in edges for side in pair):
            line = curve.splines.new("POLY")
            line.points.add(len(path) - 1)
            for point, at in zip(line.points, path, strict=True):
                point.co = (*at, 1)
    lines = _put(ctx, collection, f"{v['name']}.Lines", curve)
    lines.hide_render = True
    outputs = {"lines": lines.name, "pieces": [m for _, _, _, m, _ in built]}
    if v["stage"] == "lines":
        return Result(True, f"{v['name']}：边线 {len(curve.splines)} 条", outputs)
    verts, faces, creases = [], [], {}
    for sheet_verts, sheet_faces, sheet_creases, *_ in built:
        base = len(verts)
        verts += [tuple(p) for p in sheet_verts]
        faces += [tuple(i + base for i in f) for f in sheet_faces]
        creases |= {(a + base, b + base): c for (a, b), c in sheet_creases.items()}
    mesh = bpy.data.meshes.new(v["name"])
    mesh.from_pydata(verts, [], faces)
    work = bmesh.new()
    try:
        work.from_mesh(mesh)
        layer = work.edges.layers.float.new("crease_edge")
        work.edges.ensure_lookup_table()
        for edge in work.edges:
            edge[layer] = creases.get(tuple(sorted(x.index for x in edge.verts)), 0.0)
        if len(sheets) > 1 and spec.get("weld", "panels" not in spec):
            _join_roots(work)
        bmesh.ops.recalc_face_normals(work, faces=work.faces)
        work.to_mesh(mesh)
    finally:
        work.free()
    obj = _put(ctx, collection, v["name"], mesh)
    if v["stage"] == "mesh":
        mesh.shade_smooth()
        add_subdivision(obj)
    outputs |= {"object": obj.name, "faces": len(mesh.polygons), "line_error": _line_error(ctx, obj, built)}
    return Result(True, f"{obj.name}：一件，{len(mesh.polygons)} 面", outputs)


def _join_roots(work):
    """Weld sheets whose roots lie on the same line: drop the two walls that face each other there."""
    seen = {}
    for face in work.faces:
        seen.setdefault(tuple(round(x, 4) for x in face.calc_center_median()), []).append(face)
    walls = [f for group in seen.values() if len(group) == 2 for f in group]
    if not walls:
        raise ValueError("两片的发根没有落在同一条线上，焊不成一件")
    verts = list({x for f in walls for x in f.verts})
    bmesh.ops.delete(work, geom=walls, context="FACES")
    bmesh.ops.remove_doubles(work, verts=[x for x in verts if x.is_valid], dist=1e-4)


def _line_error(ctx, obj, built):
    """How far the subdivided surface ends up from the drawn lines, as a share of the piece's height."""
    ctx.view_layer.update()
    evaluated = obj.evaluated_get(ctx.evaluated_depsgraph_get())
    points = np.vstack([side for *_, edges in built for pair in edges for side in pair])
    gaps = [(evaluated.closest_point_on_mesh(p)[1] - Vector(p)).length for p in points]
    tall = float(np.ptp(points[:, 2]))
    return {"mean": round(float(np.mean(gaps)) / tall, 4), "max": round(float(np.max(gaps)) / tall, 4)}


def _cage(obj):
    """The mesh subdivision receives: every modifier before the first SUBSURF, evaluated."""
    hidden = []
    seen = False
    for modifier in obj.modifiers:
        seen = seen or modifier.type in ("SUBSURF", "MULTIRES")
        if seen and modifier.show_viewport:
            modifier.show_viewport = False
            hidden.append(modifier)
    try:
        graph = bpy.context.evaluated_depsgraph_get()
        return bpy.data.meshes.new_from_object(obj.evaluated_get(graph), depsgraph=graph)
    finally:
        for modifier in hidden:
            modifier.show_viewport = True


def _smooth(cage, levels):
    obj = bpy.data.objects.new("mrelay_limit", cage)
    bpy.context.scene.collection.objects.link(obj)
    try:
        add_subdivision(obj, levels)
        graph = bpy.context.evaluated_depsgraph_get()
        return bpy.data.meshes.new_from_object(obj.evaluated_get(graph), depsgraph=graph)
    finally:
        bpy.data.objects.remove(obj)


def inspect(obj, levels=2, closed=True):
    issues = []
    cage = _cage(obj)
    limit = None
    work = bmesh.new()
    try:
        work.from_mesh(cage)
        work.normal_update()

        def report(code, elements, fix):
            if elements:
                issues.append(
                    {
                        "code": code,
                        "count": len(elements),
                        "samples": [e.index for e in elements[:8]],
                        "fix": fix,
                    }
                )

        faces = list(work.faces)
        poles = {n: sum(len(x.link_edges) == n for x in work.verts) for n in (3, 5)}
        report(
            "ngon",
            [f for f in faces if len(f.verts) > 4],
            "改成四边面：端盖用 mesh.fill_grid，平面用 mesh.poke 后重连",
        )
        report(
            "triangle",
            [f for f in faces if len(f.verts) == 3],
            "mesh.tris_convert_to_quads，剩余的手动改布线",
        )
        report(
            "nonmanifold", [e for e in work.edges if len(e.link_faces) > 2], "一条边只能连两个面，删掉内部面"
        )
        report("loose", [x for x in work.verts if not x.link_faces], "mesh.delete_loose")
        if closed:
            report(
                "boundary",
                [e for e in work.edges if len(e.link_faces) == 1],
                "封口，或确认是开放布片后设 closed=false",
            )
        report(
            "pole",
            [x for x in work.verts if len(x.link_edges) > 6],
            "超过 6 条边的点细分后会起皱，移到平坦处或拆开",
        )
        layer = work.edges.layers.float.get("crease_edge")
        creases = [e[layer] for e in work.edges] if layer else [0.0] * len(work.edges)
        report(
            "sharp_without_crease",
            [e for e, c in zip(work.edges, creases, strict=True) if not e.smooth and c == 0],
            "只标了锐边，细分后仍会变圆。用 crease 步骤设折痕，或加保护边",
        )
        volume = abs(work.calc_volume()) if closed else 0.0
        limit = _smooth(cage, levels)
        count = len(limit.polygons)
        areas = np.empty(count, np.float32)
        limit.polygons.foreach_get("area", areas)
        size = max(max(obj.dimensions), 1e-9)
        pinched = np.flatnonzero(areas < (size * 1e-6) ** 2)
        if len(pinched):
            fix = "细分后有面积为零的面，检查重合点和过密的折痕"
            issues.append(
                {"code": "pinch", "count": len(pinched), "samples": pinched[:8].tolist(), "fix": fix}
            )
        smooth = bmesh.new()
        try:
            smooth.from_mesh(limit)
            kept = abs(smooth.calc_volume()) / volume if volume > 1e-12 else 1.0
        finally:
            smooth.free()
        return {
            "object": obj.name, "passed": not issues, "faces": len(faces), "subdivided_faces": count,
            "quads": round(sum(len(f.verts) == 4 for f in faces) / max(1, len(faces)), 4),
            "poles": {"3": poles[3], "5": poles[5]},
            "creased_edges": {"hard": sum(c >= 0.999 for c in creases), "semi": sum(0 < c < 0.999 for c in creases)},
            "volume_kept": round(kept, 3),
            "has_modifier": any(m.type in ("SUBSURF", "MULTIRES") for m in obj.modifiers),
            "note": "" if kept > 0.6 else "细分后明显缩小：需要保持硬朗的边加 crease 或保护边",
            "issues": issues,
        }  # fmt: skip
    finally:
        work.free()
        bpy.data.meshes.remove(cage)
        if limit is not None:
            bpy.data.meshes.remove(limit)


def _check(ctx, v):
    ctx.view_layer.update()
    names = json.loads(v["names"])
    objects = [ctx.view_layer.objects.get(n) for n in names]
    absent = [n for n, o in zip(names, objects, strict=True) if o is None or o.type != "MESH"]
    if absent or not names:
        raise ValueError(f"不是当前视图层里的网格：{absent}")
    reports = [inspect(o, v["levels"], v["closed"]) for o in objects]
    failed = [r["object"] for r in reports if not r["passed"]]
    message = "可以细分" if not failed else f"{len(failed)} 件不能直接细分：{'、'.join(failed[:6])}"
    return Result(True, message, {"passed": not failed, "reports": reports})


def _figures(mask):
    """One mask per connected figure, left to right. Loose bits join the figure whose box is nearest."""
    runs, parent = [], []

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    above: list[int] = []
    for y in range(mask.shape[0]):
        edges = np.flatnonzero(np.diff(np.r_[False, mask[y], False].astype(np.int8)))
        row = []
        for x0, x1 in edges.reshape(-1, 2).tolist():
            parent.append(len(runs))
            runs.append((y, x0, x1))
            row.append(len(runs) - 1)
            for k in above:
                if runs[k][1] <= x1 and runs[k][2] >= x0:
                    parent[root(k)] = root(row[-1])
        above = row
    groups: dict[int, list] = {}
    for index, run in enumerate(runs):
        groups.setdefault(root(index), []).append(run)
    blobs = sorted(groups.values(), key=lambda g: -sum(b - a for _, a, b in g))
    if not blobs:
        raise ValueError("图中没有找到主体，背景需要是纯色或透明")
    total = [sum(b - a for _, a, b in g) for g in blobs]
    main = [list(g) for g, size in zip(blobs, total, strict=True) if size > total[0] * 0.2]
    boxes = [(min(r[1] for r in g), max(r[2] for r in g)) for g in main]
    for blob in blobs[len(main) :]:
        x = (blob[0][1] + blob[0][2]) / 2
        gaps = [max(a - x, x - b, 0) for a, b in boxes]
        if min(gaps) < mask.shape[1] * 0.03:
            main[gaps.index(min(gaps))].extend(blob)
    out = []
    for group in sorted(main, key=lambda g: min(r[1] for r in g)):
        figure = np.zeros_like(mask)
        for y, x0, x1 in group:
            figure[y, x0:x1] = True
        out.append(figure)
    return out


def _reference(ctx, v):
    path = project_path(v["path"], prefs.project_root())
    image = bpy.data.images.load(str(path), check_existing=True)
    width, height = image.size
    mask = _subject(_pixels(image), v["threshold"])
    names = [n.strip() for n in v["views"].split(",")]
    figures = _figures(mask)
    if len(figures) != len(names) or not set(names) <= set(VIEWS):
        raise ValueError(f"图中找到 {len(figures)} 个主体，views 需要按从左到右给出同样数量，可用 {VIEWS}")
    image.pack()
    views, tallest = {}, 0
    for name, figure in zip(names, figures, strict=True):
        columns, rows = np.flatnonzero(figure.any(axis=0)), np.flatnonzero(figure.any(axis=1))
        x0, x1 = int(columns[0]), int(columns[-1]) + 1
        y0, y1 = int(rows[0]), int(rows[-1]) + 1
        views[name] = {"box": [x0, y0, x1, y1]}
        tallest = max(tallest, y1 - y0)
    scale = v["height"] / tallest
    old = bpy.data.collections.get("Reference")
    if old:
        for guide in list(old.objects):
            bpy.data.objects.remove(guide)
        bpy.data.collections.remove(old)
    collection = bpy.data.collections.new("Reference")
    ctx.scene.collection.children.link(collection)
    turn = {"front": 0.0, "right": math.pi / 2, "back": math.pi, "left": -math.pi / 2}
    for (name, view), figure in zip(views.items(), figures, strict=True):
        x0, y0, x1, y1 = view["box"]
        part = figure[y0:y1, x0:x1]
        filled = np.flatnonzero(part[int((y1 - y0) * 0.97) :].any(axis=0))
        center = float(filled.mean()) if len(filled) else (x1 - x0) / 2
        profile = []
        for percent in range(100, -1, -5):
            row = part[min(y1 - y0 - 1, round((y1 - y0 - 1) * (1 - percent / 100)))]
            hits = np.flatnonzero(row)
            if len(hits):
                profile.append(
                    [
                        round(percent / 100 * v["height"], 4),
                        round((hits[0] - center) * scale, 4),
                        round((hits[-1] - center) * scale, 4),
                    ]
                )
        view |= {"center_px": round(x0 + center, 1), "profile": profile}
        guide = bpy.data.objects.new(f"Reference {name}", None)
        collection.objects.link(guide)
        guide.empty_display_type, guide.data = "IMAGE", image
        guide.empty_display_size = max(width, height) * scale
        guide.empty_image_side, guide.empty_image_depth = "FRONT", "BACK"
        guide.show_empty_image_perspective, guide.hide_select, guide.hide_render = False, True, True
        guide.rotation_euler = (math.pi / 2, 0, turn[name])
        shift, rise = (width / 2 - x0 - center) * scale, (y1 - height / 2) * scale
        guide.location = (shift * math.cos(turn[name]), shift * math.sin(turn[name]), rise)
    collection["sheet"] = json.dumps(
        {"image": image.name, "views": views, "scale": scale, "threshold": v["threshold"]}
    )
    return Result(
        True, f"已摆好 {len(views)} 个视图，全高 {v['height']} m",
        {"image": image.name, "size": [width, height], "units_per_pixel": round(scale, 7), "views": views,
         "profile_columns": ["height", "left", "right"]},
    )  # fmt: skip


def _pixels(image):
    width, height = image.size
    data = np.empty(width * height * 4, np.float32)
    image.pixels.foreach_get(data)
    return data.reshape(height, width, 4)[::-1]


def _subject(pixels, threshold):
    edge = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
    return np.abs(pixels - np.median(edge, axis=0)).max(axis=2) > threshold


def _silhouette(triangles, shape):
    """Cover each triangle (in pixels) with samples closer together than a pixel."""
    out = np.zeros(shape, bool)
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    longest = np.max([np.hypot(*(p - q).T) for p, q in ((a, b), (b, c), (c, a))], axis=0)
    counts = np.minimum(np.exp2(np.ceil(np.log2(np.maximum(longest / 0.7, 1)))), 2048).astype(int)
    for n in np.unique(counts):
        u, w = np.meshgrid(np.arange(n + 1) / n, np.arange(n + 1) / n)
        keep = u + w <= 1 + 1e-9
        u, w = u[keep], w[keep]
        chosen = np.flatnonzero(counts == n)
        for part in np.array_split(chosen, max(1, len(chosen) * len(u) // 2_000_000 + 1)):
            spots = (
                a[part, None]
                + (b - a)[part, None] * u[None, :, None]
                + (c - a)[part, None] * w[None, :, None]
            )
            x, y = spots.reshape(-1, 2).astype(int).T
            inside = (x >= 0) & (y >= 0) & (x < shape[1]) & (y < shape[0])
            out[y[inside], x[inside]] = True
    return out


def _triangles(objects):
    graph = bpy.context.evaluated_depsgraph_get()
    parts = []
    for obj in objects:
        evaluated = obj.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        if mesh is None:
            continue
        mesh.calc_loop_triangles()
        verts = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", verts)
        index = np.empty(len(mesh.loop_triangles) * 3, np.int32)
        mesh.loop_triangles.foreach_get("vertices", index)
        matrix = np.array(obj.matrix_world)
        world = verts.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
        parts.append(world[index].reshape(-1, 3, 3))
        evaluated.to_mesh_clear()
    if not parts:
        raise ValueError("没有可以比较的网格")
    return np.concatenate(parts)


def _compare(ctx, v):
    holder = bpy.data.collections.get("Reference")
    if holder is None or "sheet" not in holder:
        raise ValueError("先用 character.reference 载入设定图")
    ctx.view_layer.update()
    names = json.loads(v["names"])
    objects = [
        o
        for o in ctx.view_layer.objects
        if o.type in ("MESH", "CURVE") and (o.name in names or not names) and not o.hide_render
    ]
    sheet = json.loads(holder["sheet"])
    image = bpy.data.images[sheet["image"]]
    pixels = _pixels(image)
    figures = _figures(_subject(pixels, sheet["threshold"]))
    corners = _triangles(objects)
    axes = {"front": (0, 1), "back": (0, -1), "right": (1, 1), "left": (1, -1)}
    report, strips = {}, []
    for (name, view), figure in zip(sheet["views"].items(), figures, strict=True):
        axis, sign = axes[name]
        floor, scale = view["box"][3], sheet["scale"]
        flat = np.stack(
            [corners[..., axis] * sign / scale + view["center_px"], floor - corners[..., 2] / scale], axis=-1
        )
        model = _silhouette(flat, figure.shape)
        both, either = (model & figure).sum(), (model | figure).sum()
        bands = []
        x0, y0, _x1, y1 = view["box"]
        for percent in range(95, 0, -10):
            y = min(y1 - 1, round(y1 - (y1 - y0) * percent / 100))
            wanted, got = np.flatnonzero(figure[y]), np.flatnonzero(model[y])
            if len(wanted):
                edge = [round((q - view["center_px"]) * scale, 3) for q in (wanted[0], wanted[-1])]
                mine = (
                    [round((q - view["center_px"]) * scale, 3) for q in (got[0], got[-1])]
                    if len(got)
                    else None
                )
                bands.append([round((floor - y) * scale, 3), edge, mine])
        report[name] = {"iou": round(float(both / either), 3), "bands": bands}
        paint = np.ones((*figure.shape, 3), np.float32)
        paint[model & figure], paint[figure & ~model], paint[model & ~figure] = (
            (0.55, 0.55, 0.55),
            (0.85, 0.15, 0.1),
            (0.1, 0.5, 0.9),
        )
        cut = slice(max(0, x0 - 15), min(figure.shape[1], view["box"][2] + 15))
        strips.append(paint[max(0, y0 - 15) : y1 + 15, cut])
    tall = max(s.shape[0] for s in strips)
    canvas = np.concatenate(
        [np.pad(s, ((tall - s.shape[0], 0), (0, 0), (0, 0)), constant_values=1) for s in strips], axis=1
    )
    relative = Path(".mrelay") / "renders" / f"compare-{uuid4().hex[:8]}.png"
    target = prefs.project_root() / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    picture = bpy.data.images.new("mrelay_compare", canvas.shape[1], canvas.shape[0])
    try:
        rgba = np.concatenate([canvas, np.ones((*canvas.shape[:2], 1), np.float32)], axis=2)[::-1]
        picture.pixels.foreach_set(rgba.astype(np.float32).ravel())
        picture.filepath_raw, picture.file_format = str(target), "PNG"
        picture.save()
    finally:
        bpy.data.images.remove(picture)
    message = "轮廓重合 " + "，".join(f"{k} {r['iou']:.0%}" for k, r in report.items())
    return Result(
        True,
        message,
        {"views": report, "band_columns": ["height", "sheet", "model"], "path": relative.as_posix()},
    )


def _picture(rgb, target=None):
    """Save rows of 0..1 rgb, top first, as PNG: under .mrelay/renders, returning the project path, or to `target`."""
    relative = Path(".mrelay") / "renders" / f"lines-{uuid4().hex[:8]}.png"
    target = target or prefs.project_root() / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    picture = bpy.data.images.new("mrelay_lines", rgb.shape[1], rgb.shape[0])
    try:
        rgba = np.concatenate([rgb, np.ones((*rgb.shape[:2], 1))], axis=2)[::-1]
        picture.pixels.foreach_set(rgba.astype(np.float32).ravel())
        picture.filepath_raw, picture.file_format = str(target), "PNG"
        picture.save()
    finally:
        bpy.data.images.remove(picture)
    return relative.as_posix()


def _trace(ctx, v):
    root = prefs.project_root()
    try:
        sheet = json.loads(v["lines"])
        views, table = sheet["views"], sheet["lines"]
        unit, ground = float(sheet["unit"]), float(sheet["ground"])
        if not table or len(table) > 200 or not set(views) <= set(VIEWS) or unit <= 0:
            raise ValueError
        for line in table.values():
            if line["view"] not in views or not 2 <= len(line["at"]) <= 200:
                raise ValueError
    except (ValueError, TypeError, KeyError, AttributeError):
        raise ValueError(
            'lines 是 {"unit": 每像素多长, "ground": 脚底那行, "views": {"front": 中线那列}, '
            '"lines": {名字: {"view", "at": [[x,y], ...], "closed"?, "map"?: "ink|edge"}}}'
        ) from None
    image = bpy.data.images.load(str(project_path(v["path"], root)), check_existing=False)
    try:
        rgb = _pixels(image)[..., :3].astype(float)
    finally:
        bpy.data.images.remove(image)
    lines, weak = trace.run(rgb, table)
    out = project_path(v["out"], root)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {"sheet": v["path"], "unit": unit, "ground": ground, "views": views, "lines": lines}
    out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    drawn, (x0, y0) = trace.overlay(rgb, lines.values())
    return Result(
        True,
        f"描了 {len(lines)} 条线，{len(weak)} 条要看一眼",
        {
            "out": v["out"],
            "weak": weak,
            "picture": _picture(drawn),
            "picture_corner": [x0, y0],
            "zoom": trace.ZOOM,
        },
    )


def _seen(objects, view, sheet, box):
    """What the camera sees at every pixel of the box: object number, depth and normal. Works without a GPU."""
    axis, sign, depth, toward = {"front": (0, 1, 1, 1), "back": (0, -1, 1, -1), "right": (1, 1, 0, -1), "left": (1, -1, 0, 1)}[view]  # fmt: skip
    parts = [_triangles([o]) for o in objects]
    corners = np.concatenate(parts)
    owner = np.repeat(np.arange(len(parts)), [len(p) for p in parts])
    tree = BVHTree.FromPolygons(
        [tuple(p) for p in corners.reshape(-1, 3)], [(i, i + 1, i + 2) for i in range(0, 3 * len(corners), 3)]
    )
    x0, y0, x1, y1 = box
    unit, middle = sheet["unit"], sheet["views"][view]
    start = (corners[..., depth] * toward).min() - 1
    way = Vector((0, 0, 0))
    way[depth] = toward
    ids = np.full((y1 - y0, x1 - x0), -1)
    deep = np.full(ids.shape, 1e3)
    normal = np.zeros((*ids.shape, 3))
    at = Vector((0, 0, 0))
    at[depth] = start * toward
    for row in range(y1 - y0):
        at.z = (sheet["ground"] - y0 - row) * unit
        for column in range(x1 - x0):
            at[axis] = (x0 + column + 0.5 - middle) * unit * sign
            _, n, index, far = tree.ray_cast(at, way)
            if index is not None:
                ids[row, column], deep[row, column] = owner[index], far
                normal[row, column] = n if n[depth] * toward < 0 else -n
    return ids, deep, normal


BORDERS = np.array([(0.9, 0.12, 0.12), (0.08, 0.43, 0.94), (0, 0.6, 0.3), (0.94, 0.55, 0), (0.6, 0.16, 0.78), (0, 0.65, 0.72), (0.5, 0.5, 0), (1, 0.24, 0.62)])  # fmt: skip


def _hair_check(ctx, v):
    root = prefs.project_root()
    sheet = json.loads(project_path(v["lines"], root).read_text(encoding="utf-8"))
    if not {"unit", "ground", "views"} <= set(sheet):
        raise ValueError("lines 要用 character.trace 写出的文件")
    ctx.view_layer.update()
    pieces = [
        o
        for o in ctx.view_layer.objects
        if o.type == "MESH" and o.name.startswith("Hair.") and not o.hide_render
    ]
    skull = ctx.view_layer.objects.get(v["head"])
    if not pieces or skull is None:
        raise ValueError(f"场景里要有 Hair.* 和 {v['head']}")
    views = dict(sheet["views"]) | json.loads(v["middle"])
    if v["view"] not in views:
        raise ValueError(f"不知道 {v['view']} 视图的中线在哪列，用 middle 给出，已有 {sorted(views)}")
    try:
        box = [int(x) for x in json.loads(v["box"])]
        x0, y0, x1, y1 = box
    except (ValueError, TypeError):
        raise ValueError("box 是原图上的 [左, 上, 右, 下]，像素") from None
    zoom = v["zoom"]
    if x1 <= x0 or y1 <= y0 or (x1 - x0) * (y1 - y0) * zoom**2 > 1_500_000:
        raise ValueError("框太大或是空的；放大看一处，一次最多 150 万像素")
    image = bpy.data.images.load(str(project_path(v["sheet"], root)), check_existing=False)
    try:
        rgb = _pixels(image)[..., :3].astype(float)
    finally:
        bpy.data.images.remove(image)
    fine = {
        "unit": sheet["unit"] / zoom,
        "ground": sheet["ground"] * zoom,
        "views": {k: x * zoom for k, x in views.items()},
    }
    others = [
        o
        for o in ctx.view_layer.objects
        if o.type == "MESH" and o is not skull and o not in pieces and not o.hide_render
    ]
    ids, _, _ = _seen([*pieces, skull, *others], v["view"], fine, [x * zoom for x in box])
    paper = np.ones(((y1 - y0), (x1 - x0), 3))
    rows = slice(max(y0, 0), min(y1, rgb.shape[0]))
    columns = slice(max(x0, 0), min(x1, rgb.shape[1]))
    paper[rows.start - y0 : rows.stop - y0, columns.start - x0 : columns.stop - x0] = rgb[rows, columns]
    paper = np.repeat(np.repeat(paper.mean(2, keepdims=True), zoom, 0), zoom, 1) * 0.55 + 0.45
    paper = np.repeat(paper, 3, 2) if paper.shape[2] == 1 else paper
    colors = np.vstack([BORDERS[np.arange(len(pieces)) % len(BORDERS)], [[0, 0, 0]]])
    seen = ids >= 0
    hair = seen & (ids < len(pieces))
    paper[hair] = paper[hair] * 0.8 + colors[ids[hair]] * 0.2
    border = np.zeros(ids.shape, bool)
    border[1:] |= ids[1:] != ids[:-1]
    border[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    paper[border] = colors[np.where(ids[border] >= 0, np.minimum(ids[border], len(pieces)), len(pieces))]

    behind = _seen(
        [*pieces, skull], "back", {**sheet, "views": {**views, "back": 0}}, _head_box(skull, sheet)
    )[0]
    bare = float((behind == len(pieces)).sum() / max((behind >= 0).sum(), 1))
    solid = _triangles([skull]).reshape(-1, 3)  # world space, like the hair
    tree = BVHTree.FromPolygons(
        [tuple(p) for p in solid], [(i, i + 1, i + 2) for i in range(0, len(solid), 3)]
    )
    tall = np.ptp(solid[:, 2])
    inside, wrong = {}, []
    for obj in pieces:
        deepest = 0.0
        for corner in np.unique(_triangles([obj]).reshape(-1, 3).round(4), axis=0):
            spot, out, _, far = tree.find_nearest(Vector(corner))
            if spot is not None and (Vector(corner) - spot).dot(out) < 0:
                deepest = max(deepest, far)
        inside[obj.name] = round(float(deepest / tall), 3)
    faces = sum(2 * len(o.data.polygons) for o in pieces)
    if bare > 0.002:
        wrong.append(f"后面看得到头皮，占 {bare:.1%}；补一层贴头皮的底")
    if deep := [n for n, x in inside.items() if x > 0.05]:
        wrong.append(f"插进头里超过头高的 5%：{'、'.join(deep)}")
    if faces > 40_000:
        wrong.append(f"笼子 {faces} 三角，超过 4 万；减排数，不要靠细分前的面做圆")
    return Result(
        True,
        "没有明显的错，看图" if not wrong else "；".join(wrong),
        {
            "wrong": wrong,
            "bare": round(bare, 4),
            "inside": inside,
            "triangles": faces,
            "colors": {o.name: [round(float(c), 2) for c in colors[i]] for i, o in enumerate(pieces)},
            "picture": _picture(paper),
        },
    )


def _head_box(skull, sheet):
    points = np.array([skull.matrix_world @ Vector(c) for c in skull.bound_box])
    lo, hi = points.min(0), points.max(0)
    wide = max(abs(lo[0]), abs(hi[0]))
    return [
        int(-wide / sheet["unit"]), int(sheet["ground"] - hi[2] / sheet["unit"]),
        int(wide / sheet["unit"]) + 1, int(sheet["ground"] - lo[2] / sheet["unit"]) + 1,
    ]  # fmt: skip


def _match(ctx, v):
    sheet = json.loads(project_path(v["lines"], prefs.project_root()).read_text(encoding="utf-8"))
    if not {"unit", "ground", "views", "lines"} <= set(sheet):
        raise ValueError("lines 要用 character.trace 写出的文件")
    wanted = json.loads(v["names"])
    ctx.view_layer.update()
    objects = [
        o for o in ctx.view_layer.objects
        if o.type == "MESH" and not o.hide_render and (not wanted or o.name in wanted)
    ]  # fmt: skip
    if not objects:
        raise ValueError("没有可以比较的网格")
    report, panes = {}, []
    chosen = [n.strip() for n in v["views"].split(",")]
    if not set(chosen) <= set(sheet["views"]):
        raise ValueError(f"描线里只有 {sorted(sheet['views'])} 视图")
    for view in chosen:
        lines = {k: x for k, x in sheet["lines"].items() if x["view"] == view}
        if not lines:
            continue
        points = np.vstack([x["points"] for x in lines.values()])
        box = [int(x) for x in (*(points.min(0) - 12), *(points.max(0) + 13))]
        if (box[2] - box[0]) * (box[3] - box[1]) > 1_500_000:
            raise ValueError(f"{view} 视图的描线范围太大，先把设定图缩小再描")
        ids, deep, normal = _seen(objects, view, sheet, box)
        edges, drawn = trace.model_lines(ids, deep / sheet["unit"], normal)
        edges = edges + box[:2]
        for name, line in lines.items():
            off = trace.gap(trace.dense(line["points"], line.get("closed")), edges)
            report[name] = {
                "mean": round(float(off.mean()), 2),
                "p90": round(float(np.quantile(off, 0.9)), 2),
            }
        shifted = [{**x, "points": (np.asarray(x["points"]) - box[:2]).tolist()} for x in lines.values()]
        panes.append(trace.overlay(drawn, shifted, crop=False)[0])
    if not report:
        raise ValueError(f"{v['views']} 视图没有描线")
    order = sorted(report, key=lambda k: -report[k]["p90"])
    tall = max(p.shape[0] for p in panes)
    canvas = np.concatenate(
        [np.pad(p, ((0, tall - p.shape[0]), (0, 0), (0, 0)), constant_values=1) for p in panes], axis=1
    )
    mean = float(np.mean([r["mean"] for r in report.values()]))
    return Result(
        True,
        f"{len(report)} 条线平均差 {mean:.1f} 像素，最差 {order[0]}（{report[order[0]]['p90']} 像素）",
        {"mean": round(mean, 2), "lines": {k: report[k] for k in order}, "picture": _picture(canvas)},
    )


REGISTRY.add(
    Operation(
        id="character.trace",
        label="描线拆图",
        description="Trace a character sheet part by part. Give 5-15 anchors per line in sheet pixels (read them off a "
        "gridded close-up); the line snaps to the ink between them. Name lines by part: face.jaw, lash.L, fringe.a. "
        "Look at the picture and at `weak` (left the ink or jumped to a neighbour line), fix those anchors, repeat. "
        "Then build edges from the traced points instead of guessing them.",
        params=(
            Param("path", "path", "项目内的设定图", required=True),
            Param("lines", "str", "单位、中线、脚底和每条线的锚点", required=True),
            Param("out", "path", "写到哪", default="lines.json"),
        ),
        run=_trace,
        effect="writes_files",
    )
)
REGISTRY.add(
    Operation(
        id="character.match",
        label="对图打分",
        description="How far the model's visible lines are from the traced ones, per line, in sheet pixels, worst first, "
        "with a clay picture under the lines. No GPU, no colors. The number is the distance to the nearest model line, so "
        "check the picture too. Hide or leave out parts that cover the ones you compare.",
        params=(
            Param("lines", "path", "character.trace 写出的文件", default="lines.json"),
            Param("names", "str", '只比较这些物体，如 ["Doll.Head"]', default="[]"),
            Param("views", "str", "对哪些视图；侧面图常画得不准，只作参考", default="front"),
        ),
        run=_match,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="character.hair_check",
        label="头发对图",
        description="Lay the hair over the sheet, half transparent and enlarged, one color per piece: a side by side picture "
        "hides offsets, this shows them. Look at one spot at a time (box), from the front, both sides and the back. Also "
        "measures bare scalp from behind, how deep pieces sink into the head, and the triangles of the cage.",
        params=(
            Param("sheet", "path", "设定图", required=True),
            Param("lines", "path", "character.trace 写出的文件，提供比例和中线", default="lines.json"),
            Param("view", "enum", "哪个视图", default="front", choices=tuple(VIEWS)),
            Param("box", "str", "放大看的框，原图像素 [左,上,右,下]", required=True),
            Param(
                "middle",
                "str",
                '描线文件里没有的视图，补它的中线那列，如 {"back":1262,"left":1782}',
                default="{}",
            ),
            Param("zoom", "int", "放大几倍", default=3, min=1, max=6),
            Param("head", "str", "头的物体名", default="Doll.Head"),
        ),
        run=_hair_check,
        undo=False,
        effect="writes_files",
    )
)
REGISTRY.add(
    Operation(
        id="character.plate",
        label="贴面片",
        description="One thin piece that lies on the face: lashes, brows, lid lines. Give the front view outline as a top "
        "and a low line; flicks and wings are spurs extruded from its own edges, so it stays one mesh. It is laid on the "
        "surface, thickened and subdivided, and carries a `Lid` weight for binding. Never add flicks as separate objects.",
        params=(
            Param("name", "str", "名称", required=True),
            Param("shape", "str", "正视图里的二维外形，单位同场景", required=True),
            Param("on", "str", '贴在哪些物体上，如 ["Doll.Head","Doll.Sclera.L"]', required=True),
            Param("thickness", "float", "厚度", default=0.005, min=0.0001, max=10),
            Param("gap", "float", "离表面多远", default=0.0005, min=0, max=10),
            Param("color", "str", "颜色 [r,g,b]", default="[0.04,0.01,0.02]"),
            Param("mirror", "bool", "左右各一件", default=True),
        ),
        run=_plate,
    )
)
REGISTRY.add(
    Operation(
        id="character.base",
        label="娃娃素体",
        description="Load the project's own doll base (chibi, BJD/GSC proportions): quad body with joint loops, head with "
        "eye and mouth loops, separate eyes and brows. Shape it to the sheet; never rebuild a body from primitives. "
        "Write the part breakdown before modeling anything on it (skill character-modeling).",
        params=(
            Param("height", "float", "不含头发的全高（米）", default=1.0, min=0.01, max=100),
            Param("face", "bool", "带上眼睛、眉睫和嘴", default=True),
        ),
        run=_base,
    )
)
_LABEL = Param("label", "str", "角色名，按配方生成时是资产名；直接搭的留空", default="")
_PRESET = Param("preset", "str", "现成体型：" + "、".join(_bodies()), default="")
_WANT = Param(
    "ratios",
    "str",
    '从参考图量出的比例，JSON，如 {"head_height":1.14,"waist":0.35}；写了的才改',
    default="{}",
)
REGISTRY.add(
    Operation(
        id="character.measure",
        label="量素体比例",
        description="The figure's proportions as ratios you can also read off a picture (head width is the unit), next to the "
        "reference's, worst first. Measure the reference before shaping anything; never judge proportions by eye.",
        params=(_PRESET, _WANT, _LABEL),
        run=_measure,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="character.proportion",
        label="按比例调素体",
        description="Bring the doll base to the reference's ratios: how many heads tall, head width and depth, legs, shoulder, "
        "chest, waist, hip, arms. Only points move, so topology, face loops, fingers and shape keys stay usable. One base, "
        "many characters. Do it before hair, clothes and rig.",
        params=(
            _PRESET,
            _WANT,
            Param("form", "str", "人体截面，如 tall；4 头身以上不要直接拉长 Q 版，要用它", default=""),
            Param("height", "float", "全高（米），0 是不变", default=0.0, min=0, max=100),
            _LABEL,
        ),
        run=_proportion,
    )
)
REGISTRY.add(
    Operation(
        id="character.survey",
        label="量参考模型",
        description="Read a finished character (.pmx with standard bones) in the project folder and return its body as numbers: "
        "ratios for character.proportion and leg sections. Nothing of the model enters the scene or the project's output.",
        params=(
            Param("file", "path", "项目里的 .pmx", required=True),
            Param("crown", "float", "颅顶高度占最高点的比例，戴帽或头发厚时填", default=0.0, min=0, max=1),
            Param("head_width", "float", "头宽 ÷ 头高，0 按 1/1.2 估", default=0.0, min=0, max=2),
        ),
        run=_survey,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="character.standard",
        label="布线对标准",
        description="Check the edge flow of Doll.Body: points round each limb, rows across each joint, hand density, share of quads, "
        "holes. `game` is the floor taken from a game model; `film` is the aim for our own bases. Passing is needed, not enough: "
        "look at the smoothed shape too.",
        params=(Param("level", "enum", "精度", default="film", choices=standard.LEVELS), _LABEL),
        run=_standard,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="character.library",
        label="本地资产库",
        description="List or load .blend assets from the project's references/ folder: finished bodies, clothes, hair. They stay on "
        "this machine and are never committed.",
        params=(Param("name", "str", "资产名，空则列出", default=""),),
        run=_library,
    )
)
REGISTRY.add(
    Operation(
        id="character.quads",
        label="模型转四边面",
        description="Bring a finished .pmx from the project folder in as editable quads: one object per material, welded, UV and "
        "texture kept, the author's edge flow recovered from the triangles. Check the author's terms before passing the result on.",
        params=(
            Param("file", "path", "项目里的 .pmx", required=True),
            Param("height", "float", "全高（米）", default=1.6, min=0.01, max=100),
            Param("label", "str", "名字，空则用文件名", default=""),
        ),
        run=_quads,
    )
)
REGISTRY.add(
    Operation(
        id="character.precision",
        label="动画或游戏精度",
        description="One topology, two outputs. `animation`: the quad cage with two levels of subdivision. `game`: separate "
        "Game.* meshes without modifiers, points moved onto the smooth surface so the shape does not shrink, shape keys kept. "
        "Do it when the model is approved; edit the cage, never the game meshes.",
        params=(
            Param("level", "enum", "精度", default="game", choices=("animation", "game")),
            Param("budget", "int", "游戏版三角面上限", default=20000, min=500, max=500000),
            _LABEL,
        ),
        run=_precision,
    )
)
REGISTRY.add(
    Operation(
        id="character.reference",
        label="载入设定图",
        description="Load a character sheet from the project folder, split it into its figures, stand each view up at "
        "true scale behind the model, and return its silhouette: [height, left, right] every 5%. Plain or "
        "transparent background. A side view facing left in the picture is right (seen "
        "from +X is the character's left side); facing right is left.",
        params=(
            Param("path", "path", "项目目录内的图片", required=True),
            Param("views", "str", "从左到右的视图，逗号分隔", default="front,right,back"),
            Param("height", "float", "角色全高（米）", default=1.7, min=0.01, max=100),
            Param("threshold", "float", "与背景的最小差异", default=0.06, min=0.01, max=0.9),
        ),
        run=_reference,
    )
)
REGISTRY.add(
    Operation(
        id="model.subdiv_check",
        label="细分验收",
        description="Can these meshes be delivered as OpenSubdiv (Catmull-Clark) cages? Checks quads, manifold edges, "
        "poles, creases and the subdivided result, and returns how to fix each issue. Run before calling a "
        "character part done; model.gate covers triangles, UVs and rig.",
        params=(
            Param("names", "str", "对象名，JSON 数组文本", required=True),
            Param("levels", "int", "检查用的细分级数", default=2, min=1, max=4),
            Param("closed", "bool", "要求封闭；布片设为 false", default=True),
        ),
        run=_check,
        undo=False,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="character.compare",
        label="对照设定图",
        description="Compare the model's silhouette with every view of the loaded sheet. Returns overlap, and left/right "
        "edges by height for sheet and model, plus a picture: grey matches, red is missing, blue sticks out.",
        params=(Param("names", "str", "只比较这些对象，JSON 数组文本；[] 为全部", default="[]"),),
        run=_compare,
        undo=False,
        effect="writes_files",
    )
)
REGISTRY.add(
    Operation(
        id="character.hair",
        label="发片",
        description="One large hair piece: whole at the root, broken into points only toward the end. Give two or more flow lines "
        "and how the end parts; the operation cuts it. Work in this order: stage=form (uncut low-poly plate, fix the outline "
        "and volume against the sheet), stage=cut (the points, still no subdivision), stage=mesh (subdivision, last). "
        "Set single J ends and loose strands on with locks. Never build hair from strands alone. Same name replaces the piece.",
        params=(
            Param("name", "str", "发片名，例如 Hair.Front", required=True),
            Param(
                "piece",
                "str",
                '{"panels": [{"guides": 2+ flow lines root to hem [[x,y,z],...], left to right seen from outside, '
                '"groups": [3,4,3] = three branches with 3, 4 and 3 points, "deep" 0.55 where branches part, "shallow" 0.8 '
                'where points part, "uneven" 0..1, "flick" outward, "lean" to one side, "seed", "seams": {"3": [0.05, 1]} long '
                'seam at line 3, 1 the lock after it lies on top; or "tips" and "splits" by hand}], '
                '"locks": [{"path": center line, "width", "tips" 1..4, "fork" 0.62, "root" 0.4, "taper" 1.8}], '
                '"rows" 16, "ridge" 0.22, "crest" 0, "thickness" 0.1}; also {"lines", "clumps"} with every edge drawn',
                required=True,
            ),
            Param("center", "str", "头部中心 [x,y,z]，发片朝外的方向从这里算", required=True),
            Param(
                "stage",
                "enum",
                "lines 边线；form 整片大形；cut 切开，低面数；mesh 细分",
                default="mesh",
                choices=("lines", "form", "cut", "mesh"),
            ),
            Param("collection", "str", "放进哪个集合", default="Hair"),
        ),
        run=_hair,
    )
)
REGISTRY.add(
    Operation(
        id="character.hairstyle",
        label="整套发型",
        description="A finished set of hair pieces for the doll base (front, middle, side, back, under, loose), restyled by "
        "length, volume, curl and unevenness. Use it for variants or as a start; edit single pieces with character.hair.",
        params=(
            Param("style", "str", "发型", default="long_parted"),
            Param(
                "height", "float", "娃娃全高（米），和 character.base 一致", default=1.0, min=0.01, max=100
            ),
            Param("length", "float", "耳下长度倍数", default=1.0, min=0.15, max=1.4),
            Param("volume", "float", "蓬松度", default=1.0, min=0.97, max=1.3),
            Param("curl", "float", "发尾绕向，正数向后", default=0.0, min=-0.6, max=0.6),
            Param("uneven", "float", "发尾参差", default=0.0, min=0.0, max=1.5),
            Param("seed", "int", "参差的随机种子", default=0, min=0, max=999_999),
            Param("red", "float", "颜色", default=0.89, min=0.0, max=1.0),
            Param("green", "float", "颜色", default=0.22, min=0.0, max=1.0),
            Param("blue", "float", "颜色", default=0.04, min=0.0, max=1.0),
        ),
        run=_hairstyle,
    )
)
_CLOTH = (
    Param("name", "str", "衣服件名", required=True),
    Param("color", "str", "颜色 [r,g,b]", default="[0.8,0.75,0.7]"),
    Param("lining", "str", "里布颜色 [r,g,b]，空为同色", default=""),
    Param("trim", "float", "下摆镶边宽度，占长度的比例", default=0.0, min=0.0, max=0.5),
    Param("trim_color", "str", "镶边颜色 [r,g,b]", default="[0.75,0.45,0.1]"),
    Param("bones", "enum", "跟随哪组骨骼", default="torso", choices=tuple(GROUPS)),
)
REGISTRY.add(
    Operation(
        id="character.garment",
        label="衣服件",
        description="One piece of clothing as a closed quad shell around a path: skirt, sleeve, collar, belt, open panel. "
        'shape is JSON: {"points": [[x,y,z],...] waist to hem, "radii": [[across, front to back],...], "folds": 24 with '
        '"wave": [0,0.03,0.08] ripples the hem itself, "start"/"end" degrees (0 front, 90 left) leave a panel open, '
        '"hem": [[degrees, 0..1],...] cuts the lower edge, "rows", "sides", "thickness", "edge" crease}. Inner layers first.',
        params=(
            *_CLOTH,
            Param("shape", "str", "形状 JSON", required=True),
            Param("mirror", "bool", "左右各一件", default=False),
        ),
        run=_garment,
    )
)
REGISTRY.add(
    Operation(
        id="character.fitted",
        label="贴身衣物",
        description="Tight clothing (boots, stockings, bodice) taken from the body's own faces inside a world box and "
        "pushed out, so it keeps the joint loops.",
        params=(
            *_CLOTH,
            Param("body", "str", "取自哪个物体", default="Doll.Body"),
            Param("box", "str", "范围 [[最小],[最大]]", required=True),
            Param("gap", "float", "离皮肤的距离", default=0.03, min=0.0001, max=1),
            Param("thickness", "float", "厚度", default=0.02, min=0.0001, max=1),
            Param("heel", "float", "鞋跟高度，抬起脚后部", default=0.0, min=0.0, max=1),
            Param("cover", "bool", "隐藏被盖住的皮肤", default=True),
        ),
        run=_fitted,
    )
)
REGISTRY.add(
    Operation(
        id="character.rig",
        params=(
            _LABEL,
            Param(
                "names",
                "enum",
                "骨骼命名，metahuman 对齐 MetaHuman / Unreal",
                default="metahuman",
                choices=("metahuman", "doll"),
            ),
        ),
        label="绑定娃娃",
        description="Skeleton for the doll base in T pose and weights for everything in the scene: body by joints, hair "
        "and face to the head, clothes by their bone group, ornaments to the nearest bone. Joints follow the MetaHuman standard. Do it after all parts are done.",
        run=_rig,
    )
)
REGISTRY.add(
    Operation(
        id="character.pose",
        label="摆姿势",
        description="Turn bones around world axes, in degrees. A pose: "
        '{"upper_arm.L":[0,50,0],"upper_arm.R":[0,-50,0]}.',
        params=(
            Param("turns", "str", '{"骨骼":[X,Y,Z]}', required=True),
            Param("reset", "bool", "先回到初始姿势", default=True),
            _LABEL,
        ),
        run=_pose,
    )
)
REGISTRY.add(
    Operation(
        id="character.bake",
        label="UV 与贴图",
        description="Only for realistic or baked game assets, not for cel-shaded ones. Unwrap every part into one atlas, bake color with ambient occlusion into one PNG and switch all "
        "parts to it. Do it last, in the rest pose; the source materials are replaced.",
        params=(
            _LABEL,
            Param("size", "int", "贴图边长", default=2048, min=256, max=8192),
            Param("shade", "float", "暗部强度", default=0.45, min=0.0, max=1.0),
            Param("samples", "int", "暗部采样", default=32, min=1, max=256),
            Param("folder", "path", "项目内的文件夹", default="textures"),
        ),
        run=_bake,
        effect="writes_files",
    )
)
