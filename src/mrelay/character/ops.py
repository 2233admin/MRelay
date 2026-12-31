# SPDX-License-Identifier: GPL-3.0-only
"""Character modeling: a subdivision-ready base body, reference sheets, and the OpenSubdiv readiness check."""

from __future__ import annotations

import colorsys
import hashlib
import json
import math
import re
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path
from uuid import uuid4

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result, project_path
from ..vision import photo, pixels, raster
from . import (
    blade,
    cage,
    drawing,
    garment,
    hair,
    inklines,
    landmarks,
    likeness,
    logic,
    metahuman,
    plate,
    refine,
    shape,
    shell,
    standard,
    strands,
    survey,
    trace,
)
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


def _as_shipped(parts, grow):
    """Put every point of the base figure back where doll.blend has it, shape keys included.

    A key the file does not have keeps its own offsets from Basis, `grow` times as large."""
    with bpy.data.libraries.load(str(ASSETS / "doll.blend")) as (source, target):
        names = [n for n in source.objects if n in parts]
        target.objects = list(names)
    done = set()
    for name, shipped in zip(names, target.objects, strict=True):
        mine, theirs = parts[name].data, shipped.data
        if mine not in done:  # left and right share meshes
            done.add(mine)
            if mine.shape_keys:
                was = _coords(mine.shape_keys.key_blocks[0].data)
                for block in mine.shape_keys.key_blocks:
                    if original := theirs.shape_keys.key_blocks.get(block.name):
                        spots = _coords(original.data)
                    else:
                        spots = _coords(theirs.vertices) + (_coords(block.data) - was) * grow
                    block.data.foreach_set("co", spots.ravel())
            mine.vertices.foreach_set("co", _coords(theirs.vertices).ravel())
            mine.update()
    for shipped in target.objects:
        mesh = shipped.data
        bpy.data.objects.remove(shipped)
        if not mesh.users:
            bpy.data.meshes.remove(mesh)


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
    body, skull = pair
    worn = body.get("mrelay_form", "")  # the sections this body already has
    preset = json.loads(_bodies()[v["preset"]].read_text(encoding="utf-8")) if v["preset"] else {}
    kind = v["form"] or (preset.get("form", "") if v["preset"] else worn)
    form = _form(kind)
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
    if worn and (v["preset"] or v["form"]):  # another kind of figure starts from the shipped one
        _as_shipped(parts, DOLL_HEIGHT / tall())
        worn = ""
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
        if form and not worn and turn == 1:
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
    for obj in face:  # an adult head replaces the chibi one; going back shows it again
        obj.hide_viewport = obj.hide_render = bool(form)
    if form:
        body["mrelay_form"] = kind
        note = f"；头 {_new_head(ctx, form['head'], pair, rest, start)}"
    else:
        body.pop("mrelay_form", None)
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
    """The eight standard bodies that ship here, and the user's own .blend files, kept on this machine only."""
    folder = prefs.project_root() / "references"
    files = {p.stem: p for p in sorted((ASSETS / "figures").glob("*.blend"))}
    files |= {p.stem: p for p in sorted(folder.rglob("*.blend"))} if folder.is_dir() else {}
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
    polygons, own = [tuple(p.vertices) for p in mesh.polygons], len(points)
    if any(
        m.type == "MIRROR" and m.show_viewport for m in source.modifiers
    ):  # the net is one half of the body
        twin = np.where(np.abs(points[:, 0]) < 1e-4 * np.ptp(points), np.arange(own), np.arange(own) + own)
        normals[twin == np.arange(own), 0] = 0
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
        points, normals = np.vstack([points, points * [-1, 1, 1]]), np.vstack([normals, normals * [-1, 1, 1]])
        polygons += [tuple(int(twin[i]) for i in reversed(f)) for f in polygons]
    inside = ((points >= low) & (points <= high)).all(1)
    faces = [f for f in polygons if inside[list(f)].all()]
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
        group.add([used[i] for i in range(len(used)) if i not in rim and used[i] < own], 1.0, "REPLACE")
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
    if (
        not label
    ):  # then the name does not tell: what stands about in the scene, like its first cube, is no part
        near = set(found["Doll.Body"].users_collection)
        found = {
            n: o
            for n, o in found.items()
            if n.startswith(("Doll.", "Hair."))
            or near & set(o.users_collection)
            or o.parent
            or any(k.startswith("mrelay_") for k in o.keys())  # noqa: SIM118
        }
    return found, start


def _joints(body):
    """The bones of this body: its own joints if it was made from a drawing, else those of the doll base, scaled."""
    own = body.get("mrelay_joints")
    if own:
        bones = garment.skeleton(1.0, json.loads(own))
        return bones, next(b[2][2] for b in bones if b[0] == "head")
    scale = max(x.co.z for x in body.data.vertices) / 4.72
    return garment.skeleton(scale), 4.35 * scale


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
    bones, throat = _joints(body)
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
            allowed = ("head",) if middle[2] > throat else (near,)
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


HAIR_GROUPS = [
    {"name": "fringe", "front": True, "from": 0.72, "chains": 5, "bones": 2},
    {"name": "hang", "front": False, "from": 0.3, "chains": 7, "bones": 4},
]


def _swing_groups(spec, pieces, low, tall, center):
    """Which pieces swing together. Left out, short pieces before the face are the fringe, all that reaches the chin
    hangs, and short ones behind the ears stay on the head."""
    if not spec:
        out = [g | {"pieces": []} for g in HAIR_GROUPS]
        for name, points in pieces.items():
            if points[:, 2].min() < low + 0.02 * tall:
                out[1]["pieces"].append(name)
            elif points[:, 1].mean() < center[1]:
                out[0]["pieces"].append(name)
        return [g for g in out if g["pieces"]]
    out = []
    for group in spec:
        base = HAIR_GROUPS[0 if group.get("front") else 1]
        group = base | group
        if set(group) != {*base, "pieces"}:
            raise ValueError(f"不认识的字段：{sorted(set(group) - {*base, 'pieces'})}")
        if absent := set(group["pieces"]) - set(pieces):
            raise ValueError(f"场景里没有 {sorted(absent)}，可用 {sorted(pieces)}")
        if not group["pieces"] or not 1 <= group["chains"] <= 16 or not 1 <= group["bones"] <= 8:
            raise ValueError("每组至少一件，chains 1 到 16，bones 1 到 8")
        out.append(group)
    used = [n for g in out for n in g["pieces"]]
    if len(used) != len(set(used)) or len({g["name"] for g in out}) != len(out):
        raise ValueError("一件头发只能在一个组里，组名不能重复")
    return out


def _hair_rig(ctx, v):
    parts, start = _parts(ctx, v["label"])
    rig = bpy.data.objects.get(f"{start}Doll.Rig")
    if rig is None or "Doll.Head" not in parts:
        raise ValueError("先用 character.rig 绑定，头发的骨链接在它的 head 上")
    for bone in rig.pose.bones:
        bone.matrix_basis.identity()
    ctx.view_layer.update()
    local = rig.matrix_world.inverted()
    hair_parts = {n: o for n, o in parts.items() if n.startswith("Hair.") and not o.hide_render}
    if not hair_parts:
        raise ValueError("场景里没有 Hair.*")

    def spots(obj):
        return np.array([local @ obj.matrix_world @ x.co for x in obj.data.vertices])

    points = {n: spots(o) for n, o in hair_parts.items()}
    whole = _posed(parts["Doll.Head"])[0]  # the head may be one half and a mirror
    skull = np.array([local @ Vector(p) for p in whole])
    low, tall = skull[:, 2].min(), np.ptp(skull[:, 2])
    center = (skull.min(0) + skull.max(0)) / 2
    try:
        spec = json.loads(v["groups"]) if v["groups"] else []
        groups = _swing_groups(spec, points, low, tall, center)
    except (TypeError, KeyError, AttributeError, json.JSONDecodeError):
        raise ValueError(
            'groups 是 [{"name", "pieces": [...], "front", "from", "chains", "bones"}]'
        ) from None
    made = []
    for g in groups:
        cloud = np.vstack([points[n] for n in g["pieces"]])
        how = {"center": center, "front": bool(g["front"])}
        chains = strands.place(cloud, top=low + g["from"] * tall, count=g["chains"], bones=g["bones"], **how)
        made.append((g, chains, strands.names(g["name"], chains), how))
    ctx.view_layer.objects.active = rig
    with ctx.temp_override(object=rig, active_object=rig, selected_objects=[rig]):
        bpy.ops.object.mode_set(mode="EDIT")
        edit = rig.data.edit_bones
        for old in [b for b in edit if b.name.startswith("hair_")]:
            edit.remove(old)
        for _, chains, names, _ in made:
            for chain, row in zip(chains, names, strict=True):
                parent = edit["head"]
                for k, name in enumerate(row):
                    bone = edit.new(name)
                    bone.head, bone.tail = chain["joints"][k], chain["joints"][k + 1]
                    bone.parent, bone.use_connect = parent, k > 0
                    parent = bone
        bpy.ops.object.mode_set(mode="OBJECT")
    group = rig.data.collections.get("Hair") or rig.data.collections.new("Hair")
    for _, _, names, _ in made:
        for name in (n for row in names for n in row):
            group.assign(rig.data.bones[name])
    for g, chains, names, how in made:
        columns = ["head", *(n for row in names for n in row)]
        for piece in g["pieces"]:
            obj, weight = hair_parts[piece], strands.weigh(points[piece], chains, **how)
            _bind(ctx, obj, rig, columns, weight)
    for name in set(hair_parts) - {n for g in groups for n in g["pieces"]}:
        _bind(ctx, hair_parts[name], rig, ["head"], np.ones((len(points[name]), 1)))
    report, wrong, picture = _swing(ctx, rig, hair_parts, parts, made, tall, v["swing"])
    return Result(
        True,
        "弯起来没有明显的错，看图" if not wrong else "；".join(wrong),
        {
            "wrong": wrong,
            "bones": sum(len(row) for _, _, names, _ in made for row in names),
            "groups": {g["name"]: {"pieces": g["pieces"], "chains": names} for g, _, names, _ in made},
            "still": sorted(set(hair_parts) - {n for g in groups for n in g["pieces"]}),
            **report,
            "picture": picture,
        },
    )


def _bind(ctx, obj, rig, columns, weight):
    """Give a mesh these weights and an armature modifier before all others, where it stands."""
    matrix = obj.matrix_world.copy()
    for group in list(obj.vertex_groups):
        if group.name == "head" or group.name.startswith("hair_"):
            obj.vertex_groups.remove(group)
    for k, name in enumerate(columns):
        used = np.flatnonzero(weight[:, k])
        if len(used):
            group = obj.vertex_groups.new(name=name)
            for i in used:
                group.add([int(i)], float(weight[i, k]), "REPLACE")
    if "Rig" not in obj.modifiers:
        obj.modifiers.new("Rig", "ARMATURE").object = rig
    # `character.rig` hangs a stiff piece on the head with this modifier last. Here it bends the cage, so it goes first
    # whoever made it: `_posed` looks at what comes before the subdivision and would see nothing move.
    with ctx.temp_override(object=obj, active_object=obj):
        bpy.ops.object.modifier_move_to_index(modifier="Rig", index=0)
    obj.parent, obj.parent_type, obj.parent_bone = rig, "OBJECT", ""
    ctx.view_layer.update()
    obj.matrix_world = matrix
    ctx.view_layer.update()


SWINGS = {
    "right": (0, 1),
    "left": (0, -1),
    "front": (-1, 0),
}  # which way the ends go: turns about world x and y


def _posed(obj):
    """World points of the cage as the rig bends it now, and its faces."""
    cage = _cage(obj)
    try:
        points = np.array([obj.matrix_world @ x.co for x in cage.vertices])
        return points, [tuple(p.vertices) for p in cage.polygons]
    finally:
        bpy.data.meshes.remove(cage)


def _through(shapes):
    """For every piece, which of its points lie inside another piece, by more than a hair's breadth."""
    trees = {
        n: BVHTree.FromPolygons([tuple(p) for p in points], faces) for n, (points, faces) in shapes.items()
    }
    size = max(np.ptp(np.vstack([p for p, _ in shapes.values()]), axis=0))
    out = {}
    for name, (points, _) in shapes.items():
        inside = np.zeros(len(points), bool)
        for other, tree in trees.items():
            if other == name:
                continue
            for i, p in enumerate(points):
                spot, way, _, far = tree.find_nearest(Vector(p), size * 0.03)
                inside[i] |= spot is not None and far > size * 0.002 and (Vector(p) - spot).dot(way) < 0
        out[name] = inside
    return out


def _swing(ctx, rig, hair_parts, parts, made, tall, angle):
    """Bend every chain and measure: hair through hair, hair through the body, torn or squashed faces."""
    rest = {n: _posed(o) for n, o in hair_parts.items()}
    solid = {n: _posed(parts[n]) for n in ("Doll.Head", "Doll.Body")}
    edges = {n: np.array([tuple(e.vertices) for e in o.data.edges]) for n, o in hair_parts.items()}
    before, total = _through(rest), sum(len(p) for p, _ in rest.values())
    loops = {}
    for g, chains, _, _ in made:
        bone = np.mean([np.linalg.norm(np.diff(c["joints"], axis=0), axis=1).mean() for c in chains])
        top = max(c["joints"][0, 2] for c in chains)
        long = []
        for n in g["pieces"]:
            a, b = (rest[n][0][edges[n][:, k]] for k in (0, 1))
            way = b - a
            size = np.linalg.norm(way, axis=1)
            keep = (np.abs(way[:, 2]) > 0.8 * size) & (a[:, 2] < top)
            long.append(size[keep])
        long = np.concatenate(long)
        loops[g["name"]] = round(float(bone / np.quantile(long, 0.9)), 1) if len(long) else 0.0
    spots = np.vstack([p for p, _ in rest.values()])

    def look():
        return _wires([*hair_parts.values()], [parts["Doll.Head"], parts["Doll.Body"]], spots, tall)

    found, boards = {}, []
    boards.append(look())
    try:
        for name, (x, y) in SWINGS.items():
            _bend(ctx, rig, made, x * angle, y * angle)
            now = {n: _posed(o) for n, o in hair_parts.items()}
            after = _through(now)
            torn = [strands.stretch(rest[n][0], now[n][0], edges[n]) for n in rest]
            new = {n: int((after[n] & ~before[n]).sum()) for n in rest}
            body = {}
            for other, (points, faces) in solid.items():
                tree = BVHTree.FromPolygons([tuple(p) for p in points], faces)
                hit = 0
                for n in rest:
                    for a, b in zip(rest[n][0], now[n][0], strict=True):
                        hit += _under(tree, b, tall) and not _under(tree, a, tall)
                body[other] = round(hit / total, 4)
            found[name] = {
                "through_hair": round(sum(new.values()) / total, 4),
                "worst_piece": max(new, key=new.get),
                "through_body": body,
                "stretched": round(max(t[0] for t in torn), 4),
                "worst_stretch": round(max(t[1] for t in torn), 2),
            }
            if name in ("right", "front"):
                boards.append(look())
    finally:
        _bend(ctx, rig, made, 0, 0)
    wrong = []
    for name, x in found.items():
        if x["through_hair"] > 0.01:
            wrong.append(
                f"往 {name} 摆，{x['through_hair']:.1%} 的点穿进别的发片，最多的是 {x['worst_piece']}；"
                "把互相盖着的几件放进同一组"
            )
        if x["stretched"] > 0.05:
            wrong.append(f"往 {name} 摆，{x['stretched']:.1%} 的边拉伸超过三分之一；加 chains 或 bones")
    for name, x in loops.items():
        if x < 2:
            wrong.append(f"{name} 每根骨只有 {x} 圈横线，弯起来会折；加 rows 或减 bones")
    return {"swing": found, "loops_per_bone": loops}, wrong, _picture(np.vstack(boards))


def _under(tree, point, tall):
    spot, way, _, _ = tree.find_nearest(Vector(point), tall * 0.3)
    return spot is not None and (Vector(point) - spot).dot(way) < -0.005 * tall


def _bend(ctx, rig, made, x, y):
    """Turn every bone of every chain by its share of the angle, about world axes; the turns add up toward the end."""
    for _, _, names, _ in made:
        for row in names:
            turn = Euler((math.radians(x / len(row)), math.radians(y / len(row)), 0)).to_matrix()
            for name in row:
                own = rig.data.bones[name].matrix_local.to_3x3()
                rig.pose.bones[name].matrix_basis = (own.inverted() @ turn @ own).to_4x4()
    ctx.view_layer.update()


def _hues(objects):
    """One hue for every group of hair in the scene, and one shade of it for every lock: {name: color}, [color of a face]."""
    names = []
    for obj in objects:
        for name in [*(obj.get("groups") or [obj.name])]:
            if name not in names:
                names.append(name)
    hues = {}
    for i, name in enumerate(names):  # neighbours in the list land far apart on the wheel
        hues[name] = np.array(colorsys.hsv_to_rgb((0.02 + i * 0.381966) % 1, 0.62, 0.95))
    faces = []
    for obj in objects:
        groups, number = [*(obj.get("groups") or [])], obj.data.attributes.get("lock")
        for face in range(len(obj.data.polygons)):
            lock = number.data[face].value if number else 0
            faces.append(hues[groups[lock] if groups else obj.name] * (1.0, 0.8, 0.9)[lock % 3])
    return hues, np.array(faces)


def _drawing(path):
    """A picture of the project as rows of 0..1 rgb, top first, as it is seen: what is clear lies on white paper."""
    return photo.on_paper(photo.load(project_path(path, prefs.project_root())))


def _box(told, shape, name="box", least=2):
    """[left, top, right, bottom] as far as it lies in a picture of that shape; it has to hold `least` pixels each way."""
    try:
        x0, y0, x1, y1 = (int(q) for q in told)
    except (TypeError, ValueError):
        raise ValueError(f"{name} 写 [左, 上, 右, 下]，设定图像素") from None
    tall, wide = shape[:2]
    box = [max(x0, 0), max(y0, 0), min(x1, wide), min(y1, tall)]
    if box[2] - box[0] < least or box[3] - box[1] < least:
        raise ValueError(
            f"{name} {[x0, y0, x1, y1]} 落在图里的部分每边不到 {least} 像素；写 [左, 上, 右, 下]，图宽 {wide}、高 {tall}"
        )
    return box


def _hair_groups(ctx, v):
    root = prefs.project_root()
    sheet = json.loads(project_path(v["lines"], root).read_text(encoding="utf-8"))
    middles = dict(sheet["views"]) | json.loads(v["middle"])
    names = [x.strip() for x in v["views"].split(",") if x.strip()]
    if not names or set(names) - set(VIEWS) or set(names) - set(middles):
        raise ValueError(f"views 只能用知道中线的正交视图：{sorted(set(VIEWS) & set(middles))}")
    try:
        x0, y0, x1, y1 = (int(x) for x in json.loads(v["frame"]))
    except (ValueError, TypeError):
        raise ValueError("frame 是 [中线往左, 上, 中线往右, 下]，原图像素，左边写负数") from None
    zoom = v["zoom"]
    if x1 <= x0 or y1 <= y0 or (x1 - x0) * (y1 - y0) * zoom**2 * len(names) > 3_000_000:
        raise ValueError("框太大或是空的；所有视图加起来最多 300 万像素")
    ctx.view_layer.update()
    seen = [o for o in ctx.view_layer.objects if o.type == "MESH" and not o.hide_render]
    pieces = [o for o in seen if o.name.startswith("Hair.")]
    if not pieces:
        raise ValueError("场景里没有 Hair.*")
    others = [o for o in seen if o not in pieces]
    hues, tint = _hues(pieces)
    corners, faces = [], []
    for obj in [*pieces, *others]:
        points, polygons = _posed(obj)
        faces += [tuple(i + len(corners) for i in f) for f in polygons]
        corners += [tuple(p) for p in points]
    hair_faces, tree = len(tint), BVHTree.FromPolygons(corners, faces)
    tint = np.vstack([tint, np.full((len(faces) - hair_faces, 3), 0.85)])
    rgb = _drawing(v["sheet"])
    unit = sheet["unit"] / zoom
    upper, lower = [], []
    for view in names:
        axis, sign, depth, toward = SEEN[view]
        shape = ((y1 - y0) * zoom, (x1 - x0) * zoom)
        ids, light = np.full(shape, -1), np.zeros(shape)
        way, at = Vector((0, 0, 0)), Vector((0, 0, 0))
        way[depth], at[depth] = toward, -toward * 1e3
        for row in range(shape[0]):
            at.z = (sheet["ground"] * zoom - y0 * zoom - row) * unit
            for column in range(shape[1]):
                at[axis] = (x0 * zoom + column + 0.5) * unit * sign
                _, normal, index, _ = tree.ray_cast(at, way)
                if index is not None:
                    ids[row, column], light[row, column] = index, abs(normal[depth])
        left = round(middles[view]) + x0
        paper = np.ones((y1 - y0, x1 - x0, 3))
        rows = slice(max(y0, 0), max(min(y1, rgb.shape[0]), 0))
        columns = slice(max(left, 0), max(min(left + x1 - x0, rgb.shape[1]), 0))
        part = rgb[rows, columns]
        a, b = rows.start - y0, columns.start - left
        paper[a : a + part.shape[0], b : b + part.shape[1]] = part.mean(2, keepdims=True)
        paper = np.repeat(np.repeat(paper, zoom, 0), zoom, 1)
        model, hit = np.ones_like(paper), ids >= 0
        model[hit] = tint[ids[hit]] * (0.45 + 0.55 * light[hit])[:, None]
        hair = hit & (ids < hair_faces)
        paper[hair] = paper[hair] * (0.35 + 0.65 * tint[ids[hair]])
        model[_borders(ids)] *= 0.45
        flat = np.zeros((*ids.shape, 3))
        flat[hair] = tint[ids[hair]]
        edge = _borders((flat * [1, 7, 49]).sum(2).round(3)) & hair
        paper[edge], model[edge] = paper[edge] * 0.3, 0
        upper.append(paper)
        lower.append(model)
    return Result(
        True,
        f"{len(hues)} 组：{'、'.join(hues)}",
        {
            "groups": {
                name: "#" + "".join(f"{round(255 * c):02x}" for c in hue) for name, hue in hues.items()
            },
            "picture": _picture(np.vstack([np.concatenate(upper, 1), np.concatenate(lower, 1)])),
        },
    )


def _borders(ids):
    line = np.zeros(ids.shape, bool)
    line[1:] |= ids[1:] != ids[:-1]
    line[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    return line


def _wires(hair_parts, others, spots, tall, views=("front", "right", "back"), width=420):
    """The cage with its mesh lines, one color a lock, the way a modeler looks at the flow. `spots` sets the frame."""
    corners, faces, tint = [], [], []
    for k, obj in enumerate([*hair_parts, *others]):
        points, polygons = _posed(obj)
        base = len(corners)
        corners += [tuple(p) for p in points]
        faces += [tuple(i + base for i in f) for f in polygons]
        number = obj.data.attributes.get("lock")
        if k >= len(hair_parts):
            tint += [(0.86, 0.86, 0.86)] * len(polygons)
        elif number is None:
            tint += [BORDERS[k % len(BORDERS)]] * len(polygons)
        else:
            tint += [BORDERS[(x.value + 3 * k) % len(BORDERS)] for x in number.data]
    tint = np.array(tint) * 0.6 + 0.4
    tree = BVHTree.FromPolygons(corners, faces)
    low, high = spots[:, 2].min() - 0.1 * tall, spots[:, 2].max() + 0.1 * tall
    height = round(width * 1.15)
    unit = max((high - low) / height, 1.5 * np.ptp(spots[:, :2], axis=0).max() / width)
    middle = (spots.max(0) + spots.min(0)) / 2
    boards = []
    for view in views:
        axis, sign, depth, toward = SEEN[view]
        ids, light = np.full((height, width), -1), np.zeros((height, width))
        way, at = Vector((0, 0, 0)), Vector((0, 0, 0))
        way[depth] = toward
        at[depth] = middle[depth] - toward * 100 * tall
        for row in range(height):
            at.z = (low + high) / 2 + (height / 2 - row) * unit
            for column in range(width):
                at[axis] = middle[axis] + (column - width / 2) * unit * sign
                _, normal, index, _ = tree.ray_cast(at, way)
                if index is not None:
                    ids[row, column], light[row, column] = index, abs(normal[depth])
        board = np.ones((height, width, 3))
        seen = ids >= 0
        board[seen] = tint[ids[seen]] * (0.5 + 0.5 * light[seen])[:, None]
        board[_borders(ids)] *= 0.35
        boards.append(board)
    return np.concatenate(boards, 1)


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
        data = old.data
        bpy.data.objects.remove(old)
        # Every rebuild would leave its mesh behind.
        if data is not None and data != obj_data and not data.users:
            bpy.data.batch_remove([data])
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


class NoHead(Exception):
    pass


_TREES = {}  # the last few, by the triangles themselves: a head stays the same while its hair is made


def _tree(corners):
    key = hashlib.sha256(corners.tobytes()).digest()
    if key not in _TREES:
        while len(_TREES) >= 4:
            del _TREES[next(iter(_TREES))]
        rows = np.arange(len(corners)).reshape(-1, 3)
        _TREES[key] = BVHTree.FromPolygons(corners.tolist(), rows.tolist())
    return _TREES[key]


def _nearest(ctx, name):
    """The closest point of the head in world space and the way out of it, for flow lines that lie on it."""
    ctx.view_layer.update()  # a body made a moment ago is not listed before this
    head = ctx.view_layer.objects.get(name)
    if head is None or head.type != "MESH":
        raise NoHead(f"hug 要贴着头走，场景里没有 {name}；用 head 给出头的物体名")
    corners = _triangles([head]).reshape(-1, 3)
    tree = _tree(corners)

    def nearest(point):
        spot, out, *_ = tree.find_nearest(Vector(point))
        return np.array(spot), np.array(out)

    return nearest


def _hugged(p, nearest):
    """A panel with "hug": [least, most, share?] gets its flow lines laid on the head first."""
    p = dict(p)
    if how := p.pop("hug", None):
        if not 2 <= len(how) <= 3 or not 0 <= how[0] <= how[1]:
            raise ValueError
        p["guides"] = [hair.hug(g, nearest, *how).tolist() for g in p["guides"]]
    return p


def _hair(ctx, v):
    try:
        spec = json.loads(v["piece"])
        center = [float(x) for x in json.loads(v["center"])]
        sheets, locks = spec.get("sheets", [spec] if "lines" in spec else []), spec.get("locks", [])
        cut = [dict(spec["shell"])] if "shell" in spec else []
        low = [dict(spec[k]) for k in ("cage", "blades") if k in spec]
        if len(low) > 1:
            raise ValueError
        hugging = [p for p in spec.get("panels", []) if "hug" in p]
        nearest = _nearest(ctx, v.get("head", "Doll.Head")) if hugging else None
        panels = [_hugged(p, nearest) for p in spec.get("panels", [])]
        whole = [p for p in panels if p.get("whole")]
        sheets = sheets + [_panel(p) for p in panels if not p.get("whole")]
        if len(center) != 3 or not sheets + locks + whole + cut + low or len(sheets) > 12 or len(locks) > 120:
            raise ValueError
        if sum(len(s["clumps"]) for s in sheets) > 80:
            raise ValueError
    except NoHead as error:
        raise ValueError(str(error)) from None
    except (ValueError, TypeError, KeyError):
        raise ValueError(
            'piece 是 {"panels": [...]}、{"locks": [...]} 或 {"lines", "clumps"}；最多 12 片、80 个尖、120 根；center 是 [x,y,z]'
        ) from None
    allowed = {"rows", "ridge", "sink", "thickness", "crest"}
    shape = {
        k: x
        for k, x in spec.items()
        if k
        not in ("sheets", "panels", "locks", "lines", "clumps", "weld", "seams", "shell", "cage", "blades")
    }
    if set(shape) - allowed:
        raise ValueError(f"不认识的字段：{sorted(set(shape) - allowed)}；可用 {sorted(allowed)}")
    if v["stage"] == "form":
        if not panels + cut + low:
            raise ValueError("form 只出整片的大形，要用 panels；单根的 locks 和手画的 lines 从 cut 开始")
        sheets, locks, whole, cut = [], [], panels + [{"guides": s["guides"]} for s in cut], []
    if low:
        built_low = _low(ctx, spec, v)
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
    for s in cut:
        built.append(_cut_sheet(s, center))
    if low:
        built.append(built_low)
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
    outputs = {
        "lines": lines.name,
        "pieces": [{k: x for k, x in m.items() if k != "owner"} for *_, m, _ in built],
    }
    if v["stage"] == "lines":
        return Result(True, f"{v['name']}：边线 {len(curve.splines)} 条", outputs)
    verts, faces, creases, locks_of = [], [], {}, []
    for sheet_verts, sheet_faces, sheet_creases, sheet_size, _ in built:
        base = len(verts)
        owner = sheet_size.pop("owner", None)
        locks_of += _locks_of(
            sheet_faces, len(sheet_verts) // 2, sheet_size["clumps"], max(locks_of, default=-1) + 1, owner
        )
        verts += [tuple(p) for p in sheet_verts]
        faces += [tuple(i + base for i in f) for f in sheet_faces]
        creases |= {(a + base, b + base): c for (a, b), c in sheet_creases.items()}
    if low and built_low[3]["pole"]:  # all roots become one point, the first row triangles
        verts, faces, kept, creases = cage.weld(verts, faces, creases, built_low[3]["pole"])
        locks_of = [locks_of[i] for i in kept]
    mesh = bpy.data.meshes.new(v["name"])
    mesh.from_pydata(verts, [], faces)
    work = bmesh.new()
    try:
        work.from_mesh(mesh)
        layer = work.edges.layers.float.new("crease_edge")
        work.edges.ensure_lookup_table()
        for edge in work.edges:
            edge[layer] = creases.get(tuple(sorted(x.index for x in edge.verts)), 0.0)
        number = work.faces.layers.int.new("lock")
        for face, lock in zip(work.faces, locks_of, strict=True):
            face[number] = lock
        if len(sheets) > 1 and spec.get("weld", "panels" not in spec):
            _join_roots(work)
        bmesh.ops.recalc_face_normals(work, faces=work.faces)
        work.to_mesh(mesh)
    finally:
        work.free()
    obj = _put(ctx, collection, v["name"], mesh)
    if not sheets + whole + cut + low:
        obj["loose"] = True
    if cut + low:
        obj["groups"] = built[-1][3]["groups"]
    if low:  # enough to build it again with other tips, and to judge it later
        keep = {k: v[k] for k in ("name", "piece", "center", "collection")} | {
            "head": v.get("head", "Doll.Head")
        }
        obj["recipe"] = json.dumps(keep, ensure_ascii=False)
    if v["stage"] == "mesh":
        mesh.shade_smooth()
        if low:  # its loops are already on the curves; a modifier would only round the sides and shorten the points
            for edge in mesh.edges:
                edge.use_edge_sharp = creases.get(tuple(sorted(edge.vertices)), 0) == 1
            outputs["hold"] = hold = _hold(obj)
            normals, outputs["normals"] = cage.shade(
                [v.co for v in mesh.vertices],
                [(*p.vertices, *p.vertices[: 4 - p.loop_total]) for p in mesh.polygons],
                {tuple(sorted(e.vertices)) for e in mesh.edges if e.use_edge_sharp},
                sum(m["faces"] for *_, m, _ in built),
            )
            normals = [
                n
                for p, four in zip(mesh.polygons, normals.reshape(-1, 4, 3), strict=True)
                for n in four[: p.loop_total]
            ]
            mesh.normals_split_custom_set([tuple(n) for n in normals])
            numbers = mesh.attributes["lock"].data
            uv = cage.unwrap(
                [v.co for v in mesh.vertices],
                [tuple(p.vertices) for p in mesh.polygons],
                [numbers[i].value for i in range(len(mesh.polygons))],
                built_low[4],
                sum(m["faces"] for *_, m, _ in built),
            )
            mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", np.concatenate(uv).ravel())
        else:
            add_subdivision(obj)
    if low:
        told = {
            "stage": v["stage"],
            **built[-1][3],
            **{k: outputs[k] for k in ("hold", "normals") if k in outputs},
        }
        obj["report"] = json.dumps(told, ensure_ascii=False)
    outputs |= {
        "object": obj.name,
        "faces": len(mesh.polygons),
        "line_error": None if cut + low else _line_error(ctx, obj, built),
    }
    stuck = [pair for *_, m, _ in built for pair in m.get("together", [])]
    said = "；发梢没散开：" + "、".join("和".join(pair) for pair in stuck) if stuck else ""
    if low and v["stage"] == "mesh" and hold["share"] > MOVED:
        said += f"；一开细分就变形：最多移动格子的 {hold['share']:.0%}"
    for name, fold in ((n, f) for *_, m, _ in built if "edges" in m for n, f in m["folds"].items()):
        if fold["wanted"] is not None and abs(fold["wanted"] - fold["angle"]) > 2:
            said += (
                f"；接缝 {name} 要折 {fold['wanted']}°，只到 {fold['angle']}°：再深就进头里了，把两边的束抬高"
            )
    if sunk := [n for *_, m, _ in built for n in m.get("sunk", [])]:
        said += f"；钻进头里：{'、'.join(sunk)}（off 调大，或旁边的 folds 调小）"
    if smeared := [n for *_, m, _ in built if "edges" in m for n in m["edges"]["smeared"]]:
        said += f"；软边折得太过，明暗会糊：{'、'.join(smeared)}（faces 加 1，或 round 调小）"
    if steep := [n for *_, m, _ in built if "edges" in m for n in m["edges"]["steep"]]:
        said += f"；上下两排折得太急：{'、'.join(steep)}（hook 或 taper 调小，或 step 调小）"
    return Result(True, f"{obj.name}：一件，{len(mesh.polygons)} 面{said}", outputs)


def _cages(ctx, names):
    """The hair pieces that know how they were made, by name; all of them for an empty list."""
    known = {o.name: o for o in ctx.scene.objects if o.type == "MESH" and "recipe" in o}
    if missing := set(names) - set(known):
        raise ValueError(f"{sorted(missing)} 不是用 cage 做的发片；可用 {sorted(known)}")
    if not known:
        raise ValueError("场景里没有用 cage 做的发片，先用 character.hair 的 cage 做")
    return {n: known[n] for n in (names or sorted(known))}


# What helps a sheet of `blades`: it has none of the values that the advice for a cage names.
BLADE_FIX = {
    "off 调大，或旁边的 folds 调小": "tip 往外挪，或 bend 调大让它拱起来",
    "spread、stagger 或 lift 调大": "把 tip 挪开，或 sweep 往两边偏",
    "hook 加 10 到 20": "bend 最后两段调大，或 sweep 往一边偏",
    "to 顺着发流挪，或 curl 调小": "sweep 调小",
    "hook 调小，或 step 调小": "bend 最后几段调小，或 step 调小",
    "hook 或 taper 调小，或 step 调小": "bend 最后几段或 taper 调小，或 step 调小",
    "faces 加 1，或 round 调小": "wide 调小，或 step 调小",
}


def _verdict(told, blades=False):
    """What is still wrong with a piece, step by step in the order of the work: (step, what, how to fix it)."""
    # Half the rows turn twice as far, so what is measured from face to face only counts on the finished mesh.
    wrong, ends, done = [], told["ends"], told["stage"] == "mesh"
    for name, fold in told["folds"].items():
        if fold["wanted"] is not None and abs(fold["wanted"] - fold["angle"]) > 2:
            wrong.append(("折角", f"{name} 要 {fold['wanted']}° 只到 {fold['angle']}°", "把两边的束抬高"))
    if sunk := told.get("sunk"):
        wrong.append(("前后", f"{'、'.join(sunk)} 钻进头里", "off 调大，或旁边的 folds 调小"))
    # A twentieth of the way is what the eye takes for the same curve; a lock over the whole head is a longer one.
    if off := [
        n for n, m in told.get("middles", {}).items() if m["miss"] > max(0.08, 0.05 * m.get("length", 0))
    ]:
        wrong.append(
            (
                "中线",
                f"{'、'.join(off)} 的中线不是一条三次曲线能走完的",
                "侧线或 line 的点顺着一个弯挪，或拆成两束",
            )
        )
    wrong += [
        ("发尖", f"{'和'.join(pair)} 没散开", "spread、stagger 或 lift 调大") for pair in told["together"]
    ]
    if stiff := [n for n, e in ends.items() if e["hook"] < 5]:
        wrong.append(("发尖", f"{'、'.join(stiff)} 收尾太直", "hook 加 10 到 20"))
    if wavy := [n for n, e in ends.items() if e["wavy"]]:
        wrong.append(("发尖", f"{'、'.join(wavy)} 扭成 S 形", "to 顺着发流挪，或 curl 调小"))
    if done and told["wiring"]["bend"] > 15:
        wrong.append(("发尖", f"有一处一格转了 {told['wiring']['bend']}°", "hook 调小，或 step 调小"))
    if told["wiring"]["jump"] > 1.3:
        wrong.append(("布线", f"相邻横线间距差 {told['wiring']['jump']} 倍", "调 step"))
    if done and told["edges"]["steep"]:
        wrong.append(
            (
                "发尖",
                f"{'、'.join(told['edges']['steep'])} 上下两排折得太急",
                "hook 或 taper 调小，或 step 调小",
            )
        )
    if done and told["edges"]["smeared"]:
        wrong.append(("布线", f"{'、'.join(told['edges']['smeared'])} 软边太弯", "faces 加 1，或 round 调小"))
    if done and told["hold"]["share"] > MOVED:
        wrong.append(("成品", f"细分会移动格子的 {told['hold']['share']:.0%}", "弯得太急的地方加一格"))
    if done and told["normals"]["after"] > 1:
        wrong.append(("成品", f"法线一排跳 {told['normals']['after']}°", "回低面数把急弯改缓"))
    told = ((step, what, BLADE_FIX.get(fix, fix) if blades else fix) for step, what, fix in wrong)
    return [dict(zip(("step", "what", "fix"), x, strict=True)) for x in told]


def _hair_review(ctx, v):
    pieces = _cages(ctx, json.loads(v["names"]))
    told = {n: json.loads(o["report"]) for n, o in pieces.items()}
    solved = {n for n, o in pieces.items() if "blades" in json.loads(json.loads(o["recipe"])["piece"])}
    reports = {n: _verdict(x, n in solved) for n, x in told.items()}
    said = [f"{n} {w['step']}：{w['what']}（{w['fix']}）" for n, wrong in reports.items() for w in wrong]
    low = [n for n, x in told.items() if x["stage"] != "mesh"]
    message = f"{len(reports)} 片，" + ("；".join(said) if said else "全部合格")
    if low:
        message += f"；{len(low)} 片还是低面数，形状定了用 stage mesh 加线"
    return Result(True, message, {"reports": reports, "low": low, "passed": not said and not low})


def _changed(pieces, change):
    """The pieces with a change laid over them: {"tip": for every lock, "locks": {name: keys}, "parts": {number: keys}}.

    null drops a value. Every name has to exist, so a typing mistake never passes as "no change"."""
    if not isinstance(change, dict) or set(change) - {"tip", "locks", "parts"}:
        raise ValueError('改动写成 {"tip": {...}, "locks": {"束名": {...}}, "parts": {"片号": {...}}}')
    tip, locks, parts = (change.get(k, {}) for k in ("tip", "locks", "parts"))
    if not all(isinstance(x, dict) for x in (tip, locks, parts, *locks.values(), *parts.values())):
        raise ValueError('tip 是 {"hook": 15, ...}；locks 是 {"束名": {"to": [x, y], "hook": 20, ...}}')
    if tip and (solved := [n for n, p in pieces.items() if "blades" in p]):
        raise ValueError(
            f"tip 只管 cage 的发片，{'、'.join(solved)} 是 blades：发尖写在 locks 里，每束自己的 bend、sweep、taper"
        )
    pieces, found, number = json.loads(json.dumps(pieces)), set(), 0
    for piece in pieces.values():
        if "of" in piece.get("blades", {}):  # the other half of a pair keeps only in what it differs
            old, new = piece["blades"].get("rename", ["", ""])
            for lock in pieces[piece["blades"]["of"]]["blades"]["blades"]:
                name = str(lock["name"]).replace(old, new, 1)
                if name in locks and name != lock["name"]:
                    found.add(name)
                    but = piece["blades"].setdefault("but", {})
                    but[name] = {n: x for n, x in (but.get(name, {}) | locks[name]).items() if x is not None}
            continue
        if "blades" in piece:
            for lock in piece["blades"]["blades"]:
                if lock["name"] in locks:
                    found.add(lock["name"])
                    lock |= locks[lock["name"]]
                    for n in [n for n, x in lock.items() if x is None]:
                        del lock[n]
            continue
        for spec in piece["cage"].get("parts", [piece["cage"]]):
            number += 1
            if "mirror" in spec:
                continue
            if str(number) in parts:
                found.add(str(number))
                spec |= parts[str(number)]
            if tip:
                spec["tip"] = (spec.get("tip") or {}) | tip
            for k, lock in enumerate(spec["locks"]):
                name = str(lock.get("name", k + 1))
                if name in locks:
                    found.add(name)
                    # A lock that is told to split anew drops the points it had by hand.
                    old = {n: x for n, x in lock.items() if n != "tips" or "split" not in locks[name]}
                    spec["locks"][k] = {n: x for n, x in (old | locks[name]).items() if x is not None}
    if missing := (set(locks) | set(parts)) - found:
        raise ValueError(f"没有这些束：{sorted(missing)}")
    return pieces


def _unfolded(piece, pieces=None):
    """The piece with every {"mirror": number of a part, "rename": [old, new]} written out as that part's other side.
    A part of another piece is [name of the piece, number]."""
    piece = {k: x for k, x in piece.items() if k != "over"}  # what it lies on is only for the check
    if "blades" in piece:
        sheet = piece["blades"]
        if "of" not in sheet:
            return piece
        source = (pieces or {}).get(sheet["of"], {}).get("blades")
        if not source or "of" in source:
            raise ValueError(f"of 要写另一张 blades 发片的名字，没有 {sheet['of']}")
        if extra := set(sheet) - {"of", "rename", "but"}:
            raise ValueError(f"成对的发片只写 of、rename、but，不认识 {sorted(extra)}")
        return piece | {"blades": source | {"mirror": True} | {k: x for k, x in sheet.items() if k != "of"}}
    parts = piece["cage"].get("parts", [])
    if not any("mirror" in p for p in parts):
        return piece
    out = []
    for part in parts:
        if "mirror" not in part:
            out.append(part)
            continue
        name, k = part["mirror"] if isinstance(part["mirror"], list) else (None, part["mirror"])
        if name is not None and name not in (pieces or {}):
            raise ValueError(f"mirror 里没有叫 {name} 的发片")
        source = parts if name is None else pieces[name]["cage"].get("parts", [pieces[name]["cage"]])
        if not isinstance(k, int) or not 1 <= k <= len(source) or "mirror" in source[k - 1]:
            raise ValueError(f"mirror 要写另一片的序号，1 到 {len(source)}；别的发片写 [片名, 序号]")
        one, (old, new) = source[k - 1], part.get("rename", ["", ""])
        view = {"left": "right", "right": "left", "front": "front", "back": "back"}[one["view"]]
        middle = one["pixels"][0]

        def turned(p, middle=middle):
            return [2 * middle - p[0], *p[1:]]

        def lock(spec, old=old, new=new, turned=turned):
            told = dict(spec)
            for key in told:
                if key == "to":
                    told[key] = turned(told[key])
                elif key in ("line", "path"):
                    told[key] = [turned(p) for p in told[key]]
                elif key == "curl":
                    told[key] = -told[key]
                elif key == "tips" and isinstance(told[key], list):
                    told[key] = [lock(t) for t in reversed(told[key])]
                elif key == "name" and old:
                    told[key] = told[key].replace(old, new)
            return told

        top = [
            row
            | {"seams": [turned(p) for p in reversed(row["seams"])]}
            | {n: row[n][::-1] for n in ("off", "round") if isinstance(row.get(n), list)}
            for row in one["top"]
        ]
        both = one | {"view": view, "top": top, "locks": [lock(x) for x in reversed(one["locks"])]}
        out.append(both | {n: one[n][::-1] for n in ("faces", "folds") if isinstance(one.get(n), list)})
    return piece | {"cage": piece["cage"] | {"parts": out}}


def _build_all(ctx, jobs, dry=True):
    # Try them all as lines of numbers first, so a mistake in the last leaves the first alone.
    for job in jobs if dry and len(jobs) > 1 else []:
        _low(ctx, json.loads(job["piece"]), job)
    for job in jobs:
        _hair(ctx, job)
    return _hair_review(ctx, {"names": json.dumps([j["name"] for j in jobs])})


def _hair_tips(ctx, v):
    recipes = [json.loads(o["recipe"]) for o in _cages(ctx, json.loads(v["names"])).values()]
    pieces = _changed(
        {r["name"]: json.loads(r["piece"]) for r in recipes},
        {"tip": json.loads(v["tip"]), "locks": json.loads(v["locks"])},
    )
    jobs = [
        r | {"piece": json.dumps(pieces[r["name"]], ensure_ascii=False), "stage": v["stage"]} for r in recipes
    ]
    result = _build_all(ctx, jobs)
    return Result(True, f"改了 {result.message}", result.outputs)


def _turned(points, view, degrees):
    """The points as a side view sees them that is turned by so much toward the face, as drawn ones often are. A square
    view of the turned points is the turned view of the real ones; minus the degrees goes back."""
    if not degrees or view not in ("right", "left"):
        return points
    by = math.radians(degrees) * (1 if view == "right" else -1)
    out = np.array(points, float)
    x, y = points[..., 0], points[..., 1]
    out[..., 0] = x * math.cos(by) - y * math.sin(by)
    out[..., 1] = y * math.cos(by) + x * math.sin(by)
    return out


def _spin(view, turn):
    """The same turn as a matrix, for `_seen`."""
    by = turn.get(view, 0)
    return _turned(np.eye(3), view, by).T if by and view in ("right", "left") else None


class _Faces:
    """The open face against the drawing in every view, and which lock is to blame. Made once for many tries: what does
    not change, everything but the hair, is drawn only once.

    `focus` is how much every view counts. Where two views cannot both be right (the same point of the head is hair in
    one and skin in the other, as happens with generated sheets), the lesser one counts for less just there."""

    def __init__(self, ctx, head, sheet, middles, rgb, focus, collection, turn=None, two=None, known=None):
        self.turn, self.rgb, self.ink = turn or {}, rgb, {}
        self.ctx, self.sheet, self.focus, self.collection = ctx, sheet, focus, collection
        self.two = None if two is None else [np.array(c, float) for c in two]
        ctx.view_layer.update()
        if not focus or any(n not in ("front", "right", "left") or n not in middles for n in focus):
            raise ValueError("量脸只看 front、right、left，而且要有中线")
        hair = bpy.data.collections.get(collection)
        others = [o for o in self.shown() if hair is None or o.name not in hair.objects]
        parts = [_triangles([o]) for o in others]
        skin = np.concatenate([np.full(len(p), o == head) for o, p in zip(others, parts, strict=True)])
        bald, corners = _triangles([head]), np.concatenate(parts)
        self.views = {}
        for view in focus:
            if known and known.turn.get(view, 0) == self.turn.get(view, 0):
                self.views[view] = dict(known.views[view])
                continue
            points = _turned(bald.reshape(-1, 3), view, self.turn.get(view, 0))
            low, high = points.min(0), points.max(0)
            sign = SEEN[view][1]
            middle, unit = middles[view], sheet["unit"]
            # The face: what lies between chin and forehead. Scalp and neck are other work. From the side the ear belongs
            # to it, but there only hair over it is wrong: what lies behind the locks may not have been made yet.
            deep = high[1] - low[1]
            across = [low[0], high[0]] if view == "front" else [low[1], low[1] + 0.75 * deep]
            x = sorted(middle + a * sign / unit for a in across)
            z = [sheet["ground"] - (low[2] + (high[2] - low[2]) * share) / unit for share in (0.75, 0.05)]
            box = [max(int(q), 0) for q in (x[0], z[0], x[1], z[1])]
            part = rgb[box[1] : box[3], box[0] : box[2]]
            if min(part.shape[:2]) < 2:
                raise ValueError(
                    f"按 lines 的比例和中线，头在 {view} 视图里落在图外：人偶挪了位置，或 lines 不是这张图的"
                )
            box[2], box[3] = box[0] + part.shape[1], box[1] + part.shape[0]
            told = {"view": view, "box": box, "part": part, "middle": middle}
            told["ear"] = np.zeros(part.shape[:2], bool)
            if view != "front":
                y = (box[0] + np.arange(part.shape[1]) + 0.5 - middle) * unit * sign
                told["ear"][:, y > low[1] + 0.5 * deep] = True
            first, told["deep"] = self.drawn(corners, told)
            told["behind"] = np.where(first >= 0, np.where(skin[first], 2, 0), 0)
            told["head"], told["far"] = self.drawn(bald, told)
            self.views[view] = told

    def shown(self):
        return [o for o in self.ctx.view_layer.objects if o.type == "MESH" and not o.hide_render]

    def drawn(self, corners, told):
        axis, sign, depth, toward = SEEN[told["view"]]
        corners = _turned(corners, told["view"], self.turn.get(told["view"], 0))
        box, unit = told["box"], self.sheet["unit"]
        flat = np.stack(
            [
                corners[..., axis] * sign / unit + told["middle"] - box[0] - 0.5,
                self.sheet["ground"] - box[1] - corners[..., 2] / unit,
                corners[..., depth] * toward + 100,
            ],
            -1,
        )
        return raster.frontmost(flat, box[3] - box[1], box[2] - box[0])

    def _weigh(self):
        """What the drawing shows, and how much every pixel of it counts."""
        for told in self.views.values():
            told["drawn"] = likeness.drawing(told["part"], self.two)
            told["weight"], told["contested"] = np.ones(told["drawn"].shape), 0.0
        for name, told in self.views.items():
            for other, there in self.views.items():
                share = self.focus[name] / self.focus[other]
                if other == name or share >= 1 or not self.focus[other]:
                    continue
                against = self._against(told, there)
                told["weight"][against] = share**2
                told["contested"] = round(float(against.sum() / max((told["head"] >= 0).sum(), 1)), 3)

    def _against(self, told, there):
        """The pixels of one view whose point of the head the other view shows as the opposite."""
        axis, sign, depth, toward = SEEN[told["view"]]
        row, column = np.nonzero(told["head"] >= 0)
        at = np.zeros((len(row), 3))
        at[:, axis] = (told["box"][0] + column + 0.5 - told["middle"]) * self.sheet["unit"] * sign
        at[:, 2] = (self.sheet["ground"] - told["box"][1] - row) * self.sheet["unit"]
        at[:, depth] = (told["far"][row, column] - 100) * toward
        at = _turned(at, told["view"], -self.turn.get(told["view"], 0))
        across, way, deep, to = SEEN[there["view"]]
        # A side view stands for both sides of the head.
        if there["view"] != "front":
            at[:, 0] = np.abs(at[:, 0]) * -SEEN[there["view"]][3]
        at = _turned(at, there["view"], self.turn.get(there["view"], 0))
        x = np.round(
            at[:, across] * way / self.sheet["unit"] + there["middle"] - there["box"][0] - 0.5
        ).astype(int)
        y = np.round(self.sheet["ground"] - there["box"][1] - at[:, 2] / self.sheet["unit"]).astype(int)
        tall, wide = there["drawn"].shape
        inside = (x >= 0) & (x < wide) & (y >= 0) & (y < tall)
        x, y = np.clip(x, 0, wide - 1), np.clip(y, 0, tall - 1)
        visible = inside & (np.abs(there["far"][y, x] - (at[:, deep] * to + 100)) < 4 * self.sheet["unit"])
        one, two = told["drawn"][row, column], there["drawn"][y, x]
        out = np.zeros(told["drawn"].shape, bool)
        out[row, column] = visible & (one > 0) & (two > 0) & (one != two)
        return out

    def hair(self):
        """All triangles of the hair, the number of the lock each belongs to, and the names of the locks from 1 on."""
        self.ctx.view_layer.update()
        hair = bpy.data.collections[self.collection].objects
        parts, of, names = [], [], [""]
        for obj in [o for o in self.shown() if o.name in hair]:
            corners, groups = _triangles([obj]), [*(obj.get("groups") or [])]
            number = obj.data.attributes.get("lock")
            whose = [obj.name] * len(corners)
            if groups and number:
                obj.data.calc_loop_triangles()
                polygons = np.empty(len(obj.data.loop_triangles), np.int32)
                obj.data.loop_triangles.foreach_get("polygon_index", polygons)
                if len(polygons) == len(corners):  # modifiers make more: then only the object is known
                    whose = [groups[number.data[p].value] for p in polygons]
            names += [n for n in dict.fromkeys(whose) if n not in names]
            place = {n: names.index(n) for n in set(whose)}
            of += [place[n] for n in whose]
            parts.append(corners)
        return np.concatenate(parts), np.array(of), names

    def inked(self, skip):
        """The ink lines in the hair of the drawing against the edges of the model: what was missed and what is too much.
        `skip` {view: [[x0, y0, x1, y1], ...]} is what lies on the hair, a flower or a bow."""
        corners, of, names = self.hair()
        inside = bpy.data.collections[self.collection].objects
        others = _triangles([o for o in self.shown() if o.name not in inside])
        every, whose = np.concatenate([corners, others]), np.concatenate([of, np.zeros(len(others), int)])
        out = {}
        for view, told in self.views.items():
            whole = self.rgb.shape
            x0, y0, x1, y1 = told["box"]
            tall, wide = y1 - y0, x1 - x0
            box = [max(x0 - wide // 4, 0), max(y0 - tall // 2, 0)]
            box += [min(x1 + wide // 4, whole[1]), min(y1 + tall // 8, whole[0])]
            part = self.rgb[box[1] : box[3], box[0] : box[2]]
            key = (view, json.dumps(skip.get(view)))
            if key not in self.ink:
                is_hair = inklines.on_hair(likeness.kinds(part, self.two) == 1)
                for a, b, c, d in skip.get(view, []):
                    is_hair[
                        max(b - box[1], 0) : max(d - box[1], 0), max(a - box[0], 0) : max(c - box[0], 0)
                    ] = False
                self.ink[key] = inklines.lines(part, is_hair)
            first, deep = self.drawn(every, told | {"box": box})
            seen = _turned(every, view, self.turn.get(view, 0))
            normal = np.cross(seen[:, 1] - seen[:, 0], seen[:, 2] - seen[:, 0])
            normal /= np.linalg.norm(normal, axis=1)[:, None] + 1e-12
            lock = np.where(first >= 0, whose[first], 0)
            deep = np.where(first >= 0, deep, deep[first >= 0].max(initial=0.0)) / self.sheet["unit"]
            missed, extra, share = inklines.compare(
                self.ink[key], inklines.edges(lock, deep, normal[first]), lock > 0
            )

            def beside(at, lock=lock):
                y, x = (round(q) for q in at)
                near = lock[max(y - 6, 0) : y + 7, max(x - 6, 0) : x + 7]
                near = near[near > 0]
                return names[np.bincount(near).argmax()] if len(near) else ""

            out[view] = {
                "share": round(share, 3),
                "missed": [
                    {
                        "from": [round(p[0][0] + box[0]), round(p[0][1] + box[1])],
                        "to": [round(p[-1][0] + box[0]), round(p[-1][1] + box[1])],
                        "length": round(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())),
                        "lock": beside(p[len(p) // 2][::-1]),
                    }
                    for p in sorted(missed, key=len, reverse=True)
                ],
                "extra": [
                    {
                        "lock": beside([q.mean() for q in patch]),
                        "at": [
                            round(float(patch[1].mean()) + box[0]),
                            round(float(patch[0].mean()) + box[1]),
                        ],
                        "length": int(max(np.ptp(q) for q in patch)),
                    }
                    for patch in pixels.parts(pixels.grown(extra, 1), 12)
                    if max(np.ptp(q) for q in patch) >= 18
                ],
            }
        return out

    def measure(self, blame=True):
        """{view: {"same", "wrong", "masks", ...}}; without `blame` only how much is the same."""
        corners, of, names = self.hair()
        out = {}
        models = {}
        for view, told in self.views.items():
            first, deep = self.drawn(corners, told)
            before = (first >= 0) & (deep < told["deep"])
            models[view] = np.where(before, 1, told["behind"]), np.where(before, of[first], 0)
        if self.two is not None and any("weight" not in told for told in self.views.values()):
            self._weigh()
        if self.two is None:
            front = self.views.get("front")
            if front is None:
                raise ValueError("views 里要有 front：头发和皮肤的颜色从正面取")
            self.two = likeness.colours(front["part"], models["front"][0] == 1, models["front"][0] == 2)
            self._weigh()
        for view, told in self.views.items():
            model, lock = models[view]
            model = np.where(told["ear"] & (model == 2) & (told["drawn"] == 1), 0, model)
            out[view] = {
                "same": round(likeness.agreement(told["drawn"], model, told["weight"]), 4),
                "contested": told["contested"],
            }
            if not blame:
                continue
            wrong, masks = likeness.compare(told["drawn"], model, lock)
            x, y = told["box"][:2]
            out[view] |= {"box": told["box"], "masks": masks}
            out[view]["wrong"] = [
                {**w, "lock": names[w["lock"]], "at": [w["at"][1] + x, w["at"][0] + y]} for w in wrong
            ]
        return out

    def score(self, faces):
        return sum(f["same"] * self.focus[n] for n, f in faces.items()) / sum(self.focus.values())


class _Recipe:
    """A recipe file with its drawing: builds the pieces and measures them, for one step or for many."""

    def __init__(self, ctx, v):
        root = prefs.project_root()
        self.ctx, self.v, self.path = ctx, v, project_path(v["recipe"], root)
        self.style = json.loads(self.path.read_text(encoding="utf-8"))
        self.cages = {n: p for n, p in self.style["pieces"].items() if "cage" in p or "blades" in p}
        if not self.cages:
            raise ValueError("配方里要有 cage 或 blades 的发片")
        self.sheet = json.loads(project_path(v["lines"], root).read_text(encoding="utf-8"))
        self.middles = dict(self.sheet["views"]) | self.style.get("middle", {}) | json.loads(v["middle"])
        focus = {n: float(x) for n, x in json.loads(v["focus"]).items()}
        head = bpy.data.objects.get(v["head"])
        if head is None:
            raise ValueError(f"没有头 {v['head']}，先用 character.base")
        self.rgb = _drawing(v["sheet"])  # before the head moves: without a picture nothing may have changed
        if "head" in self.style:  # the hair was solved on this head after it had been moved to the drawing
            reading.settle(ctx, v["head"], self.style["head"])
        self.look = lambda turn, known=None: _Faces(
            ctx,
            head,
            self.sheet,
            self.middles,
            self.rgb,
            focus,
            v["collection"],
            turn,
            self.style.get("colours"),
            known,
        )
        self.faces = self.look(self.style.get("turn"))
        self.built = {}

    def settle(self, pieces):
        """Drawn side views are often turned a little toward the face. Held against a square one they never fit, whatever
        is done to the hair; so the turn that fits best is found once and stays in the recipe. So do the colours of hair
        and skin: read again under better hair they would shift the score."""
        if "turn" in self.style and "colours" in self.style:
            return
        self.make(pieces)
        self.style.setdefault("colours", [[round(float(x), 4) for x in c] for c in self.faces.two])
        if "turn" in self.style:
            self.faces = self.look(self.style["turn"], self.faces)
            return
        found = {}
        for view in [n for n in self.faces.focus if n != "front"]:
            same = {}
            for turns in (range(0, 31, 6), (-3, 3)):  # roughly first, then on both sides of the best
                best = max(same, key=same.get) if same else 0
                for turn in [best + t for t in turns]:
                    if 0 <= turn <= 30:
                        tried = self.look({view: turn}, self.faces)
                        same[turn] = tried.measure(blame=False)[view]["same"]
            best = max(same, key=same.get)
            found[view] = best if same[best] > same[0] + 0.02 else 0
        self.style["turn"] = found
        self.faces = self.look(found, self.faces)

    def make(self, pieces, stage="cut", dry=False):
        """(review, faces); a piece that is there already as asked for is left alone."""
        jobs = []
        for name, piece in pieces.items():
            text = json.dumps(_unfolded(piece, pieces), ensure_ascii=False)
            if self.built.get(name) != (text, stage) or name not in bpy.data.objects:
                keep = {k: self.v[k] for k in ("collection", "head")}
                center = json.dumps(self.style["center"])
                jobs.append(keep | {"name": name, "piece": text, "center": center, "stage": stage})
                self.built.pop(name, None)
        if dry and len(jobs) > 1:
            for job in jobs:
                _low(self.ctx, json.loads(job["piece"]), job)
        for job in jobs:
            _hair(self.ctx, job)
            self.built[job["name"]] = (job["piece"], stage)
        review = _hair_review(self.ctx, {"names": json.dumps(list(pieces))}).outputs["reports"]
        for name, piece in pieces.items():
            for below in piece.get("over", []):
                if below not in pieces:
                    raise ValueError(f"over 里没有叫 {below} 的发片")
                deep, where = self.pierced(name, below)
                if deep > 0.01:
                    what = f"被 {below} 顶穿，最深 {deep:.2f}，在正面图 {where}"
                    fix = "这片的 off 调大，或下面那片的边往里收、off 调小"
                    review[name] = [*review[name], {"step": "压住", "what": what, "fix": fix}]
        return review, self.faces.measure()

    def pierced(self, name, below):
        """How far the outer skin of the piece that lies on top is under the other one at its worst, and where."""
        tree = _tree(_triangles([bpy.data.objects[below]]).reshape(-1, 3))
        verts, center = bpy.data.objects[name].data.vertices, Vector(self.style["center"])
        worst, where = 0.0, None
        for v in verts[: len(verts) // 2]:  # the outer skin comes first
            way = (v.co - center).normalized()
            spot, _, _, far = tree.ray_cast(v.co, way, 0.5)
            if spot is not None and far > worst:
                worst, where = far, v.co
        if where is None:
            return 0.0, None
        middle, (ground, unit) = self.middles["front"], (self.sheet["ground"], self.sheet["unit"])
        return worst, [round(middle + where.x / unit), round(ground - where.z / unit)]

    def short(self, faces):
        return [n for n, f in faces.items() if f["same"] < SAME[n]]

    def save(self, pieces):
        style = self.style | {"pieces": self.style["pieces"] | pieces}
        self.path.write_text(json.dumps(style, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    def told(self, review, faces):
        said = [f"{n} {w['step']}：{w['what']}（{w['fix']}）" for n, x in review.items() for w in x]
        for view in self.short(faces):
            said.append(f"{view} 露脸重合 {faces[view]['same']:.0%}，要到 {SAME[view]:.0%}")
        ready = not said
        for view, face in faces.items():
            if face["contested"] >= 0.01:
                said.append(f"{view} 有 {face['contested']:.0%} 的地方和重点视图画得矛盾，已按重点折中")
            for w in face["wrong"][:4]:
                what = "挡住了脸" if w["kind"] == "over" else "旁边缺头发"
                said.append(f"{view} {w['lock']} {what} 宽{w['wide']}高{w['tall']} 在{w['at']}")
        self.known = self.faces.inked(self.style.get("skip", {}))
        for view, told in self.known.items():
            said.append(f"{view} 原图的束边认出 {told['share']:.0%}")
            for m in told["missed"][:4]:
                where = f"{m['from']}到{m['to']} 长{m['length']}"
                said.append(f"{view} 漏了一条束边 {where}，在 {m['lock'] or '没有头发的地方'} 旁边")
            for m in told["extra"][:3]:
                said.append(f"{view} {m['lock']} 多出一条原图没有的边 长{m['length']} 在{m['at']}")
        return ready, said

    def outputs(self, review, faces):
        return {
            "reports": review,
            "faces": {n: {k: x for k, x in f.items() if k not in ("masks", "box")} for n, f in faces.items()},
            "score": round(self.faces.score(faces), 4),
            "strands": self.known,
            "turn": self.faces.turn,
            "picture": _marked(
                self.ctx, faces, self.sheet, self.middles, self.rgb, self.v["zoom"], self.faces.turn
            ),
        }


# How much of the open face has to agree. After the head gates of qinglong-CPP3Dmodeling-skills (0.78 and 0.66).
SAME = {"front": 0.78, "right": 0.66, "left": 0.66}


def _sheet_parts(ctx, v):
    """The drawing taken apart: every lock, and the skin, as a part of its own."""
    root, rgb = prefs.project_root(), _drawing(v["sheet"])
    box, two = _box(json.loads(v["box"]), rgb.shape, least=20), drawing.pick(rgb, json.loads(v["colours"]))
    part = rgb[box[1] : box[3], box[0] : box[2]]
    kind = likeness.kinds(part, two)
    shift = lambda p: [p[0] - box[0], p[1] - box[1]]  # noqa: E731
    is_hair = inklines.on_hair(kind == 1, 2)
    skin = np.zeros(kind.shape, bool)
    for patch in pixels.parts(landmarks.skin_of(part, two), v["least"]):
        skin[patch] = True
    for a, b, c, d in json.loads(v["skip"]):
        is_hair[max(b - box[1], 0) : max(d - box[1], 0), max(a - box[0], 0) : max(c - box[0], 0)] = False
    cuts = [[shift(p) for p in line] for line in json.loads(v["cuts"])]
    found = inklines.lines(part, is_hair)
    number = inklines.pieces(is_hair, found, v["border"], cuts)
    if not number.any():
        raise ValueError("box 里一束头发也没有：colours 的 hair 要点在平涂的头发上，box 要框住头发")
    # An eye or an ear is its box without the locks that hang into it. An orange iris is no hair.
    fine, features = inklines.FINE, {}
    sizes = np.bincount(number.ravel(), minlength=number.max() + 1)
    for name, (a, b, c, d) in json.loads(v["features"]).items():
        inside = np.zeros(number.shape, bool)
        inside[
            max(b - box[1], 0) * fine : max(d - box[1], 0) * fine,
            max(a - box[0], 0) * fine : max(c - box[0], 0) * fine,
        ] = True
        if not inside.any():
            raise ValueError(f"features 的 {name} 不在 box 里")
        within = np.bincount(number[inside], minlength=len(sizes)) > 0.8 * np.maximum(sizes, 1)
        within[0] = True
        features[str(name)] = inside & within[number]
    for mask in features.values():
        number[mask] = 0
    kept = np.unique(number[number > 0])  # number the locks that are left without gaps
    number = np.where(number > 0, np.searchsorted(kept, number) + 1, 0)
    names = {str(k): str(n) for k, n in json.loads(v["names"]).items()}
    if wrong := [k for k in names if not k.isdigit() or not 1 <= int(k) <= number.max()]:
        raise ValueError(f"names 里没有这些编号：{wrong}，有 1 到 {number.max()}")
    big = np.repeat(np.repeat(part, fine, 0), fine, 1)
    shown, parts, flat = big.copy(), {}, np.repeat(np.repeat(skin, fine, 0), fine, 1)
    masks = {}
    for k in range(1, number.max() + 1):
        masks.setdefault(names.get(str(k), str(k)), np.zeros(number.shape, bool))
        masks[names.get(str(k), str(k))] |= number == k
    folder = project_path(v["out"], root)
    folder.mkdir(parents=True, exist_ok=True)
    whorl = shift(json.loads(v["whorl"])) if v["whorl"] else None
    if clash := set(masks) & (set(features) | {"skin"}):
        raise ValueError(f"这些名字用了两次：{sorted(clash)}")
    for mask in features.values():
        flat &= ~mask
    masks |= ({"skin": flat} if flat.any() else {}) | features
    for i, (name, mask) in enumerate(masks.items()):
        rows, columns = np.nonzero(mask)
        area = len(rows) / fine**2
        if name.isdigit() and area < v["least"]:
            continue
        tint = np.array(colorsys.hsv_to_rgb(i * 0.381 % 1, 0.85, 1.0))
        if name != "skin":
            shown[mask] = shown[mask] * 0.35 + tint * 0.65
        y0, y1, x0, x1 = rows.min(), rows.max() + 1, columns.min(), columns.max() + 1
        cut = np.concatenate([big[y0:y1, x0:x1], mask[y0:y1, x0:x1, None].astype(float)], 2)
        file = folder / f"{v['view']}_{re.sub(r'[^0-9A-Za-z一-鿿._-]', '_', name)}.png"
        _picture(cut, file)
        told = {
            "file": file.relative_to(root).as_posix(),
            "area": round(area),
            "box": [
                round(float(q))
                for q in (x0 / fine + box[0], y0 / fine + box[1], x1 / fine + box[0], y1 / fine + box[1])
            ],
        }
        if name != "skin" and name not in features and whorl is not None:
            home = lambda p: [round(p[0] / fine + box[0], 1), round(p[1] / fine + box[1], 1)]  # noqa: E731
            told["spine"] = [
                {
                    "middle": home(q["middle"]),
                    "sides": [home(e) for e in q["sides"]],
                    "wide": q["wide"] / fine,
                }
                for q in inklines.spine(mask, [w * fine for w in whorl])
            ]
        parts[name] = told
    for k in range(1, number.max() + 1):
        rows, columns = np.nonzero(number == k)
        if len(rows) / fine**2 >= v["least"]:
            i = ((rows - rows.mean()) ** 2 + (columns - columns.mean()) ** 2).argmin()
            size = photo.letters(k).shape
            photo.write(shown, columns[i] - size[1] // 2, rows[i] - size[0] // 2, k)
    data = folder / f"{v['view']}.json"
    data.write_text(
        json.dumps({"view": v["view"], "box": box, "parts": parts}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    message = f"拆出 {len(parts)} 块；同一束被切开的用 names 起同一个名字，连在一起的用 cuts 补一刀"
    return Result(
        True,
        message,
        {
            "picture": _picture(np.hstack([big, shown])),
            "data": data.relative_to(root).as_posix(),
            "parts": parts,
        },
    )


def _hair_step(ctx, v):
    work = _Recipe(ctx, v)
    tries = json.loads(v["change"])
    tries = tries if isinstance(tries, list) else [tries]
    if not 1 <= len(tries) <= 12:
        raise ValueError("change 给一个改动，或 1 到 12 个改动的列表")
    # Work out every change before building one, so a wrong name in the last costs nothing.
    options = [_changed(work.cages, change) for change in tries]
    work.settle(work.cages)
    rows, best = [], None
    if len(options) > 1:  # when nothing that is tried is better, everything stays as it was
        review, faces = work.make(work.cages)
        best = ((sum(len(x) for x in review.values()), -work.faces.score(faces)), -1, work.cages)
    for k, pieces in enumerate(options):
        try:
            review, faces = work.make(pieces, dry=len(options) == 1)
        except ValueError as error:
            if len(options) == 1:
                raise
            rows.append({"change": tries[k], "error": str(error)})
            continue
        faults = sum(len(x) for x in review.values())
        rows.append({"change": tries[k], "faults": faults, "same": {n: f["same"] for n, f in faces.items()}})
        rank = (faults, -work.faces.score(faces))
        if best is None or rank < best[0]:
            best = (rank, k, pieces)
    if best is None:
        raise ValueError("一个都做不出来：" + "；".join(r["error"] for r in rows))
    _, chosen, pieces = best
    review, faces = work.make(pieces)
    ready, said = work.told(review, faces)
    held = v["stage"] == "mesh" and not ready and not v["anyway"]
    if v["stage"] == "mesh" and not held:
        review, faces = work.make(pieces, "mesh")
        said = work.told(review, faces)[1]
    if pieces != work.cages:  # another form: large changes may pay again
        work.style.pop("scale", None)
    work.save(pieces)
    message = "合格" if ready else "还不能加线" if held else "还没合格"
    if len(options) > 1:
        kept = f"留第 {chosen + 1} 组" if chosen >= 0 else "都不如原来，保持原样"
        message = f"试了 {len(options)} 组，{kept}；" + message
    stage = {
        "passed": ready,
        "stage": "cut" if held else v["stage"],
        "tries": rows if len(options) > 1 else [],
    }
    return Result(True, "；".join([message, *said]), stage | work.outputs(review, faces))


def _hair_fit(ctx, v):
    work = _Recipe(ctx, v)
    if solved := [n for n, p in work.cages.items() if "blades" in p]:
        raise ValueError(
            f"character.hair_fit 只调 cage 的发片，{'、'.join(solved)} 是 blades：哪束不对就改它的笔画，"
            "用 character.hair_read 重解，或用 character.hair_step 改这一束"
        )
    path = project_path(v["memory"], prefs.project_root())
    path.parent.mkdir(parents=True, exist_ok=True)  # what was learned is written last, after all the work
    memory = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    kinds, runs = memory.setdefault("kinds", {}), memory.setdefault("runs", [])
    work.settle(work.cages)
    # What was read off the drawing stays with the recipe, so that many runs together cannot wander off.
    read = work.style.setdefault("read", json.loads(json.dumps(work.cages)))
    if refine.shape(read) != refine.shape(work.cages):
        read = work.style["read"] = json.loads(json.dumps(work.cages))  # locks came or went: read anew

    def measure(pieces):
        review, faces = work.make(pieces)
        blame = {}

        def owe(lock, why, size):
            wrong = blame.setdefault(lock, {})
            wrong[why] = wrong.get(why, 0) + size

        for name, face in faces.items():
            for w in face["wrong"]:
                owe(w["lock"], w["kind"], w["size"] * work.faces.focus[name])
        for lock in refine.locks_of(pieces):  # a lock whose form is at fault is worth a look as well
            if any(lock in w["what"] for wrong in review.values() for w in wrong):
                owe(lock, "form", 500)
        faults = sum(len(x) for x in review.values())
        return {"score": work.faces.score(faces), "faults": faults, "blame": blame}

    before = measure(work.cages)
    done = refine.run(work.cages, read, measure, kinds, v["seconds"], work.style.get("scale", 1.0))
    pieces, state = done["pieces"], done["state"]
    work.style["scale"] = done["scale"]
    review, faces = work.make(pieces)
    work.save(pieces)
    ready, said = work.told(review, faces)
    after = work.faces.score(faces)
    runs.append(
        {
            "recipe": v["recipe"],
            "from": round(before["score"], 4),
            "to": round(after, 4),
            "state": state,
            "builds": done["builds"],
            "kept": done["kept"],
        }
    )
    del runs[:-50]
    path.write_text(json.dumps(memory, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    how = {
        "more": "时间到，还能变好：再跑一次",
        "stuck": "单改数字已经没有用了：看图，改分组或加减一束，再跑",
    }[state]
    message = f"{'合格' if ready else '还没合格'}；试了 {done['builds']} 次，留下 {len(done['kept'])} 处，"
    message += f"总分 {before['score']:.1%} → {after:.1%}；{how}"
    stage = {"passed": ready, "state": state, "kept": done["kept"], "builds": done["builds"]}
    return Result(True, "；".join([message, *said]), stage | work.outputs(review, faces))


def _marked(ctx, faces, sheet, middles, rgb, zoom, turn):
    """One row per view: the drawing, the model in clay, and the drawing with hair over skin red, skin for hair blue."""
    shown = [o for o in ctx.view_layer.objects if o.type == "MESH" and not o.hide_render]
    rows = []
    for view, face in faces.items():
        x0, y0, x1, y1 = face["box"]
        fine = {
            "unit": sheet["unit"] / zoom,
            "ground": sheet["ground"] * zoom,
            "views": {view: middles[view] * zoom},
        }
        ids, deep, normal = _seen(shown, view, fine, [q * zoom for q in face["box"]], _spin(view, turn), True)
        clay = trace.model_lines(np.where(ids < 0, -1, 0), deep / fine["unit"], normal)[1]
        part = rgb[y0:y1, x0:x1]
        over, bare = face["masks"]
        told = part * 0.6 + 0.4
        told[over], told[bare] = (0.9, 0.1, 0.1), (0.1, 0.3, 1.0)
        big = [np.repeat(np.repeat(p, zoom, 0), zoom, 1) for p in (part, told)]
        rows.append(np.hstack([big[0], clay, big[1]]))
    wide = max(r.shape[1] for r in rows)
    return _picture(
        np.vstack([np.pad(r, ((0, 0), (0, wide - r.shape[1]), (0, 0)), constant_values=1) for r in rows])
    )


# A soft edge bent as far as cage.SMEAR moves by a tenth of a face when subdivided, and both ways add up.
MOVED = 0.15


def _hold(obj, levels=2):
    """How far a subdivision modifier would take the points of a finished mesh off its skin, also as a share of its edges.
    Points that only slide along the skin, as rows of uneven length do, leave the form as it is."""

    def points():
        graph = bpy.context.evaluated_depsgraph_get()
        evaluated = obj.evaluated_get(graph)
        out = np.array([p.co for p in evaluated.to_mesh().vertices])
        evaluated.to_mesh_clear()
        return out

    bpy.context.view_layer.update()
    before = points()
    ends = np.array([e.vertices for e in obj.data.edges])
    size = float(np.median(np.linalg.norm(before[ends[:, 0]] - before[ends[:, 1]], axis=1)))
    skin = BVHTree.FromPolygons(before.tolist(), [tuple(p.vertices) for p in obj.data.polygons])
    modifier = add_subdivision(obj, levels)
    try:
        bpy.context.view_layer.update()
        move = np.array([skin.find_nearest(p)[3] for p in points()[: len(before)].tolist()])
    finally:
        obj.modifiers.remove(modifier)
    return {"move": round(float(move.max()), 4), "share": round(float(move.max()) / size, 3)}


SEEN = {"front": (0, 1, 1, 1), "back": (0, -1, 1, -1), "right": (1, 1, 0, -1), "left": (1, -1, 0, 1)}


def _low(ctx, piece, v):
    """The low mesh of a piece, whichever way it is told."""
    return (
        _low_blades(ctx, dict(piece["blades"]), v)
        if "blades" in piece
        else _low_cage(ctx, dict(piece["cage"]), v)
    )


def _low_blades(ctx, spec, v):
    """A sheet of locks as `character.hair_read` solves them; see blade.py."""
    loops, step = spec.pop("loops", 3), float(spec.pop("step", 0.24))
    if not isinstance(loops, int) or not 1 <= loops <= 4 or not 0.05 <= step <= 1:
        raise ValueError("blades 的 loops 是 1 到 4 的整数，step 是 0.05 到 1")
    center = json.loads(v["center"])
    try:
        verts, faces, creases, owner, measured, lines = blade.build(
            spec, center, loops if v["stage"] == "mesh" else 1, step, form=v["stage"] == "form"
        )
    except (TypeError, KeyError, IndexError) as error:
        raise ValueError(
            f'blades 是 {{"root": [x, y, z], "blades": [{{"name", "tip", "bend", "roll", "tilt", "wide", "peak", "taper"}}], "notches": [...]}}：{error}'
        ) from None
    tree = _skin(ctx, v.get("head", "Doll.Head"))
    measured["sunk"] = _sunk(tree, verts, faces, owner, measured["groups"], center)
    return verts, faces, creases, measured | {"owner": owner}, lines


def _skin(ctx, name):
    """What hair must not go into: the head with the eyes that fill its holes."""
    try:
        _nearest(ctx, name)
    except NoHead as error:
        raise ValueError(str(error).replace("hug", "头发")) from None
    group = name.rsplit(".", 1)[0] + "."
    skin = [
        o for o in ctx.view_layer.objects if o.type == "MESH" and (o.name == name or o.name.startswith(group))
    ]
    return _tree(_triangles([o for o in skin if not o.hide_render]).reshape(-1, 3))


def _low_cage(ctx, spec, v):
    """A cage whose points are read off one view: the depth is the head there plus how far the hair stands off."""
    loops, whorl = spec.pop("loops", 2), spec.pop("whorl", None)
    spec["loops"] = loops if v["stage"] == "mesh" else 1
    if not isinstance(loops, int) or not 1 <= loops <= 4:
        raise ValueError("cage 的 loops 是 1 到 4 的整数")
    name = v.get("head", "Doll.Head")
    tree = _skin(ctx, name)
    try:
        parts = [dict(p) for p in spec.pop("parts", [spec])]
        for part in parts:
            part["place"] = _reader(
                tree, part.pop("view", "front"), part.pop("pixels", (0, 0, None)), part.pop("turn", 0)
            )
        if whorl is not None:
            read = _reader(tree, whorl.get("view", "front"), whorl.get("pixels", (0, 0, None)))
            whorl = read(whorl["at"], whorl.get("off", 0.05))
        shared = {k: spec[k] for k in ("step", "thickness", "loops", "joins") if k in spec}
        middle = Vector(json.loads(v["center"]))

        def clear(point):
            at = Vector(point)
            spot, _, _, far = tree.find_nearest(at)
            return far if (at - spot).dot(at - middle) >= 0 else -far

        own = {"top", "locks", "place", "folds", "tip"}
        if extra := {k for p in parts for k in p} - own - set(shared):
            raise ValueError(f"cage 里不认识的字段：{sorted(extra)}")
        verts, faces, creases, owner, measured, lines = cage.build(
            parts=parts,
            whorl=whorl,
            center=json.loads(v["center"]),
            form=v["stage"] == "form",
            clear=clear,
            **shared,
        )
    except (TypeError, KeyError, IndexError) as error:
        raise ValueError(
            'cage 是 {"view", "pixels"?, "step"?, "whorl"?: {"view", "pixels"?, "at", "off"}, "top": [{"seams", "off", "round"}], '
            '"locks": [{"name", "faces", "to", "off", "curl"?, "tuck"?, "taper"?, "fork"?, "split"?}], "folds"?, "tip"?}；'
            f'几片合成一张网用 "parts": [每片自己的 view、pixels、top、locks、folds、tip]，"joins"?: [相邻两片的折角]：{error}'
        ) from None
    measured["sunk"] = _sunk(tree, verts, faces, owner, measured["groups"], json.loads(v["center"]))
    return verts, faces, creases, measured | {"owner": owner}, lines


def _sunk(tree, verts, faces, owner, names, center):
    """The locks whose outer skin goes into the head, and how deep: {name: depth}."""
    deep, seen = {}, {}
    for face, k in zip(faces, owner, strict=False):  # the outer skin comes first
        for i in face:
            if i not in seen:
                at = Vector(verts[i])
                spot, _, _, far = tree.find_nearest(at)
                seen[i] = far if (at - spot).dot(at - Vector(center)) < 0 else 0
            if seen[i] > 0.005:
                deep[names[k]] = max(deep.get(names[k], 0), round(seen[i], 3))
    return deep


VOLUME = 0.8  # how far outside the outline of the head a point of the hair may lie


def _reader(tree, view, pixels, turn=0):
    """place(point, off) for one view: a point of the drawing, `off` in front of what the view sees of the head. `turn`:
    by how many degrees a side view is turned toward the face."""
    if view not in SEEN:
        raise ValueError(f"cage 的 view 只能是 {sorted(SEEN)}")
    if not isinstance(turn, (int, float)) or abs(turn) > 45 or (turn and view not in ("right", "left")):
        raise ValueError("cage 的 turn 是侧面图往前转了几度，-45 到 45，只有 right、left 能写")
    axis, sign, depth, toward = SEEN[view]
    middle, ground, unit = pixels
    way = np.zeros(3)
    way[depth] = toward
    way = Vector(_turned(way, view, -turn))

    def place(point, off):
        across, up = (
            (point[0], point[1]) if unit is None else ((point[0] - middle) * unit, (ground - point[1]) * unit)
        )
        at = np.array([0.0, 0.0, up])
        at[axis] = across * sign
        at = Vector(_turned(at, view, -turn))
        spot, *_ = tree.ray_cast(at - way * 1e3, way)
        if spot is None:  # hair stands above the outline of the head: as deep as the outline is there
            spot = at
            for _ in range(60):
                near, _, _, far = tree.find_nearest(spot)
                step = (near - spot).dot(way)
                spot = spot + way * step
                if abs(step) < 1e-4:
                    break
            if far > VOLUME:
                where = [round(float(x), 2) for x in point]
                raise ValueError(f"cage 的点 {where} 在这个视图里离头 {far:.2f}，太远了，像是读错了点")
        return np.array(spot - way * off)

    return place


def _cut_sheet(spec, center):
    try:
        verts, faces, creases, owner, measured = shell.build(**spec, center=center)
    except (TypeError, KeyError, IndexError) as error:
        raise ValueError(
            f'shell 是 {{"guides", "sections", "step"?, "parting"?, "flips"?, ...}}：{error}'
        ) from None
    lines = [np.asarray(g, float) for g in spec["guides"]]
    pairs = [(lines[i], lines[min(i + 1, len(lines) - 1)]) for i in range(0, len(lines), 2)]
    return verts, faces, creases, measured | {"owner": owner}, pairs


def _locks_of(faces, count, clumps, first, owner=None):
    """The number of the lock every face belongs to: outer skin, inner skin in the same order, then the walls."""
    skin = sum(max(f) < count for f in faces)
    lock = [first + (min(i * clumps // skin, clumps - 1) if owner is None else owner[i]) for i in range(skin)]
    owner = {
        frozenset(edge): n
        for face, n in zip(faces, lock, strict=False)
        for edge in zip(face, (*face[1:], face[0]), strict=True)
    }
    return lock * 2 + [owner[frozenset(face[:2])] for face in faces[2 * skin :]]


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
    blobs = pixels.parts(mask, corners=True)
    if not blobs:
        raise ValueError("图中没有找到主体，背景需要是纯色或透明")
    main = [[b] for b in blobs if len(b[0]) > len(blobs[0][0]) * 0.2]
    boxes = [(blob[1].min(), blob[1].max() + 1) for (blob,) in main]
    for blob in blobs[len(main) :]:
        x = blob[1].mean()
        gaps = [max(a - x, x - b, 0) for a, b in boxes]
        if min(gaps) < mask.shape[1] * 0.03:
            main[gaps.index(min(gaps))].append(blob)
    out = []
    for group in sorted(main, key=lambda g: min(columns.min() for _, columns in g)):
        figure = np.zeros_like(mask)
        for blob in group:
            figure[blob] = True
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


def _subject(data, threshold):
    edge = np.concatenate([data[0], data[-1], data[:, 0], data[:, -1]])
    return np.abs(data - np.median(edge, axis=0)).max(axis=2) > threshold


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
    figures = _figures(_subject(_pixels(image), sheet["threshold"]))
    corners = _triangles(objects)
    bodies = [  # the feet of the figure compared: its own body, also when only hair or clothes are named
        o
        for o in ctx.view_layer.objects
        if o.name.endswith("Doll.Body")
        and not o.hide_render
        and (not names or any(n.startswith(o.name.removesuffix("Doll.Body")) for n in names))
    ]
    stand = _triangles(bodies) if bodies else corners
    report, strips = {}, []
    for (name, view), figure in zip(sheet["views"].items(), figures, strict=True):
        axis, sign, *_ = SEEN[name]
        floor, scale = view["box"][3], sheet["scale"]

        def cast(
            points,
            axis=axis,
            sign=sign,
            floor=floor,
            scale=scale,
            middle=view["center_px"],
            shape=figure.shape,
        ):
            flat = np.stack(
                [points[..., axis] * sign / scale + middle, floor - points[..., 2] / scale], axis=-1
            )
            return raster.covered(flat - 0.5, *shape)  # a pixel's middle at whole numbers

        # A side view is placed by its feet, which need not be the model's origin: put the model's feet there.
        feet = slice(int(floor - 0.03 * (floor - view["box"][1])), floor)
        under = np.flatnonzero(cast(stand)[feet].any(axis=0))
        slide = (view["center_px"] - float(under.mean())) * scale if len(under) else 0.0
        model = cast(corners + np.eye(3)[axis] * sign * slide)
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
        report[name] = {"iou": round(float(both / either), 3), "slid": round(slide, 4), "bands": bands}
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
    _picture(canvas, prefs.project_root() / relative)
    message = "轮廓重合 " + "，".join(f"{k} {r['iou']:.0%}" for k, r in report.items())
    return Result(
        True,
        message,
        {"views": report, "band_columns": ["height", "sheet", "model"], "path": relative.as_posix()},
    )


def _picture(rgb, target=None):
    """Save rows of 0..1 rgb or rgba, top first, as PNG: under .mrelay/renders, returning the project path, or to `target`."""
    relative = Path(".mrelay") / "renders" / f"lines-{uuid4().hex[:8]}.png"
    target = target or prefs.project_root() / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(photo.encode_png(rgb))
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
    rgb = _drawing(v["path"])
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


def _corner_normals(objects):
    """The shading normal at every corner of every triangle, in the order of `_triangles`."""
    graph, parts = bpy.context.evaluated_depsgraph_get(), []
    for obj in objects:
        evaluated = obj.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        if mesh is None:
            continue
        mesh.calc_loop_triangles()
        index = np.empty(len(mesh.loop_triangles) * 3, np.int32)
        mesh.loop_triangles.foreach_get("loops", index)
        out = np.empty(len(mesh.loops) * 3, np.float32)
        mesh.corner_normals.foreach_get("vector", out)
        turned = out.reshape(-1, 3) @ np.linalg.inv(np.array(obj.matrix_world)[:3, :3])
        parts.append(turned[index].reshape(-1, 3, 3))
        evaluated.to_mesh_clear()
    return np.concatenate(parts)


def _seen(objects, view, sheet, box, spin=None, smooth=False, faces=None):
    """What the camera sees at every pixel of the box: object number, depth and normal. Works without a GPU.

    `spin` (3x3) turns the scene first, for a view that is not square to the axes. `smooth` gives the normals the
    viewport shades with instead of those of the flat triangles. A list as `faces` gets the number of the triangle
    at every pixel, in the order of `_triangles`.
    """
    axis, sign, depth, toward = SEEN[view]
    parts = [_triangles([o]) for o in objects]
    corners = np.concatenate(parts)
    if spin is not None:
        corners = corners @ np.asarray(spin).T
    if smooth:
        shade = _corner_normals(objects)
        if spin is not None:
            shade = shade @ np.asarray(spin).T
    owner = np.repeat(np.arange(len(parts)), [len(p) for p in parts])
    x0, y0, x1, y1 = box
    unit, middle = sheet["unit"], sheet["views"][view]
    start = (corners[..., depth] * toward).min() - 1
    # Corners in pixels of the box, a pixel's middle at whole numbers, and how far away they are.
    flat = np.stack(
        [
            corners[..., axis] * sign / unit + middle - x0 - 0.5,
            sheet["ground"] - y0 - corners[..., 2] / unit,
            corners[..., depth] * toward - start,
        ],
        -1,
    )
    first, deep = raster.frontmost(flat, y1 - y0, x1 - x0)
    deep = np.where(first < 0, 1e3, deep)  # a number, so that one can take the difference of two pixels
    if faces is not None:
        faces.append(first)
    ids = np.where(first < 0, -1, owner[first])
    normal, hits = np.zeros((*ids.shape, 3)), np.zeros((*ids.shape, 3))
    there = ids >= 0
    a, b, c = np.moveaxis(corners[first[there]].astype(float), 1, 0)
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-30
    normal[there] = np.where(n[:, [depth]] * toward < 0, n, -n)
    row, column = np.nonzero(there)
    hits[there, axis] = (x0 + column + 0.5 - middle) * unit * sign
    hits[there, 2] = (sheet["ground"] - y0 - row) * unit
    hits[there, depth] = (deep[there] + start) * toward
    if smooth:
        found = ids >= 0
        a, b, c = np.moveaxis(corners[first[found]], 1, 0) - hits[found]
        share = np.stack([np.linalg.norm(np.cross(x, y), axis=1) for x, y in ((b, c), (c, a), (a, b))], 1)
        mixed = (share[..., None] * shade[first[found]]).sum(1)
        mixed /= np.linalg.norm(mixed, axis=1)[:, None] + 1e-12
        normal[found] = np.where(mixed[:, [depth]] * toward < 0, mixed, -mixed)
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
    rgb = _drawing(v["sheet"])
    _box(box, rgb.shape)  # it may stick out, but not lie beside the drawing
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
    border = _borders(ids)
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
    off = _off(pieces, solid, tall)
    faces = sum(2 * len(o.data.polygons) for o in pieces)
    if caps := [f"{n} {x:.0%}" for n, x in off.items() if x > 0.09]:
        wrong.append(f"脸旁边悬空，像帽檐：{'、'.join(caps)}（离头，占头高）；给走向线加 hug 贴住头")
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
            "off": off,
            "triangles": faces,
            "colors": {o.name: [round(float(c), 2) for c in colors[i]] for i, o in enumerate(pieces)},
            "picture": _picture(paper),
        },
    )


def _off(pieces, solid, tall):
    """How far every piece stands off what lies under it beside the face, head or other hair, as a share of the head."""
    skins = [_triangles([o]).reshape(-1, 3) for o in pieces]
    low, high = solid.min(0), solid.max(0)
    out = {}
    for n, (obj, skin) in enumerate(zip(pieces, skins, strict=True)):
        if obj.get("loose"):  # strands are meant to fly
            continue
        spots = skin.reshape(-1, 3, 3).mean(1)
        # Over the crown a parting stands up by design, and behind the ears long hair falls free.
        beside = (spots[:, 2] > low[2] + 0.12 * tall) & (spots[:, 2] < high[2] - 0.2 * tall)
        spots = spots[beside & (spots[:, 1] < (low + high)[1] / 2)]
        if len(spots) < 40:
            continue
        rest = np.vstack([*(s for k, s in enumerate(skins) if k != n), solid])
        tree = BVHTree.FromPolygons(
            [tuple(p) for p in rest], [(i, i + 1, i + 2) for i in range(0, len(rest), 3)]
        )
        far = [tree.find_nearest(Vector(p))[3] for p in spots[:: max(1, len(spots) // 1000)]]
        out[obj.name] = round(float(np.percentile(far, 90) / tall), 3)
    return out


ANGLES = {"oblique": (-38, 14), "oblique_left": (38, 14), "behind": (142, 16), "top": (0, 62)}


LIGHTS = np.array([(-0.7, 0.3, 0.65), (0.7, 0.3, 0.65)])


def _side_by_side(ctx, v):
    root = prefs.project_root()
    sheet = json.loads(project_path(v["lines"], root).read_text(encoding="utf-8"))
    if not {"unit", "ground", "views"} <= set(sheet):
        raise ValueError("lines 要用 character.trace 写出的文件")
    middles = dict(sheet["views"]) | json.loads(v["middle"])
    names = [x.strip() for x in v["views"].split(",") if x.strip()]
    if not names or len(names) > 6 or set(names) - set(VIEWS) - set(ANGLES):
        raise ValueError(f"views 给 1 到 6 个，可用 {[*VIEWS, *ANGLES]}")
    try:
        x0, y0, x1, y1 = (int(x) for x in json.loads(v["frame"]))
    except (ValueError, TypeError):
        raise ValueError("frame 是 [中线往左, 上, 中线往右, 下]，原图像素，左边写负数") from None
    zoom = v["zoom"]
    if x1 <= x0 or y1 <= y0 or (x1 - x0) * (y1 - y0) * zoom**2 * len(names) > 3_000_000:
        raise ValueError("框太大或是空的；所有视图加起来最多 300 万像素")
    ctx.view_layer.update()
    objects = [o for o in ctx.view_layer.objects if o.type == "MESH" and not o.hide_render]
    if not objects:
        raise ValueError("场景里没有要看的网格")
    rgb = _drawing(v["sheet"])
    unit, ground = sheet["unit"] / zoom, sheet["ground"] * zoom
    box = [x * zoom for x in (x0, y0, x1, y1)]
    upper, lower = [], []
    for name in names:
        paper = np.ones((y1 - y0, x1 - x0, 3))
        if name in VIEWS:
            view, spin = name, None
            if name in middles:
                left = round(middles[name]) + x0
                rows = slice(max(y0, 0), max(min(y1, rgb.shape[0]), 0))
                columns = slice(max(left, 0), max(min(left + x1 - x0, rgb.shape[1]), 0))
                part = rgb[rows, columns]
                if part.size:
                    a, b = rows.start - y0, columns.start - left
                    paper[a : a + part.shape[0], b : b + part.shape[1]] = part
        else:
            view = "front"
            yaw, pitch = (np.radians(x) for x in ANGLES[name])
            # Turn about the middle of the frame's height, so a tilted view stays in the frame.
            spin = np.array(Matrix.Rotation(pitch, 3, "X") @ Matrix.Rotation(-yaw, 3, "Z"))
        shift = 0.0
        if spin is not None:
            height = (sheet["ground"] - (y0 + y1) / 2) * sheet["unit"]
            shift = height * (1 - spin[2][2]) / unit
        look = {"unit": unit, "ground": ground - shift, "views": {view: 0}}
        ids, deep, normal = _seen(objects, view, look, box, spin, smooth=True)
        clay = trace.model_lines(np.where(ids < 0, -1, 0), deep / unit, normal)[1]
        if v["look"] != "clay":
            axis, sign, depth, toward = SEEN[view]
            seen = np.stack([normal[..., axis] * sign, normal[..., 2], -normal[..., depth] * toward], -1)
            drawn = (clay == 0.1) | (ids < 0)[..., None]
        if v["look"] == "normal":
            clay = np.where(drawn, clay, seen / 2 + 0.5)
        elif (
            v["look"] == "toon"
        ):  # one light from each side: a shadow edge shows every unevenness of the normals
            clay = np.hstack(
                [
                    np.where(drawn, clay, np.where((seen @ light)[..., None] > 0.45, 0.95, 0.6))
                    for light in LIGHTS
                ]
            )
        lower.append(clay)
        paper = np.repeat(np.repeat(paper, zoom, 0), zoom, 1)
        upper.append(np.hstack([paper, paper]) if v["look"] == "toon" else paper)
    board = np.vstack([np.concatenate(upper, 1), np.concatenate(lower, 1)])
    return Result(
        True,
        f"原图在上，模型在下，同一比例：{'、'.join(names)}",
        {
            "picture": _picture(board),
            "views": names,
            "drawn": [n for n in names if n in VIEWS and n in middles],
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
        id="character.hair_groups",
        label="头发分色",
        description="Look at the hair by color before anything else: one hue for a group, one shade for a lock, the same "
        "color over the user's drawing (top) and on the model with its mesh lines (bottom), at one scale. Compare "
        "where every color starts and ends. Groups are the names of the sections of a shell, else the pieces.",
        params=(
            Param("sheet", "path", "原图，项目内路径", required=True),
            Param("lines", "path", "character.trace 写出的文件", default="lines.json"),
            Param("frame", "str", "[中线往左, 上, 中线往右, 下]，原图像素，左边写负数", required=True),
            Param("middle", "str", '补上没描线的视图的中线，例如 {"back": 1262}', default="{}"),
            Param("views", "str", "front,right,back,left 里选", default="front,right,back"),
            Param("zoom", "int", "放大倍数", default=1, min=1, max=6),
        ),
        run=_hair_groups,
    )
)
REGISTRY.add(
    Operation(
        id="character.side_by_side",
        label="同比例对照",
        description="The sheet on top and the model in clay below it, at the same scale, for every view at once, with views the "
        "sheet does not have (oblique, oblique_left, behind, top). Use it after every change to judge the whole shape; "
        "use character.hair_check for offsets. Works without a GPU.",
        params=(
            Param("sheet", "path", "设定图", required=True),
            Param("lines", "path", "character.trace 写出的文件，提供比例和中线", default="lines.json"),
            Param(
                "frame",
                "str",
                "每个视图看的框 [中线往左, 上, 中线往右, 下]，原图像素，左边写负数",
                required=True,
            ),
            Param("views", "str", "哪些视图，逗号隔开", default="front,right,back,oblique,behind"),
            Param("middle", "str", '描线文件里没有的视图，补中线那列，如 {"back":1262}', default="{}"),
            Param("zoom", "int", "放大几倍", default=1, min=1, max=4),
            Param(
                "look",
                "enum",
                "clay 灰模；normal 按法线上色：同色就是同朝向，颜色突变就是折面，前后不对先看这个；toon 二分阴影，左右各打一次光，影子边要顺",
                default="clay",
                choices=("clay", "normal", "toon"),
            ),
        ),
        run=_side_by_side,
        undo=False,
        effect="writes_files",
    )
)
REGISTRY.add(
    Operation(
        id="character.hair_check",
        label="头发对图",
        description="Lay the hair over the sheet, half transparent and enlarged, one color per piece: a side by side picture "
        "hides offsets, this shows them. Look at one spot at a time (box), from the front, both sides and the back. Also "
        "measures bare scalp from behind, how deep pieces sink into the head, which ones stand off it with nothing "
        "under them (off), and the triangles of the cage.",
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
        description="List or load finished .blend assets. Built in: eight rigged standard bodies with faces (kid, girl, boy, lad, lady, "
        "maid, male, miss; metres, T pose, 57-63 bones). Plus the project's references/ folder (bodies, clothes, hair), which stays on "
        "this machine and is never committed.",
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
            Param(
                "height",
                "float",
                "图里人物从脚底到最高点（含头发和帽子）的高度（米）",
                default=1.7,
                min=0.01,
                max=100,
            ),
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
        "edges by height for sheet and model, plus a picture: grey matches, red is missing, blue sticks out. "
        "Every view is lined up by the feet; `slid` is how far (m) that moved the model.",
        params=(Param("names", "str", "只比较这些对象，JSON 数组文本；[] 为全部", default="[]"),),
        run=_compare,
        undo=False,
        effect="writes_files",
    )
)
FOCUS = '{"front": 0.65, "right": 0.35}'
FOCUS_HELP = "量哪些视图的脸，各占多重；两张图矛盾的地方按这个折中"
REGISTRY.add(
    Operation(
        id="character.hair_fit",
        label="头发自动修正",
        description="Improve the recipe by itself: change one number of the lock with the largest mistake, build, measure, "
        "keep what is better, go on until the time is up (state more: run it again) or no single number helps (state stuck: look at "
        "the picture, change the grouping or add a lock with character.hair_step, run it again). Every view counts by its focus. The "
        "form may never get worse, and points stay near what was read off the drawing. Which kinds of change pay is kept "
        "in `memory` and tried first the next time, on the next head as well.",
        params=(
            Param("recipe", "path", "配方文件，改动写回这里", required=True),
            Param("sheet", "path", "设定图", required=True),
            Param("seconds", "int", "跑多久；外部 Agent 一次调用最多 120 秒", default=80, min=5, max=100),
            Param("memory", "path", "经验文件，换角色时带上", default="hair_memory.json"),
            Param("focus", "str", FOCUS_HELP, default=FOCUS),
            Param("lines", "path", "character.trace 写出的文件，提供比例和中线", default="lines.json"),
            Param("middle", "str", "描线文件里没有的视图，补中线那列", default="{}"),
            Param("zoom", "int", "图放大几倍", default=2, min=1, max=4),
            Param("head", "str", "头的物体名", default="Doll.Head"),
            Param("collection", "str", "放进哪个集合", default="Hair"),
        ),
        run=_hair_fit,
        effect="writes_files",
    )
)
REGISTRY.add(
    Operation(
        id="character.sheet_parts",
        label="设定图拆零件",
        description="Take a drawn view apart along its ink lines, before anything is modelled: the skin, every eye and ear, and every lock becomes a part "
        "with its own transparent picture, box and, given the `whorl`, its spine from root to point (middle, both sides, width). "
        "Read locks off this, never by eye. Look at the picture, then run again with `names` (the same name joins parts) and `cuts`.",
        params=(
            Param("sheet", "path", "设定图", required=True),
            Param("view", "str", "这是哪个视图，写进文件名", required=True),
            Param("box", "str", "看哪一块 [左, 上, 右, 下]，设定图像素", required=True),
            Param("colours", "str", '{"hair": [x, y], "skin": [x, y]}，各点一处平涂的地方', required=True),
            Param("whorl", "str", "发旋 [x, y]，给了才算每束的中线和两边", default=""),
            Param("names", "str", '{"编号": "束名"}，同名的并成一束', default="{}"),
            Param(
                "cuts", "str", "补的刀 [[[x, y], [x, y]], ...]，原图没画线但其实是两束的地方", default="[]"
            ),
            Param("skip", "str", "压在头发上的花和蝴蝶结 [[左, 上, 右, 下], ...]", default="[]"),
            Param(
                "features",
                "str",
                '五官各成一件 {"左眼": [左, 上, 右, 下], "左耳": [...]}，垂进框里的发束不算进去',
                default="{}",
            ),
            Param("border", "float", "多深的线才算边", default=0.2, min=0.08, max=0.6),
            Param("least", "int", "小于多少像素的碎块不出图", default=40, min=1, max=2000),
            Param("out", "path", "零件图放进哪个文件夹", default="parts"),
        ),
        run=_sheet_parts,
        effect="writes_files",
    )
)
REGISTRY.add(
    Operation(
        id="character.hair_step",
        label="头发走一步",
        description="The one command for working on hair made of cages: change the recipe file, build, check and compare with the "
        "drawing in one go, and get one picture (drawing, model, drawing with mistakes marked) and a message that names the lock, "
        'the place in sheet pixels and how wide the mistake is. `change` is {"tip": {keys for every lock}, "locks": {name: '
        '{keys}}, "parts": {number, counted from 1 through all pieces: {keys such as top, folds}}}, or a list of up to 12 of '
        'them to try: the best is kept. {} only builds and measures. Stage mesh is refused until the low form passes. A part of the recipe can be {"mirror": number of another part, "rename": ["left", "right"]}: both sides then change together.',
        params=(
            Param(
                "recipe",
                "path",
                '配方文件 {"center": [x,y,z], "pieces": {名字: {"cage": ...}}}，改动写回这里',
                required=True,
            ),
            Param("sheet", "path", "设定图", required=True),
            Param("change", "str", "改什么；写成列表就逐个试，留最好的", default="{}"),
            Param("lines", "path", "character.trace 写出的文件，提供比例和中线", default="lines.json"),
            Param("middle", "str", "描线文件里没有的视图，补中线那列", default="{}"),
            Param("focus", "str", FOCUS_HELP, default=FOCUS),
            Param("stage", "enum", "cut 低面数，mesh 加线成品", default="cut", choices=("cut", "mesh")),
            Param("anyway", "bool", "没合格也加线，只在用户点头后用", default=False),
            Param("zoom", "int", "图放大几倍", default=2, min=1, max=4),
            Param("head", "str", "头的物体名", default="Doll.Head"),
            Param("collection", "str", "放进哪个集合", default="Hair"),
        ),
        run=_hair_step,
        effect="writes_files",
    )
)
REGISTRY.add(
    Operation(
        id="character.hair_tips",
        label="统一发尖",
        description="Shape the ends of all hair at once, front, side and back, and build every piece again. `tip` holds for every "
        "lock of the pieces: split (points per lock, 1 for one), fork (where it splits, share of the way), spread (how far "
        "the points lie apart, by the lock's width), stagger (how much shorter the others are than the longest), lift (off "
        "the head, one out, one in), hook (degrees the end turns on the way it already bends), taper (1.2 slim to 4 full). "
        "`locks` changes single locks by name and wins over `tip`; null drops a value. Work with stage cut, look, then run it "
        "once with stage mesh. Answers with character.hair_review.",
        params=(
            Param("tip", "str", '所有束共用的收尾，如 {"hook": 15, "stagger": 0.12}', default="{}"),
            Param("locks", "str", '个别束，如 {"刘海.3": {"split": 3, "hook": 20}}', default="{}"),
            Param("names", "str", "哪几片，JSON 数组；空的是全部", default="[]"),
            Param("stage", "enum", "cut 低面数，mesh 加线成品", default="cut", choices=("cut", "mesh")),
        ),
        run=_hair_tips,
    )
)
REGISTRY.add(
    Operation(
        id="character.hair_review",
        label="头发逐步检查",
        description="Go through every hair piece made from a cage in the order of the work (folds, tips, wiring, finished mesh) and "
        "name what is still wrong and which value to change. Fix the first step first. It measures; the likeness still has to "
        "be judged on character.side_by_side.",
        params=(Param("names", "str", "哪几片，JSON 数组；空的是全部", default="[]"),),
        run=_hair_review,
        undo=False,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="character.hair",
        label="发片",
        description="One large hair piece: whole at the root, broken into points only toward the end. Give two or more flow lines "
        "and how the end parts; the operation cuts it. Work in this order: stage=form (uncut low-poly plate, fix the outline "
        "and volume against the sheet), stage=cut (the points, still no subdivision), stage=mesh (subdivision, last). "
        "Set single J ends and loose strands on with locks. Trace the big ends off the "
        "picture and give them to the tips as path; random groups are for the small pieces. Lay a side fringe on the head with "
        "hug. Never build hair from strands alone. Same name replaces the piece.",
        params=(
            Param("name", "str", "发片名，例如 Hair.Front", required=True),
            Param(
                "piece",
                "str",
                '{"panels": [{"guides": 2+ flow lines root to hem [[x,y,z],...], left to right seen from outside, '
                '"groups": [3,4,3] = three branches with 3, 4 and 3 points, "deep" 0.55 where branches part, "shallow" 0.8 '
                'where points part, "uneven" 0..1, "flick" outward, "lean" to one side, "seed", "seams": {"3": [0.05, 1]} long '
                'seam at line 3, 1 the lock after it lies on top; or "tips" and "splits" by hand, one tip is {"width": share, "path": [[x,y,z],...] '
                'traced from the split to the point, "wide", "lift"} or {"width", "length", "flick", "lift"}; '
                '"hug": [0.05, 0.12, 0.8] keeps the lines that far off the head for that share of their length}], '
                '"locks": [{"path": center line, "width", "tips" 1..4, "fork" 0.62, "root" 0.4, "taper" 1.8}], '
                '"rows" 16, "ridge" 0.22, "crest" 0, "thickness" 0.1}; also {"lines", "clumps"} with every edge drawn. '
                'One mesh from side to side: {"cage": {"whorl": {"view", "pixels", "at": [x, y], "off"}, "step", "parts": [cages as below, '
                'in order around the head], "joins": [fold or null between neighbours]}}: every root in the whorl, neighbours share their '
                'seam. The middle line of a lock leads, one cubic from root to point: halfway between its sides, or its own "line": [[x, y, off], ...]. '
                'Start with this: {"cage": {"view": "front", "pixels": [middle, ground, unit] to give points as sheet pixels, '
                '"top": rows from the roots to the cut that all locks share [{"seams": [[x, y] left to right, one more than '
                'locks], "off": distance off the head or one per seam, "round"}], "locks": every lock one cubic curve from '
                'the cut to its point [{"name", "faces": 2, "to": [x, y] of the point, "off", "curl": degrees the end turns '
                'right of the balanced arc, "tuck": leans the end to the face, "taper": 2, "fork": 0.6 and "tips": [{"to", '
                '"off", "curl"}] one per face}], "step": row length, "thickness": depth of the sides, "loops": 2, "folds": [degrees between the normals beside every seam at the cut, null to leave it: sets how deep the seam lies], "tip": how every lock ends, see character.hair_tips}}, shape it with stage cut, the final mesh gets its loops on the same curves and needs no subdivision; together in pieces names tips that were not spread. '
                'For a whole head: {"shell": {"guides": flow lines round the head left to right seen from outside, '
                '"parting": true sews the roots, "step": row length, "sections": [{"name": color group, "guides": [first, last], '
                '"locks": [{"name", "width", "faces": 2, "path": traced line below the cut, "wide", "length", "fork": 0.45, '
                '"tips": [{"share", "aside", "length", "lift"}], "lift", "belly", "taper"}], '
                '"cuts": share of the flow line where the left edge of each lock comes free}], '
                '"flips": [{"lock", "at", "rows", "long", "lift", "aside"}] small points lifted out of the sheet}}',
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
            Param("head", "str", "hug 贴着哪个头走", default="Doll.Head"),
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
        "and face to the head (character.hair_rig then gives the hair its own chains), clothes by their bone group, ornaments to the nearest bone. Joints follow the MetaHuman standard. Do it after all parts are done.",
        run=_rig,
    )
)
REGISTRY.add(
    Operation(
        id="character.hair_rig",
        label="绑定头发",
        description="Bone chains for the hair under the head bone of character.rig, weights, and a bend test with a picture "
        "of the mesh lines, one color a lock (rest, swung right, swung front). All pieces of a group share one field of "
        "weights by position, so inner and outer layers move together. Run it again after any change to the hair; it "
        "replaces its own bones. Read wrong and swing: hair through hair, through the body (that is for colliders), "
        "stretched edges, loops_per_bone (2 or more).",
        params=(
            Param(
                "groups",
                "str",
                'JSON [{"name": "hang", "pieces": ["Hair.Back", "Hair.Under"], "front": false, "from": 0.3 share of the '
                'head height where it starts to swing, "chains": 7, "bones": 4}]; pieces that cover each other belong in '
                "one group; empty: fringe and hang are told apart by length",
                default="",
            ),
            Param("swing", "float", "试弯的总角度", default=40.0, min=5.0, max=90.0),
            _LABEL,
        ),
        run=_hair_rig,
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
from . import reading  # noqa: E402  registers what is read off a sheet; needs everything above
