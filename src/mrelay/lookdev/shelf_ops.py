# SPDX-License-Identifier: GPL-3.0-only
"""Keeps tuned toon looks in the user's asset library and dresses other models with them."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
from mathutils import Color, Matrix, Vector

from ..core.ops import REGISTRY, Operation, Param, Result
from ..project import library
from ..project import ops as project_ops
from . import (
    behind,
    face_sdf,
    film_ops,
    light_through,
    material_post,
    shelf,
    toon,
    toon_balls,
    toon_nodes,
    toon_ops,
)

PICTURE = 256
TAKEN_LAMP = "mrelay_taken_lamp"  # on a lamp that came with a stored set of lights
# Effects that may follow a lamp or another object of the scene: mark -> (name, operation).
TIED = {
    material_post.THROUGH: ("透光", "lookdev.light_through"),
    material_post.HOLO: ("全息", "lookdev.hologram"),
    material_post.FRONT: ("前沿", "lookdev.front"),
}
EYE = ("Clear", "Eye Shade", "Eye Glow")  # what toon.eye_layer tells by name
# What belongs to the shape a material is on, or is painted for its UV map. The model keeps its own.
OWN_INPUTS = frozenset(
    {
        *toon_ops.PAINTED[:4],
        "Shine Normal",
        "Head Center",
        "Head Turn",
        "Head Follow",
        "Eye Height",
        "Eye Level",
        "Strand UV",
        "Rim Reach",
        "Contact Distance",
        "Near Shadow Length",
        "Light Group",
        "World Color",
        "Face Map",
        "Face Map Flipped",
        "Face Map Mirrored",
        "Face Map Use",
        "Line Map",
        "Line Map Use",
    }
)


# Notes ----------------------------------------------------------------------------------------


def _to_file(color):
    """A colour of this scene as Rec.709, the same in every project."""
    return list(Color(tuple(color)[:3]).from_scene_linear_to_rec709_linear())


def _note_sun():
    sun = bpy.data.objects.get(toon_ops.SUN)
    if sun is None or sun.type != "LIGHT":
        return None
    return {
        "matrix": [list(row) for row in sun.matrix_world],
        "color": _to_file(sun.data.color),
        "energy": sun.data.energy,
    }


def _put_sun(note):
    sun = bpy.data.objects[toon_ops.SUN]
    sun.matrix_world = Matrix(note["matrix"])
    sun.data.color = toon_nodes.scene_color(note["color"])[:3]
    sun.data.energy = note["energy"]


def _note_outline(scene, obj):
    hull = toon_ops._modifier_values(obj, toon_ops.OUTLINE)
    if not hull or not hull["Material"]:
        return None
    color = hull["Material"].node_tree.nodes["color"].inputs["Color"]
    height = toon_ops._outline_width(scene, [obj], 1000.0)
    return {
        "width": hull["Length"] * toon_ops._scale(obj) / max(height, 1e-9),
        "color": None if color.is_linked else _to_file(color.default_value),
        **{k: hull[k.title()] for k in toon_ops.LINE},
    }


def _box(objects):
    points = [o.matrix_world @ Vector(c) for o in objects for c in o.bound_box]
    return tuple(Vector(pick(axis) for axis in zip(*points, strict=True)) for pick in (min, max))


def _note_subject(objects):
    if not objects:
        return None
    low, high = _box(objects)
    return {"center": list((low + high) / 2), "size": max(high - low)}


# Storing --------------------------------------------------------------------------------------


def _shoot(scene, folder):
    """Renders a scratch scene small, for the asset browser."""
    scene.render.resolution_x = scene.render.resolution_y = PICTURE
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(Path(folder) / "shelf.png")
    bpy.ops.render.render(write_still=True, scene=scene.name)
    return shelf.read_picture(scene.render.filepath)


def _look_at(scene, objects):
    """A camera that sees the objects whole, from a little to the side and above."""
    scene.view_layers[0].update()  # new objects do not know where they are before
    low, high = _box(objects)
    middle, reach = (low + high) / 2, (high - low).length or 1.0
    way = Vector((0.35, -1.0, 0.2)).normalized()
    turn = way.to_track_quat("Z", "Y")
    corners = [turn.inverted() @ (o.matrix_world @ Vector(c) - middle) for o in objects for c in o.bound_box]
    data = bpy.data.cameras.new("shelf")
    camera = bpy.data.objects.new("shelf", data)
    data.type, data.clip_start, data.clip_end = "ORTHO", reach * 0.001, reach * 10
    data.ortho_scale = max(max(abs(c.x), abs(c.y)) for c in corners) * 2.1 or 1.0
    camera.matrix_world = Matrix.LocRotScale(middle + way * reach * 2, turn, None)
    scene.collection.objects.link(camera)
    scene.camera = camera


@contextmanager
def _plain_sun():
    """The key light drives the materials through a lamp without parents, so no rig goes into the file."""
    real, note = bpy.data.objects.get(toon_ops.SUN), _note_sun()
    data = bpy.data.lights.new("shelf", "SUN")
    lamp = bpy.data.objects.new("shelf", data)
    data.energy, data.angle, data.use_shadow_jitter = 3.141592653589793, 0.01, True
    data.shadow_maximum_resolution = 0.0001
    if note:
        lamp.matrix_world, data.color = Matrix(note["matrix"]), real.data.color
        data.energy = note["energy"]
    toon_nodes.light_group(lamp)
    try:
        yield
    finally:
        if real:
            toon_nodes.light_group(real)
        bpy.data.objects.remove(lamp)
        bpy.data.lights.remove(data)


def _bare_copy(mat, extra):
    """A copy without what ties it to this project: the original, the rig, the light groups, the World."""
    copy = mat.copy()
    copy.asset_clear()
    copy.use_fake_user = False
    toon_ops._upgrade(copy.node_tree, toon_ops.npr_node(copy))
    film_ops.plain(copy)
    if toon_ops.SOURCE in copy:
        del copy[toon_ops.SOURCE]
    core = toon_ops.npr_node(copy).inputs
    if face_sdf.is_hooked(copy.node_tree):  # drawn for the shape of this one face
        face_sdf.unhook(copy.node_tree)
        core["Face Map Use"].default_value = 0.0
    core["Head Turn"].driver_remove("default_value")
    core["Head Turn"].default_value = (0, 0, 0)
    core["Head Center"].default_value = (0, 0, 0)  # until it is on a model again
    core["Eye Height"].default_value = 2.0
    core["Head Follow"].default_value = core["Light Group"].default_value = 0.0
    around = copy.node_tree.nodes.get(toon_nodes.WORLD_COLOR)
    if around and around.node_tree and "mrelay_world" in around.node_tree:
        around.node_tree = around.node_tree.copy()
        del around.node_tree["mrelay_world"]
        extra.append(around.node_tree)
    if behind.OF in copy:  # the material it was taken from would come along
        del copy[behind.OF]
    return copy


def _before(sockets):
    """Names of all nodes that lead to these inputs."""
    found, todo = set(), [k.from_node for s in sockets for k in s.links]
    while todo:
        node = todo.pop()
        if node.name not in found:
            found.add(node.name)
            todo += [k.from_node for s in node.inputs for k in s.links]
    return found


def _follows(tree, names, sun):
    """Whether one of these nodes looks at an object of the scene. The key light does not count."""
    nodes = [tree.nodes[n] for n in names]
    if any(getattr(n, "object", None) for n in nodes):
        return True
    groups = {n.node_tree for n in nodes if n.type == "GROUP" and n.node_tree}
    if any(isinstance(i, bpy.types.Object) and i not in sun for g in groups for i in shelf.needs(g)):
        return True
    paths = tuple(n.path_from_id() + "." for n in nodes)
    return any(
        curve.data_path.startswith(paths) and isinstance(target.id, bpy.types.Object)
        for curve in (tree.animation_data.drivers if tree.animation_data else ())
        for variable in curve.driver.variables
        for target in variable.targets
    )


def _untie(copy):
    """Takes off the effects that follow a lamp or an object of this scene; gives their marks."""
    if not any(k in n for n in copy.node_tree.nodes for k in TIED):
        return []
    gone, tree = [], copy.node_tree
    light = bpy.data.node_groups.get(toon_nodes.LIGHT)
    sun = shelf.needs(light) if light else set()
    with material_post.lifted(copy):
        for mark in TIED:
            nodes = [n for n in tree.nodes if n.get(mark) and n.inputs.get("Shader")]
            own = {n.name for n in nodes} | _before(s for n in nodes for s in n.inputs)
            own -= _before(n.inputs["Shader"] for n in nodes)  # the material itself
            if not nodes or not _follows(tree, own, sun):
                continue
            if mark == material_post.THROUGH:
                light_through.strip(copy)
            else:
                behind.strip(copy, mark)
            ends = [n for n in tree.nodes if n.type == "OUTPUT_MATERIAL"]
            live = _before(s for n in ends for s in n.inputs)
            for name in own - live:  # what told the effect where the object is
                if node := tree.nodes.get(name):
                    tree.nodes.remove(node)
            gone.append(mark)
    return gone


def _again(gone):
    """What to say about effects that did not come along: {asset or object: marks}."""
    return "、".join(
        f"{name}（{'、'.join(f'{TIED[m][0]} {TIED[m][1]}' for m in marks)}）"
        for name, marks in list(gone.items())[:8]
    )


def _toon_slots(objects):
    """material -> the first object and slot that show it."""
    found = {}
    for obj in objects:
        for index, mat in enumerate(toon_ops._materials(obj)):
            if toon_ops.npr_node(mat):
                found.setdefault(mat, (obj, index))
    return found


def _plain_name(mat):
    source = mat.get(toon_ops.SOURCE)
    return source.name if source else mat.name.removeprefix("NPR·")


def _store_materials(ctx, v, base):
    slots = _toon_slots(toon_ops._npr_objects(ctx, v["objects"], toon_ops.SHAPES))
    mats = list(slots)
    names = [shelf.clean(_plain_name(m)) for m in mats]
    if v["name"]:
        name = shelf.clean(v["name"])
        names = [name] if len(mats) == 1 else [f"{name} {n}"[:60].strip(" .") for n in names]
    if len(mats) > 1 and v["conflict"] != "rename" and len({n.casefold() for n in names}) < len(names):
        # Two materials of one call, not a clash with the library.
        seen = {}
        for k, name in enumerate(names):
            seen[name.casefold()] = seen.get(name.casefold(), 0) + 1
            if seen[name.casefold()] > 1:
                names[k] = f"{name} {seen[name.casefold()]}"
    wanted = [(n, m[toon_ops.PART]) for n, m in zip(names, mats, strict=True)]
    paths = shelf.targets(base, "material", wanted, v["conflict"])
    stored, extra, copies, gone = [], [], [], []
    with _plain_sun():
        try:
            for mat in mats:
                copies.append(_bare_copy(mat, extra))
                gone.append(_untie(copies[-1]))
            for copy in copies:  # everything that can be wrong, before the first file is written
                shelf.check(shelf.needs(copy))
            for mat, copy, path, off in zip(mats, copies, paths, gone, strict=True):
                stored.append(_store_material(ctx, base, path, mat, copy, slots[mat][0], off))
        finally:
            for copy in copies:
                bpy.data.materials.remove(copy)
            for group in extra:
                bpy.data.node_groups.remove(group)
    return stored


def _store_material(ctx, base, path, mat, copy, obj, gone):
    part, style = mat[toon_ops.PART], mat.get(toon_ops.STYLE, "cel")
    source = f"{_plain_name(mat)} {obj.name if len(obj.material_slots) == 1 else ''}"
    note = {
        "kind": "material",
        "part": part,
        "sun": _note_sun(),
        "outline": _note_outline(ctx.scene, obj),
        "layer": toon.eye_layer(source),
        "gone": gone,
    }
    with TemporaryDirectory() as folder, toon_ops.scratch(ctx, "MRelay 缩略图") as here:
        toon_balls.stage(here.scene)
        toon_balls._ball(here.scene, "shelf", copy, (0, 0, 0))
        toon_ops._borrow_sun(here)
        _look_at(here.scene, [o for o in here.scene.objects if o.type == "MESH"])
        picture = _shoot(here.scene, folder)
    about = f"卡通材质，{shelf.PARTS[part]}，{style}"
    count = shelf.write(base, path, copy, note, picture, ("MRelay", part, style), about)
    return {"name": path.stem, "part": part, "file": str(path), "pictures": count, "gone": gone}


@contextmanager
def _set_of(objects):
    """A collection for the moment. The objects stay where they are."""
    group = bpy.data.collections.new("shelf")
    for obj in objects:
        group.objects.link(obj)
    try:
        yield group
    finally:
        bpy.data.collections.remove(group)


def _store_objects(ctx, v, base):
    chosen = toon_ops._targets(ctx, v["objects"], ("MESH", "CURVE", "SURFACE", "FONT", "META", "EMPTY"))
    name = shelf.clean(v["name"] or (ctx.object if ctx.object in chosen else chosen[0]).name)
    (path,) = shelf.targets(base, "object", [(name, "")], v["conflict"])
    # An armature or a face something looks at comes along anyway: listed, so it is not lost out of sight.
    sun = bpy.data.objects.get(toon_ops.SUN)
    every = {o for c in chosen for o in shelf.needs(c) if isinstance(o, bpy.types.Object)} - {sun}
    shapes = [o for o in every if o.type in toon_ops.SHAPES and not o.hide_render]
    toons = _toon_slots(shapes)
    note = {"kind": "object", "sun": _note_sun() if toons else None}
    with _set_of(sorted(every, key=lambda o: o.name)) as group:
        shelf.check(shelf.needs(group))
        picture = None
        if shapes:
            with TemporaryDirectory() as folder, toon_ops.scratch(ctx, "MRelay 缩略图") as here:
                toon_balls.stage(here.scene)
                for obj in every:
                    here.scene.collection.objects.link(obj)
                toon_ops._borrow_sun(here)
                _look_at(here.scene, shapes)
                picture = _shoot(here.scene, folder)
        count = shelf.write(base, path, group, note, picture, ("MRelay",), f"{len(every)} 个物体")
    return [{"name": path.stem, "file": str(path), "objects": len(every), "pictures": count}]


def _store_balls(ctx, v, base):
    """One ball per material in a row: put into a scene they show what its lights do to every part."""
    chosen = {}
    if v["objects"].strip():
        found = _toon_slots(toon_ops._npr_objects(ctx, v["objects"], toon_ops.SHAPES))
        for mat in found:  # two looks may come from one original material
            label, n = _plain_name(mat), 2
            while label in chosen:
                label, n = f"{_plain_name(mat)} {n}", n + 1
            chosen[label] = mat
    name = shelf.clean(v["name"] or "光照球")
    (path,) = shelf.targets(base, "balls", [(name, "")], v["conflict"])
    extra, copies = [], {}
    with _plain_sun(), TemporaryDirectory() as folder, toon_ops.scratch(ctx, "MRelay 光照球") as here:
        toon_balls.stage(here.scene)
        try:
            copies = {n: _bare_copy(m, extra) for n, m in chosen.items()}
            gone = {n: off for n, m in copies.items() if (off := _untie(m))}
            for x, (label, mat) in enumerate((copies or toon_balls.presets()).items()):
                toon_balls._ball(here.scene, f"{label}.球", mat, (x * toon_balls.STEP, 0, 1))
            balls = list(here.scene.objects)
            toon_ops._borrow_sun(here)
            if not chosen:
                toon_ops._dress_presets(here, v["style"])
            _look_at(here.scene, balls)
            picture = _shoot(here.scene, folder)
            note = {"kind": "balls", "sun": _note_sun()}
            with _set_of(balls) as group:
                about = f"光照球：{'、'.join(chosen or toon.PARTS)}"[:200]
                count = shelf.write(base, path, group, note, picture, ("MRelay", "光照球"), about)
        finally:
            for ball in [o for o in here.scene.objects if o.type == "MESH"]:
                mesh = ball.data
                bpy.data.objects.remove(ball)
                bpy.data.meshes.remove(mesh)
            for mat in copies.values():
                bpy.data.materials.remove(mat)
            for group in extra:
                bpy.data.node_groups.remove(group)
    return [{"name": path.stem, "file": str(path), "pictures": count, "balls_gone": gone}]


def _lamp_copy(lamp):
    """The lamp where it stands now, without parents, constraints or movement."""
    copy = lamp.copy()
    copy.data = lamp.data.copy()
    copy.animation_data_clear()
    copy.parent = None
    copy.constraints.clear()
    copy.matrix_world = lamp.matrix_world
    copy.light_linking.receiver_collection = copy.light_linking.blocker_collection = None
    copy.pop(toon_nodes.LAMP_GROUPS, None)  # the groups are those of the materials here
    copy.pop(toon_ops.RIM, None)
    copy.pop(TAKEN_LAMP, None)
    return copy


def _store_lights(ctx, v, base):
    scene = ctx.scene
    sun = scene.objects.get(toon_ops.SUN)
    lamps = [o for o in scene.objects if o.type == "LIGHT" and o != sun and not o.hide_render]
    if sun is None and not lamps:
        raise ValueError("场景里没有灯，先用 lookdev.toon_light 或 lighting.three_point 布光")
    name = shelf.clean(v["name"] or "布光")
    (path,) = shelf.targets(base, "lights", [(name, "")], v["conflict"])
    toons = toon_ops._all_toon(scene, toon_ops.SHAPES)
    around = toons or [o for o in scene.objects if o.type in toon_ops.SHAPES and not o.hide_render]
    subject, look = _note_subject(around), scene.view_settings
    post = scene.compositing_node_group
    note = {
        "kind": "lights",
        "sun": _note_sun() if sun else None,
        "subject": subject,
        "view": {k: getattr(look, k) for k in ("view_transform", "look", "exposure")},
        "chosen_view": toon_ops.VIEW in scene,
        "post": toon_ops._plain_post(json.loads(post["mrelay_values"])) if toon_ops._is_post(post) else None,
    }
    copies = [_lamp_copy(o) for o in lamps]
    try:
        with _set_of(copies) as group:
            if scene.world:
                group[shelf.WORLD] = scene.world
            shelf.check(shelf.needs(group))
            with TemporaryDirectory() as folder, toon_ops.scratch(ctx, "MRelay 缩略图") as here:
                toon_balls.stage(here.scene)
                if scene.world:
                    here.scene.world = scene.world
                for key, value in note["view"].items():
                    setattr(here.scene.view_settings, key, value)
                for lamp in (*copies, *([sun] if sun else ())):
                    here.scene.collection.objects.link(lamp)
                at, size = (subject["center"], subject["size"]) if subject else ((0, 0, 0), 2.0)
                clay = bpy.data.materials.new("shelf")
                toon_balls._ball(here.scene, "shelf", clay, at, size / 2)
                _look_at(here.scene, [o for o in here.scene.objects if o.type == "MESH"])
                picture = _shoot(here.scene, folder)
            about = f"布光：{len(lamps) + bool(sun)} 盏灯"
            count = shelf.write(base, path, group, note, picture, ("MRelay", "布光"), about)
    finally:
        for lamp in copies:
            data = lamp.data
            bpy.data.objects.remove(lamp)
            if not data.users:
                bpy.data.lights.remove(data)
    return [{"name": path.stem, "file": str(path), "lamps": len(lamps) + bool(sun), "pictures": count}]


_STORE = {
    "material": _store_materials,
    "object": _store_objects,
    "balls": _store_balls,
    "lights": _store_lights,
}


def _store(ctx, v):
    if ctx.mode != "OBJECT":
        raise ValueError("请先回到物体模式")
    ctx.view_layer.update()
    base = shelf.root(v["library"])
    with library.locked(base):  # names are looked up and taken in one go
        stored = _STORE[v["kind"]](ctx, v, base)
    shelf.refresh(ctx)
    pictures = sum(s["pictures"] for s in stored)
    names = "、".join(s["name"] for s in stored[:8])
    message = f"已存进资产库的 {shelf.FOLDER}/{shelf.KINDS[v['kind']]}：{names}"
    if pictures:
        message += f"；打包了 {pictures} 张贴图"
    gone = {s["name"]: s["gone"] for s in stored if s.get("gone")}
    for asset in stored:
        gone |= asset.pop("balls_gone", {})
    if gone:
        message += f"；跟着这个场景的灯或物体走的效果没有存，取用后重新加：{_again(gone)}"
    return Result(True, message, {"library": str(base), "assets": stored})


# Taking out -----------------------------------------------------------------------------------


def _light_up(ctx, sun, lit):
    """A scene without a key light gets the one the look was tuned under."""
    if lit:
        return
    sky = ctx.scene.world
    toon_ops._light(ctx, {p.name: p.default for p in toon_ops.LIGHT_PARAMS})
    toon_ops._keep_sky(ctx.scene, sky)
    if sun:
        _put_sun(sun)


def _has_picture(mat):
    """Whether the model brings a picture of its own for the base colour."""
    if mat is None:
        return False
    core = toon_ops.npr_node(mat)
    if core:
        return core.inputs["Base Color"].is_linked
    surface = toon_ops._output(mat.node_tree).inputs["Surface"]
    old = surface.links[0].from_node if surface.is_linked else None
    slot = next((s for s in old.inputs if s.type == "RGBA"), None) if old else None
    return slot is not None and slot.is_linked


def _wear(mat, look):
    """Gives a toon material the look of another and leaves it its own pictures."""
    tree, core, model = mat.node_tree, toon_ops.npr_node(mat), toon_ops.npr_node(look)
    skipped = []
    film_ops.plain(mat)
    for given in model.inputs:
        name = given.name
        if name in toon.RAMP_SOCKETS:
            source = toon_nodes.ramp_source(given)
            if source:
                toon_nodes.feed_ramp(tree, core.inputs[name], source)
            else:
                toon_nodes.clear_ramp(tree, core.inputs[name])
                if given.is_linked:
                    skipped.append(name)
        elif name == "Shade Table":
            toon_ops._feed_table(mat, toon_ops._table_image(model), toon_ops._table_setup(model))
        elif name == "Matcap":
            node = toon_ops._image_node(given)
            toon_ops._feed_map(mat, name, node.image if node else None)
            if not node:
                core.inputs[name].default_value = given.default_value
        elif name in OWN_INPUTS or given.type == "CLOSURE":
            continue
        elif not given.is_linked and not core.inputs[name].is_linked:
            core.inputs[name].default_value = given.default_value
    return skipped


def _slot_plan(ctx, v, parts):
    """Which asset goes on which slot, as (object, slot, part, file). Raises where nothing fits."""
    objects = toon_ops._targets(ctx, v["objects"], toon_ops.SHAPES)
    toon_ops.check_slots(objects)
    if v["part"] not in ("auto", "all"):
        parts = {p: f for p, f in parts.items() if p == v["part"]}
        if not parts:
            raise ValueError(f"选的资产里没有{shelf.PARTS[v['part']]}")
    if v["part"] == "all" and len(parts) != 1:
        raise ValueError("part=all 是把一个材质用到所有材质槽上，一次只能给一个资产")
    plan, seen = [], set()
    for obj in objects:
        for index, mat in enumerate(toon_ops._materials(obj) or [None]):
            source = mat.get(toon_ops.SOURCE) if toon_ops.npr_node(mat) else mat
            part = mat[toon_ops.PART] if toon_ops.npr_node(mat) else toon_ops._part_of(obj, source, "auto")[0]
            seen.add(part)
            if v["part"] == "all":
                part = next(iter(parts))
            if part in parts:
                plan.append((obj, index, part, parts[part]))
    if not plan:
        have, want = ("、".join(shelf.PARTS[p] for p in group) for group in (sorted(seen), sorted(parts)))
        raise ValueError(f"选中物体的部位是 {have}，资产是 {want}，对不上；要硬套就写 part=all")
    return objects, plan


def _dressed(current, look, part, own):
    """The material for a slot: the asset itself, or the model's own pictures in the look of the asset."""
    if own:
        if toon_ops.npr_node(current):
            mat = current.copy()
            toon_ops._upgrade(mat.node_tree, toon_ops.npr_node(mat))
        else:
            mat = toon_ops._convert(current, part)[0]
        mat[toon_ops.PART] = part
        skipped = _wear(mat, look)
        if part == "hair":
            toon_ops._bare_color(mat)
    else:
        mat, skipped = look.copy(), []
        mat.name = f"NPR·{look.name}"
        source = current.get(toon_ops.SOURCE) if toon_ops.npr_node(current) else current
        if source:
            mat[toon_ops.SOURCE] = source
    mat[toon_ops.STYLE] = look.get(toon_ops.STYLE, "cel")
    mat.pop(shelf.NOTE, None)
    return mat, skipped


def _seat(mat, obj, index, look, note, head, height):
    """Fits a stored look to the shape it is on now."""
    core, before = toon_ops.npr_node(mat).inputs, toon_ops.npr_node(look).inputs
    if mat[toon_ops.PART] == "eye":
        source = mat.get(toon_ops.SOURCE)
        name = f"{source.name if source else ''} {obj.name if len(obj.material_slots) == 1 else ''}"
        layer = toon.eye_layer(name)
        if source and layer != note.get("layer"):  # an iris was stored, this is the white or the cornea
            plain = toon.preset("eye", mat[toon_ops.STYLE])
            for key in EYE:
                core[key].default_value = layer.get(key, plain.get(key, 0.0))
    toon_ops._fit(mat, obj, index, head, height)  # looks at Clear
    reach = before["Contact Distance"].default_value
    if reach > 0:  # lengths go with the size of the model
        grown = core["Contact Distance"].default_value / reach
        core["Near Shadow Length"].default_value = before["Near Shadow Length"].default_value * grown


def _has_baked_face(obj):
    return any(m and m.node_tree and face_sdf.is_hooked(m.node_tree) for m in toon_ops._materials(obj))


def _take_materials(ctx, v, paths):
    parts = {}
    for path in paths:
        part = shelf.describe(path)[1]
        if part in parts:
            raise ValueError(f"一次只能给一个{shelf.PARTS[part]}材质：{parts[part].stem}、{path.stem}")
        parts[part] = path
    objects, plan = _slot_plan(ctx, v, parts)
    lit = toon_ops.SUN in ctx.scene.objects
    looks = {path: shelf.load(path, "material") for path in dict.fromkeys(p[3] for p in plan)}
    _light_up(ctx, next(iter(looks.values()))[1].get("sun"), lit)
    for look, _ in looks.values():
        toon_ops._upgrade(look.node_tree, toon_ops.npr_node(look))
    height = toon_ops._outline_width(ctx.scene, objects, 1000.0)
    face = toon_ops._face(ctx.scene, objects)
    head = face.matrix_world @ Vector(toon_ops._slot_center(face, 0)) if face else None
    world = ctx.scene.world
    around = next((g for g in bpy.data.node_groups if world and g.get("mrelay_world") == world), None)
    made, report, skipped, turned = {}, {}, set(), []
    baked = [o for o in dict.fromkeys(p[0] for p in plan) if _has_baked_face(o)]
    for obj, index, part, path in plan:
        look, note = looks[path]
        toon_ops._keep_rest(obj)
        if not obj.data.materials:
            obj.data.materials.append(None)
        current = toon_ops._materials(obj)[index]
        old = toon_ops.npr_node(current)
        own = v["textures"] == "own" or (v["textures"] == "auto" and _has_picture(current))
        whose = {"eye": (obj, index)}.get(part, obj if part in ("face", "hair", "brow") else None)
        key = (current, path, own, whose)
        if key not in made:
            # Parts dressed one by one keep the measure of the whole figure they were made with.
            size = old.inputs["Contact Distance"].default_value / 0.03 if old else 0.0
            if old and old.inputs["Head Follow"].default_value:
                turned.append(obj)
            made[key], lost = _dressed(current, look, part, own)
            skipped |= set(lost)
            _seat(made[key], obj, index, look, note, head, size or height)
            node = made[key].node_tree.nodes.get(toon_nodes.WORLD_COLOR)
            if node and around:
                node.node_tree = around
        mat = made[key]
        toon_ops._hide_backs(mat, obj, index)
        toon_ops._show(obj, index, mat)
        report.setdefault(obj.name, []).append(
            {"slot": index, "part": part, "asset": path.stem, "textures": "own" if own else "asset"}
        )
        line = note.get("outline")
        if (
            line
            and obj.type == "MESH"
            and part not in toon.NO_OUTLINE
            and toon_ops.OUTLINE not in obj.modifiers
        ):
            color = line["color"] and toon_nodes.scene_color(line["color"])
            style = {k: line[k] for k in toon_ops.LINE}
            toon_ops._add_outline(ctx.scene, obj, line["width"] * height, color, **style)
    for look, _ in looks.values():
        bpy.data.materials.remove(look)
    dressed = list(dict.fromkeys(p[0] for p in plan))
    toon_ops._follow_head(ctx, dressed)
    toon_ops._set_eye_level(objects)
    toon_ops._face_side(dressed, set(made.values()))
    message = f"{len(plan)} 个材质槽已用上：{'、'.join(p.stem for p in looks)}"
    kept = sum(r["textures"] == "own" for rows in report.values() for r in rows)
    if kept:
        message += f"；{kept} 个保留了模型自己的贴图，只换质感"
    if skipped:
        message += f"；自己连的色带没有带过来：{'、'.join(sorted(skipped))}"
    still = [
        o.name
        for o in dict.fromkeys(turned)
        if not any(
            c.inputs["Head Follow"].default_value for c in map(toon_ops.npr_node, toon_ops._materials(o)) if c
        )
    ]
    bare = [o for o in baked if not _has_baked_face(o)]
    for obj in bare:
        toon_ops._drop_face_layer(obj)
    if bare:
        names = "、".join(o.name for o in bare[:8])
        message += f"；烘焙的脸部阴影图没有了，请再跑一次 lookdev.toon_face_sdf：{names}"
    gone = {}
    for obj, _, _, path in plan:
        for mark in looks[path][1].get("gone", ()):
            if mark in TIED and mark not in gone.setdefault(obj.name, []):
                gone[obj.name].append(mark)
    gone = {name: marks for name, marks in gone.items() if marks}
    if gone:
        message += f"；跟着原场景的灯或物体走的效果没有带过来，要的话重新加：{_again(gone)}"
    if still:
        message += f"；明暗不再跟头转，请再跑一次 lookdev.toon_head：{'、'.join(still[:8])}"
    return Result(True, message, {"objects": report})


def _take_objects(ctx, v, path, kind):
    lit = toon_ops.SUN in ctx.scene.objects
    group, note = shelf.load(path, kind)
    group.pop(shelf.NOTE, None)
    ctx.scene.collection.children.link(group)
    ctx.view_layer.update()
    objects = list(group.all_objects)
    toons = _toon_slots(objects)
    if toons:
        _light_up(ctx, note.get("sun"), lit)
        for mat in toons:
            toon_ops._upgrade(mat.node_tree, toon_ops.npr_node(mat))
            toon_ops.npr_node(mat).inputs["Light Group"].default_value = 0.0
    if v["at_cursor"] and any(o.type == "MESH" for o in objects):
        roots = [o for o in objects if o.parent not in objects]
        cursor = ctx.scene.cursor.location.copy()
        project_ops._settle(ctx, roots, objects, cursor, Vector((0, 0, 1)), False)
    for obj in ctx.selected_objects:
        obj.select_set(False)
    for obj in objects:
        if obj.visible_get():
            obj.select_set(True)
            ctx.view_layer.objects.active = obj
    return Result(True, f"已取出 {path.stem}：{len(objects)} 个物体", {"objects": [o.name for o in objects]})


def _fit_lamp(lamp, before, now):
    """Moves a lamp from round one subject to round another, larger or smaller, as bright on it as before."""
    grown = now["size"] / max(before["size"], 1e-9)
    where = Vector(now["center"]) + (lamp.location - Vector(before["center"])) * grown
    lamp.location = where
    data = lamp.data
    if data.type == "SUN":
        return
    data.energy *= grown * grown
    data.cutoff_distance *= grown
    if data.type == "AREA":
        data.size *= grown
        data.size_y *= grown
    else:
        data.shadow_soft_size *= grown


def _follow_world(scene):
    """The shade of materials that follow the surroundings follows the new World."""
    nodes = []
    for obj in toon_ops._all_toon(scene, toon_ops.SHAPES):
        for mat in toon_ops._materials(obj):
            node = mat.node_tree.nodes.get(toon_nodes.WORLD_COLOR) if toon_ops.npr_node(mat) else None
            if node:
                nodes.append((mat, node))
    if not nodes:
        return
    colors = toon_ops._world_light(scene)
    group = toon_nodes.world_group(scene.world, colors)
    for mat, node in nodes:
        node.node_tree = group
        mean = tuple(sum(c[k] for c in colors) / len(colors) for k in range(4))
        toon_ops.npr_node(mat).inputs["World Color"].default_value = mean


def _take_lights(ctx, v, path):
    scene = ctx.scene
    subject = None
    if v["objects"].strip() or any(o.type in toon_ops.SHAPES for o in ctx.selected_objects):
        subject = _note_subject(toon_ops._targets(ctx, v["objects"], toon_ops.SHAPES))
    before = _note_sun() if toon_ops.SUN in scene.objects else None
    group, note = shelf.load(path, "lights")
    toon_ops._save_scene(scene)
    for old in [o for o in scene.objects if o.type == "LIGHT" and TAKEN_LAMP in o]:
        toon_ops._drop_lamp(scene, old)
    lit = [o for o in scene.objects if o.type == "LIGHT" and not o.hide_render]
    others = [o.name for o in lit if o.name != toon_ops.SUN]
    lamps = list(group.objects)
    for lamp in lamps:
        lamp[TAKEN_LAMP] = True
        lamp[toon_ops.RIM] = True  # brought by the toon tools: toon_remove takes it out again
        scene.collection.objects.link(lamp)
        if subject and note["subject"]:
            _fit_lamp(lamp, note["subject"], subject)
    if note["sun"]:
        if toon_ops.TAKEN_SUN not in scene:
            scene[toon_ops.TAKEN_SUN] = json.dumps(before)
        toon_ops._light(ctx, {p.name: p.default for p in toon_ops.LIGHT_PARAMS})
        _put_sun(note["sun"])
    elif toon_ops.TAKEN_SUN in scene:  # the key light is that of the set before
        if first := json.loads(scene.pop(toon_ops.TAKEN_SUN)):
            _put_sun(first)
        else:
            toon_ops._hide_sun(scene)
    world = group.get(shelf.WORLD)
    if world:
        plain, scene.world = scene.world, world
        if plain and toon_ops._own_world(plain) and not plain.users:
            bpy.data.worlds.remove(plain)
    bpy.data.collections.remove(group)
    lost = []
    for key, value in note["view"].items():
        try:
            setattr(scene.view_settings, key, value)
        except TypeError:  # another colour configuration
            lost.append(str(value))
    if note["chosen_view"]:
        scene[toon_ops.VIEW] = True
    if note["post"]:
        toon_ops._post(ctx, note["post"])
    else:
        toon_ops._drop_post(scene)
    ctx.view_layer.update()
    if world:
        _follow_world(scene)
    sun = scene.objects.get(toon_ops.SUN)
    if sun and not note["sun"] and not sun.hide_render:
        others.append(toon_ops.SUN)
    message = f"已用上布光 {path.stem}：{len(lamps) + bool(note['sun'])} 盏灯"
    if others:
        message += f"；场景里原来的灯还亮着：{'、'.join(others[:8])}"
    if lost:
        message += f"；这个 Blender 没有这些色彩管理选项：{'、'.join(lost)}"
    return Result(True, message, {"lamps": [o.name for o in lamps], "others": others})


def _take(ctx, v):
    if ctx.mode != "OBJECT":
        raise ValueError("请先回到物体模式")
    names = [n.strip() for n in v["asset"].replace("，", ",").split(",") if n.strip()]
    paths = [shelf.find(n) for n in dict.fromkeys(names)] or shelf.picked(ctx)
    if not paths:
        stored = [
            f"{shelf.KINDS[k]}/{n}"
            for b in shelf.libraries().values()
            for k in shelf.KINDS
            for n in shelf.files(b, k)
        ]
        raise ValueError(f"请写资产名，或先在资产浏览器里选中。现有：{'、'.join(stored[:30]) or '空的'}")
    found = [shelf.describe(p) for p in paths]
    if strange := [p.stem for p, d in zip(paths, found, strict=True) if d is None]:
        raise ValueError(f"不是用 lookdev.toon_store 存的，请直接拖进场景：{'、'.join(strange)}")
    kinds = {kind for kind, _ in found}
    if kinds == {"material"}:
        return _take_materials(ctx, v, paths)
    if len(paths) > 1:
        raise ValueError("材质可以一次取几个，物体、光照球和布光一次取一个")
    if kinds == {"lights"}:
        return _take_lights(ctx, v, paths[0])
    return _take_objects(ctx, v, paths[0], found[0][0])


REGISTRY.add(
    Operation(
        id="lookdev.toon_store",
        label="存进资产库",
        description="把调好的卡通材质、物体、光照球或整套布光存进用户的 Blender 资产库，"
        "带缩略图、分类和打包好的贴图，别的项目从资产浏览器就能用；重名时停下来说明，不覆盖",
        params=(
            Param(
                "kind",
                "enum",
                "存什么：material 选中物体上的卡通材质，每个存一份；object 选中的物体，骨架等一起；"
                "balls 一排光照球，看灯光打在各部位的样子；lights 场景里的灯、背景、色彩管理和后处理",
                default="material",
                choices=tuple(shelf.KINDS),
            ),
            Param("name", "str", "资产名；留空用材质或物体的名字", default=""),
            Param(
                "objects",
                "str",
                "物体名，逗号分隔；留空用选中的。balls 留空为七个部位的标准材质，lights 不看它",
                default="",
            ),
            Param(
                "conflict",
                "enum",
                "重名时：stop 停下；rename 加编号另存；replace 替换，旧的留成 .blend1",
                default="stop",
                choices=("stop", "rename", "replace"),
            ),
            Param("library", "str", "资产库的名字；留空用偏好设置里的第一个本机资产库", default=""),
            Param("style", "enum", "balls 用标准材质时的风格", default="cel", choices=toon.STYLES),
        ),
        run=_store,
        undo=False,
        effect="writes_files",
        ask=True,
    )
)
REGISTRY.add(
    Operation(
        id="lookdev.toon_take",
        label="从资产库取用",
        description="把资产库里的卡通材质按部位换到选中的物体上，或取出物体、光照球、布光；"
        "场景没有卡通主光时用存的时候那盏",
        params=(
            Param(
                "asset",
                "str",
                "资产名，材质可用逗号写几个，各去各的部位；留空用资产浏览器里选中的",
                default="",
            ),
            Param(
                "objects",
                "str",
                "物体名，逗号分隔；留空用选中的。取布光时是被照的物体，灯按它的大小和位置摆",
                default="",
            ),
            Param(
                "part",
                "enum",
                "auto 只换部位对得上的材质槽；all 不管部位全换；写部位则只用那个部位的资产",
                default="auto",
                choices=("auto", "all", *toon.PARTS),
            ),
            Param(
                "textures",
                "enum",
                "贴图：auto 模型有自己的底色贴图就保留，只换质感；asset 用资产里的；own 总是用模型自己的",
                default="auto",
                choices=("auto", "asset", "own"),
            ),
            Param("at_cursor", "bool", "物体和光照球放到 3D 光标处；关闭则在存时的位置", default=False),
        ),
        run=_take,
        ask=True,
    )
)
