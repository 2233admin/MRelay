# SPDX-License-Identifier: GPL-3.0-only
"""Line sets the way PSOFT Pencil+ 4 Line works with them, on what Blender itself ships.

pencil_find looks for the edges and for what hides them, pencil_pen draws them; both are Geometry Nodes, so a
line set is one object that follows the animation. The kinds of edges and the settings follow the public
Pencil+ 4 manual (docs.psoft.co.jp); none of its code is used. docs/线条对照.md says which features are here.
"""

from __future__ import annotations

import json
import re

import bpy

from . import pencil_brush, pencil_find, pencil_pen
from .pencil_find import KINDS, NUMBER
from .pencil_graph import RELATIVE

__all__ = ["KINDS", "NUMBER", "RELATIVE"]

OWN = "mrelay_pencil"  # marks the objects and holds the settings of the set
KEPT_CAMERA = OWN + "_camera"
SOURCES = ("own", "walls", "masks")  # the collections a set is found in
# What a line set is made of, in the order it can be taken apart.
MADE = ("objects", "grease_pencils", "node_groups", "materials", "collections", "images")
PENS = "mrelay_pens"  # on the scene: pens by name, for kinds of line that want their own
NAME = "MRelay · 笔"
PEN = "笔"  # the modifier that draws
BEHIND = "hidden_line"  # in `pens`: the pen of what is hidden, whatever its kind
SEEN, UNSEEN = "看得见的线", "被挡住的线"
SWITCHES = ("use_contour", "use_loose", "use_crease", "use_material", "use_edge_mark", "use_intersection")
SWITCHES += ("use_light_contour", "use_shadow")


def _picture(scene, camera):
    """Width and height of the picture in pixels of a picture 480 high, and where its middle lies."""
    render, lens = scene.render, camera.data
    wide = RELATIVE * render.resolution_x * render.pixel_aspect_x
    wide /= render.resolution_y * render.pixel_aspect_y
    fit = {"HORIZONTAL": wide, "VERTICAL": RELATIVE}.get(lens.sensor_fit, max(wide, RELATIVE))
    return wide, RELATIVE, lens.shift_x * fit, lens.shift_y * fit


def _group(scene, camera, v, sources, mats, inks, tints):
    """The nodes of a line set. `mats` are lists of materials, `inks` the stroke material of every pen."""
    g = pencil_find.graph(f"{NAME} · {v['name']}")
    face = g.tree.interface

    def dial(name, value, top):
        socket = face.new_socket(name, in_out="INPUT", socket_type="NodeSocketFloat")
        socket.default_value, socket.min_value, socket.max_value = value, 0.0, top

    seen = {key: v[key] for key, _ in KINDS}
    own_widths = widths_of(v["hidden_lines"])  # hidden lines may be of other kinds than those that are seen
    wanted = [(key, label) for key, label in KINDS if v[key] > 0 or own_widths.get(key, 0) > 0]
    v = v | {key: v[key] or own_widths[key] for key, _ in wanted}
    if own_widths:
        v["hidden"] = 1.0  # the widths are given as they are to be
    for name in ("粗细", SEEN, UNSEEN):
        dial(name, 1.0, 100.0)
    for key, label in wanted:
        dial(label, v["pens"].get(key, {}).get("width") or v[key], 200.0)
    into = g.node("NodeGroupInput", None, None).outputs
    title = f"{NAME} · {v['name']}"
    ways, mesh = pencil_find.find(g, v, camera, into[0], _picture(scene, camera), sources, mats, title)
    ways = g.store(ways, "kind", g.math("ROUND", g.named("kind")))
    drawn = []
    height = scene.render.resolution_y * scene.render.resolution_percentage / 100
    parts = [(ways, False)]
    if v["hidden"] > 0:
        behind, before = g.part(ways, g.each(g.named("hidden")), "CURVE")
        parts = [(behind, True), (before, False)]
    for some, hidden in parts:
        by_pen = {}
        for key, _ in wanted:
            if not (own_widths.get(key, 0) if hidden and own_widths else seen[key]):
                continue
            own = hidden and (v["pens"].get(f"{BEHIND}:{key}") or v["pens"].get(BEHIND))
            pen = own or v["pens"].get(key) or {"name": ""}
            by_pen.setdefault((pen["name"], bool(own)), []).append(key)
        for (name, own), keys in by_pen.items():
            ink = inks[name]
            pen = v | next((p for p in v["pens"].values() if p["name"] == name), {})
            test = g.math("MAXIMUM", *(g.same(g.named("kind"), float(NUMBER[k])) for k in keys[:2]), 0.0)
            for key in keys[2:]:
                test = g.math("MAXIMUM", test, g.same(g.named("kind"), float(NUMBER[key])))
            mine, _ = g.part(some, g.each(test), "CURVE")
            show = g.times(into["粗细"], into[UNSEEN if hidden else SEEN])
            wide = 0.0
            for key in keys:
                here = g.same(g.named("kind"), float(NUMBER[key]))
                full = turned = into[dict(KINDS)[key]]
                if hidden and (width := (own and pen.get("width")) or own_widths.get(key)):
                    full = g.times(width, g.more(turned, 0.0))  # a kind turned off is off here as well
                wide = g.either(here, wide, g.times(show, full))
            mine = g.store(mine, "px", wide)
            mine = g.nest(f"{title} · 断笔", lambda g, ways, pen=pen: pencil_pen.shape(g, pen, ways), mine)

            def draw(g, ways, mesh, pen=pen, ink=ink, hidden=hidden and not own):
                return pencil_pen.draw(g, pen, camera, ways, mesh, ink, mats, tints, hidden, height)

            drawn.append(g.nest(f"{title} · 上笔", draw, mine, mesh))
    g.node("NodeGroupOutput", {0: g.join(drawn)}, None)
    return g.tree


def widths_of(text):
    """{kind: width} out of "外轮廓=2,硬边=1"."""
    labels, out = {label: key for key, label in KINDS}, {}
    for part in filter(None, (p.strip() for p in text.replace("，", ",").split(","))):
        kind, _, width = (x.strip() for x in part.partition("="))
        key = labels.get(kind, kind)
        try:
            out[key] = float(width)
        except ValueError:
            out[key] = -1.0
        if key not in NUMBER or not 0 <= out[key] <= 200:
            raise ValueError(
                f"hidden_lines 要写成 外轮廓=2,硬边=1；看不懂：{part}。可用：{'、'.join(labels)}"
            )
    return {key: width for key, width in out.items() if width > 0}


def dials(obj):
    """name -> (get, set) of the settings of a line set that can be turned without drawing it anew."""
    mod = obj.modifiers.get(PEN)
    if mod is None:  # a set whose objects are all gone
        return {}
    found = {}
    for item in mod.node_group.interface.items_tree:
        if item.item_type == "SOCKET" and item.in_out == "INPUT" and item.socket_type == "NodeSocketFloat":
            found[item.name] = item.identifier
    # The inputs are looked up every time: Blender may free them between two accesses.
    return {
        name: (
            lambda key=key: getattr(mod.properties.inputs, key).value,
            lambda value, key=key: setattr(getattr(mod.properties.inputs, key), "value", value),
        )
        for name, key in found.items()
    }


def owned(scene):
    """The line sets of this scene: name -> settings, in the order they were made."""
    out = {}
    for obj in scene.objects:
        if obj.type == "GREASEPENCIL" and OWN in obj:
            v = json.loads(obj[OWN])
            out[v["name"]] = v
    return dict(sorted(out.items(), key=lambda item: item[1]["order"]))


def objects_of(scene, name=None):
    return [
        o
        for o in scene.objects
        if o.type == "GREASEPENCIL" and OWN in o and name in (None, json.loads(o[OWN])["name"])
    ]


def camera_of(scene):
    """The camera of the scene, or while it has none the one the lines were last drawn for."""
    kept = (obj.get(KEPT_CAMERA) for obj in objects_of(scene))
    return scene.camera or next((cam for cam in kept if cam and cam.name in scene.objects), None)


def remove(scene, name=None):
    _delete(objects_of(scene, name))


def _delete(objects):
    for obj in objects:
        data = obj.data
        inks = [m for m in data.materials if m]
        tops = {m.node_group for m in obj.modifiers if m.type == "NODES"} - {None}
        nested = {n.node_tree for tree in tops for n in tree.nodes if n.type == "GROUP"} - {None}
        trees = [*tops, *nested]  # the outer ones first, or the inner still have users
        sources = [c for key in SOURCES if (c := obj.get(f"{OWN}_{key}"))]
        bpy.data.objects.remove(obj)
        if not data.users:
            bpy.data.grease_pencils.remove(data)
        for tree in trees:
            if not tree.users:
                bpy.data.node_groups.remove(tree)
        for ink in inks:
            if not ink.users:
                bpy.data.materials.remove(ink)
        for source in sources:
            for child in list(source.children):
                bpy.data.collections.remove(child)
            bpy.data.collections.remove(source)


def _draw(scene, camera, v, own, walls, masks, mats, tints):
    name = f"{NAME} · {v['name']}"
    data = bpy.data.grease_pencils.new(name)
    inks = {}
    for pen in ({"name": ""}, *v["pens"].values()):
        if pen["name"] not in inks:
            how = v | pen
            ink = pencil_brush.ink(f"{name} {pen['name']}".strip(), how)
            inks[pen["name"]] = ink
            data.materials.append(ink)
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    # What is hidden has been worked out already, so nothing may cut into a stroke again.
    obj.show_in_front = True
    obj.pass_index = v["number"]
    obj.hide_render = v["apart"]
    groups = dict(zip(SOURCES, (own, walls, masks), strict=True))
    made = {key: pencil_find.collection(f"{name} · {key}", g) if g else None for key, g in groups.items()}
    if own:
        if v["intersection"] > 0:
            data.layers.new(pencil_find.CUT).frames.new(scene.frame_start)
            mod = obj.modifiers.new(pencil_find.CUT, "LINEART")
            mod.source_type, mod.source_collection = "COLLECTION", made["own"]
            mod.target_layer, mod.target_material = pencil_find.CUT, inks[""]
            for switch in SWITCHES:
                setattr(mod, switch, switch == "use_intersection")
            mod.use_multiple_levels, mod.level_start, mod.level_end = (
                True,
                0,
                128,
            )  # hidden or not is told later
            mod.split_angle, mod.radius, mod.stroke_depth_offset = 0.0, 0.001, 0.0
        pen = obj.modifiers.new(PEN, "NODES")
        pen.node_group = _group(scene, camera, v, made, mats, inks, tints)
    kept = {k: x for k, x in v.items() if k != "pens"} | {"pens": v["pens_text"]}
    kept.pop("pens_text")
    obj[OWN] = json.dumps(kept, ensure_ascii=False)
    obj[KEPT_CAMERA] = camera
    for key, source in made.items():
        if source:
            obj[f"{OWN}_{key}"] = source
    return obj


def _parted(objects, v):
    """The objects in groups that are outlined as one: all of them, or those of a collection."""
    if v["merge"]:
        return [objects]
    groups, left = [], list(objects)
    for name in v["groups_list"]:
        inside = set(bpy.data.collections[name].all_objects)
        mine = [o for o in left if o in inside]
        left = [o for o in left if o not in inside]
        groups += [mine] if mine else []
    return groups + [[o] for o in left]


def rebuild(scene, sets, targets, chosen, tints):
    """Draws all line sets again. `targets` and `chosen` map a set's name to its objects and materials.

    The old ones go only when all the new ones are there; if one fails, nothing has changed.
    """
    old = objects_of(scene)
    owners = [getattr(bpy.data, kind) for kind in MADE]
    before = [set(owner) for owner in owners]
    try:
        _draw_all(scene, sets, targets, chosen, tints)
    except Exception:
        for owner, had in zip(owners, before, strict=True):
            for item in set(owner) - had:
                owner.remove(item)
        raise
    fresh = [(owner, item) for owner, had in zip(owners, before, strict=True) for item in set(owner) - had]
    _delete(old)
    for owner, item in fresh:  # named beside the old ones, they had to take a number
        name = re.sub(r"\.\d{3}$", "", item.name)
        if name not in owner:
            item.name = name


def _draw_all(scene, sets, targets, chosen, tints):
    camera = camera_of(scene)
    named = {o for v in sets.values() if v["objects"] for o in targets[v["name"]]}
    taken = {m for mats in chosen.values() for m in mats["only"]}
    solid = [
        o
        for o in scene.objects
        if not o.hide_render and (o.type == "MESH" or (o.type == "EMPTY" and o.instance_type == "COLLECTION"))
    ]
    mine, claimed = {}, set()
    for name, v in sorted(sets.items(), key=lambda item: -item[1]["priority"]):
        here = [o for o in targets[name] if v["objects"] or o not in named]
        mine[name] = [o for o in here if o not in claimed]
        if v["priority"] > 0:
            claimed |= set(here)
    # Of objects that are as far away as each other the last one made is drawn on top.
    for name, v in sorted(sets.items(), key=lambda item: (item[1]["layer"], item[1]["order"])):
        only = chosen[name]["only"]
        without = [] if only else sorted(taken, key=lambda m: m.name)
        over = [o for other, s in sets.items() if other != name and s["mask_hidden"] for o in mine[other]]
        mats = chosen[name] | {"without": without, "culled": pencil_find.culled(solid)}
        _draw(
            scene,
            camera,
            v,
            _parted(mine[name], v) if mine[name] else [],
            [[o] for o in solid],
            [[o] for o in over],
            mats,
            tints,
        )
