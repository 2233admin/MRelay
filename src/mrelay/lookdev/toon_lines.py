# SPDX-License-Identifier: GPL-3.0-only
"""Drawn lines on Blender's own Line Art, with a pen per kind of line the way PSOFT Pencil+ sorts them.

The hull of toon_nodes is quick and moves with the model; this one also draws folds, crossings, borders
between materials and hidden edges, as strokes with tapering ends.
"""

from __future__ import annotations

import bpy

NAME = "MRelay · 勾线"
SOURCE = "MRelay · 勾线来源"
OWN = "mrelay_values"  # marks the object and holds the settings it was drawn with
KINDS = ("use_contour", "use_crease", "use_intersection", "use_material", "use_edge_mark", "use_loose")
# Layer, share of the line width, what it draws, and whether it is the inside of the silhouette.
PENS = (
    ("外轮廓", 1.0, ("use_contour",), False),
    ("内轮廓", 0.6, ("use_contour",), True),
    ("结构线", 0.4, ("use_crease", "use_intersection", "use_material", "use_edge_mark"), None),
)
HIDDEN = ("隐藏线", 0.35, ("use_contour", "use_crease", "use_intersection"), None)


def find(scene):
    """The drawn lines of this scene; None when it has none."""
    return next((o for o in scene.objects if o.type == "GREASEPENCIL" and OWN in o), None)


def remove(scene):
    """Takes the lines out of this scene. Other scenes that show the same ones keep them."""
    obj = find(scene)
    if obj is not None and len(obj.users_scene) > 1:
        rest, held = [s for s in obj.users_scene if s != scene], set(obj.users_collection)
        here = held & {scene.collection, *scene.collection.children_recursive}
        for other in rest:  # one that has it through a collection of both scenes gets it directly
            if not (held - here) & {other.collection, *other.collection.children_recursive}:
                other.collection.objects.link(obj)
        for group in here:
            group.objects.unlink(obj)
    elif obj is not None:
        data, inks = obj.data, [m for m in obj.data.materials if m]
        groups = {m.source_collection for m in obj.modifiers if m.type == "LINEART"} - {None}
        bpy.data.objects.remove(obj)
        for group in groups:
            bpy.data.collections.remove(group)
        if not data.users:
            bpy.data.grease_pencils.remove(data)
        for ink in inks:
            if not ink.users:
                bpy.data.materials.remove(ink)


def _trace(obj, pen, group, ink, width, crease):
    layer, share, kinds, inside = pen
    mod = obj.modifiers.new(layer, "LINEART")
    mod.source_type, mod.source_collection = "COLLECTION", group
    mod.target_layer, mod.target_material = layer, ink
    for kind in KINDS:
        setattr(mod, kind, kind in kinds)
    mod.crease_threshold = crease
    mod.radius = width / 2 * share
    mod.stroke_depth_offset = width  # else half the stroke sinks into the surface
    if inside is not None:
        mod.silhouette_filtering = "GROUP"
        mod.use_invert_silhouette = inside
    if layer == HIDDEN[0]:
        mod.use_multiple_levels, mod.level_start, mod.level_end = True, 1, 1


def _shape_strokes(obj, width, taper, wobble, overshoot):
    """What makes a traced line look drawn: evened out, loose, past corners, thin at the ends."""
    smooth = obj.modifiers.new("顺线", "GREASE_PENCIL_SMOOTH")
    smooth.factor, smooth.step, smooth.use_keep_shape = 0.5, 4, True
    if overshoot > 0:
        longer = obj.modifiers.new("出头", "GREASE_PENCIL_LENGTH")
        longer.mode = "ABSOLUTE"
        longer.start_length = longer.end_length = overshoot * width
        longer.use_curvature = True
    if wobble > 0:
        loose = obj.modifiers.new("手抖", "GREASE_PENCIL_NOISE")
        loose.factor, loose.noise_scale, loose.use_random = wobble * 0.2, 0.1, False
        loose.factor_thickness = wobble * 0.5
    if taper > 0:
        pressure = obj.modifiers.new("笔压", "GREASE_PENCIL_THICKNESS")
        pressure.use_custom_curve = True
        # The curve says where the factor counts: at the two ends.
        pressure.thickness_factor = 1.0 - taper
        curve = pressure.custom_curve.curves[0]
        curve.points[0].location, curve.points[-1].location = (0.0, 1.0), (1.0, 1.0)
        for at in (0.15, 0.85):
            curve.points.new(at, 0.0)
        pressure.custom_curve.update()


def draw(scene, objects, width, color, *, crease, taper, wobble, overshoot, hidden):
    """Replaces the drawn lines of the scene by lines round these objects. Width in metres."""
    remove(scene)
    # A collection of its own that no scene shows: it only tells Line Art whom to trace.
    group = bpy.data.collections.new(SOURCE)
    for obj in objects:
        group.objects.link(obj)
    data = bpy.data.grease_pencils.new(NAME)
    ink = bpy.data.materials.new(NAME)
    bpy.data.materials.create_gpencil_data(ink)
    ink.grease_pencil.color = color
    data.materials.append(ink)
    line = bpy.data.objects.new(NAME, data)
    scene.collection.objects.link(line)
    pens = (*PENS, HIDDEN) if hidden else PENS
    for pen in pens:
        data.layers.new(pen[0]).frames.new(scene.frame_start)
        _trace(line, pen, group, ink, width, crease)
    _shape_strokes(line, width, taper, wobble, overshoot)
    if hidden:
        dash = line.modifiers.new("虚线", "GREASE_PENCIL_DASH")
        dash.tree_node_filter = HIDDEN[0]
    return line
