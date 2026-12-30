# SPDX-License-Identifier: GPL-3.0-only
"""The lines on their own: as a picture with a clear ground, and as outlines a drawing program can edit."""

from __future__ import annotations

from contextlib import contextmanager
from itertools import pairwise
from xml.sax.saxutils import quoteattr

import bpy
import numpy as np
from mathutils import Color

from . import pencil
from .pencil_graph import Eye, Graph


def _read(attributes, name, count, width=1):
    kinds = {1: "value", 3: "vector", 4: "color"}
    out = np.zeros(count * width, np.float32)
    if name in attributes:
        attributes[name].data.foreach_get(kinds[width], out)
    return out.reshape(count, width) if width > 1 else out


def _outline(points, half):
    """The edge of a stroke of changing width, as one closed ring of points."""
    way = np.gradient(points, axis=0) if len(points) > 1 else np.array([[1.0, 0.0]])
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    side = np.stack([-way[:, 1], way[:, 0]], 1) * half[:, None]
    ring = [points + side]
    for at, sign in ((-1, 1.0), (0, -1.0)):  # round caps
        base = np.arctan2(way[at, 1], way[at, 0]) + (0.0 if sign > 0 else np.pi)
        turn = base + np.pi / 2 - np.linspace(0, np.pi, 6)[1:-1]
        cap = points[at] + half[at] * np.stack([np.cos(turn), np.sin(turn)], 1)
        ring.append(cap)
        if sign > 0:
            ring.append((points - side)[::-1])
    return np.concatenate(ring)


def _drawn(drawing, view, lens, width, height):
    """(kind, hidden, outline in pixels, colour, opacity) of every stroke of a drawing."""
    attributes, count = drawing.attributes, len(drawing.attributes["position"].data)
    place = _read(attributes, "position", count, 3)
    radius, opacity = (_read(attributes, n, count) for n in ("radius", "opacity"))
    kind, behind = (_read(attributes, n, count) for n in ("kind", "hidden"))
    color = _read(attributes, "vertex_color", count, 4)
    clip = np.c_[place, np.ones(count)] @ view.T
    w = np.maximum(clip[:, 3:], 1e-6)
    flat = clip[:, :2] / w * (0.5, -0.5) + 0.5
    flat *= (width, height)
    half = radius * lens[1][1] * height / 2 / w[:, 0]
    edges = np.array([o.value for o in drawing.curve_offsets])
    for a, b in pairwise(edges):
        if half[a:b].max(initial=0.0) > 0.01:
            which = pencil.KINDS[round(float(kind[a]))]
            ring = _outline(flat[a:b].astype(float), half[a:b])
            yield which, behind[a] > 0.5, ring, color[a:b].mean(0), float(opacity[a:b].mean())


def strokes(scene, depsgraph, picks):
    """(set, kind, hidden, outline in pixels, colour, opacity) of every stroke, far sets first."""
    render = scene.render
    width, height = (
        n * render.resolution_percentage / 100 for n in (render.resolution_x, render.resolution_y)
    )
    camera = scene.camera.evaluated_get(depsgraph)
    lens = np.array(camera.calc_matrix_camera(depsgraph, x=int(width), y=int(height)))
    camera_view = lens @ np.array(camera.matrix_world.normalized().inverted())
    for obj, v in picks:
        placed = obj.evaluated_get(depsgraph)
        view = camera_view @ np.array(placed.matrix_world)
        for layer in placed.data.layers:
            for frame in layer.frames[:1]:
                for stroke in _drawn(frame.drawing, view, lens, width, height):
                    yield v["name"], *stroke


def _hex(color):
    rgb = Color([max(0.0, min(1.0, float(c))) for c in color[:3]]).from_scene_linear_to_srgb()
    return "#" + "".join(f"{round(max(0.0, min(1.0, c)) * 255):02X}" for c in rgb)


def write_svg(path, scene, depsgraph, picks, kinds, which):
    """One group per line set, in it one per kind of line; every stroke is a filled outline."""
    render, groups = scene.render, {}
    for name, (key, label, *_), hidden, ring, color, opacity in strokes(scene, depsgraph, picks):
        if (kinds and key not in kinds) or which not in ("全部", "被挡住的" if hidden else "看得见的"):
            continue
        shape = "M" + "L".join(f"{x:.2f} {y:.2f}" for x, y in ring) + "Z"
        fade = f' fill-opacity="{opacity:.3f}"' if opacity < 0.999 else ""
        group = groups.setdefault((name + (" · 隐藏线" if hidden else ""), label), [])
        group.append(f'<path d="{shape}" fill="{_hex(color)}"{fade}/>')
    size = [round(n * render.resolution_percentage / 100) for n in (render.resolution_x, render.resolution_y)]
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size[0]}" height="{size[1]}" '
        f'viewBox="0 0 {size[0]} {size[1]}">',
    ]
    for name in dict.fromkeys(n for n, _ in groups):
        lines.append(f"<g id={quoteattr(name)}>")
        for (owner, label), paths in groups.items():
            if owner == name:
                lines += [f"<g id={quoteattr(f'{name} · {label}')}>", *paths, "</g>"]
        lines.append("</g>")
    path.write_text("\n".join([*lines, "</svg>", ""]), encoding="utf-8")
    return sum(len(p) for p in groups.values())


@contextmanager
def alone(scene, picks, kinds, which):
    """While it lasts a render of the scene shows only these lines, on a clear ground."""
    shown = {obj for obj, *_ in picks}
    mute = {label for key, label in pencil.KINDS if kinds and key not in kinds}
    mute |= {"看得见的": {pencil.UNSEEN}, "被挡住的": {pencil.SEEN}}.get(which, set())
    image, saved, turned = scene.render.image_settings, [], []

    def change(owner, name, value):
        saved.append((owner, name, getattr(owner, name)))
        setattr(owner, name, value)

    try:
        change(scene.render, "film_transparent", True)
        change(scene.render, "use_compositing", False)
        change(scene.render, "use_sequencer", False)
        saved.append((image, "color_depth", image.color_depth))  # another format may not have this depth
        change(image, "file_format", "PNG")
        change(image, "color_mode", "RGBA")
        for obj in scene.objects:
            if obj in shown:
                change(obj, "hide_render", False)
                for name, (get, put) in pencil.dials(obj).items():
                    if name in mute:
                        turned.append((put, get()))
                        put(0.0)
            elif obj.type == "GREASEPENCIL":
                change(obj, "hide_render", True)
            else:  # hidden ones would no longer be traced; a hole in the picture is what they may leave
                change(obj, "is_holdout", True)
        yield
    finally:
        for owner, name, value in reversed(saved):
            setattr(owner, name, value)
        for put, value in turned:
            put(value)
        bpy.context.view_layer.update()


@contextmanager
def by_depth(scene, picks, span):
    """While it lasts the lines are grey: white at the near end of the span, black at the far one."""
    if span is None:
        yield
        return
    g = Graph("MRelay · 远近")
    g.tree.interface.new_socket("0", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.tree.interface.new_socket("0", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    _, depth = Eye(g, scene.camera).seen(g.node("GeometryNodeInputPosition"))
    # Written to be read back: the number in the file is the share of the way, not a brightness.
    grey = g.math("POWER", g.no(g.between(depth, *span)), 2.2)
    color = g.node("FunctionNodeCombineColor", {0: grey, 1: grey, 2: grey})
    drawn = g.node("NodeGroupInput")
    drawn = g.node(
        "GeometryNodeSetGreasePencilColor", {0: drawn, "Color": color, "Opacity": 1.0}, mode="STROKE"
    )
    g.node("NodeGroupOutput", {0: drawn}, None)
    objects, added = [obj for obj, *_ in picks], []
    try:
        for obj in objects:
            mod = obj.modifiers.new("MRelay · 远近", "NODES")
            mod.node_group = g.tree
            added.append((obj, mod))
        yield
    finally:
        for obj, mod in added:
            obj.modifiers.remove(mod)
        bpy.data.node_groups.remove(g.tree)


def fill(file, color):
    """Lays a picture with a clear ground on a colour."""
    image = bpy.data.images.load(str(file))
    try:
        pixels = np.empty(len(image.pixels), np.float32)
        image.pixels.foreach_get(pixels)
        pixels = pixels.reshape(-1, 4)
        ground = np.array(Color(color[:3]).from_scene_linear_to_srgb())
        pixels[:, :3] = pixels[:, :3] * pixels[:, 3:] + ground * (1 - pixels[:, 3:])
        pixels[:, 3] = 1.0
        image.pixels.foreach_set(pixels.ravel())
        image.file_format = "PNG"
        image.save()
    finally:
        bpy.data.images.remove(image)
