# SPDX-License-Identifier: GPL-3.0-only
"""Computed lines turned into drawings a hand can change: a keyframe for each, few points on a stroke."""

from __future__ import annotations

from itertools import pairwise

import bpy
import numpy as np

HAND = "mrelay_hand"
COPIED = (  # name, width, how a drawing hands it over
    ("radius", 1, "value", "FLOAT"),
    ("opacity", 1, "value", "FLOAT"),
    ("rotation", 1, "value", "FLOAT"),
    ("vertex_color", 4, "color", "FLOAT_COLOR"),
)
STROKE = (
    ("material_index", "INT"),
    ("cyclic", "BOOLEAN"),
    ("softness", "FLOAT"),
    ("kind", "FLOAT"),
    ("hidden", "FLOAT"),
)


def _keep(points, slack):
    """Which points a stroke cannot do without: nothing else strays from the rest by more than the slack.

    points: x, y in pixels and the width there, so a swelling keeps its points as a bend does. After
    Douglas and Peucker, 1973.
    """
    keep = np.zeros(len(points), bool)
    keep[[0, -1]] = True
    todo = [(0, len(points) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        way, off = points[b] - points[a], points[a + 1 : b] - points[a]
        length = way @ way
        along = np.clip(off @ way / length, 0, 1) if length > 1e-12 else np.zeros(len(off))
        far = np.linalg.norm(off - along[:, None] * way, axis=1)
        k = int(far.argmax())
        if far[k] > slack:
            keep[a + 1 + k] = True
            todo += [(a, a + 1 + k), (a + 1 + k, b)]
    return keep


def read(drawing, view, lens, width, height, slack, still=()):
    """The strokes of a computed drawing, thinned. still: kinds to leave out."""
    attributes = drawing.attributes
    count = len(attributes["position"].data)
    if not count:
        return None
    place = np.empty(count * 3, np.float32)
    attributes["position"].data.foreach_get("vector", place)
    place = place.reshape(-1, 3)
    values = {}
    for name, wide, key, _ in COPIED:
        if name in attributes:
            values[name] = np.empty(count * wide, np.float32)
            attributes[name].data.foreach_get(key, values[name])
            values[name] = values[name].reshape(count, wide)
    clip = np.c_[place, np.ones(count)] @ view.T
    w = np.maximum(clip[:, 3:], 1e-6)
    flat = clip[:, :2] / w * (width / 2, height / 2)
    half = values["radius"][:, 0] * lens[1][1] * height / 2 / w[:, 0]
    shape = np.c_[flat, half]
    edges = np.array([o.value for o in drawing.curve_offsets])
    kept, sizes, strokes = [], [], []
    for k, (a, b) in enumerate(pairwise(edges)):
        if b - a < 2 or half[a:b].max() <= 0.01:
            continue
        chosen = np.flatnonzero(_keep(shape[a:b], slack)) + a
        kept.append(chosen)
        sizes.append(len(chosen))
        strokes.append(k)
    if not kept:
        return None
    kept = np.concatenate(kept)
    out = {"position": place[kept], "sizes": sizes} | {n: v[kept] for n, v in values.items()}
    for name, _ in STROKE:
        if name in attributes and attributes[name].domain == "CURVE":
            whole = np.empty(len(edges) - 1, np.float32)
            attributes[name].data.foreach_get("value", whole)
            out[name] = whole[strokes]
        elif name in attributes:
            whole = np.empty(count, np.float32)
            attributes[name].data.foreach_get("value", whole)
            out[name] = whole[edges[:-1][strokes]]
    return out


def write(drawing, found):
    """Fills an empty drawing."""
    drawing.add_strokes(found["sizes"])
    attributes = drawing.attributes
    attributes["position"].data.foreach_set("vector", found["position"].ravel())
    for name, _, key, kind in COPIED:
        if name in found:
            target = attributes.get(name) or attributes.new(name, kind, "POINT")
            target.data.foreach_set(key, found[name].ravel())
    for name, kind in STROKE:
        if name in found:
            target = attributes.get(name) or attributes.new(name, kind, "CURVE")
            values = found[name]
            target.data.foreach_set("value", values if kind == "FLOAT" else values.astype(np.int32).tolist())
    drawing.tag_positions_changed()


def bake(scene, source, frames, slack):
    """A new object that holds the lines of `source` as drawings, one for each of the frames."""
    data = bpy.data.grease_pencils.new(source.name + " 手改")
    for mat in source.data.materials:
        data.materials.append(mat)
    obj = bpy.data.objects.new(data.name, data)
    scene.collection.objects.link(obj)
    obj.show_in_front = source.show_in_front
    obj[HAND] = source.name
    layer = data.layers.new("线")
    layer.use_lights = False
    before, strokes = scene.frame_current, 0
    width, height = scene.render.resolution_x, scene.render.resolution_y
    try:
        for frame in frames:
            scene.frame_set(frame)
            graph = bpy.context.evaluated_depsgraph_get()
            eye = scene.camera.evaluated_get(graph)
            lens = np.array(eye.calc_matrix_camera(graph, x=width, y=height))
            view = lens @ np.array(eye.matrix_world.inverted())
            layers = source.evaluated_get(graph).data.layers
            drawn = [cel.drawing for one in layers if (cel := one.current_frame()) is not None]
            found = [f for d in drawn if (f := read(d, view, lens, width, height, slack)) is not None]
            drawing = layer.frames.new(frame).drawing
            if found:
                names = set.intersection(*(set(f) for f in found)) - {"sizes"}
                whole = {n: np.concatenate([f[n] for f in found]) for n in names}
                whole["sizes"] = [s for f in found for s in f["sizes"]]
                write(drawing, whole)
                strokes += len(whole["sizes"])
    finally:
        scene.frame_set(before)
    return obj, strokes
