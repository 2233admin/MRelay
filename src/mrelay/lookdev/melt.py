# SPDX-License-Identifier: GPL-3.0-only
"""Snow that thaws on a stocking: lumps shrink, their water goes into the cloth, spreads in it and runs down.

The water is worked out once over the frames of the scene, on the net of the stocking itself. Each lump gives
as much as there is in it. Cloth takes up a film of so many hundredths of a mm; wet threads hand it on to dry
ones the faster the wetter they are, which is why a stain has an edge (the porous medium equation). What is
more than the cloth can hold runs down, whichever way that is in each frame. Kept is only when each place gets
wet and how wet, so the frames can be shown in any order.
"""

import json

import bpy
import numpy as np

from . import stocking, toon_nodes, weave, wet

THAW, SEEP, LAYER, VERSION = "MRelay 雪化", "MRelay 雪水", "MRelay 湿布", 3
WHOLE = "\n"  # the snow that is no patch; nothing in the scene has such a name
SLOTS, MOST = "mrelay_damp", 8  # each patch wets a stocking by itself, so many at most
ENDS = ("", *(str(k) for k in range(1, MOST)))
DAMP, MARK = "mrelay_damp", "mrelay_damp_layer"
FILM = 0.05  # mm of water a thin stocking holds
PACKED = 0.12  # how much of loose snow is water
SOLE = 1.1  # how full the cloth under a sole gets that stood in snow
RUN = 30.0  # mm a second: how fast what the cloth cannot hold runs straight down
CREEP = 20.0  # mm2 a second: how fast it spreads where the cloth is full


def times(rows, begins, fps, seconds):
    """(frame a lump begins to thaw, frame it is gone): twice as thick takes twice as long."""
    size = rows / 2.0  # against a lump 2 mm in radius
    return begins, begins + np.maximum(size, 0.15) * seconds * fps


def held(sock):
    """What wetted a stocking: {which patch: the suffix of its attributes}."""
    if sock.get(SLOTS):
        return json.loads(sock[SLOTS])
    return {WHOLE: ""} if sock.data.attributes.get("damp_most") else {}


def full(place, names):
    """Whether these stockings have no room left for the water of one more patch."""
    socks = [o for o in bpy.data.objects if o.get(stocking.MARK) in names]
    return any(place not in (has := held(o)) and WHOLE not in has and len(has) >= MOST for o in socks)


def _socket(mod, name, value):
    item = next(k for k in mod.node_group.interface.items_tree if k.name == name and k.in_out == "INPUT")
    getattr(mod.properties.inputs, item.identifier).value = value


def _soft(t, frame, first, last):
    return t.step(frame, first, t.math("MAXIMUM", last, t.math("ADD", first, 1e-3)))


def _store(t, body, name, value):
    given = {"Geometry": body, "Name": name, "Value": value}
    return t.node("GeometryNodeStoreNamedAttribute", given, domain="POINT").outputs[0]


def _own(t, name):
    return t.node("GeometryNodeInputNamedAttribute", {0: name}, data_type="FLOAT").outputs[0]


def _time_group(name, build):
    tree, new = toon_nodes._group(name, "GeometryNodeTree", VERSION)
    if not new:
        return tree
    toon_nodes._socket(tree, "Geometry", "NodeSocketGeometry")
    toon_nodes._socket(tree, "Geometry", "NodeSocketGeometry", "OUTPUT")
    t = toon_nodes._Tree(tree)
    body = t.node("NodeGroupInput").outputs[0]
    frame = t.node("GeometryNodeInputSceneTime").outputs["Frame"]

    def share(end=""):
        return _soft(t, frame, _own(t, "damp_from" + end), _own(t, "damp_till" + end))

    t.node("NodeGroupOutput", {0: build(t, body, share)})
    return tree


def thaw_group():
    """Before the lumps are melted together: each has the size that is left of it."""

    def build(t, body, share):
        left = t.math("POWER", t.math("SUBTRACT", 1.0, share()), 0.6)
        body = _store(t, body, "radius", t.math("MULTIPLY", _own(t, "radius"), left))
        return _store(t, body, "lift", t.math("MULTIPLY", _own(t, "lift"), left))

    return _time_group(THAW, build)


def seep_group():
    """How wet the cloth is now: as wet as the patch makes it that wets it most."""

    def build(t, body, share):
        much = 0.0
        for end in ENDS:
            much = t.math("MAXIMUM", much, t.math("MULTIPLY", _own(t, "damp_most" + end), share(end)))
        return _store(t, body, DAMP, much)

    return _time_group(SEEP, build)


def layer_group():
    """Wet cloth over any material: water in the gaps of the net, so it is darker, clearer, and shines."""
    tree, new = toon_nodes._group(LAYER, "ShaderNodeTree", VERSION)
    if not new:
        return tree
    toon_nodes._socket(tree, "Shader", "NodeSocketShader")
    toon_nodes._socket(tree, "毫米", "NodeSocketFloat", default=0.001, low=0.0, high=1e6)
    toon_nodes._socket(tree, "Shader", "NodeSocketShader", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i, m = t.node("NodeGroupInput").outputs, t.math
    much = t.node("ShaderNodeAttribute", attribute_name=DAMP).outputs["Factor"]
    place = t.node("ShaderNodeAttribute", attribute_name=wet.PLACE).outputs["Vector"]
    at = t.vec("SCALE", place, m("DIVIDE", 1.0, m("MAXIMUM", i["毫米"], 1e-9)))
    rag = t.node("ShaderNodeTexNoise", {"Vector": at, "Scale": 0.32, "Detail": 5.0}).outputs["Factor"]
    much = m("MULTIPLY_ADD", m("SUBTRACT", rag, 0.5), m("MULTIPLY", t.step(much, 0.0, 0.25), 0.7), much)
    full = m("MULTIPLY_ADD", t.step(much, 0.18, 0.34), 0.6, m("MULTIPLY", t.step(much, 0.3, 1.0), 0.4))
    clear = t.node("ShaderNodeBsdfTransparent", {0: (0.18, 0.15, 0.145, 1)}).outputs[0]
    body = t.node("ShaderNodeMixShader", {0: m("MULTIPLY", full, 0.45), 1: i["Shader"], 2: clear}).outputs[0]
    # The film is not even: it stands thicker here and there, and that is what glitters.
    wave = t.node("ShaderNodeTexNoise", {"Vector": at, "Scale": 0.55, "Detail": 3.0}).outputs["Factor"]
    bump = t.node("ShaderNodeBump", {"Height": wave, "Distance": m("MULTIPLY", i["毫米"], 0.35)}).outputs[0]
    shine = t.node("ShaderNodeBsdfAnisotropic", {"Roughness": 0.24, "Normal": bump}).outputs[0]
    facing = t.node("ShaderNodeFresnel", {"IOR": 1.45, "Normal": bump}).outputs[0]
    film = m("MULTIPLY", m("MULTIPLY", t.step(much, 0.3, 0.9), facing), 0.65)
    out = t.node("ShaderNodeMixShader", {0: film, 1: body, 2: shine}).outputs[0]
    # The light on the skin is reckoned in the cloth already.
    bare = t.node("ShaderNodeBsdfTransparent", {0: (1, 1, 1, 1)}).outputs[0]
    near = weave.from_skin(t, i["毫米"])
    t.node("NodeGroupOutput", {0: t.node("ShaderNodeMixShader", {0: near, 1: out, 2: bare}).outputs[0]})
    return tree


def _cover(mat, mm):
    """Puts the wet layer over what the material was, once."""
    if mat.get(MARK) or not mat.node_tree:
        return
    end = next((n for n in mat.node_tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
    if end is None or not end.inputs[0].links:
        return
    was = end.inputs[0].links[0].from_socket
    t = toon_nodes._Tree(mat.node_tree)
    node = t.node("ShaderNodeGroup", {"Shader": was, "毫米": mm}, node_tree=layer_group())
    node.name, node.location = "湿布", (end.location.x, end.location.y - 200)
    mat.node_tree.links.new(node.outputs[0], end.inputs[0])
    mat[MARK] = True


def dry(names, place=None):
    """Takes the water off the stockings of these things (of all, without names); with place, that patch's."""
    for obj in [
        o for o in bpy.data.objects if stocking.MARK in o and (not names or o[stocking.MARK] in names)
    ]:
        rest = {k: end for k, end in held(obj).items() if place is not None and k not in (place, WHOLE)}
        for end in set(ENDS) - set(rest.values()):
            for name in ("damp_from", "damp_till", "damp_most"):
                if (old := obj.data.attributes.get(name + end)) is not None:
                    obj.data.attributes.remove(old)
        if rest:
            obj[SLOTS] = json.dumps(rest)
            continue
        obj.pop(SLOTS, None)
        for mod in [
            k for k in obj.modifiers if k.type == "NODES" and k.node_group and k.node_group.name == SEEP
        ]:
            obj.modifiers.remove(mod)
        for mat in [s.material for s in obj.material_slots if s.material and s.material.get(MARK)]:
            node = mat.node_tree.nodes.get("湿布")
            if node and node.inputs[0].links:
                was = node.inputs[0].links[0].from_socket
                for link in list(node.outputs[0].links):
                    mat.node_tree.links.new(was, link.to_socket)
                mat.node_tree.nodes.remove(node)
            del mat[MARK]


def shrink(made, begins, ends):
    """Lets the lumps on an object of grains go, each in its time."""
    for name, value in (("damp_from", begins), ("damp_till", ends)):
        made.data.attributes.new(name, "FLOAT", "POINT").data.foreach_set("value", value)
    mod = made.modifiers.new("雪化", "NODES")
    mod.node_group = thaw_group()
    made.modifiers.move(len(made.modifiers) - 1, 0)


def spread(give, first, last, ends, size, room, heights, fps):
    """(frame it begins, frame it is full, how full) for each point of the cloth.

    give: how full a point would get of what thaws on it, from first to last (frames). ends, size: the net and
    how long its threads are, mm. heights(k): mm, how high each point is in the k-th frame of room.
    """
    a, b = ends.T
    count = len(give)
    full, most = np.zeros(count), np.zeros(count)
    begins, till = np.full(count, 1e9), np.full(count, 1e9)
    # By the common mesh of the net: a few very short threads would ask for hundreds of steps.
    hand = CREEP / fps / float(np.median(size)) ** 2
    parts = min(int(np.ceil(max(hand / 0.1, 1))), 40)
    hand = min(hand, 0.1 * parts)
    run = min(RUN / fps / float(np.median(size)) / parts, 0.25)
    long = np.maximum(last - first, 1e-3)
    history = []
    for k, frame in enumerate(room):
        share = np.clip((frame - first) / long, 0, 1) - np.clip((frame - 1 - first) / long, 0, 1)
        full += give * share
        high = heights(k)
        fall = np.clip((high[a] - high[b]) / size, -1, 1)
        for _ in range(parts):
            held = np.minimum(full, 1.0)  # full threads suck no more: the rest can only run
            flow = hand / parts * (held[a] ** 2 - held[b] ** 2) / 2
            over = np.where(fall > 0, np.maximum(full[a] - 1, 0), -np.maximum(full[b] - 1, 0))
            flow += run * over * np.abs(fall)
            full += np.bincount(b, flow, count) - np.bincount(a, flow, count)
        most = np.maximum(most, full)
        history.append(most.astype(np.float32))
    top = np.minimum(most, 1.0)
    for k, frame in enumerate(room):
        begins = np.where((begins > 1e8) & (history[k] > 0.1 * top) & (top > 0.02), frame - 1, begins)
        till = np.where((till > 1e8) & (history[k] >= 0.92 * top) & (top > 0.02), frame, till)
    return begins, np.maximum(till, begins + 1), top


def soak(ctx, obj, lumps, touched, tall, frames, mm, seconds, place=WHOLE):
    """Wets the stockings on obj with what thaws there.

    lumps: rows of (three corners, their weights, radius, begins, ends). touched: when each corner of obj was
    first in the snow (nan: never). tall: how high each corner of obj is, frame by frame. place: which patch
    the water is from; what others left there stays.
    """
    fps = ctx.scene.render.fps / ctx.scene.render.fps_base
    socks = [o for o in bpy.data.objects if o.get(stocking.MARK) == obj.name]
    for sock in socks:
        mesh, count = sock.data, len(sock.data.vertices)
        corners = np.empty((3, count), dtype=np.int32)
        weights = np.empty((3, count), dtype=np.float32)
        for k in range(3):
            mesh.attributes[f"v{k}"].data.foreach_get("value", corners[k])
            mesh.attributes[f"w{k}"].data.foreach_get("value", weights[k])
        points = np.empty(3 * count, dtype=np.float32)
        mesh.vertices.foreach_get("co", points)
        points = points.reshape(-1, 3) / mm
        ends = np.empty(2 * len(mesh.edges), dtype=np.int32)
        mesh.edges.foreach_get("vertices", ends)
        ends = ends.reshape(-1, 2).astype(np.int64)
        size = np.maximum(np.linalg.norm(points[ends[:, 0]] - points[ends[:, 1]], axis=1), 0.05)
        area = float(np.median(size)) ** 2
        # A lump lies on a triangle of the leg; the points of the cloth nearest that one drink it.
        spots = _spots(obj, sock, corners, weights, points, lumps, mm)
        water = 4 / 3 * np.pi * (lumps[:, 6] / mm) ** 3 * PACKED
        # Lumps lie in one another: together they are no deeper than the largest is thick.
        thick = np.zeros(count)
        np.maximum.at(thick, spots, 2 * lumps[:, 6] / mm)
        give = np.minimum(np.bincount(spots, water, count) / area, thick * PACKED) / FILM
        first = np.full(count, 1e9)
        np.minimum.at(first, spots, lumps[:, 7])
        last = np.zeros(count)
        np.maximum.at(last, spots, lumps[:, 8])
        # The dust between the lumps thaws at once where it touches, and leaves the cloth damp.
        when = np.max(touched[corners], axis=0)
        damp = np.isfinite(when)
        # Under a sole it is pressed on hard, and the warmth of the foot melts more than the cloth can hold.
        normals = np.empty(3 * count, dtype=np.float32)
        mesh.vertices.foreach_get("normal", normals)
        under = np.clip((-normals[2::3] - 0.5) / 0.35, 0, 1)
        give[damp] += 0.05 + SOLE * under[damp]
        first[damp] = np.minimum(first[damp], when[damp])
        last[damp] = np.maximum(last[damp], when[damp] + 0.5 * seconds * fps)

        def heights(k, corners=corners, weights=weights):
            return (tall[min(k, len(tall) - 1)][corners] * weights).sum(axis=0) / mm

        begins, till, most = spread(give, first, last, ends, size, frames, heights, fps)
        has = held(sock)
        end = has[place] = next(e for e in ENDS if e not in has.values())
        for name, value in (("damp_from", begins), ("damp_till", till), ("damp_most", most)):
            mesh.attributes.new(name + end, "FLOAT", "POINT").data.foreach_set("value", value)
        sock[SLOTS] = json.dumps(has)
        if not any(k.type == "NODES" and k.node_group and k.node_group.name == SEEP for k in sock.modifiers):
            sock.modifiers.new("雪水", "NODES").node_group = seep_group()
        for mat in {s.material for s in sock.material_slots if s.material}:
            _cover(mat, mm)
    return len(socks)


def _spots(obj, sock, corners, weights, points, lumps, mm):
    """For each lump the point of the cloth it lies on, both as they were when the stocking was put on."""
    from mathutils.kdtree import KDTree

    # Where a corner of the leg was then follows from the cloth tied to it.
    count = int(max(corners.max(), lumps[:, :3].max())) + 1
    share = np.zeros(count)
    put = np.zeros((count, 3))
    for k in range(3):
        share += np.bincount(corners[k], weights[k], count)
        for axis in range(3):
            put[:, axis] += np.bincount(corners[k], weights[k] * points[:, axis], count)
    known = share > 1e-3
    put[known] /= share[known][:, None]
    tree = KDTree(len(points))
    for k, p in enumerate(points):
        tree.insert(p, k)
    tree.balance()
    out = np.zeros(len(lumps), dtype=np.int64)
    for n, row in enumerate(lumps):
        its, part = row[:3].astype(int), row[3:6] * known[row[:3].astype(int)]
        whole = part.sum()
        out[n] = tree.find(put[its].T @ part / whole)[1] if whole > 1e-6 else 0
    return out


__all__ = ["DAMP", "dry", "shrink", "soak", "spread", "times"]
