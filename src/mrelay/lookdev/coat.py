# SPDX-License-Identifier: GPL-3.0-only
"""What stays on a foot that has been in yogurt: a coat of it, uneven, that goes where the skin goes.

If a stocking was worn when it was stepped in, the coat is on the stocking, and comes off with it.
"""

import bpy
import numpy as np

from . import peel, stocking, toon_nodes
from . import stuff as goo

GROUP, VERSION = "MRelay 沾上的料", 1


def group():
    tree, new = toon_nodes._group(GROUP, "GeometryNodeTree", VERSION)
    if not new:
        return tree
    socket = toon_nodes._socket
    socket(tree, "Geometry", "NodeSocketGeometry")
    socket(tree, "谁身上", "NodeSocketObject")
    socket(tree, "料", "NodeSocketMaterial")
    for name in ("much", "from", "home"):
        socket(tree, name, "NodeSocketString")
    for name in ("厚", "毫米"):
        socket(tree, name, "NodeSocketFloat", default=0.001, low=0.0, high=1e6)
    socket(tree, "Geometry", "NodeSocketGeometry", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i, m, vec = t.node("NodeGroupInput").outputs, t.math, t.vec

    def own(name, kind="FLOAT"):
        return t.node("GeometryNodeInputNamedAttribute", {0: i[name]}, data_type=kind).outputs[0]

    body = t.node("GeometryNodeObjectInfo", {0: i["谁身上"]}, transform_space="RELATIVE").outputs["Geometry"]
    frame = t.node("GeometryNodeInputSceneTime").outputs["Frame"]
    clean = m("LESS_THAN", own("much"), 0.001)
    body = t.node(
        "GeometryNodeDeleteGeometry", {"Geometry": body, "Selection": clean}, domain="POINT"
    ).outputs[0]
    body = t.node("GeometryNodeSubdivideMesh", {"Mesh": body, "Level": 2}).outputs[0]
    at = vec("SCALE", own("home", "FLOAT_VECTOR"), m("DIVIDE", 1.0, i["毫米"]))
    big = t.node("ShaderNodeTexNoise", {"Vector": at, "Scale": 0.07, "Detail": 2.0}).outputs["Factor"]
    small = t.node("ShaderNodeTexNoise", {"Vector": at, "Scale": 0.3, "Detail": 1.0}).outputs["Factor"]
    # Deep down it is covered, higher up only in tongues.
    rough = m("MULTIPLY_ADD", m("SUBTRACT", big, 0.5), 2.2, m("MULTIPLY", m("SUBTRACT", small, 0.5), 0.5))
    much = m("ADD", own("much"), rough)
    much = m("MULTIPLY", t.step(much, 0.25, 0.9), t.step(frame, own("from"), m("ADD", own("from"), 1.0)))
    kept = t.node(
        "GeometryNodeStoreNamedAttribute", {"Geometry": body, "Name": "coat", "Value": much}, domain="POINT"
    )
    much = t.node("GeometryNodeInputNamedAttribute", {0: "coat"}, data_type="FLOAT").outputs[0]
    gone = m("LESS_THAN", much, 0.03)
    body = t.node(
        "GeometryNodeDeleteGeometry", {"Geometry": kept.outputs[0], "Selection": gone}, domain="POINT"
    ).outputs[0]
    high = m("MULTIPLY", m("SQRT", much), m("MULTIPLY", i["厚"], m("MULTIPLY_ADD", small, 1.2, 0.4)))
    high = m("ADD", high, m("MULTIPLY", i["毫米"], 0.15))
    out = vec("SCALE", t.node("GeometryNodeInputNormal").outputs[0], high)
    body = t.node("GeometryNodeSetPosition", {"Geometry": body, "Offset": out}).outputs[0]
    body = t.node("GeometryNodeSetShadeSmooth", {0: body}).outputs[0]
    body = t.node("GeometryNodeSetMaterial", {"Geometry": body, "Material": i["料"]}).outputs[0]
    t.node("NodeGroupOutput", {0: body})
    return tree


def _off(sock):
    """The frame from which a stocking is on its way off; never, if it stays on."""
    if (mod := sock.modifiers.get(peel.NAME)) is None:
        return np.inf
    item = next(k for k in mod.node_group.interface.items_tree if k.name == "从" and k.in_out == "INPUT")
    return float(getattr(mod.properties.inputs, item.identifier).value)


def _put(mesh, name, value, kind="FLOAT"):
    if old := mesh.attributes.get(name):
        mesh.attributes.remove(old)
    key = "vector" if kind == "FLOAT_VECTOR" else "value"
    mesh.attributes.new(name, kind, "POINT").data.foreach_set(key, np.asarray(value, np.float32).ravel())


def _points(mesh):
    out = np.empty(3 * len(mesh.vertices))
    mesh.vertices.foreach_get("co", out)
    return out.reshape(-1, 3)


def cuts(obj):
    """The frames from which something it wears is on its way off."""
    socks = [o for o in bpy.data.objects if o.get(stocking.MARK) == obj.name]
    return sorted({off for off in map(_off, socks) if np.isfinite(off)})


def put_on(ctx, obj, touched, parts, kind, stick, high, key, mm):
    """Coats obj, or what it wore, where it has been in the stuff. Gives the new objects.

    touched: the frame each corner first got in, nan for never, and how deep; high: how deep the pool is.
    parts: for each of the cuts, the same two of the time before it and of the time from it on.
    stick: how much of it stays. The modifiers of obj must not change its net.
    """

    def coat(when, deep):
        some = np.where(np.isnan(when), 0.0, np.clip(stick * deep / high, 0, 1.2))
        return some, np.nan_to_num(when, nan=1e9)

    (much, since), made = coat(*touched), []
    ends = np.empty(2 * len(obj.data.edges), np.int32)
    obj.data.edges.foreach_get("vertices", ends)
    a, b = ends.reshape(-1, 2).T
    # Where two lie over each other the leg is bare only once the last of them is off.
    for sock in sorted((o for o in bpy.data.objects if o.get(stocking.MARK) == obj.name), key=_off):
        never = np.full(len(much), np.nan), np.zeros(len(much))
        worn, bare = parts.get(_off(sock), (touched, never))
        (on, first), (skin, later) = coat(*worn), coat(*bare)
        tie = np.stack([peel._layer(sock.data, f"v{k}", np.int32) for k in range(3)], axis=1)
        value = on[tie].mean(axis=1)
        under = np.zeros(len(much), bool)
        under[tie.ravel()] = True
        for _ in range(4):  # the net of the stocking may be coarser than the leg's
            under[a] |= under[b]
            under[b] |= under[a]
        much, since = np.where(under, skin, much), np.where(under, later, since)
        if value.max() > 0:
            made.append(_shell(ctx, sock, value, first[tie].min(axis=1), kind, key, mm))
    if much.max() > 0:
        made.append(_shell(ctx, obj, much, since, kind, key, mm))
    return made


def _shell(ctx, on, much, since, kind, key, mm):
    key = f"coat_{key}_"
    _put(on.data, key + "much", much)
    _put(on.data, key + "from", since)
    _put(on.data, key + "home", _points(on.data), "FLOAT_VECTOR")
    made = bpy.data.objects.new(f"沾上的{kind}", bpy.data.meshes.new(f"沾上的{kind}"))
    ctx.scene.collection.objects.link(made)
    mat = goo.material(ctx, kind)
    made.data.materials.append(mat)
    mod = made.modifiers.new("沾上的料", "NODES")
    mod.node_group = tree = group()
    given = {"谁身上": on, "料": mat, "厚": 1.1 * mm, "毫米": mm}
    given |= {name: key + name for name in ("much", "from", "home")}
    for item in tree.interface.items_tree:
        if item.in_out == "INPUT" and item.name in given:
            getattr(mod.properties.inputs, item.identifier).value = given[item.name]
    return made
