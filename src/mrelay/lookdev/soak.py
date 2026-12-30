"""Cloth drinks what is poured on it: round the stuff it is dark and wet, and at the border a tide line dries.

How wet each point is gets written on the cloth itself (it is measured where the stuff lies), so the stain
moves with the folds. The material only darkens what paint it already has, whatever made that material.
"""

import bpy
import numpy as np
from mathutils.kdtree import KDTree

from . import behind, toon_nodes

GROUP, VERSION, MARK, WET = "MRelay 浸湿", 1, "mrelay_soaked", "mrelay_soak"


def group():
    tree, new = toon_nodes._group(GROUP, "ShaderNodeTree", VERSION)
    if not new:
        return tree
    socket = toon_nodes._socket
    socket(tree, "底色", "NodeSocketColor", default=(0.5, 0.5, 0.5, 1))
    socket(tree, "多湿", "NodeSocketFloat", default=1.0, low=0.0, high=1.0)
    socket(tree, "毫米", "NodeSocketFloat", default=0.001, low=0.0, high=1000.0)
    socket(tree, "底色", "NodeSocketColor", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i, m = t.node("NodeGroupInput").outputs, t.math
    near = t.node("ShaderNodeAttribute", attribute_name=WET).outputs["Factor"]
    at = t.vec("SCALE", t.node("ShaderNodeTexCoord").outputs["Object"], m("DIVIDE", 1.0, i["毫米"]))
    # It creeps along the threads: the border is ragged, coarse and fine.
    rag = t.node("ShaderNodeTexNoise", {"Vector": at, "Scale": 0.09, "Detail": 6.0}).outputs["Factor"]
    near = m("MULTIPLY_ADD", m("SUBTRACT", rag, 0.5), m("MULTIPLY", t.step(near, 0.0, 0.2), 0.9), near)
    # Soaked through close by, only damp farther out; it dried to a tide line, here and there.
    wet = m("MULTIPLY_ADD", t.step(near, 0.32, 0.4), 0.6, m("MULTIPLY", t.step(near, 0.36, 0.85), 0.4))
    wet = m("MULTIPLY", wet, i["多湿"])
    patchy = t.node("ShaderNodeTexNoise", {"Vector": at, "Scale": 0.035, "Detail": 2.0}).outputs["Factor"]
    tide = m("MULTIPLY", t.step(near, 0.29, 0.35), t.step(near, 0.42, 0.36))
    tide = m("MULTIPLY", tide, t.step(patchy, 0.42, 0.65))
    # Water in the gaps lets light in deeper: darker, the colour fuller. The tide line keeps what it carried.
    old = i["底色"]
    dark = t.vec("MULTIPLY", old, t.vec("ADD", t.vec("SCALE", old, 0.35), (0.42, 0.42, 0.42)))
    out = t.mix(wet, old, dark)
    out = t.mix(m("MULTIPLY", m("MULTIPLY", tide, i["多湿"]), 0.1), out, (0.75, 0.7, 0.58, 1))
    t.node("NodeGroupOutput", {0: out})
    return tree


def dry(obj):
    """Takes the stain off; a material others still have soaked keeps its own."""
    if (old := obj.data.attributes.get(WET)) is None:
        return
    obj.data.attributes.remove(old)
    for mat in {s.material for s in obj.material_slots if s.material}:
        worn = any(o.type == "MESH" and o.data.attributes.get(WET) for o in bpy.data.objects if _has(o, mat))
        if mat.get(MARK) and not worn:
            behind.unpaint(mat, MARK)
            del mat[MARK]


def _has(obj, mat):
    return any(s.material == mat for s in obj.material_slots)


def _world(mesh, matrix):
    points = np.empty(3 * len(mesh.vertices))
    mesh.vertices.foreach_get("co", points)
    turn = np.array(matrix)
    return points.reshape(-1, 3) @ turn[:3, :3].T + turn[:3, 3]


def _tree(points):
    tree = KDTree(len(points))
    for k, point in enumerate(points):
        tree.insert(point, k)
    tree.balance()
    return tree


def soak(ctx, obj, stuffs, reach, heavy, mm):
    """Wets the cloth round the stuff on it: the whole reach where it stands heavy (mm), a third elsewhere."""
    dry(obj)
    deps = ctx.evaluated_depsgraph_get()
    points = []
    for stuff in stuffs:
        seen = stuff.evaluated_get(deps)
        points.append(_world(seen.to_mesh(), stuff.matrix_world))
        seen.to_mesh_clear()
    points = np.concatenate(points)
    if not len(points):
        return
    # The melted stuff is far finer than a stain: one point for every bit of a mm will do.
    points = points[np.unique((points / (0.7 * mm)).round().astype(np.int64), axis=0, return_index=True)[1]]
    # The cloth as it hangs now, not as it was drawn; of that only what lies near.
    now = obj.evaluated_get(deps).data
    cloth = _world(now if len(now.vertices) == len(obj.data.vertices) else obj.data, obj.matrix_world)
    room = 2 * reach * mm
    near = np.flatnonzero(((cloth > points.min(0) - room) & (cloth < points.max(0) + room)).all(axis=1))
    wet = np.zeros(len(cloth))
    if len(near):
        flat = _tree(cloth[near])
        high = [p for p in points if flat.find(p)[2] > heavy * mm]
        for some, goes in ((points, reach / 3), (high, reach)):
            if not len(some):
                continue
            tree = _tree(some)
            for k in near:
                lies, _, off = tree.find(cloth[k])
                # It sinks: it gets twice as far down as up.
                below = max(lies.z - cloth[k][2], 0.0)
                wet[k] = max(wet[k], 1 - max(off * off - 0.75 * below * below, 0.0) ** 0.5 / (goes * mm))
    layer = obj.data.attributes.new(WET, "FLOAT", "POINT")
    layer.data.foreach_set("value", wet)
    for mat in {s.material for s in obj.material_slots if s.material and s.material.node_tree}:
        if not mat.get(MARK) and (sockets := behind.colors(mat.node_tree)):
            behind.paint(mat, MARK, group(), "浸湿", {"毫米": mm}, sockets)
            mat[MARK] = True
