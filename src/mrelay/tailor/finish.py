# SPDX-License-Identifier: GPL-3.0-only
"""What comes after the solve: joined seams, thickness, stitches, buttons, prints. None of it is solved.

    {"kind": "button" | "flat button" | "gem" | "knot" | "bow" | "star", "on": "Piece", "at": [x, y],
     "size": 0.012, "turn": 0, "lift": 0, "color": [r, g, b], "metal": 0..1, "color 2": [...]}
    {"kind": "stitch", "on": "Piece.edge", "offset": 0.004, "thread": 0.0005, "gap": 0.0002, "length": 0.003}
    {"kind": "print", "on": "Piece", "at": [x, y], "size", "shapes": [{"color", "edges": outline}, ...]}
    {"kind": "hem", "on": "Piece.edge", "width": 0.01, "layers": 2}

`at` is a place on the flat piece, in its own metres. "toward": [x, y, z] picks the x that looks that
way instead, on a sleeve for instance. "*" does the left and the right one. The work is done by
the Tailor of ZOZO's Contact Solver; the shapes of the trimmings are in shapes.py.
"""

from __future__ import annotations

import json
import math

import bpy
import numpy as np

from . import cut as cutting
from . import dress, seal, shapes
from .pattern import outline

MARK, SEAL = "mrelay_trim", "mrelay_seal"
_COMMON = {"kind", "on", "color", "metal", "color 2"}
_FIELDS = {
    "stitch": {"offset", "thread", "gap", "length"},
    "print": {"toward", "at", "size", "turn", "shapes"},
    "hem": {"width", "layers"},
}
_SOLID = {"toward", "at", "size", "turn", "lift", "tall", "deep", "tails", "points", "slim"}


def _material(name, color, metal=0.0, rough=None):
    material = bpy.data.materials.new(name)
    material.diffuse_color = (*color, 1)
    material.metallic, material.roughness = metal, 0.3 if metal else 0.5
    material.use_nodes = True
    shader = material.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Metallic"].default_value = metal
    shader.inputs["Roughness"].default_value = material.roughness if rough is None else rough
    material[MARK] = True
    return material


def _woven(material, thread, twill, depth=0.25):
    """Threads as a bump, at their real size: the "Pattern" map is the flat piece in metres, so the grain also
    turns with the cut, and a gathered frill does not stretch it."""
    tree = material.node_tree
    for node in [n for n in tree.nodes if n.get(MARK)]:
        tree.nodes.remove(node)

    def node(kind, *values, **settings):
        made = tree.nodes.new(kind)
        made[MARK] = True
        for key, value in settings.items():
            setattr(made, key, value)
        for k, value in enumerate(values):
            if isinstance(value, bpy.types.NodeSocket):
                tree.links.new(value, made.inputs[k])
            elif value is not None:
                made.inputs[k].default_value = value
        return made

    def sums(way, *values):
        return node("ShaderNodeMath", *values, operation=way).outputs[0]

    place = node("ShaderNodeAttribute", attribute_name="Pattern").outputs["Vector"]
    split = node("ShaderNodeSeparateXYZ", place).outputs
    x, y = (sums("MULTIPLY", split[k], math.pi / thread) for k in (0, 1))
    warp, weft = sums("COSINE", x), sums("COSINE", y)
    # +1 where the warp lies on top, -1 where the weft does; in a twill the step goes on by one every row
    over = sums("SINE", sums("MULTIPLY", sums("ADD", x, y), 0.5)) if twill else sums("MULTIPLY", warp, weft)
    over = sums("MULTIPLY", over, 0.6)
    high = sums(
        "MAXIMUM", sums("ADD", sums("ABSOLUTE", warp), over), sums("SUBTRACT", sums("ABSOLUTE", weft), over)
    )
    bump = node("ShaderNodeBump")
    bump.inputs["Distance"].default_value = thread * depth
    tree.links.new(high, bump.inputs["Height"])
    shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    tree.links.new(bump.outputs[0], shader.inputs["Normal"])
    shader.inputs["Sheen Weight"].default_value = 0.25  # the fuzz of spun thread at a glancing angle
    shader.inputs["Sheen Roughness"].default_value = 0.4


def _object(name, points, faces, slots, materials):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.asarray(points).tolist(), [], faces)
    for m in materials:
        mesh.materials.append(m)
    mesh.polygons.foreach_set("material_index", slots)
    mesh.shade_smooth()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _points(obj):
    shown = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = shown.to_mesh()
    points = dress.points_of(mesh, obj.matrix_world)
    faces = [tuple(f.vertices) for f in mesh.polygons]
    normals = np.array([v.normal for v in mesh.vertices])
    shown.to_mesh_clear()
    return points, faces, normals


def _inside(piece):
    """Whether the add-on takes the right side of this piece for its inside. It guesses from the shape of the
    garment; our pieces always face out, so a probe is laid on and looked at."""
    solver, host = dress.api(), bpy.data.objects[piece]
    points, faces, slots = shapes.button(0.004)
    probe = _object("Trim probe", points, faces, slots, [])
    probe[MARK] = True
    solver.fasten(probe.name, piece, len(host.data.vertices) - 1, inside=False)
    bpy.context.view_layer.update()
    laid = _points(probe)[0]
    shown, _, normals = _points(host)
    off = (laid.mean(0) - shown[-1]) @ normals[-1]
    data = probe.data
    bpy.data.objects.remove(probe)
    bpy.data.meshes.remove(data)
    return bool(off < 0)


def _toward(piece, height, way):
    """The place at this height of the flat piece that looks most in the direction `way` now."""
    host = bpy.data.objects[piece]
    uv = dress.flat_of(host)
    row = np.flatnonzero(np.abs(uv[:, 1] - height) < 0.008)
    if not len(row):
        raise ValueError(f"{piece} 在高 {height} 处没有布")
    x, looks = uv[row, 0], _points(host)[2][row] @ np.asarray(way, float)
    near = np.abs(x[:, None] - x) < 0.03  # one crease must not decide it
    return float(x[int(((near * looks).sum(1) / near.sum(1)).argmax())])


def _unsealed(objects):
    for obj in objects:
        if old := obj.modifiers.get(SEAL):
            obj.modifiers.remove(old)


def unsealed(names):
    _unsealed(bpy.data.objects[n] for n in names)


def drawn(pieces, points=None):
    """How far every point goes, in the world, to close what the solve left a few millimetres open. From where
    the pieces are now, or from `points`."""
    objects = {n: bpy.data.objects[n] for n in pieces}
    points = points or {n: _points(o)[0] for n, o in objects.items()}
    uv = {n: dress.flat_of(o) for n, o in objects.items()}
    points = {n: p for n, p in points.items() if len(p) == len(uv[n])}
    seams = [
        s[:4] for s in json.loads(bpy.context.scene.get(dress.SEAMS, "[]")) if {s[0], s[2]} <= set(points)
    ]
    skin = bpy.context.scene.get(dress.BODY) or bpy.data.objects.get(dress.FIGURE)
    out = seal.closed(points, uv, seams)
    for name, moved in out.items():
        if skin is not None and np.abs(moved).max() >= 1e-5:  # not into the arm
            there, faces = points[name] + moved, dress.triangles(objects[name].data)
            out[name] = dress.outside(there, faces, skin, off=0.0012, rounds=6) - points[name]
    return out


def _seal(pieces):
    """A modifier on every piece that closes what the solve left a few millimetres open. See seal.py."""
    unsealed(pieces)
    group = bpy.data.node_groups.get(SEAL)
    if group is None:
        group = bpy.data.node_groups.new(SEAL, "GeometryNodeTree")
        for way in ("INPUT", "OUTPUT"):
            group.interface.new_socket("Geometry", in_out=way, socket_type="NodeSocketGeometry")
        start, end = group.nodes.new("NodeGroupInput"), group.nodes.new("NodeGroupOutput")
        move, by = (
            group.nodes.new("GeometryNodeSetPosition"),
            group.nodes.new("GeometryNodeInputNamedAttribute"),
        )
        by.data_type, by.inputs["Name"].default_value = "FLOAT_VECTOR", SEAL
        group.links.new(start.outputs[0], move.inputs["Geometry"])
        group.links.new(by.outputs["Attribute"], move.inputs["Offset"])
        group.links.new(move.outputs[0], end.inputs[0])
    for name, moved in drawn(pieces).items():
        obj = bpy.data.objects[name]
        if np.abs(moved).max() < 1e-5:
            continue
        own = np.linalg.solve(np.array(obj.matrix_world.to_3x3()), moved.T).T
        layer = obj.data.attributes.get(SEAL) or obj.data.attributes.new(SEAL, "FLOAT_VECTOR", "POINT")
        layer.data.foreach_set("vector", own.astype("f4").ravel())
        obj.modifiers.new(SEAL, "NODES").node_group = group


def clear():
    """Take off what an earlier call put on, so that a changed list can be tried again."""
    for obj in [o for o in bpy.data.objects if o.get(MARK)]:
        data = obj.data
        bpy.data.objects.remove(obj)
        if data and not data.users:
            (bpy.data.meshes if isinstance(data, bpy.types.Mesh) else bpy.data.curves).remove(data)
    for material in [m for m in bpy.data.materials if m.get(MARK) and not m.users]:
        bpy.data.materials.remove(material)


def _put(pattern, trim, side, number, turned):
    solver = dress.api()
    trim = dict(trim)
    kind, on = trim.get("kind"), str(trim.get("on", "")).replace("*", side or "*")
    known = _COMMON | _FIELDS.get(kind, _SOLID)
    if kind not in _FIELDS and kind not in shapes.MADE:
        raise ValueError(f"没有 {kind} 这种配件，可用 {sorted([*_FIELDS, *shapes.MADE])}")
    if set(trim) - known:
        raise ValueError(f"{kind} 不认识的字段：{sorted(set(trim) - known)}；可用 {sorted(known)}")
    name = f"Trim {number} {kind}{' ' + side if side else ''}"
    color, metal = trim.get("color", [0.8, 0.8, 0.8]), float(trim.get("metal", 0))
    if kind in ("stitch", "hem"):
        piece, edge, a, b = pattern.ref(on)
        run = dress.edge_run(piece, edge, a, b)
        if kind == "hem":
            solver.turn_edge(piece, run, width=trim.get("width", 0.01), layers=trim.get("layers", 2.0))
            return 0
        given = {"inside": turned(piece)}
        given |= {k: trim[k] for k in ("offset", "thread", "gap", "length") if k in trim}
        given["material"] = _material(name, color).name
        got = solver.topstitch(piece, run, name=name, **given)
        for _ in range(3):  # the line is set in from the edge, and at a sharp corner runs out over the next
            if not got.get("off_cloth") or len(run) < 6:
                break
            bpy.data.objects.remove(bpy.data.objects[got.get("object", name)])
            run = run[1:-1]
            got = solver.topstitch(piece, run, name=name, **given)
        made = bpy.data.objects[got.get("object", name)]
        made[MARK] = True
        return int(got.get("off_cloth", 0) or 0)
    if on not in pattern.outline:
        raise ValueError(f"{kind} 要放的板片 {on} 找不到")
    x, y = trim["at"]
    mirror = -1 if on in pattern.flipped else 1
    if "toward" in trim:
        x = mirror * _toward(on, y, np.multiply(trim["toward"], (mirror, 1, 1)))
    at = (mirror * x + bpy.data.objects[on]["mrelay_table"], y)
    size = float(trim.get("size", 0.012))
    turn = float(trim.get("turn", 0)) * mirror
    if kind == "print":
        points, faces, slots, materials, n = [], [], [], [], 0
        for layer, shape in enumerate(trim["shapes"]):
            uv, tri, _ = cutting.mesh(outline(shape["edges"]), [], float(shape.get("mesh", 0.12)))
            points.append(np.c_[uv * size, np.full(len(uv), 0.0012 + 0.0005 * layer)])
            faces += (tri + n).tolist()
            slots += [layer] * len(tri)
            materials.append(_material(f"{name} {layer}", shape.get("color", color), rough=0.9))
            n += len(uv)
        obj = _object(name, np.vstack(points), faces, slots, materials)
        got = solver.fasten(obj.name, on, at, bend=True, turn=turn, inside=turned(on))
    else:
        extra = {k: trim[k] for k in ("tall", "deep", "tails", "points", "slim") if k in trim}
        points, faces, slots = shapes.MADE[kind](size, **extra)
        materials = [_material(name, color, metal)]
        if max(slots):
            materials.append(_material(name + " 2", trim.get("color 2", [0.02, 0.02, 0.02]), rough=0.08))
        obj = _object(name, points, faces, slots, materials)
        got = solver.fasten(obj.name, on, at, turn=turn, lift=float(trim.get("lift", 0)), inside=turned(on))
    obj[MARK] = True
    return int(got.get("off_cloth", 0) or 0)


def finish(pattern, thickness=0.0015, smoothness=1):
    """Every trim of the pattern, on one finished view of all its pieces."""
    clear()
    pieces = [n for n in pattern.outline if n in bpy.data.objects]
    missing = sorted(set(pattern.outline) - set(pieces))
    if missing:
        raise ValueError(f"场景里没有这些板片：{', '.join(missing[:6])}；先打开解算好的文件")
    _unsealed(bpy.data.objects[n] for n in pieces)
    dress.api().add_finished_view(pieces, smoothness=smoothness, thickness=thickness, seam_lines=True)
    for name in pieces:
        cloth = pattern.cloths[pattern.info[name]["cloth"]]
        material = bpy.data.objects[name].data.materials[0]
        if cloth["thread"] and not material.get("mrelay_woven"):
            _woven(material, cloth["thread"] / 1000, cloth["twill"])
            material["mrelay_woven"] = True
    lost, sides = {}, {}

    def turned(piece):
        if piece not in sides:
            sides[piece] = _inside(piece)
        return sides[piece]

    for number, trim in enumerate(pattern.trims):
        for side in "LR" if "*" in str(trim.get("on", "")) else ("",):
            off = _put(pattern, trim, side, number, turned)
            if off:
                lost[f"{number} {trim['kind']} {side}".strip()] = off
    _seal(pieces)  # last: with it on, every trim would take the solver's add-on seconds to place
    return {"trims": len(pattern.trims), "off_cloth": lost}
