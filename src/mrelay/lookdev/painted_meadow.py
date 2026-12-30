# SPDX-License-Identifier: GPL-3.0-only
"""Grass and flowers laid over a ground like brush marks.

Three things make a field read as painted and not as a heap of blades: every blade is lit with the normal of
the ground it grows from, takes its colour from the wash of the ground at its root, and keeps about the same
size in the picture however far away it stands. Flowers come in patches of one kind. The nodes are our own.
"""

from __future__ import annotations

import math
import random
from itertools import pairwise

import bmesh
import bpy
from mathutils import Matrix, Vector

from . import painted, toon, toon_nodes

NAME = "MRelay 草花"
# colour, second colour, how much ground its patches take (0 to 1), size, height
FLOWERS = {
    "粉": ("#F29AC8", "#E0589F", 0.43, 1.0, 0.22),
    "淡紫": ("#DDB0E6", "#C38FD6", 0.44, 0.95, 0.18),
    "黄": ("#FFE04A", "#F9BC22", 0.42, 1.0, 0.20),
    "白": ("#FFFBEA", "#F6E9C0", 0.36, 0.9, 0.18),
    "红": ("#E2334A", "#B31A3C", 0.33, 1.0, 0.25),
    "蓝": ("#4F62D0", "#8FB4F0", 0.35, 0.9, 0.17),
}


def _mesh(name, shape, mat):
    mesh = bpy.data.meshes.new(name)
    shape.to_mesh(mesh)
    shape.free()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj[NAME] = True
    return obj


def _tuft(name, mat, dice, blades=9):
    """A handful of bent blades, one metre high before scaling; `tip` runs from root to end."""
    shape = bmesh.new()
    tip = shape.verts.layers.float.new("tip")
    for _ in range(blades):
        turn = Matrix.Rotation(dice.uniform(0, math.tau), 3, "Z")
        root = Vector((dice.uniform(-0.5, 0.5), dice.uniform(-0.5, 0.5), 0))
        high, lean, half = dice.uniform(0.55, 1.0), dice.uniform(0.1, 0.55), dice.uniform(0.03, 0.05)
        rows = []
        for k in range(4):
            s = k / 3
            wide = half * (1 - s) ** 0.7 if k < 3 else 0.0
            row = []
            for side in (-1, 1) if k < 3 else (0,):
                vert = shape.verts.new(root + turn @ Vector((side * wide, lean * s * s, high * s)))
                vert[tip] = s
                row.append(vert)
            rows.append(row)
        for a, b in pairwise(rows):
            shape.faces.new((a[0], a[1], b[1], b[0]) if len(b) == 2 else (a[0], a[1], b[0]))
    return _mesh(name, shape, mat)


def _flower(name, mat, dice):
    """A few open flowers on stems, as many petals as a brush would dab; `tip` runs from stem to petal end."""
    shape = bmesh.new()
    tip = shape.verts.layers.float.new("tip")

    def face(points, values):
        verts = [shape.verts.new(p) for p in points]
        for vert, value in zip(verts, values, strict=True):
            vert[tip] = value
        shape.faces.new(verts)

    for _ in range(3):
        root = Vector((dice.uniform(-0.3, 0.3), dice.uniform(-0.3, 0.3), 0))
        top = root * 1.3 + Vector((0, 0, dice.uniform(0.6, 1.0)))
        side = Vector((0.015, 0, 0))
        face((root - side, root + side, top + side, top - side), (0.0,) * 4)
        look = Vector((dice.uniform(-0.8, 0.8), dice.uniform(-0.8, 0.8), 1.0)).to_track_quat("Z", "Y")
        size, count, turn = dice.uniform(0.13, 0.2), dice.choice((4, 5, 5)), dice.uniform(0, math.tau)
        for k in range(count):
            a, half = turn + math.tau * k / count, 0.85 * math.pi / count
            cup = dice.uniform(0.0, 0.5)
            ring = ((0.0, 0.0, 0.3), (a - half, 0.7, 0.8), (a - half * 0.5, 1.05, 1.0), (a, 0.95, 0.95))
            ring += ((a + half * 0.5, 1.05, 1.0), (a + half, 0.7, 0.8))
            points = [
                top + look @ (Vector((math.cos(b) * r, math.sin(b) * r, cup * r * r)) * size)
                for b, r, _ in ring
            ]
            face(points, [value for *_, value in ring])
    return _mesh(name, shape, mat)


def _blade_material(scene, v):
    mat = bpy.data.materials.new(NAME + " 草叶")
    tree = mat.node_tree
    tree.nodes.clear()
    t = painted._Paint(tree)
    root = painted._attribute(t, "root", "INSTANCER", "Vector")
    ground = t.node("ShaderNodeGroup", {0: root}, node_tree=bpy.data.node_groups[painted.FIELD]).outputs[0]
    tip, each = painted._attribute(t, "tip"), painted._attribute(t, "each", "INSTANCER")
    leaf = painted._attribute(
        t, "hue", "INSTANCER", "Color"
    )  # black on grass, a green on what is under flowers
    herb = t.math("GREATER_THAN", painted._attribute(t, "hue", "INSTANCER"), 0.001)
    # Dark at the root: seen between the blades it draws every one of them. Far off that would only flicker.
    deep = t.math("MULTIPLY_ADD", t.step(tip, 0.05, 0.6), 0.62, 0.5)
    deep = t.math("ADD", deep, t.math("MULTIPLY_ADD", each, 0.3, -0.15))
    color = t.gain(t.mix(herb, ground, leaf), t.mix_value(painted.distance(t, v["near"]), deep, 1.0))
    normal = painted._attribute(t, "up", "INSTANCER", "Vector") if v["follow"] else None
    painted.finish(t, color, v["shade"], painted.light(t, scene, normal, (0.02, 0.5)))
    mat.use_backface_culling = False
    return mat


def _petal_material(scene, v):
    mat = bpy.data.materials.new(NAME + " 花")
    tree = mat.node_tree
    tree.nodes.clear()
    t = painted._Paint(tree)
    tip, each = painted._attribute(t, "tip"), painted._attribute(t, "each", "INSTANCER")
    hue = painted._attribute(t, "hue", "INSTANCER", "Color")
    petal = t.gain(
        hue, t.math("ADD", t.math("MULTIPLY_ADD", tip, 0.55, 0.52), t.math("MULTIPLY", each, 0.12))
    )
    root = painted._attribute(t, "root", "INSTANCER", "Vector")
    ground = t.node("ShaderNodeGroup", {0: root}, node_tree=bpy.data.node_groups[painted.FIELD]).outputs[0]
    color = t.mix(t.step(tip, 0.1, 0.2), t.gain(ground, 0.7), petal)
    normal = painted._attribute(t, "up", "INSTANCER", "Vector") if v["follow"] else None
    painted.finish(t, color, toon.linear("#9A93B0"), painted.light(t, scene, normal, (0.02, 0.5)))
    mat.use_backface_culling = False
    return mat


class _Field(painted._Paint):
    """Points on the ground, few and large far away, and what stands on them."""

    def __init__(self, tree, mesh, v):
        super().__init__(tree)
        self.mesh, self.v, self.parts = mesh, v, []
        # In the world, as the material of the ground reckons: the ground may be moved, turned or scaled.
        own = self.node("GeometryNodeObjectInfo", {0: self.node("GeometryNodeSelfObject").outputs[0]})
        world = own.outputs["Transform"]
        here = self.node("GeometryNodeInputPosition").outputs[0]
        self.place = self.node("FunctionNodeTransformPoint", {0: here, 1: world}).outputs[0]
        self.upright = self.node(
            "FunctionNodeTransposeMatrix", {0: self.node("FunctionNodeInvertMatrix", {0: world}).outputs[0]}
        ).outputs[0]
        cam = self.node("GeometryNodeInputActiveCamera").outputs[0]
        info = self.node("GeometryNodeObjectInfo", {0: cam}, transform_space="ORIGINAL").outputs
        gaze = self.vec("SUBTRACT", self.place, info["Location"])
        self.far = self.vec("LENGTH", gaze)
        ahead = self.node("FunctionNodeRotateVector", {0: (0.0, 0.0, -1.0), 1: info["Rotation"]}).outputs[0]
        seen = self.vec("DOT_PRODUCT", self.vec("NORMALIZE", gaze), ahead)
        self.seen = self.math("GREATER_THAN", seen, v["cone"])
        # Past `near` the marks grow with the distance and thin out by its square: the same grain all over.
        self.grow = self.math("MAXIMUM", self.math("DIVIDE", self.far, v["near"]), 1.0)
        path = self.node("GeometryNodeInputNamedAttribute", {0: painted.PATH}, data_type="FLOAT").outputs[0]
        edge = self.math("SUBTRACT", self.noise(self.place, 0.5, 3.0, 12.0), 0.5)
        self.free = self.math("LESS_THAN", self.math("ADD", path, edge), 0.46)

    def rand(self, low, high, seed):
        return self.node(
            "FunctionNodeRandomValue", {"Min": low, "Max": high, "Seed": seed}, data_type="FLOAT"
        ).outputs["Value"]

    def store(self, points, name, value, kind):
        return self.node(
            "GeometryNodeStoreNamedAttribute",
            {"Geometry": points, "Name": name, "Value": value},
            data_type=kind,
        ).outputs[0]

    def nearby(self, much=1.0):
        """1 near the camera, 0 where flowers are painted on the ground instead."""
        start = self.v["near"]
        return self.less(self.math("MULTIPLY", self.step(self.far, start, start * 1.9), much))

    def sow(self, density, where, things, size, flat, seed, hue=None):
        """things: helper objects, picked at random; size: metres near the camera; flat: height to width."""
        thin = self.math("DIVIDE", density, self.math("POWER", self.grow, 1.7))
        spread = self.node(
            "GeometryNodeDistributePointsOnFaces",
            {"Mesh": self.mesh, "Density": self.by(thin, where, self.seen, self.free), "Seed": seed},
        ).outputs
        up = self.node("FunctionNodeTransformDirection", {0: spread["Normal"], 1: self.upright}).outputs[0]
        points = self.store(spread["Points"], "up", self.vec("NORMALIZE", up), "FLOAT_VECTOR")
        points = self.store(points, "root", self.place, "FLOAT_VECTOR")
        points = self.store(points, "each", self.rand(0.0, 1.0, seed + 1), "FLOAT")
        if hue is not None:
            points = self.store(points, "hue", hue, "FLOAT_COLOR")
        spin = self.node("ShaderNodeCombineXYZ", {0: 0.0, 1: 0.0, 2: self.rand(0.0, math.tau, seed + 2)})
        spin = self.node("FunctionNodeEulerToRotation", {0: spin.outputs[0]}).outputs[0]
        scale = self.by(size, self.math("POWER", self.grow, 0.85), self.rand(0.7, 1.25, seed + 3))
        scale = self.vec("SCALE", (1.0 / flat, 1.0 / flat, 1.0), scale)
        for k, thing in enumerate(things):
            shape = self.node("GeometryNodeObjectInfo", {0: thing, 1: True}).outputs["Geometry"]
            pick = self.rand(0.0, float(len(things)), seed + 4)
            mine = self.node(
                "ShaderNodeMath", {0: self.math("FLOOR", pick), 1: float(k), 2: 0.5}, operation="COMPARE"
            )
            self.parts.append(
                self.node(
                    "GeometryNodeInstanceOnPoints",
                    {
                        "Points": points,
                        "Selection": mine.outputs[0],
                        "Instance": shape,
                        "Rotation": spin,
                        "Scale": scale,
                    },
                ).outputs[0]
            )


def _mine(obj):
    return [m for m in obj.modifiers if m.type == "NODES" and m.node_group and m.node_group.get(NAME)]


def _parts(group):
    """The tufts and flowers this meadow plants. Every meadow has its own."""
    planted = (n.inputs[0].default_value for n in group.nodes if n.bl_idname == "GeometryNodeObjectInfo")
    return {part for part in planted if part and part.get(NAME)}


def _clear(part):
    mesh = part.data
    mats = {m for m in mesh.materials if m}
    bpy.data.objects.remove(part)
    if not mesh.users:
        bpy.data.meshes.remove(mesh)
    for mat in mats:
        if not mat.users:
            bpy.data.materials.remove(mat)


def remove(obj):
    mods = _mine(obj)
    for mod in mods:
        group = mod.node_group
        obj.modifiers.remove(mod)
        if group.users:  # a copy of the ground still grows it
            continue
        parts = _parts(group)
        bpy.data.node_groups.remove(group)
        for part in parts:
            _clear(part)
    return bool(mods)


def grow(scene, obj, v):
    """v: grass and flowers (1 is usual), height, near, seed, shade, follow, cone."""
    remove(obj)
    dice = random.Random(v["seed"])
    tree = bpy.data.node_groups.new(NAME, "GeometryNodeTree")
    tree[NAME] = True
    toon_nodes._socket(tree, "Geometry", "NodeSocketGeometry", "INPUT")
    toon_nodes._socket(tree, "Geometry", "NodeSocketGeometry", "OUTPUT")
    mesh = tree.nodes.new("NodeGroupInput").outputs[0]
    t = _Field(tree, mesh, v)
    seed = v["seed"] * 100
    told = obj.data.attributes.get(painted.BLOOM) is not None  # someone has said where the flowers stand
    near = t.nearby() if told else 1.0
    if v["grass"] > 0:
        blade = _blade_material(scene, v)
        tufts = [_tuft(f"{NAME} 草 {k}", blade, dice) for k in range(3)]
        t.sow(170.0 * v["grass"], near, tufts, 0.17 * v["height"], 0.75, seed)
        # Taller clumps break the evenness, and stand up against water and path.
        clumps = t.step(t.noise(t.place, 1.3, 2.0, 31.0), 0.56, 0.66)
        t.sow(40.0 * v["grass"], t.math("MULTIPLY", clumps, near), tufts, 0.27 * v["height"], 1.1, seed + 10)
    if v["flowers"] > 0:
        petal = _petal_material(scene, v)
        heads = [_flower(f"{NAME} 花 {k}", petal, dice) for k in range(3)]
        if told:
            points = t.node("GeometryNodeSampleNearest", {0: mesh}, domain="POINT").outputs[0]
            said = t.node(
                "GeometryNodeInputNamedAttribute", {0: painted.BLOOM}, data_type="FLOAT_COLOR"
            ).outputs[0]
            # Of the nearest corner, not a blend: between a red and a yellow flower there is no orange one.
            bloom = t.node(
                "GeometryNodeSampleIndex",
                {0: mesh, 1: said, 2: points},
                data_type="FLOAT_COLOR",
                domain="POINT",
            ).outputs[0]
            thick = t.node("FunctionNodeSeparateColor", {0: bloom}).outputs[3]
            tint = t.vec("SCALE", bloom, t.rand(0.8, 1.08, seed + 90))
            thick = t.math("MULTIPLY", thick, near)
            t.sow(330.0 * v["flowers"], thick, heads, 0.2 * v["height"], 0.75, seed + 20, tint)
            leaves = [_tuft(f"{NAME} 叶 {k}", _blade_material(scene, v), dice) for k in range(2)]
            green = t.mix(t.rand(0.0, 1.0, seed + 95), toon.linear("#1F6A24"), toon.linear("#3F8A22"))
            t.sow(150.0 * v["flowers"], thick, leaves, 0.17 * v["height"], 0.8, seed + 60, green)
            kinds = ()
        else:
            kinds = FLOWERS.values()
        bent = t.bent(t.place, 2.0, 0.8)
        full = t.step(t.noise(t.place, 5.0, 2.0, 71.0, (1.8, 1.0, 1.0)), 0.4, 0.56)  # some of it stays green
        for k, (one, two, cover, size, high) in enumerate(kinds):
            patch = t.noise(bent, 2.4, 3.0, 50.0 + k, (2.2, 1.0, 1.0))
            edge = 1.0 - cover
            dense = t.step(patch, edge - 0.02, edge + 0.09)
            loose = t.math("MULTIPLY", t.step(patch, edge - 0.14, edge), 0.03)
            hue = t.mix(t.rand(0.0, 1.0, seed + 90 + k), toon.linear(one), toon.linear(two))
            where = t.math("MULTIPLY", t.math("MAXIMUM", dense, loose), full)
            t.sow(
                260.0 * v["flowers"],
                where,
                heads,
                high * v["height"],
                high / (0.26 * size),
                seed + 20 + 7 * k,
                hue,
            )
    join = tree.nodes.new("GeometryNodeJoinGeometry")
    for part in (*t.parts, mesh):
        tree.links.new(part, join.inputs[0])
    t.node("NodeGroupOutput", {0: join.outputs[0]})
    mod = obj.modifiers.new(NAME, "NODES")
    mod.node_group = tree
