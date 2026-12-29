# SPDX-License-Identifier: GPL-3.0-only
"""Build a Blender scene from a folder tools/unity_unpack.py made, and dress it in MRelay's toon materials.

blender -b --python tools/unity_build.py -- FOLDER --save scene.blend --shot hall 10,0,6 -80,0,4

--look plain keeps ordinary Principled materials with the same pictures, lamps and baked light: the measure
the toon version is set beside. Also runs in a Python that has the bpy module. A shot goes to FOLDER/shots,
graded with the scene's own colour table when it has one.

--library writes the materials and things as assets instead, to drag into any other file: no lamps, no
baked light, pictures packed inside. Several scenes may share one library folder.

How the baked light, the lamps and the colour table are read follows the scene shaders of TalosShader
(nekochan1122); the code is our own.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import uuid
from itertools import product
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

FORMAT = ("mrelay-unity-scene", 1)
GLOW = "MRelay Scene Glow"
CUTOFF = "unity_cutoff"
BAKED = "MRelay Baked Light"
# Blender tells 64 answers to "which lamps light me" apart; past that things go dark at random.
SETS = 60
BEADS = 3  # a tube lamp is a string of points


# ---- nodes


class Nodes:
    """Short words for laying out a node tree."""

    def __init__(self, tree):
        self.tree = tree

    def new(self, kind, *given, out=0, **settings):
        node = self.tree.nodes.new(kind)
        for key, value in settings.items():
            setattr(node, key, value)
        for socket, value in zip(node.inputs, given, strict=False):
            self.feed(value, socket)
        return node.outputs[out]

    def feed(self, value, socket):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        elif value is not None:
            socket.default_value = value

    def math(self, operation, *given):
        return self.new("ShaderNodeMath", *given, operation=operation)

    def vector(self, operation, *given):
        out = 1 if operation in ("DOT_PRODUCT", "LENGTH") else 0
        return self.new("ShaderNodeVectorMath", *given, operation=operation, out=out)

    def scale(self, vector, factor):
        node = self.tree.nodes.new("ShaderNodeVectorMath")
        node.operation = "SCALE"
        self.feed(vector, node.inputs[0])
        self.feed(factor, node.inputs["Scale"])
        return node.outputs[0]

    def join(self, *given):
        return self.new("ShaderNodeCombineXYZ", *given)

    def split(self, vector):
        node = self.tree.nodes.new("ShaderNodeSeparateXYZ")
        self.feed(vector, node.inputs[0])
        return node.outputs

    def image(self, image, uv=None, **settings):
        node = self.tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        for key, value in settings.items():
            setattr(node, key, value)
        if uv is not None:
            self.tree.links.new(uv, node.inputs[0])
        return node


def _group(name, inputs, output):
    group = bpy.data.node_groups.new(name, "ShaderNodeTree")
    for label, kind, value in inputs:
        socket = group.interface.new_socket(label, in_out="INPUT", socket_type=kind)
        if value is not None:
            socket.default_value = value
    group.interface.new_socket(output, in_out="OUTPUT", socket_type="NodeSocketColor")
    return group, group.nodes.new("NodeGroupInput").outputs, group.nodes.new("NodeGroupOutput").inputs


def number_image(name, array):
    """A picture of plain numbers kept inside the .blend. Array (rows, columns, 3 or 4), bottom row first."""
    rows, columns, parts = array.shape
    pixels = np.ones((rows, columns, 4), np.float32)
    pixels[..., :parts] = array
    image = bpy.data.images.new(name, columns, rows, alpha=True, float_buffer=True)
    image.colorspace_settings.name = "Non-Color"
    image.pixels.foreach_set(pixels.ravel())
    image.pack()
    return image


def atlas(grid, across):
    """Slices of a grid (depth, height, width, 4) laid side by side, the first at the bottom left."""
    depth, height, width, parts = grid.shape
    down = -(-depth // across)
    out = np.zeros((down * height, across * width, parts), np.float32)
    for k in range(depth):
        row, column = divmod(k, across)
        out[row * height : (row + 1) * height, column * width : (column + 1) * width] = grid[k]
    return out


def baked_group(file):
    """Light stored in a grid over the scene, one colour and one lean per cell and channel.

    Without a file the group is black. The place is Unity's: x = -X, y = Z, z = -Y.
    """
    group, given, result = _group(BAKED, [("Normal", "NodeSocketVector", None)], "Light")
    if file is None:
        result[0].default_value = (0, 0, 0, 1)
        return group
    n = Nodes(group)
    data = np.load(file)
    grids, start, inverse = data["light"], data["start"], data["inverse"]
    depth, height, width = grids.shape[1:4]
    across = math.ceil(math.sqrt(depth * height / width))
    down = -(-depth // across)

    def unity(vector):
        x, y, z = n.split(vector)
        return n.join(n.math("MULTIPLY", x, -1.0), z, n.math("MULTIPLY", y, -1.0))

    normal = unity(given[0])
    place = unity(n.new("ShaderNodeNewGeometry"))
    place = n.vector("ADD", place, n.scale(normal, 0.25))  # off the wall, or cells inside it are read
    u, v, w = n.split(n.vector("MULTIPLY", n.vector("SUBTRACT", place, tuple(start)), tuple(inverse)))

    def within(value, size):  # half a cell from the edge: the picture's neighbour is another slice
        cells = n.math("MULTIPLY", value, float(size))
        return n.math("MINIMUM", n.math("MAXIMUM", cells, 0.5), size - 0.5)

    column, row = within(u, width), within(v, height)
    layer = n.math("SUBTRACT", within(w, depth), 0.5)
    # The even slice next to the point and the odd one. Each is swapped for another only where it counts for
    # nothing: a jump in the picture makes the graphics card read a blurred copy, seen as lines on the walls.
    half = n.math("MULTIPLY", layer, 0.5)
    even_slice = n.math("MULTIPLY", n.math("FLOOR", n.math("ADD", half, 0.5)), 2.0)
    odd_slice = n.math("MULTIPLY_ADD", n.math("FLOOR", half), 2.0, 1.0)
    share = n.math("ABSOLUTE", n.math("SUBTRACT", layer, even_slice))

    def spot(slice_):
        across_, down_ = n.math("MODULO", slice_, float(across)), n.math("DIVIDE", slice_, float(across))
        down_ = n.math("FLOOR", down_)
        x = n.math("DIVIDE", n.math("ADD", column, n.math("MULTIPLY", across_, width)), across * width)
        y = n.math("DIVIDE", n.math("ADD", row, n.math("MULTIPLY", down_, height)), down * height)
        return n.join(x, y, 0.0)

    ends = [spot(n.math("MINIMUM", s, depth - 1.0)) for s in (even_slice, odd_slice)]
    channels = []
    for name, grid in zip("RGB", grids, strict=True):
        # Alpha would be multiplied into the colour on the way to the shader: it gets a picture of its own.
        cells = atlas(np.nan_to_num(grid.astype(np.float32)), across)
        lean = number_image(f"baked {name} lean", cells[..., :3])
        even = number_image(f"baked {name} even", np.repeat(cells[..., 3:], 3, -1))
        values = []
        for uv in ends:
            leaning = n.vector("DOT_PRODUCT", n.image(lean, uv, extension="EXTEND").outputs[0], normal)
            values.append(n.math("ADD", leaning, n.image(even, uv, extension="EXTEND").outputs[0]))
        both = n.math("ADD", values[0], n.math("MULTIPLY", n.math("SUBTRACT", values[1], values[0]), share))
        channels.append(n.math("MULTIPLY", n.math("MAXIMUM", both, 0.0), float(data["gain"])))
    n.feed(n.join(*channels), result[0])
    return group


def glow_group(baked):
    """What a surface sends out by itself: its own light, and the baked light falling on its paint."""
    group, given, result = _group(
        GLOW,
        [
            ("Base", "NodeSocketColor", (1, 1, 1, 1)),
            ("Metal", "NodeSocketFloat", 0.0),
            ("Occlusion", "NodeSocketFloat", 1.0),
            ("Glow", "NodeSocketColor", (0, 0, 0, 1)),
            ("Glow Strength", "NodeSocketFloat", 1.0),
            ("Normal", "NodeSocketVector", None),
        ],
        "Light",
    )
    n = Nodes(group)
    node = group.nodes.new("ShaderNodeGroup")
    node.node_tree = baked
    n.feed(given["Normal"], node.inputs[0])
    light = n.vector("MULTIPLY", node.outputs[0], given["Base"])
    dull = n.math("MULTIPLY", n.math("SUBTRACT", 1.0, given["Metal"]), given["Occlusion"])
    n.feed(n.vector("ADD", n.scale(light, dull), n.scale(given["Glow"], given["Glow Strength"])), result[0])
    return group


# ---- materials


class Paint:
    """Blender materials for the materials of a scene.json."""

    def __init__(self, folder, scene, lit=True):
        self.folder = folder
        self.images = {}
        baked = folder / "baked.npz"
        self.glow = glow_group(baked_group(baked if lit and baked.exists() else None))
        self.made = [self._material(m) for m in scene["materials"]]

    def _image(self, file, color):
        key = (file, color)
        if key not in self.images:
            image = bpy.data.images.load(str(self.folder / file))
            image.colorspace_settings.name = "sRGB" if color else "Non-Color"
            image.alpha_mode = "CHANNEL_PACKED"
            self.images[key] = image
        return self.images[key]

    def _material(self, info):
        mat = bpy.data.materials.new(info["name"])
        mat.use_backface_culling = not info["two_sided"]
        tree = mat.node_tree
        tree.nodes.clear()
        n = Nodes(tree)
        out = tree.nodes.new("ShaderNodeOutputMaterial")
        mat["unity_kind"], mat["unity_shader"] = info["kind"], info["shader"]

        def picture(role, color=False):
            tile, offset = info.get("tile", {}).get(role, (1, 1)), info.get("offset", {}).get(role, (0, 0))
            uv = n.new("ShaderNodeUVMap", uv_map=f"UV{int(info.get('uv', {}).get(role, 0))}")
            if tuple(tile) != (1, 1) or any(offset):
                uv = n.vector("MULTIPLY_ADD", uv, (*tile, 1), (*offset, 0))
            return n.image(self._image(info["files"][role], color), uv)

        if info["kind"] == "effect":
            self._effect(mat, n, info["effect"], out)
        elif info["kind"] != "sky":
            self._surface(mat, n, info, out, picture)
        return mat

    def _surface(self, mat, n, info, out, picture):
        files = info["files"]
        shader = n.tree.nodes.new("ShaderNodeBsdfPrincipled")
        glow = n.tree.nodes.new("ShaderNodeGroup")
        glow.node_tree, glow.name = self.glow, GLOW
        flat = (*np.clip(info.get("color", (1, 1, 1))[:3], 0, 1), 1.0)
        base = picture("base", True).outputs[0] if "base" in files else tuple(float(c) for c in flat)
        for socket in (shader.inputs["Base Color"], glow.inputs["Base"]):
            n.feed(base, socket)

        def number(role, otherwise):
            return picture(role).outputs[0] if role in files else float(info.get(role, otherwise))

        metal = number("metal", 0.0)
        n.feed(metal, shader.inputs["Metallic"])
        n.feed(metal, glow.inputs["Metal"])
        n.feed(number("roughness", 0.5), shader.inputs["Roughness"])
        n.feed(number("occlusion", 1.0), glow.inputs["Occlusion"])
        if "normal" in files:
            bump = n.tree.nodes.new("ShaderNodeNormalMap")
            bump.uv_map = "UV0"
            n.feed(picture("normal").outputs[0], bump.inputs["Color"])
            normal = bump.outputs[0]
            n.feed(normal, shader.inputs["Normal"])
        else:
            normal = n.new("ShaderNodeNewGeometry", out=1)
        n.feed(normal, glow.inputs["Normal"])
        if "emission" in files:
            n.feed(picture("emission", True).outputs[0], glow.inputs["Glow"])
            glow.inputs["Glow Strength"].default_value = info["emission_strength"]
        n.feed(glow.outputs[0], shader.inputs["Emission Color"])
        shader.inputs["Emission Strength"].default_value = 1.0
        if info["kind"] == "glass":
            n.feed(number("opacity", 1.0), shader.inputs["Alpha"])
            mat.surface_render_method = "BLENDED"
        elif "alpha" in files:
            mat[CUTOFF] = float(info.get("cutoff", 0.5))
            solid = n.math("GREATER_THAN", picture("alpha").outputs[0], mat[CUTOFF])
            n.feed(solid, shader.inputs["Alpha"])
        n.feed(shader.outputs[0], out.inputs["Surface"])

    @staticmethod
    def _round(n, how):
        """Turn and distance from the middle of the picture."""
        x, y, _ = n.split(n.vector("SUBTRACT", n.new("ShaderNodeUVMap", uv_map="UV0"), (0.5, 0.5, 0)))
        turn = n.math("MULTIPLY_ADD", n.math("ARCTAN2", y, x), 0.5 / math.pi, 0.5)
        far = n.math("SQRT", n.math("ADD", n.math("MULTIPLY", x, x), n.math("MULTIPLY", y, y)))
        return n.join(turn, n.math("MULTIPLY", far, 2.0), 0.0)

    @staticmethod
    def _screen(n, how):
        """The picture stands before the camera, hung on the middle of the thing if it has one."""

        def turned(vector, kind, start, end):
            node = n.tree.nodes.new("ShaderNodeVectorTransform")
            node.vector_type, node.convert_from, node.convert_to = kind, start, end
            n.feed(vector, node.inputs[0])
            return node.outputs[0]

        place = n.new("ShaderNodeNewGeometry")
        pivot = turned(tuple(how["pivot"]), "POINT", "OBJECT", "WORLD")
        if how["from_pivot"]:
            spot = turned(n.vector("SUBTRACT", place, pivot), "VECTOR", "WORLD", "CAMERA")
        else:
            window = n.new("ShaderNodeTexCoord", out=5)
            spot = n.vector("MULTIPLY_ADD", window, (2, 2 * 9 / 16, 0), (-1, -9 / 16, 0))
            if how["by_height"]:
                spot = n.join(n.split(spot)[0], n.split(place)[2], 0.0)
        if how["by_depth"]:
            depth = n.math("ABSOLUTE", n.split(turned(pivot, "POINT", "WORLD", "CAMERA"))[2])
            beyond = n.math("SUBTRACT", n.math("MAXIMUM", depth, 1.0), 1.0)
            spot = n.scale(spot, n.math("MULTIPLY_ADD", beyond, how["by_depth"], 1.0))
        return spot

    def _way(self, name):
        other = {"round": self._round, "screen": self._screen}
        return other.get(name) or (lambda n, how: n.new("ShaderNodeUVMap", uv_map=name))

    def _layer(self, n, layer, how):
        """Colour and alpha of one picture of an effect."""
        second = how["second_uv"].upper()
        if not layer["slot"]:
            return (1.0, 1.0, 1.0), 1.0
        spot = (0.0, 0.0, 0.0)
        for share, name in zip(layer["from"], ("UV0", second, "round", "screen"), strict=True):
            if share:
                spot = n.vector("MULTIPLY_ADD", self._way(name)(n, how), (share,) * 3, spot)
        a, b, c, d = layer["turn"]
        wide, high, right, up = layer["tile"]
        if (a, b, c, d) != (1, 0, 0, 1):
            x, y, _ = n.split(n.vector("SUBTRACT", spot, (0.5, 0.5, 0)))
            spot = n.vector(
                "MULTIPLY_ADD", x, (a, b, 0), n.vector("MULTIPLY_ADD", y, (c, d, 0), (0.5, 0.5, 0))
            )
        if (wide, high, right, up) != (1, 1, 0, 0):
            spot = n.vector("MULTIPLY_ADD", spot, (wide, high, 1), (right, up, 0))
        extension = "EXTEND" if layer["clamp"] else "REPEAT"
        color, alpha = n.image(self._image(layer["file"], layer["color"]), spot, extension=extension).outputs[
            :2
        ]
        if layer["as_alpha"] > 0.5:
            return (1.0, 1.0, 1.0), n.split(color)[0]
        return color, alpha

    def _effect(self, mat, n, how, out):
        """A glowing sheet as EndField/SceneVFX lays it: paint x masks + a second light, eaten away, faded."""
        first, *rest = how["layers"]
        rest = [(layer, *self._layer(n, layer, how)) for layer in rest]
        color, cover = self._layer(n, first, how)
        color, cover = (
            n.vector("MULTIPLY", color, tuple(how["tint"][:3])),
            n.math("MULTIPLY", cover, how["tint"][3]),
        )
        corner = n.tree.nodes.new("ShaderNodeVertexColor")
        corner.layer_name = "Color"
        if how["vertex_color"]:
            color = n.vector("MULTIPLY", color, corner.outputs[0])
            cover = n.math("MULTIPLY", cover, corner.outputs[1])

        def total(what, start, channel=None):
            """Sum of the layers used for one purpose, as (colour, alpha) or as their red alone."""
            rgb, a = (start,) * 3, start
            for layer, c, own in rest:
                if layer[what]:
                    if channel is None:
                        rgb, a = (
                            n.vector("MULTIPLY_ADD", c, (layer[what],) * 3, rgb),
                            n.math("MULTIPLY_ADD", own, layer[what], a),
                        )
                    else:
                        red = c[0] if isinstance(c, tuple) else n.split(c)[0]
                        a = n.math("MULTIPLY_ADD", red, layer[what], a)
            return (rgb, a) if channel is None else a

        mask, mask_a = total("multiply", 0.0 if how["masked"] else 1.0)
        light, light_a = total("add", 0.0)
        color, plain = n.vector("MULTIPLY", color, mask), cover
        cover = n.math("MULTIPLY", plain, mask_a)
        if any(layer["add"] for layer, *_ in rest):
            tint, tint_a = tuple(how["blend_tint"][:3]), how["blend_tint"][3]
            if how["blend_vertex"] > 0.5:
                tint = n.vector("MULTIPLY", corner.outputs[0], tint)
                tint_a = n.math("MULTIPLY", corner.outputs[1], tint_a)
            share = n.new("ShaderNodeClamp", n.math("MULTIPLY", n.math("ADD", cover, light_a), tint_a))
            color = n.vector("ADD", color, n.scale(n.vector("MULTIPLY", light, tint), share))
        eaten = how["dissolve"]
        if eaten:
            start = eaten["start"]
            if eaten["per_corner"]:
                moment = n.split(n.new("ShaderNodeUVMap", uv_map="UV1B"))[0]
                start = n.math("MULTIPLY_ADD", moment, eaten["per_corner"], start)
            start = n.math("MULTIPLY_ADD", start, 2.02, -0.01)
            if eaten["weight"]:
                weight = total("weight", 0.0 if how["weighted"] else 1.0, "red")
                start = n.math(
                    "MULTIPLY", start, n.math("MULTIPLY_ADD", weight, eaten["weight"], 1 - eaten["weight"])
                )
            left = n.math("ADD", n.math("SUBTRACT", total("dissolve", 0.0, "red"), start), 1.0)
            cover = n.math(
                "MULTIPLY", cover, n.new("ShaderNodeClamp", n.math("MULTIPLY", left, eaten["sharp"]))
            )
            rim = n.math("MULTIPLY", n.math("SUBTRACT", eaten["edge"], left), eaten["sharp"])
            color = n.new("ShaderNodeMix", n.new("ShaderNodeClamp", rim), None, None, None, color,
                          tuple(eaten["color"]), data_type="VECTOR", out=1)  # fmt: skip
        rim = how["fresnel"]
        if rim:
            facing = n.vector("DOT_PRODUCT", *(n.new("ShaderNodeNewGeometry", out=k) for k in (1, 4)))
            facing = n.math(
                "POWER", n.new("ShaderNodeClamp", n.math("ADD", facing, rim["bias"])), rim["power"]
            )
            facing = n.math("MULTIPLY_ADD", facing, 2 * rim["flip"] - 1, 1 - rim["flip"])
            share = n.math("MULTIPLY", facing, rim["color"][3])
            color = n.new("ShaderNodeMix", share, None, None, None, color, tuple(rim["color"][:3]),
                          data_type="VECTOR", out=1)  # fmt: skip
            cover = n.math("MULTIPLY", n.new("ShaderNodeClamp", cover),
                           n.math("MULTIPLY_ADD", facing, rim["alpha"], 1 - rim["alpha"]))  # fmt: skip
        if how["near"]:
            depth = n.new("ShaderNodeCameraData", out=1)
            for low, high in (how["near"][:2], how["near"][2:]):
                if low != high:
                    slope = 1 / (high - low)
                    part = n.new("ShaderNodeClamp", n.math("MULTIPLY_ADD", depth, slope, -low * slope))
                    cover = n.math("MULTIPLY", cover, part)
        cover = n.new("ShaderNodeClamp", cover)
        lamp, clear = n.tree.nodes.new("ShaderNodeEmission"), n.tree.nodes.new("ShaderNodeBsdfTransparent")
        n.feed(color, lamp.inputs[0])
        n.feed(n.math("MULTIPLY", cover, how["gain"]), lamp.inputs[1])
        joined = lamp.outputs[0]
        if how["blend"] != "solid":
            through = 1.0 if how["blend"] == "add" else n.math("SUBTRACT", 1.0, cover)
            n.feed(n.join(through, through, through), clear.inputs[0])
            joined = n.new("ShaderNodeAddShader", joined, clear.outputs[0])
            mat.surface_render_method = "BLENDED"
        n.feed(joined, out.inputs["Surface"])


# What pack.json sets because the scene has baked light and no key light.
SCENE_ONLY = ("Shade Tint", "Fill", "Metal Studio")


def _core(mat):
    return next((x for x in mat.node_tree.nodes if x.type == "GROUP" and "Lit Gain" in x.inputs), None)


def _knobs(mat):
    core = _core(mat)
    values = {name: core.inputs[name].default_value for name in SCENE_ONLY} if core else {}
    return {name: v if isinstance(v, float) else tuple(v) for name, v in values.items()}


def dress(folder, objects, lamps=True):
    """The toon materials: MRelay's own operations, then the pack, then the scene's glow back on top."""
    from mrelay.core.ops import REGISTRY

    def run(name, **values):
        result = REGISTRY.invoke(name, values, bpy.context, actor="human")
        if not result.ok:
            raise SystemExit(f"{name}：{result.message}")
        return result

    # One object shows a material as well as five hundred do: the rest take over what it got.
    sources, chosen = set(), []
    for obj in sorted(objects, key=lambda o: len(o.data.vertices)):
        new = {s.material for s in obj.material_slots if s.material} - sources
        if new:
            sources |= new
            chosen.append(obj)
    before = {o: [s.material for s in o.material_slots] for o in objects}
    names = ",".join(o.name for o in chosen)
    scene = bpy.context.scene
    world, there = scene.world, set(scene.objects)
    run("lookdev.toon_apply", objects=names, part="cloth", style="pbr", outline=0.0)
    worn = {s.material for o in chosen for s in o.material_slots if s.material}
    figure = {} if lamps else {m: _knobs(m) for m in worn}
    if (folder / "pack.json").exists():
        run("lookdev.toon_pack", folder=str(folder), objects=names)
    for mat, values in figure.items():  # the pack is set for a scene that brings its own light
        for name, value in values.items():
            _core(mat).inputs[name].default_value = value
    if lamps:  # the scene has its own: the key light and grey backdrop toon_apply brings are for figures
        scene.world = world
        for sun in set(scene.objects) - there:
            if sun.type == "LIGHT":  # its materials still ask where it points: nowhere
                sun.hide_render = sun.hide_viewport = True
                sun.scale = (0, 0, 0)
    toon = {}
    for obj in chosen:
        for slot, old in zip(obj.material_slots, before[obj], strict=True):
            toon.setdefault(old, slot.material)
    for obj, old in before.items():
        for slot, mat in zip(obj.material_slots, old, strict=True):
            if mat and slot.material != toon[mat]:
                slot.link = "OBJECT"
                slot.material = toon[mat]
    for mat in filter(None, set(toon.values())):
        tree = mat.node_tree
        glow, core = tree.nodes.get(GLOW), tree.nodes.get("MRelay NPR")
        core = core or next((x for x in tree.nodes if x.type == "GROUP" and "Emission" in x.inputs), None)
        if core and CUTOFF in mat and core.inputs["Alpha"].is_linked:
            alpha = core.inputs["Alpha"].links[0].from_socket
            if getattr(alpha.node, "operation", "") != "GREATER_THAN":  # the pack put the soft mask there
                n = Nodes(tree)
                n.feed(n.math("GREATER_THAN", alpha, mat[CUTOFF]), core.inputs["Alpha"])
        if glow and core:  # the pack put the bare picture there
            tree.links.new(glow.outputs[0], core.inputs["Emission"])


# ---- things


def _mesh(folder, entry):
    data = np.load(folder / entry["file"])
    co, tri = data["co"], data["tri"]
    mesh = bpy.data.meshes.new(entry["name"])
    mesh.vertices.add(len(co))
    mesh.vertices.foreach_set("co", co.ravel())
    mesh.loops.add(tri.size)
    mesh.loops.foreach_set("vertex_index", tri.ravel())
    mesh.polygons.add(len(tri))
    mesh.polygons.foreach_set("loop_start", np.arange(0, tri.size, 3, dtype=np.int32))
    mesh.polygons.foreach_set("material_index", data["slot"])
    for name in sorted(k for k in data.files if k.startswith("uv")):
        layer = mesh.uv_layers.new(name=name.upper(), do_init=False)
        layer.uv.foreach_set("vector", data[name][tri.ravel()].ravel())
    if "color" in data.files:
        layer = mesh.color_attributes.new("Color", "FLOAT_COLOR", "POINT")
        layer.data.foreach_set("color", data["color"].ravel())
    mesh.update(calc_edges=True)
    mesh.validate()
    if "normal" in data.files:
        mesh.normals_split_custom_set_from_vertices(data["normal"])
    return mesh


def _drawn(info):
    return info["kind"] != "effect" or info["effect"]["blend"] != "none"


def _things(folder, scene, paint):
    meshes = [_mesh(folder, m) for m in scene["meshes"]]
    top = bpy.data.collections.new(Path(scene["source"]).stem)
    bpy.context.scene.collection.children.link(top)
    shelves, objects = {}, []
    nodes = scene["nodes"]
    for node in nodes:  # room for whichever thing brings the most materials to a mesh
        if "mesh" in node:
            slots = meshes[node["mesh"]].materials
            while len(slots) < len(node["materials"]):
                slots.append(None)
    for node in nodes:
        if "mesh" not in node:
            continue
        kinds = [scene["materials"][m]["kind"] for m in node["materials"] if m is not None]
        if "sky" in kinds or any(
            not _drawn(scene["materials"][m]) for m in node["materials"] if m is not None
        ):
            continue  # the world draws the sky
        chain, at = [], node["parent"]
        while at is not None:
            chain.append(nodes[at]["name"])
            at = nodes[at]["parent"]
        shelf = chain[-2] if len(chain) > 1 else top.name
        if shelf not in shelves:
            shelves[shelf] = bpy.data.collections.new(shelf)
            top.children.link(shelves[shelf])
        used = [paint.made[m] if m is not None else None for m in node["materials"]]
        mesh = meshes[node["mesh"]]
        if not mesh.users:
            for k, mat in enumerate(used):
                mesh.materials[k] = mat
        obj = bpy.data.objects.new(node["name"].replace(",", "_"), mesh)
        shelves[shelf].objects.link(obj)
        obj.matrix_world = Matrix(node["matrix"])
        for k in range(len(mesh.materials)):
            mat = used[k] if k < len(used) else None
            if mesh.materials[k] != mat:  # the same mesh in other paint
                obj.material_slots[k].link = "OBJECT"
                obj.material_slots[k].material = mat
        if kinds and all(k == "effect" for k in kinds):
            obj.visible_shadow = False
        if not node.get("shadow", True):
            obj.visible_shadow = False
        if node["hidden"]:
            obj.hide_render = True
            obj.hide_set(True)
        obj["unity_kind"] = kinds[0] if kinds else "surface"
        objects.append(obj)
    return objects


def reached(box, corners):
    """Whether a thing with these corners reaches into a lamp's box: both upright in the lamp's own axes."""
    inside = corners @ box[:, :3].T + box[:, 3]
    return bool((inside.min(0) < 1).all() and (inside.max(0) > -1).all())


def fewer(patterns, near=None, most=SETS):
    """Which lamps light each thing, with at most so many different answers. Returns them and what it cost.

    patterns: a row per thing, a column per lamp. near: where the lamp is close enough to matter. The closest
    answers are joined, so no thing loses a lamp. The cost counts things lit by a near lamp whose box they
    are outside of; a lamp too far away costs nothing.
    """
    patterns = np.asarray(patterns, bool)
    near = np.ones_like(patterns) if near is None else np.asarray(near, bool)
    kinds, which = np.unique(patterns, axis=0, return_inverse=True)
    kinds, which = kinds.astype(bool), which.ravel()
    harm = np.zeros(kinds.shape)  # things of a kind that would notice the lamp
    np.add.at(harm, which, near & ~patterns)
    alive = np.ones(len(kinds), bool)
    while alive.sum() > most:
        rows = np.flatnonzero(alive)
        one = harm[rows] @ kinds[rows].T.astype(float) - (harm[rows] * kinds[rows]).sum(1, keepdims=True)
        both = np.where(np.triu(np.ones((len(rows), len(rows)), bool), 1), one + one.T, np.inf)
        a, b = (rows[k] for k in np.unravel_index(both.argmin(), both.shape))
        kinds[a] |= kinds[b]
        harm[a] += harm[b]
        which[which == b] = a
        alive[b] = False
    result = kinds[which]
    return result, int((result & ~patterns & near).sum())


def _lamps(scene, objects):
    shelf = bpy.data.collections.new("Lights")
    bpy.context.scene.collection.children.link(shelf)
    solid = [o for o in objects if o["unity_kind"] != "effect"]
    corners = [np.array([o.matrix_world @ Vector(c) for c in o.bound_box]) for o in solid]
    patterns = np.ones((len(solid), len(scene["lights"])), bool)
    near = patterns.copy()
    for k, lamp in enumerate(scene["lights"]):
        if "box" in lamp:
            box, place = np.asarray(lamp["box"]), np.asarray(lamp["place"])
            patterns[:, k] = [reached(box, where - place) for where in corners]
        if lamp["reach"]:
            out = [
                np.maximum(np.maximum(c.min(0) - lamp["place"], lamp["place"] - c.max(0)), 0) for c in corners
            ]
            near[:, k] = [np.linalg.norm(o) < lamp["reach"] + lamp.get("length", 0) / 2 for o in out]
    if solid and scene["lights"]:
        patterns, extra = fewer(patterns, near)
        if extra:
            print(f"灯光分组超过 Blender 的上限，合并后有 {extra} 处物体多照到一盏灯")
    for number, lamp in enumerate(scene["lights"]):
        aim, place = Vector(lamp["aim"]).normalized(), Vector(lamp["place"])
        spots = [place]
        if lamp["type"] == "tube":
            steps = (np.arange(BEADS) + 0.5) / BEADS - 0.5
            spots = [place + aim * lamp["length"] * float(s) for s in steps]
        light = bpy.data.lights.new(f"Lamp {number}", "SPOT" if lamp["type"] == "spot" else "POINT")
        light.color = lamp["color"]
        light.energy = lamp["watts"] / len(spots)
        light.shadow_soft_size = 0.05
        light.shadow_maximum_resolution = 0.05
        if lamp["reach"]:
            light.use_custom_distance, light.cutoff_distance = True, lamp["reach"]
        if lamp["type"] == "spot":
            light.spot_size = min(lamp["angle"], math.pi)
            light.spot_blend = 1 - math.tan(lamp["inner"] / 4) / max(math.tan(lamp["angle"] / 4), 1e-6)
        lit = None
        if "box" in lamp:
            lit = bpy.data.collections.new(f"Lit by {number}")
            for obj, yes in zip(solid, patterns[:, number], strict=True):
                if yes:
                    lit.objects.link(obj)
        for spot in spots:
            obj = bpy.data.objects.new(light.name, light)
            obj.matrix_world = Matrix.Translation(spot) @ aim.to_track_quat("-Z", "Y").to_matrix().to_4x4()
            shelf.objects.link(obj)
            if lit is not None:
                obj.light_linking.receiver_collection = lit


def _world(folder):
    """The sky is seen and mirrored; its light on the walls is already in the baked grid."""
    world = bpy.data.worlds.new("Sky")
    bpy.context.scene.world = world
    n = Nodes(world.node_tree)
    world.node_tree.nodes.clear()
    out = world.node_tree.nodes.new("ShaderNodeOutputWorld")
    back = world.node_tree.nodes.new("ShaderNodeBackground")
    if (folder / "sky.npz").exists():
        image = number_image("sky", np.load(folder / "sky.npz")["sky"][::-1])
        node = world.node_tree.nodes.new("ShaderNodeTexEnvironment")
        node.image = image
        n.feed(node.outputs[0], back.inputs[0])
    else:
        back.inputs[0].default_value = (0.05, 0.05, 0.05, 1)
    if (folder / "baked.npz").exists():
        path = world.node_tree.nodes.new("ShaderNodeLightPath")
        n.feed(n.math("SUBTRACT", 1.0, path.outputs["Is Diffuse Ray"]), back.inputs[1])
    n.feed(back.outputs[0], out.inputs[0])


def _open(folder):
    folder = Path(folder).resolve()
    scene = json.loads((folder / "scene.json").read_text(encoding="utf-8"))
    if (scene.get("format"), scene.get("version")) != FORMAT:
        raise SystemExit(f"{folder} 不是 unity_unpack.py 拆出来的文件夹")
    return folder, scene


def build(folder, look="toon"):
    folder, scene = _open(folder)
    paint = Paint(folder, scene)
    objects = _things(folder, scene, paint)
    _lamps(scene, objects)
    _world(folder)
    bpy.context.view_layer.update()
    if look == "toon":
        solid = [o for o in objects if o["unity_kind"] == "surface"]
        if solid:
            dress(folder, solid, bool(scene["lights"]))
    return objects


# ---- the asset library


def library(folder, file, thumbs=128):
    """Every material and every different thing of a scene as an asset, no lamps, no baked light."""
    folder, scene = _open(folder)
    paint = Paint(folder, scene, lit=False)
    # An effect is drawn by its mesh's colours and UVs as much as by its material: they go together.
    looks = {
        mat: json.dumps({k: v for k, v in info.items() if k != "name"})
        if info["kind"] == "effect"
        else mat.name
        for mat, info in zip(paint.made, scene["materials"], strict=True)
    }
    seen, things = set(), []
    for obj in _things(folder, scene, paint):
        key = (obj.data.name, *(looks.get(s.material) for s in obj.material_slots))
        if key in seen:
            bpy.data.objects.remove(obj)
            continue
        seen.add(key)
        obj.hide_render = False
        obj.hide_set(False)
        things.append(obj)
    solid = [o for o in things if o["unity_kind"] == "surface"]
    if solid:
        dress(folder, solid, lamps=False)
    solid = [o for o in things if o["unity_kind"] != "effect"]
    mats = sorted({s.material for o in solid for s in o.material_slots if s.material}, key=lambda m: m.name)
    for mat in mats:  # by name the first UVs are found on these meshes only; without one, on any
        for node in mat.node_tree.nodes:
            if getattr(node, "uv_map", "") == "UV0":
                node.uv_map = ""
    _to_origin(things)
    file = Path(file)
    shelves = {part: _catalog(file.parent, f"{file.stem}/{part}") for part in ("材质", "特效", "零件")}
    for thing in (*mats, *things):
        thing.asset_mark()
        part = "材质" if thing.id_type == "MATERIAL" else "特效" if thing not in solid else "零件"
        thing.asset_data.catalog_id = shelves[part]
        thing.asset_data.description = f"{scene['source']}，只供学习"
    if thumbs:
        empty = _thumbnails(mats, things, thumbs)
        for obj in empty:  # an effect that shows nothing by itself, like one that only fades in up close
            things.remove(obj)
            bpy.data.objects.remove(obj)
    return mats, things


def _span(mesh):
    co = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    return co.min(0), co.max(0)


def _corners(obj, matrix):
    low, high = _span(obj.data)
    return [matrix @ Vector(c) for c in product(*zip(low.tolist(), high.tolist(), strict=True))]


def _to_origin(things):
    """In a row on the floor. A mesh stored where it stood in the scene gets its origin back."""
    moved, at = set(), 0.0
    for obj in things:
        low, high = _span(obj.data)
        off = np.linalg.norm(np.maximum(np.maximum(low, -high), 0))
        if obj.data.name not in moved and off > np.linalg.norm(high - low):
            obj.data.transform(Matrix.Translation(-Vector(((low + high) / 2).tolist())))
        moved.add(obj.data.name)
        turned = obj.matrix_world.to_3x3().to_4x4()
        corners = np.array(_corners(obj, turned))
        low, high = corners.min(0), corners.max(0)
        obj.matrix_world = Matrix.Translation((at - low[0], 0, -low[2])) @ turned
        at += (high - low)[0] * 1.1 + 0.1
    bpy.context.view_layer.update()


def _catalog(folder, path):
    """The id of a shelf in the asset browser. The same path gets the same id each time."""
    file = folder / "blender_assets.cats.txt"
    lines = file.read_text(encoding="utf-8").splitlines() if file.exists() else ["VERSION 1", ""]
    known = {line.split(":")[1]: line.split(":")[0] for line in lines if line.count(":") == 2}
    if path not in known:
        known[path] = str(uuid.uuid5(uuid.NAMESPACE_URL, "mrelay/" + path))
        folder.mkdir(parents=True, exist_ok=True)
        lines.append(f"{known[path]}:{path}:{path.replace('/', '-')}")
        file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return known[path]


def _ball():
    import bmesh  # there once bpy is

    mesh = bpy.data.meshes.new("thumbnails")
    mesh.uv_layers.new(name="UV0")
    shape = bmesh.new()
    shape.from_mesh(mesh)
    bmesh.ops.create_uvsphere(shape, u_segments=48, v_segments=24, radius=1, calc_uvs=True)
    for face in shape.faces:
        face.smooth = True
    shape.to_mesh(mesh)
    shape.free()
    mesh.materials.append(None)
    return bpy.data.objects.new("thumbnails", mesh)


def _thumbnails(mats, things, size):
    """Blender draws no previews without a window, so they are rendered: a ball for a material.

    Effects add light, so they stand before black. The ones that show nothing are returned.
    """
    empty = []
    scene = bpy.data.scenes.new("thumbnails")
    scene.world = bpy.data.worlds.new("thumbnails")
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.25, 0.25, 0.25, 1)
    for sun in [o for o in bpy.context.scene.objects if o.type == "LIGHT"]:
        scene.collection.objects.link(sun)
    camera = bpy.data.objects.new("thumbnails", bpy.data.cameras.new("thumbnails"))
    scene.collection.objects.link(camera)
    scene.camera, camera.data.type = camera, "ORTHO"
    ball = _ball()
    render = scene.render
    render.engine = "BLENDER_EEVEE"
    render.resolution_x = render.resolution_y = size
    scene.eevee.taa_render_samples = 8
    scene.view_settings.view_transform = "Standard"
    render.image_settings.file_format = "PNG"
    way = Vector((0.5, -1, 0.45)).normalized()
    turn = way.to_track_quat("Z", "Y").to_matrix().to_4x4()
    with tempfile.TemporaryDirectory() as temp:
        render.filepath = str(Path(temp) / "a.png")
        for thing in (*mats, *things):
            shown = thing if thing.id_type == "OBJECT" else ball
            if shown is ball:
                ball.data.materials[0] = thing
            scene.collection.objects.link(shown)
            corners = _corners(shown, shown.matrix_world)
            middle = sum(corners, Vector((0, 0, 0))) / 8
            wide = max((c - middle).length for c in corners) or 1.0
            effect = shown.get("unity_kind") == "effect"
            render.film_transparent = not effect
            scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.0 if effect else 1.0
            camera.data.ortho_scale = wide * (1.25 if shown is ball else 2.0)
            camera.data.clip_start, camera.data.clip_end = 0.01, wide * 8
            camera.matrix_world = Matrix.Translation(middle + way * wide * 4) @ turn
            bpy.ops.render.render(write_still=True, scene=scene.name)
            scene.collection.objects.unlink(shown)
            image = bpy.data.images.load(render.filepath)
            pixels = np.empty(len(image.pixels), np.float32)
            image.pixels.foreach_get(pixels)
            bpy.data.images.remove(image)
            if effect and pixels.reshape(-1, 4)[:, :3].max() < 0.1:
                empty.append(thing)
                continue
            preview = thing.preview_ensure()
            preview.image_size = (size, size)
            preview.image_pixels_float.foreach_set(pixels)
    mesh, lens, world = ball.data, camera.data, scene.world
    bpy.data.scenes.remove(scene)
    bpy.data.meshes.remove(mesh)
    bpy.data.cameras.remove(lens)
    bpy.data.worlds.remove(world)
    return empty


# ---- pictures


def grade(pixels, table):
    """The colour table a scene was graded with: 32 squares in a row, red across, green down, blue by square

    pixels: linear light. table: (32, 1024, 3), first row green 0 (Unity's bottom row).
    """
    size = table.shape[0]
    v = np.clip(np.log2(np.maximum(pixels * 5.555556 + 0.047996, 1e-9)) * 0.0735 + 0.386036, 0, 1) * (
        size - 1
    )
    low = np.minimum(v.astype(int), size - 2)
    part = v - low
    out = np.zeros_like(pixels)
    for r, g, b in product((0, 1), repeat=3):
        share = np.prod([part[..., k] if on else 1 - part[..., k] for k, on in enumerate((r, g, b))], 0)
        out += share[..., None] * table[low[..., 1] + g, low[..., 0] + r + (low[..., 2] + b) * size]
    return out


def shoot(folder, name, eye, target, lens=24.0, size=(1280, 720), fine=False):
    scene = bpy.context.scene
    camera = scene.camera or bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    if not camera.users_scene:
        scene.collection.objects.link(camera)
    scene.camera = camera
    camera.data.lens, camera.data.clip_end, camera.data.clip_start = lens, 5000, 0.05
    eye, target = Vector(eye), Vector(target)
    camera.matrix_world = (
        Matrix.Translation(eye) @ (target - eye).to_track_quat("-Z", "Y").to_matrix().to_4x4()
    )
    render = scene.render
    render.engine = "BLENDER_EEVEE"
    scene.eevee.shadow_pool_size = "1024"
    scene.eevee.shadow_resolution_scale = 1.0 if fine else 0.25  # a figure needs clean edges
    render.resolution_x, render.resolution_y, render.resolution_percentage = *size, 100
    scene.eevee.use_raytracing = True
    scene.eevee.taa_render_samples = 128 if fine else 32
    render.image_settings.file_format = "OPEN_EXR"
    render.image_settings.color_depth = "16"
    (folder / "shots").mkdir(exist_ok=True)
    raw = folder / "shots" / f"{name}.exr"
    render.filepath = str(raw)
    bpy.ops.render.render(write_still=True)
    picture = _read(raw)[..., :3]
    table = folder / "textures" / "grade.png"
    if table.exists():
        image = bpy.data.images.load(str(table))
        image.colorspace_settings.name = "Non-Color"
        cells = np.zeros(len(image.pixels), np.float32)
        image.pixels.foreach_get(cells)
        cells = cells.reshape(image.size[1], image.size[0], 4)[..., :3]
        # Stored for the screen, as pictures are: the game's sampler turns it into light first.
        cells = np.where(cells <= 0.04045, cells / 12.92, ((cells + 0.055) / 1.055) ** 2.4)
        picture = grade(picture, cells)
    shown = np.where(
        picture <= 0.0031308, picture * 12.92, 1.055 * np.maximum(picture, 1e-9) ** (1 / 2.4) - 0.055
    )
    return _write(np.clip(shown, 0, 1), raw.with_suffix(".png"))


def _read(file):
    image = bpy.data.images.load(str(file))
    image.colorspace_settings.name = "Non-Color"
    pixels = np.zeros(len(image.pixels), np.float32)
    image.pixels.foreach_get(pixels)
    pixels = pixels.reshape(image.size[1], image.size[0], 4)
    bpy.data.images.remove(image)
    return pixels


def _write(array, file):
    image = bpy.data.images.new("shot", array.shape[1], array.shape[0])
    pixels = np.ones((*array.shape[:2], 4), np.float32)
    pixels[..., :3] = array
    image.pixels.foreach_set(pixels.ravel())
    image.file_format, image.filepath_raw = "PNG", str(file)
    image.save()
    bpy.data.images.remove(image)
    return file


def main():
    given = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    place = lambda text: tuple(float(v) for v in text.split(","))  # noqa: E731
    parser = argparse.ArgumentParser(prog="unity_build.py", description=__doc__)
    parser.add_argument("folder", type=Path, help="what unity_unpack.py made")
    parser.add_argument("--look", choices=("toon", "plain"), default="toon")
    parser.add_argument("--save", type=Path, help="where to write the .blend")
    parser.add_argument("--library", type=Path, help="write materials and things as assets to this .blend")
    parser.add_argument("--shot", action="append", nargs=3, default=[], metavar=("NAME", "EYE", "TARGET"),
                        help="a picture from x,y,z towards x,y,z in Blender's axes")  # fmt: skip
    parser.add_argument("--lens", type=float, default=24.0)
    args = parser.parse_args(given)
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)  # leaves add-ons on
    if args.look == "toon":
        import addon_utils

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        if addon_utils.enable("mrelay", default_set=True) is None:
            raise SystemExit("MRelay 插件没有启用成功")
    if args.library:
        if args.save or args.shot or args.look != "toon":
            parser.error("--library 单独用，不和 --save、--shot、--look plain 一起")
        mats, things = library(args.folder, args.library.resolve())
        bpy.ops.outliner.orphans_purge(do_recursive=True)
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=str(args.library.resolve()), compress=True)
        print(f"{len(mats)} 个材质，{len(things)} 个零件")
        return
    objects = build(args.folder, args.look)
    print(f"{len(objects)} 个物体，{len(bpy.data.materials)} 个材质")
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.save.resolve()), compress=True)
    for name, eye, target in args.shot:
        print(shoot(args.folder.resolve(), f"{name}_{args.look}", place(eye), place(target), args.lens))


if __name__ == "__main__":
    main()
