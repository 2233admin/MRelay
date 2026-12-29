# SPDX-License-Identifier: GPL-3.0-only
"""What a toon figure needs besides its toon materials to read as the style it is meant to be.

A figure that comes with colour pictures alone, lit from the front in an empty grey world, looks like neither
style. So "pbr" gets cloth, leather and gold told apart, something to mirror and a deeper shade; "cel" gets
skin as bright as drawn and a shade one can see. Both are lit from the side, so there is a shade at all.

Used by tools/pmx_build.py; works on any objects that wear MRelay's toon materials.
"""

from __future__ import annotations

import math

import bpy
import numpy as np
from mathutils import Vector

SIDE, HEIGHT = math.radians(55), math.radians(34)  # where the key light stands, from the front and up
SKIN = ("skin", "face")
# How much of the shade's preset is kept: folds must part from what is lit.
SHADE = {"pbr": {"cloth": 0.6, "hair": 0.7, "skin": 0.8, "face": 0.8}, "cel": {"cloth": 0.72, "hair": 0.8}}
SKIN_LIGHT, MOST = 0.85, 1.6  # what the brightest channel of lit skin should reach, and the most it is raised
ROUGH = {"gold": 0.24, "dark": 0.36, "satin": 0.5, "cloth": 0.85}


# ---- cloth, leather and gold from colour alone


def sorted_by_colour(pixels):
    """Roughness and metal for each pixel of a colour picture (height, width, 3), as its file stores it.

    A guess, for figures without such maps: strong yellow is gold, near black is leather or nylon, strong
    colour is satin and the rest is plain cloth. Silver looks like grey cloth and is not found.
    """
    most = pixels.max(-1)
    span = most - pixels.min(-1)
    strong = span / np.maximum(most, 1e-4)
    r, g, b = np.moveaxis(pixels, -1, 0)
    turn = np.select(
        [most == r, most == g], [(g - b) % (6 * span + 1e-9), b - r + 2 * span], r - g + 4 * span
    )
    hue = 60 * turn / np.maximum(span, 1e-4)
    gold = (hue > 24) & (hue < 52) & (strong > 0.32) & (most > 0.45)
    dark = (most < 0.3) & ~gold
    satin = (strong > 0.5) & ~gold & ~dark
    rough = np.select([gold, dark, satin], [ROUGH["gold"], ROUGH["dark"], ROUGH["satin"]], ROUGH["cloth"])
    return _calm(rough), _calm(gold.astype(np.float32))


def _calm(values, reach=2):
    """Averaged with its neighbours, or every speck of the picture would shine."""
    for axis in (0, 1):
        values = sum(np.roll(values, k, axis) for k in range(-reach, reach + 1)) / (2 * reach + 1)
    return values.astype(np.float32)


def _pixels(image):
    width, height = image.size
    out = np.empty(width * height * 4, np.float32)
    image.pixels.foreach_get(out)
    return out.reshape(height, width, 4)


def material_map(image):
    """A picture with roughness in red and metal in green, made once for each colour picture."""
    name = f"材质 {image.name}"
    made = bpy.data.images.get(name)
    if made:
        return made
    colour = _pixels(image)[..., :3]
    out = np.ones((*colour.shape[:2], 4), np.float32)
    out[..., 0], out[..., 1] = sorted_by_colour(colour)
    out[..., 2] = 0
    made = bpy.data.images.new(name, image.size[0], image.size[1], is_data=True)
    made.pixels.foreach_set(out.ravel())
    made.update()
    made.pack()
    return made


def feed_guess(mat, image):
    """Links the guess to a Principled material; the toon material takes it over from there."""
    tree = mat.node_tree
    picture = tree.nodes.new("ShaderNodeTexImage")
    picture.image = material_map(image)
    parts = tree.nodes.new("ShaderNodeSeparateColor")
    tree.links.new(picture.outputs[0], parts.inputs[0])
    shader = tree.nodes["Principled BSDF"]
    tree.links.new(parts.outputs[0], shader.inputs["Roughness"])
    tree.links.new(parts.outputs[1], shader.inputs["Metallic"])


# ---- light and what is mirrored


def from_the_side(scene):
    from mrelay.lookdev import toon_ops

    sun = scene.objects.get(toon_ops.SUN)
    if sun is None:
        return
    flat = math.cos(HEIGHT)
    way = Vector((math.sin(SIDE) * flat, -math.cos(SIDE) * flat, math.sin(HEIGHT)))
    sun.matrix_world = way.to_track_quat("Z", "Y").to_matrix().to_4x4()


def room(world):
    """A window, a strip light and a bright ceiling for shiny things to mirror. The camera sees none of it."""
    tree = world.node_tree
    back = next((n for n in tree.nodes if n.type == "BACKGROUND"), None)
    if back is None or back.inputs[0].is_linked:
        return False  # a sky or picture is there already

    def math_(operation, *given):
        node = tree.nodes.new("ShaderNodeMath")
        node.operation = operation
        for socket, value in zip(node.inputs, given, strict=False):
            if isinstance(value, bpy.types.NodeSocket):
                tree.links.new(value, socket)
            else:
                socket.default_value = value
        return node.outputs[0]

    def between(value, low, high):
        return math_("MULTIPLY", math_("GREATER_THAN", value, low), math_("LESS_THAN", value, high))

    way = tree.nodes.new("ShaderNodeSeparateXYZ")
    tree.links.new(tree.nodes.new("ShaderNodeTexCoord").outputs["Generated"], way.inputs[0])
    x, _, z = way.outputs
    window = math_("MULTIPLY", between(x, 0.55, 0.95), between(z, -0.1, 0.75))
    strip = math_("MULTIPLY", between(x, -0.98, -0.88), between(z, -0.4, 0.8))
    light = math_("MULTIPLY_ADD", window, 5.0, math_("MULTIPLY_ADD", strip, 4.0, 0.12))
    light = math_("MULTIPLY_ADD", math_("GREATER_THAN", z, 0.86), 1.5, light)
    grey = tree.nodes.new("ShaderNodeCombineColor")
    for socket in grey.inputs[:3]:
        tree.links.new(light, socket)
    seen = tree.nodes.new("ShaderNodeMix")
    seen.data_type = "RGBA"
    tree.links.new(tree.nodes.new("ShaderNodeLightPath").outputs["Is Camera Ray"], seen.inputs[0])
    tree.links.new(grey.outputs[0], seen.inputs[6])
    seen.inputs[7].default_value = back.inputs[0].default_value
    tree.links.new(seen.outputs[2], back.inputs[0])
    return True


# ---- tones


def _painted(obj):
    """The brightest channel of an object's picture, once for every corner of its faces, as light."""
    from mrelay.lookdev import toon_ops

    source = obj.material_slots[0].material.get(toon_ops.SOURCE)
    nodes = source.node_tree.nodes if source else ()
    image = next((n.image for n in nodes if n.type == "TEX_IMAGE" and n.image), None)
    mesh = obj.data.copy()  # reading the figure's own mesh and then drawing it can crash Blender 5.3
    try:
        uv = np.zeros(len(mesh.loops) * 2, np.float32)
        if mesh.uv_layers:
            mesh.uv_layers[0].data.foreach_get("uv", uv)
        size, faces = (np.empty(len(mesh.polygons), k) for k in (np.float32, np.int32))
        mesh.polygons.foreach_get("area", size)
        mesh.polygons.foreach_get("loop_total", faces)
    finally:
        bpy.data.meshes.remove(mesh)
    area = np.repeat(size / np.maximum(faces, 1), faces)
    if image is None:  # one colour all over
        shader = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
        light = max(shader.inputs["Base Color"].default_value[:3]) if shader else 1.0
        return np.full(len(area), light), area
    colour = _pixels(image)
    height, width = colour.shape[:2]
    column, row = (uv.reshape(-1, 2) * (width, height)).astype(int).T
    stored = colour[row % height, column % width]
    most = stored[:, :3].max(1)
    light = np.where(most <= 0.04045, most / 12.92, ((most + 0.055) / 1.055) ** 2.4)
    return light, area * (stored[:, 3] > 0.5)


def _skin_gain(skins):
    """How far to raise painted skin: many games paint it dark and leave the rest to their shader."""
    found = [_painted(o) for o in skins]
    light, area = (np.concatenate(k) for k in zip(*found, strict=True)) if found else (np.empty(0),) * 2
    if not area.sum():
        return 1.0
    order = np.argsort(light)
    middle = light[order][np.searchsorted(np.cumsum(area[order]), area.sum() / 2)]
    return float(min(max(SKIN_LIGHT / max(middle, 1e-3), 1.0), MOST))


def dress(objects, style):
    """Light, surroundings and tones for the style. The objects wear toon materials already."""
    from mrelay.lookdev import toon_ops

    scene = bpy.context.scene
    from_the_side(scene)
    done = ["主光移到侧前方"]
    if style == "pbr" and scene.world and room(scene.world):
        done.append("加了供反射的窗光")
    skins, seen = [o for o in objects if _part(o, toon_ops) in SKIN], set()
    gain = _skin_gain(skins) if style == "cel" else 1.0  # one for face and body, or the neck shows
    for obj in objects:
        for slot in obj.material_slots:
            mat = slot.material
            core = toon_ops.npr_node(mat) if mat else None
            if core is None or mat in seen:
                continue
            seen.add(mat)
            part = mat.get(toon_ops.PART)
            core.inputs["Shade Gain"].default_value *= SHADE[style].get(part, 1.0)
            if part in SKIN:
                core.inputs["Lit Gain"].default_value *= gain
            if style == "cel" and part == "cloth":
                core.inputs["Specular"].default_value = 0  # grey blots, not a drawn shine
            if style == "pbr" and part == "cloth" and core.inputs["Metal"].is_linked:
                core.inputs["Metal Real"].default_value = 1.0
                core.inputs["Metal Studio"].default_value = 0.5
    if gain > 1.02:
        done.append(f"皮肤提亮到 {gain:.2f} 倍")
    return "，".join(done)


def _part(obj, toon_ops):
    mat = obj.material_slots[0].material if obj.material_slots else None
    return mat.get(toon_ops.PART) if mat else None
