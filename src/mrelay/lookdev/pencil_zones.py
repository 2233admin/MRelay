# SPDX-License-Identifier: GPL-3.0-only
"""A material of flat zones of colour, with strokes drawn in the shade.

After Pencil+ 4 Material and its Stroke map. The key light on a point becomes one number, 0 to 1; zones cut
that number into flat colours. Strokes are laid on a grid in the picture whose middle is the origin of the
object: they go where it goes, but are not painted on its surface. When the camera moves sideways or turns
around it they slide a little over what lies before or behind the origin. Behaviour follows the public manual
(docs.psoft.co.jp), the nodes are our own. EEVEE only: Cycles has no nodes that run once per light.
"""

from __future__ import annotations

import math

import bpy

from . import toon_nodes

SOURCE = "mrelay_zone_source"
NODE = "MRelay 色阶"
HIGH = 480.0  # stroke sizes are pixels of a picture this high, as line widths are


def zone_node(mat):
    return mat.node_tree.nodes.get(NODE) if mat and mat.node_tree else None


def _dabbed(t, normal, v):
    """The surface as a painter blocks it in: normals gathered into patches, each the mark of one brush."""
    if v["dabs"] <= 0:
        return normal, 0.0
    # Patches on the ball of directions follow the form; the noise keeps their borders from being straight.
    near = t.node("ShaderNodeTexCoord").outputs["Object"]
    ragged = t.node(
        "ShaderNodeTexNoise", {"Vector": near, "Scale": 60.0 / v["dab_size"], "Detail": 2.0}
    ).outputs[1]
    ragged = t.vec("SCALE", t.vec("SUBTRACT", ragged, (0.5, 0.5, 0.5)), 0.35)
    many = 40.0 / v["dab_size"]
    cell = t.node(
        "ShaderNodeTexVoronoi", {"Vector": t.vec("ADD", normal, ragged), "Scale": many, "Randomness": 1.0}
    ).outputs
    patch = t.vec("NORMALIZE", cell["Position"])
    tone = t.node("ShaderNodeSeparateColor", {0: cell["Color"]}).outputs[0]
    # A flat field has one normal all over, so marks also lie side by side in space, each tipped its own way.
    spot = t.node(
        "ShaderNodeTexVoronoi", {"Vector": t.vec("ADD", near, ragged), "Scale": 8.0 / v["dab_size"]}
    )
    tip = t.vec("SCALE", t.vec("SUBTRACT", spot.outputs["Color"], (0.5, 0.5, 0.5)), 0.5)
    patch = t.vec("ADD", patch, tip)
    blocked = t.vec("NORMALIZE", t.either(min(v["dabs"], 1.0), normal, patch))
    return blocked, t.math("SUBTRACT", tone, 0.5)


def _light(t, v):
    """What one light does to a point; these nodes run once per light. The key light carries the zones."""
    key = t.node("ShaderNodeGroup", node_tree=bpy.data.node_groups[toon_nodes.LIGHT]).outputs
    normal, tone = _dabbed(t, t.node("ShaderNodeNewGeometry").outputs["Normal"], v)
    lamp = t.node("ShaderNodeLightEvaluation", {"Normal": normal}).outputs
    is_key = t.math("GREATER_THAN", t.vec("DOT_PRODUCT", lamp["Direction"], key["Direction"]), 0.99999)
    half = t.math("MULTIPLY_ADD", t.vec("DOT_PRODUCT", normal, lamp["Direction"]), 0.5, 0.5)
    reached = t.node("ShaderNodeRGBToBW", {0: t.node("ShaderNodeShadowRaycast").outputs[0]}).outputs[0]
    # A thrown shadow takes the lit side down to the first shade. The dark side is left alone: the traced
    # shadow has a soft border there that would show as a second edge.
    reached = t.math("GREATER_THAN", reached, 0.5)
    shaded = t.math("MINIMUM", half, 0.45)
    keyed = t.math("ADD", shaded, t.math("MULTIPLY", t.math("SUBTRACT", half, shaded), reached))
    lamp_info = t.node("ShaderNodeLightInfo").outputs
    other = t.math("MULTIPLY", t.math("MULTIPLY", lamp["Factor"], lamp_info["Power"]), reached)
    return keyed, is_key, other, lamp_info["Color"], key["Direction"], normal, tone


def _picture(t, scale, flat):
    """Where a point lies in the picture, in pixels from the middle of its object."""

    def seen(place, kind):
        cam = t.node(
            "ShaderNodeVectorTransform",
            {0: place},
            vector_type="POINT",
            convert_from=kind,
            convert_to="CAMERA",
        ).outputs[0]
        if flat:
            return cam
        away = t.node("ShaderNodeSeparateXYZ", {0: cam}).outputs[2]
        return t.vec("SCALE", cam, t.math("DIVIDE", 1.0, t.math("ABSOLUTE", away)))

    here = seen(t.node("ShaderNodeNewGeometry").outputs["Position"], "WORLD")
    middle = seen(t.node("ShaderNodeObjectInfo").outputs["Location"], "WORLD")
    off = t.vec("SCALE", t.vec("SUBTRACT", here, middle), scale)
    parts = t.node("ShaderNodeSeparateXYZ", {0: off}).outputs
    return parts[0], parts[1]


def _turned(t, x, y, angle):
    c, s = math.cos(angle), math.sin(angle)
    along = t.math("ADD", t.math("MULTIPLY", x, c), t.math("MULTIPLY", y, s))
    across = t.math("SUBTRACT", t.math("MULTIPLY", y, c), t.math("MULTIPLY", x, s))
    return along, across


def _dice(t, a, b, seed):
    at = t.node("ShaderNodeCombineXYZ", {0: a, 1: b, 2: float(seed)}).outputs[0]
    return t.node("ShaderNodeTexWhiteNoise", {"Vector": at}, noise_dimensions="3D").outputs[0]


def _strokes(t, x, y, v, angle, seed, press):
    """1 on a stroke. Each has its own length, start, weight and thinning ends."""
    along, across = _turned(t, x, y, angle)
    sway = t.node("ShaderNodeCombineXYZ", {0: along, 1: across, 2: float(seed)}).outputs[0]
    sway = t.node("ShaderNodeTexNoise", {"Vector": sway, "Scale": 0.02, "Detail": 1.0}).outputs[0]
    across = t.math("ADD", across, t.math("MULTIPLY", t.math("SUBTRACT", sway, 0.5), v["stroke_sway"]))
    lane = t.math("DIVIDE", across, v["stroke_space"])
    row = t.math("FLOOR", lane)
    shift = t.math("MULTIPLY", _dice(t, row, 0.0, seed), 7.0)
    run = t.math("ADD", t.math("DIVIDE", along, v["stroke_length"]), shift)
    cell = t.math("FLOOR", run)
    part = t.math("FRACT", run)
    # Thin where it starts and ends; the middle takes the full width.
    ends = t.math("MULTIPLY", t.math("MULTIPLY", part, t.math("SUBTRACT", 1.0, part)), 4.0)
    ends = t.math("POWER", ends, 0.6)
    weight = t.math("MULTIPLY_ADD", _dice(t, row, cell, seed + 3), 0.6, 0.4)
    width = t.math("MULTIPLY", t.math("MULTIPLY", ends, weight), t.math("MULTIPLY", press, v["stroke_size"]))
    aside = t.math("MULTIPLY", t.math("SUBTRACT", _dice(t, row, cell, seed + 5), 0.5), 0.5)
    off = t.math("ABSOLUTE", t.math("SUBTRACT", t.math("SUBTRACT", t.math("FRACT", lane), 0.5), aside))
    off = t.math("MULTIPLY", off, v["stroke_space"])
    low, high = (t.math("MULTIPLY_ADD", width, 0.5, side) for side in (-0.35, 0.35))
    # A stroke thinner than half a pixel fades out instead of leaving a ghost.
    return t.math("MULTIPLY", t.math("SUBTRACT", 1.0, t.step(off, low, high)), t.step(width, 0.0, 0.5))


def group(name, v, scale, flat):
    """v: `zones` lists (from, colour gain) from the darkest up; the rest are settings of the operation."""
    tree = bpy.data.node_groups.new(f"{NODE} · {name}", "ShaderNodeTree")
    toon_nodes._socket(tree, "Base Color", "NodeSocketColor", default=(0.8, 0.8, 0.8, 1.0))
    toon_nodes._socket(tree, "Alpha", "NodeSocketFloat", default=1.0, low=0.0, high=1.0)
    toon_nodes._socket(tree, "Shader", "NodeSocketShader", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i = t.node("NodeGroupInput").outputs
    level, is_key, other, tint, aim, normal, tone = _light(t, v)
    x, y = _picture(t, scale, flat)
    if v["edge"] > 0:
        along, across = _turned(t, x, y, v["stroke_angle"])
        at = {
            0: t.math("DIVIDE", along, v["edge_size"] * v["edge_stretch"]),
            1: t.math("DIVIDE", across, v["edge_size"]),
        }
        rough = t.node(
            "ShaderNodeTexNoise",
            {"Vector": t.node("ShaderNodeCombineXYZ", at).outputs[0], "Scale": 1.0, "Detail": 3.0},
        ).outputs[0]
        level = t.math("ADD", level, t.math("MULTIPLY", t.math("SUBTRACT", rough, 0.5), v["edge"]))
    soft = max(v["softness"], 1e-4)
    zones = v["zones"]
    gain = zones[0][1]
    for start, color in zones[1:]:
        gain = t.mix(t.step(level, start - soft, start + soft), gain, color)
    color = t.mix(1.0, i["Base Color"], gain, "MULTIPLY")
    if v["dabs"] > 0:  # no two marks are mixed quite alike
        hue = t.math("MULTIPLY_ADD", tone, 0.05 * v["dabs"], 0.5)
        value = t.math("MULTIPLY_ADD", tone, 0.28 * v["dabs"], 1.0)
        color = t.node("ShaderNodeHueSaturation", {"Hue": hue, "Value": value, "Color": color}).outputs[0]
    if v["highlight"] > 0:
        view = t.node("ShaderNodeNewGeometry").outputs["Incoming"]
        shine = t.vec("DOT_PRODUCT", normal, t.vec("NORMALIZE", t.vec("ADD", aim, view)))
        edge = 1.0 - 0.15 * v["highlight"]
        shine = t.math(
            "MULTIPLY",
            t.step(shine, edge - soft * 0.2, edge + soft * 0.2 + 1e-5),
            t.math("GREATER_THAN", level, 0.5),
        )
        color = t.mix(t.math("MULTIPLY", shine, 0.75), color, (1.0, 1.0, 1.0, 1.0))
    if v["stroke_size"] > 0:
        ink = 0.0
        # One layer of strokes in each shaded zone, and the darker ones are crossed by the next.
        for k, (start, _) in enumerate(reversed(zones[1:])):
            press = t.math("SUBTRACT", 1.0, t.step(level, start - 0.14, start + 0.01))
            layer = _strokes(t, x, y, v, v["stroke_angle"] + k * v["stroke_cross"], 11 * k + v["seed"], press)
            ink = layer if k == 0 else t.math("MAXIMUM", ink, layer)
        drawn = t.mix(1.0, i["Base Color"], v["stroke_gain"], "MULTIPLY")
        color = t.mix(t.math("MULTIPLY", ink, v["stroke_opacity"]), color, drawn)
    # The other lamps add flat patches of their own colour on top.
    patch = t.math("MULTIPLY", t.step(other, 0.15 - soft, 0.15 + soft), 0.35)
    patch = t.vec("SCALE", t.mix(1.0, i["Base Color"], tint, "MULTIPLY"), patch)
    glow = t.node(
        "ShaderNodeLightAccumulation",
        {"Diffuse Light": t.mix(is_key, patch, color), "Diffuse Color": (1, 1, 1, 1)},
    ).outputs[0]
    clear = t.node("ShaderNodeBsdfTransparent").outputs[0]
    cover = i["Alpha"]
    if v["ragged"] > 0:  # leaves: the rim breaks up into marks
        geometry = t.node("ShaderNodeNewGeometry").outputs
        facing = t.math("ABSOLUTE", t.vec("DOT_PRODUCT", geometry["True Normal"], geometry["Incoming"]))
        at = t.node("ShaderNodeCombineXYZ", {0: x, 1: y}).outputs[0]
        bent = t.node("ShaderNodeTexNoise", {"Vector": at, "Scale": 1.6 / v["dab_size"], "Detail": 2.0})
        bent = t.vec("SUBTRACT", bent.outputs[1], (0.5, 0.5, 0.5))
        at = t.vec("ADD", at, t.vec("SCALE", bent, 2.2 * v["dab_size"]))  # or every leaf is a round dot
        leaf = t.node(
            "ShaderNodeTexVoronoi", {"Vector": at, "Scale": 1.0 / v["dab_size"]}, voronoi_dimensions="2D"
        )
        # What faces the camera squarely stays whole, however ragged the rim.
        leaf = t.math("MINIMUM", t.math("MULTIPLY", leaf.outputs["Distance"], v["ragged"]), 0.85)
        cover = t.math("MULTIPLY", cover, t.math("GREATER_THAN", facing, leaf))
    shader = t.node("ShaderNodeMixShader", {0: cover, 1: clear, 2: glow}).outputs[0]
    t.put(t.node("NodeGroupOutput").inputs[0], shader)
    return tree
