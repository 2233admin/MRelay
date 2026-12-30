# SPDX-License-Identifier: GPL-3.0-only
"""Pictures at different depths behind and before one flat sheet: the eye of a drawn face.

The look follows the eye that kensyouen_Y shows (https://x.com/kensyouen_Y/status/2058117327120630269): a
sheet, one picture for each layer, parallax for each, a wave that makes the lights swim, and the time from the
Scene Time node. The nodes are our own, and laid out to cost little: the way the eye is seen and the wave are
worked out once, and a layer adds its picture and a few sums.

Depths are parts of the width of the picture, so an eye looks the same at any size.
"""

from __future__ import annotations

import bpy
import numpy as np

from . import toon_nodes

NAME = "MRelay · 分层视差"
BLENDS = {"普通": "MIX", "相加": "ADD", "正片叠底": "MULTIPLY"}
SIDE = 512


class Layer:
    """Depth above 0 lies behind the sheet, below 0 it floats before it."""

    def __init__(self, name, image, depth, blend="普通", size=1.0, sways=False):
        self.name, self.image, self.depth = name, image, depth
        self.blend, self.size, self.sways = blend, size, sways


def _axes(t):
    """The way to the viewer, along the picture's width, its height, and out of the sheet."""
    seen = t.node("ShaderNodeNewGeometry").outputs
    # A normal map that points along the picture gives its direction in the world, mirrored pictures as well.
    ways = [
        t.node("ShaderNodeNormalMap", {"Color": (*color, 1.0)}).outputs[0]
        for color in ((1.0, 0.5, 0.5), (0.5, 1.0, 0.5))
    ]
    parts = [t.vec("DOT_PRODUCT", seen["Incoming"], way) for way in (*ways, seen["Normal"])]
    return parts


def _slopes(t, bend):
    """How far a ray runs sideways for each step in depth: before the sheet, and bent, behind it."""
    x, y, z = _axes(t)
    flat = t.node("ShaderNodeCombineXYZ", {0: x, 1: y}).outputs[0]
    before = t.vec("SCALE", flat, t.math("DIVIDE", -1.0, t.math("MAXIMUM", z, 0.15)))
    inside = t.vec("SCALE", flat, t.math("DIVIDE", 1.0, bend))
    left = t.math("SUBTRACT", 1.0, t.vec("DOT_PRODUCT", inside, inside))
    left = t.math("SQRT", t.math("MAXIMUM", left, 0.0225))
    return before, t.vec("SCALE", inside, t.math("DIVIDE", -1.0, left))


def _wave(t, spot, much, speed):
    """Two slow waves across each other, in step for every layer."""
    frame = t.node("GeometryNodeInputSceneTime").outputs["Frame"]
    clock = t.math("MULTIPLY", frame, speed)
    x, y, _ = t.node("ShaderNodeSeparateXYZ", {0: spot}).outputs
    side = t.math("SINE", t.math("ADD", t.math("MULTIPLY", y, 17.0), clock))
    lift = t.math("SINE", t.math("MULTIPLY_ADD", x, 13.0, t.math("MULTIPLY", clock, 0.77)))
    return t.vec("SCALE", t.node("ShaderNodeCombineXYZ", {0: side, 1: lift}).outputs[0], much)


def group(layers, shape):
    """layers: from the bottom up. shape: the picture whose opacity is the opening of the eye, or None."""
    tree = bpy.data.node_groups.new(NAME, "ShaderNodeTree")

    def dial(name, value, low, high):
        socket = tree.interface.new_socket(name, in_out="INPUT", socket_type="NodeSocketFloat")
        socket.default_value, socket.min_value, socket.max_value = value, low, high

    for name, value, low, high in (
        ("深度倍数", 1.0, 0.0, 10.0),
        ("折射", 1.0, 1.0, 3.0),
        ("晃动", 0.0, 0.0, 1.0),
        ("晃动快慢", 0.25, 0.0, 10.0),
        ("视线 左右", 0.0, -1.0, 1.0),
        ("视线 上下", 0.0, -1.0, 1.0),
    ):
        dial(name, value, low, high)
    for one in layers:
        dial(f"{one.name} 深度", one.depth, -2.0, 2.0)
        dial(f"{one.name} 大小", one.size, 0.01, 10.0)
    toon_nodes._socket(tree, "Color", "NodeSocketColor", "OUTPUT")
    tree.interface.new_socket("Alpha", in_out="OUTPUT", socket_type="NodeSocketFloat")
    given = tree.nodes.new("NodeGroupInput").outputs
    t = toon_nodes._Tree(tree)
    uv = t.node("ShaderNodeTexCoord").outputs["UV"]
    spot = t.vec("SUBTRACT", uv, (0.5, 0.5, 0.0))  # from the middle, where layers grow from
    before, behind = (t.vec("SCALE", s, given["深度倍数"]) for s in _slopes(t, given["折射"]))
    gaze = t.node("ShaderNodeCombineXYZ", {0: given["视线 左右"], 1: given["视线 上下"]}).outputs[0]
    inner = t.vec("SUBTRACT", spot, gaze)  # what floats before the eye does not turn with it
    swaying = {}
    wave = _wave(t, spot, given["晃动"], given["晃动快慢"]) if any(x.sways for x in layers) else None

    def picture(image, at, extend):
        node = t.node("ShaderNodeTexImage", {"Vector": at}, image=image, extension=extend)
        return node.outputs

    opening = 1.0 if shape is None else picture(shape, uv, "CLIP")["Alpha"]
    color, cover, clipped = (0.0, 0.0, 0.0, 1.0), 0.0, False
    for k, one in enumerate(layers):
        inside = one.depth >= 0
        if not inside and not clipped:
            cover, clipped = t.math("MULTIPLY", cover, opening), True
        base = inner if inside else spot
        if one.sways:
            if inside not in swaying:
                swaying[inside] = t.vec("ADD", base, wave)
            base = swaying[inside]
        depth = given[f"{one.name} 深度"]
        n = t.node("ShaderNodeVectorMath", operation="MULTIPLY_ADD")
        for index, value in enumerate((behind if inside else before, depth, base)):
            t.put(n.inputs[index], value)
        grown = t.math("DIVIDE", 1.0, given[f"{one.name} 大小"])
        n2 = t.node("ShaderNodeVectorMath", operation="MULTIPLY_ADD")
        for index, value in enumerate((n.outputs[0], grown, (0.5, 0.5, 0.0))):
            t.put(n2.inputs[index], value)
        # The lowest goes on beyond its border, or a gap would open when seen from the side.
        out = picture(one.image, n2.outputs[0], "EXTEND" if k == 0 else "CLIP")
        color = t.mix(out["Alpha"], color, out["Color"], BLENDS[one.blend])
        if one.blend != "正片叠底":
            rest = t.math("SUBTRACT", 1.0, out["Alpha"])
            cover = out["Alpha"] if cover == 0.0 else t.math("MULTIPLY_ADD", cover, rest, out["Alpha"])
    if not clipped:
        cover = t.math("MULTIPLY", cover, opening)
    t.node("NodeGroupOutput", {"Color": color, "Alpha": cover})
    return tree


# --- An eye painted here, for whoever has no pictures yet ---


def _image(name, color, alpha):
    pixels = np.empty((SIDE, SIDE, 4), np.float32)
    pixels[..., :3], pixels[..., 3] = np.clip(color, 0, 1), np.clip(alpha, 0, 1)
    image = bpy.data.images.new(name, SIDE, SIDE, alpha=True)
    image.alpha_mode = "CHANNEL_PACKED"  # colours go on under what is clear, so no border turns dark
    image.pixels.foreach_set(pixels.ravel())
    image.pack()
    return image


def _soft(distance, width=1.6 / SIDE):
    """1 where the distance is below 0, with an even border."""
    return np.clip(0.5 - distance / (2 * width), 0, 1)


def paint_eye(color):
    """(layers, opening) of an eye in one colour, given as screen values."""
    y, x = np.mgrid[0:SIDE, 0:SIDE] / (SIDE - 1) - 0.5
    hue = np.array(color, float)
    deep, light = hue * 0.22, 1 - (1 - hue) * 0.45
    round_ = (np.abs(x / 0.31) ** 2.5 + np.abs(y / 0.4) ** 2.5) ** (1 / 2.5)  # 1 at the border of the iris
    angle, dice = np.arctan2(y + 0.03, x), np.random.default_rng(7)

    up = np.clip((y + 0.36) / 0.62, 0, 1)[..., None] ** 0.8
    iris = _image("眼·底色", light * (1 - up) ** 1.4 + hue * 0.75 * up * (1 - up) * 1.6 + deep * up**1.6, 1.0)

    rays = np.zeros_like(x)
    for at in np.arange(-2.8, -0.34, 0.12) + dice.uniform(-0.03, 0.03, 21):
        start, end, wide = dice.uniform(0.42, 0.58), dice.uniform(0.78, 0.98), dice.uniform(0.025, 0.055)
        along = np.clip((round_ - start) / (end - start), 0, 1)
        off = np.abs(np.angle(np.exp(1j * (angle - at))))
        rays = np.maximum(rays, _soft(off - wide * np.sin(np.pi * along) ** 0.7, 0.006) * (along > 0))
    fibres = _image("眼·光纹", light, rays * 0.55)

    pupil = np.hypot(x / 0.085, (y - 0.01) / 0.125)
    dark = _image("眼·瞳孔", deep * 0.35, _soft((pupil - 1) * 0.1))
    glow = np.exp(-(((x / 0.17) ** 2 + ((y + 0.25) / 0.1) ** 2) ** 1.5))
    lower = _image("眼·反光", light, glow * 0.6)
    lid = np.clip((y - 0.1) / 0.28, 0, 1)
    shade = _image("眼·眼皮影", deep * 0.6, lid * 0.7)
    rim = _image("眼·边", hue * 0.08, _soft((0.93 - round_) * 0.33) * _soft((round_ - 1) * 0.33))

    sparks = np.zeros_like(x)
    for a, b, r in ((0.2, 0.2, 0.016), (0.225, 0.14, 0.011), (-0.2, -0.17, 0.013), (0.17, -0.21, 0.02)):
        sparks = np.maximum(sparks, _soft(np.hypot(x - a, (y - b) * 0.7) - r))
    small = _image("眼·小光", 1 - (1 - light) * 0.5, sparks)
    turned = (x + 0.15) * 0.94 + (y - 0.2) * 0.34, (y - 0.2) * 0.94 - (x + 0.15) * 0.34
    big = _soft((np.hypot(turned[0] / 0.062, turned[1] / 0.08) - 1) * 0.07)
    big = np.maximum(big, _soft(np.hypot(x - 0.13, (y + 0.13)) - 0.03))
    shine = _image("眼·高光", np.ones(3), big)
    layers = [
        Layer("底色", iris, 0.16),
        Layer("瞳孔", dark, 0.24),
        Layer("光纹", fibres, 0.18, "相加", sways=True),
        Layer("反光", lower, 0.1, "相加", sways=True),
        Layer("眼皮影", shade, 0.04),
        Layer("边", rim, 0.0),
        Layer("小光", small, 0.06, sways=True),
        Layer("高光", shine, -0.05, sways=True),
    ]
    return layers, _image("眼·开口", np.zeros(3), _soft((round_ - 0.985) * 0.33))
