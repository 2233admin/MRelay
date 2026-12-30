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
AXES = ("mrelay_eye_u", "mrelay_eye_v")  # on the corners of the mesh
FLIP = "mrelay_eye_flip"  # 1 on the eye that wears the picture mirrored
BLENDS = {"普通": "MIX", "相加": "ADD", "正片叠底": "MULTIPLY"}
SIDE = 512


class Layer:
    """Depth above 0 lies behind the sheet, below 0 it floats before it. sways: its share of the wave.

    level: a light of the room, on the same side of both eyes though one wears the picture mirrored.
    """

    def __init__(self, name, image, depth, blend="普通", size=1.0, sways=0.0, level=False):
        self.name, self.image, self.depth = name, image, depth
        self.blend, self.size, self.sways, self.level = blend, size, sways, level


def lay_axes(mesh, indices):
    """Writes down how the whole of each eye lies, as seen from every corner of it.

    The eye of a game is a bowl. Were every point to go by its own slope, the layers would be bent even from
    the front. Kept against the corner's own tangents, the directions turn with the head on any rig.
    """
    for name in (*AXES, FLIP):
        if name in mesh.attributes:
            mesh.attributes.remove(mesh.attributes[name])
    faces = [p for p in mesh.polygons if p.material_index in indices]
    if not faces or max(len(p.vertices) for p in faces) > 4:
        return False  # there are no tangents for larger faces; every point goes by its own slope
    mesh.calc_tangents()
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for face in faces:
        for vertex in face.vertices:
            parent[find(vertex)] = find(face.vertices[0])
    islands = {}
    for face in faces:
        islands.setdefault(find(face.vertices[0]), []).extend(face.loop_indices)
    count = len(mesh.loops)
    spots, points = np.empty(count * 2), np.empty(len(mesh.vertices) * 3)
    mesh.uv_layers.active.data.foreach_get("uv", spots)
    mesh.vertices.foreach_get("co", points)
    corner = np.empty(count, int)
    mesh.loops.foreach_get("vertex_index", corner)
    spots, points = spots.reshape(-1, 2), points.reshape(-1, 3)[corner]
    out, flip = np.zeros((2, count, 3), np.float32), np.zeros(count, np.float32)
    for loops in islands.values():
        loops = np.array(loops)
        flat = np.c_[spots[loops], np.ones(len(loops))]
        along = np.linalg.lstsq(flat, points[loops], rcond=None)[0][:2]  # how the place runs with the picture
        long = np.linalg.norm(along, axis=1)
        if long.min() < 1e-9:
            continue
        along /= long[:, None]
        faced = sum(np.array(mesh.loops[k].normal) for k in loops)
        flip[loops] = np.cross(*along) @ faced < 0
        for index in loops:
            loop = mesh.loops[index]
            tangent, normal = np.array(loop.tangent), np.array(loop.normal)
            frame = np.stack([tangent, loop.bitangent_sign * np.cross(normal, tangent), normal])
            out[:, index] = along @ frame.T - np.eye(3)[:2]  # nothing where the corner lies as the whole does
    mesh.free_tangents()
    mesh.attributes.new(FLIP, "FLOAT", "CORNER").data.foreach_set("value", flip)
    for name, values in zip(AXES, out, strict=True):
        mesh.attributes.new(name, "FLOAT_VECTOR", "CORNER").data.foreach_set("vector", values.ravel())
    return True


def _axes(t):
    """The way to the viewer, along the picture's width, its height, and out of the sheet."""
    seen = t.node("ShaderNodeNewGeometry").outputs
    # A normal map that points along the picture gives its direction in the world, mirrored pictures as well.
    own = [
        t.node("ShaderNodeNormalMap", {"Color": (*color, 1.0)}).outputs[0]
        for color in ((1.0, 0.5, 0.5), (0.5, 1.0, 0.5))
    ]
    own = [t.vec("DOT_PRODUCT", seen["Incoming"], way) for way in (*own, seen["Normal"])]
    here = t.node("ShaderNodeCombineXYZ", dict(enumerate(own))).outputs[0]
    whole = []
    for name, add in zip(AXES, own, strict=False):
        way = t.node("ShaderNodeAttribute", attribute_name=name).outputs["Vector"]
        whole.append(t.math("ADD", t.vec("DOT_PRODUCT", here, way), add))
    flat = t.node("ShaderNodeCombineXYZ", {0: whole[0], 1: whole[1]}).outputs[0]
    # What is left of a direction of length 1 points out of the sheet.
    rest = t.math("SUBTRACT", 1.0, t.vec("DOT_PRODUCT", flat, flat))
    return flat, t.math("SQRT", t.math("MAXIMUM", rest, 0.0))


def _slopes(t, bend, limit):
    """How far a ray runs sideways for each step in depth: before the sheet, and bent, behind it."""
    flat, z = _axes(t)
    before = t.vec("SCALE", flat, t.math("DIVIDE", -1.0, t.math("MAXIMUM", z, 0.15)))
    inside = t.vec("SCALE", flat, t.math("DIVIDE", 1.0, bend))
    left = t.math("SUBTRACT", 1.0, t.vec("DOT_PRODUCT", inside, inside))
    left = t.math("SQRT", t.math("MAXIMUM", left, 0.0225))
    behind = t.vec("SCALE", inside, t.math("DIVIDE", -1.0, left))
    # Seen from far aside a pupil would slide under the lid. It slows down on its way there instead.
    much = t.math("DIVIDE", t.vec("LENGTH", behind), t.math("MAXIMUM", limit, 1e-4))
    slower = t.math("INVERSE_SQRT", t.math("MULTIPLY_ADD", much, much, 1.0))
    slower = t.math("MAXIMUM", slower, t.math("LESS_THAN", limit, 1e-4))
    return before, t.vec("SCALE", behind, slower)


def _wave(t, spot, much, speed):
    """Bent rings that run across the eye: a light keeps its place, its border trembles."""
    frame = t.node("GeometryNodeInputSceneTime").outputs["Frame"]
    clock = t.math("MULTIPLY", frame, speed)
    ways = []
    for turn, away in ((1.0, (0.13, 0.0, 0.31)), (-0.77, (0.41, 0.0, 2.7))):
        # Rings about Y go by X and Z alone; the second ones run along the height.
        x, y, _ = t.node("ShaderNodeSeparateXYZ", {0: spot}).outputs
        a, b = (y, x) if ways else (x, y)
        at = t.node("ShaderNodeCombineXYZ", {0: a, 1: b, 2: t.math("MULTIPLY", b, 0.6)}).outputs[0]
        ring = t.node(
            "ShaderNodeTexWave",
            {
                "Vector": t.vec("ADD", at, away),
                "Scale": 1.5,
                "Distortion": 3.4,
                "Detail": 0.0,
                "Phase Offset": t.math("MULTIPLY", clock, turn),
            },
            wave_type="RINGS",
            rings_direction="Y",
        )
        ways.append(t.math("MULTIPLY_ADD", ring.outputs[1], 2.0, -1.0))
    return t.vec("SCALE", t.node("ShaderNodeCombineXYZ", {0: ways[0], 1: ways[1]}).outputs[0], much), clock


def _glitter(t, at, wave, clock):
    """Light that has gone through the water and dances on the lower half of the iris."""
    deep = t.node("ShaderNodeCombineXYZ", {2: t.math("MULTIPLY", clock, 0.12)}).outputs[0]
    at = t.vec("ADD", at, wave)
    wide = t.vec("MULTIPLY", at, (1.0, 0.75, 1.0))
    cells = t.node(
        "ShaderNodeTexVoronoi",
        {"Vector": t.vec("ADD", wide, deep), "Scale": 6.5},
        feature="DISTANCE_TO_EDGE",
        voronoi_dimensions="3D",
    ).outputs["Distance"]
    line = t.math("MAXIMUM", t.math("SUBTRACT", 1.0, t.math("DIVIDE", cells, 0.3)), 0.0)
    # A net of even lines would look like cracks: most of it is left out, and what stays comes and goes.
    drift = t.node("ShaderNodeTexNoise", {"Vector": t.vec("ADD", wide, deep), "Scale": 5.0, "Detail": 0.0})
    some = t.node(
        "ShaderNodeMapRange", {0: drift.outputs[0], 1: 0.42, 2: 0.7}, interpolation_type="SMOOTHSTEP"
    )
    line = t.math("MULTIPLY", line, some.outputs[0])
    _, y, _ = t.node("ShaderNodeSeparateXYZ", {0: at}).outputs
    low = t.node("ShaderNodeMapRange", {0: y, 1: 0.02, 2: -0.3}, interpolation_type="SMOOTHSTEP").outputs[0]
    return t.math("MULTIPLY", t.math("POWER", line, 1.5), low)


def group(layers, shape, glitter=False):
    """layers: from the bottom up. shape: the picture whose opacity is the opening of the eye, or None.

    glitter: light dances in the iris.
    """
    tree = bpy.data.node_groups.new(NAME, "ShaderNodeTree")

    def dial(name, value, low, high):
        socket = tree.interface.new_socket(name, in_out="INPUT", socket_type="NodeSocketFloat")
        socket.default_value, socket.min_value, socket.max_value = value, low, high

    for name, value, low, high in (
        ("深度倍数", 1.0, 0.0, 10.0),
        ("折射", 1.0, 1.0, 3.0),
        ("最多错开", 0.0, 0.0, 10.0),
        ("晃动", 0.0, 0.0, 1.0),
        ("晃动快慢", 0.25, 0.0, 10.0),
        ("视线 左右", 0.0, -1.0, 1.0),
        ("视线 上下", 0.0, -1.0, 1.0),
    ):
        dial(name, value, low, high)
    if glitter:
        dial("水光", 1.0, 0.0, 10.0)
    for one in layers:
        dial(f"{one.name} 深度", one.depth, -2.0, 2.0)
        dial(f"{one.name} 大小", one.size, 0.01, 10.0)
        if one.sways:
            dial(f"{one.name} 晃动", one.sways, 0.0, 10.0)
    toon_nodes._socket(tree, "Color", "NodeSocketColor", "OUTPUT")
    tree.interface.new_socket("Alpha", in_out="OUTPUT", socket_type="NodeSocketFloat")
    given = tree.nodes.new("NodeGroupInput").outputs
    t = toon_nodes._Tree(tree)
    uv = t.node("ShaderNodeTexCoord").outputs["UV"]
    spot = t.vec("SUBTRACT", uv, (0.5, 0.5, 0.0))  # from the middle, where layers grow from
    before, behind = (
        t.vec("SCALE", s, given["深度倍数"]) for s in _slopes(t, given["折射"], given["最多错开"])
    )
    gaze = t.node("ShaderNodeCombineXYZ", {0: given["视线 左右"], 1: given["视线 上下"]}).outputs[0]
    inner = t.vec("SUBTRACT", spot, gaze)  # what floats before the eye does not turn with it
    wave = clock = None
    if glitter or any(x.sways for x in layers):
        wave, clock = _wave(t, spot, given["晃动"], given["晃动快慢"])

    def picture(image, at, extend):
        node = t.node("ShaderNodeTexImage", {"Vector": at}, image=image, extension=extend)
        return node.outputs

    opening = 1.0 if shape is None else picture(shape, uv, "CLIP")["Alpha"]
    color, cover = None, 0.0

    def lit(color):
        at = t.node("ShaderNodeVectorMath", operation="MULTIPLY_ADD")
        for index, value in enumerate((behind, (0.05, 0.05, 0.05), inner)):
            t.put(at.inputs[index], value)
        light = t.math("MULTIPLY", _glitter(t, at.outputs[0], wave, clock), given["水光"])
        # The iris lights up in its own colour first, white only where the light is strongest.
        shine = t.vec("ADD", t.vec("SCALE", color, 1.3), (0.16, 0.18, 0.2))
        return t.vec("ADD", color, t.vec("SCALE", shine, t.math("MULTIPLY", light, opening)))

    for k, one in enumerate(layers):
        inside = one.depth >= 0
        if glitter and not inside:  # lights that float before the eye stay as they are
            color, glitter = lit(color), False
        base = inner if inside else spot
        if one.sways:
            n = t.node("ShaderNodeVectorMath", operation="MULTIPLY_ADD")
            for index, value in enumerate((wave, given[f"{one.name} 晃动"], base)):
                t.put(n.inputs[index], value)
            base = n.outputs[0]
        if one.depth == 0 and not one.sways:
            base = spot  # what is painted on the eye stays where it is
        depth = given[f"{one.name} 深度"]
        n = t.node("ShaderNodeVectorMath", operation="MULTIPLY_ADD")
        for index, value in enumerate((behind if inside else before, depth, base)):
            t.put(n.inputs[index], value)
        at = n.outputs[0]
        if one.level:
            side = t.node("ShaderNodeAttribute", attribute_name=FLIP).outputs["Factor"]
            side = t.node(
                "ShaderNodeCombineXYZ", {0: t.math("MULTIPLY_ADD", side, -2.0, 1.0), 1: 1.0}
            ).outputs[0]
            at = t.vec("MULTIPLY", at, side)
        grown = t.math("DIVIDE", 1.0, given[f"{one.name} 大小"])
        n2 = t.node("ShaderNodeVectorMath", operation="MULTIPLY_ADD")
        for index, value in enumerate((at, grown, (0.5, 0.5, 0.0))):
            t.put(n2.inputs[index], value)
        # The lowest goes on beyond its border, or a gap would open when seen from the side.
        out = picture(one.image, n2.outputs[0], "EXTEND" if k == 0 else "CLIP")
        there = out["Alpha"]
        if one.depth > 0 and shape is not None:  # only what lies deeper is seen through the opening
            there = t.math("MULTIPLY", there, opening)
        if color is None:
            color, cover = out["Color"], there
            continue
        color = t.mix(there, color, out["Color"], BLENDS[one.blend])
        if one.blend != "正片叠底":
            rest = t.math("SUBTRACT", 1.0, there)
            cover = t.math("MULTIPLY_ADD", cover, rest, there)
    if glitter:
        color = lit(color)
    t.node("NodeGroupOutput", {"Color": color, "Alpha": cover})
    return tree


# --- One picture of a whole iris, taken apart ---


def _blurred(values, size):
    """Gaussian blur, `size` in pixels."""
    high, wide = values.shape[:2]
    y, x = np.fft.fftfreq(high)[:, None], np.fft.rfftfreq(wide)[None]
    fall = np.exp(-2 * (np.pi * size) ** 2 * (x**2 + y**2))
    fall = fall.reshape(*fall.shape, *(1,) * (values.ndim - 2))
    return np.fft.irfft2(np.fft.rfft2(values, axes=(0, 1)) * fall, s=(high, wide), axes=(0, 1))


def _sampled(pixels, x, y):
    """The colours at places between the pixels."""
    high, wide = pixels.shape[:2]
    x, y = np.clip(x * wide - 0.5, 0, wide - 1.001), np.clip(y * high - 0.5, 0, high - 1.001)
    a, b = x.astype(int), y.astype(int)
    u, v = (x - a)[..., None], (y - b)[..., None]
    low = pixels[b, a] * (1 - u) + pixels[b, a + 1] * u
    return low * (1 - v) + (pixels[b + 1, a] * (1 - u) + pixels[b + 1, a + 1] * u) * v


def split(image, iris, pupil, highlight=0.0):
    """(layers, opening) out of one picture that has all of an eye in it.

    iris: middle and radius, pupil: middle and half its width and height, in parts of the picture. The hole
    behind the pupil is filled with what is around it. From the front the layers give the picture again.
    """
    wide, high = image.size
    pixels = np.empty(wide * high * 4, np.float32)
    image.pixels.foreach_get(pixels)
    whole = pixels.reshape(high, wide, 4)[..., :3].astype(float)
    y, x = np.mgrid[0:high, 0:wide]
    x, y = (x + 0.5) / wide, (y + 0.5) / high
    (cx, cy, radius), (px, py, half, tall) = iris, pupil
    soft = 2.0 / wide
    out = np.hypot(x - cx, y - cy)
    disc = _soft(out - radius * 0.985, soft)
    hole = np.hypot((x - px) / half, (y - py) / tall)  # 1 at the border of the pupil

    # Behind the pupil: every direction goes on inwards as it is just outside.
    grow = np.where(hole < 1.3, 1.3 / np.maximum(hole, 1e-3), 1.0)[..., None]
    near = _sampled(whole, px + (x - px) * grow[..., 0], py + (y - py) * grow[..., 0])
    near = np.where(grow > 1, near, whole)
    # Beyond the iris: the border goes on outwards, for the layer below is seen past its own edge.
    back = np.minimum(1.0, radius * 0.9 / np.maximum(out, 1e-6))
    near = np.where((back < 1)[..., None], _sampled(near, cx + (x - cx) * back, cy + (y - cy) * back), near)
    ground = _blurred(near, 0.022 * wide)

    ring = _soft(radius * 0.86 - out, radius * 0.05) * disc
    dark = _soft((hole - 1.12) * min(half, tall), min(half, tall) * 0.12)
    # Marks that stand out from the ground, at full strength where they are clear.
    marks = np.clip(np.abs(near - ground).max(-1) * 9 - 0.25, 0, 1)
    marks = np.clip(_blurred(marks, 0.0025 * wide) * 1.4, 0, 1) * _soft(1.05 - hole, 0.06) * disc

    def made(part, color, alpha):
        return _image(f"{image.name}·{part}", color, alpha, image.colorspace_settings.name)

    layers = [
        Layer("原图", made("原图", whole, 1.0), 0.0),
        Layer("底色", made("底色", ground, 1.0), 0.1),
        Layer("瞳孔", made("瞳孔", whole, dark), 0.15),
        Layer("光纹", made("光纹", near, marks), 0.07, sways=0.35),
        Layer("外圈", made("外圈", whole, ring), 0.0),
    ]
    if highlight > 0:
        a, b = (x - cx) / radius, (y - cy) / radius
        turned = (a + 0.42) * 0.94 + (b - 0.42) * 0.34, (b - 0.42) * 0.94 - (a + 0.42) * 0.34
        shine = _soft((np.hypot(turned[0] / 0.17, turned[1] / 0.23) - 1) * 0.2 * radius, soft)
        shine = np.maximum(shine, _soft((np.hypot(a - 0.4, b + 0.36) - 0.075) * radius, soft))
        layers.append(
            Layer("高光", made("高光", np.ones(3), shine * highlight), -0.05, sways=1.0, level=True)
        )
    return layers, made("开口", np.zeros(3), disc)


# --- An eye painted here, for whoever has no pictures yet ---


def _image(name, color, alpha, space="sRGB"):
    high, wide = next((np.shape(v)[:2] for v in (alpha, color) if np.ndim(v) > 1), (SIDE, SIDE))
    pixels = np.empty((high, wide, 4), np.float32)
    pixels[..., :3], pixels[..., 3] = np.clip(color, 0, 1), np.clip(alpha, 0, 1)
    image = bpy.data.images.new(name, wide, high, alpha=True)
    image.colorspace_settings.name = space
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
        Layer("光纹", fibres, 0.18, "相加", sways=1.0),
        Layer("反光", lower, 0.1, "相加", sways=1.0),
        Layer("眼皮影", shade, 0.04),
        Layer("边", rim, 0.0),
        Layer("小光", small, 0.06, sways=1.0),
        Layer("高光", shine, -0.05, sways=1.0),
    ]
    return layers, _image("眼·开口", np.zeros(3), _soft((round_ - 0.985) * 0.33))
