# SPDX-License-Identifier: GPL-3.0-only
"""Node groups of the toon pipeline: key light, core shader, shells and the post chain."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import bpy
from mathutils import Color

from . import film as film_nodes
from . import shader_nodes, toon_shaders

LIGHT = "MRelay NPR 主光"
WORLD_COLOR = "MRelay 环境色"
LAMP_GROUPS = "mrelay_light_groups"  # on a lamp: the groups it lights, one bit each; none is everything
METAL = "MRelay 金属"
CORE = "MRelay NPR 着色"
THROUGH = "MRelay 透刘海"
FUR = "MRelay 毛发壳层"
OUTLINE = "MRelay 描边"
POST = "MRelay NPR 后处理"
THROUGH_ATTR = "mrelay_through"
SEEN_ATTR = "mrelay_through_seen"
HULL_ATTR = "mrelay_hull"  # 1 on the hull of the line
VEIL_ATTR = "mrelay_through_veil"  # how solid the hair in front is painted: 1 lets nothing through
SHELL_ATTR = "mrelay_shell"
LINE_ATTR = "mrelay_line"  # the colour of the line at each point, taken from the picture under it
WEIGHT = "描边粗细"  # vertex group or attribute the user paints: 1 is full width, 0 no line
VERSION = 1
SKY_MEAN = 1.3  # what the light from above comes to on a figure as a whole; see Sky Light
HATCH = (0.6, 0.5, 0.62)  # across the hatching lines, in object space
CORE_VERSION = 14  # materials on an older core are moved over by toon_apply

# The knobs of real metal, after the lobes of Pixar's PxrSurface: a wide lobe under the sharp one, a grain
# that stretches the shine, a clear coat on top. The rest is wear.
_METAL = (
    ("Wide", 0.3, 0.0, 1.0),
    ("Grain", 0.0, -1.0, 1.0),
    ("Brushed", 0.0, 0.0, 1.0),
    ("Flakes", 0.0, 0.0, 1.0),
    ("Coat", 0.0, 0.0, 1.0),
    ("Worn", 0.0, 0.0, 1.0),
    ("Film", 0.0, 0.0, 1000.0),
    ("Studio", 0.6, 0.0, 2.0),
    ("Scale", 40.0, 0.0, 10000.0),
)
_FLOATS = (
    ("Threshold", 0.5, 0.0, 1.0),
    ("Softness", 0.03, 0.001, 0.5),
    ("Deep Shade", 0.25, 0.0, 1.0),
    ("Deep Step", 0.3, 0.0, 1.0),
    ("Wobble", 0.0, 0.0, 1.0),
    ("Wobble Scale", 8.0, 0.0, 1000.0),
    ("Hatch", 0.0, 0.0, 1.0),
    ("Hatch Scale", 60.0, 0.0, 10000.0),
    ("Contact", 0.0, 0.0, 1.0),
    ("Contact Distance", 0.05, 0.0, 100.0),
    ("Cast Shadow", 1.0, 0.0, 1.0),
    ("Edge Glow", 0.0, 0.0, 1.0),
    ("Specular", 0.0, 0.0, 4.0),
    ("Specular Size", 0.3, 0.0, 1.0),
    ("Hair Ring", 0.0, 0.0, 4.0),
    ("Ring Width", 0.12, 0.0, 1.0),
    ("Metal", 0.0, 0.0, 1.0),
    ("Rim", 0.25, 0.0, 4.0),
    ("Rim Width", 0.25, 0.0, 1.0),
    ("Rim Reach", 0.0, 0.0, 100.0),
    ("Reflection", 0.0, 0.0, 1.0),
    ("Roughness", 0.3, 0.0, 1.0),
    ("Round", 0.0, 0.0, 1.0),
    ("Flat", 0.0, 0.0, 1.0),
    ("Fill", 1.0, 0.0, 10.0),
    ("Strand Shine", 0.0, 0.0, 4.0),
    ("Strand Width", 0.12, 0.01, 1.0),
    ("Sheen", 0.0, 0.0, 1.0),
    ("Edge Light", 0.0, 0.0, 4.0),
    ("Matcap Strength", 0.0, 0.0, 1.0),
    ("Face Map Use", 0.0, 0.0, 1.0),
    ("Face Map", 0.5, 0.0, 1.0),
    ("Face Map Flipped", 0.5, 0.0, 1.0),
    ("Face Map Mirrored", 0.0, 0.0, 1.0),
    ("Lit Gain", 1.0, 0.0, 4.0),
    ("Keep Hue", 0.0, 0.0, 1.0),
    ("Shade Table Use", 0.0, 0.0, 1.0),
    ("Ramp Use", 0.0, 0.0, 1.0),
    ("Ramp Alpha", 0.0, 0.0, 1.0),
    ("Occlusion", 1.0, 0.0, 1.0),
    ("Shine Mask", 1.0, 0.0, 1.0),
    ("Strand UV", 0.0, -1.0, 1.0),
    ("Line Map", 0.0, 0.0, 1.0),
    ("Line Map Use", 0.0, 0.0, 1.0),
    ("Shine Shift", 0.0, -1.0, 1.0),
    ("Second Shift", 0.2, -1.0, 1.0),
    ("Shine Fade", 0.0, 0.0, 1.0),
    ("Second Gap", 0.0, 0.0, 1.0),
    ("Shine Ramp Use", 0.0, 0.0, 1.0),
    ("Strand Lines", 0.0, 0.0, 1.0),
    ("Line Scale", 90.0, 0.0, 1000.0),
    ("Strand Detail", 0.0, 0.0, 1.0),
    ("Strand Scale", 40.0, 0.0, 1000.0),
    ("Eye Shade", 0.0, 0.0, 1.0),
    ("Eye Glow", 0.0, 0.0, 4.0),
    ("Eye Height", 1.0, 0.0001, 1000.0),
    ("Clear", 0.0, 0.0, 1.0),
    ("Iridescence", 0.0, 0.0, 1.0),
    ("Iridescence Scale", 1.5, 0.0, 20.0),
    ("Scatter", 0.0, 0.0, 0.5),
    ("World Tint", 0.0, 0.0, 1.0),
    ("Sky Shade", 0.0, 0.0, 1.0),
    ("Shade Gain", 1.0, 0.0, 4.0),
    ("Metal Range", 0.0, 0.0, 1.0),
    ("Metal Shine", 0.0, 0.0, 1.0),
    ("Metal Real", 0.0, 0.0, 1.0),
    *((f"Metal {name}", default, low, high) for name, default, low, high in _METAL),
    ("Self Shadow", 1.0, 0.0, 1.0),
    ("Near Shadow", 0.0, 0.0, 1.0),
    ("Near Shadow Length", 0.02, 0.0, 100.0),
    ("Light Group", 0.0, 0.0, 20.0),
    ("Face Shape", 0.0, 0.0, 1.0),
    ("Eye Level", -0.1, -1.0, 1.0),
    ("Sky Light", 0.0, 0.0, 1.0),
    ("Shade Form", 0.0, 0.0, 1.0),
    ("Shadow Fringe", 0.0, 0.0, 1000.0),
    ("Shadow Rough", 0.0, 0.0, 1.0),
    ("Shade Wash", 0.0, 0.0, 1.0),
    ("Thin", 0.0, 0.0, 1.0),
    ("Head Follow", 0.0, 0.0, 1.0),
    ("Alpha", 1.0, 0.0, 1.0),
    ("Through Alpha", 0.45, 0.0, 1.0),
    ("Fur Density", 60.0, 1.0, 2000.0),
)


def scene_color(color):
    """A linear Rec.709 colour as the working space of this file holds it."""
    return (*Color(color[:3]).from_rec709_linear_to_scene_linear(), 1.0)


class _Tree:
    """Short spellings for wiring a tree: every helper returns the output socket."""

    def __init__(self, tree):
        self.tree = tree

    def node(self, kind, inputs=(), **attrs):
        n = self.tree.nodes.new(kind)
        for key, value in attrs.items():
            setattr(n, key, value)
        for key, value in dict(inputs).items():
            self.put(n.inputs[key], value)
        return n

    def put(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def math(self, op, *args, clamp=False):
        return self.node("ShaderNodeMath", enumerate(args), operation=op, use_clamp=clamp).outputs[0]

    def vec(self, op, *args):
        n = self.node("ShaderNodeVectorMath", operation=op)
        for i, value in enumerate(args):
            self.put(n.inputs["Scale"] if op == "SCALE" and i == 1 else n.inputs[i], value)
        return n.outputs["Value" if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE") else "Vector"]

    def step(self, value, low, high):
        n = self.node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        for key, v in (("Value", value), ("From Min", low), ("From Max", high)):
            self.put(n.inputs[key], v)
        return n.outputs[0]

    def turn(self, value, kind, source, target):
        return self.node(
            "ShaderNodeVectorTransform",
            {"Vector": value},
            vector_type=kind,
            convert_from=source,
            convert_to=target,
        ).outputs[0]

    def either(self, which, a, b):
        """Vector a, or b where which is 1."""
        n = self.node("ShaderNodeMix", data_type="VECTOR")
        for k, v in ((0, which), (4, a), (5, b)):
            self.put(n.inputs[k], v)
        return n.outputs[1]

    def headward(self, i, value):
        """A direction of the resting head in the world: by the object, or by the head bone if it follows."""
        still = self.turn(value, "NORMAL", "OBJECT", "WORLD")
        turned = self.node(
            "ShaderNodeVectorRotate", {"Vector": value, "Rotation": i["Head Turn"]}, rotation_type="EULER_XYZ"
        ).outputs[0]
        return self.either(i["Head Follow"], still, turned)

    def mix(self, factor, a, b, blend="MIX"):
        n = self.node("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        for i, v in ((0, factor), (6, a), (7, b)):
            if isinstance(v, tuple):  # written in Rec.709; Blender converts it if the space changes later
                v = scene_color(v)
            self.put(n.inputs[i], v)
        return n.outputs[2]


def _group(name, kind, version=VERSION):
    """The current group of that name, or a new empty one. An older version is left to its users."""
    found = bpy.data.node_groups.get(name)
    if found is not None and found.get("mrelay_npr") == version:
        return found, False
    if found is not None:
        found.name = name + " 旧"
    group = bpy.data.node_groups.new(name, kind)
    group["mrelay_npr"] = version
    return group, True


def _socket(group, name, kind, direction="INPUT", default=None, low=None, high=None):
    s = group.interface.new_socket(name, in_out=direction, socket_type=kind)
    if low is not None:
        s.min_value, s.max_value = low, high
    if default is not None:
        s.default_value = default


def light_group(sun):
    """Direction, colour and strength of the key light, driven by the sun object itself."""
    group, new = _group(LIGHT, "ShaderNodeTree")
    if new:
        _socket(group, "Direction", "NodeSocketVector", "OUTPUT")
        _socket(group, "Color", "NodeSocketColor", "OUTPUT")
        _socket(group, "Key", "NodeSocketFloat", "OUTPUT")
        t = _Tree(group)
        aim = t.node("ShaderNodeCombineXYZ", name="aim")
        color = t.node("ShaderNodeCombineColor", name="color")
        key = t.node("ShaderNodeValue", name="key")
        out = t.node("NodeGroupOutput")
        t.put(out.inputs["Direction"], t.vec("NORMALIZE", aim.outputs[0]))
        t.put(out.inputs["Color"], color.outputs[0])
        t.put(out.inputs["Key"], key.outputs[0])

    def drive(socket, target, path, expression="v"):
        socket.driver_remove("default_value")
        driver = socket.driver_add("default_value").driver
        driver.type = "SCRIPTED"
        var = driver.variables.new()
        var.name = "v"
        var.type = "SINGLE_PROP"
        var.targets[0].id = target
        var.targets[0].data_path = path
        driver.expression = expression

    nodes = group.nodes
    for i in range(3):  # driver paths index the matrix column first
        drive(nodes["aim"].inputs[i], sun, f"matrix_world[2][{i}]")
        drive(nodes["color"].inputs[i], sun, f"data.color[{i}]")
    drive(nodes["key"].outputs[0], sun, "data.energy", f"max(v * (1 - off), 0.001) / {math.pi:.6f}")
    off = (
        nodes["key"]
        .outputs[0]
        .id_data.animation_data.drivers.find(nodes["key"].outputs[0].path_from_id("default_value"))
        .driver.variables.new()
    )
    off.name = "off"
    off.targets[0].id, off.targets[0].data_path = sun, "hide_render"
    return group


def _metal_key(t, i):
    """1 where the picture shows the picked metal colour: one texture often holds cloth and gold alike."""

    def pure(color):
        parts = t.node("ShaderNodeSeparateColor", {0: color}).outputs
        most = t.math("MAXIMUM", t.math("MAXIMUM", parts[0], parts[1]), parts[2])
        return t.vec("SCALE", color, t.math("DIVIDE", 1.0, t.math("MAXIMUM", most, 0.02)))

    off = t.vec("DISTANCE", pure(i["Base Color"]), pure(i["Metal Color"]))
    near = t.math("SUBTRACT", 1.0, t.step(off, t.math("MULTIPLY", i["Metal Range"], 0.7), i["Metal Range"]))
    return t.math("MULTIPLY", near, t.math("GREATER_THAN", i["Metal Range"], 0.0))


def _patterns(t, i, s, away, base):
    """What lies on the base colour itself: strands, the depth of an eye, a film that turns with the view."""
    # Strands run down from the crown, so they are the same all along one meridian of the head.
    line = t.vec("NORMALIZE", t.vec("MULTIPLY", s.from_head, (1, 1, 0)))
    # Where locks are unwrapped along their length, across the picture is across the strands.
    s.by_uv = t.math("ABSOLUTE", i["Strand UV"])
    unwrapped = t.math("GREATER_THAN", s.by_uv, 0.5)
    across = t.vec("MULTIPLY", t.node("ShaderNodeTexCoord").outputs["UV"], (6.0, 0.02, 0.0))
    line = t.either(unwrapped, line, across)
    streak = t.node(
        "ShaderNodeTexNoise", {"Vector": line, "Scale": i["Strand Scale"], "Detail": 3.0}
    ).outputs[0]
    # Below the crown locks curl away from the meridians, where the pattern would swirl.
    crown = t.step(t.node("ShaderNodeSeparateXYZ", {0: s.from_head}).outputs[2], -0.35, 0.25)
    crown = t.math("MAXIMUM", crown, unwrapped)
    streak = t.math("MULTIPLY", t.math("SUBTRACT", streak, 0.5), crown)
    s.streak = t.math("MULTIPLY", streak, i["Strand Detail"])
    pen = t.node("ShaderNodeTexNoise", {"Vector": line, "Scale": i["Line Scale"], "Detail": 0.0}).outputs[0]
    pen = t.math("MULTIPLY", t.step(pen, 0.56, 0.64), crown)
    s.bars = t.node("ShaderNodeMix", data_type="FLOAT")
    for k, v in ((0, i["Line Map Use"]), (2, pen), (3, i["Line Map"])):
        t.put(s.bars.inputs[k], v)
    s.bars = s.bars.outputs[0]
    base = t.vec("SCALE", base, t.math("ADD", 1.0, s.streak))

    # An iris lies deep: the lid shades its top, and light gathers at the bottom.
    height = t.node("ShaderNodeSeparateXYZ", {0: t.vec("SUBTRACT", s.coords, i["Head Center"])}).outputs[2]
    height = t.math("MULTIPLY_ADD", t.math("DIVIDE", height, i["Eye Height"]), 1.0, 0.5)
    lid = t.math("MULTIPLY", t.step(height, 0.45, 0.95), i["Eye Shade"])
    base = t.mix(lid, base, t.mix(1.0, base, (0.25, 0.2, 0.35, 1), "MULTIPLY"))
    pool = t.math("MULTIPLY", t.math("SUBTRACT", 1.0, t.step(height, 0.1, 0.6)), i["Eye Glow"])
    base = t.vec("SCALE", base, t.math("ADD", 1.0, pool))

    phase = t.math("MULTIPLY", away, i["Iridescence Scale"])
    waves = [t.math("MULTIPLY_ADD", t.math("ADD", phase, k / 3), math.tau, 0.0) for k in range(3)]
    waves = [t.math("MULTIPLY_ADD", t.math("COSINE", w), 0.45, 0.5) for w in waves]
    film = t.node("ShaderNodeCombineColor", dict(enumerate(waves))).outputs[0]
    return t.mix(i["Iridescence"], base, film)


def _surface(t, i):
    """What a surface point is before any light is asked: directions, tones, creases, rim."""
    s = SimpleNamespace()
    # Where the point was before bones and shape keys moved it, so patterns stay on the skin.
    rest = t.node("ShaderNodeAttribute", attribute_name="rest_position").outputs
    s.coords = t.either(rest["Alpha"], t.node("ShaderNodeTexCoord").outputs["Object"], rest["Vector"])
    place = t.node("ShaderNodeNewGeometry").outputs
    s.view, s.place = place["Incoming"], place["Position"]
    s.normal = t.vec("NORMALIZE", i["Normal"])

    # Face: normals of a ball round the head and a flatter light, so nose and cheeks cast no dirty shading.
    s.from_head = t.vec("NORMALIZE", t.vec("SUBTRACT", s.coords, i["Head Center"]))
    ball = t.headward(i, s.from_head)
    ball = t.vec("SCALE", t.vec("NORMALIZE", ball), i["Round"])
    own = t.vec("SCALE", s.normal, t.math("SUBTRACT", 1.0, i["Round"]))
    s.smooth = t.vec("NORMALIZE", t.vec("ADD", own, ball))

    # Hatching lies in the shade only. It hangs on the object, so it does not swim when the camera moves.
    away = t.math("SUBTRACT", 1.0, t.vec("DOT_PRODUCT", s.normal, s.view))
    # Stockings and velvet: another colour towards the edge, where one looks through more thread.
    veil = t.math("MULTIPLY", t.math("POWER", t.math("MAXIMUM", away, 0.0), 2.0), i["Sheen"])
    base = _patterns(t, i, s, away, i["Base Color"])
    s.base = t.mix(veil, base, i["Sheen Color"])
    s.is_metal = t.math("MAXIMUM", i["Metal"], _metal_key(t, i))
    stripe = t.math("FRACT", t.math("MULTIPLY", t.vec("DOT_PRODUCT", s.coords, HATCH), i["Hatch Scale"]))
    stripe = t.math("ABSOLUTE", t.math("MULTIPLY_ADD", stripe, 2.0, -1.0))
    stripe = t.math("MULTIPLY", t.step(stripe, 0.55, 0.7), i["Hatch"])

    world = t.mix(i["World Tint"], (1, 1, 1, 1), i["World Color"])
    tint = t.mix(1.0, i["Shade Tint"], world, "MULTIPLY")
    dark = shader_nodes.draw(
        t,
        toon_shaders.SHADE,
        base=s.base,
        raw=i["Base Color"],
        tint=tint,
        keep=i["Keep Hue"],
        table=i["Shade Table"],
        use=i["Shade Table Use"],
    )
    # Shade is lit by the sky: what looks up is lighter than what looks down.
    above = t.math("ADD", t.node("ShaderNodeSeparateXYZ", {0: s.normal}).outputs[2], 0.15, clamp=True)
    above = t.math("MULTIPLY", t.math("MULTIPLY_ADD", above, 0.85, -0.13), i["Sky Shade"])
    above = t.math("MULTIPLY", t.math("ADD", above, 1.0), i["Shade Gain"])
    light = t.vec("SCALE", i["Shade Light"], above)
    dark = {name: t.vec("MULTIPLY", color, light) for name, color in dark.items()}
    s.shade = t.mix(stripe, dark["shade"], dark["deep"])
    s.deeper = t.mix(
        i["Deep Shade"], s.shade, t.mix(stripe, dark["deep"], t.mix(1.0, dark["deep"], tint, "MULTIPLY"))
    )
    form = shader_nodes.draw(
        t,
        toon_shaders.FORM,
        base=s.base,
        normal=s.normal,
        view=s.view,
        ramp=shader_nodes.ramp(i["Ramp"]),
        alpha=i["Ramp Alpha"],
        open=i["Occlusion"],
    )
    soft = t.vec("MULTIPLY", form["color"], light)
    form = t.math("MULTIPLY", form["amount"], i["Shade Form"])
    s.shade, s.deeper = t.mix(form, s.shade, soft), t.mix(form, s.deeper, soft)
    s.shade, s.deeper = (
        shader_nodes.draw(
            t,
            toon_shaders.WASH,
            shade=c,
            air=i["Film Shade"],
            bounce=i["Film Bounce"],
            normal=s.smooth,
            wash=i["Shade Wash"],
        )["Result"]
        for c in (s.shade, s.deeper)
    )
    # So is what the key light reaches: the crown of the head over the tips of the hair, the shoulder over
    # the sleeve. 1 on average, so Lit Gain keeps its meaning.
    top = t.math("ADD", t.node("ShaderNodeSeparateXYZ", {0: s.normal}).outputs[2], 0.15, clamp=True)
    top = t.math("MULTIPLY_ADD", top, 1.5 / SKY_MEAN, 0.5 / SKY_MEAN - 1.0)
    s.sky_gain = t.math("MULTIPLY", i["Lit Gain"], t.math("MULTIPLY_ADD", top, i["Sky Light"], 1.0))
    s.warm = t.mix(1.0, s.base, (1.0, 0.5, 0.38, 1), "MULTIPLY")
    s.pale = t.mix(0.5, s.base, (1, 1, 1, 1))

    # Metal: a hard sky and ground, giving way to the real surroundings as Reflection goes up.
    mirrored = t.vec("REFLECT", t.vec("SCALE", s.view, -1.0), s.normal)
    sky = t.step(t.node("ShaderNodeSeparateXYZ", {0: mirrored}).outputs[2], -0.12, 0.3)
    sky = t.mix(sky, (0.22, 0.2, 0.28, 1), (1.45, 1.45, 1.5, 1))
    # With a shine from every lamp the metal itself is dark: the bright spots are the lamps.
    sky = t.vec("SCALE", sky, t.math("SUBTRACT", 1.0, t.math("MULTIPLY", i["Metal Shine"], 0.8)))
    # One reflection picture for the whole character; its middle grey leaves the metal as it is.
    sky = t.mix(i["Matcap Strength"], sky, t.vec("SCALE", i["Matcap"], 2.0))
    # Bare metal has no colour but what it mirrors: grey steel under a blue sky is blue.
    sky = t.mix(1.0, sky, i["World Color"], "MULTIPLY")
    metal = t.mix(1.0, s.base, sky, "MULTIPLY")
    s.metal = t.vec("SCALE", metal, t.math("SUBTRACT", 1.0, t.math("MULTIPLY", i["Reflection"], 0.6)))
    # Real metal has no colour of its own to light: it only mirrors, and metal_group does that.
    s.real = t.math("MULTIPLY", s.is_metal, i["Metal Real"])
    drawn = t.math("SUBTRACT", 1.0, i["Metal Real"])
    s.metal = t.vec("SCALE", s.metal, drawn)
    s.dull = t.mix(1.0, s.metal, tint, "MULTIPLY")

    # Metal told by its colour shines although the cloth on the same picture does not.
    keyed = _metal_key(t, i)
    wet, rough = (t.node("ShaderNodeMix", data_type="FLOAT") for _ in range(2))
    for n, own, polished in (
        (wet, i["Reflection"], t.math("MAXIMUM", i["Reflection"], 0.6)),
        (rough, i["Roughness"], t.math("MINIMUM", i["Roughness"], 0.3)),
    ):
        for k, v in ((0, keyed), (2, own), (3, polished)):
            t.put(n.inputs[k], v)
    s.wet, s.rough = wet.outputs[0], rough.outputs[0]

    noise = t.node("ShaderNodeTexNoise", {"Vector": s.coords, "Scale": i["Wobble Scale"]}).outputs[0]
    s.wobble = t.math("MULTIPLY", t.math("SUBTRACT", noise, 0.5), i["Wobble"])
    creases = t.node("ShaderNodeAmbientOcclusion", {"Distance": i["Contact Distance"]}).outputs["AO"]
    creases = t.math("MULTIPLY", t.step(t.math("SUBTRACT", 1.0, creases), 0.25, 0.5), i["Contact"])
    s.open = t.math("SUBTRACT", 1.0, creases)
    # The same looked at from inside tells where the surface bends away: worn or lit edges.
    ridge = t.node(
        "ShaderNodeAmbientOcclusion", {"Distance": i["Contact Distance"]}, inside=True, only_local=True
    ).outputs["AO"]
    s.ridge = t.math("MULTIPLY", t.step(ridge, 0.35, 0.6), i["Edge Light"])

    # Rim of one width all round: a step sideways in the picture, is there still something just behind?
    sideways = t.vec("MULTIPLY", t.turn(s.normal, "NORMAL", "WORLD", "CAMERA"), (1.0, 1.0, 0.0))
    sideways = t.turn(t.vec("NORMALIZE", sideways), "VECTOR", "CAMERA", "WORLD")
    reach = i["Rim Reach"]
    start = t.vec("ADD", place["Position"], t.vec("SCALE", sideways, reach))
    start = t.vec("ADD", start, t.vec("SCALE", s.view, t.math("MULTIPLY", reach, 8.0)))
    hit = t.node(
        "ShaderNodeRaycast",
        {
            "Position": start,
            "Direction": t.vec("SCALE", s.view, -1.0),
            "Length": t.math("MULTIPLY", reach, 14.0),
        },
    ).outputs["Is Hit"]
    begin = t.math("SUBTRACT", 1.0, i["Rim Width"])
    slope = t.step(away, begin, t.math("ADD", begin, 0.08))
    even = t.node("ShaderNodeMix", data_type="FLOAT")
    for k, v in ((0, t.math("GREATER_THAN", reach, 0.0)), (2, slope), (3, t.math("SUBTRACT", 1.0, hit))):
        t.put(even.inputs[k], v)
    s.rim = t.math("MULTIPLY", even.outputs[0], i["Rim"])

    # Hair: strands running down the head.
    up = s.up = t.headward(i, (0, 0, 1))
    s.right, s.front = (t.headward(i, v) for v in ((1, 0, 0), (0, -1, 0)))
    # Shine may have a normal of its own, with the grooves between strands; the shading stays calm.
    own = t.math("GREATER_THAN", t.vec("LENGTH", i["Shine Normal"]), 0.5)
    s.shine_normal = t.vec("NORMALIZE", t.either(own, s.normal, i["Shine Normal"]))
    down = t.node("ShaderNodeNormalMap", {"Color": (0.5, 1.0, 0.5, 1.0)}).outputs[0]
    s.strand = shader_nodes.draw(
        t,
        toon_shaders.STRAND,
        normal=s.shine_normal,
        up=up,
        along=t.vec("SCALE", down, t.math("SIGN", i["Strand UV"])),
        by_uv=s.by_uv,
    )["Result"]
    around = t.vec("MULTIPLY", t.vec("NORMALIZE", s.coords), (1, 1, 0))
    jag = t.node("ShaderNodeTexNoise", {"Vector": around, "Scale": 14.0}).outputs[0]
    s.jag = t.math("MULTIPLY", t.math("SUBTRACT", jag, 0.5), 0.25)
    # Only on the crown: flared ends face the same way and would shine too.
    s.crown = t.step(t.node("ShaderNodeSeparateXYZ", {0: s.from_head}).outputs[2], 0.1, 0.35)
    return s


def _floor(t, i, s, color):
    """The darkest the key light can leave a point. Shown with no light at all; lights only add to it."""
    low = t.vec("MINIMUM", s.deeper, t.mix(1.0, s.base, color, "MULTIPLY"))
    low = t.vec("MINIMUM", low, t.mix(i["Edge Glow"], low, s.warm))
    # A ramp and pen lines may take a channel below the shade; what they leave comes back with the light.
    room = t.math("SUBTRACT", 1.0, t.math("MULTIPLY", i["Ramp Use"], 0.7))
    lines = t.math("SUBTRACT", 1.0, t.math("MULTIPLY", i["Strand Lines"], s.bars))
    low = t.vec("SCALE", low, t.math("MULTIPLY", room, lines))
    return t.mix(s.is_metal, low, s.dull)


def _traced(t, i, s, aim):
    """How much of the key light arrives, by rays through the real scene. For Cycles: it keeps no shadow map.

    The hull of the line and the copy of the eyes throw no shadow: a ray that meets one goes on.
    """
    start, dark = t.vec("ADD", s.place, t.vec("SCALE", s.normal, 0.0005)), 0.0
    going = 1.0  # a ray that met nothing has no place to go on from
    # What the object throws on itself fades by Self Shadow, and the ray goes on to look for others.
    faint = t.math("SUBTRACT", 1.0, i["Self Shadow"])
    for _ in range(6):
        ray = t.node("ShaderNodeRaycast", {"Position": start, "Direction": aim, "Length": 10000.0})
        for name in (HULL_ATTR, THROUGH_ATTR):
            ray.sample_attribute_items.new("FLOAT", name)
            ray.inputs[name].default_value = name
        ghost = t.math("MAXIMUM", ray.outputs[HULL_ATTR], ray.outputs[THROUGH_ATTR])
        hit = t.math("MULTIPLY", ray.outputs["Is Hit"], going)
        ghost = t.math("GREATER_THAN", ghost, 0.5)
        light = t.math("MAXIMUM", ghost, t.math("MULTIPLY", ray.outputs["Self Hit"], faint))
        dark = t.math("MAXIMUM", dark, t.math("MULTIPLY", hit, t.math("SUBTRACT", 1.0, light)))
        going = t.math("MULTIPLY", hit, t.math("GREATER_THAN", light, 0.0))
        start = t.vec("ADD", ray.outputs["Hit Position"], t.vec("SCALE", aim, 0.0005))
    return t.math("SUBTRACT", 1.0, dark)


def _painted_shadow(t, i, s):
    """How much of this light arrives past other things, and how near the edge of their shadow this is.

    The shadow is looked up a little beside the point: by a noise, so the edge runs as if brushed, and all
    round it at the width of the fringe, which finds the edge from the lit side.
    """

    def arrives(at):
        light = t.node("ShaderNodeShadowRaycast", {"Position": at}).outputs[0]
        return t.node("ShaderNodeRGBToBW", {0: light}).outputs[0]

    wide, face = i["Shadow Fringe"], t.node("ShaderNodeNewGeometry").outputs["True Normal"]
    grain = t.vec("SCALE", s.place, t.math("DIVIDE", 1.0, t.math("MAXIMUM", wide, 0.00001)))
    noise = t.node("ShaderNodeTexNoise", {"Vector": grain, "Scale": 1.3, "Detail": 4.0, "Roughness": 0.65})
    push = t.vec("SUBTRACT", noise.outputs["Color"], (0.5, 0.5, 0.5))
    push = t.vec("SUBTRACT", push, t.vec("SCALE", face, t.vec("DOT_PRODUCT", push, face)))
    push = t.vec("SCALE", push, t.math("MULTIPLY", t.math("MULTIPLY", wide, 1.6), i["Shadow Rough"]))
    centre = t.vec("ADD", s.place, push)
    first = t.vec("NORMALIZE", t.vec("CROSS_PRODUCT", face, (0.123, 0.456, 0.881)))
    second = t.vec("CROSS_PRODUCT", face, first)
    # Off the face by a hair, or a bent one would shade itself.
    lifted = t.vec("ADD", centre, t.vec("SCALE", face, t.math("MULTIPLY", wide, 0.06)))
    total = 0.0
    for k in range(6):
        turn = k * math.pi / 3
        way = t.vec("ADD", t.vec("SCALE", first, math.cos(turn)), t.vec("SCALE", second, math.sin(turn)))
        reach = t.math("MULTIPLY", wide, 1.0 if k % 2 else 0.6)
        total = t.math("ADD", total, arrives(t.vec("ADD", lifted, t.vec("SCALE", way, reach))))
    dark = t.math("SUBTRACT", 1.0, t.math("DIVIDE", total, 6.0))
    # One look in six that finds shade is a thread of it, from a lip or a seam: that has no edge to paint.
    return arrives(centre), t.math("MULTIPLY", t.step(dark, 0.18, 0.33), t.math("GREATER_THAN", wide, 0.0))


def _each_light(t, i, s, aim, floor, keep, key=None):
    """Runs once per light: every lamp has its own hard edge, its own traced shadow and its own shine.

    The key light swaps shade for lit colour. The others add theirs on top, by how strongly they arrive.
    key: works that one light out by itself, for Cycles, which has no nodes that run once per light.
    """
    lamp = key or t.node("ShaderNodeLightInfo").outputs
    toward = aim if key else t.node("ShaderNodeLightEvaluation").outputs["Direction"]
    # A surface facing the lamp squarely gets all there is: strength without the angle.
    arrives = 0.0 if key else t.node("ShaderNodeLightEvaluation", {"Normal": toward}).outputs["Factor"]
    # Never more than full light: a lamp held close would burn the colour out.
    # The spot on metal is a mirror picture of the lamp, and a mirror does not stop at white.
    whole = t.math("MULTIPLY", arrives, 0.0 if key else lamp["Power"])
    whole = t.math("MULTIPLY", t.math("MINIMUM", whole, 20.0), i["Fill"])
    arrives = t.math("MINIMUM", whole, i["Fill"])
    # A lamp kept for some groups leaves the others alone: bit n of its number is group n + 1.
    kept = t.node("ShaderNodeAttribute", attribute_type="LIGHT", attribute_name=LAMP_GROUPS).outputs["Factor"]
    bit = t.math("POWER", 2.0, t.math("SUBTRACT", i["Light Group"], 1.0))
    mine = t.math("MODULO", t.math("FLOOR", t.math("DIVIDE", t.math("ADD", kept, 0.5), bit)), 2.0)
    mine = t.math(
        "MULTIPLY", t.math("GREATER_THAN", mine, 0.5), t.math("GREATER_THAN", i["Light Group"], 0.5)
    )
    mine = t.math("MAXIMUM", mine, t.math("LESS_THAN", kept, 0.5))
    if key:
        mine = 1.0
    arrives, whole = (t.math("MULTIPLY", light, mine) for light in (arrives, whole))
    is_key = t.math("GREATER_THAN", t.vec("DOT_PRODUCT", toward, aim), 0.99999)

    squash = t.math("SUBTRACT", 1.0, t.math("MULTIPLY", i["Round"], 0.7))
    flat = t.node("ShaderNodeCombineXYZ", {0: 1.0, 1: 1.0, 2: squash}).outputs[0]
    low_aim = t.vec("NORMALIZE", t.vec("MULTIPLY", toward, flat))
    half = t.math("MULTIPLY_ADD", t.vec("DOT_PRODUCT", s.smooth, low_aim), 0.5, 0.5)
    # Petals, leaves and paper let the light through: lit from behind they are as bright as from the front.
    through = t.math("MULTIPLY", t.math("SUBTRACT", 1.0, half), i["Thin"])
    half = t.math("MAXIMUM", half, through)
    # A painted face: the map says how far round the light may go before a point falls into shade.
    flat_light = t.vec("SUBTRACT", toward, t.vec("SCALE", s.up, t.vec("DOT_PRODUCT", toward, s.up)))
    flat_light = t.vec("NORMALIZE", flat_light)
    side = t.node("ShaderNodeMix", data_type="FLOAT")
    left = t.math("GREATER_THAN", t.vec("DOT_PRODUCT", flat_light, s.right), 0.0)
    drawn_for = t.math("ABSOLUTE", t.math("SUBTRACT", left, i["Face Map Mirrored"]))
    for k, v in ((0, drawn_for), (2, i["Face Map Flipped"]), (3, i["Face Map"])):
        t.put(side.inputs[k], v)
    ahead = t.vec("DOT_PRODUCT", flat_light, s.front)
    painted = shader_nodes.draw(t, toon_shaders.FACE, painted=side.outputs[0], ahead=ahead)["Result"]
    # Without a map, a shape every face has in common: see DRAWN_FACE.
    drawn = shader_nodes.draw(t, toon_shaders.DRAWN_FACE, point=s.from_head, left=left, eyes=i["Eye Level"])[
        "Result"
    ]
    drawn = shader_nodes.draw(t, toon_shaders.FACE, painted=drawn, ahead=ahead)["Result"]
    pick = t.node("ShaderNodeMix", data_type="FLOAT")
    for k, v in ((0, i["Face Shape"]), (2, half), (3, drawn)):
        t.put(pick.inputs[k], v)
    half = pick.outputs[0]
    pick = t.node("ShaderNodeMix", data_type="FLOAT")
    for k, v in ((0, i["Face Map Use"]), (2, half), (3, painted)):
        t.put(pick.inputs[k], v)
    half = t.math("ADD", pick.outputs[0], s.wobble)
    if key:
        reached = _traced(t, i, s, aim)
    else:
        reached, near_edge = _painted_shadow(t, i, s)
    # The blur round its own shadow would stay behind as a faint line: ask for more of the light to be gone.
    slack = t.math("MULTIPLY", t.math("SUBTRACT", 1.0, i["Self Shadow"]), 0.3)
    blocked = t.step(reached, t.math("SUBTRACT", 0.35, slack), t.math("SUBTRACT", 0.65, slack))
    blocked = t.math("SUBTRACT", 1.0, blocked)
    if key:
        blocked = t.math("SUBTRACT", 1.0, reached)  # the rays know whose shadow it is
    else:
        # What the object throws on itself, told apart from what others throw on it. The shadow map does not
        # say who threw it: where both do, both fade.
        own = t.node("ShaderNodeRaycast", {"Direction": toward, "Length": 1000.0}, only_local=True)
        own = t.math("MULTIPLY", own.outputs["Is Hit"], t.math("SUBTRACT", 1.0, i["Self Shadow"]))
        blocked = t.math("MULTIPLY", blocked, t.math("SUBTRACT", 1.0, own))
    # Lids, bangs and collars lie so close that the shadow map loses them: look for those directly.
    near = t.node("ShaderNodeRaycast", {"Direction": toward, "Length": i["Near Shadow Length"]})
    own = t.math("MULTIPLY", near.outputs["Self Hit"], t.math("SUBTRACT", 1.0, i["Self Shadow"]))
    near = t.math("MULTIPLY", near.outputs["Is Hit"], t.math("SUBTRACT", 1.0, own))
    # On its own: a face may leave out the broad shadow of the hair and keep the thin one under the bangs.
    blocked = t.math("MULTIPLY", i["Cast Shadow"], blocked)
    # A crown of blossom would shade itself to one dark lump: through thin things most of the light goes on.
    blocked = t.math("MULTIPLY", blocked, t.math("MULTIPLY_ADD", i["Thin"], -0.7, 1.0))
    cast = t.math("SUBTRACT", 1.0, t.math("MAXIMUM", blocked, t.math("MULTIPLY", near, i["Near Shadow"])))

    low = t.math("SUBTRACT", i["Threshold"], i["Softness"])
    high = t.math("ADD", i["Threshold"], i["Softness"])
    gate = t.math("MINIMUM", t.math("MULTIPLY", cast, s.open), i["Occlusion"])
    lit = t.math("MULTIPLY", t.step(half, low, high), gate)
    deep = t.step(half, t.math("SUBTRACT", low, i["Deep Step"]), t.math("SUBTRACT", high, i["Deep Step"]))
    deep = t.math("MULTIPLY", deep, s.open)

    lamp_base = t.mix(1.0, s.base, lamp["Color"], "MULTIPLY")
    band = shader_nodes.draw(
        t,
        toon_shaders.BAND,
        ramp=shader_nodes.ramp(i["Ramp"]),
        use=i["Ramp Use"],
        alpha=i["Ramp Alpha"],
        at=t.math("ADD", half, t.math("SUBTRACT", 0.5, i["Threshold"])),
        gate=gate,
        cast=cast,
        lit=lit,
        lit_color=lamp_base,
        gain=s.sky_gain,
        shade=t.mix(deep, s.deeper, s.shade),
    )
    color, lit = band["color"], band["reached"]
    if not key:
        # Beside a thrown shadow the light is already half gone: a warm, deeper strip on the lit side.
        near_edge = t.math("MULTIPLY", t.math("MULTIPLY", near_edge, i["Cast Shadow"]), is_key)
        strip = t.mix(1.0, color, i["Fringe Color"], "MULTIPLY")
        color = t.mix(t.math("MULTIPLY", near_edge, lit), color, strip)
    # Light bleeding through skin: a warm band only where light turns into shade.
    band = t.math("MULTIPLY", lit, t.math("SUBTRACT", 1.0, lit))
    color = t.mix(t.math("MULTIPLY", band, t.math("MULTIPLY", i["Edge Glow"], 4.0)), color, s.warm)
    # Skin again: red travels further into the shade than the edge itself.
    far = t.step(half, t.math("SUBTRACT", low, i["Scatter"]), high)
    far = t.math("MULTIPLY", t.math("MULTIPLY", far, t.math("SUBTRACT", 1.0, far)), 1.2)
    far = t.math("MULTIPLY", far, t.math("GREATER_THAN", i["Scatter"], 0.0))
    color = t.mix(far, color, s.warm)
    color = t.mix(s.is_metal, color, t.mix(lit, s.dull, s.metal))

    halfway = t.vec("NORMALIZE", t.vec("ADD", toward, s.view))
    hair = shader_nodes.draw(
        t,
        toon_shaders.HAIR,
        normal=s.shine_normal,
        strand=s.strand,
        mask=i["Shine Mask"],
        halfway=halfway,
        view=s.view,
        up=s.up,
        streak=s.streak,
        bars=s.bars,
        width=i["Strand Width"],
        shift=i["Shine Shift"],
        shift2=i["Second Shift"],
        fade=i["Shine Fade"],
        gap=i["Second Gap"],
        lines=i["Strand Lines"],
        ramp=shader_nodes.ramp(i["Shine Ramp"]),
        use=i["Shine Ramp Use"],
        pale=s.pale,
        base=s.base,
        tint=i["Shine Color"],
        tint2=i["Second Color"],
    )
    color = t.vec("SCALE", color, t.math("SUBTRACT", 1.0, hair["dark"]))
    color = t.vec("SUBTRACT", color, floor)

    edge = t.math("SUBTRACT", 1.0, t.math("MULTIPLY", i["Specular Size"], 0.15))
    gloss = t.step(t.vec("DOT_PRODUCT", s.normal, halfway), edge, t.math("ADD", edge, 0.01))
    gloss = t.math("MULTIPLY", t.math("MULTIPLY", gloss, i["Specular"]), lit)
    # Metal answers every lamp with a spot as sharp as it is polished, in its own colour.
    # The spot leans towards the viewer, so a button or buckle shines under any light, not only from one side.
    polish = t.math("MULTIPLY", s.is_metal, i["Metal Shine"])
    level = t.vec("NORMALIZE", t.vec("MULTIPLY", s.view, (1.0, 1.0, 0.0)))
    leaning = t.vec("ADD", t.vec("SCALE", s.view, 3.0), t.vec("SCALE", level, 2.0))
    leaning = t.vec("NORMALIZE", t.vec("ADD", toward, leaning))
    gloss = t.math("MULTIPLY", gloss, t.math("SUBTRACT", 1.0, polish))
    spot = shader_nodes.draw(
        t, toon_shaders.METAL, normal=s.normal, halfway=leaning, view=s.view, rough=s.rough
    )["Result"]
    drawn = t.math("SUBTRACT", 1.0, s.real)
    gloss = t.math("MULTIPLY", gloss, drawn)
    spot = t.vec(
        "SCALE",
        lamp_base,
        t.math("MULTIPLY", t.math("MULTIPLY", spot, polish), t.math("MULTIPLY", lit, drawn)),
    )
    # The ring sits where strands turn square to the half vector.
    off = t.math("ABSOLUTE", t.math("ADD", t.vec("DOT_PRODUCT", s.strand, halfway), s.jag))
    ring = t.math("SUBTRACT", 1.0, t.step(off, t.math("MULTIPLY", i["Ring Width"], 0.7), i["Ring Width"]))
    ring = t.math("MULTIPLY", t.math("MULTIPLY", ring, s.crown), i["Hair Ring"])
    ring = t.math("MULTIPLY", ring, t.math("MULTIPLY_ADD", lit, 0.8, 0.2), clamp=True)
    strands = t.vec("SCALE", hair["shine"], t.math("MULTIPLY", i["Strand Shine"], lit))
    strands = t.vec("ADD", strands, t.vec("SCALE", s.pale, t.math("MULTIPLY", s.ridge, lit)))
    rim = t.math("MULTIPLY", s.rim, t.math("MULTIPLY_ADD", lit, 0.75, 0.25), clamp=True)
    rim = t.math("SUBTRACT", rim, t.math("MULTIPLY", s.rim, 0.25, clamp=True))
    shine = t.vec("ADD", t.vec("SCALE", s.pale, ring), t.vec("SCALE", s.pale, rim))
    shine = t.vec("ADD", shine, t.vec("SCALE", lamp["Color"], t.math("MINIMUM", gloss, 1.0)))
    shine = t.vec("ADD", t.vec("ADD", shine, strands), spot)

    # Second lights live in the shade. On top of the key they would bleach the colour.
    room = t.step(t.vec("DOT_PRODUCT", s.smooth, aim), -0.1, 0.1)
    room = t.math("SUBTRACT", 1.0, t.math("MULTIPLY", room, 0.8))
    # Metal has no diffuse: a second lamp shows on it as a spot and never as a flat coat of paint.
    room = t.math("MULTIPLY", room, t.math("SUBTRACT", 1.0, t.math("MAXIMUM", polish, s.real)))
    other = t.vec("SCALE", lamp_base, t.math("MULTIPLY", t.math("MULTIPLY", lit, arrives), room))
    glint = t.math("ADD", t.math("MULTIPLY", s.rim, lit), gloss)
    glint = t.vec("SCALE", lamp["Color"], glint)
    glint = t.vec("ADD", glint, t.vec("MULTIPLY", strands, lamp["Color"]))
    glint = t.vec("ADD", t.vec("SCALE", glint, arrives), t.vec("SCALE", spot, whole))
    keep = t.math("MULTIPLY", keep, mine)  # a lamp kept for others adds nothing at all here
    if key:
        # Nothing runs per light here, so ask whether the sun is on. Its Key is never quite 0.
        keep = t.math("MULTIPLY", keep, t.math("GREATER_THAN", key["Key"], 0.0004))
        return t.node(
            "ShaderNodeEmission", {"Color": t.vec("SCALE", t.vec("ADD", color, shine), keep)}
        ).outputs[0]
    return t.node(
        "ShaderNodeLightAccumulation",
        {
            "Diffuse Light": t.vec("SCALE", t.mix(is_key, other, color), keep),
            "Diffuse Color": (1, 1, 1, 1),
            "Glossy Light": t.vec("SCALE", t.mix(is_key, glint, shine), keep),
            "Glossy Color": (1, 1, 1, 1),
        },
    ).outputs[0]


def _see_through(t, i, s):
    """How much shows of the eyes' copy in front of the bangs: see-through and without a shadow of its own."""
    through = t.math(
        "GREATER_THAN", t.node("ShaderNodeAttribute", attribute_name=THROUGH_ATTR).outputs["Factor"], 0.5
    )
    shadow = t.node("ShaderNodeLightPath").outputs["Is Shadow Ray"]
    seen = t.step(t.node("ShaderNodeAttribute", attribute_name=SEEN_ATTR).outputs["Factor"], 0.4, 0.6)
    # A screen door, not a blend: the white, iris and shine of one ray show or hide together, or each layer
    # would fade the one in front of it. The jitter of the render samples evens the pattern out.
    # The pattern hangs on the ray, not on the pixel, for that jitter to reach it.
    spot = t.node("ShaderNodeSeparateXYZ", {0: t.node("ShaderNodeTexCoord").outputs["Camera"]}).outputs
    ray = t.turn(s.view, "VECTOR", "WORLD", "CAMERA")
    sideways = t.vec("LENGTH", t.vec("MULTIPLY", ray, (1.0, 1.0, 0.0)))
    # Rays of an orthographic camera all run straight ahead: there the place itself tells them apart.
    depth = t.node("ShaderNodeMix", data_type="FLOAT")
    for k, v in ((0, t.math("LESS_THAN", sideways, 0.00001)), (2, spot[2]), (3, 1.0)):
        t.put(depth.inputs[k], v)
    place = t.math("MULTIPLY_ADD", spot[0], 10007.0, t.math("MULTIPLY", spot[1], 8111.0))
    door = t.math("FRACT", t.math("DIVIDE", place, depth.outputs[0]))
    bare = t.math("SUBTRACT", 1.0, t.node("ShaderNodeAttribute", attribute_name=VEIL_ATTR).outputs["Factor"])
    # Gone once the head is seen from the side, where eyes in front of the hair look wrong.
    facing = t.step(t.vec("DOT_PRODUCT", s.view, s.front), 0.09, 0.5)
    door = t.math("LESS_THAN", door, t.math("MULTIPLY", t.math("MULTIPLY", i["Through Alpha"], bare), facing))
    ghost = t.math("MULTIPLY", t.math("MULTIPLY", door, seen), t.math("SUBTRACT", 1.0, shadow))
    return t.math("SUBTRACT", 1.0, t.math("MULTIPLY", through, t.math("SUBTRACT", 1.0, ghost)))


def metal_group():
    """Real metal by itself: no diffuse at all, light only from its shine. Any material may use it."""
    group, new = _group(METAL, "ShaderNodeTree")
    if not new:
        return group
    _socket(group, "Color", "NodeSocketColor", default=(1.0, 0.766, 0.336, 1))
    _socket(group, "Edge Color", "NodeSocketColor", default=(1, 1, 1, 1))
    _socket(group, "Roughness", "NodeSocketFloat", default=0.2, low=0.0, high=1.0)
    for name, default, low, high in _METAL:
        _socket(group, name, "NodeSocketFloat", default=default, low=low, high=high)
    for name in ("Normal", "Grain Direction", "Coordinates"):
        _socket(group, name, "NodeSocketVector")
        group.interface.items_tree[name].hide_value = True
    _socket(group, "Shader", "NodeSocketShader", "OUTPUT")

    t = _Tree(group)
    i = t.node("NodeGroupInput").outputs
    here = t.node("ShaderNodeNewGeometry").outputs
    given = [t.math("GREATER_THAN", t.vec("LENGTH", i[n]), 0.00001) for n in ("Normal", "Grain Direction")]
    normal = t.vec("NORMALIZE", t.either(given[0], here["Normal"], i["Normal"]))
    along = t.vec("NORMALIZE", t.either(given[1], here["Tangent"], i["Grain Direction"]))
    given = t.math("GREATER_THAN", t.vec("LENGTH", i["Coordinates"]), 0.00001)
    at = t.either(given, t.node("ShaderNodeTexCoord").outputs["Object"], i["Coordinates"])

    # Brushing: scratches run up and down the object, so the noise is squeezed flat that way.
    flat = t.vec("MULTIPLY", at, (1.0, 1.0, 0.02))
    fine = t.math("MULTIPLY", i["Scale"], 4.0)
    lines = t.node("ShaderNodeTexNoise", {"Vector": flat, "Scale": fine, "Detail": 3.0}).outputs[0]
    lines = t.math("MULTIPLY", t.math("SUBTRACT", lines, 0.5), i["Brushed"])
    # Wear: dull, darker patches.
    patch = t.node(
        "ShaderNodeTexNoise", {"Vector": at, "Scale": t.math("MULTIPLY", i["Scale"], 0.08), "Detail": 6.0}
    )
    worn = t.math("MULTIPLY", t.step(patch.outputs[0], 0.48, 0.62), i["Worn"])
    color = t.mix(
        t.math("MULTIPLY", worn, 0.75), i["Color"], t.mix(1.0, i["Color"], (0.3, 0.22, 0.17, 1), "MULTIPLY")
    )
    color = t.vec("SCALE", color, t.math("MULTIPLY_ADD", lines, 1.8, 1.0))
    seen = t.vec("DOT_PRODUCT", normal, here["Incoming"])
    film = shader_nodes.draw(t, toon_shaders.FILM, film=i["Film"], facing=seen)["Result"]
    color = t.vec("MULTIPLY", color, film)
    rough = t.math("ADD", i["Roughness"], t.math("MULTIPLY", lines, 0.5))
    rough = t.math("MAXIMUM", t.math("MULTIPLY_ADD", worn, 0.35, rough, clamp=True), 0.02)

    def lobe(normal, rough):
        given = {
            "Base Color": color,
            "Edge Tint": i["Edge Color"],
            "Roughness": rough,
            "Anisotropy": i["Grain"],
            "Normal": normal,
            "Tangent": along,
        }
        return t.node("ShaderNodeBsdfMetallic", given, fresnel_type="F82").outputs[0]

    dull = t.math("MULTIPLY_ADD", rough, 1.6, 0.22, clamp=True)
    metal = t.node(
        "ShaderNodeMixShader",
        {0: t.math("MULTIPLY", i["Wide"], 0.6), 1: lobe(normal, rough), 2: lobe(normal, dull)},
    ).outputs[0]
    # Flakes under the lacquer: small mirrors, each tilted its own way.
    cells = t.node(
        "ShaderNodeTexVoronoi", {"Vector": at, "Scale": t.math("MULTIPLY", i["Scale"], 5.0)}
    ).outputs["Color"]
    tilt = t.vec("SCALE", t.vec("SUBTRACT", cells, (0.5, 0.5, 0.5)), t.math("MULTIPLY", i["Flakes"], 0.9))
    tilted = t.vec("NORMALIZE", t.vec("ADD", normal, tilt))
    metal = t.node(
        "ShaderNodeMixShader", {0: t.math("MULTIPLY", i["Flakes"], 0.5), 1: metal, 2: lobe(tilted, 0.15)}
    ).outputs[0]

    def studio(normal, rough):
        mirrored = t.vec("REFLECT", t.vec("SCALE", here["Incoming"], -1.0), normal)
        given = {"mirrored": mirrored, "view": here["Incoming"], "normal": normal, "rough": rough}
        light = shader_nodes.draw(t, toon_shaders.STUDIO, **given)["Result"]
        return t.math("MULTIPLY", light, i["Studio"])

    room = t.node("ShaderNodeMix", data_type="FLOAT")
    for k, v in ((0, i["Flakes"]), (2, studio(normal, rough)), (3, studio(tilted, 0.1))):
        t.put(room.inputs[k], v)
    facing = t.math("SUBTRACT", 1.0, t.vec("DOT_PRODUCT", normal, here["Incoming"]), clamp=True)
    edge = t.mix(t.math("POWER", facing, 5.0), color, i["Edge Color"])
    room = t.node("ShaderNodeEmission", {"Color": edge, "Strength": room.outputs[0]}).outputs[0]
    metal = t.node("ShaderNodeAddShader", {0: metal, 1: room}).outputs[0]

    # The clear coat: a thin layer that mirrors more at the rim and hides what is under it by as much.
    coat = t.math("MULTIPLY_ADD", t.math("POWER", facing, 5.0), 0.95, 0.05)
    coat = t.math("MULTIPLY", coat, i["Coat"])
    gloss = t.node(
        "ShaderNodeBsdfAnisotropic", {"Color": (1, 1, 1, 1), "Roughness": 0.03, "Normal": normal}
    ).outputs[0]
    shown = t.node("ShaderNodeEmission", {"Color": (1, 1, 1, 1), "Strength": studio(normal, 0.03)}).outputs[0]
    gloss = t.node("ShaderNodeAddShader", {0: gloss, 1: shown}).outputs[0]
    metal = t.node("ShaderNodeMixShader", {0: coat, 1: metal, 2: gloss}).outputs[0]
    t.put(t.node("NodeGroupOutput").inputs[0], metal)
    return group


def core_group():
    group, new = _group(CORE, "ShaderNodeTree", CORE_VERSION)
    if not new:
        return group
    _socket(group, "Base Color", "NodeSocketColor", default=(0.8, 0.8, 0.8, 1))
    _socket(group, "Shade Tint", "NodeSocketColor", default=(0.62, 0.58, 0.74, 1))
    _socket(group, "Normal", "NodeSocketVector")
    _socket(group, "Shine Normal", "NodeSocketVector")
    _socket(group, "Head Center", "NodeSocketVector")
    _socket(group, "Head Turn", "NodeSocketVector")
    _socket(group, "Emission", "NodeSocketColor", default=(0, 0, 0, 1))
    _socket(group, "Metal Color", "NodeSocketColor", default=(0.8, 0.5, 0.2, 1))
    _socket(group, "Shade Light", "NodeSocketColor", default=(1, 1, 1, 1))
    _socket(group, "Metal Edge", "NodeSocketColor", default=(1, 1, 1, 1))
    _socket(group, "World Color", "NodeSocketColor", default=(1, 1, 1, 1))
    _socket(group, "Film Shade", "NodeSocketColor", default=(1, 1, 1, 1))
    _socket(group, "Fringe Color", "NodeSocketColor", default=(0.7, 0.2, 0.1, 1))
    _socket(group, "Film Bounce", "NodeSocketColor", default=(1, 1, 1, 1))
    _socket(group, "Sheen Color", "NodeSocketColor", default=(1, 1, 1, 1))
    _socket(group, "Matcap", "NodeSocketColor", default=(0.5, 0.5, 0.5, 1))
    _socket(group, "Shade Table", "NodeSocketColor", default=(0.5, 0.5, 0.5, 1))
    _socket(group, "Shine Color", "NodeSocketColor", default=(1, 1, 1, 1))
    _socket(group, "Second Color", "NodeSocketColor", default=(1, 1, 1, 1))
    _socket(group, "Ramp", "NodeSocketClosure")
    _socket(group, "Shine Ramp", "NodeSocketClosure")
    for name, default, low, high in _FLOATS:
        _socket(group, name, "NodeSocketFloat", default=default, low=low, high=high)
    _socket(group, "Shader", "NodeSocketShader", "OUTPUT")
    _socket(group, "Traced", "NodeSocketShader", "OUTPUT")

    t = _Tree(group)
    i = t.node("NodeGroupInput").outputs
    key = t.node("ShaderNodeGroup", node_tree=bpy.data.node_groups[LIGHT]).outputs
    s = _surface(t, i)

    # Fur shells: strands thin out towards the tip and are darker at the root.
    shell = t.node("ShaderNodeAttribute", attribute_name=SHELL_ATTR).outputs["Factor"]
    is_shell = t.math("GREATER_THAN", shell, 0.0)
    cells = t.node("ShaderNodeTexVoronoi", {"Vector": s.coords, "Scale": i["Fur Density"]}).outputs[
        "Distance"
    ]
    strands = t.math("LESS_THAN", cells, t.math("MULTIPLY", t.math("SUBTRACT", 1.02, shell), 0.55))
    fur = t.math("SUBTRACT", 1.0, t.math("MULTIPLY", is_shell, t.math("SUBTRACT", 1.0, strands)))
    dark = t.math("MULTIPLY", t.math("MULTIPLY", is_shell, t.math("SUBTRACT", 1.0, shell)), 0.35)

    s.rim, s.ridge = (
        t.math("MULTIPLY", light, t.math("SUBTRACT", 1.0, s.real)) for light in (s.rim, s.ridge)
    )
    floor = _floor(t, i, s, key["Color"])
    keep = t.math("MULTIPLY", t.math("SUBTRACT", 1.0, i["Flat"]), t.math("SUBTRACT", 1.0, dark))
    lights = _each_light(t, i, s, key["Direction"], floor, keep)
    color = t.vec("ADD", floor, t.vec("SCALE", s.pale, t.math("MULTIPLY", s.rim, 0.25, clamp=True)))
    color = t.mix(dark, t.mix(i["Flat"], color, s.base), s.shade)
    color = t.mix(1.0, color, i["Emission"], "ADD")
    glow = t.node("ShaderNodeEmission", {"Color": color}).outputs[0]

    # The surroundings and lamps as a real mirror would show them.
    # Metal with a shine from the lamps keeps a dark ground: a pale room would wash it out.
    wet = t.math("SUBTRACT", 1.0, t.math("MULTIPLY", t.math("MULTIPLY", s.is_metal, i["Metal Shine"]), 0.65))
    mirror = t.mix(s.is_metal, (0.04, 0.04, 0.04, 1), s.base)
    mirror = t.vec("SCALE", mirror, t.math("MULTIPLY", s.wet, wet))
    mirror = t.node(
        "ShaderNodeBsdfAnisotropic", {"Color": mirror, "Roughness": s.rough, "Normal": s.normal}
    ).outputs[0]
    knobs = {name: i[f"Metal {name}"] for name, *_ in _METAL}
    knobs |= {"Color": s.base, "Edge Color": i["Metal Edge"], "Roughness": s.rough, "Normal": s.normal}
    knobs |= {"Grain Direction": s.strand, "Coordinates": s.coords}
    real = t.node("ShaderNodeGroup", node_tree=metal_group())
    for name, value in knobs.items():
        t.put(real.inputs[name], value)
    mirror = t.node("ShaderNodeMixShader", {0: s.real, 1: mirror, 2: real.outputs[0]}).outputs[0]
    traced = _each_light(t, i, s, key["Direction"], floor, keep, key)

    # The clear layer over an eye only adds its light: it must not grey the iris behind it.
    through = t.node("ShaderNodeBsdfTransparent").outputs[0]
    faint = t.vec("SCALE", s.base, t.math("MULTIPLY", i["Alpha"], 0.35))
    glass = t.node(
        "ShaderNodeAddShader", {0: through, 1: t.node("ShaderNodeEmission", {0: faint}).outputs[0]}
    )
    glass = t.node("ShaderNodeAddShader", {0: glass.outputs[0], 1: mirror}).outputs[0]
    cover = t.math("MAXIMUM", i["Alpha"], i["Clear"])
    alpha = t.math("MULTIPLY", t.math("MULTIPLY", cover, fur), _see_through(t, i, s))
    clear = t.node("ShaderNodeBsdfTransparent").outputs[0]
    out = t.node("NodeGroupOutput")
    for k, light in enumerate((lights, traced)):
        shader = t.node("ShaderNodeAddShader", {0: glow, 1: light}).outputs[0]
        shader = t.node("ShaderNodeAddShader", {0: shader, 1: mirror}).outputs[0]
        shader = t.node("ShaderNodeMixShader", {0: i["Clear"], 1: shader, 2: glass}).outputs[0]
        shader = t.node("ShaderNodeMixShader", {0: alpha, 1: clear, 2: shader}).outputs[0]
        t.put(out.inputs[k], shader)
    return group


def feed_ramp(tree, socket, source, extension="EXTEND"):
    """Hands a ramp to a closure input of the core. source: an image, or stops of (place, linear colour)."""
    t = _Tree(tree)
    clear_ramp(tree, socket)
    begin, end = tree.nodes.new("NodeClosureInput"), tree.nodes.new("NodeClosureOutput")
    begin.pair_with_output(end)
    end.input_items.new("VECTOR", "Vector")
    end.output_items.new("RGBA", "Color")
    end.output_items.new("FLOAT", "Alpha")
    if isinstance(source, bpy.types.Image):
        read = t.node("ShaderNodeTexImage", {"Vector": begin.outputs["Vector"]}, extension=extension)
        read.image = source
    else:
        across = t.node("ShaderNodeSeparateXYZ", {0: begin.outputs["Vector"]}).outputs[0]
        read = t.node("ShaderNodeValToRGB", {0: across})
        stops = read.color_ramp.elements
        while len(stops) < len(source):
            stops.new(1.0)
        while len(stops) > len(source):
            stops.remove(stops[-1])
        for stop, (place, color) in zip(stops, source, strict=True):
            stop.position, stop.color = place, scene_color(color)
    for name in ("Color", "Alpha"):
        t.put(end.inputs[name], read.outputs[name])
    t.put(socket, end.outputs[0])
    at = socket.node.location
    for k, n in enumerate((end, read, begin)):
        n.name = f"MRelay {socket.name} {k}"
        n.location = (at.x - 300 * (k + 1), at.y - (900 if socket.name == "Ramp" else 1200))


def ramp_source(socket):
    """The image or the stops a closure input reads; None without a ramp."""
    if not socket.is_linked or not socket.links[0].from_node.inputs["Color"].is_linked:
        return None
    read = socket.links[0].from_node.inputs["Color"].links[0].from_node
    if read.type == "TEX_IMAGE":
        return read.image
    if read.type != "VALTORGB":
        return None
    return [
        (e.position, tuple(Color(e.color[:3]).from_scene_linear_to_rec709_linear()))
        for e in read.color_ramp.elements
    ]


def clear_ramp(tree, socket):
    """Takes a ramp away with the nodes that served it alone."""
    if not socket.is_linked:
        return
    todo = [socket.links[0].from_node.name]
    tree.links.remove(socket.links[0])
    while todo:
        node = tree.nodes.get(todo.pop())
        if node is None or any(out.is_linked for out in node.outputs):
            continue
        todo += [link.from_node.name for s in node.inputs for link in s.links]
        tree.nodes.remove(node)


def table_group(image, rows, size, upward):
    """Looks a colour up in a strip of size squares. rows: from the scene's colours to Rec.709."""
    setup = json.dumps([[round(float(x), 6) for row in rows for x in row], size, bool(upward)])
    for group in bpy.data.node_groups:
        if group.get("mrelay_table") == setup and any(
            n.type == "TEX_IMAGE" and n.image == image and n.interpolation == "Closest" for n in group.nodes
        ):
            return group
    group = bpy.data.node_groups.new(f"MRelay 阴影表 {image.name}", "ShaderNodeTree")
    group["mrelay_table"] = setup
    _socket(group, "Color", "NodeSocketColor")
    _socket(group, "Color", "NodeSocketColor", "OUTPUT")
    t = _Tree(group)
    color = t.node("NodeGroupInput").outputs[0]
    given = {f"row{k}": tuple(row) for k, row in enumerate(rows)}
    found = shader_nodes.draw(
        t,
        toon_shaders.TABLE,
        color=color,
        table=shader_nodes.picture(image, interpolation="Closest"),
        n=float(size),
        upward=float(upward),
        **given,
    )
    t.node("NodeGroupOutput", {0: found["result"]})
    shader_nodes.tidy(group)
    return group


def pair_group():
    """A normal kept in two channels, as the colour a normal map node reads."""
    group, new = _group("MRelay 双通道法线", "ShaderNodeTree")
    if new:
        for name in ("X", "Y"):
            _socket(group, name, "NodeSocketFloat", default=0.5)
        _socket(group, "Color", "NodeSocketColor", "OUTPUT")
        t = _Tree(group)
        i = t.node("NodeGroupInput").outputs
        found = shader_nodes.draw(t, toon_shaders.PAIR, x=i["X"], y=i["Y"])
        t.node("NodeGroupOutput", {0: found["Result"]})
        shader_nodes.tidy(group)
    return group


def matcap_group():
    """Where a point looks up a reflection picture: its normal as the eye sees it. As in toon_mtlx."""
    group, new = _group("MRelay NPR 反射图坐标", "ShaderNodeTree")
    if new:
        _socket(group, "Normal", "NodeSocketVector")
        _socket(group, "Vector", "NodeSocketVector", "OUTPUT")
        t = _Tree(group)
        normal = t.node("NodeGroupInput").outputs["Normal"]
        view = t.node("ShaderNodeNewGeometry").outputs["Incoming"]
        right = t.vec("NORMALIZE", t.vec("CROSS_PRODUCT", (0.0, 0.0, 1.0), view))
        top = t.vec("CROSS_PRODUCT", view, right)
        across, high = (
            t.math("MULTIPLY_ADD", t.vec("DOT_PRODUCT", normal, axis), 0.49, 0.5) for axis in (right, top)
        )
        place = t.node("ShaderNodeCombineXYZ", {0: across, 1: high})
        t.put(t.node("NodeGroupOutput").inputs["Vector"], place.outputs[0])
    return group


def _geometry_group(name, version=VERSION):
    group, new = _group(name, "GeometryNodeTree", version)
    if new:
        _socket(group, "Geometry", "NodeSocketGeometry")
        _socket(group, "Length", "NodeSocketFloat", default=0.05, low=0.0, high=1000.0)
        _socket(group, "Geometry", "NodeSocketGeometry", "OUTPUT")
    return group, new


def through_group():
    """Adds a copy moved along the view ray, so it stays put in the picture but clears the bangs.

    What the face itself hides (the white behind the lids) is marked, so the copy does not bring it out.
    Hair may say where eyes show: Mask is a picture on it whose alpha is low there.
    """
    group, new = _geometry_group(THROUGH, 3)
    if not new:
        return group
    _socket(group, "Face", "NodeSocketObject")
    _socket(group, "Hair", "NodeSocketObject")
    _socket(group, "Mask", "NodeSocketImage")
    _socket(group, "Mask UV", "NodeSocketString")
    t = _Tree(group)
    i = t.node("NodeGroupInput").outputs
    camera = t.node("GeometryNodeInputActiveCamera").outputs[0]
    seat = t.node("GeometryNodeObjectInfo", {"Object": camera}, transform_space="RELATIVE").outputs
    lens = t.node("GeometryNodeCameraInfo", {"Camera": camera}).outputs
    ray = t.vec("SUBTRACT", seat["Location"], t.node("GeometryNodeInputPosition").outputs[0])
    axis = t.node("FunctionNodeRotateVector", {"Vector": (0, 0, 1), "Rotation": seat["Rotation"]}).outputs[0]
    pick = t.node("GeometryNodeSwitch", input_type="VECTOR")
    for k, v in enumerate((lens["Is Orthographic"], ray, axis)):
        t.put(pick.inputs[k], v)
    toward = t.vec("NORMALIZE", pick.outputs[0])
    face = t.node("GeometryNodeObjectInfo", {"Object": i["Face"]}, transform_space="RELATIVE").outputs[
        "Geometry"
    ]
    blocked = t.node(
        "GeometryNodeRaycast", {"Target Geometry": face, "Ray Direction": toward, "Ray Length": 1000.0}
    )
    # Finer than the eye itself: the edge of the hidden part runs between points.
    fine = t.node("GeometryNodeSubdivideMesh", {"Mesh": i["Geometry"], "Level": 3}).outputs[0]
    seen = t.math("SUBTRACT", 1.0, blocked.outputs["Is Hit"])
    fine = t.node(
        "GeometryNodeStoreNamedAttribute", {"Geometry": fine, "Name": SEEN_ATTR, "Value": seen}
    ).outputs[0]
    # From the camera to the eye: the first lock on the way is the one the picture shows.
    hair = t.node("GeometryNodeObjectInfo", {"Object": i["Hair"]}, transform_space="RELATIVE")
    reach = t.node("GeometryNodeSwitch", input_type="FLOAT")
    for k, v in enumerate((lens["Is Orthographic"], t.vec("LENGTH", ray), 1000.0)):
        t.put(reach.inputs[k], v)
    start = t.node("GeometryNodeInputPosition").outputs[0]
    lock = t.node(
        "GeometryNodeRaycast",
        {
            "Target Geometry": hair.outputs["Geometry"],
            "Attribute": t.node(
                "GeometryNodeInputNamedAttribute", {"Name": i["Mask UV"]}, data_type="FLOAT_VECTOR"
            ).outputs[0],
            "Source Position": t.vec("ADD", start, t.vec("SCALE", toward, reach.outputs[0])),
            "Ray Direction": t.vec("SCALE", toward, -1.0),
            "Ray Length": reach.outputs[0],
        },
        data_type="FLOAT_VECTOR",
    )
    paint = t.node("GeometryNodeImageTexture", {"Image": i["Mask"], "Vector": lock.outputs["Attribute"]})
    # Where no hair hangs before the eye there is nothing to show through: a copy would only cover tears.
    masked = t.math("GREATER_THAN", t.node("FunctionNodeStringLength", {0: i["Mask UV"]}).outputs[0], 0.5)
    missed = t.math("MULTIPLY", t.math("SUBTRACT", 1.0, lock.outputs["Is Hit"]), masked)
    veil = t.math("MULTIPLY_ADD", lock.outputs["Is Hit"], paint.outputs["Alpha"], missed)
    fine = t.node(
        "GeometryNodeStoreNamedAttribute", {"Geometry": fine, "Name": VEIL_ATTR, "Value": veil}
    ).outputs[0]
    offset = t.vec("SCALE", toward, i["Length"])
    moved = t.node("GeometryNodeSetPosition", {"Geometry": fine, "Offset": offset}).outputs[0]
    marked = t.node(
        "GeometryNodeStoreNamedAttribute", {"Geometry": moved, "Name": THROUGH_ATTR, "Value": 1.0}
    )
    join = t.node("GeometryNodeJoinGeometry")
    for part in (i["Geometry"], marked.outputs[0]):
        group.links.new(part, join.inputs[0])
    t.node("NodeGroupOutput", {0: join.outputs[0]})
    return group


def fur_group(shells=8):
    group, new = _geometry_group(FUR)
    if not new:
        return group
    t = _Tree(group)
    i = t.node("NodeGroupInput").outputs
    normal = t.node("GeometryNodeInputNormal").outputs[0]
    join = t.node("GeometryNodeJoinGeometry")
    group.links.new(i["Geometry"], join.inputs[0])
    for k in range(1, shells + 1):
        offset = t.vec("SCALE", normal, t.math("MULTIPLY", i["Length"], k / shells))
        moved = t.node("GeometryNodeSetPosition", {"Geometry": i["Geometry"], "Offset": offset}).outputs[0]
        layer = t.node(
            "GeometryNodeStoreNamedAttribute", {"Geometry": moved, "Name": SHELL_ATTR, "Value": k / shells}
        )
        group.links.new(layer.outputs[0], join.inputs[0])
    t.node("NodeGroupOutput", {0: join.outputs[0]})
    return group


def _joined_normal(t, body, length):
    """The normal of the shape itself, one for all points in one place.

    A model splits its points along seams and hard edges, each with a normal of its own; a hull pushed out
    along those tears open there. The welded copy has Blender's angle-weighted normals. It is welded after
    bones and shape keys, so parts that move apart come apart. Two sheets back to back cancel out: each
    keeps its own.
    """
    place = t.node("GeometryNodeInputPosition").outputs[0]
    own = t.node("GeometryNodeInputNormal").outputs["True Normal"]
    weld = t.node(
        "GeometryNodeMergeByDistance", {"Geometry": body, "Distance": t.math("MULTIPLY", length, 0.001)}
    ).outputs[0]
    seat = t.node("GeometryNodeSampleNearest", {"Geometry": weld, "Sample Position": place}, domain="POINT")
    joined = t.node("GeometryNodeSampleIndex", data_type="FLOAT_VECTOR", domain="POINT")
    for key, value in (("Geometry", weld), ("Value", own), ("Index", seat.outputs[0])):
        t.put(joined.inputs[key], value)
    total = t.node("GeometryNodeAccumulateField", data_type="FLOAT_VECTOR", domain="POINT")
    count = t.node("GeometryNodeAccumulateField", {"Value": 1.0}, data_type="FLOAT", domain="POINT")
    t.put(total.inputs["Value"], own)
    for n in (total, count):
        t.put(n.inputs["Group ID"], seat.outputs[0])
    left = t.math("DIVIDE", t.vec("LENGTH", total.outputs["Total"]), count.outputs["Total"])
    # Fields read what is asked for: held on the points here, not on the hull they are later used on.
    pick = t.node(
        "GeometryNodeSwitch",
        {"Switch": t.math("GREATER_THAN", left, 0.02), "False": own, "True": joined.outputs[0]},
        input_type="VECTOR",
    ).outputs[0]
    held = t.node("GeometryNodeCaptureAttribute", {"Geometry": body}, domain="POINT")
    held.capture_items.new("VECTOR", "Normal")
    t.put(held.inputs["Normal"], pick)
    return held.outputs["Geometry"], held.outputs["Normal"]


def outline_group():
    """A hull turned inside out, with a width of its own at every point.

    Width in metres, a painted mask and holding it over distance are what MToon and lilToon offer; thin tips
    and a heavier shaded side are what a pen does.
    """
    group, new = _geometry_group(OUTLINE, 3)
    if not new:
        return group
    _socket(group, "Material", "NodeSocketMaterial")
    _socket(group, "Sun", "NodeSocketObject")
    _socket(group, "Taper", "NodeSocketFloat", default=0.7, low=0.0, high=1.0)
    _socket(group, "Light", "NodeSocketFloat", default=0.35, low=0.0, high=1.0)
    _socket(group, "Distance", "NodeSocketFloat", default=0.0, low=0.0, high=1.0)
    _socket(group, "Reference", "NodeSocketFloat", default=0.0, low=0.0, high=100000.0)
    _socket(group, "Set Back", "NodeSocketFloat", default=0.0, low=0.0, high=100.0)
    t = _Tree(group)
    i = t.node("NodeGroupInput").outputs
    place = t.node("GeometryNodeInputPosition").outputs[0]

    # Fur shells and the eyes in front of the bangs carry no line of their own.
    def named(attribute):
        return t.node("GeometryNodeInputNamedAttribute", {"Name": attribute}, data_type="FLOAT").outputs

    extra = t.math("ADD", named(SHELL_ATTR)[0], named(THROUGH_ATTR)[0])
    extra = t.math("GREATER_THAN", extra, 0.0)
    body = t.node("GeometryNodeDeleteGeometry", {"Geometry": i["Geometry"], "Selection": extra}).outputs[0]

    body, normal = _joined_normal(t, body, i["Length"])

    # Thin where the body itself is thin: lock tips, fingers. Open sheets have no far side: full width.
    inward = t.vec("SCALE", normal, -1.0)
    start = t.vec("ADD", place, t.vec("SCALE", inward, t.math("MULTIPLY", i["Length"], 0.05)))
    far = t.node(
        "GeometryNodeRaycast",
        {"Target Geometry": body, "Source Position": start, "Ray Direction": inward, "Ray Length": 1000.0},
    ).outputs
    thick = t.math(
        "DIVIDE", far["Hit Distance"], t.math("MAXIMUM", t.math("MULTIPLY", i["Length"], 12.0), 1e-6)
    )
    thick = t.math("MINIMUM", t.math("ADD", thick, t.math("SUBTRACT", 1.0, far["Is Hit"])), 1.0)
    # The very end of a lock looks down its whole length: its neighbours know better.
    thick = t.node("GeometryNodeBlurAttribute", {"Value": thick, "Iterations": 4}, data_type="FLOAT").outputs[
        0
    ]
    thick = t.math("MAXIMUM", thick, 0.1)
    slim = t.math("MULTIPLY", i["Taper"], t.math("SUBTRACT", 1.0, thick))
    width = t.math("MULTIPLY", i["Length"], t.math("SUBTRACT", 1.0, slim))

    sun = t.node("GeometryNodeObjectInfo", {"Object": i["Sun"]}, transform_space="RELATIVE").outputs
    aim = t.node("FunctionNodeRotateVector", {"Vector": (0, 0, 1), "Rotation": sun["Rotation"]}).outputs[0]
    lit = t.math("MULTIPLY", t.vec("DOT_PRODUCT", normal, aim), t.math("MULTIPLY", i["Light"], 0.7))
    width = t.math("MULTIPLY", width, t.math("SUBTRACT", 1.0, lit))

    camera = t.node("GeometryNodeInputActiveCamera").outputs[0]
    eye = t.node("GeometryNodeObjectInfo", {"Object": camera}, transform_space="RELATIVE").outputs
    seat = eye["Location"]
    lens = t.node("GeometryNodeCameraInfo", {"Camera": camera}).outputs["Is Orthographic"]
    known = t.math("MULTIPLY", t.math("GREATER_THAN", i["Reference"], 0.0), t.math("SUBTRACT", 1.0, lens))
    away = t.math("DIVIDE", t.vec("DISTANCE", seat, place), t.math("MAXIMUM", i["Reference"], 1e-6))
    away = t.math("SUBTRACT", t.math("MAXIMUM", t.math("MINIMUM", away, 5.0), 0.1), 1.0)
    hold = t.math("MULTIPLY", t.math("MULTIPLY", i["Distance"], known), away)
    width = t.math("MULTIPLY", width, t.math("ADD", 1.0, hold))

    painted = named(WEIGHT)
    mask = t.node("GeometryNodeSwitch", {0: painted["Exists"], 1: 1.0, 2: painted[0]}, input_type="FLOAT")
    width = t.math("MULTIPLY", width, mask.outputs[0])
    offset = t.vec("SCALE", normal, width)
    # Pushed away along the view, the hull keeps its place in the picture but no longer pokes through a lock
    # that lies against its own.
    look = t.node("GeometryNodeSwitch", input_type="VECTOR")
    axis = t.node("FunctionNodeRotateVector", {"Vector": (0, 0, -1), "Rotation": eye["Rotation"]}).outputs[0]
    for k, v in enumerate((lens, t.vec("SUBTRACT", place, seat), axis)):
        t.put(look.inputs[k], v)
    there = t.math("GREATER_THAN", t.vec("LENGTH", eye["Scale"]), 0.0)
    back = t.math("MULTIPLY", t.math("MULTIPLY", width, i["Set Back"]), there)
    offset = t.vec("ADD", offset, t.vec("SCALE", t.vec("NORMALIZE", look.outputs[0]), back))
    hull = t.node("GeometryNodeSetPosition", {"Geometry": body, "Offset": offset}).outputs[0]
    hull = t.node("GeometryNodeFlipFaces", {0: hull}).outputs[0]
    hull = t.node(
        "GeometryNodeStoreNamedAttribute", {"Geometry": hull, "Name": HULL_ATTR, "Value": 1.0}
    ).outputs[0]
    hull = t.node("GeometryNodeSetMaterial", {"Geometry": hull, "Material": i["Material"]}).outputs[0]
    join = t.node("GeometryNodeJoinGeometry")
    for part in (i["Geometry"], hull):
        group.links.new(part, join.inputs[0])
    t.node("NodeGroupOutput", {0: join.outputs[0]})
    return group


SIDES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")


def world_group(world, colors):
    """The light of a World from six sides, mixed by where a surface faces. Each World has one."""
    name = f"{WORLD_COLOR} {world.name}"
    group = next((g for g in bpy.data.node_groups if g.get("mrelay_world") == world), None)
    if group is None:
        group = bpy.data.node_groups.new(name, "ShaderNodeTree")
        group["mrelay_world"] = world
        _socket(group, "Color", "NodeSocketColor", "OUTPUT")
        t = _Tree(group)
        normal = t.vec("NORMALIZE", t.node("ShaderNodeNewGeometry").outputs["Normal"])
        parts = t.node("ShaderNodeSeparateXYZ", {0: normal}).outputs
        total = None
        for k, side in enumerate(SIDES):
            color = t.node("ShaderNodeRGB", name=side)
            faces = t.math("MAXIMUM", t.math("MULTIPLY", parts[k // 2], 1.0 - 2.0 * (k % 2)), 0.0)
            part = t.vec("SCALE", color.outputs[0], t.math("MULTIPLY", faces, faces))
            total = part if total is None else t.vec("ADD", total, part)
        t.node("NodeGroupOutput", {0: total})
        shader_nodes.tidy(group)
    for side, color in zip(SIDES, colors, strict=True):
        group.nodes[side].outputs[0].default_value = color
    return group


def post_group(bloom, exposure, saturation, vignette, tone=0.0, film=None):
    """Whole-frame chain, a new one each time: every scene has its own."""
    group = bpy.data.node_groups.new(POST, "CompositorNodeTree")
    group["mrelay_npr"] = VERSION
    _socket(group, "Image", "NodeSocketColor", "OUTPUT")
    t = _Tree(group)
    layer = t.node("CompositorNodeRLayers")
    image = layer.outputs["Image"]
    if film:
        image = film_nodes.before_glare(t, image, layer, film)
    glare = {"Image": image, "Type": "Bloom", "Threshold": 0.9, "Strength": bloom, "Size": 0.5}
    image = t.node("CompositorNodeGlare", glare).outputs[0]
    if film:
        image = film_nodes.after_glare(t, image, film)
    image = t.node("CompositorNodeExposure", {"Image": image, "Exposure": exposure}).outputs[0]
    image = t.node("CompositorNodeHueSat", {"Image": image, "Saturation": saturation}).outputs[0]
    if tone:
        image = shader_nodes.draw(t, toon_shaders.TONE, color=image, amount=tone)["Result"]
    if vignette:
        mask = t.node("CompositorNodeEllipseMask", {"Size": (0.95, 0.95)}).outputs[0]
        soft = t.node("CompositorNodeBlur", {"Image": mask, "Size": (220.0, 220.0)}).outputs[0]
        level = t.math("SUBTRACT", 1.0, t.math("MULTIPLY", t.math("SUBTRACT", 1.0, soft), vignette))
        image = t.mix(1.0, image, level, "MULTIPLY")
    t.node("NodeGroupOutput", {0: image})
    return group
