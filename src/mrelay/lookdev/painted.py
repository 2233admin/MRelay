# SPDX-License-Identifier: GPL-3.0-only
"""Surfaces painted the way film backgrounds are: no outline, no steps of tone, large and middle-sized shapes.

What makes a painted background is in the colour, not in the light: washes that run across a whole field,
wear and moss on what is old, brushwork along the form, and a shade that shifts in hue instead of only going
dark. The light is a single soft value; clouds passing over are one more layer on it. Grass, earth and flowers
read the same washes from the same place in the world, so they melt into one ground.

The approach follows public breakdowns of scenes in this manner (see docs/手绘背景.md); the nodes are our own.
"""

from __future__ import annotations

import math

import bpy
from mathutils import Vector

from . import toon, toon_nodes

SOURCE = "mrelay_painted_source"
KIND = "mrelay_painted_kind"
SKY = "MRelay 云影"
FIELD = "MRelay 草色"
PATH = "土路"  # 0 to 1 on the ground: where grass gives way to earth
THICK = "云厚"  # on a sheet of cloud: more than 0 is thicker, less is open sky
BLOOM = "花色"  # a colour on the ground: what flowers stand there; alpha is how thick
LIP = "瓦沿"  # on tiles: 0 where a tile goes under the next course, 1 at its lip
TILE = "瓦片"  # a number for each tile, so that no two are alike

# From the lightest wash to the darkest, then what the shade is multiplied with. Shade on a house leans to
# green, not to blue: the meadow throws its light up at the walls.
KINDS = {
    "草地": ("#C4E246", "#98CE36", "#60A62A", "#618C62"),
    "灰泥": ("#FFEBBE", "#F8D9A4", "#E9C48E", "#84937C"),
    "瓦": ("#A9A488", "#7B7A66", "#4C4D42", "#7C8474"),
    "木": ("#BC9258", "#94693A", "#6A4A2A", "#A6AC98"),
    "石": ("#FFF1D0", "#F4E2B8", "#E2CFA2", "#8C9880"),
    "岩": ("#7C766C", "#5E676A", "#42545E", "#90A0B0"),
    "云": ("#FFF6E6", "#D8D3CB", "#8B9197", "#8FA0B8"),
    "水": ("#1F7A90", "#125F7C", "#0A4562", "#8FA0B8"),
}


class _Paint(toon_nodes._Tree):
    """Nodes of a painted surface. Sizes are in metres."""

    def noise(self, at, size, detail=2.0, seed=0.0, stretch=(1.0, 1.0, 1.0), rough=0.5):
        at = self.vec("MULTIPLY", at, tuple(1.0 / size / s for s in stretch))
        at = self.vec("ADD", at, (seed * 13.7, seed * 7.3, seed * 3.1))
        made = self.node(
            "ShaderNodeTexNoise", {"Vector": at, "Scale": 1.0, "Detail": detail, "Roughness": rough}
        )
        return made.outputs[0]

    def bent(self, at, size, much, seed=0.0):
        """The place pushed about, so that borders wander as if drawn by hand."""
        noise = self.node("ShaderNodeTexNoise", {"Vector": at, "Scale": 1.0 / size, "Detail": 2.0})
        off = self.vec("SUBTRACT", noise.outputs[1], (0.5, 0.5, 0.5))
        return self.vec("ADD", at, self.vec("SCALE", off, much * 2.0))

    def less(self, value):
        return self.math("SUBTRACT", 1.0, value)

    def by(self, *values):
        out = values[0]
        for value in values[1:]:
            out = self.math("MULTIPLY", out, value)
        return out

    def mix_value(self, factor, a, b):
        return self.math("ADD", self.math("MULTIPLY", a, self.less(factor)), self.math("MULTIPLY", b, factor))

    def gain(self, color, value):
        return self.vec("SCALE", color, value)

    def three(self, value, colors, low=0.36, mid=0.5, high=0.64):
        """Dark, middle and light wash by a noise that lies around a half."""
        light, middle, dark = colors
        lower = self.mix(self.step(value, low, mid), dark, middle)
        return self.mix(self.step(value, mid, high), lower, light)

    def patch(self, value, at, seed=0.0, hard=0.012):
        """1 where a value is over `at`, with the clean border of one laid stroke."""
        return self.step(value, at - hard, at + hard)

    def washes(self, value, colors, low, high):
        """Dark, middle and light as three laid patches; nothing blends but at their borders."""
        light, middle, dark = colors
        lower = self.mix(self.patch(value, low), dark, middle)
        return self.mix(self.patch(value, high), lower, light)

    def lay(self, color, amount, hexa):
        return self.mix(amount, color, toon.linear(hexa))

    def around(self):
        """Four ways along the surface and the way out of it."""
        out = self.node("ShaderNodeNewGeometry").outputs["True Normal"]
        steep = self.math(
            "LESS_THAN", self.math("ABSOLUTE", self.vec("DOT_PRODUCT", out, (0.0, 0.0, 1.0))), 0.9
        )
        other = self.node("ShaderNodeCombineXYZ", {0: self.less(steep), 1: 0.0, 2: steep}).outputs[0]
        side = self.vec("NORMALIZE", self.vec("CROSS_PRODUCT", other, out))
        up = self.vec("CROSS_PRODUCT", out, side)
        return out, [side, self.vec("SCALE", side, -1.0), up, self.vec("SCALE", up, -1.0)]

    def meets(self, reach):
        """1 where this surface runs into another one, 0 from `reach` away. Feels along it with rays: the
        ambient occlusion node of EEVEE gives next to nothing here, whatever its distance."""
        place = self.node("ShaderNodeNewGeometry").outputs["Position"]
        out, ways = self.around()
        start = self.vec("ADD", place, self.vec("SCALE", out, 0.02 * reach))
        near = 0.0
        for way in ways:
            aim = self.vec("NORMALIZE", self.vec("ADD", way, self.vec("SCALE", out, 0.12)))
            ray = self.node(
                "ShaderNodeRaycast", {"Position": start, "Direction": aim, "Length": reach}
            ).outputs
            close = self.less(self.math("DIVIDE", ray["Hit Distance"], reach))
            near = self.math("MAXIMUM", near, self.math("MULTIPLY", ray["Is Hit"], close))
        return near

    def ends(self, reach):
        """1 where the surface stops within `reach`: beside an outer edge there is nothing underneath."""
        place = self.node("ShaderNodeNewGeometry").outputs["Position"]
        out, ways = self.around()
        down, gone = self.vec("SCALE", out, -1.0), 0.0
        for way in ways:
            step = self.vec("ADD", self.vec("SCALE", way, reach), self.vec("SCALE", out, reach))
            start = self.vec("ADD", place, step)
            ray = self.node(
                "ShaderNodeRaycast", {"Position": start, "Direction": down, "Length": 2.0 * reach}
            )
            gone = self.math("MAXIMUM", gone, self.less(ray.outputs["Is Hit"]))
        return gone


def _sockets(tree, *wanted):
    for name, kind, side in wanted:
        toon_nodes._socket(tree, name, kind, side)


def _shared(name):
    """An empty node group of this name; whoever uses the old one goes on with the new content."""
    tree = bpy.data.node_groups.get(name)
    if tree is None:
        return bpy.data.node_groups.new(name, "ShaderNodeTree")
    tree.nodes.clear()
    tree.interface.clear()
    return tree


def sun_of(scene):
    suns = [o for o in scene.objects if o.type == "LIGHT" and o.data.type == "SUN" and not o.hide_render]
    return max(suns, key=lambda o: o.data.energy, default=None)


def cloud_shadow(scene, size=16.0, cover=0.5, amount=1.0, seed=0, spots=()):
    """Shadows of clouds that are not in the picture, thrown along the sun. 1 is full light.

    spots: (x, y, half length, half width, turn) on the ground: where they lie; else noise scatters them.
    """
    tree = _shared(SKY)
    _sockets(tree, ("Light", "NodeSocketFloat", "OUTPUT"))
    t = _Paint(tree)
    sun = sun_of(scene)
    aim = sun.matrix_world.to_quaternion() @ Vector((0, 0, 1)) if sun else (0, 0, 1)
    place = t.node("ShaderNodeNewGeometry").outputs["Position"]
    high = t.node("ShaderNodeSeparateXYZ", {0: place}).outputs[2]
    slant = (*(-a / max(aim[2], 0.2) for a in aim[:2]), -1.0)
    flat = t.vec("ADD", place, t.vec("SCALE", slant, high))
    if spots:
        dark = 0.0
        for x, y, long, wide, turn in spots:
            c, s = math.cos(turn), math.sin(turn)
            off = t.vec("SUBTRACT", flat, (x, y, 0.0))
            along = t.vec("DOT_PRODUCT", off, (c / long, s / long, 0.0))
            across = t.vec("DOT_PRODUCT", off, (-s / wide, c / wide, 0.0))
            own = t.node("ShaderNodeCombineXYZ", {0: along, 1: across, 2: seed + x}).outputs[0]
            rim = t.vec("LENGTH", t.vec("MULTIPLY", t.bent(own, 0.7, 0.55), (1.0, 1.0, 0.0)))
            dark = t.math("MAXIMUM", dark, t.less(t.step(rim, 0.72, 1.12)))
        light = t.less(dark)
    else:
        shape = t.noise(flat, size, 3.0, 40.0 + seed, (1.6, 1.0, 1.0), 0.42)
        light = t.step(shape, cover - 0.045, cover + 0.045)
    t.node("NodeGroupOutput", {0: t.math("MULTIPLY_ADD", t.less(light), -amount, 1.0)})
    return tree


def field_colors(colors, follow=1.0):
    """The washes of the meadow by the place in the world, for earth, blades and flowers alike."""
    tree = _shared(FIELD)
    _sockets(tree, ("Place", "NodeSocketVector", "INPUT"), ("Color", "NodeSocketColor", "OUTPUT"))
    t = _Paint(tree)
    at = t.bent(t.node("NodeGroupInput").outputs[0], 5.0, 1.6)
    broad = t.noise(at, 9.0, 2.0, 1.0, (1.8, 1.0, 1.0))
    small = t.noise(at, 1.7, 2.0, 2.0, (1.8, 1.0, 1.0))
    value = t.math("ADD", t.math("MULTIPLY", broad, 0.65), t.math("MULTIPLY", small, 0.35))
    color = t.washes(value, colors, 0.45, 0.535)
    cool = t.step(t.noise(at, 3.4, 2.0, 5.0, (2.0, 1.0, 1.0)), 0.6, 0.68)  # here and there a bluer herb
    color = t.mix(t.math("MULTIPLY", cool, 0.3), color, toon.linear("#3F9A6A"))
    tufts = t.step(t.noise(at, 0.9, 4.0, 7.0, (1.8, 1.0, 1.0)), 0.4, 0.47)  # hollows between them are deeper
    color = t.gain(color, t.math("MULTIPLY_ADD", tufts, 0.36, 0.72))
    t.node("NodeGroupOutput", {0: t.mix(follow, colors[1], color)})
    return tree


def light(t, scene, normal=None, soft=(0.06, 0.55)):
    """How much sun a point gets, 0 to 1, with clouds; soft: where shade ends and where full light begins."""
    sun = sun_of(scene)
    white = {"Color": (1.0, 1.0, 1.0, 1.0)}
    if normal is not None:
        white["Normal"] = normal
    seen = t.node("ShaderNodeShaderToRGB", {0: t.node("ShaderNodeBsdfDiffuse", white).outputs[0]}).outputs[0]
    value = t.node("ShaderNodeRGBToBW", {0: seen}).outputs[0]
    value = t.math("MULTIPLY", value, math.pi / max(sun.data.energy, 1e-3) if sun else 1.0)
    clouds = t.node("ShaderNodeGroup", node_tree=bpy.data.node_groups[SKY]).outputs[0]
    return t.by(t.step(value, *soft), clouds)


def finish(t, color, shade, sunny, haze=None):
    """Shade as a colour laid over, then out as flat paint."""
    dark = t.mix(1.0, color, shade, "MULTIPLY")
    color = t.mix(sunny, dark, color)
    if haze:
        color = t.mix(haze[1], color, haze[0])
    t.node("ShaderNodeOutputMaterial", {0: t.node("ShaderNodeEmission", {0: color}).outputs[0]})


def _attribute(t, name, kind="GEOMETRY", out="Fac"):
    return t.node("ShaderNodeAttribute", attribute_name=name, attribute_type=kind).outputs[out]


def distance(t, start):
    """0 near the camera, 1 from twice as far: there single things have merged into patches of paint."""
    return t.step(t.node("ShaderNodeCameraData").outputs["View Distance"], start, start * 2.0)


def _rise(t):
    """How high up the object a point lies, 0 at its foot to 1 at its top."""
    return t.node("ShaderNodeSeparateXYZ", {0: t.node("ShaderNodeTexCoord").outputs["Generated"]}).outputs[2]


def _grass(t, scene, c, v, place, near):
    ground = t.node("ShaderNodeGroup", {0: place}, node_tree=bpy.data.node_groups[FIELD]).outputs[0]
    blades = t.noise(place, 0.16, 3.0, 9.0, (1.0, 2.4, 1.0))
    ground = t.gain(ground, t.math("MULTIPLY_ADD", t.math("SUBTRACT", blades, 0.5), 0.9 * v["brush"], 0.9))
    earth = t.three(
        t.noise(place, 0.9, 4.0, 11.0), [toon.linear(k) for k in ("#E3BE78", "#CC9C58", "#A87A42")]
    )
    calm = distance(t, v["far"])
    ground = t.mix(t.math("MULTIPLY", calm, 0.4), ground, c[1])
    # Far flowers are paint on the ground. The painter does not count them either.
    bloom = t.node("ShaderNodeAttribute", attribute_name=BLOOM, attribute_type="GEOMETRY").outputs
    ragged = t.math("SUBTRACT", t.noise(place, 1.1, 5.0, 14.0, (4.0, 1.0, 1.0), 0.65), 0.5)
    ragged = t.math("MULTIPLY", ragged, t.step(bloom["Alpha"], 0.0, 0.1))  # frays an edge, sows none itself
    there = t.math("ADD", bloom["Alpha"], t.math("MULTIPLY", ragged, 2.4))
    there = t.math("MULTIPLY", t.patch(there, 0.42, hard=0.09), t.step(calm, 0.0, 0.5))
    dabs = t.math("MULTIPLY_ADD", t.noise(place, 0.5, 3.0, 15.0, (3.0, 1.0, 1.0)), 0.7, 0.62)
    ground = t.mix(t.math("MULTIPLY", there, 0.85), ground, t.gain(bloom["Color"], dabs))
    path = t.math("ADD", _attribute(t, PATH), t.math("SUBTRACT", t.noise(place, 0.5, 3.0, 12.0), 0.5))
    return t.mix(t.step(path, 0.42, 0.55), ground, earth), (0.02, 0.5)


def _flat(t, near):
    """Along a wall and up it, whichever way the wall faces."""
    x, y, z = t.node("ShaderNodeSeparateXYZ", {0: near}).outputs
    return t.node("ShaderNodeCombineXYZ", {0: t.math("ADD", x, y), 1: z}).outputs[0]


def _courses(t, at, wide, high, joint):
    """1 in the joints of masonry, and a value for each stone."""
    grey = {"Color1": (0, 0, 0, 1), "Color2": (1, 1, 1, 1), "Mortar": (0.5, 0.5, 0.5, 1)}
    made = t.node(
        "ShaderNodeTexBrick",
        {"Vector": at, "Scale": 1.0, "Mortar Size": joint, "Brick Width": wide, "Row Height": high, **grey},
    ).outputs
    return made["Fac"], made["Color"]


def _plaster(t, scene, c, v, place, near):
    bent = t.bent(near, 0.5, 0.1)
    color = t.washes(t.noise(bent, 1.0, 4.0, 1.0, (1.0, 1.0, 0.7)), c[:3], 0.4, 0.55)
    age = v["age"]
    if age > 0:
        flat = _flat(t, near)
        dabs = t.patch(t.noise(bent, 0.34, 3.0, 5.0, (1.5, 1.5, 0.8)), 0.6)
        color = t.lay(color, t.math("MULTIPLY", dabs, 0.4 * age), "#DDB47A")
        # Rain comes from under the eaves and thins out downwards; damp climbs from the ground.
        rise, runs = _rise(t), t.noise(near, 0.2, 3.0, 3.0, (1.0, 1.0, 6.0))
        wet = t.math("ADD", runs, t.math("MULTIPLY_ADD", rise, 0.45, -0.36))
        color = t.lay(color, t.math("MULTIPLY", t.patch(wet, 0.66, hard=0.03), 0.4 * age), "#A98850")
        foot = t.math("SUBTRACT", t.noise(near, 0.3, 4.0, 4.0), t.math("MULTIPLY", rise, 1.5))
        color = t.lay(color, t.math("MULTIPLY", t.patch(foot, 0.1, hard=0.03), 0.55 * age), "#7D7440")
        # The coat falls off at corners and openings first, not just anywhere.
        weak = t.math("MULTIPLY", t.meets(0.3), 0.35)
        bare = t.patch(t.math("ADD", t.noise(bent, 0.5, 5.0, 6.0), weak), 0.76)
        joint, stone = _courses(t, t.bent(flat, 0.2, 0.02), 0.26, 0.085, 0.012)
        brick = t.mix(stone, toon.linear("#A8623E"), toon.linear("#C99468"))
        brick = t.lay(brick, joint, "#6B5338")
        color = t.mix(t.math("MULTIPLY", bare, min(age, 1.0)), color, brick)
        veins = t.node(
            "ShaderNodeTexVoronoi",
            {"Vector": t.bent(near, 0.3, 0.16, 3.0), "Scale": 0.7},
            feature="DISTANCE_TO_EDGE",
        ).outputs[0]
        where = t.patch(t.noise(near, 0.8, 2.0, 8.0), 0.6)
        color = t.lay(color, t.by(t.less(t.step(veins, 0.002, 0.012)), where, 0.7 * age), "#6B5232")
    return color, (0.03, 0.3)


def _tiles(t, scene, c, v, place, near):
    each, down = _attribute(t, TILE), _attribute(t, LIP)
    grit = t.noise(near, 0.12, 4.0, 2.0)
    value = t.math("ADD", t.math("MULTIPLY", each, 0.6), t.math("MULTIPLY", grit, 0.4))
    color = t.washes(value, c[:3], 0.42, 0.72)
    age = v["age"]
    if age > 0:
        # Lichen lies in pale chips, most of them along the lips; moss creeps up from the eaves.
        chips = t.math("ADD", t.noise(near, 0.10, 3.0, 7.0), t.math("MULTIPLY", t.step(down, 0.7, 1.0), 0.13))
        color = t.lay(color, t.math("MULTIPLY", t.patch(chips, 0.665), 0.75 * age), "#A9ADA6")
        low = t.less(t.step(_rise(t), 0.0, 0.75))
        moss = t.math(
            "ADD", t.noise(near, 0.4, 5.0, 4.0, (2.2, 2.2, 1.0), 0.62), t.math("MULTIPLY", low, 0.14)
        )
        green = t.mix(
            t.patch(t.noise(near, 0.13, 3.0, 5.0), 0.52), toon.linear("#5C6A1C"), toon.linear("#A3AE34")
        )
        color = t.mix(t.math("MULTIPLY", t.patch(moss, 0.62), 0.9 * age, clamp=True), color, green)
    # The gap under the course above: one dark ragged line, which is what makes a roof read as rows.
    wander = t.math("MULTIPLY", t.math("SUBTRACT", t.noise(near, 0.16, 3.0, 9.0), 0.5), 0.35)
    gap = t.less(t.step(t.math("ADD", down, wander), 0.32, 0.37))
    return t.lay(color, t.math("MULTIPLY", gap, 0.88 * v["edges"]), "#191B16"), (0.05, 0.8)


def _wood(t, scene, c, v, place, near):
    broad = t.noise(t.bent(near, 0.5, 0.05), 0.35, 3.0, 2.0, (1.0, 1.0, 3.0))
    color = t.washes(broad, c[:3], 0.36, 0.6)
    grain = t.patch(t.noise(near, 0.035, 2.0, 1.0, (1.0, 1.0, 40.0)), 0.62, hard=0.03)
    return t.mix(t.math("MULTIPLY", grain, 0.22), color, c[2]), (0.08, 0.6)


def _stone(t, scene, c, v, place, near):
    up = t.step(
        t.node("ShaderNodeSeparateXYZ", {0: t.node("ShaderNodeNewGeometry").outputs["Normal"]}).outputs[2],
        0.5,
        0.8,
    )
    bent = t.bent(near, 0.5, 0.12)
    color = t.washes(t.noise(bent, 0.9, 4.0, 1.0, rough=0.55), c[:3], 0.36, 0.5)
    age = v["age"]
    if age > 0:
        flat, rise = _flat(t, near), _rise(t)
        joint, stone = _courses(t, t.bent(flat, 0.4, 0.05), 0.95, 0.43, 0.016)
        side = t.mix(t.math("MULTIPLY", stone, 0.35), color, c[2])
        spots = t.patch(t.noise(bent, 0.4, 4.0, 3.0, (1.0, 1.0, 0.8), 0.62), 0.62)
        side = t.lay(side, t.math("MULTIPLY", spots, 0.6 * age), "#BFA35A")
        # Dirt washes off the top and runs down the face from its upper edge.
        runs = t.math("ADD", t.noise(near, 0.17, 3.0, 5.0, (1.0, 1.0, 7.0)), t.math("MULTIPLY", rise, 0.24))
        side = t.lay(side, t.math("MULTIPLY", t.patch(runs, 0.78, hard=0.04), 0.5 * age), "#8F8050")
        wet = t.math("SUBTRACT", t.noise(near, 0.3, 4.0, 4.0), rise)
        side = t.lay(side, t.math("MULTIPLY", t.patch(wet, 0.2, hard=0.06), 0.6 * age), "#5E6238")
        worn = t.patch(t.noise(near, 0.5, 2.0, 6.0), 0.44, hard=0.05)
        side = t.lay(side, t.by(joint, worn, 0.5 * age), "#6B5A38")
        # The top is trodden clean: a few cracks and one worn place.
        veins = t.node(
            "ShaderNodeTexVoronoi",
            {"Vector": t.bent(near, 0.25, 0.2, 3.0), "Scale": 0.75},
            feature="DISTANCE_TO_EDGE",
        ).outputs[0]
        where = t.patch(t.noise(near, 1.1, 2.0, 8.0), 0.56)
        top = t.lay(color, t.by(t.less(t.step(veins, 0.004, 0.016)), where, 0.7 * age), "#8A744C")
        color = t.mix(up, side, top)
    return color, (0.05, 0.75)


def _rock(t, scene, c, v, place, near):
    x, y, z = t.node("ShaderNodeSeparateXYZ", {0: near}).outputs
    x = t.math("ADD", x, t.math("MULTIPLY", z, -0.5))  # the beds lean
    lean = t.node("ShaderNodeCombineXYZ", {0: x, 1: y, 2: z}).outputs[0]
    bent = t.bent(lean, 9.0, 0.35)
    # A few great slabs first, each with one colour; then the cracks that run along them.
    slabs = t.noise(bent, 8.0, 3.0, 1.0, (1.0, 6.0, 12.0), 0.4)
    color = t.three(slabs, c[:3], 0.38, 0.47, 0.56)
    lines = t.noise(bent, 1.6, 5.0, 2.0, (1.0, 6.0, 8.0), 0.6)
    color = t.gain(color, t.math("MULTIPLY_ADD", t.step(lines, 0.3, 0.62), 0.22, 0.88))
    if v["snow"] > 0:
        snow = t.noise(t.bent(lean, 7.0, 3.0), 13.0, 4.0, 3.0, (0.7, 1.0, 2.2), 0.5)
        color = t.lay(color, t.patch(t.math("ADD", snow, v["snow"]), 1.0), "#EEF3F6")
    return color, (0.05, 0.6)


PAINTERS = {"草地": _grass, "灰泥": _plaster, "瓦": _tiles, "木": _wood, "石": _stone, "岩": _rock}


def _water(t, c, v):
    """Deep, nearly flat colour; what stands at the edge is mirrored; a few dashes of light."""
    geometry = t.node("ShaderNodeNewGeometry").outputs
    place = geometry["Position"]
    color = t.three(t.noise(place, 6.0, 2.0, 1.0, (2.5, 1.0, 1.0)), c[:3], 0.3, 0.45, 0.68)
    wave = t.noise(place, 0.5, 2.0, 2.0, (4.0, 1.0, 1.0))
    tilt = t.node("ShaderNodeBump", {"Strength": 0.25, "Distance": 0.05, "Height": wave}).outputs[0]
    cells = t.node(
        "ShaderNodeTexVoronoi", {"Vector": t.vec("MULTIPLY", place, (1.7, 5.0, 0.0)), "Scale": 1.0}
    ).outputs[0]
    where = t.step(t.noise(place, 2.6, 1.0, 6.0, (2.0, 1.0, 1.0)), 0.6, 0.62)
    glint = t.by(t.less(t.step(cells, 0.10, 0.13)), where)
    # What stands at the edge is seen in the water as one dark green shape, not as a mirror image.
    back = t.vec("SCALE", geometry["Incoming"], -1.0)
    away = t.vec("REFLECT", back, tilt)
    hit = t.node("ShaderNodeRaycast", {"Position": place, "Direction": away, "Length": 30.0}).outputs[0]
    color = t.lay(color, t.math("MULTIPLY", hit, 0.8), "#123C3A")
    paint = t.node("ShaderNodeEmission", {0: color}).outputs[0]
    spark = t.node("ShaderNodeEmission", {0: toon_nodes.scene_color(toon.linear("#CFE9F2"))}).outputs[0]
    both = t.node("ShaderNodeMixShader", {0: glint, 1: paint, 2: spark}).outputs[0]
    t.node("ShaderNodeOutputMaterial", {0: both})


def _cloud(t, c, v):
    """A bank of cloud on an upright sheet: thick low down, airy at the top, lit from above."""
    place = t.node("ShaderNodeNewGeometry").outputs["Position"]

    def thick(at):
        bent = t.bent(at, 26.0, 6.0, 2.0)
        puffs = t.noise(bent, 44.0, 5.0, v["seed"] + 2.0, (1.25, 1.0, 1.0), 0.5)
        return t.math("ADD", puffs, t.math("MULTIPLY", _attribute(t, THICK), 1.0))

    here = thick(place)
    above = thick(t.vec("ADD", place, (-3.5, 0.0, 6.0)))
    lit = t.math("SUBTRACT", here, above)  # thinner towards the sun: its light gets here
    deep = t.math("MULTIPLY", t.step(here, 0.6, 1.05), 0.10)
    lit = t.math("ADD", lit, deep)
    color = t.mix(t.step(lit, -0.10, 0.08), c[2], c[1])
    color = t.mix(t.step(lit, 0.02, 0.17), color, c[0])
    cover = t.step(here, 0.42, 0.56)
    clear = t.node("ShaderNodeBsdfTransparent").outputs[0]
    paint = t.node("ShaderNodeEmission", {0: color}).outputs[0]
    t.node(
        "ShaderNodeOutputMaterial",
        {0: t.node("ShaderNodeMixShader", {0: cover, 1: clear, 2: paint}).outputs[0]},
    )


def material(name, kind, scene, v):
    """v: colors (three washes and the shade, linear), age, edges, brush,
    haze (colour, amount), snow, far."""
    mat = bpy.data.materials.new(name)
    tree = mat.node_tree
    tree.nodes.clear()
    t = _Paint(tree)
    if kind in ("水", "云"):
        (_water if kind == "水" else _cloud)(t, v["colors"], v)
        return mat
    place = t.node("ShaderNodeNewGeometry").outputs["Position"]
    near = t.node("ShaderNodeTexCoord").outputs["Object"]
    color, soft = PAINTERS[kind](t, scene, v["colors"], v, place, near)
    if kind not in ("草地", "岩"):
        # What tells one form from the next: a line where two meet, a dim band beside it, a worn light edge.
        rough = t.math("SUBTRACT", t.noise(near, 0.11, 4.0, 21.0), 0.5)
        broken = t.math("MULTIPLY", rough, 0.7 * v["brush"])
        near = t.meets(0.4)
        band = t.patch(t.math("ADD", near, t.math("MULTIPLY", broken, 0.8)), 0.5, hard=0.12)
        line = t.patch(t.math("ADD", near, t.math("MULTIPLY", broken, 0.25)), 0.88, hard=0.03)
        color = t.mix(
            t.math("MULTIPLY", band, 0.45 * v["edges"]),
            color,
            t.mix(1.0, color, toon.linear("#8A7A58"), "MULTIPLY"),
        )
        color = t.mix(t.math("MULTIPLY", line, 0.7 * v["edges"]), color, t.gain(color, 0.16))
        if kind != "瓦":
            edge = t.math("MULTIPLY", t.ends(0.04), t.patch(broken, 0.0, hard=0.04))
            color = t.mix(t.math("MULTIPLY", edge, 0.55 * v["edges"]), color, v["colors"][0])
    finish(t, color, v["colors"][3], light(t, scene, soft=soft), v.get("haze"))
    return mat
