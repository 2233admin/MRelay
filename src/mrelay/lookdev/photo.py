# SPDX-License-Identifier: GPL-3.0-only
"""What the photography of an animated film does to a finished picture, whatever it was painted with.

The steps are those of the trade: rippled glass in front of the lens, a pull of the focus, gradients of
coloured film over the frame (para), a diffusion filter, light that burns out, a cross filter, an unsteady
lamp, a shaken camera, the film itself, and the fades. Time comes from the Scene Time node, never from a
driver. What can be keyed is an input of the node in the compositor.
"""

from __future__ import annotations

import json
import math

import bpy

from . import cel_stand, overlay, pencil_paint, toon_nodes
from .pencil_paint import HIGH

NAME = overlay.PHOTO
SETTINGS, DEPTH = NAME + "_how", NAME + "_depth"
# (key, what it is called on the node, most)
KEYED = (
    ("wave", "波浪玻璃", 100.0),
    ("defocus", "虚化", 60.0),
    ("tint", "整体压色", 1.0),
    ("para_light", "亮渐变", 1.0),
    ("para_dark", "暗渐变", 1.0),
    ("diffusion", "柔光", 1.0),
    ("glow", "透过光", 4.0),
    ("cross", "十字星芒", 1.0),
    ("flicker", "明灭", 1.0),
    ("split", "色散", 30.0),
    ("shake", "画面震动", 100.0),
)
FILM = ("halation", "soft", "print", "grain", "dust", "weave")
COLORS = {"light_color": "#FFE2B0", "dark_color": "#6E74B8", "tint_color": "#7D88C8"}
PRESETS = {
    "无": {},
    "夕阳": {
        "para_light": 0.6,
        "light_color": "#FF9A50",
        "para_dark": 0.65,
        "dark_color": "#6A5AA8",
        "diffusion": 0.35,
        "glow": 0.3,
    },
    "夜": {
        "tint": 0.9,
        "tint_color": "#5566B4",
        "para_dark": 0.6,
        "dark_color": "#3A4A96",
        "diffusion": 0.15,
        "glow": 1.0,
        "halation": 0.2,
    },
    "回忆": {"diffusion": 0.8, "para_light": 0.35, "light_color": "#FFF0D0", "soft": 0.5, "grain": 0.06},
    "水下": {
        "wave": 6.0,
        "tint": 0.5,
        "tint_color": "#6FC0D8",
        "para_light": 0.5,
        "light_color": "#7FE8FF",
        "para_dark": 0.75,
        "dark_color": "#1E5A96",
        "diffusion": 0.35,
    },
    "冲击": {"shake": 9.0, "split": 2.5, "flicker": 0.2},
    "胶片": {"halation": 0.25, "soft": 0.25, "print": 1.0, "grain": 0.1, "dust": 0.4, "weave": 0.6},
}


class _Lens(cel_stand._Stand):
    def __init__(self, tree, image, high, wide):
        pencil_paint._Frame.__init__(self, tree, image, high)
        self.passes = {"Image": image}
        self.frame = self.node("CompositorNodeSceneTime").outputs["Frame"]
        self.off = self.vec("SUBTRACT", self.place, (wide / 2, HIGH / 2, 0.0))  # from the middle
        self.corner = math.hypot(wide, HIGH) / 2

    def held(self, frames):
        return self.math("FLOOR", self.math("DIVIDE", self.frame, float(frames)))

    def between(self, value, low, high):
        inputs = {"Value": value, "From Min": low, "From Max": high}
        return self.node("ShaderNodeMapRange", inputs, clamp=True).outputs[0]

    def moved(self, image, by, edge="Extend"):
        """by: where to, in pixels of a picture 480 high"""
        by = self.vec("SCALE", by, self.unit)
        values = {"Image": image, "Displacement": by, "Extension X": edge, "Extension Y": edge}
        return self.node("CompositorNodeDisplace", values).outputs[0]

    def screen(self, image, light):
        """Light laid over a picture: it takes the dark first and never burns out what is white."""
        room = self.vec("SUBTRACT", (1.0, 1.0, 1.0), self.vec("MINIMUM", image, (1.0, 1.0, 1.0)))
        return self.vec("ADD", image, self.vec("MULTIPLY", light, room))

    def safe(self, image, most=4.0):
        return self.vec("MINIMUM", self.vec("MAXIMUM", image, (0.0, 0.0, 0.0)), (most, most, most))


def _wave(t, image, v, much, depth):
    """Glass with ripples in it. What is nearer than `wave_from` stands before the glass."""
    size = v["wave_size"]
    at = t.vec("MULTIPLY", t.place, (0.3 / size, 0.75 / size, 0.0))  # flatter than wide, as on water
    clock = t.times(t.held(v["wave_hold"]), v["wave_hold"] * v["wave_speed"] / 24.0)
    at = t.vec("ADD", at, t.node("ShaderNodeCombineXYZ", {2: clock}).outputs[0])
    noise = t.node("ShaderNodeTexNoise", {"Vector": at, "Scale": 1.0, "Detail": 0.0}, noise_dimensions="3D")
    noise = noise.outputs["Color"]
    by = t.vec("MULTIPLY", t.vec("SUBTRACT", noise, (0.5, 0.5, 0.5)), (4.0, 2.4, 0.0))
    by = t.vec("SCALE", by, much)
    waved = t.moved(image, by)
    if not v["wave_from"]:
        return waved
    before = t.less(t.between(depth, v["wave_from"], v["wave_from"] * 1.05))
    # The border of a thing is mixed with what is behind it, but has the depth of only one of them.
    before = t.times(t.blur(before, 2.0 + 2.0 / t.unit), 12.0)
    behind = t.less(t.math("MINIMUM", before, 1.0))
    # A ripple beside a near thing would draw that thing into it.
    return t.mix(t.math("MINIMUM", behind, t.parts(t.moved(behind, by))[0]), image, waved)


def _focus(t, image, v, much, depth, near, far):
    """Blurred by how far a thing is off the plane in focus."""
    at = near
    if far is not None:
        turn = t.step(t.frame, float(v["focus_start"]), float(max(v["focus_end"], v["focus_start"] + 1)))
        at = t.math("ADD", near, t.times(t.math("SUBTRACT", far, near), turn))
    off = t.math("DIVIDE", t.math("SUBTRACT", depth, at), t.math("MAXIMUM", depth, 1e-3))
    share = t.math("MINIMUM", t.math("ABSOLUTE", off), 1.0)
    # A drawn line lies half outside its thing, and has the depth of what is behind: it stays as sharp.
    clear = t.math("LESS_THAN", share, 0.12)
    kept = t.math("MINIMUM", t.times(t.blur(clear, 2.0 + 2.0 / t.unit), 12.0), 1.0)
    share = t.math("MINIMUM", share, t.math("MAXIMUM", t.less(kept), t.math("LESS_THAN", off, 0.0)))
    # What is blurred before the plane reaches over the sharp things behind it.
    before = t.times(share, t.math("LESS_THAN", off, 0.0))
    spread = t.math("MULTIPLY", t.blur(before, max(v["defocus"], 1.0) * 0.5), 1.6)
    share = t.math("MINIMUM", t.math("MAXIMUM", share, spread), 1.0)
    wide = t.times(t.times(share, much), t.unit)
    size = t.node("ShaderNodeCombineXYZ", {0: wide, 1: wide}).outputs[0]

    def blur(what):
        return t.node("CompositorNodeBlur", {"Image": what, "Size": size, "Separable": False}).outputs[0]

    # Sharp things give nothing to the blur around them, or they would have a halo.
    weight = t.math("ADD", share, 1e-3)
    soft = t.vec("SCALE", blur(t.vec("SCALE", image, weight)), t.math("DIVIDE", 1.0, blur(weight)))
    return t.either(t.step(wide, 0.2, 1.0), image, soft)


def _para(t, image, v, light, dark):
    angle = math.radians(v["para_angle"])
    along = t.vec("DOT_PRODUCT", t.off, (math.cos(angle), math.sin(angle), 0.0))
    along = t.math("DIVIDE", along, t.corner)
    low = 1.0 - 2.0 * v["para_reach"]
    if dark is not None:
        there = t.times(t.step(t.times(along, -1.0), low, 1.0), dark)
        image = t.vec("MULTIPLY", image, t.either(there, (1.0, 1.0, 1.0), v["dark_color"][:3]))
    if light is not None:
        there = t.times(t.step(along, low, 1.0), light)
        image = t.screen(image, t.vec("SCALE", v["light_color"][:3], there))
    return image


def _burn(t, image, v, glow):
    """Light through a hole in a black mask: what is brighter than `glow_from` spreads far."""
    start = v["glow_from"]
    bright = t.vec("SUBTRACT", t.safe(image, 6.0), (start, start, start))
    bright = t.vec("MAXIMUM", bright, (0.0, 0.0, 0.0))
    for size, share in ((3.0, 0.5), (10.0, 0.4), (32.0, 0.35), (90.0, 0.3)):
        image = t.vec("ADD", image, t.vec("SCALE", t.blur(bright, size), t.times(glow, share)))
    return image


def _split(t, image, much):
    """The lens bends red less and blue more, the further out the more."""
    by = t.vec("SCALE", t.off, t.math("DIVIDE", much, t.corner))
    red, blue = t.moved(image, by), t.moved(image, t.vec("SCALE", by, -1.0))
    here = t.parts(image)
    mixed = {0: t.parts(red)[0], 1: here[1], 2: t.parts(blue)[2], 3: here[3]}
    return t.node("CompositorNodeCombineColor", mixed).outputs[0]


def _shake(t, image, v, much):
    """Another place for every few frames, to and fro; it dies away if it has an end."""
    if v["shake_frames"]:
        first = float(v["shake_start"])
        left = t.math("SUBTRACT", 1.0, t.between(t.frame, first, first + v["shake_frames"]))
        much_now = t.times(t.times(much, left), t.math("GREATER_THAN", t.frame, first - 0.5))
    else:
        much_now = much
    turn = t.held(v["shake_hold"])
    side = t.math("SUBTRACT", 1.0, t.times(t.math("FLOORED_MODULO", turn, 2.0), 2.0))
    lift = t.node("ShaderNodeCombineXYZ", {2: t.times(turn, 7.13)}).outputs[0]
    dice = t.node("ShaderNodeTexWhiteNoise", {"Vector": lift}, noise_dimensions="3D").outputs["Color"]
    dice = t.vec("ADD", t.vec("MULTIPLY", dice, (0.5, 0.5, 0.0)), (0.5, 0.5, 0.0))
    ways = {"上下左右": (0.6, 1.0, 0.0), "上下": (0.0, 1.0, 0.0), "左右": (1.0, 0.0, 0.0)}[v["shake_way"]]
    by = t.vec("SCALE", t.vec("MULTIPLY", dice, ways), t.times(side, much_now))
    # The picture is shot a little closer for the whole cut, so its edge never comes into the frame.
    closer = t.vec("SCALE", t.off, t.math("DIVIDE", much, HIGH / 2 + 1.0))
    return t.moved(image, t.vec("ADD", by, closer))


def _fade(t, image, v, by_hand):
    first, last = v["frames"]
    much = by_hand
    if v["fade_in"]:
        shown = t.between(t.frame, float(first), float(first + v["fade_in"]))
        much = t.math("MAXIMUM", much, t.less(shown))
    if v["fade_out"]:
        much = t.math("MAXIMUM", much, t.between(t.frame, float(last - v["fade_out"]), float(last)))
    return t.mix(much, image, (*v["fade_color"][:3], 1.0))


def _group(scene, v):
    """v: the settings, with colours as numbers and `near` and `far`, the distances in focus."""
    render = scene.render
    high = render.resolution_y * render.resolution_percentage / 100
    wide = HIGH * render.resolution_x / render.resolution_y
    tree = bpy.data.node_groups.new(NAME, "CompositorNodeTree")
    toon_nodes._socket(tree, "Image", "NodeSocketColor", "INPUT")
    toon_nodes._socket(tree, "Image", "NodeSocketColor", "OUTPUT")
    dials = [(key, label, v[key], most) for key, label, most in KEYED if v[key] > 0]
    if v["defocus"] > 0:
        dials += [
            (key, label, v[key], 1e6) for key, label in (("near", "对焦距离"), ("far", "移焦到")) if v[key]
        ]
    dials.append(("fade", "淡出", 0.0, 1.0))
    for _, label, value, most in dials:
        socket = tree.interface.new_socket(label, in_out="INPUT", socket_type="NodeSocketFloat")
        socket.default_value, socket.min_value, socket.max_value = value, 0.0, most
    given = tree.nodes.new("NodeGroupInput").outputs
    on = {key: given[label] for key, label, *_ in dials}
    image = given["Image"]
    t = _Lens(tree, image, high, wide)
    depth = None
    if needs_depth(v):
        layers = t.node("CompositorNodeRLayers")
        layers.scene = scene
        depth = layers.outputs["Depth"]
    if "wave" in on:
        image = _wave(t, image, v, on["wave"], depth)
    alpha = t.parts(image)[3]
    if "defocus" in on:
        image = _focus(t, image, v, on["defocus"], depth, on["near"], on.get("far"))
    if "tint" in on:  # as a coloured cel over the whole frame; lamps burn through it
        lamps = t.vec("MAXIMUM", t.vec("SUBTRACT", image, (1.0, 1.0, 1.0)), (0.0, 0.0, 0.0))
        rest = t.vec("SUBTRACT", image, lamps)
        rest = t.vec("MULTIPLY", rest, t.either(on["tint"], (1.0, 1.0, 1.0), v["tint_color"][:3]))
        image = t.vec("ADD", rest, lamps)
    if "para_light" in on or "para_dark" in on:
        image = _para(t, image, v, on.get("para_light"), on.get("para_dark"))
    if "diffusion" in on:  # a soft copy, its lights lifted, over the sharp one
        soft = t.power(t.safe(image, 1.5), 1.4)
        soft = t.vec("SCALE", t.blur(soft, v["diffusion_size"]), t.times(on["diffusion"], 1.2))
        image = t.screen(image, soft)
    if "glow" in on:
        image = _burn(t, image, v, on["glow"])
    if "cross" in on:
        star = {"Image": t.safe(image, 8.0), "Type": "Streaks", "Threshold": v["glow_from"], "Streaks": 4}
        star |= {"Streaks Angle": math.radians(45.0), "Strength": on["cross"], "Fade": 0.92}
        star |= {"Color Modulation": 0.1, "Iterations": 4, "Quality": "High"}
        image = t.node("CompositorNodeGlare", star).outputs[0]
    if "flicker" in on:
        turn = t.node("ShaderNodeCombineXYZ", {2: t.times(t.held(v["shake_hold"]), 3.77)}).outputs[0]
        dice = t.node("ShaderNodeTexWhiteNoise", {"Vector": turn}, noise_dimensions="3D").outputs["Value"]
        by = t.math("SUBTRACT", t.times(dice, 2.0), 1.0)
        image = t.vec("SCALE", image, t.math("ADD", 1.0, t.times(by, on["flicker"])))
    if any(v[key] > 0 for key in FILM):
        image = cel_stand.film(t, image, v)
    x = t.node("ShaderNodeSeparateXYZ", {0: image}).outputs
    image = t.node("CompositorNodeCombineColor", {0: x[0], 1: x[1], 2: x[2], 3: alpha}).outputs[0]
    if "split" in on:
        image = _split(t, image, on["split"])
    if "shake" in on:
        image = _shake(t, image, v, on["shake"])
    t.node("NodeGroupOutput", {0: _fade(t, image, v, on["fade"])})
    return tree


def needs_depth(v):
    return v["defocus"] > 0 or (v["wave"] > 0 and v["wave_from"] > 0)


def lay(scene, v):
    remove(scene)
    layer = scene.view_layers[0]
    before = layer.use_pass_z
    if needs_depth(v):
        layer.use_pass_z = True
        layer.update()
    try:
        node = overlay.lay(scene, NAME, _group(scene, v))
    except ValueError:
        layer.use_pass_z = before
        raise
    node[DEPTH] = before
    node[SETTINGS] = json.dumps({k: x for k, x in v.items() if k not in COLORS}, default=list)
    node.label = "动画摄影"
    return node


def remove(scene):
    node = overlay.nodes_of(scene).get(NAME)
    if node is None:
        return False
    before = bool(node.get(DEPTH, True))
    overlay.remove(scene, NAME)
    if not before:
        scene.view_layers[0].use_pass_z = False
    return True
