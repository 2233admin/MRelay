# SPDX-License-Identifier: GPL-3.0-only
"""What makes a frame look like a shot from an animated film, beyond the materials: air, light and dust.

Everything here is worked out in the compositor from the finished picture and its depth, or is one object.
"""

from __future__ import annotations

import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import shader_nodes

DUST = "MRelay Film Dust"

# Laid over the finished picture. Off unless asked for: the look of the things themselves comes first.
OVERLAY = ("beams", "star", "leaks", "dust", "air", "grade", "paint", "glow")

# Values of each mood. air: how much far things sink into the haze. Colours are display hex.
MOODS = {
    "sunset": {
        "label": "夕照：暖光斜照进来，阴影发紫发蓝",
        "sun": (-1.15, 0.62),  # round from the camera, up
        "sun_color": "#FFF0E4",
        "sky": ("#A888AC", "#FFD2B4"),
        "haze": "#5B5478",
        "warm": "#FFB070",
        "cool": "#5A5C9C",
        "beam": "#FFD0A0",
        "shade": "#62526C",
        "edge": "#C99DBC",
        "bounce": "#574E60",
        "leak": ("#FF9A7A", "#8A6CFF", "#FFC46A"),
        "dust": ("#FFE2B8", "#FFC890"),
        "values": {
            "beams": 0.35, "star": 0.25, "glow": 0.45, "air": 0.35, "grade": 0.6, "paint": 0.0,
            "fringe": 0.36, "rough": 0.12, "shade": 1.0, "dust": 0.15, "blur": 0.3, "rim": 0.15,
            "leaks": 0.3, "edges": 0.8, "brush": 0.4, "gleam": 0.8, "wear": 0.0,
        },
    },
    "spring": {
        "label": "逆光：光从斜后方穿过来，远处是一层层蓝影",
        "sun": (-2.45, 0.7),
        "sun_color": "#FFF0DC",
        "sky": ("#3D93EA", "#BFE6FF"),
        "haze": "#445A94",
        "warm": "#F7B8D8",
        "cool": "#3C5CB4",
        "beam": "#CFE0FF",
        "shade": "#5E6CA8",
        "edge": "#D88C84",
        "bounce": "#8A6C7C",
        "leak": ("#FF9ADC", "#58A8FF", "#A8F0E0"),
        "dust": ("#FFFFFF", "#FFC4DC"),
        "values": {
            "beams": 0.55, "star": 0.8, "glow": 0.5, "air": 0.75, "grade": 0.65, "paint": 0.5,
            "fringe": 0.18, "rough": 0.35, "shade": 0.6, "dust": 0.6, "blur": 1.0, "rim": 0.9,
            "leaks": 0.35, "edges": 0.5, "brush": 0.35, "gleam": 0.0, "wear": 0.4,
        },
    },
    "dream": {
        "label": "彩光：品红、橙、青几种光漏进画面，暗部是蓝影",
        "sun": (2.2, 0.75),
        "sun_color": "#FFF4E4",
        "sky": ("#7C8CE8", "#D8FFF0"),
        "haze": "#5868A8",
        "warm": "#D8FFEC",
        "cool": "#5462B0",
        "beam": "#E8FFF4",
        "shade": "#6470B0",
        "edge": "#C8A49C",
        "bounce": "#8C7C78",
        "leak": ("#FF7A6C", "#D478F0", "#7CF0D8"),
        "dust": ("#FFFFFF", "#FF8CB4"),
        "values": {
            "beams": 0.35, "star": 0.6, "glow": 0.6, "air": 0.2, "grade": 0.5, "paint": 0.0,
            "fringe": 0.0, "rough": 0.45, "shade": 0.7, "dust": 0.25, "blur": 0.3, "rim": 0.2,
            "leaks": 1.0, "edges": 1.0, "brush": 0.8, "gleam": 0.0, "wear": 0.8,
        },
    },
}  # fmt: skip

AIR = """
float wave(float x) { return 0.5 + 0.5 * sin(x); }

vec3 main(vec3 color, float depth, vec3 at, float aspect, vec3 sun, float near, float far,
          vec3 haze, float air,
          vec3 warm, vec3 cool, float grade, vec3 beam, float beams)
{
    vec2 wide = vec2(aspect, 1.0);
    vec2 p = (at.xy - sun.xy) * wide, to = (vec2(0.5) - sun.xy) * wide;
    float away = length(p), reach = length(to) + 0.5 * length(wide);
    float close = clamp(1.0 - away / reach, 0.0, 1.0);

    float empty = step(100000.0, depth);

    // Far things keep their drawing and lose their colour to the air, more so low down.
    float level = dot(color, vec3(0.2126, 0.7152, 0.0722));
    float deep = smoothstep(near, far, depth) * (1.0 - empty) * air;
    vec3 veiled = haze * (0.35 + 1.5 * level) + haze * 0.35 * (1.0 - at.y);
    color = mix(color, veiled, deep * (1.0 - 0.75 * smoothstep(0.45, 1.0, level)));

    // Warm where the light comes in, cool where it does not; dark parts lean cool, bright ones warm.
    float side = smoothstep(0.1, 0.95, close);
    float bright = smoothstep(0.04, 0.6, dot(color, vec3(0.2126, 0.7152, 0.0722)));
    vec3 dark = color * mix(vec3(1.0), cool * 1.9, 0.75) + cool * 0.03;
    vec3 pale = color * mix(vec3(1.0), warm * 1.35, 0.15);
    color = mix(color, mix(dark, pale, bright), grade);
    color += mix(warm, vec3(1.0), 0.35) * side * side * 0.55 * grade * max(1.0 - color, vec3(0.0));

    // Shafts fan out from the light. What stands near the camera is in front of most of them.
    float turn = atan(p.y, p.x);
    float shafts = wave(turn * 47.0 + 0.7) * wave(turn * 83.0 + 2.1);
    shafts += 0.7 * wave(turn * 171.0) * wave(turn * 29.0 + 4.0) + 0.4 * wave(turn * 13.0 + 1.0);
    shafts = shafts * shafts * 0.4 * smoothstep(0.0, 0.7, close) * (0.7 + 0.3 * wave(away * 5.0 + turn));
    float behind = 0.25 + 0.75 * max(smoothstep(0.6 * near, far, depth), empty);
    color += beam * shafts * behind * beams * 0.75 * max(1.15 - color, vec3(0.0));
    return color;
}
"""

# What a painter adds on the surfaces themselves. All of it comes from the place and the direction of each
# point, so it needs nothing from the materials.
SURFACE = """
float blot(vec3 p)
{
    vec3 q = p + 0.9 * sin(p.yzx * 1.7 + vec3(1.3, 0.2, 2.9)) + 0.45 * sin(p.zxy * 3.9 + vec3(0.4, 4.1,
        1.7));
    float a = sin(q.x * 1.3 + 0.5) * sin(q.y * 1.7 + 1.9) * sin(q.z * 1.5 + 0.8);
    float b = sin(q.x * 3.7 + 2.0) * sin(q.y * 3.1 + 0.3) * sin(q.z * 4.3 + 1.2);
    return a + 0.5 * b;
}

vec3 main(vec3 color, float depth, vec3 place, vec3 normal, float bend, float fold, vec3 eye, vec3 lamp,
          vec3 facing, vec3 across, vec3 middle, float size, vec3 warm, vec3 cool, float brush,
          float edges, float gleam, float wear, float aim)
{
    float thing = 1.0 - step(100000.0, depth);
    vec3 p = place / size;
    float level = dot(color, vec3(0.2126, 0.7152, 0.0722));
    float lit = smoothstep(0.06, 0.4, level);

    // No surface is one flat colour: it runs from the side of the lamp to the far side.
    float run = clamp(dot(place - middle, normalize(vec3(lamp.xy, 0.0001))) / size, -1.0, 1.0);
    float ease = 1.0 + 0.12 * run * brush;

    // Pigment that ran: broad soft patches, a finer mottle, some warmer and some cooler.
    float large = blot(p * 1.6), fine = blot(p * 6.0 + 3.0), grit = blot(p * 21.0 + 5.0);
    float hue = clamp(0.5 + large * 0.9 + 0.3 * fine, 0.0, 1.0);
    vec3 tint = mix(cool * 0.35 + 0.78, warm * 0.16 + 0.88, hue) * mix(vec3(1.0), vec3(1.0,
        1.0 - 0.07 * run, 1.0 + 0.10 * run), lit);
    float deep = 1.0 - smoothstep(0.05, 0.3, level);
    float edge_of_wash = smoothstep(-0.02, 0.05, blot(p * 2.6 + vec3(4.0, 1.0, 0.0)) + 0.25 * grit);
    vec3 drawn = color * tint * (1.0 + 0.14 * large + 0.07 * fine + 0.04 * grit);
    drawn *= mix(1.0 + 0.10 * (edge_of_wash - 0.5), 0.72 + 0.62 * edge_of_wash * (0.6 + 0.4 * fine), deep);
    // Nicks and short strokes, a few, dark with a light lip on the side away from the lamp.
    vec3 q = vec3(p.x * 0.8 + p.y * 0.6, p.y * 0.8 - p.x * 0.6, p.z) * vec3(9.0, 34.0, 20.0);
    float few = smoothstep(0.30, 0.55, blot(p * 3.3 + 11.0));
    float nick = smoothstep(0.62, 0.80, blot(q)) * few;
    float lip = smoothstep(0.62, 0.80, blot(q + vec3(0.0, 0.5, 0.0))) * few * (1.0 - nick);
    color = mix(color, drawn, brush * thing) * mix(1.0, ease, thing);
    color *= 1.0 + (0.45 * lip - 0.42 * nick) * wear * thing;

    // Folds are pressed in with a dark line of the thing's own colour,
    // a wide soft one under a thin firm one.
    float pressed = smoothstep(0.12, 0.7, fold);
    color = mix(color, color * color * 0.35 + cool * 0.012, pressed * edges * 0.85 * thing);

    // Edges that stand out carry a light line: firm towards the lamp, broken where the light runs out.
    float broken = smoothstep(-0.10, 0.12, blot(p * 5.0 + 7.0) + 0.5 * blot(p * 19.0 + 2.0));
    float turned = smoothstep(-0.35, 0.45, dot(normal, lamp));
    float line = smoothstep(0.16, 0.42, bend) * mix(broken * 0.35, 0.22 + 0.78 * broken, turned);
    vec3 pale = mix(color, vec3(1.0), 0.35 + 0.25 * deep) * mix(vec3(1.0), warm, 0.25) + color * 0.6;
    color = mix(color, max(pale * (0.35 + 0.65 * max(lit, turned * broken)), color * 2.1),
        line * edges * 0.9 * thing);

    // What a satin surface mirrors. Towards the light the window: a broad pale field, and shade gets
    // its cool lights from it. On the other side small lamps, two and two, each a drop with a softer rim.
    vec3 ray = normalize(place - eye);
    vec3 off = reflect(ray, normal) - facing;
    vec3 high = cross(across, facing);
    float x = dot(off, across) * aim, y = dot(off, high);
    float streaks = 0.5 + 0.5 * blot(vec3(p.x * 1.1, p.y * 3.4, p.z) + vec3(2.0, 5.0, 0.0));
    float window = smoothstep(-0.02, -0.42, x) * smoothstep(-0.9, 0.1, y) * smoothstep(1.2, 0.5,
        length(off));
    vec3 body = color / max(level, 0.02) * 0.32;
    vec3 pale_sky = mix(cool, vec3(1.0), 0.25);
    color += mix(pale_sky, body, 0.62) * smoothstep(0.004, 0.035, level) * window * (0.45 + 0.75
        * streaks * streaks) * (1.0 - 0.8 * lit) * gleam * 0.85 * thing;
    // Sides turned to the window take its light without mirroring it.
    vec3 level_lamp = normalize(vec3(lamp.xy, 0.0001));
    float beside = smoothstep(0.25, 0.95, dot(normal, level_lamp)) * (1.0 - lit);
    color += mix(pale_sky, body, 0.65) * smoothstep(0.004, 0.035, level) * beside * gleam * 0.35 * thing;
    float drops = 0.0;
    for (int k = 0; k < 4; k++) {
        vec2 at = k == 0 ? vec2(0.184, 0.18) : k == 1 ? vec2(0.200, 0.30) : k == 2 ? vec2(0.082,
            0.35) : vec2(0.056, 0.15);
        float tall = (y - at.y) / 0.036;
        float slim = (x - at.x) / (0.016 + 0.007 * smoothstep(-0.6, 0.6, tall));
        float near = exp(-0.5 * (slim * slim + tall * tall));
        drops = max(drops, (0.45 * smoothstep(0.08, 0.3, near) + 0.55 * smoothstep(0.45, 0.62, near))
            * (k < 2 ? 1.0 : 0.45));
    }
    vec3 shown = mix(color * vec3(1.05, 1.5, 1.15), warm, 0.25);
    color = mix(color, max(shown, color), drops * gleam * lit * thing);
    return color;
}
"""

# Coloured light that got in at the sides of the lens. Screened: it lifts dark parts and never burns out.
LEAKS = """
float blob(vec2 p, vec2 at, vec2 wide)
{
    vec2 d = (p - at) / wide;
    return exp(-dot(d, d));
}

vec3 main(vec3 color, vec3 at, float aspect, float flip, vec3 first, vec3 second, vec3 third, float amount)
{
    vec2 p = vec2(mix(at.x, 1.0 - at.x, flip) * aspect, at.y);
    float far = aspect;
    vec3 light = first * (blob(p, vec2(0.02, 0.92), vec2(0.42, 0.34))
        + 0.35 * blob(p, vec2(0.0, 0.45), vec2(0.3, 0.3)));
    light += second * (blob(p, vec2(0.25 * far, 0.02), vec2(0.38, 0.4))
        + 0.5 * blob(p, vec2(0.62 * far, 0.8), vec2(0.2, 0.34)));
    light += third * (blob(p, vec2(0.97 * far, 0.95), vec2(0.5, 0.42))
        + 0.3 * blob(p, vec2(far, 0.5), vec2(0.28, 0.3)));
    light *= amount * 0.55;
    vec3 held = clamp(color, 0.0, 1.0);
    vec3 screened = 1.0 - (1.0 - held) * (1.0 - clamp(light, 0.0, 0.9));
    // Part of it takes the colour over, or pale stone would only go white.
    vec3 taken = color * (0.55 + light * 0.9);
    float share = clamp(dot(light, vec3(0.6)), 0.0, 0.55);
    return mix(screened + max(color - 1.0, vec3(0.0)), taken + light * 0.12, share);
}
"""

SOFT = """
vec3 main(vec3 color, vec3 blurred, float amount)
{
    // The old trick of a diffusion filter: the picture and its blurred self, screened, with the greys held.
    vec3 a = clamp(color, 0.0, 1.0), b = clamp(blurred, 0.0, 1.0);
    vec3 both = 1.0 - (1.0 - a) * (1.0 - b * b);
    return mix(color, max(both, color) * 0.94, amount);
}
"""


SKY = """
vec3 main(vec3 view, float camera, vec3 toward, vec3 top, vec3 low, vec3 ground, vec3 warm)
{
    vec3 ray = normalize(-view);
    vec3 above = mix(low, top, smoothstep(-0.03, 0.32, ray.z));
    float near = max(dot(ray, toward), 0.0);
    above += warm * (0.22 * pow(near, 6.0) + 3.0 * pow(near, 160.0));
    // Below the horizon the camera sees sky all the same; metal mirrors dark ground there.
    return mix(above, ground, smoothstep(0.02, -0.12, ray.z) * (1.0 - camera));
}
"""


def sky(world, toward, top, low, ground, warm):
    """A sky as the background, brightest towards the light, dark ground below for metal to mirror."""
    from .toon_nodes import _Tree

    tree = world.node_tree
    tree.nodes.clear()
    t = _Tree(tree)
    view = t.node("ShaderNodeNewGeometry").outputs["Incoming"]
    seen = t.node("ShaderNodeLightPath").outputs["Is Camera Ray"]
    given = {"toward": tuple(toward), "top": top, "low": low, "ground": ground, "warm": warm}
    given = {k: tuple(v) for k, v in given.items()}
    color = shader_nodes.draw(t, SKY, view=view, camera=seen, **given)["Result"]
    t.node("ShaderNodeOutputWorld", {0: t.node("ShaderNodeBackground", {"Color": color}).outputs[0]})


def before_glare(t, image, layer, f):
    """Painted distance, haze, warm and cool, shafts of light."""
    depth = layer.outputs["Depth"]
    if f["paint"]:
        size = max(2.0, f["height"] * 0.006)
        drawn = t.node("CompositorNodeKuwahara", {"Image": image, "Size": size}).outputs[0]
        away = t.step(depth, f["near"], f["far"])
        away = t.math("MULTIPLY", away, t.math("LESS_THAN", depth, 100000.0))
        image = t.mix(t.math("MULTIPLY", away, f["paint"]), image, drawn)
    at = t.node("CompositorNodeImageCoordinates", {"Image": image}).outputs["Normalized"]
    if f["brush"] or f["edges"] or f["gleam"]:
        image = _surface(t, image, layer, f)
    names = ("aspect", "sun", "near", "far", "haze", "air")
    given = {name: f[name] for name in (*names, "warm", "cool", "grade", "beam", "beams")}
    given = {k: tuple(v) if isinstance(v, (list, tuple)) else v for k, v in given.items()}
    return shader_nodes.draw(t, AIR, color=image, depth=depth, at=at, **given)["Result"]


def _surface(t, image, layer, f):
    """Paint on the surfaces. An edge stands out where the normals on its two sides turn apart."""
    normal = layer.outputs["Normal"]
    bend, fold, step = 0.0, 0.0, max(1.0, f["height"] / 600)
    depth = layer.outputs["Depth"]
    for axis, (x, y) in (("across", (step, 0.0)), ("high", (0.0, step))):
        one, two = (
            t.node("CompositorNodeTranslate", {"Image": normal, "X": x * k, "Y": y * k}).outputs[0]
            for k in (-1.0, 1.0)
        )
        opened = t.vec("DOT_PRODUCT", t.vec("SUBTRACT", one, two), tuple(f[axis]))
        # Across a gap in depth two things meet and no edge is there.
        near, far = (
            t.node("CompositorNodeTranslate", {"Image": depth, "X": x * k, "Y": y * k}).outputs[0]
            for k in (-1.0, 1.0)
        )
        gap = t.math("ABSOLUTE", t.math("SUBTRACT", near, far))
        whole = t.math("LESS_THAN", gap, t.math("MULTIPLY", depth, 0.02))
        bend = t.math("ADD", bend, t.math("MULTIPLY", t.math("MAXIMUM", opened, 0.0), whole))
        shut = t.math("MAXIMUM", t.math("MULTIPLY", opened, -1.0), 0.0)
        fold = t.math("ADD", fold, t.math("MULTIPLY", shut, whole))
    # The steps of the passes would show as beads on a thin line.
    bend, fold = (
        t.node("CompositorNodeBlur", {"Image": line, "Size": (step * 0.7, step * 0.7)}).outputs[0]
        for line in (bend, fold)
    )
    names = (
        "eye",
        "lamp",
        "facing",
        "across",
        "middle",
        "size",
        "warm",
        "cool",
        "brush",
        "edges",
        "gleam",
        "wear",
        "aim",
    )
    given = {k: tuple(f[k]) if isinstance(f[k], (list, tuple)) else f[k] for k in names}
    place = layer.outputs["Position"]
    return shader_nodes.draw(
        t, SURFACE, color=image, depth=depth, place=place, normal=normal, bend=bend, fold=fold, **given
    )["Result"]


def after_glare(t, image, f):
    """Stars on the brightest spots, then the soft glow over everything."""
    if f["leaks"]:
        at = t.node("CompositorNodeImageCoordinates", {"Image": image}).outputs["Normalized"]
        colors = dict(zip(("first", "second", "third"), map(tuple, f["leak"]), strict=True))
        flip = float(f["sun"][0] < 0.5)
        given = {"aspect": f["aspect"], "flip": flip, "amount": f["leaks"], **colors}
        image = shader_nodes.draw(t, LEAKS, color=image, at=at, **given)["Result"]
    if f["star"]:
        for count, turn, size in ((2, 0.0, 1.0), (4, 0.6, 0.45)):
            glare = {
                "Image": image, "Type": "Streaks", "Quality": "High", "Threshold": f["bright"],
                "Strength": f["star"] * size, "Streaks": count, "Streaks Angle": turn, "Iterations": 4,
                "Fade": 0.93 if count == 2 else 0.88, "Color Modulation": 0.1,
            }  # fmt: skip
            image = t.node("CompositorNodeGlare", glare).outputs[0]
    if f["glow"]:
        size = f["height"] * 0.035
        blurred = t.node("CompositorNodeBlur", {"Image": image, "Size": (size, size)}).outputs[0]
        image = shader_nodes.draw(t, SOFT, color=image, blurred=blurred, amount=f["glow"])["Result"]
    return image


def sun_on_screen(scene, camera, sun):
    """Where the light comes into the frame, in parts of its width and height from the lower left corner."""
    ray = camera.matrix_world.to_quaternion().inverted() @ (
        sun.matrix_world.to_quaternion() @ Vector((0, 0, 1))
    )
    side = Vector((ray.x, ray.y))
    if side.length < 0.05:
        side = Vector((0.0, 1.0))
    side = side.normalized() * 1.15
    return [0.5 + side.x, 0.5 + side.y, 0.0]


def dust(scene, camera, distance, amount, colors, blown):
    """Bright specks and petals drifting before the camera. The same ones each time."""
    clear_dust(scene)
    count = int(420 * amount)
    if not count:
        return None
    rng = np.random.default_rng(7)
    frame = [Vector(c) for c in camera.data.view_frame(scene=scene)]
    reach = max(abs(c.x / c.z) for c in frame), max(abs(c.y / c.z) for c in frame)
    depth = distance * rng.uniform(0.35, 2.6, count)
    centre = np.stack([rng.uniform(-1.15, 1.15, count) * depth * reach[0],
                       rng.uniform(-1.15, 1.15, count) * depth * reach[1], -depth], axis=1)  # fmt: skip
    size = distance * reach[1] * 0.0085 * rng.lognormal(0.0, 0.45, count)
    sides = 6
    turn = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    disc = np.stack([np.cos(turn), np.sin(turn) * 0.62, 0 * turn], axis=1)
    lean = np.linalg.qr(rng.normal(size=(count, 3, 3)) + np.eye(3) * 1.4)[0]
    points = centre[:, None] + np.einsum("nij,kj->nki", lean, disc) * size[:, None, None]
    mesh = bpy.data.meshes.new(DUST)
    faces = np.arange(count * sides).reshape(count, sides).tolist()
    mesh.from_pydata(points.reshape(-1, 3).tolist(), [], faces)
    pick = rng.random(count)
    shade = np.where(pick[:, None] < 0.55, colors[0], colors[1]) * rng.uniform(1.0, 2.6, count)[:, None]
    layer = mesh.color_attributes.new("Color", "FLOAT_COLOR", "CORNER")
    layer.data.foreach_set("color", np.repeat(np.c_[shade, np.ones(count)], sides, axis=0).ravel())
    mat = bpy.data.materials.new(DUST)
    tree = mat.node_tree
    tree.nodes.clear()
    color = tree.nodes.new("ShaderNodeVertexColor")
    color.layer_name = "Color"
    glow, out = tree.nodes.new("ShaderNodeEmission"), tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(color.outputs[0], glow.inputs[0])
    tree.links.new(glow.outputs[0], out.inputs[0])
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(DUST, mesh)
    obj[DUST] = True
    scene.collection.objects.link(obj)
    obj.matrix_world = camera.matrix_world.copy()
    obj.visible_shadow = False
    obj.visible_diffuse = obj.visible_glossy = False
    # A slow drift off to the side and down, in the camera's plane.
    for axis, speed in ((0, blown * 0.0016), (2, -0.0011)):
        drive = obj.driver_add("delta_location", axis).driver
        drive.expression = f"frame * {speed * distance:.6g}"
    return obj


def clear_dust(scene):
    for obj in [o for o in scene.objects if o.get(DUST)]:
        mesh, mats = obj.data, list(obj.data.materials)
        bpy.data.objects.remove(obj)
        if not mesh.users:
            bpy.data.meshes.remove(mesh)
        for mat in mats:
            if mat and not mat.users:
                bpy.data.materials.remove(mat)


def turned(camera, around, up):
    """The turn of a sun that stands that far round from behind the camera, and that high."""
    back = camera.matrix_world.to_quaternion() @ Vector((0, 0, 1))
    base = math.atan2(back.y, back.x) + around
    way = Vector((math.cos(base) * math.cos(up), math.sin(base) * math.cos(up), math.sin(up)))
    return Matrix.LocRotScale(None, way.to_track_quat("Z", "Y"), None)
