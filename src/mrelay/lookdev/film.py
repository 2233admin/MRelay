# SPDX-License-Identifier: GPL-3.0-only
"""What makes a frame look like a shot from an animated film, beyond the materials: air, light and dust.

Everything here is worked out in the compositor from the finished picture and its depth, or is one object.
"""

from __future__ import annotations

import hashlib
import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import shader_nodes, toon_nodes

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
            "leaks": 0.3, "edges": 0.8, "brush": 0.4, "gleam": 0.8, "wear": 0.0, "wet": 0.0, "sink": 0.0,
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
            "leaks": 0.35, "edges": 0.5, "brush": 0.35, "gleam": 0.0, "wear": 0.4, "wet": 0.0, "sink": 0.0,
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
        "edge": "#B48AA8",
        "bounce": "#8C7C78",
        "leak": ("#FF7A6C", "#D478F0", "#7CF0D8"),
        "dust": ("#FFFFFF", "#FF8CB4"),
        "values": {
            "beams": 0.35, "star": 0.6, "glow": 0.6, "air": 0.2, "grade": 0.5, "paint": 0.0,
            "fringe": 0.0, "rough": 0.45, "shade": 0.7, "dust": 0.25, "blur": 0.3, "rim": 0.2,
            "leaks": 1.0, "edges": 0.7, "brush": 0.5, "gleam": 0.0, "wear": 0.8, "wet": 0.0, "sink": 1.0,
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

PAINT = "MRelay 手绘表面"
PAINT_KEY = "mrelay_paint"

# Lamps mirrored in a smooth top: to the side, towards the viewer, size. A size below nothing is a faint one.
LAMPS = ((0.181, 0.156, 0.0125), (0.198, 0.28, 0.0125), (0.056, 0.122, -0.021), (0.08, 0.344, -0.009),
         (0.368, 0.43, 0.034))  # fmt: skip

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
          float edges, float gleam, float wear, float wet, float sink, float aim,
          vec3 lamp_a, vec3 lamp_b, vec3 lamp_c, vec3 lamp_d, vec3 lamp_e)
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
    drawn *= mix(1.0 + 0.10 * (edge_of_wash - 0.5), 1.0, gleam);
    drawn *= mix(1.0, 0.72 + 0.62 * edge_of_wash * (0.6 + 0.4 * fine), deep * (1.0 - 0.75 * gleam));
    // Nicks: one here and there, a short slanting cut that thins out, with a light chip where it was struck.
    float nick = 0.0, lip = 0.0;
    for (int k = 0; k < 2; k++) {
        vec2 g = p.xy * (k == 0 ? 3.1 : 5.3) + vec2(7.3, 2.9) * float(k);
        vec2 cell = floor(g);
        vec2 luck = fract(sin(vec2(dot(cell, vec2(127.1, 311.7)), dot(cell, vec2(269.5, 183.3)))) * 437.585);
        vec2 q = g - cell - 0.25 - 0.5 * luck;
        q = vec2(q.x * 0.55 + q.y * 0.835, q.y * 0.55 - q.x * 0.835);
        float there = step(0.45, fract(luck.x * 17.0 + luck.y * 9.0));
        float along = q.x / (0.10 + 0.10 * luck.y);
        float cut = smoothstep(1.0, 0.5, abs(q.y) / (0.017 * clamp(1.1 - along, 0.05, 1.0)));
        nick = max(nick, there * cut * step(0.0, along) * step(along, 1.0));
        lip = max(lip, there * smoothstep(0.026, 0.014, length(vec2(q.x + 0.02, q.y * 1.5))));
    }
    color = mix(color, drawn, brush * thing) * mix(1.0, ease, thing);
    float flat_top = smoothstep(0.9, 0.99, normal.z);
    color *= 1.0 - 0.6 * nick * wear * flat_top * thing;
    color = mix(color, color * 1.4 + 0.12, lip * wear * flat_top * thing);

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

    // What a satin surface mirrors, told by the way the sight bounces off: x to the side, y towards the
    // viewer. A lamp seen in a flat top is drawn out along y, so every reflection hangs down the picture.
    vec3 ray = normalize(place - eye);
    vec3 off = reflect(ray, normal) - facing;
    vec3 high = cross(across, facing);
    vec2 seen = vec2(dot(off, across) * aim, dot(off, high));
    float smooth_top = smoothstep(1.3, 0.7, length(off)) * gleam * thing;
    float shaded = 1.0 - lit;
    float run_out = 0.005 * sin(seen.y * 23.0 + 1.0) + 0.002 * sin(seen.y * 71.0);
    float col = cos(6.2832 * (seen.x + run_out - 0.065) / 0.15);

    // The room in it: upright bands, rosy between them and peach or, in shade, blue inside.
    float inside = smoothstep(-0.35, 0.55, col), low = smoothstep(0.10, 0.50, seen.y);
    vec3 rosy = vec3(0.97, 0.86 + 0.10 * low, 1.10 - 0.10 * low), peach = vec3(1.02, 1.13, 0.98);
    color *= mix(vec3(1.0), mix(rosy, peach, max(inside, smoothstep(0.24, 0.36, seen.x))), lit * smooth_top);
    vec3 body = color / max(level, 0.02);
    vec3 pale_sky = mix(cool, vec3(1.0), 0.15);
    float held = smoothstep(0.004, 0.035, level) * shaded * smooth_top;
    float patch = smoothstep(0.35, 0.95, col) * smoothstep(0.08, 0.15, seen.y) * smoothstep(0.34, 0.20,
        seen.y);
    color += pale_sky * 0.11 * patch * held * smoothstep(0.0, -0.1, seen.x);
    float side = smoothstep(-0.17, -0.27, seen.x);
    float cloud = 0.5 + 0.5 * blot(vec3(seen.x * 13.0, seen.y * 6.0, 1.0));
    float ripple = smoothstep(0.1, 0.9, blot(vec3(p.x * 2.2, p.y * 13.0 + p.x * 3.0, 2.0)) * cloud
        + 0.25 * cloud);
    color += (body * 0.10 + pale_sky * (0.05 + 0.30 * cloud * cloud + 0.45 * ripple * cloud)) * (side
        + smoothstep(-0.20, -0.25, seen.x) * 0.6) * held;
    // Sides turned to the window take its light without mirroring it.
    vec3 level_lamp = normalize(vec3(lamp.xy, 0.0001));
    float beside = smoothstep(0.25, 0.95, dot(normal, level_lamp)) * (1.0 - lit);
    color += (pale_sky * 0.10 + body * 0.06) * smoothstep(0.004, 0.035, level) * beside * gleam * thing;

    // Rain that stayed: pools on level ground, darker for being wet, that hold the sky. Soft clouds in it and
    // here and there the low sun, a warm fleck with a pale ring. Dark things show it best.
    float ground = smoothstep(0.985, 0.998, normal.z) * wet * thing * mix(0.10, 1.0, deep)
        * smoothstep(0.045, 0.08, level);
    float pool = smoothstep(-0.10, 0.22, blot(p * 2.1 + vec3(1.0, 6.0, 0.0)) + 0.10 * fine);
    float drift = blot(vec3(seen.x * 7.0 + 2.0, seen.y * 13.0, 3.0));
    drift += 0.35 * blot(vec3(seen.x * 23.0, seen.y * 41.0, 5.0));
    vec3 held_sky = mix(cool * 0.45, vec3(0.62, 0.74, 0.95), smoothstep(-0.15, 0.75, drift));
    float mirror = ground * (0.10 + 0.55 * pool) * smoothstep(-0.35, 0.65, drift);
    color = mix(color * (1.0 - 0.18 * ground * pool), held_sky, mirror * 0.55);
    float low_sun = blot(vec3(seen.x * 11.0 + 4.0, seen.y * 26.0 + 1.0, 9.0)) + 0.12 * fine + 0.10 * grit;
    float ring = smoothstep(0.60, 0.98, low_sun), fleck = smoothstep(0.97, 1.05, low_sun);
    color = mix(color, vec3(0.50, 0.62, 0.90), ring * ground * 0.45);
    color = mix(color, vec3(0.95, 0.56, 0.13), fleck * ground * ground * ground * 0.9);

    // The nearest ground sinks into the cool: a wash whose rim ran.
    float close = smoothstep(0.05, 0.32, seen.y + 0.10 * large + 0.035 * fine + 0.02 * grit)
        * smoothstep(0.5, 0.9, normal.z);
    close *= sink * smoothstep(0.02, 0.12, level) * thing;
    color = mix(color, color * cool * 0.75 + cool * cool * 0.07, close);

    // Small lamps: a round head on a narrower tail, inside a paler stain that dries out further down.
    float heads = 0.0, stains = 0.0;
    for (int k = 0; k < 5; k++) {
        vec3 at = k == 0 ? lamp_a : k == 1 ? lamp_b : k == 2 ? lamp_c : k == 3 ? lamp_d : lamp_e;
        vec2 q = (seen - at.xy) / max(abs(at.z), 0.0001);
        q.x += 0.10 * sin(q.y * 1.7 + at.x * 40.0) + 0.05 * sin(q.y * 4.3 + 2.0);
        float firm = at.z > 0.0 ? 1.0 : 0.45;
        float head = smoothstep(1.12, 0.86, length(q * vec2(1.0, 0.85)));
        float tail = smoothstep(0.78, 0.52, abs(q.x)) * smoothstep(-0.1, 0.3, q.y) * smoothstep(4.0, 1.2,
            q.y);
        float wide = 1.75 + 0.22 * sin(q.y * 1.3 + 0.6);
        float stain = smoothstep(wide + 0.16, wide - 0.16, length(vec2(q.x, min(q.y, 0.0))));
        heads = max(heads, max(head, tail * 0.75) * firm);
        stains = max(stains, stain * (0.35 + 0.65 * smoothstep(9.0, 1.5, q.y)) * smoothstep(13.0, 4.0,
            q.y) * firm);
    }
    float mirrored = lit * gleam * thing;
    vec3 stained = color * vec3(1.03, 1.22, 1.02) + 0.02 * warm;
    vec3 shone = mix(vec3(1.0, 0.70, 0.44), warm, 0.2);
    color = mix(color, max(stained, color), stains * mirrored * 0.9);
    color = mix(color, max(shone, color), heads * mirrored * 0.9);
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
    if any(f[name] for name in ("brush", "edges", "gleam", "wear", "wet", "sink")):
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
        # A low step seen from its high side hides its own wall, so nothing folds there. One over the depth
        # runs straight across any flat face, and jumps at the step.
        ends = t.math("ADD", t.math("DIVIDE", 1.0, near), t.math("DIVIDE", 1.0, far))
        jump = t.math("ABSOLUTE", t.math("SUBTRACT", t.math("MULTIPLY", ends, depth), 2.0))
        fold = t.math("ADD", fold, t.math("MULTIPLY", t.step(jump, 0.0008, 0.0025), whole))
    # The steps of the passes would show as beads on a thin line.
    bend, fold = (
        t.node("CompositorNodeBlur", {"Image": line, "Size": (step, step)}).outputs[0]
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
        "wet",
        "sink",
        "aim",
    )
    given = {k: tuple(f[k]) if isinstance(f[k], (list, tuple)) else f[k] for k in names}
    # Building is slow, and slower still with every node, so the paint is a group of its own, kept while its
    # numbers change. Colours, lamps and whatever is off are built in.
    moves = {k for k in names if k not in ("warm", "cool") and given[k] != 0.0}
    fixed = {k: v for k, v in given.items() if k not in moves}
    fixed |= {f"lamp_{letter}": lamp for letter, lamp in zip("abcde", LAMPS, strict=True)}
    given = {k: given[k] for k in sorted(moves)}
    given |= {"color": image, "depth": depth, "place": layer.outputs["Position"], "normal": normal}
    given |= {"bend": bend, "fold": fold}
    group = t.node("CompositorNodeGroup", node_tree=_paint(given, fixed))
    for name, value in given.items():
        t.put(group.inputs[name], value)
    return group.outputs["Result"]


def _paint(takes, fixed):
    """The group for these inputs, the one already here if nothing that is built in has changed."""
    key = hashlib.sha256(repr((SURFACE, list(takes), sorted(fixed.items()))).encode()).hexdigest()[:16]
    for tree in bpy.data.node_groups:
        if tree.get(PAINT_KEY) == key:
            return tree
    tree = bpy.data.node_groups.new(PAINT, "CompositorNodeTree")
    parts = {p.name: p.size for p in shader_nodes.interface(*_entry())[0]}
    for name in takes:
        kind = "Color" if name == "color" else ("Float" if parts[name] == 1 else "Vector")
        tree.interface.new_socket(name, in_out="INPUT", socket_type=f"NodeSocket{kind}")
    tree.interface.new_socket("Result", in_out="OUTPUT", socket_type="NodeSocketColor")
    t = toon_nodes._Tree(tree)
    i = t.node("NodeGroupInput").outputs
    result = shader_nodes.draw(t, SURFACE, **{k: i[k] for k in takes}, **fixed)["Result"]
    t.node("NodeGroupOutput", {"Result": result})
    shader_nodes.tidy(tree)
    tree[PAINT_KEY] = key
    return tree


def _entry():
    program = shader_nodes.parse(SURFACE)
    return program, program.entry("")


def forget():
    """Drops the kept groups that nothing uses."""
    for tree in [g for g in bpy.data.node_groups if PAINT_KEY in g and not g.users]:
        bpy.data.node_groups.remove(tree)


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
