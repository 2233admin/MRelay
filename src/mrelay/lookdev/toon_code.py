# SPDX-License-Identifier: GPL-3.0-only
"""The toon look as shader source, for a web page (GLSL ES 3.0) and for Unreal (HLSL, a Custom node).

Written from toon_mtlx.key_light, the very sum the MaterialX graph is built from, so the three cannot
drift apart. view_code gives the last step, the scene's view transform, as a lookup table.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import ClassVar

from . import toon_mtlx
from .toon_mtlx import _Ref

STRUCT = "MRelayToon"
SIZE = 65  # points along each side of the view table
AP1 = (  # linear Rec.709 to ACEScg
    (0.6130974, 0.3395231, 0.0473795),
    (0.0701937, 0.9163539, 0.0134524),
    (0.0206156, 0.1095698, 0.8698146),
)
WIDTH = {"float": 1, "color3": 3, "vector3": 3}
HEADER = """// Written by MRelay. Do not edit: export the look again.
//
// Fill a MRelayToon and call mrelay_toon(t): the colour a point shows, in the scene's linear colour space
// ({space}). Show it unlit, then apply mrelay_view_point and the table in view.cube.
//
// Vectors are world space, right-handed, Z up. {axes}
//   normal, view         unit vectors; view points from the surface to the eye
//   place                the point in object space, metres
//   axis_x, _y, _z       the object's own axes in world space (the character faces -Y)
//   light_direction      from the surface to the key light
//   shadow               1 lit, 0 in the key light's shadow
//   fill_light           what the other lights bring to the point, added up
//   occlusion            1 open, 0 in a crease
//   rim_line, ridge      1 on the outer edge / on edges that bend away; 0 without such a pass
//   matcap, face_map, face_map_flipped   samples of those pictures; see look.mtlx for their coordinates
// Mirror reflection is the host's: add it with weight t.reflection and t.roughness.
"""
AXES = {
    "glsl": "In three.js (Y up) pass (x, -z, y).",
    "hlsl": "In Unreal (left-handed, centimetres) pass (x, -y, z), positions times 0.01.",
}
NOISE = """
uint mrelay_turn(uint x, int k) { return (x << uint(k)) | (x >> uint(32 - k)); }

// Perlin noise with Bob Jenkins' hash: the one Blender and MaterialX use.
float mrelay_corner(ivec3 cell, vec3 p)
{
  uint seed = 0xdeadbeefu + 25u;
  uint a = seed + uint(cell.x), b = seed + uint(cell.y), c = seed + uint(cell.z);
  c ^= b; c -= mrelay_turn(b, 14);
  a ^= c; a -= mrelay_turn(c, 11);
  b ^= a; b -= mrelay_turn(a, 25);
  c ^= b; c -= mrelay_turn(b, 16);
  a ^= c; a -= mrelay_turn(c, 4);
  b ^= a; b -= mrelay_turn(a, 14);
  c ^= b; c -= mrelay_turn(b, 24);
  uint h = c & 15u;
  float u = h < 8u ? p.x : p.y;
  float v = h < 4u ? p.y : ((h == 12u || h == 14u) ? p.x : p.z);
  return ((h & 1u) != 0u ? -u : u) + ((h & 2u) != 0u ? -v : v);
}

float mrelay_noise(vec3 p)
{
  vec3 low = floor(p);
  ivec3 cell = ivec3(low);
  vec3 f = p - low;
  vec3 w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  float sum = 0.0;
  for (int n = 0; n < 8; n++) {
    ivec3 o = ivec3(n & 1, (n >> 1) & 1, (n >> 2) & 1);
    vec3 at = vec3(o);
    vec3 k = at * w + (1.0 - at) * (1.0 - w);
    sum += k.x * k.y * k.z * mrelay_corner(cell + o, f - at);
  }
  return sum * 0.982;
}
"""
HLSL_NAMES = {"ivec3": "int3", "vec3": "float3", "mix(": "lerp("}


class _Code(toon_mtlx._Graph):
    """Takes the calls that build the MaterialX graph and writes a line of source for each."""

    BINARY: ClassVar = {"multiply": "*", "add": "+", "subtract": "-", "divide": "/"}
    CALL: ClassVar = {
        "dotproduct": "dot({in1}, {in2})",
        "max": "max({in1}, {in2})",
        "min": "min({in1}, {in2})",
        "normalize": "normalize({in})",
        "smoothstep": "smoothstep({low}, {high}, {in})",
        "mix": "mix({bg}, {fg}, {mix})",
        "extract": "{in}.z",
        "absval": "abs({in})",
        "floor": "floor({in})",
        "exp": "exp({in})",
        "clamp": "clamp({in}, 0.0, 1.0)",
        "reflect": "reflect({in}, {normal})",
        "ifgreater": "({value1} > {value2} ? {in1} : {in2})",
        "noise3d": "(mrelay_noise({position}) * {amplitude} + {pivot})",
        "position": "t.place",
        "viewdirection": "(-t.view)",
        "transformnormal": "({in}.x * t.axis_x + {in}.y * t.axis_y + {in}.z * t.axis_z)",
    }

    def __init__(self, tone):
        super().__init__(None, tone=tone)
        self.lines = []

    def add(self, node, kind, **inputs):
        self.count += 1
        ref = _Ref(f"v{self.count}", kind)
        args = {}
        for name, value in inputs.items():
            if isinstance(value, toon_mtlx._In):
                value = f"t.{_member(value)}"
            elif not isinstance(value, str):
                numbers = value[1] if isinstance(value[0], str) else value[:1]
                value = _literal(numbers)
            args["in" if name == "in_" else name] = value
        if node in self.BINARY:
            source = f"{args['in1']} {self.BINARY[node]} {args['in2']}"
        else:
            source = self.CALL[node].format_map(args)
        self.lines.append(f"  {'float' if WIDTH[kind] == 1 else 'vec3'} {ref} = {source};")
        return ref


def _member(name) -> str:
    return "flat_look" if name == "flat" else name  # flat is a word of GLSL's own


def _literal(value) -> str:
    if isinstance(value, int):
        return str(value)
    parts = [f"{float(v):.7g}" for v in value]
    parts = [p if any(c in p for c in ".e") else p + ".0" for p in parts]
    return parts[0] if len(parts) == 1 else f"vec3({', '.join(parts)})"


def _fields() -> dict[str, tuple[str, tuple | None]]:
    fields = {toon_mtlx.key(k): ("color3", v) for k, v in toon_mtlx.COLORS.items()}
    fields |= {toon_mtlx.key(k): ("float", (v,)) for k, v in toon_mtlx.FLOATS.items()}
    fields["head_center"] = ("vector3", (0.0, 0.0, 0.0))
    fields |= {k: (kind, v if kind != "float" else (v,)) for k, (kind, v) in toon_mtlx.SCENE_INPUTS.items()}
    fields |= {k: ("vector3", None) for k in ("normal", "view", "place")}
    axes = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    return fields | {f"axis_{a}": ("vector3", v) for a, v in zip("xyz", axes, strict=True)}


def source(language: str, space: str, to_rec709, tone) -> str:
    """language: glsl or hlsl. to_rec709 and tone: 3 x 3 rows, from the scene's colour space to linear
    Rec.709 and the other way."""
    fields = _fields()
    g = _Code(tone)
    color = toon_mtlx.key_light(g, {name: toon_mtlx._In(name, kind) for name, (kind, _) in fields.items()})[0]
    out = [HEADER.format(space=space, axes=AXES[language]), f"struct {STRUCT}", "{"]
    out += [
        f"  {'float' if WIDTH[kind] == 1 else 'vec3'} {_member(name)};" for name, (kind, _) in fields.items()
    ]
    out += ["};", "", "// Every input at its default; normal, view and place are always yours.", ""]
    out += [f"{STRUCT} mrelay_toon_defaults()", "{", f"  {STRUCT} t;"]
    out += [f"  t.{_member(name)} = {_literal(v or (0.0, 0.0, 1.0))};" for name, (_, v) in fields.items()]
    out += ["  return t;", "}", NOISE, f"vec3 mrelay_toon({STRUCT} t)", "{", *g.lines]
    out += [f"  return max({color}, vec3(0.0, 0.0, 0.0));", "}", "", _view_point(to_rec709), ""]
    text = "\n".join(out)
    if language == "hlsl":
        for ours, theirs in HLSL_NAMES.items():
            text = text.replace(ours, theirs)
        text = "#pragma once\n" + text.replace("float3(o)", "float3(o.x, o.y, o.z)").replace(
            "int3(low)", "int3(int(low.x), int(low.y), int(low.z))"
        )
    return text


def _view_point(to_rec709) -> str:
    rows = [[sum(AP1[r][k] * to_rec709[k][c] for k in range(3)) for c in range(3)] for r in range(3)]
    dots = ", ".join(f"dot(c, {_literal(row)})" for row in rows)
    plain = ", ".join(f"dot(c, {_literal(row)})" for row in to_rec709)
    return f"""// Where a colour lies in view.cube, 0 to 1 along each side: its ACEScct value.
// Sample the table with linear filtering at p * {SIZE - 1}.0 / {SIZE}.0 + 0.5 / {SIZE}.0; that is the pixel.
vec3 mrelay_view_point(vec3 c)
{{
  c = vec3({dots});
  vec3 low = c * 10.5402377 + 0.0729055;
  vec3 high = (log2(max(c, vec3(0.0000001, 0.0000001, 0.0000001))) + 9.72) / 17.52;
  c.x = c.x > 0.0078125 ? high.x : low.x;
  c.y = c.y > 0.0078125 ? high.y : low.y;
  c.z = c.z > 0.0078125 ? high.z : low.z;
  return clamp(c, 0.0, 1.0);
}}

float mrelay_srgb(float v) {{ return v > 0.0031308 ? 1.055 * pow(v, 1.0 / 2.4) - 0.055 : v * 12.92; }}

// The plain sRGB display (Blender's Standard view), exact where the table rounds off the clipping at white.
vec3 mrelay_standard(vec3 c)
{{
  c = clamp(vec3({plain}), 0.0, 1.0);
  return vec3(mrelay_srgb(c.x), mrelay_srgb(c.y), mrelay_srgb(c.z));
}}"""


def cube(table, title: str) -> str:
    """table: SIZE ** 3 display colours, red running fastest. ACEScct in, display values out."""
    rows = "\n".join(" ".join(f"{v:.6f}" for v in row) for row in table)
    return f'TITLE "{title}"\nLUT_3D_SIZE {SIZE}\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n{rows}\n'


def page(materials: list[dict], light: dict, background, glsl: str, table: bytes, plain: bool) -> str:
    """A web page of material balls, drawn with the same source.

    table: the view table as RGB bytes. plain: the scene shows colours through the untouched Standard view.
    """
    balls = []
    for m in materials:
        values = {toon_mtlx.key(k): v for k, v in m["values"].items()}
        # The page has no ray to trace and no pictures; the rim falls back to the slope.
        values |= {"rim_reach": 0.0, "face_map_use": 0.0}
        if "Matcap" in m.get("textures", {}):
            values["matcap_strength"] = 0.0
        balls.append({"name": m["name"], "values": values, "pictures": sorted(m.get("textures", {}))})
    data = {
        "balls": balls,
        "light": light,
        "background": list(background or (0.58, 0.62, 0.7))[:3],
        "size": SIZE,
        "plain": plain,
        "table": base64.b64encode(table).decode(),
    }
    page = Path(__file__).with_name("toon_page.html").read_text(encoding="utf-8")
    fields = "\n".join(
        f"uniform {'float' if WIDTH[kind] == 1 else 'vec3'} u_{name};"
        for name, (kind, _) in _fields().items()
        if name not in ("normal", "view", "place")
    )
    fill = "\n".join(
        f"  t.{_member(name)} = u_{name};" for name in _fields() if name not in ("normal", "view", "place")
    )
    safe = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    for mark, value in (("/*FIELDS*/", fields), ("/*FILL*/", fill), ("/*TOON*/", glsl), ("/*DATA*/", safe)):
        page = page.replace(mark, value)
    return page
