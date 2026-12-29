# SPDX-License-Identifier: GPL-3.0-only
"""The toon look as MaterialX: one node definition made of standard nodes, and the materials that use it.

No bpy and no MaterialX library here (Blender's Python has none). The graph must stay the same sum as
toon_nodes.core_group; tests/blender/test_toon.py evaluates it against a Blender render.

Vectors are Blender's: right-handed, Z up, metres. What is not a surface (outline, shells, post) is
in the JSON next to the file. What needs the scene comes from the host: the key light, its `shadow`,
`fill_light` (the sum of the other lights), `occlusion` (1 is open), `rim_line`, the rim of even width,
and `ridge` (1 on edges that bend away). `matcap`, `face_map` and
`face_map_flipped` are samples too: the first by the normal seen from the camera, the last with the
picture mirrored left to right.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET

VERSION = "1.39"
NODE = "mrelay_toon"
SCENE = "NG_toon_scene"
HATCH = (0.6, 0.5, 0.62)  # as in toon_nodes
SAME = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
SCENE_INPUTS = {
    "light_direction": ("vector3", (0.0, -0.7071, 0.7071)),
    "light_color": ("color3", (1.0, 1.0, 1.0)),
    "shadow": ("float", 1.0),
    "fill_light": ("color3", (0.0, 0.0, 0.0)),
    "occlusion": ("float", 1.0),
    "rim_line": ("float", 0.0),
    "ridge": ("float", 0.0),
    "up_direction": ("vector3", (0.0, 0.0, 1.0)),
}
COLORS = {
    "Base Color": (0.8, 0.8, 0.8),
    "Shade Tint": (0.62, 0.58, 0.74),
    "Emission": (0.0, 0.0, 0.0),
    "Sheen Color": (1.0, 1.0, 1.0),
    "Matcap": (0.5, 0.5, 0.5),
}
FLOATS = {
    "Threshold": 0.5,
    "Softness": 0.03,
    "Deep Shade": 0.25,
    "Deep Step": 0.3,
    "Wobble": 0.0,
    "Wobble Scale": 8.0,
    "Hatch": 0.0,
    "Hatch Scale": 60.0,
    "Contact": 0.0,
    "Contact Distance": 0.05,
    "Cast Shadow": 1.0,
    "Edge Glow": 0.0,
    "Specular": 0.0,
    "Specular Size": 0.3,
    "Hair Ring": 0.0,
    "Ring Width": 0.12,
    "Metal": 0.0,
    "Rim": 0.25,
    "Rim Width": 0.25,
    "Rim Reach": 0.0,
    "Reflection": 0.0,
    "Roughness": 0.3,
    "Round": 0.0,
    "Flat": 0.0,
    "Fill": 1.0,
    "Strand Shine": 0.0,
    "Strand Width": 0.12,
    "Sheen": 0.0,
    "Edge Light": 0.0,
    "Matcap Strength": 0.0,
    "Face Map Use": 0.0,
    "Face Map": 0.5,
    "Face Map Flipped": 0.5,
    "Face Map Mirrored": 0.0,
    "Alpha": 1.0,
}


def key(socket: str) -> str:
    """The MaterialX input of a Blender socket: "Shade Tint" is shade_tint."""
    return socket.lower().replace(" ", "_")


def ident(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_")
    return clean if re.match(r"[A-Za-z]", clean) else f"M_{clean}"


def text(value) -> str:
    return ", ".join(f"{v:.7g}" for v in value) if isinstance(value, (tuple, list)) else f"{value:.7g}"


class _Ref(str):
    """Name of a node in the graph, with its type."""

    kind: str

    def __new__(cls, name, kind):
        ref = super().__new__(cls, name)
        ref.kind = kind
        return ref


class _In(_Ref):
    """An input of the node definition."""


class _Graph:
    def __init__(self, parent, prefix="", tone=SAME):
        """tone: rows of the matrix that takes the formula's own Rec.709 colours to the file's space."""
        self.parent, self.prefix, self.count, self.tone = parent, prefix, 0, tone

    def _toned(self, rgb):
        return tuple(sum(w * c for w, c in zip(row, rgb, strict=True)) for row in self.tone)

    def add(self, node, kind, **inputs):
        """inputs: a _Ref, or (type, value); strings are uniform string inputs."""
        self.count += 1
        ref = _Ref(f"{self.prefix}{node}{self.count}", kind)
        element = ET.SubElement(self.parent, node, name=ref, type=kind)
        for name, value in inputs.items():
            name = "in" if name == "in_" else name
            if isinstance(value, _In):
                ET.SubElement(element, "input", name=name, type=value.kind, interfacename=str(value))
            elif isinstance(value, _Ref):
                ET.SubElement(element, "input", name=name, type=value.kind, nodename=str(value))
            elif isinstance(value, str):
                ET.SubElement(element, "input", name=name, type="string", value=value)
            else:
                vtype, v = value if isinstance(value[0], str) else ("float", value[0])
                ET.SubElement(element, "input", name=name, type=vtype, value=text(v))
        return ref

    @staticmethod
    def _arg(value):
        return (
            value
            if isinstance(value, _Ref)
            else (("vector3", value) if isinstance(value, tuple) else (float(value),))
        )

    def two(self, node, a, b, kind=None):
        kind = kind or (a.kind if isinstance(a, _Ref) else b.kind)
        return self.add(node, kind, in1=self._arg(a), in2=self._arg(b))

    def mul(self, a, b):
        return self.two("multiply", a, b)

    def plus(self, a, b):
        return self.two("add", a, b)

    def minus(self, a, b):
        return self.two("subtract", a, b)

    def dot(self, a, b):
        return self.two("dotproduct", a, b, "float")

    def unit(self, a):
        return self.add("normalize", "vector3", in_=a)

    def step(self, value, low, high):
        return self.add("smoothstep", "float", in_=value, low=self._arg(low), high=self._arg(high))

    def mix(self, factor, a, b):
        def color(v):
            return v if isinstance(v, _Ref) else ("color3", self._toned(v))

        return self.add("mix", "color3", bg=color(a), fg=color(b), mix=self._arg(factor))

    def tint(self, a, rgb):
        return self.add("multiply", "color3", in1=a, in2=("color3", self._toned(rgb)))

    def z(self, a):
        return self.add("extract", "float", in_=a, index=("integer", 2))


def key_light(g, i):
    """What a point shows, with its normal and base colour. g builds: a graph here, source in toon_code."""
    aim, normal, up = g.unit(i["light_direction"]), g.unit(i["normal"]), g.unit(i["up_direction"])
    # viewdirection points from the eye to the surface.
    view = g.mul(g.add("viewdirection", "vector3", space="world"), -1)
    away = g.minus(1, g.dot(normal, view))
    veil = g.mul(g.mul(g.two("max", away, 0), g.two("max", away, 0)), i["sheen"])
    base = g.mix(veil, i["base_color"], i["sheen_color"])

    def axis(x, y, z):
        return g.unit(
            g.add(
                "transformnormal", "vector3", in_=("vector3", (x, y, z)), fromspace="object", tospace="world"
            )
        )

    place = g.add("position", "vector3", space="object")
    from_head = g.unit(g.minus(place, i["head_center"]))
    ball = g.unit(g.add("transformnormal", "vector3", in_=from_head, fromspace="object", tospace="world"))
    smooth = g.unit(g.plus(g.mul(normal, g.minus(1, i["round"])), g.mul(ball, i["round"])))
    # Take 0.7 of the light's upward part away on a face.
    drop = g.mul(up, g.mul(g.dot(aim, up), g.mul(i["round"], 0.7)))
    half = g.plus(g.mul(g.dot(smooth, g.unit(g.minus(aim, drop))), 0.5), 0.5)
    grow = axis(0.0, 0.0, 1.0)
    level = g.unit(g.minus(aim, g.mul(grow, g.dot(aim, grow))))
    left = g.add(
        "ifgreater", "float", value1=g.dot(level, axis(1.0, 0.0, 0.0)), value2=(0.0,), in1=(1.0,), in2=(0.0,)
    )
    left = g.add("absval", "float", in_=g.minus(left, i["face_map_mirrored"]))
    side = g.add("mix", "float", bg=i["face_map_flipped"], fg=i["face_map"], mix=left)
    ahead = g.dot(level, axis(0.0, -1.0, 0.0))
    turned = g.two("max", g.minus(0.5, g.mul(ahead, 0.5)), 0.001, "float")
    turned = g.two("min", turned, 0.999, "float")
    twice = g.mul(turned, 2)
    painted = g.step(side, g.two("max", g.minus(twice, 1), 0, "float"), g.two("min", twice, 1, "float"))
    painted = g.plus(painted, g.mul(g.two("max", ahead, 0, "float"), 0.5))
    half = g.add("mix", "float", bg=half, fg=painted, mix=i["face_map_use"])
    noise = g.add(
        "noise3d", "float", amplitude=(0.5,), pivot=(0.0,), position=g.mul(place, i["wobble_scale"])
    )
    half = g.plus(half, g.mul(noise, i["wobble"]))
    cast = g.minus(1, g.mul(i["cast_shadow"], g.minus(1, i["shadow"])))

    low, high = g.minus(i["threshold"], i["softness"]), g.plus(i["threshold"], i["softness"])
    crease = g.step(g.minus(1, i["occlusion"]), 0.25, 0.5)
    clear = g.minus(1, g.mul(crease, i["contact"]))
    lit = g.mul(g.mul(g.step(half, low, high), cast), clear)
    deep = g.mul(g.step(half, g.minus(low, i["deep_step"]), g.minus(high, i["deep_step"])), clear)
    stripe = g.mul(g.add("dotproduct", "float", in1=place, in2=("vector3", HATCH)), i["hatch_scale"])
    stripe = g.minus(stripe, g.add("floor", "float", in_=stripe))
    stripe = g.add("absval", "float", in_=g.minus(g.mul(stripe, 2), 1))
    stripe = g.mul(g.step(stripe, 0.55, 0.7), i["hatch"])
    shade = g.mul(base, i["shade_tint"])
    shade = g.mix(stripe, shade, g.mul(shade, i["shade_tint"]))
    deeper = g.mix(i["deep_shade"], shade, g.mul(shade, i["shade_tint"]))
    color = g.mix(lit, g.mix(deep, deeper, shade), g.mul(base, i["light_color"]))
    band = g.mul(g.mul(lit, g.minus(1, lit)), g.mul(i["edge_glow"], 4))
    color = g.mix(band, color, g.tint(base, (1.0, 0.5, 0.38)))

    mirrored = g.add("reflect", "vector3", in_=g.mul(view, -1), normal=normal)
    sky = g.step(g.dot(mirrored, up), -0.12, 0.3)
    sky = g.mix(sky, (0.22, 0.2, 0.28), (1.45, 1.45, 1.5))
    metal = g.mul(base, g.mix(i["matcap_strength"], sky, g.mul(i["matcap"], 2)))
    metal = g.mul(metal, g.minus(1, g.mul(i["reflection"], 0.6)))
    metal = g.mix(lit, g.mul(metal, i["shade_tint"]), metal)
    color = g.mix(i["metal"], color, metal)

    room = g.mul(clear, g.minus(1, g.mul(g.step(g.dot(smooth, aim), -0.1, 0.1), 0.8)))
    color = g.plus(color, g.mul(base, g.mul(g.mul(i["fill_light"], i["fill"]), room)))

    halfway = g.unit(g.plus(aim, view))
    edge = g.minus(1, g.mul(i["specular_size"], 0.15))
    gloss = g.mul(g.mul(g.step(g.dot(normal, halfway), edge, g.plus(edge, 0.01)), i["specular"]), lit)

    strand = g.unit(g.minus(grow, g.mul(normal, g.dot(grow, normal))))
    around = g.mul(
        g.add("normalize", "vector3", in_=g.add("position", "vector3", space="object")), (14.0, 14.0, 0.0)
    )
    jag = g.add("noise3d", "float", amplitude=(0.125,), pivot=(0.0,), position=around)
    off = g.add("absval", "float", in_=g.plus(g.dot(strand, halfway), jag))
    ring = g.minus(1, g.step(off, g.mul(i["ring_width"], 0.7), i["ring_width"]))
    ring = g.mul(ring, g.step(g.z(from_head), 0.1, 0.35))
    ring = g.mul(ring, g.mul(i["hair_ring"], g.plus(g.mul(lit, 0.8), 0.2)))

    start = g.minus(1, i["rim_width"])
    square = g.two("divide", -1, g.mul(i["strand_width"], i["strand_width"]), "float")

    def gleam(shift):
        lean = g.plus(g.dot(strand, halfway), g.mul(g.dot(normal, halfway), shift))
        lean = g.mul(lean, 1 / math.sqrt(1 + shift * shift))
        lean = g.add("exp", "float", in_=g.mul(g.mul(lean, lean), square))
        return g.mul(lean, g.mul(i["strand_shine"], lit))

    slope = g.step(away, start, g.plus(start, 0.08))
    even = g.add("ifgreater", "float", value1=i["rim_reach"], value2=(0.0,), in1=i["rim_line"], in2=slope)
    rim = g.mul(even, i["rim"])
    rim = g.mul(rim, g.plus(g.mul(lit, 0.75), 0.25))

    # Blender's Add blend with a factor over 1 is held at 1.
    def capped(value):
        return g.add("clamp", "float", in_=value)

    pale = g.mix(0.5, base, (1.0, 1.0, 1.0))
    color = g.plus(color, g.mul(pale, capped(ring)))
    color = g.plus(color, g.mul(pale, capped(rim)))
    color = g.plus(color, g.mul(i["light_color"], capped(gloss)))
    color = g.plus(color, g.mul(pale, g.mul(gleam(0), 0.5)))
    color = g.plus(color, g.mul(base, g.mul(gleam(0.2), 0.6)))
    color = g.plus(color, g.mul(pale, g.mul(g.mul(i["ridge"], i["edge_light"]), lit)))
    color = g.plus(g.mix(i["flat"], color, base), i["emission"])
    return color, normal, base


def _definition(root, tone):
    nodedef = ET.SubElement(
        root, "nodedef", name=f"ND_{NODE}", node=NODE, nodegroup="npr", version="1.0", isdefaultversion="true"
    )
    refs = {}

    def declare(name, kind, value=None, **extra):
        attrs = {"name": name, "type": kind, **extra}
        if value is not None:
            attrs["value"] = text(value)
        ET.SubElement(nodedef, "input", attrs)
        refs[name] = _In(name, kind)

    for name, value in COLORS.items():
        declare(key(name), "color3", value)
    declare("normal", "vector3", defaultgeomprop="Nworld")
    declare("head_center", "vector3", (0.0, 0.0, 0.0))
    for name, value in FLOATS.items():
        declare(key(name), "float", value)
    for name, (kind, value) in SCENE_INPUTS.items():
        declare(name, kind, value)
    ET.SubElement(nodedef, "output", name="out", type="surfaceshader")

    graph = ET.SubElement(root, "nodegraph", name=f"NG_{NODE}", nodedef=f"ND_{NODE}")
    g, i = _Graph(graph, tone=tone), refs
    color, normal, base = key_light(g, i)
    mirror = g.add(
        "generalized_schlick_bsdf",
        "BSDF",
        weight=i["reflection"],
        color0=g.mix(i["metal"], (0.04, 0.04, 0.04), base),
        color90=g.mix(i["metal"], (0.04, 0.04, 0.04), base),
        roughness=g.add("roughness_anisotropy", "vector2", roughness=i["roughness"]),
        normal=normal,
    )
    glow = g.add("uniform_edf", "EDF", color=color)
    shader = g.add("surface", "surfaceshader", bsdf=mirror, edf=glow, opacity=i["alpha"])
    ET.SubElement(graph, "output", name="out", type="surfaceshader", nodename=shader)


def _picture_place(root, name, socket, bump):
    """Where a point looks a scene picture up; None for the plain texture coordinates."""
    g = _Graph(root, f"{name}_{key(socket)}_")
    if socket == "Face Map Flipped":
        uv = g.add("texcoord", "vector2")
        uv = g.add("multiply", "vector2", in1=uv, in2=("vector2", (-1.0, 1.0)))
        return g.add("add", "vector2", in1=uv, in2=("vector2", (1.0, 0.0)))
    if socket != "Matcap":
        return None
    normal = _Ref(bump, "vector3") if bump else g.add("normal", "vector3", space="world")
    view = g.mul(g.add("viewdirection", "vector3", space="world"), -1)
    right = g.unit(g.add("crossproduct", "vector3", in1=("vector3", (0.0, 0.0, 1.0)), in2=view))
    top = g.add("crossproduct", "vector3", in1=view, in2=right)
    across, high = (g.plus(g.mul(g.dot(normal, axis), 0.49), 0.5) for axis in (right, top))
    return g.add("combine2", "vector2", in1=across, in2=high)


def build(
    materials: list[dict], scene: dict, assign: list[tuple[str, str]], space: str = "lin_rec709", tone=SAME
) -> str:
    """materials: {name, part, values: {socket: value}, textures: {socket: file}, pbr: {input: value}}."""
    root = ET.Element("materialx", version=VERSION, colorspace=space)
    _definition(root, tone)
    shared = ET.SubElement(root, "nodegraph", name=SCENE)
    for name, (kind, default) in SCENE_INPUTS.items():
        node = ET.SubElement(shared, "constant", name=f"c_{name}", type=kind)
        ET.SubElement(node, "input", name="value", type=kind, value=text(scene.get(name, default)))
        ET.SubElement(shared, "output", name=name, type=kind, nodename=f"c_{name}")

    for m in materials:
        name, wired = m["name"], {}
        for socket, file in sorted(m.get("textures", {}).items(), key=lambda t: t[0] != "Normal"):
            ref = f"{name}_{key(socket)}"
            color = socket != "Normal"
            kind = "float" if socket in FLOATS else "color3" if color else "vector3"
            place = _picture_place(root, name, socket, wired.get("Normal"))
            image = ET.SubElement(root, "image", name=f"{ref}_image", type=kind)
            if place:
                ET.SubElement(image, "input", name="texcoord", type="vector2", nodename=place)
            extra = {"colorspace": "srgb_texture"} if kind == "color3" else {}
            ET.SubElement(image, "input", {"name": "file", "type": "filename", "value": file, **extra})
            wired[socket] = f"{ref}_image"
            if not color:
                bump = ET.SubElement(root, "normalmap", name=ref, type="vector3")
                ET.SubElement(bump, "input", name="in", type="vector3", nodename=f"{ref}_image")
                wired[socket] = ref

        def put(node, target, kind, value, socket=None, wired=wired):
            if socket in wired:
                ET.SubElement(node, "input", name=target, type=kind, nodename=wired[socket])
            elif value is not None:
                ET.SubElement(node, "input", name=target, type=kind, value=text(value))

        toon = ET.SubElement(root, NODE, name=f"{name}_shader", type="surfaceshader")
        values = m["values"]
        for socket in COLORS:
            put(toon, key(socket), "color3", tuple(values[socket])[:3], socket)
        put(toon, "normal", "vector3", None, "Normal")
        put(toon, "head_center", "vector3", tuple(values["Head Center"]))
        for socket in FLOATS:
            put(toon, key(socket), "float", values[socket], socket)
        for scene_input, (kind, _) in SCENE_INPUTS.items():
            ET.SubElement(toon, "input", name=scene_input, type=kind, nodegraph=SCENE, output=scene_input)
        surface = ET.SubElement(root, "surfacematerial", name=name, type="material")
        ET.SubElement(surface, "input", name="surfaceshader", type="surfaceshader", nodename=f"{name}_shader")

        # The same material for renderers that light surfaces themselves.
        pbr = ET.SubElement(root, "open_pbr_surface", name=f"{name}_pbr_shader", type="surfaceshader")
        put(pbr, "base_color", "color3", tuple(values["Base Color"])[:3], "Base Color")
        put(pbr, "geometry_normal", "vector3", None, "Normal")
        put(pbr, "geometry_opacity", "float", values["Alpha"])
        for target, value in m.get("pbr", {}).items():
            put(
                pbr,
                target,
                "float",
                value,
                {"base_metalness": "Metal", "specular_roughness": "Roughness"}[target],
            )
        surface = ET.SubElement(root, "surfacematerial", name=f"{name}_pbr", type="material")
        ET.SubElement(
            surface, "input", name="surfaceshader", type="surfaceshader", nodename=f"{name}_pbr_shader"
        )

    for look, suffix in (("toon", ""), ("pbr", "_pbr")):
        element = ET.SubElement(root, "look", name=look)
        for n, (geom, material) in enumerate(assign):
            ET.SubElement(
                element, "materialassign", name=f"{look}_assign{n}", geom=geom, material=material + suffix
            )
    ET.indent(root)
    return '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def _value(raw: str):
    numbers = tuple(float(v) for v in raw.split(","))
    return numbers[0] if len(numbers) == 1 else numbers


def space(source: str) -> str:
    """The linear colour space the numbers of a file are in."""
    return ET.fromstring(source).get("colorspace", "lin_rec709")


def parse(source: str) -> dict[str, dict]:
    """Reads the toon materials back: name -> {values, textures}, sockets under Blender's names."""
    if "<!DOCTYPE" in source or "<!ENTITY" in source:
        raise ValueError("MaterialX 文件里不能有 DOCTYPE")
    try:
        root = ET.fromstring(source)
    except ET.ParseError as error:
        raise ValueError(f"不是有效的 MaterialX 文件：{error}") from None
    if root.tag != "materialx":
        raise ValueError("不是 MaterialX 文件")
    files = {
        node.get("name"): field.get("value")
        for node in root.findall("image")
        for field in node.findall("input")
        if field.get("name") == "file"
    }
    bumps = {
        node.get("name"): files.get(node.find("input").get("nodename")) for node in root.findall("normalmap")
    }
    shaders = {node.get("name"): node for node in root.findall(NODE)}
    sockets = {key(s): s for s in (*COLORS, *FLOATS, "Head Center", "Normal")}
    out = {}
    for material in root.findall("surfacematerial"):
        link = material.find("input[@name='surfaceshader']")
        node = shaders.get(link.get("nodename")) if link is not None else None
        if node is None:
            continue
        values = {**{k: (*v,) for k, v in COLORS.items()}, **FLOATS, "Head Center": (0.0, 0.0, 0.0)}
        textures = {}
        for field in node.findall("input"):
            socket = sockets.get(field.get("name"))
            if socket is None:
                continue
            if field.get("value") is not None:
                values[socket] = _value(field.get("value"))
            else:
                file = files.get(field.get("nodename")) or bumps.get(field.get("nodename"))
                if file:
                    textures[socket] = file
        out[material.get("name")] = {"values": values, "textures": textures}
    return out
