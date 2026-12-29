# SPDX-License-Identifier: GPL-3.0-only
"""The toon look as MaterialX: one node definition made of standard nodes, and the materials that use it.

No bpy and no MaterialX library here (Blender's Python has none). The graph must stay the same sum as
toon_nodes.core_group; tests/blender/test_toon.py evaluates it against a Blender render.

Vectors are Blender's: right-handed, Z up, metres. What is not a surface (cast shadow, outline, shells,
post) stays outside. A host feeds the key light, its `shadow`, and `fill_light`, the sum of its other lights;
the rest is in the JSON next to the file.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

VERSION = "1.39"
NODE = "mrelay_toon"
SCENE = "NG_toon_scene"
SCENE_INPUTS = {
    "light_direction": ("vector3", (0.0, -0.7071, 0.7071)),
    "light_color": ("color3", (1.0, 1.0, 1.0)),
    "shadow": ("float", 1.0),
    "fill_light": ("color3", (0.0, 0.0, 0.0)),
    "up_direction": ("vector3", (0.0, 0.0, 1.0)),
}
COLORS = {"Base Color": (0.8, 0.8, 0.8), "Shade Tint": (0.62, 0.58, 0.74), "Emission": (0.0, 0.0, 0.0)}
FLOATS = {
    "Threshold": 0.5,
    "Softness": 0.03,
    "Deep Shade": 0.25,
    "Cast Shadow": 1.0,
    "Edge Glow": 0.0,
    "Specular": 0.0,
    "Specular Size": 0.3,
    "Hair Ring": 0.0,
    "Ring Width": 0.12,
    "Metal": 0.0,
    "Rim": 0.25,
    "Rim Width": 0.25,
    "Round": 0.0,
    "Flat": 0.0,
    "Fill": 1.0,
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
    def __init__(self, parent):
        self.parent, self.count = parent, 0

    def add(self, node, kind, **inputs):
        """inputs: a _Ref, or (type, value); strings are uniform string inputs."""
        self.count += 1
        ref = _Ref(f"{node}{self.count}", kind)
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
            return v if isinstance(v, _Ref) else ("color3", v)

        return self.add("mix", "color3", bg=color(a), fg=color(b), mix=self._arg(factor))

    def tint(self, a, rgb):
        return self.add("multiply", "color3", in1=a, in2=("color3", rgb))

    def z(self, a):
        return self.add("extract", "float", in_=a, index=("integer", 2))


def _definition(root):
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
    g, i = _Graph(graph), refs
    base = i["base_color"]
    aim, normal, up = g.unit(i["light_direction"]), g.unit(i["normal"]), g.unit(i["up_direction"])
    # viewdirection points from the eye to the surface.
    view = g.mul(g.add("viewdirection", "vector3", space="world"), -1)

    from_head = g.unit(g.minus(g.add("position", "vector3", space="object"), i["head_center"]))
    ball = g.unit(g.add("transformnormal", "vector3", in_=from_head, fromspace="object", tospace="world"))
    smooth = g.unit(g.plus(g.mul(normal, g.minus(1, i["round"])), g.mul(ball, i["round"])))
    # Take 0.7 of the light's upward part away on a face.
    drop = g.mul(up, g.mul(g.dot(aim, up), g.mul(i["round"], 0.7)))
    half = g.plus(g.mul(g.dot(smooth, g.unit(g.minus(aim, drop))), 0.5), 0.5)
    cast = g.minus(1, g.mul(i["cast_shadow"], g.minus(1, i["shadow"])))

    low, high = g.minus(i["threshold"], i["softness"]), g.plus(i["threshold"], i["softness"])
    lit = g.mul(g.step(half, low, high), cast)
    deep = g.step(half, g.minus(low, 0.3), g.minus(high, 0.3))
    shade = g.mul(base, i["shade_tint"])
    deeper = g.mix(i["deep_shade"], shade, g.mul(shade, i["shade_tint"]))
    color = g.mix(lit, g.mix(deep, deeper, shade), g.mul(base, i["light_color"]))
    band = g.mul(g.mul(lit, g.minus(1, lit)), g.mul(i["edge_glow"], 4))
    color = g.mix(band, color, g.tint(base, (1.0, 0.5, 0.38)))

    mirrored = g.add("reflect", "vector3", in_=g.mul(view, -1), normal=normal)
    sky = g.step(g.dot(mirrored, up), -0.12, 0.3)
    metal = g.mul(base, g.mix(sky, (0.22, 0.2, 0.28), (1.45, 1.45, 1.5)))
    metal = g.mix(g.mul(g.minus(1, lit), 0.5), metal, shade)
    color = g.mix(i["metal"], color, metal)

    color = g.plus(color, g.mul(base, g.mul(i["fill_light"], i["fill"])))

    halfway = g.unit(g.plus(aim, view))
    edge = g.minus(1, g.mul(i["specular_size"], 0.15))
    gloss = g.mul(g.mul(g.step(g.dot(normal, halfway), edge, g.plus(edge, 0.01)), i["specular"]), lit)

    grow = g.unit(
        g.add(
            "transformnormal",
            "vector3",
            in_=("vector3", (0.0, 0.0, 1.0)),
            fromspace="object",
            tospace="world",
        )
    )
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
    rim = g.mul(g.step(g.minus(1, g.dot(normal, view)), start, g.plus(start, 0.08)), i["rim"])
    rim = g.mul(rim, g.plus(g.mul(lit, 0.75), 0.25))

    # Blender's Add blend with a factor over 1 is held at 1.
    def capped(value):
        return g.add("clamp", "float", in_=value)

    pale = g.mix(0.5, base, (1.0, 1.0, 1.0))
    color = g.plus(color, g.mul(pale, capped(ring)))
    color = g.plus(color, g.mul(pale, capped(rim)))
    color = g.plus(color, g.mul(i["light_color"], capped(gloss)))
    color = g.plus(g.mix(i["flat"], color, base), i["emission"])
    shader = g.add(
        "surface_unlit", "surfaceshader", emission=(1.0,), emission_color=color, opacity=i["alpha"]
    )
    ET.SubElement(graph, "output", name="out", type="surfaceshader", nodename=shader)


def build(materials: list[dict], scene: dict, assign: list[tuple[str, str]]) -> str:
    """materials: {name, part, values: {socket: value}, textures: {socket: file}, pbr: {input: value}}."""
    root = ET.Element("materialx", version=VERSION, colorspace="lin_rec709")
    _definition(root)
    shared = ET.SubElement(root, "nodegraph", name=SCENE)
    for name, (kind, default) in SCENE_INPUTS.items():
        node = ET.SubElement(shared, "constant", name=f"c_{name}", type=kind)
        ET.SubElement(node, "input", name="value", type=kind, value=text(scene.get(name, default)))
        ET.SubElement(shared, "output", name=name, type=kind, nodename=f"c_{name}")

    for m in materials:
        name, wired = m["name"], {}
        for socket, file in m.get("textures", {}).items():
            ref = f"{name}_{key(socket)}"
            color = socket != "Normal"
            image = ET.SubElement(root, "image", name=f"{ref}_image", type="color3" if color else "vector3")
            extra = {"colorspace": "srgb_texture"} if color else {}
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
            put(toon, key(socket), "float", values[socket])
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
            put(pbr, target, "float", value)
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
