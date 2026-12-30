# SPDX-License-Identifier: GPL-3.0-only
"""A material that is one scale from dark to light, cut into zones, the way Pencil+ 4 Material works.

Written after its public manual, nodes and code our own. How light a place is comes from every lamp of the
scene, its shadows and the world. A zone covers a stretch of the scale; where a gap is left between two, one
goes over into the other. Positions and colours lie in groups of their own that many materials can share.
"""

from __future__ import annotations

import math

import bpy

from . import cel_nodes, toon_nodes

NODE = "MRelay 色阶材质"
SOURCE = "mrelay_zone_material_source"
MOST = 16
GREY = (0.2126, 0.7152, 0.0722)
IDS = 8
PASS = "zone_{}"  # an AOV with the colour of the zones of one ID, and one with where they are
SHINE = "zone_highlight"
BLENDS = {
    "正常": "MIX",
    "相加": "ADD",
    "滤色": "SCREEN",
    "相乘": "MULTIPLY",
    "叠加": "OVERLAY",
    "变亮": "LIGHTEN",
}


def node_of(mat):
    return mat.node_tree.nodes.get(NODE) if mat is not None and mat.node_tree else None


def _shared(name, kind, values, fresh):
    """A group that only gives out numbers or colours, for all materials that name it."""
    tree = bpy.data.node_groups.get(name)
    if tree is not None and not fresh:
        return tree
    if tree is None:
        tree = bpy.data.node_groups.new(name, "ShaderNodeTree")
    tree.nodes.clear()
    tree.interface.clear()
    colored = kind == "colors"
    for key in values:
        tree.interface.new_socket(
            key, in_out="OUTPUT", socket_type="NodeSocketColor" if colored else "NodeSocketFloat"
        )
    out = tree.nodes.new("NodeGroupOutput")
    out.location.x = 300
    for k, (key, value) in enumerate(values.items()):
        node = tree.nodes.new("ShaderNodeRGB" if colored else "ShaderNodeValue")
        node.label, node.location = key, (0, -k * (200 if colored else 90))
        node.outputs[0].default_value = value
        tree.links.new(node.outputs[0], out.inputs[k])
    return tree


def positions(name, spans, fresh=True):
    values = {
        f"{end} {k + 1}": span[e] for k, span in enumerate(spans) for e, end in enumerate(("Min", "Max"))
    }
    return _shared(f"{NODE} 位置 · {name}", "positions", values, fresh)


def colors(name, found, fresh=True):
    return _shared(
        f"{NODE} 颜色 · {name}", "colors", {f"Color {k + 1}": c for k, c in enumerate(found)}, fresh
    )


def size_of(tree):
    return len(tree.interface.items_tree)


def _light(t, color):
    return t.vec("DOT_PRODUCT", color, GREY)


def ruler(scene, sun):
    """What is measured in the shade and in the full light of this scene: the two ends of the scale."""
    dark = 0.0
    tree = scene.world.node_tree if scene.world else None
    sky = next((n for n in tree.nodes if n.type == "BACKGROUND"), None) if tree else None
    if sky is not None and not sky.inputs["Color"].is_linked:
        dark = _grey(sky.inputs["Color"].default_value) * sky.inputs["Strength"].default_value
    full = _grey(sun.data.color) * sun.data.energy / math.pi if sun else 1.0
    return dark, dark + max(full, 0.05)


def _grey(color):
    return sum(c * w for c, w in zip(color[:3], GREY, strict=True))


def _normal(t, given):
    """The one that is given, or that of the surface where none is plugged in."""
    plain = t.node("ShaderNodeNewGeometry").outputs["Normal"]
    return t.either(t.math("GREATER_THAN", t.vec("LENGTH", given), 0.5), plain, given)


def _lit(t, i, v):
    """How light it is here, 0 to 1, and the colour of that light at full strength."""
    normal = _normal(t, i["Zone Normal"])
    if v["simplify"] > 0:  # the calmer form, where the object has one
        own = t.node("ShaderNodeAttribute", attribute_name=cel_nodes.NORMAL).outputs["Vector"]
        has = t.math("GREATER_THAN", t.vec("LENGTH", own), 0.5)
        normal = t.vec("NORMALIZE", t.either(has, normal, t.turn(own, "NORMAL", "OBJECT", "WORLD")))
    white = t.node("ShaderNodeBsdfDiffuse", {"Color": (1, 1, 1, 1), "Normal": normal}).outputs[0]
    seen = t.node("ShaderNodeShaderToRGB", {0: white}).outputs[0]
    top = t.node("ShaderNodeSeparateXYZ", {0: seen}).outputs
    top = t.math("MAXIMUM", t.math("MAXIMUM", top[0], top[1]), t.math("MAXIMUM", top[2], 1e-4))
    return _light(t, seen), t.vec("SCALE", seen, t.math("DIVIDE", 1.0, top))


def _shine(t, i):
    """The highlight of every lamp, 1 at its middle for any gloss."""
    rough = t.math("MULTIPLY_ADD", i["Glossiness"], -0.6, 0.75)
    glossy = t.node(
        "ShaderNodeBsdfAnisotropic",
        {"Color": (1, 1, 1, 1), "Roughness": rough, "Normal": _normal(t, i["Highlight Normal"])},
        distribution="GGX",
    )
    seen = _light(t, t.node("ShaderNodeShaderToRGB", {0: glossy.outputs[0]}).outputs[0])
    # The peak of this curve is one over four times the roughness to the fourth.
    even = t.math("MULTIPLY", seen, t.math("MULTIPLY", t.math("POWER", rough, 4.0), 4.0))
    even = t.math("MULTIPLY", t.math("MINIMUM", even, 1.0), i["Highlight Level"])
    half = t.math("MULTIPLY_ADD", t.math("SUBTRACT", 1.0, i["Sharpness"]), 0.5, 1e-4)
    return t.step(even, t.math("SUBTRACT", 0.5, half), t.math("ADD", 0.5, half))


def group(name, v, spans, paints):
    """v: `on`, `amounts`, `ids` per zone, `maps` {zone: amount}, `blend`, `lamp_ids`, `simplify`."""
    tree = bpy.data.node_groups.new(f"{NODE} · {name}", "ShaderNodeTree")
    count = size_of(paints)
    for key in ("Base Color", "Highlight Color", "Reflection", "Lamp Color"):
        toon_nodes._socket(tree, key, "NodeSocketColor", default=(1.0, 1.0, 1.0, 1.0))
    for key, start, high in (
        ("Alpha", 1.0, 1.0),
        ("Dark", 0.0, 100.0),
        ("Bright", 1.0, 100.0),
        ("Highlight Amount", 1.0, 1.0),
        ("Highlight Level", 1.0, 1.0),
        ("Glossiness", 0.5, 1.0),
        ("Sharpness", 1.0, 1.0),
        ("Reflection Amount", 0.0, 1.0),
        ("Offset Map", 0.5, 1.0),
        ("Offset Amount", 0.0, 1.0),
        ("Offset Middle", 0.5, 1.0),
        ("Lamp Amount", 0.0, 1.0),
        ("Lamp Replace", 0.0, 1.0),
    ):
        toon_nodes._socket(tree, key, "NodeSocketFloat", default=start, low=0.0, high=high)
    for k in v["maps"]:
        toon_nodes._socket(tree, f"Map {k}", "NodeSocketColor", default=(1.0, 1.0, 1.0, 1.0))
    for key in ("Zone Normal", "Highlight Normal"):
        toon_nodes._socket(tree, key, "NodeSocketVector")
        tree.interface.items_tree[key].hide_value = True
    toon_nodes._socket(tree, "Shader", "NodeSocketShader", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i = t.node("NodeGroupInput").outputs
    level, lamp = _lit(t, i, v)
    span = t.math("MAXIMUM", t.math("SUBTRACT", i["Bright"], i["Dark"]), 1e-3)
    level = t.math("DIVIDE", t.math("SUBTRACT", level, i["Dark"]), span)
    push = t.math("MULTIPLY", t.math("SUBTRACT", i["Offset Map"], i["Offset Middle"]), i["Offset Amount"])
    level = t.math("ADD", level, push)
    lamp = t.mix(i["Lamp Replace"], lamp, i["Lamp Color"])
    place = t.node("ShaderNodeGroup", node_tree=spans).outputs
    paint = t.node("ShaderNodeGroup", node_tree=paints).outputs

    found = []
    for k in range(1, count + 1):
        color = i["Base Color"]
        if v["on"][k - 1]:
            color = t.mix(v["amounts"][k - 1], color, paint[f"Color {k}"], "MULTIPLY")
        if k in v["maps"]:
            color = t.mix(v["maps"][k], color, i[f"Map {k}"])
        if v["ids"][k - 1] in v["lamp_ids"]:
            color = t.mix(i["Lamp Amount"], color, lamp, "MULTIPLY")
        found.append(t.mix(i["Reflection Amount"], color, i["Reflection"]))
    # From one zone to the next: a step where they touch, a slope across the gap where they do not.
    past = [1.0]
    for k in range(2, count + 1):
        low = place[f"Max {k - 1}"]
        high = t.math("MAXIMUM", place[f"Min {k}"], t.math("ADD", low, 1e-4))
        past.append(t.node("ShaderNodeMapRange", {0: level, 1: low, 2: high}, clamp=True).outputs[0])
    out = found[0]
    for share, color in zip(past[1:], found[1:], strict=True):
        out = t.mix(share, out, color)
    shine = _shine(t, i)
    share = t.math("MULTIPLY", shine, i["Highlight Amount"])
    finished = t.mix(share, out, i["Highlight Color"], BLENDS[v["blend"]])

    for number in sorted(set(v["ids"])):
        where, color = 0.0, None
        for k in (k for k in range(count) if v["ids"][k] == number):
            mine = past[k]
            if k + 1 < count:
                mine = t.math("MULTIPLY", mine, t.math("SUBTRACT", 1.0, past[k + 1]))
            color = found[k] if color is None else t.mix(mine, color, found[k])
            where = t.math("ADD", where, mine)
        t.node("ShaderNodeOutputAOV", {"Color": color}, aov_name=PASS.format(number))
        t.node("ShaderNodeOutputAOV", {"Value": where}, aov_name=PASS.format(number) + "_alpha")
    t.node("ShaderNodeOutputAOV", {"Color": i["Highlight Color"], "Value": share}, aov_name=SHINE)
    t.node("ShaderNodeOutputAOV", {"Value": share}, aov_name=SHINE + "_alpha")
    clear = t.node("ShaderNodeBsdfTransparent").outputs[0]
    light = t.node("ShaderNodeEmission", {"Color": finished}).outputs[0]
    shader = t.node("ShaderNodeMixShader", {0: i["Alpha"], 1: clear, 2: light}).outputs[0]
    t.put(t.node("NodeGroupOutput").inputs[0], shader)
    return tree


def add_passes(layer, ids):
    """The zones of every ID as passes of the picture: colour, and where they are."""
    names = [PASS.format(k) for k in sorted(ids)] + [SHINE]
    have = {a.name for a in layer.aovs}
    for name in names:
        for full, kind in ((name, "COLOR"), (name + "_alpha", "VALUE")):
            if full not in have:
                aov = layer.aovs.add()
                aov.name, aov.type = full, kind
    return names


def drop_passes(layer):
    gone = [a for a in layer.aovs if a.name.startswith("zone_")]
    for aov in gone:
        layer.aovs.remove(aov)
    return len(gone)
