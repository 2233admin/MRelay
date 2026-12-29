# SPDX-License-Identifier: GPL-3.0-only
"""Cel paint: flat tones, each of a colour of its own, in large simple shapes.

What a painter leaves out of a shadow is left out here before the light is asked: normals are averaged over
the size of a form (Geometry Nodes, attribute `cel_normal`), and what the body throws on itself counts only
from that far. The material shows the result; the tones, the colours and the coverage also go out as
passes, which the camera stand (cel_stand) puts together again as layers. EEVEE only: Cycles has no nodes
run once per light.

What arrives from the lamps is known only inside a light accumulation, whose result no other node can read. So
it leaves by way of the light passes: diffuse light under a colour of next to nothing carries the data, and
the colour that is seen goes out as glossy light.
"""

from __future__ import annotations

import bpy

from . import cel_film, toon_nodes
from .pencil_graph import Graph

NODE = "MRelay 赛璐璐"
CORE = "MRelay 赛璐璐 · 上色"
FORM = "MRelay 影子概括"
SOURCE = "mrelay_cel_source"
NORMAL, BEND = "cel_normal", "cel_bend"
SCREEN, PIXEL = "看片", "像素"  # values in the core that all cel materials share
VERSION = 1
FAINT = 1e-4  # the light pass is the light without its colour, but not for black
FOLD = 0.7  # an edge folded more than this (40 degrees) stays an edge in the shadow
COLORS = ("Base", "Shade", "Deep", "Deep 3", "Deep 4", "Light", "Trace", "Mirror")
PASSES = (
    "cel_base",
    "cel_shade",
    "cel_deep",
    "cel_light",
    "cel_trace",
    "cel_glow",
    "cel_tones",
    "cel_who",
    "cel_soft",
)

LIGHT_PASSES = ("use_pass_grease_pencil", "use_pass_diffuse_direct", "use_pass_glossy_direct")


def cel_node(mat):
    return mat.node_tree.nodes.get(NODE) if mat and mat.node_tree else None


def form_tree():
    """Normals averaged over a distance, across the smooth parts of a mesh and never over a fold."""
    old = bpy.data.node_groups.get(FORM)
    if old is not None and old.get("mrelay_cel") == VERSION:
        return old
    if old is not None:
        old.name = FORM + " 旧"
    g = Graph(FORM)
    g.tree["mrelay_cel"] = VERSION
    face = g.tree.interface
    face.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    size = face.new_socket("Size", in_out="INPUT", socket_type="NodeSocketFloat")
    size.subtype, size.min_value = "DISTANCE", 0.0
    face.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    into = g.node("NodeGroupInput", None, None).outputs
    fold = g.more(g.node("GeometryNodeInputMeshEdgeAngle"), FOLD)
    parts = g.node("GeometryNodeSplitEdges", {0: into[0], 1: fold})
    ends = g.node("GeometryNodeInputMeshEdgeVertices", None, None).outputs
    long = g.vec("DISTANCE", ends[2], ends[3])
    mean = g.node("GeometryNodeAttributeStatistic", {0: parts, 2: long}, None, domain="EDGE").outputs["Mean"]
    # Each turn spreads a value by about an edge, so the distance grows with the root of the turns.
    turns = g.math("POWER", g.math("DIVIDE", into[1], g.math("MAXIMUM", mean, 1e-6)), 2.0)
    turns = g.math("MINIMUM", g.math("ROUND", g.times(turns, 2.0)), 1500.0)
    soft = g.vec("NORMALIZE", g.blur(g.node("GeometryNodeInputNormal"), turns, kind="FLOAT_VECTOR"))
    soft = g.each(soft, "POINT", "FLOAT_VECTOR")  # asked for corners, it would blur among corners
    # Splitting makes new points and leaves the corners in their order.
    values = {"Geometry": parts, "Value": soft, "Index": g.node("GeometryNodeInputIndex")}
    soft = g.typed("GeometryNodeSampleIndex", values, data_type="FLOAT_VECTOR", domain="CORNER")
    out = g.store(into[0], NORMAL, soft, "CORNER", "FLOAT_VECTOR")
    # How fast the normal turns, to tell on a surface how wide a pixel's worth of tone is.
    normal = g.named(NORMAL, "FLOAT_VECTOR")
    out = g.store(out, NORMAL + "_point", g.each(normal, "POINT", "FLOAT_VECTOR"), "POINT", "FLOAT_VECTOR")
    turns = g.named(NORMAL + "_point", "FLOAT_VECTOR")
    turned = g.vec("DISTANCE", g.at(turns, ends[0], "FLOAT_VECTOR"), g.at(turns, ends[1], "FLOAT_VECTOR"))
    folded = g.more(g.node("GeometryNodeInputMeshEdgeAngle"), FOLD)
    turned = g.math("DIVIDE", turned, g.math("MAXIMUM", long, 1e-6))
    out = g.store(out, BEND, g.either(folded, turned, 0.0), "EDGE")
    out = g.store(out, BEND, g.blur(g.each(g.named(BEND), "POINT"), 4))
    out = g.node("GeometryNodeRemoveAttribute", {0: out, "Name": NORMAL + "_point"})
    # Not asked to simplify, the surface keeps the normals it has.
    normal = g.vec("SCALE", g.named(NORMAL, "FLOAT_VECTOR"), g.more(into[1], 0.0))
    out = g.store(out, NORMAL, normal, "CORNER", "FLOAT_VECTOR")
    g.node("NodeGroupOutput", {0: out}, None)
    return g.tree


def set_form(obj, size):
    """How large the shapes of its shadow are, in units of the object: 0 for all there are, None for off."""
    mod = next((m for m in obj.modifiers if m.type == "NODES" and m.name == FORM), None)
    if size is None:
        if mod is not None:
            obj.modifiers.remove(mod)
        return
    if mod is None:
        mod = obj.modifiers.new(FORM, "NODES")
    mod.node_group = form_tree()
    socket = next(s for s in mod.node_group.interface.items_tree if s.name == "Size")
    getattr(mod.properties.inputs, socket.identifier).value = size
    obj.update_tag()


def _lamps(t, i, normal, aim):
    """Once per lamp: whether this is the key light, whether it gets here, and the patch another one lays."""
    here = t.node("ShaderNodeNewGeometry").outputs["Position"]
    lamp = t.node("ShaderNodeLightEvaluation", {"Normal": normal}).outputs
    # The ray starts away from the surface: small forms throw nothing on their own body.
    clear = t.vec("ADD", t.vec("SCALE", lamp["Direction"], i["Reach"]), t.vec("SCALE", normal, i["Reach"]))
    ray = t.node("ShaderNodeShadowRaycast", {"Position": t.vec("ADD", here, clear)})
    reached = t.node("ShaderNodeRGBToBW", {0: ray.outputs[0]}).outputs[0]
    reached = t.math("GREATER_THAN", reached, 0.5)
    is_key = t.math("GREATER_THAN", t.vec("DOT_PRODUCT", lamp["Direction"], aim), 0.99999)
    info = t.node("ShaderNodeLightInfo").outputs
    power = t.math("MULTIPLY", t.math("MULTIPLY", lamp["Factor"], info["Power"]), reached)
    patch = t.math(
        "MULTIPLY", t.math("GREATER_THAN", power, i["Lamp Start"]), t.math("SUBTRACT", 1.0, is_key)
    )
    return is_key, reached, patch, info["Color"]


def _shine(t, i, normal, aim):
    """1 in the highlight, a shape that can be moved, turned, squared and split on the surface.

    The shape is drawn in the plane beside the direction half way between eye and lamp, as Anjyo and Hiramitsu
    do it (Stylized highlights for cartoon rendering and animation, 2003). Stretched, it runs round the
    form as a band, as on hair and pipes.
    """
    view = t.node("ShaderNodeNewGeometry").outputs["Incoming"]
    middle = t.vec("NORMALIZE", t.vec("ADD", aim, view))
    side = t.vec("NORMALIZE", t.vec("CROSS_PRODUCT", (0.0, 0.0, 1.0), middle))
    up = t.vec("CROSS_PRODUCT", middle, side)
    u = t.math("SUBTRACT", t.vec("DOT_PRODUCT", normal, side), i["Light X"])
    u = t.math("MULTIPLY", u, t.math("SUBTRACT", 1.0, i["Light Stretch"]))
    v = t.math("SUBTRACT", t.vec("DOT_PRODUCT", normal, up), i["Light Y"])
    c, s = (t.math(way, i["Light Turn"]) for way in ("COSINE", "SINE"))
    u, v = (
        t.math("ADD", t.math("MULTIPLY", u, c), t.math("MULTIPLY", v, s)),
        t.math("SUBTRACT", t.math("MULTIPLY", v, c), t.math("MULTIPLY", u, s)),
    )
    u = t.math("DIVIDE", u, i["Light Ratio"])
    pieces, inside = [], 1.0
    for x, n in ((u, "X"), (v, "Y")):  # pushed apart from the middle, with nothing in the gap
        off = t.math("SUBTRACT", t.math("ABSOLUTE", x), i[f"Light Split {n}"])
        inside = t.math("MULTIPLY", inside, t.math("GREATER_THAN", off, -1e-6))
        pieces.append(t.math("MAXIMUM", off, 0.0))
    u, v = pieces
    # From a circle to a square: the higher the power, the more only the larger of the two counts.
    power = t.math("MULTIPLY_ADD", i["Light Square"], 10.0, 2.0)
    far = t.math("ADD", t.math("POWER", u, power), t.math("POWER", v, power))
    far = t.math("POWER", far, t.math("DIVIDE", 1.0, power))
    soft = t.math("MAXIMUM", i["Light Soft"], 1e-5)
    size = i["Light Size"]
    spot = t.step(far, t.math("ADD", size, soft), t.math("SUBTRACT", size, soft))
    # Behind the half way a band would come round again.
    front = t.math("GREATER_THAN", t.vec("DOT_PRODUCT", normal, view), 0.05)
    front = t.math("MULTIPLY", t.math("MULTIPLY", front, inside), t.math("GREATER_THAN", size, 0.0))
    return t.math("MULTIPLY", t.math("MULTIPLY", spot, front), i["Light Mask"])


def _metal(t, normal):
    """The bands a painter lays on chrome: sky, a bright rim, the dark horizon and the ground below it.

    Gives the tone and the highlight, by where a look at the surface is thrown back to.
    """
    view = t.node("ShaderNodeNewGeometry").outputs["Incoming"]
    back = t.vec("REFLECT", t.vec("SCALE", view, -1.0), normal)
    high = t.node("ShaderNodeSeparateXYZ", {0: back}).outputs[2]
    level = 0.33
    for start, tone in ((-0.62, 0.8), (-0.12, 0.05), (0.1, 0.8), (0.72, 0.33)):
        past = t.math("GREATER_THAN", high, start)
        level = t.math(
            "ADD", t.math("MULTIPLY", t.math("SUBTRACT", 1.0, past), level), t.math("MULTIPLY", past, tone)
        )
    inside = t.math("MULTIPLY", t.math("GREATER_THAN", high, 0.1), t.math("LESS_THAN", high, 0.34))
    return level, inside


def _traced(t, i, normal, aim, level, reached):
    """The coloured line along the border of form and shade, of even width on the screen.

    The tone falls across the border as fast as the surface bends; that and the size of a pixel give the
    width. The border of a thrown shadow has no such slope: its line is drawn on the camera stand.
    """
    bend = t.node("ShaderNodeAttribute", attribute_name=BEND).outputs["Fac"]
    away = t.math("ABSOLUTE", t.node("ShaderNodeCameraData").outputs["View Z Depth"])
    pixel = t.node("ShaderNodeValue", name=PIXEL).outputs[0]  # of a picture 480 high, at a distance of one
    flat = t.node("ShaderNodeValue", name=PIXEL + "平").outputs[0]
    pixel = t.math("ADD", t.math("MULTIPLY", pixel, away), flat)
    across = t.vec("LENGTH", t.vec("CROSS_PRODUCT", normal, aim))
    slope = t.math("MULTIPLY", t.math("MULTIPLY", bend, 0.5), t.math("MULTIPLY", across, pixel))
    off = t.math("ABSOLUTE", t.math("SUBTRACT", level, i["Shade Start"]))
    half = t.math("MULTIPLY", slope, t.math("MULTIPLY", i["Trace Width"], 0.5))
    line = t.math(
        "LESS_THAN", off, t.math("MINIMUM", half, 0.03)
    )  # at the end of a leaf there is no form left
    return t.math("MULTIPLY", line, reached)


def view(scene, stand):
    """Tells the materials how large a pixel is, and whether the camera stand takes over the film."""
    nodes = core().nodes
    nodes[SCREEN].outputs[0].default_value = 0.0 if stand else 1.0
    near = flat = 0.0
    if (camera := scene.camera) is not None and camera.type == "CAMERA":
        lens = camera.calc_matrix_camera(
            bpy.context.evaluated_depsgraph_get(), x=scene.render.resolution_x, y=scene.render.resolution_y
        )
        size = 2 / (lens[1][1] * 480)
        near, flat = (0.0, size) if camera.data.type == "ORTHO" else (size, 0.0)
    nodes[PIXEL].outputs[0].default_value, nodes[PIXEL + "平"].outputs[0].default_value = near, flat


def _under(t, level, start, soft):
    """1 where the tone lies below a start, 0 above. Soft, one goes over into the other across that much."""
    half = t.math("MAXIMUM", t.math("MULTIPLY", soft, 0.5), 1e-5)
    share = t.math(
        "DIVIDE", t.math("SUBTRACT", t.math("ADD", start, half), level), t.math("MULTIPLY", half, 2.0)
    )
    return t.math("MULTIPLY", share, t.math("GREATER_THAN", start, 0.0), clamp=True)


class _Paint(toon_nodes._Tree):
    def mix_value(self, factor, a, b):
        return self.math(
            "ADD",
            self.math("MULTIPLY", self.math("SUBTRACT", 1.0, factor), a),
            self.math("MULTIPLY", factor, b),
        )


def core():
    group, new = toon_nodes._group(CORE, "ShaderNodeTree", VERSION)
    if not new:
        return group
    for name in COLORS:
        toon_nodes._socket(group, name, "NodeSocketColor", default=(0.8, 0.8, 0.8, 1.0))
    for name, default, low, high in (
        ("Shade Start", 0.5, 0.0, 1.0),
        ("Deep Start", 0.22, 0.0, 1.0),
        ("Light Size", 0.2, 0.0, 2.0),
        ("Light Stretch", 0.0, 0.0, 1.0),
        ("Reach", 0.0, 0.0, 1e4),
        ("Lamp Start", 0.15, 0.0, 1e4),
        ("Glow", 0.0, 0.0, 100.0),
        ("Trace Width", 0.0, 0.0, 100.0),
        ("Film", 0.0, 0.0, 1.0),
        ("Alpha", 1.0, 0.0, 1.0),
        ("Shade Soft", 0.0, 0.0, 1.0),
        ("Deep Soft", 0.0, 0.0, 1.0),
        ("Deep 3 Start", 0.0, 0.0, 1.0),
        ("Deep 4 Start", 0.0, 0.0, 1.0),
        ("Shift", 0.0, -1.0, 1.0),
        ("Light Soft", 0.0, 0.0, 1.0),
        ("Light X", 0.0, -2.0, 2.0),
        ("Light Y", 0.0, -2.0, 2.0),
        ("Light Turn", 0.0, -6.3, 6.3),
        ("Light Ratio", 1.0, 0.01, 100.0),
        ("Light Square", 0.0, 0.0, 1.0),
        ("Light Split X", 0.0, 0.0, 1.0),
        ("Light Split Y", 0.0, 0.0, 1.0),
        ("Light Mask", 1.0, 0.0, 1.0),
        ("Mirror Amount", 0.0, 0.0, 1.0),
        ("Metal", 0.0, 0.0, 1.0),
        ("Lamp Color", 0.0, 0.0, 1.0),
    ):
        toon_nodes._socket(group, name, "NodeSocketFloat", default=default, low=low, high=high)
    for name in (
        "Bump",
        "Light Bump",
    ):  # what a normal map adds to the normal, for the tones and the highlight
        toon_nodes._socket(group, name, "NodeSocketVector", default=(0.0, 0.0, 0.0))
    toon_nodes._socket(group, "Shader", "NodeSocketShader", "OUTPUT")
    t = _Paint(group)
    i = t.node("NodeGroupInput").outputs
    own = t.node("ShaderNodeAttribute", attribute_name=NORMAL).outputs["Vector"]
    has = t.math("GREATER_THAN", t.vec("LENGTH", own), 0.5)
    plain = t.node("ShaderNodeNewGeometry").outputs["Normal"]
    normal = t.vec("NORMALIZE", t.either(has, plain, t.turn(own, "NORMAL", "OBJECT", "WORLD")))
    key = t.node("ShaderNodeGroup", node_tree=bpy.data.node_groups[toon_nodes.LIGHT]).outputs
    aim, bare = key["Direction"], normal
    normal = t.vec("NORMALIZE", t.vec("ADD", bare, i["Bump"]))
    level = t.math("MULTIPLY_ADD", t.vec("DOT_PRODUCT", normal, aim), 0.5, 0.5)
    chrome, rim = _metal(t, normal)
    is_metal = t.math("GREATER_THAN", i["Metal"], 0.5)
    level = t.mix_value(is_metal, level, chrome)
    level = t.math("ADD", level, i["Shift"])
    # What the surface mirrors, and the colour of the light, lie under every tone alike.
    paints = {}
    lamp = t.mix(i["Lamp Color"], (1.0, 1.0, 1.0, 1.0), key["Color"])
    for name in ("Base", "Shade", "Deep", "Deep 3", "Deep 4"):
        paints[name] = t.mix(i["Mirror Amount"], t.mix(1.0, i[name], lamp, "MULTIPLY"), i["Mirror"])
    # All that lies deeper than the second shade is one layer with it.
    darkest = paints["Deep"]
    for name in ("Deep 3", "Deep 4"):
        darkest = t.mix(_under(t, level, i[name + " Start"], i["Deep Soft"]), darkest, paints[name])
    glows = t.math("GREATER_THAN", i["Glow"], 0.0)
    painted = t.math("SUBTRACT", 1.0, glows)
    facing = t.math("SUBTRACT", 1.0, _under(t, level, i["Shade Start"], i["Shade Soft"]))
    deep = t.math("MULTIPLY", _under(t, level, i["Deep Start"], i["Deep Soft"]), painted)
    shine = _shine(t, i, t.vec("NORMALIZE", t.vec("ADD", bare, i["Light Bump"])), aim)
    shine = t.mix_value(is_metal, shine, rim)
    shine = t.math("MULTIPLY", t.math("MULTIPLY", shine, facing), painted)

    is_key, reached, patch, tint = _lamps(t, i, normal, aim)
    lit = t.math("MAXIMUM", t.math("MULTIPLY", facing, reached), glows)
    color = t.mix(lit, paints["Shade"], paints["Base"])
    color = t.mix(deep, color, darkest)
    color = t.mix(t.math("MULTIPLY", shine, lit), color, i["Light"])
    sharp = t.math("LESS_THAN", t.math("ADD", i["Shade Soft"], is_metal), 1e-4)
    trace = t.math("MULTIPLY", _traced(t, i, normal, aim, level, reached), sharp)
    color = t.mix(trace, color, i["Trace"])
    # Another lamp lays a patch of its own colour over all of it, as a neon sign does on a wet jacket.
    patch = t.math("MULTIPLY", patch, painted)
    neon = t.vec("SCALE", t.vec("MULTIPLY", t.vec("ADD", paints["Base"], (0.12, 0.12, 0.12)), tint), patch)
    # Under the camera stand the film comes after the layers, and not twice.
    screen = t.node("ShaderNodeValue", name=SCREEN)
    screen.outputs[0].default_value = 1.0
    filmed = t.math("MULTIPLY", i["Film"], screen.outputs[0])
    color = cel_film.nodes(t, color, filmed)
    data = t.node("ShaderNodeCombineXYZ", {0: t.math("MULTIPLY", is_key, reached), 1: patch}).outputs[0]
    shown = t.node(
        "ShaderNodeLightAccumulation",
        {
            "Diffuse Light": data,
            "Diffuse Color": (FAINT, FAINT, FAINT, 1),
            "Glossy Light": t.either(is_key, neon, color),
            "Glossy Color": (1, 1, 1, 1),
        },
    ).outputs[0]

    info = t.node("ShaderNodeObjectInfo").outputs
    who = t.node("ShaderNodeCombineXYZ", {0: info["Random"], 1: info["Material Index"]}).outputs[0]
    who = t.node("ShaderNodeTexWhiteNoise", {"Vector": who}).outputs["Color"]
    # 2 where it is a light itself, and asks for none.
    facing = t.math("MAXIMUM", facing, t.math("MULTIPLY", glows, 2.0))
    tones = t.node("ShaderNodeCombineXYZ", {0: facing, 1: deep, 2: shine}).outputs[0]
    glow = t.vec("SCALE", i["Base"], i["Glow"])
    soft = (t.math("GREATER_THAN", i[f"{n} Soft"], 1e-4) for n in ("Shade", "Deep", "Light"))
    soft = t.node("ShaderNodeCombineXYZ", dict(enumerate(soft))).outputs[0]
    colors = (paints["Base"], paints["Shade"], darkest, i["Light"], i["Trace"], glow, tones, who, soft)
    for name, value in zip(PASSES, colors, strict=True):
        t.node("ShaderNodeOutputAOV", {"Color": value}, aov_name=name)
    t.node("ShaderNodeOutputAOV", {"Value": 1.0}, aov_name="cel_cover")
    clear = t.node("ShaderNodeBsdfTransparent").outputs[0]
    shader = t.node("ShaderNodeMixShader", {0: i["Alpha"], 1: clear, 2: shown}).outputs[0]
    t.put(t.node("NodeGroupOutput").inputs[0], shader)
    return group


def add_passes(layer):
    have = {a.name for a in layer.aovs}
    for name, kind in [*((n, "COLOR") for n in PASSES), ("cel_cover", "VALUE")]:
        if name not in have:
            aov = layer.aovs.add()
            aov.name, aov.type = name, kind
    for name in LIGHT_PASSES:
        setattr(layer, name, True)


def drop_passes(layer):
    for aov in [a for a in layer.aovs if a.name in PASSES or a.name == "cel_cover"]:
        layer.aovs.remove(aov)
    for name in LIGHT_PASSES:
        setattr(layer, name, False)
