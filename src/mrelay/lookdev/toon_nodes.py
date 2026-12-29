# SPDX-License-Identifier: GPL-3.0-only
"""Node groups of the toon pipeline: key light, core shader, shells and the post chain."""

from __future__ import annotations

import math

import bpy

LIGHT = "MRelay NPR 主光"
CORE = "MRelay NPR 着色"
THROUGH = "MRelay 透刘海"
FUR = "MRelay 毛发壳层"
OUTLINE = "MRelay 描边"
POST = "MRelay NPR 后处理"
THROUGH_ATTR = "mrelay_through"
SEEN_ATTR = "mrelay_through_seen"
SHELL_ATTR = "mrelay_shell"
WEIGHT = "描边粗细"  # vertex group or attribute the user paints: 1 is full width, 0 no line
VERSION = 1

_FLOATS = (
    ("Threshold", 0.5, 0.0, 1.0),
    ("Softness", 0.03, 0.001, 0.5),
    ("Deep Shade", 0.25, 0.0, 1.0),
    ("Cast Shadow", 1.0, 0.0, 1.0),
    ("Edge Glow", 0.0, 0.0, 1.0),
    ("Specular", 0.0, 0.0, 4.0),
    ("Specular Size", 0.3, 0.0, 1.0),
    ("Hair Ring", 0.0, 0.0, 4.0),
    ("Ring Width", 0.12, 0.0, 1.0),
    ("Metal", 0.0, 0.0, 1.0),
    ("Rim", 0.25, 0.0, 4.0),
    ("Rim Width", 0.25, 0.0, 1.0),
    ("Round", 0.0, 0.0, 1.0),
    ("Flat", 0.0, 0.0, 1.0),
    ("Fill", 1.0, 0.0, 10.0),
    ("Alpha", 1.0, 0.0, 1.0),
    ("Through Alpha", 0.45, 0.0, 1.0),
    ("Fur Density", 60.0, 1.0, 2000.0),
)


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

    def mix(self, factor, a, b, blend="MIX"):
        n = self.node("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        for i, v in ((0, factor), (6, a), (7, b)):
            self.put(n.inputs[i], v)
        return n.outputs[2]


def _group(name, kind):
    """The current group of that name, or a new empty one. An older version is left to its users."""
    found = bpy.data.node_groups.get(name)
    if found is not None and found.get("mrelay_npr") == VERSION:
        return found, False
    if found is not None:
        found.name = name + " 旧"
    group = bpy.data.node_groups.new(name, kind)
    group["mrelay_npr"] = VERSION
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
    drive(nodes["key"].outputs[0], sun, "data.energy", f"max(v, 0.001) / {math.pi:.6f}")
    return group


def core_group():
    group, new = _group(CORE, "ShaderNodeTree")
    if not new:
        return group
    _socket(group, "Base Color", "NodeSocketColor", default=(0.8, 0.8, 0.8, 1))
    _socket(group, "Shade Tint", "NodeSocketColor", default=(0.62, 0.58, 0.74, 1))
    _socket(group, "Normal", "NodeSocketVector")
    _socket(group, "Head Center", "NodeSocketVector")
    _socket(group, "Emission", "NodeSocketColor", default=(0, 0, 0, 1))
    for name, default, low, high in _FLOATS:
        _socket(group, name, "NodeSocketFloat", default=default, low=low, high=high)
    _socket(group, "Shader", "NodeSocketShader", "OUTPUT")

    t = _Tree(group)
    i = t.node("NodeGroupInput").outputs
    key = t.node("ShaderNodeGroup", node_tree=bpy.data.node_groups[LIGHT]).outputs
    aim, coords = key["Direction"], t.node("ShaderNodeTexCoord").outputs["Object"]
    view = t.node("ShaderNodeNewGeometry").outputs["Incoming"]
    normal = t.vec("NORMALIZE", i["Normal"])

    # Face: normals of a ball round the head and a flatter light, so nose and cheeks cast no dirty shading.
    from_head = t.vec("NORMALIZE", t.vec("SUBTRACT", coords, i["Head Center"]))
    ball = t.node(
        "ShaderNodeVectorTransform",
        {"Vector": from_head},
        vector_type="NORMAL",
        convert_from="OBJECT",
        convert_to="WORLD",
    ).outputs[0]
    ball = t.vec("SCALE", t.vec("NORMALIZE", ball), i["Round"])
    smooth = t.vec(
        "NORMALIZE", t.vec("ADD", t.vec("SCALE", normal, t.math("SUBTRACT", 1.0, i["Round"])), ball)
    )
    flat_z = t.node(
        "ShaderNodeCombineXYZ",
        {0: 1.0, 1: 1.0, 2: t.math("SUBTRACT", 1.0, t.math("MULTIPLY", i["Round"], 0.7))},
    )
    low_aim = t.vec("NORMALIZE", t.vec("MULTIPLY", aim, flat_z.outputs[0]))
    half = t.math("MULTIPLY_ADD", t.vec("DOT_PRODUCT", smooth, low_aim), 0.5, 0.5)

    # Lighting a surface that faces the light everywhere leaves only the cast shadow.
    diffuse = t.node("ShaderNodeBsdfDiffuse", {"Color": (1, 1, 1, 1), "Normal": aim}).outputs[0]
    seen = t.node(
        "ShaderNodeSeparateColor", {0: t.node("ShaderNodeShaderToRGB", {0: diffuse}).outputs[0]}
    ).outputs
    tint = t.node("ShaderNodeSeparateColor", {0: key["Color"]}).outputs
    # The channel other lights add least to tells best whether the key light arrives. A channel the key
    # light hardly has says nothing.
    open_ = 1.0
    for got, given in zip(seen[:3], tint[:3], strict=True):
        share = t.math("DIVIDE", got, t.math("MAXIMUM", t.math("MULTIPLY", given, key["Key"]), 0.0001))
        absent = t.math("MULTIPLY", t.math("LESS_THAN", given, 0.05), 1000.0)
        open_ = t.math("MINIMUM", open_, t.math("ADD", share, absent))
    cast = t.math(
        "SUBTRACT",
        1.0,
        t.math("MULTIPLY", i["Cast Shadow"], t.math("SUBTRACT", 1.0, t.step(open_, 0.35, 0.65))),
    )

    low, high = (
        t.math("SUBTRACT", i["Threshold"], i["Softness"]),
        t.math("ADD", i["Threshold"], i["Softness"]),
    )
    lit = t.math("MULTIPLY", t.step(half, low, high), cast)
    deep = t.step(half, t.math("SUBTRACT", low, 0.3), t.math("SUBTRACT", high, 0.3))
    shade = t.mix(1.0, i["Base Color"], i["Shade Tint"], "MULTIPLY")
    deeper = t.mix(i["Deep Shade"], shade, t.mix(1.0, shade, i["Shade Tint"], "MULTIPLY"))
    color = t.mix(lit, t.mix(deep, deeper, shade), t.mix(1.0, i["Base Color"], key["Color"], "MULTIPLY"))
    # Light bleeding through skin: a warm band only where light turns into shade.
    band = t.math(
        "MULTIPLY",
        t.math("MULTIPLY", lit, t.math("SUBTRACT", 1.0, lit)),
        t.math("MULTIPLY", i["Edge Glow"], 4.0),
    )
    color = t.mix(band, color, t.mix(1.0, i["Base Color"], (1.0, 0.5, 0.38, 1), "MULTIPLY"))

    # Metal: a hard sky and ground reflection instead of an environment map.
    mirrored = t.vec("REFLECT", t.vec("SCALE", view, -1.0), normal)
    sky = t.step(t.node("ShaderNodeSeparateXYZ", {0: mirrored}).outputs[2], -0.12, 0.3)
    metal = t.mix(1.0, i["Base Color"], t.mix(sky, (0.22, 0.2, 0.28, 1), (1.45, 1.45, 1.5, 1)), "MULTIPLY")
    metal = t.mix(t.math("MULTIPLY", t.math("SUBTRACT", 1.0, lit), 0.5), metal, shade)
    color = t.mix(i["Metal"], color, metal)

    # Every other light: what reaches the surface less the key light's part. The margin eats sampling noise.
    whole = t.node("ShaderNodeBsdfDiffuse", {"Color": (1, 1, 1, 1), "Normal": smooth}).outputs[0]
    whole = t.node("ShaderNodeShaderToRGB", {0: whole}).outputs[0]
    facing = t.math("MAXIMUM", t.vec("DOT_PRODUCT", smooth, aim), 0.0)
    own = t.vec("SCALE", key["Color"], t.math("MULTIPLY", t.math("MULTIPLY", facing, open_), key["Key"]))
    rest = t.vec("SUBTRACT", t.vec("SUBTRACT", whole, own), (0.02, 0.02, 0.02))
    rest = t.vec("SCALE", t.vec("MAXIMUM", rest, (0.0, 0.0, 0.0)), i["Fill"])
    color = t.vec("ADD", color, t.vec("MULTIPLY", i["Base Color"], rest))

    halfway = t.vec("NORMALIZE", t.vec("ADD", aim, view))
    edge = t.math("SUBTRACT", 1.0, t.math("MULTIPLY", i["Specular Size"], 0.15))
    gloss = t.step(t.vec("DOT_PRODUCT", normal, halfway), edge, t.math("ADD", edge, 0.01))
    gloss = t.math("MULTIPLY", t.math("MULTIPLY", gloss, i["Specular"]), lit)

    # Hair: the ring sits where strands running down the head turn square to the half vector.
    up = t.node(
        "ShaderNodeVectorTransform",
        {"Vector": (0, 0, 1)},
        vector_type="NORMAL",
        convert_from="OBJECT",
        convert_to="WORLD",
    ).outputs[0]
    strand = t.vec(
        "NORMALIZE", t.vec("SUBTRACT", up, t.vec("SCALE", normal, t.vec("DOT_PRODUCT", up, normal)))
    )
    jag = t.node(
        "ShaderNodeTexNoise",
        {"Vector": t.vec("MULTIPLY", t.vec("NORMALIZE", coords), (1, 1, 0)), "Scale": 14.0},
    )
    jag = t.math("MULTIPLY", t.math("SUBTRACT", jag.outputs[0], 0.5), 0.25)
    off = t.math("ABSOLUTE", t.math("ADD", t.vec("DOT_PRODUCT", strand, halfway), jag))
    ring = t.math("SUBTRACT", 1.0, t.step(off, t.math("MULTIPLY", i["Ring Width"], 0.7), i["Ring Width"]))
    # Only on the crown: flared ends face the same way and would shine too.
    ring = t.math(
        "MULTIPLY", ring, t.step(t.node("ShaderNodeSeparateXYZ", {0: from_head}).outputs[2], 0.1, 0.35)
    )
    ring = t.math("MULTIPLY", ring, t.math("MULTIPLY", i["Hair Ring"], t.math("MULTIPLY_ADD", lit, 0.8, 0.2)))

    away = t.math("SUBTRACT", 1.0, t.vec("DOT_PRODUCT", normal, view))
    start = t.math("SUBTRACT", 1.0, i["Rim Width"])
    rim = t.math("MULTIPLY", t.step(away, start, t.math("ADD", start, 0.08)), i["Rim"])
    rim = t.math("MULTIPLY", rim, t.math("MULTIPLY_ADD", lit, 0.75, 0.25))

    pale = t.mix(0.5, i["Base Color"], (1, 1, 1, 1))
    color = t.mix(ring, color, pale, "ADD")
    color = t.mix(rim, color, pale, "ADD")
    color = t.mix(gloss, color, key["Color"], "ADD")
    color = t.mix(i["Flat"], color, i["Base Color"])

    # Fur shells: strands thin out towards the tip and are darker at the root.
    shell = t.node("ShaderNodeAttribute", attribute_name=SHELL_ATTR).outputs["Factor"]
    is_shell = t.math("GREATER_THAN", shell, 0.0)
    cells = t.node("ShaderNodeTexVoronoi", {"Vector": coords, "Scale": i["Fur Density"]}).outputs["Distance"]
    strands = t.math("LESS_THAN", cells, t.math("MULTIPLY", t.math("SUBTRACT", 1.02, shell), 0.55))
    fur = t.math("SUBTRACT", 1.0, t.math("MULTIPLY", is_shell, t.math("SUBTRACT", 1.0, strands)))
    dark = t.math("MULTIPLY", t.math("MULTIPLY", is_shell, t.math("SUBTRACT", 1.0, shell)), 0.35)
    color = t.mix(dark, color, shade)
    color = t.mix(1.0, color, i["Emission"], "ADD")

    # The copy of the eyes in front of the bangs: see-through and without a shadow of its own.
    through = t.math(
        "GREATER_THAN", t.node("ShaderNodeAttribute", attribute_name=THROUGH_ATTR).outputs["Factor"], 0.5
    )
    shadow = t.node("ShaderNodeLightPath").outputs["Is Shadow Ray"]
    seen = t.step(t.node("ShaderNodeAttribute", attribute_name=SEEN_ATTR).outputs["Factor"], 0.4, 0.6)
    # A screen door, not a blend: the white, iris and shine of one ray show or hide together, or each layer
    # would fade the one in front of it. The jitter of the render samples evens the pattern out.
    # The pattern hangs on the ray, not on the pixel, for that jitter to reach it.
    spot = t.node("ShaderNodeSeparateXYZ", {0: t.node("ShaderNodeTexCoord").outputs["Camera"]}).outputs
    ray = t.node(
        "ShaderNodeVectorTransform",
        {"Vector": view},
        vector_type="VECTOR",
        convert_from="WORLD",
        convert_to="CAMERA",
    ).outputs[0]
    sideways = t.vec("LENGTH", t.vec("MULTIPLY", ray, (1.0, 1.0, 0.0)))
    # Rays of an orthographic camera all run straight ahead: there the place itself tells them apart.
    depth = t.node("ShaderNodeMix", data_type="FLOAT")
    for k, v in ((0, t.math("LESS_THAN", sideways, 0.00001)), (2, spot[2]), (3, 1.0)):
        t.put(depth.inputs[k], v)
    place = t.math("MULTIPLY_ADD", spot[0], 10007.0, t.math("MULTIPLY", spot[1], 8111.0))
    door = t.math("FRACT", t.math("DIVIDE", place, depth.outputs[0]))
    door = t.math("LESS_THAN", door, i["Through Alpha"])
    ghost = t.math("MULTIPLY", t.math("MULTIPLY", door, seen), t.math("SUBTRACT", 1.0, shadow))
    ghost = t.math("SUBTRACT", 1.0, t.math("MULTIPLY", through, t.math("SUBTRACT", 1.0, ghost)))
    alpha = t.math("MULTIPLY", t.math("MULTIPLY", i["Alpha"], fur), ghost)

    glow = t.node("ShaderNodeEmission", {"Color": color}).outputs[0]
    clear = t.node("ShaderNodeBsdfTransparent").outputs[0]
    shader = t.node("ShaderNodeMixShader", {0: alpha, 1: clear, 2: glow}).outputs[0]
    t.node("NodeGroupOutput", {0: shader})
    return group


def _geometry_group(name):
    group, new = _group(name, "GeometryNodeTree")
    if new:
        _socket(group, "Geometry", "NodeSocketGeometry")
        _socket(group, "Length", "NodeSocketFloat", default=0.05, low=0.0, high=1000.0)
        _socket(group, "Geometry", "NodeSocketGeometry", "OUTPUT")
    return group, new


def through_group():
    """Adds a copy moved along the view ray, so it stays put in the picture but clears the bangs.

    What the face itself hides (the white behind the lids) is marked, so the copy does not bring it out.
    """
    group, new = _geometry_group(THROUGH)
    if not new:
        return group
    _socket(group, "Face", "NodeSocketObject")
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
    fine = t.node("GeometryNodeSubdivideMesh", {"Mesh": i["Geometry"], "Level": 2}).outputs[0]
    seen = t.math("SUBTRACT", 1.0, blocked.outputs["Is Hit"])
    fine = t.node(
        "GeometryNodeStoreNamedAttribute", {"Geometry": fine, "Name": SEEN_ATTR, "Value": seen}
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


def outline_group():
    """A hull turned inside out, with a width of its own at every point.

    Width in metres, a painted mask and holding it over distance are what MToon and lilToon offer; thin tips
    and a heavier shaded side are what a pen does.
    """
    group, new = _geometry_group(OUTLINE)
    if not new:
        return group
    _socket(group, "Material", "NodeSocketMaterial")
    _socket(group, "Sun", "NodeSocketObject")
    _socket(group, "Taper", "NodeSocketFloat", default=0.7, low=0.0, high=1.0)
    _socket(group, "Light", "NodeSocketFloat", default=0.35, low=0.0, high=1.0)
    _socket(group, "Distance", "NodeSocketFloat", default=0.0, low=0.0, high=1.0)
    _socket(group, "Reference", "NodeSocketFloat", default=0.0, low=0.0, high=100000.0)
    t = _Tree(group)
    i = t.node("NodeGroupInput").outputs
    normal = t.node("GeometryNodeInputNormal").outputs[0]
    place = t.node("GeometryNodeInputPosition").outputs[0]

    # Fur shells and the eyes in front of the bangs carry no line of their own.
    def named(attribute):
        return t.node("GeometryNodeInputNamedAttribute", {"Name": attribute}, data_type="FLOAT").outputs

    extra = t.math("ADD", named(SHELL_ATTR)[0], named(THROUGH_ATTR)[0])
    extra = t.math("GREATER_THAN", extra, 0.0)
    body = t.node("GeometryNodeDeleteGeometry", {"Geometry": i["Geometry"], "Selection": extra}).outputs[0]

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
    seat = t.node("GeometryNodeObjectInfo", {"Object": camera}, transform_space="RELATIVE").outputs[
        "Location"
    ]
    lens = t.node("GeometryNodeCameraInfo", {"Camera": camera}).outputs["Is Orthographic"]
    known = t.math("MULTIPLY", t.math("GREATER_THAN", i["Reference"], 0.0), t.math("SUBTRACT", 1.0, lens))
    away = t.math("DIVIDE", t.vec("DISTANCE", seat, place), t.math("MAXIMUM", i["Reference"], 1e-6))
    away = t.math("SUBTRACT", t.math("MAXIMUM", t.math("MINIMUM", away, 5.0), 0.1), 1.0)
    hold = t.math("MULTIPLY", t.math("MULTIPLY", i["Distance"], known), away)
    width = t.math("MULTIPLY", width, t.math("ADD", 1.0, hold))

    painted = named(WEIGHT)
    mask = t.node("GeometryNodeSwitch", {0: painted["Exists"], 1: 1.0, 2: painted[0]}, input_type="FLOAT")
    offset = t.vec("SCALE", normal, t.math("MULTIPLY", width, mask.outputs[0]))
    hull = t.node("GeometryNodeSetPosition", {"Geometry": body, "Offset": offset}).outputs[0]
    hull = t.node("GeometryNodeFlipFaces", {0: hull}).outputs[0]
    hull = t.node("GeometryNodeSetMaterial", {"Geometry": hull, "Material": i["Material"]}).outputs[0]
    join = t.node("GeometryNodeJoinGeometry")
    for part in (i["Geometry"], hull):
        group.links.new(part, join.inputs[0])
    t.node("NodeGroupOutput", {0: join.outputs[0]})
    return group


def post_group(bloom, exposure, saturation, vignette):
    """Whole-frame chain. Rebuilt on every call: it has no users but the scene."""
    old = bpy.data.node_groups.get(POST)
    if old is not None:
        bpy.data.node_groups.remove(old)
    group = bpy.data.node_groups.new(POST, "CompositorNodeTree")
    group["mrelay_npr"] = VERSION
    _socket(group, "Image", "NodeSocketColor", "OUTPUT")
    t = _Tree(group)
    image = t.node("CompositorNodeRLayers").outputs["Image"]
    glare = {"Image": image, "Type": "Bloom", "Threshold": 0.9, "Strength": bloom, "Size": 0.5}
    image = t.node("CompositorNodeGlare", glare).outputs[0]
    image = t.node("CompositorNodeExposure", {"Image": image, "Exposure": exposure}).outputs[0]
    image = t.node("CompositorNodeHueSat", {"Image": image, "Saturation": saturation}).outputs[0]
    if vignette:
        mask = t.node("CompositorNodeEllipseMask", {"Size": (0.95, 0.95)}).outputs[0]
        soft = t.node("CompositorNodeBlur", {"Image": mask, "Size": (220.0, 220.0)}).outputs[0]
        level = t.math("SUBTRACT", 1.0, t.math("MULTIPLY", t.math("SUBTRACT", 1.0, soft), vignette))
        image = t.mix(1.0, image, level, "MULTIPLY")
    t.node("NodeGroupOutput", {0: image})
    return group
