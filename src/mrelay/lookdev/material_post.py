# SPDX-License-Identifier: GPL-3.0-only
"""A finishing node that goes behind any material: shades that turn their hue, poster paint, film.

It knows nothing of how a material is lit. It takes the finished colour and the base colour: how far one lies
under the other says how deep in the shade a place is. Oklab is by Björn Ottosson, public domain.
"""

from __future__ import annotations

import json
import math
from contextlib import contextmanager

import bpy

from ..core.ops import REGISTRY, Operation, Param, Result
from . import cel_film, cel_nodes, pencil_zones, toon_nodes, toon_ops, zone_material

GROUP, VERSION = "MRelay 材质后处理", 1
SETTINGS = "mrelay_material_post"
SCREEN = "看片"  # 0 while the camera stand shoots the film
MARK = "mrelay_post_node"
THROUGH = "mrelay_light_through"  # the node of light_through: it hands on the shader it is given
FILM = "mrelay_thin_film"  # so does the one of thin_film
SHEER = "mrelay_sheer"  # and the one of sheer
WET = "mrelay_wet"  # of wet
SWEAT = "mrelay_sweat"  # of sweat
SKIN = "mrelay_skin"  # of skin
FRONT = "mrelay_front"  # of front
HOLO = "mrelay_hologram"  # of hologram
LMS = (
    (0.4122214708, 0.5363325363, 0.0514459929),
    (0.2119034982, 0.6806995451, 0.1073969566),
    (0.0883024619, 0.2817188376, 0.6299787005),
)
LAB = (
    (0.2104542553, 0.7936177850, -0.0040720468),
    (1.9779984951, -2.4285922050, 0.4505937099),
    (0.0259040371, 0.7827717662, -0.8086757660),
)
UNLAB = (
    (1.0, 0.3963377774, 0.2158037573),
    (1.0, -0.1055613458, -0.0638541728),
    (1.0, -0.0894841775, -1.2914855480),
)
UNLMS = (
    (4.0767416621, -3.3077115913, 0.2309699292),
    (-1.2684380046, 2.6097574011, -0.3413193965),
    (-0.0041960863, -0.7034186147, 1.7076147010),
)
RICHEST = 0.27  # about the richest a screen shows
DIALS = (  # parameter, socket, highest
    ("amount", "Amount", 1.0),
    ("turn", "Shade Turn", 3.14159),
    ("rich", "Shade Rich", 4.0),
    ("deepen", "Shade Deepen", 1.0),
    ("warm", "Warm Goal", 6.28319),
    ("cool", "Cool Goal", 6.28319),
    ("paint", "Paint", 1.0),
    ("film", "Film", 1.0),
)
_D = math.radians
PRESETS = {
    "80 年代电影": {
        "turn": 0.18,
        "rich": 1.12,
        "deepen": 0.12,
        "warm": _D(12),
        "cool": _D(268),
        "paint": 0.86,
        "film": 1.0,
    },
    "90 年代电视": {
        "turn": 0.2,
        "rich": 1.1,
        "deepen": 0.12,
        "warm": _D(18),
        "cool": _D(282),
        "paint": 0.76,
        "film": 0.8,
    },
    "吉卜力": {
        "turn": 0.2,
        "rich": 1.1,
        "deepen": 0.0,
        "warm": _D(38),
        "cool": _D(235),
        "paint": 0.72,
        "film": 0.6,
    },
    "只有胶片": {
        "turn": 0.0,
        "rich": 1.0,
        "deepen": 0.0,
        "warm": _D(12),
        "cool": _D(268),
        "paint": 1.0,
        "film": 1.0,
    },
}


def _rows(t, rows, color):
    return t.node(
        "ShaderNodeCombineXYZ", {k: t.vec("DOT_PRODUCT", color, row) for k, row in enumerate(rows)}
    ).outputs[0]


def _limited(t, chroma, paint):
    """Bends over towards the richest a paint gets, instead of stopping there."""
    top = t.math("MULTIPLY", paint, RICHEST)
    knee, room = t.math("MULTIPLY", top, 0.6), t.math("MAXIMUM", t.math("MULTIPLY", top, 0.4), 1e-4)
    over = t.math("DIVIDE", t.math("MAXIMUM", t.math("SUBTRACT", chroma, knee), 0.0), room)
    bent = t.math(
        "MULTIPLY", room, t.math("SUBTRACT", 1.0, t.math("EXPONENT", t.math("MULTIPLY", over, -1.0)))
    )
    return t.math("ADD", t.math("MINIMUM", chroma, knee), bent)


def group():
    tree, new = toon_nodes._group(GROUP, "ShaderNodeTree", VERSION)
    if not new:
        return tree
    for name in ("Color", "Base"):
        toon_nodes._socket(tree, name, "NodeSocketColor", default=(0.8, 0.8, 0.8, 1.0))
    for (_, name, high), start in zip(DIALS, (1.0, 0.0, 1.0, 0.0, 0.2, 4.7, 1.0, 0.0), strict=True):
        toon_nodes._socket(tree, name, "NodeSocketFloat", default=start, low=0.0, high=high)
    toon_nodes._socket(tree, "Color", "NodeSocketColor", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i = t.node("NodeGroupInput").outputs
    color = t.vec("MAXIMUM", i["Color"], (0.0, 0.0, 0.0))

    def light(value):
        return t.math("MAXIMUM", t.vec("DOT_PRODUCT", value, (0.2126, 0.7152, 0.0722)), 1e-5)

    depth = t.math("SUBTRACT", 1.0, t.math("DIVIDE", light(color), light(i["Base"])), clamp=True)
    third = (1 / 3,) * 3
    lab = _rows(t, LAB, t.vec("POWER", t.vec("MAXIMUM", _rows(t, LMS, color), (1e-9,) * 3), third))
    bright, a, b = t.node("ShaderNodeSeparateXYZ", {0: lab}).outputs
    chroma = t.math("SQRT", t.math("ADD", t.math("MULTIPLY", a, a), t.math("MULTIPLY", b, b)))
    hue = t.math("ARCTAN2", b, a)
    # Warm colours fall to red, as skin does; the others to blue, the colour of the sky.
    warm = t.math("MULTIPLY", t.math("GREATER_THAN", hue, _D(20)), t.math("LESS_THAN", hue, _D(100)))
    warm = t.math("MULTIPLY", warm, t.math("GREATER_THAN", chroma, 0.03))
    goal = t.math(
        "ADD",
        t.math("MULTIPLY", warm, i["Warm Goal"]),
        t.math("MULTIPLY", t.math("SUBTRACT", 1.0, warm), i["Cool Goal"]),
    )
    away = t.math(
        "SUBTRACT",
        t.math("FLOORED_MODULO", t.math("ADD", t.math("SUBTRACT", goal, hue), math.pi), math.tau),
        math.pi,
    )
    most = t.math("MULTIPLY", i["Shade Turn"], t.math("MULTIPLY", depth, 2.0, clamp=True))
    away = t.math("MAXIMUM", t.math("MINIMUM", away, most), t.math("MULTIPLY", most, -1.0))
    hue = t.math("ADD", hue, away)
    richer = t.math("MULTIPLY_ADD", t.math("SUBTRACT", i["Shade Rich"], 1.0), depth, 1.0)
    chroma = t.math("MULTIPLY", chroma, richer)
    limited = t.math("LESS_THAN", i["Paint"], 0.9999)
    free = t.math("SUBTRACT", 1.0, limited)
    chroma = t.math(
        "ADD", t.math("MULTIPLY", limited, _limited(t, chroma, i["Paint"])), t.math("MULTIPLY", free, chroma)
    )
    bright = t.math("MULTIPLY", bright, t.math("SUBTRACT", 1.0, t.math("MULTIPLY", i["Shade Deepen"], depth)))
    bright = t.math("MAXIMUM", bright, t.math("MULTIPLY", limited, 0.16))  # black paint is a very dark grey
    parts = {
        0: bright,
        1: t.math("MULTIPLY", chroma, t.math("COSINE", hue)),
        2: t.math("MULTIPLY", chroma, t.math("SINE", hue)),
    }
    lms = _rows(t, UNLAB, t.node("ShaderNodeCombineXYZ", parts).outputs[0])
    out = t.vec(
        "MAXIMUM", _rows(t, UNLMS, t.vec("MULTIPLY", t.vec("MULTIPLY", lms, lms), lms)), (0.0, 0.0, 0.0)
    )
    screen = t.node("ShaderNodeValue", name=SCREEN)
    screen.outputs[0].default_value = 1.0
    out = cel_film.nodes(t, out, t.math("MULTIPLY", i["Film"], screen.outputs[0]))
    t.put(t.node("NodeGroupOutput").inputs[0], t.mix(i["Amount"], i["Color"], out))
    return tree


def screen(on):
    """Off while the camera stand puts the whole picture on film: once is enough."""
    if tree := bpy.data.node_groups.get(GROUP):
        tree.nodes[SCREEN].outputs[0].default_value = float(on)


class _Tree(toon_nodes._Tree):
    def node(self, kind, inputs=(), **attrs):
        made = super().node(kind, inputs, **attrs)
        made[MARK] = True
        return made


def _per_light(node):
    """Whether a shader counts lamp by lamp: such a one gives nothing to a Shader to RGB node."""
    if node.type != "GROUP":
        return node.bl_idname == "ShaderNodeLightAccumulation"
    return node.node_tree is not None and any(_per_light(n) for n in node.node_tree.nodes)


def _finish(t, how, color, base):
    values = {"Color": color, "Base": base} | {name: how[key] for key, name, _ in DIALS}
    return t.node("ShaderNodeGroup", values, node_tree=group()).outputs[0]


def _source(t, socket):
    """What a colour socket is fed, as something that can be fed on."""
    if socket.is_linked:
        return socket.links[0].from_socket
    node = t.node("ShaderNodeRGB")
    node.outputs[0].default_value = tuple(socket.default_value)
    return node.outputs[0]


def strip(mat):
    """The material as it was; gives the settings it had."""
    if mat is None or SETTINGS not in mat:
        return None
    tree, kept = mat.node_tree, json.loads(mat[SETTINGS])
    for node_name, index, from_name, from_index in kept["links"]:
        node = tree.nodes.get(node_name)
        if node is None:
            continue
        fed = list(node.inputs[index].links)
        if not fed or not fed[0].from_node.get(MARK):
            continue  # somebody has put something else there since
        tree.links.remove(fed[0])
        if source := tree.nodes.get(from_name):
            tree.links.new(source.outputs[from_index], node.inputs[index])
    for node in [n for n in tree.nodes if n.get(MARK)]:
        tree.nodes.remove(node)
    del mat[SETTINGS]
    return kept["how"]


def lay(mat, how):
    strip(mat)
    tree, t, links = mat.node_tree, _Tree(mat.node_tree), []

    def swap(socket, new):
        old = socket.links[0] if socket.is_linked else None
        spot = (old.from_node.name, list(old.from_node.outputs).index(old.from_socket)) if old else ("", 0)
        links.append((socket.node.name, list(socket.node.inputs).index(socket), *spot))
        tree.links.new(new, socket)

    inner = cel_nodes.cel_node(mat)
    core = inner or zone_material.node_of(mat) or toon_ops.npr_node(mat) or pencil_zones.zone_node(mat)
    out = toon_ops._output(tree)
    surface = out.inputs["Surface"]
    while surface.is_linked and any(
        surface.links[0].from_node.get(k) for k in (THROUGH, FILM, SHEER, WET, SWEAT, SKIN, FRONT, HOLO)
    ):
        surface = surface.links[0].from_node.inputs["Shader"]  # only the paint is finished
    if inner is not None:  # flat tones: each paint on its own comes to the same as the whole
        base = _source(t, inner.inputs["Base"])
        for name in cel_nodes.COLORS:
            swap(inner.inputs[name], _finish(t, how, _source(t, inner.inputs[name]), base))
    elif core is not None and surface.is_linked and _per_light(surface.links[0].from_node):
        base = _source(t, core.inputs["Base Color"])
        swap(core.inputs["Base Color"], _finish(t, how, base, base))
    elif not surface.is_linked:
        raise ValueError(f"材质 {mat.name} 的输出上没有接东西")
    elif _per_light(surface.links[0].from_node):
        raise ValueError(f"材质 {mat.name} 按灯逐盏计算，又没有认得的底色入口，后处理接不上")
    else:
        seen = t.node("ShaderNodeShaderToRGB", {0: surface.links[0].from_socket}).outputs
        whole = t.math("MAXIMUM", seen["Alpha"], 1e-4)
        color = t.vec("SCALE", seen["Color"], t.math("DIVIDE", 1.0, whole))
        paint = core or next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        base = _source(t, paint.inputs["Base Color"]) if paint else (1.0, 1.0, 1.0, 1.0)
        light = t.node("ShaderNodeEmission", {"Color": _finish(t, how, color, base)}).outputs[0]
        clear = t.node("ShaderNodeBsdfTransparent").outputs[0]
        swap(surface, t.node("ShaderNodeMixShader", {0: seen["Alpha"], 1: clear, 2: light}).outputs[0])
    mat[SETTINGS] = json.dumps({"how": how, "links": links}, ensure_ascii=False)


@contextmanager
def lifted(mat):
    """The bare material, to be changed; the finish goes back on afterwards."""
    how = strip(mat)
    try:
        yield
    finally:
        if how:
            lay(mat, how)


def settings_of(mat):
    return json.loads(mat[SETTINGS])["how"] if mat is not None and SETTINGS in mat else None


def _run(ctx, v):
    objects = toon_ops._targets(ctx, v["objects"], toon_ops.SHAPES)
    only = {n.strip() for n in v["materials"].replace("，", ",").split(",") if n.strip()}
    mats = {m for o in objects for m in toon_ops._materials(o) if m and m.node_tree}
    if missing := only - {m.name for m in mats}:
        there = "、".join(sorted(m.name for m in mats)) or "无"
        raise ValueError(f"这些物体上没有材质 {'、'.join(sorted(missing))}；现有：{there}")
    mats = [m for m in mats if not only or m.name in only]
    if v["remove"]:
        done = [m.name for m in mats if strip(m) is not None]
        return Result(True, f"{len(done)} 个材质去掉了后处理", {"materials": sorted(done)})
    if not mats:
        raise ValueError("这些物体上没有材质")
    how = dict(PRESETS[v["preset"]]) | {"amount": v["amount"]}
    how |= {key: v[key] for key, *_ in DIALS if key != "amount" and v[key] >= 0}
    for mat in mats:
        lay(mat, how)
    return Result(True, f"{len(mats)} 个材质接上了后处理", {"materials": sorted(m.name for m in mats)})


def _dial(name, text, high, **more):
    return Param(name, "float", f"{text}；-1 为跟着 preset", default=-1.0, min=-1.0, max=high, **more)


REGISTRY.add(
    Operation(
        id="lookdev.material_post",
        label="材质后处理",
        description="在任何材质后面接一个后处理节点：影子换色相、变浓，颜料的色域，胶片显色。"
        "不改材质本身，能单独调、单独去掉。普通材质整体处理；卡通、色阶这类逐灯计算的材质，处理的是底色",
        params=(
            Param("objects", "str", "物体名，逗号分隔；空着为选中的", default=""),
            Param("materials", "str", "只处理这些材质，逗号分隔；空着为全部", default=""),
            Param("preset", "enum", "现成的一套", default="80 年代电影", choices=tuple(PRESETS)),
            Param("amount", "float", "整体强度", default=1.0, min=0.0, max=1.0),
            _dial("turn", "影子的色相最多转多少", 3.14159),
            _dial("rich", "影子比底色浓几倍", 4.0),
            _dial("deepen", "影子再压暗多少", 1.0),
            _dial("warm", "暖色的影子转向哪个色相，弧度", 6.28319),
            _dial("cool", "冷色的影子转向哪个色相，弧度", 6.28319),
            _dial("paint", "颜料最浓到屏幕的几成，1 为不限", 1.0),
            _dial("film", "胶片显色的强度", 1.0),
            Param("remove", "bool", "去掉后处理", default=False),
        ),
        run=_run,
    )
)
