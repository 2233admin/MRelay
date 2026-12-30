# SPDX-License-Identifier: GPL-3.0-only
"""The finer settings of a cel material: soft borders, more shades, maps, the shape of the highlight, chrome.

Reaches as far as the public manual of Pencil+ 4 Material describes its zones, highlight, gradation offset
map, reflection and light colour; the nodes are our own.
"""

from __future__ import annotations

import json
from pathlib import Path

import bpy

from ..core.ops import REGISTRY, Operation, Param, Result
from . import cel_nodes, material_post, toon_nodes, toon_ops

DETAIL = "mrelay_cel_detail"  # marks the nodes put before the paint, so that they can be taken away again
KEPT = "mrelay_cel_colors"
DETAILS = "mrelay_cel_surface"
PLAIN = (  # parameter, socket: numbers that go straight in
    ("shade_soft", "Shade Soft"),
    ("deep_soft", "Deep Soft"),
    ("light_soft", "Light Soft"),
    ("light_x", "Light X"),
    ("light_y", "Light Y"),
    ("light_turn", "Light Turn"),
    ("light_ratio", "Light Ratio"),
    ("light_square", "Light Square"),
    ("light_split_x", "Light Split X"),
    ("light_split_y", "Light Split Y"),
    ("mirror", "Mirror Amount"),
    ("lamp_color", "Lamp Color"),
)
TONE_MAPS = (("base_map", "Base"), ("shade_map", "Shade"), ("deep_map", "Deep"), ("light_map", "Light"))


def carry(old, new):
    """The settings of one cel material on the one that takes its place."""
    if text := old.get(DETAILS):
        dress(new, json.loads(text))


def _path(file):
    path = Path(bpy.path.abspath(file)).expanduser()
    if not path.is_file():
        raise ValueError(f"找不到图片 {path}")
    return path


class _Before(toon_nodes._Tree):
    """Nodes in front of the paint, each marked as ours."""

    def node(self, kind, inputs=(), **attrs):
        made = super().node(kind, inputs, **attrs)
        made[DETAIL] = True
        return made

    def picture(self, file, data=False, vector=None):
        image = toon_ops._pack_image(_path(file), data)
        found = self.node("ShaderNodeTexImage", {} if vector is None else {"Vector": vector}, image=image)
        return found.outputs["Color"]


def _shades(text):
    """`0.12=#401830, 0.05=#180818` as [(where it starts, colour)], the lighter first."""
    out = []
    for piece in (p.strip() for p in text.replace("，", ",").split(",")):
        if not piece:
            continue
        start, _, color = piece.partition("=")
        try:
            out.append((float(start), toon_ops._hex(color.strip())))
        except ValueError:
            raise ValueError(f"shades 要写成 0.12=#401830，逗号分隔；看不懂：{piece}") from None
    if len(out) > 2 or [s for s, _ in out] != sorted((s for s, _ in out), reverse=True):
        raise ValueError("shades 最多再加两级，从亮到暗写，起点一级比一级小")
    if any(not 0 < s < 1 for s, _ in out):
        raise ValueError("shades 的起点要在 0 到 1 之间")
    return out


def _clear(mat, node):
    """Back to the paint as it was put on."""
    tree = mat.node_tree
    for key, value in dict(mat.get(KEPT, {})).items():
        socket = node.inputs[key]
        for link in list(socket.links):
            if link.from_node.get(DETAIL):
                tree.links.remove(link)
        if not isinstance(value, str):
            socket.default_value = tuple(value)
        elif (source := tree.nodes.get(value)) is not None:
            tree.links.new(source.outputs[int(mat[KEPT + "_" + key])], socket)
    for old in [n for n in tree.nodes if n.get(DETAIL)]:
        tree.nodes.remove(old)
    for key in [k for k in mat.keys() if k.startswith(KEPT)]:  # noqa: SIM118  not a dict
        del mat[key]


def _replace(mat, node, key, source):
    """Feeds a tone something else, and remembers what it had."""
    socket, kept = node.inputs[key], dict(mat.get(KEPT, {}))
    if socket.is_linked:
        link = socket.links[0]
        kept[key] = link.from_node.name
        mat[KEPT + "_" + key] = list(link.from_node.outputs).index(link.from_socket)
    else:
        kept[key] = tuple(socket.default_value)
    mat[KEPT] = kept
    mat.node_tree.links.new(source, socket)


def _bump(t, file, strength):
    tangent = t.node("ShaderNodeNormalMap", {"Color": t.picture(file, True), "Strength": strength}).outputs[0]
    return t.vec("SUBTRACT", tangent, t.node("ShaderNodeNewGeometry").outputs["Normal"])


def _shift(t, v):
    """What makes a place lighter or darker than its form says: a picture, and a ragged border."""
    total = v["shift"]
    if v["shift_map"].strip():
        grey = t.node("ShaderNodeRGBToBW", {0: t.picture(v["shift_map"], True)}).outputs[0]
        # Middle grey changes nothing.
        total = t.math("MULTIPLY_ADD", t.math("SUBTRACT", grey, 0.5), 2 * v["shift_amount"], total)
    if v["edge"] > 0:
        near = t.node("ShaderNodeTexCoord").outputs["Object"]
        noise = {"Vector": near, "Scale": 1.0 / v["edge_size"], "Detail": 3.0}
        noise = t.node("ShaderNodeTexNoise", noise).outputs[0]
        total = t.math("MULTIPLY_ADD", t.math("SUBTRACT", noise, 0.5), v["edge"], total)
    return total


def _mirrored(t, file, kind):
    if kind == "全景图":
        node = t.node(
            "ShaderNodeTexEnvironment", {"Vector": t.node("ShaderNodeTexCoord").outputs["Reflection"]}
        )
        node.image = toon_ops._pack_image(_path(file), False)
        return node.outputs["Color"]
    # A picture of a ball: the way a normal points in the eye's view is the place on it.
    normal = t.turn(t.node("ShaderNodeNewGeometry").outputs["Normal"], "NORMAL", "WORLD", "CAMERA")
    return t.picture(file, vector=t.vec("ADD", t.vec("SCALE", normal, 0.49), (0.5, 0.5, 0.0)))


def dress(mat, v):
    shades = _shades(v["shades"])
    node = cel_nodes.cel_node(mat)
    _clear(mat, node)
    mat[DETAILS] = json.dumps(v, ensure_ascii=False)
    t = _Before(mat.node_tree)
    for name, key in PLAIN:
        node.inputs[key].default_value = v[name]
    node.inputs["Metal"].default_value = float(v["metal"])
    for name in ("Deep 3", "Deep 4"):
        node.inputs[name + " Start"].default_value = 0.0
    for name, (start, color) in zip(("Deep 3", "Deep 4"), shades, strict=False):
        node.inputs[name + " Start"].default_value = start
        node.inputs[name].default_value = color
    for name, key in TONE_MAPS:
        if v[name].strip():
            _replace(mat, node, key, t.picture(v[name]))
    for name, key in (("bump", "Bump"), ("light_bump", "Light Bump")):
        if v[name + "_map"].strip():
            t.put(node.inputs[key], _bump(t, v[name + "_map"], v[name]))
    t.put(node.inputs["Shift"], _shift(t, v))
    if v["light_mask"].strip():
        grey = t.node("ShaderNodeRGBToBW", {0: t.picture(v["light_mask"], True)}).outputs[0]
        t.put(node.inputs["Light Mask"], grey)
    if v["mirror_map"].strip():
        t.put(node.inputs["Mirror"], _mirrored(t, v["mirror_map"], v["mirror_kind"]))


def _run(ctx, v):
    objects = toon_ops._targets(ctx, v["objects"], toon_ops.SHAPES)
    mats = {m for o in objects for m in toon_ops._materials(o) if cel_nodes.cel_node(m)}
    if not mats:
        raise ValueError("这些物体上没有赛璐璐材质，请先运行 lookdev.cel_paint")
    if v["mirror"] > 0 and not v["mirror_map"].strip():
        raise ValueError("要反射就在 mirror_map 里给一张图；只想要手绘金属的明暗条，用 metal")
    _shades(v["shades"])
    for name in ("base_map", "shade_map", "deep_map", "light_map", "shift_map", "bump_map", "light_bump_map",
                 "light_mask", "mirror_map"):  # fmt: skip
        if v[name].strip():
            _path(v[name])  # says so before anything changes
    for mat in mats:
        with material_post.lifted(mat):
            dress(mat, v)
    return Result(True, f"{len(mats)} 个材质改好了", {"materials": sorted(m.name for m in mats)})


def _file(name, text):
    return Param(name, "str", f"{text}，图片路径；空着为不用", default="")


def _number(name, text, default=0.0, low=0.0, high=1.0, **more):
    return Param(name, "float", text, default=default, min=low, max=high, **more)


REGISTRY.add(
    Operation(
        id="lookdev.cel_surface",
        label="赛璐璐材质细调",
        description="在赛璐璐材质上细调：明暗界线的软硬、再加两级影、每级颜色各用一张图、明暗偏移图、"
        "色阶和高光各自的法线图、高光的位置方向形状和分裂、反射图、手绘金属的明暗条、跟灯光变色。"
        "没写的项回到默认",
        params=(
            Param("objects", "str", "物体名，逗号分隔；空着为选中的", default=""),
            _number("shade_soft", "一号影界线过渡的宽度，占明暗全程的比例；0 为硬边"),
            _number("deep_soft", "更深几级影界线过渡的宽度"),
            Param(
                "shades", "str", "再加的影，从亮到暗写“起点=颜色”，如 0.12=#401830,0.05=#180818", default=""
            ),
            _file("base_map", "底色用的图"),
            _file("shade_map", "一号影用的图"),
            _file("deep_map", "二号影用的图"),
            _file("light_map", "高光用的图"),
            _number("shift", "整体变亮（正）或变暗（负）多少", low=-1.0),
            _file("shift_map", "明暗偏移图：中灰不变，亮处更难进影子，暗处更容易"),
            _number("shift_amount", "明暗偏移图的强度", 0.3, high=2.0),
            _number("edge", "明暗界线的毛边"),
            _number("edge_size", "毛边的粗细，按物体的单位", 0.1, 0.0001, 1000.0),
            _file("bump_map", "色阶用的法线图"),
            _number("bump", "色阶法线图的强度", 1.0, high=10.0),
            _file("light_bump_map", "高光用的法线图"),
            _number("light_bump", "高光法线图的强度", 1.0, high=10.0),
            _number("light_soft", "高光边缘的软硬；0 为硬边"),
            _number("light_x", "高光往旁边挪", low=-2.0, high=2.0),
            _number("light_y", "高光往上挪", low=-2.0, high=2.0),
            _number("light_turn", "高光转多少", low=-6.3, high=6.3, subtype="ANGLE"),
            _number("light_ratio", "高光长宽比", 1.0, 0.01, 100.0),
            _number("light_square", "高光变方"),
            _number("light_split_x", "高光左右分成两块，隔多远"),
            _number("light_split_y", "高光上下分成两块，隔多远"),
            _file("light_mask", "高光只出现在白的地方的图"),
            _file("mirror_map", "反射图"),
            Param("mirror_kind", "enum", "反射图是哪种", default="球面图", choices=("球面图", "全景图")),
            _number("mirror", "反射的强度"),
            Param("metal", "bool", "手绘金属：按反射方向排出天空、亮边、暗地平线", default=False),
            _number("lamp_color", "颜色跟主光颜色走多少"),
        ),
        run=_run,
    )
)
