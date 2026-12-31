# SPDX-License-Identifier: GPL-3.0-only
"""The colour a surface turns to in the shade, looked up from its own colour.

A table is a cube of colours. Here cubes stack along two more directions, layers and zones, each led by
something the surface knows: how it faces the light, which way it looks, an attribute, or a value to
animate. Cubes come from a curve of a few numbers, from picture strips, or from .cube files, and all end
in one linear picture, first layer on top.
"""

from __future__ import annotations

import json
import math
import os

import bpy
import numpy as np

from ..core.ops import REGISTRY, Operation, Param, Result
from . import shader_nodes, toon_nodes, toon_ops

SETUP = "mrelay_layers"
_MOST = 64  # cubes in one picture
_TO_LMS = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
_TO_LAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)
# light: how much lightness is left. curve: above 1 takes more from dark colours. color: how much colour is
# left. turn: hue, in degrees. toward and by: a hue that seeps in, and how much. vivid: strong colours end
# lighter or darker than greys.
PLAIN = {"light": 0.8, "curve": 1.0, "color": 1.0, "turn": 0.0, "toward": "#808080", "by": 0.0, "vivid": 0.0}
KINDS = {
    "skin": {
        "light": 0.81,
        "curve": 0.86,
        "color": 0.63,
        "turn": -9.0,
        "toward": "#d9917a",
        "by": 0.035,
        "vivid": -0.24,
    },
    "cloth": {"light": 0.77, "color": 0.88, "toward": "#8d76b0", "by": 0.017, "vivid": 0.05},
    "hair": {"light": 0.72, "curve": 1.05, "color": 1.05, "toward": "#6f78b8", "by": 0.015},
    "leather": {"light": 0.7, "color": 0.95, "toward": "#7a5fb0", "by": 0.03},
}
_DEEPER = 0.84  # what each further layer keeps of the lightness of the one before
_WARMER = 1.3  # how much more of its hue seeps in, so that deep skin is red and not grey
LEADS = "light、up、view、attribute:名字，或 0 到 1 的数"

LAYERS = """
vec3 coded(vec3 c)
{
    vec3 low = c * 12.92, high = 1.055 * pow(max(c, vec3(0.0)), vec3(0.4167)) - 0.055;
    return clamp(mix(low, high, step(vec3(0.0031308), c)), 0.0, 1.0);
}
vec3 texel(sampler2D table, float n, float cubes, float cube, float x, float y, float z)
{
    return texture(table, vec2((z * n + x + 0.5) / (n * n), 1.0 - (cube * n + y + 0.5) / (n * cubes))).rgb;
}
vec3 square(sampler2D table, float n, float cubes, float cube, float x, float y, float z)
{
    float left = floor(x), low = floor(y), right = min(left + 1.0, n - 1.0), up = min(low + 1.0, n - 1.0);
    vec3 a = texel(table, n, cubes, cube, left, low, z), b = texel(table, n, cubes, cube, right, low, z);
    vec3 c = texel(table, n, cubes, cube, left, up, z), d = texel(table, n, cubes, cube, right, up, z);
    return mix(mix(a, b, x - left), mix(c, d, x - left), y - low);
}
vec3 cube(sampler2D table, float n, float cubes, float at, vec3 c)
{
    float first = floor(c.b), second = min(first + 1.0, n - 1.0);
    return mix(square(table, n, cubes, at, c.r, c.g, first), square(table, n, cubes, at, c.r, c.g, second),
               c.b - first);
}
vec3 stack(sampler2D table, float n, float cubes, float layers, float zone, float at, vec3 c)
{
    if (layers < 1.5) return cube(table, n, cubes, zone, c);
    float first = floor(at), second = min(first + 1.0, layers - 1.0);
    return mix(cube(table, n, cubes, zone * layers + first, c),
               cube(table, n, cubes, zone * layers + second, c),
               at - first);
}
void main(vec3 color, vec3 row0, vec3 row1, vec3 row2, sampler2D table, float n, float layers, float zones,
          float layer, float zone, out vec3 result)
{
    vec3 c = coded(vec3(dot(row0, color), dot(row1, color), dot(row2, color))) * (n - 1.0);
    float cubes = layers * zones;
    float at = clamp(layer, 0.0, 1.0) * (layers - 1.0), where = clamp(zone, 0.0, 1.0) * (zones - 1.0);
    if (zones < 1.5) {
        result = stack(table, n, cubes, layers, 0.0, at, c);
    } else {
        float first = floor(where), second = min(first + 1.0, zones - 1.0);
        result = mix(stack(table, n, cubes, layers, first, at, c),
                     stack(table, n, cubes, layers, second, at, c),
                     where - first);
    }
}
"""


def _linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, (np.maximum(c, 0.0) + 0.055) ** 2.4 / 1.055**2.4)


def _coded(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 0.0) ** (1 / 2.4) - 0.055)


def _lab(c):
    return np.cbrt(np.asarray(c) @ _TO_LMS.T) @ _TO_LAB.T


def _hex(text):
    text = str(text).strip().lstrip("#")
    if len(text) != 6:
        raise ValueError(f"颜色要写成 #rrggbb，不是 {text!r}")
    return np.array([int(text[k : k + 2], 16) / 255 for k in (0, 2, 4)])


def _name(color):
    return "#" + "".join(f"{round(float(c) * 255):02x}" for c in np.clip(_coded(color), 0, 1))


def shade(colors, layer):
    """What linear Rec.709 colours turn to under one layer of numbers."""
    unknown = set(layer) - set(PLAIN)
    if unknown:
        raise ValueError(f"不认识的参数 {'、'.join(sorted(unknown))}；可用：{'、'.join(PLAIN)}")
    v = PLAIN | layer
    lab = _lab(colors)
    light, turn = np.maximum(lab[..., 0], 0.0), math.radians(v["turn"])
    a = lab[..., 1] * math.cos(turn) - lab[..., 2] * math.sin(turn)
    b = lab[..., 1] * math.sin(turn) + lab[..., 2] * math.cos(turn)
    lean = _lab(_linear(_hex(v["toward"])))[1:]
    lean = lean / max(float(np.hypot(*lean)), 1e-6) * v["by"] if np.hypot(*lean) > 1e-3 else lean * 0.0
    dark = v["light"] * light ** v["curve"] + v["vivid"] * np.hypot(lab[..., 1], lab[..., 2])
    out = np.stack(
        [np.maximum(dark, 0.0), v["color"] * a + lean[0] * light, v["color"] * b + lean[1] * light], -1
    )
    return np.maximum((out @ np.linalg.inv(_TO_LAB).T) ** 3 @ np.linalg.inv(_TO_LMS).T, 0.0)


def _grid(n):
    at = np.arange(n) / (n - 1)
    blue, green, red = np.meshgrid(at, at, at, indexing="ij")
    return np.stack([red, green, blue], -1)


def _resized(cube, n):
    """The cube at another size, read between its corners."""
    have = len(cube)
    if have == n:
        return cube
    for axis in range(3):
        at = np.arange(n) / (n - 1) * (have - 1)
        low = np.minimum(at.astype(int), have - 2)
        part = (at - low).reshape([-1 if k == axis else 1 for k in range(4)])
        cube = np.take(cube, low, axis) * (1 - part) + np.take(cube, low + 1, axis) * part
    return cube


def _read_cube(path):
    size, low, high, rows = 0, [0.0] * 3, [1.0] * 3, []
    with open(path, encoding="utf-8", errors="replace") as file:
        for line in file:
            words = line.split("#")[0].split()
            if not words:
                continue
            if words[0] == "LUT_3D_SIZE":
                size = int(words[1])
            elif words[0] == "DOMAIN_MIN":
                low = [float(w) for w in words[1:4]]
            elif words[0] == "DOMAIN_MAX":
                high = [float(w) for w in words[1:4]]
            elif words[0] == "LUT_1D_SIZE":
                raise ValueError(f"{os.path.basename(path)} 是一维表，这里要三维表（LUT_3D_SIZE）")
            elif words[0][0] in "-+.0123456789":
                rows.append([float(w) for w in words[:3]])
    if size < 2 or len(rows) != size**3:
        raise ValueError(f"{os.path.basename(path)} 不完整：边长 {size}，颜色只有 {len(rows)} 行")
    if low != [0.0] * 3 or high != [1.0] * 3:
        raise ValueError(f"{os.path.basename(path)} 的输入范围不是 0 到 1，先在调色软件里改成 0 到 1 再导出")
    return [_linear(np.array(rows).reshape(size, size, size, 3))]


def _read_strip(path):
    """Cubes in a picture of squares in a row; further rows are further layers."""
    image = bpy.data.images.load(path)
    try:
        wide, high = image.size
        n = math.isqrt(wide)
        if n < 2 or n * n != wide or high % n:
            raise ValueError(f"{os.path.basename(path)} 不是色表：宽要是方块边长的平方，高是边长的整数倍")
        pixels = np.empty(wide * high * image.channels, np.float32)
        image.pixels.foreach_get(pixels)
        pixels = pixels.reshape(high, wide, -1)[::-1, :, :3].astype(float)
        if not image.is_float:
            pixels = _linear(pixels)
    finally:
        bpy.data.images.remove(image)
    cubes = []
    for k in range(high // n):
        block = pixels[k * n : k * n + n]
        if block[: n // 2, :, 1].mean() > block[(n + 1) // 2 :, :, 1].mean():  # green runs up
            block = block[::-1]
        cubes.append(block.reshape(n, n, n, 3).transpose(1, 0, 2, 3))
    return cubes


def read(path):
    path = bpy.path.abspath(path.strip())
    if not os.path.isfile(path):
        raise ValueError(f"找不到色表文件 {path}")
    return _read_cube(path) if path.lower().endswith(".cube") else _read_strip(path)


def picture(name, zones):
    """One float picture of all cubes. zones: lists of cubes, equally many in each."""
    if len({len(z) for z in zones}) != 1:
        raise ValueError(f"每个区的层数要一样，现在是 {'、'.join(str(len(z)) for z in zones)}")
    cubes = [c for z in zones for c in z]
    if len(cubes) > _MOST:
        raise ValueError(f"层乘区一共 {len(cubes)} 块，最多 {_MOST} 块")
    n = max(len(c) for c in cubes)
    if n > 64:
        raise ValueError(f"色表边长 {n}，最多 64")
    rows = np.concatenate([_resized(c, n).transpose(1, 0, 2, 3).reshape(n, n * n, 3) for c in cubes])[::-1]
    image = bpy.data.images.new(name, n * n, len(rows), alpha=False, float_buffer=True, is_data=False)
    image.colorspace_settings.name = "Linear Rec.709"
    image.pixels.foreach_set(np.dstack([rows, np.ones(rows.shape[:2])]).astype(np.float32).ravel())
    image.update()
    image.pack()
    return image


def _lead(t, text):
    """What leads a direction of the stack, 0 to 1, as a node socket or a number."""
    text = text.strip()
    if text == "light":
        key = t.node("ShaderNodeGroup", node_tree=bpy.data.node_groups[toon_nodes.LIGHT]).outputs
        facing = t.vec("DOT_PRODUCT", t.node("ShaderNodeNewGeometry").outputs["Normal"], key["Direction"])
        return t.math("MULTIPLY_ADD", facing, -1.0, 0.2, clamp=True)
    if text == "up":
        up = t.node("ShaderNodeSeparateXYZ", {0: t.node("ShaderNodeNewGeometry").outputs["Normal"]}).outputs[
            2
        ]
        return t.math("MULTIPLY_ADD", up, 0.5, 0.5, clamp=True)
    if text == "view":
        return t.math("SUBTRACT", 1.0, t.node("ShaderNodeLayerWeight", {"Blend": 0.5}).outputs["Facing"])
    if text.startswith("attribute:") and text[10:].strip():
        return t.node("ShaderNodeAttribute", attribute_name=text[10:].strip()).outputs["Fac"]
    try:
        value = float(text)
    except ValueError:
        value = -1.0
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"不认识的驱动方式 {text!r}；可用：{LEADS}")
    return value


def feed(mat, image, setup):
    """Puts the stack on the material's Shade Table input."""
    core, tree = toon_ops.npr_node(mat), mat.node_tree
    layers, zones = int(setup["layers"]), int(setup["zones"])
    n = math.isqrt(image.size[0])
    if n * n != image.size[0] or image.size[1] != n * layers * zones:
        raise ValueError(f"{image.name} 的大小和 {layers} 层 {zones} 区对不上")
    image.colorspace_settings.name = "Linear Rec.709"
    group = bpy.data.node_groups.new(f"MRelay 多层阴影表 {image.name}", "ShaderNodeTree")
    try:
        group[SETUP] = json.dumps(setup)
        toon_nodes._socket(group, "Color", "NodeSocketColor")
        given = {}
        for name, count, lead in (("Layer", layers, setup["along"]), ("Zone", zones, setup["across"])):
            t = toon_nodes._Tree(group)
            given[name] = _lead(t, lead) if count > 1 else 0.0
            if count > 1 and isinstance(given[name], float):  # a value stays outside, to be animated
                toon_nodes._socket(group, name, "NodeSocketFloat", default=given[name], low=0.0, high=1.0)
        toon_nodes._socket(group, "Color", "NodeSocketColor", "OUTPUT")
        t = toon_nodes._Tree(group)
        i = t.node("NodeGroupInput").outputs
        found = shader_nodes.draw(
            t,
            LAYERS,
            color=i["Color"],
            table=shader_nodes.picture(image, interpolation="Closest"),
            n=float(n),
            layers=float(layers),
            zones=float(zones),
            layer=i["Layer"] if "Layer" in i else given["Layer"],
            zone=i["Zone"] if "Zone" in i else given["Zone"],
            **{f"row{k}": tuple(row) for k, row in enumerate(toon_ops._to_rec709())},
        )
        t.node("NodeGroupOutput", {0: found["result"]})
        shader_nodes.tidy(group)
    except Exception:
        bpy.data.node_groups.remove(group)
        raise
    socket = core.inputs["Shade Table"]
    if socket.is_linked:
        tree.nodes.remove(socket.links[0].from_node)
    node = tree.nodes.new("ShaderNodeGroup")
    node.node_tree = group
    node.location = (core.location.x - 300, core.location.y - 700)
    toon_ops._carry(tree, core.inputs["Base Color"], node.inputs["Color"])
    tree.links.new(node.outputs["Color"], socket)


def setup_of(core):
    """How the stack on this material is laid out; None for a plain table or none."""
    socket = core.inputs["Shade Table"]
    node = socket.links[0].from_node if socket.is_linked else None
    text = node.node_tree.get(SETUP) if node and node.type == "GROUP" and node.node_tree else None
    if not text:
        return None
    setup = json.loads(text)
    for name, key in (("Layer", "along"), ("Zone", "across")):
        if name in node.inputs:
            setup[key] = str(round(node.inputs[name].default_value, 6))
    return setup


def _numbers(text, kinds, count):
    """Zones of layers of numbers: from JSON, or from the named kinds with each layer deeper than the last."""
    if not text.strip():
        zones = []
        for kind in (k.strip() for k in kinds.split(",")):
            if kind not in KINDS:
                raise ValueError(f"不认识的种类 {kind!r}；可用：{'、'.join(KINDS)}")
            first = PLAIN | KINDS[kind]
            zones.append(
                [
                    first | {"light": first["light"] * _DEEPER**k, "by": first["by"] * _WARMER**k}
                    for k in range(count)
                ]
            )
        return zones
    try:
        given = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"curves 不是合法的 JSON：{e}") from None
    if isinstance(given, dict):
        given = [given]
    if isinstance(given, list) and given and all(isinstance(x, dict) for x in given):
        given = [given]
    if not (isinstance(given, list) and given and all(isinstance(z, list) and z for z in given)):
        raise ValueError("curves 写一层的参数、一串层，或一串区、每区一串层")
    return given


def _table(ctx, v):
    cores = []
    for obj in toon_ops._targets(ctx, v["objects"]):
        wanted = [m for m in toon_ops._materials(obj) if toon_ops.npr_node(m)]
        cores += [m for m in wanted if m not in cores and v["material"].strip() in ("", m.name)]
    if not cores:
        raise ValueError("这些物体上没有卡通材质，先用 lookdev.toon_apply")
    if v["tables"].strip():
        zones = [
            [c for f in z.split(",") if f.strip() for c in read(f)]
            for z in v["tables"].split(";")
            if z.strip()
        ]
    else:
        points = _linear(_grid(v["size"]))
        zones = [[shade(points, layer) for layer in z] for z in _numbers(v["curves"], v["kind"], v["layers"])]
    setup = {"layers": len(zones[0]), "zones": len(zones), "along": v["along"], "across": v["across"]}
    image = picture("MRelay 暗部色表", zones)
    try:
        for mat in cores:
            feed(mat, image, setup)
            toon_ops.npr_node(mat).inputs["Shade Table Use"].default_value = v["strength"]
    except Exception:
        if not image.users:
            bpy.data.images.remove(image)
        raise
    n = math.isqrt(image.size[0])
    sample = _linear(_hex(v["sample"]))
    corner = np.rint(_coded(sample) * (n - 1)).astype(int)
    shown = [[_name(_resized(c, n)[tuple(corner[::-1])]) for c in z] for z in zones]
    return Result(
        True,
        f"{len(cores)} 个材质接上暗部色表：边长 {n}，{setup['layers']} 层 {setup['zones']} 区；"
        f"{v['sample']} 变成 " + "；".join("、".join(z) for z in shown),
        {"materials": [m.name for m in cores], "image": image.name, "size": n, "shades": shown} | setup,
    )


REGISTRY.add(
    Operation(
        id="lookdev.shade_table",
        label="暗部色表",
        description="让每种颜色到了暗部变成该变的颜色：亮肤色变暖粉，白布变冷灰。"
        "用几个数生成，或读现成的条状图和 .cube；"
        "可以叠很多层（越背光越深）和很多区（一个材质里皮肤、皮革各一套）。要先有卡通材质",
        params=(
            Param("objects", "str", "物体名，逗号分隔，空着用选中的", default=""),
            Param("material", "str", "只改这个材质；空着改全部卡通材质", default=""),
            Param("kind", "str", f"种类：{'、'.join(KINDS)}；写几个就是几个区，逗号分隔", default="skin"),
            Param("layers", "int", "按种类生成几层，一层比一层深", default=2, min=1, max=16),
            Param(
                "curves",
                "str",
                "自己写参数，JSON：一层 {…}，几层 [{…},{…}]，几个区 [[…],[…]]。"
                "每层可写 light 留多少明度、curve 暗色多压、"
                "color 留多少彩度、turn 色相转几度、toward 往哪个颜色偏、"
                "by 偏多少、vivid 鲜艳的颜色再亮或再暗",
                default="",
            ),
            Param(
                "tables",
                "str",
                "现成的色表文件，条状图或 .cube；逗号隔开层，分号隔开区。写了就不用曲线",
                default="",
            ),
            Param("along", "str", f"层由什么驱动：{LEADS}", default="light"),
            Param("across", "str", f"区由什么驱动：{LEADS}", default="0"),
            Param("size", "int", "生成的色表边长", default=32, min=8, max=64),
            Param("strength", "float", "用多少", default=1.0, min=0.0, max=1.0),
            Param("sample", "str", "报告里拿哪个颜色举例", default="#f6dfd2"),
        ),
        run=_table,
    )
)
