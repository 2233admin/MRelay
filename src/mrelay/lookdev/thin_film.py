# SPDX-License-Identifier: GPL-3.0-only
"""Thin film: the colours of soap bubbles, oil on water, coated cloth and beetles, behind any material.

Light that is sent back by the front and by the rear of a film meets itself; how thick the film is and how
slantwise it is looked at says which colours are left. That is the textbook sum for one film (Airy), worked
out for red, green and blue, each with the width of its band, so that thick films fade to white by themselves.
"""

import json

import bpy

from ..core.ops import REGISTRY, Operation, Param, Result
from . import eye_tears, material_post, toon_nodes, toon_ops

GROUP, VERSION = "MRelay 薄膜干涉", 1
MARK = material_post.FILM
BANDS = (
    (612.0, 45.0),
    (549.0, 45.0),
    (465.0, 30.0),
)  # nm: middle and half width of what the eye takes as R, G, B
DIALS = (  # socket, value, highest
    ("多亮", 4.0, 50.0),
    ("厚度", 380.0, 5000.0),
    ("厚薄差", 200.0, 5000.0),
    ("花纹大小", 1.5, 1000.0),
    ("流动快慢", 0.0, 1.0),
    ("往下流", 0.0, 1.0),
    ("膜的折射率", 1.33, 4.0),
    ("底下的折射率", 1.0, 4.0),
    ("粗糙", 0.05, 1.0),
    ("色带", 0.0, 1.0),
    ("自己发光", 0.0, 10.0),
    ("Alpha", 1.0, 1.0),
)
PRESETS = {
    "肥皂泡": {"多亮": 5.0, "厚度": 420.0, "厚薄差": 260.0, "往下流": 0.7, "流动快慢": 0.01},
    "油膜": {
        "多亮": 6.0,
        "厚度": 330.0,
        "厚薄差": 330.0,
        "膜的折射率": 1.5,
        "底下的折射率": 1.33,
        "粗糙": 0.02,
    },
    "镭射布": {
        "多亮": 1.3,
        "厚度": 560.0,
        "厚薄差": 90.0,
        "膜的折射率": 1.7,
        "底下的折射率": 1.0,
        "粗糙": 0.28,
    },
    "甲虫壳": {
        "多亮": 1.6,
        "厚度": 300.0,
        "厚薄差": 30.0,
        "膜的折射率": 1.56,
        "底下的折射率": 2.4,
        "粗糙": 0.18,
    },
    "赛璐璐": {
        "多亮": 3.0,
        "厚度": 420.0,
        "厚薄差": 150.0,
        "膜的折射率": 1.6,
        "底下的折射率": 2.4,
        "花纹大小": 0.8,
        "粗糙": 0.35,
        "色带": 1.0,
    },
}


def film_group():
    group, new = toon_nodes._group(GROUP, "ShaderNodeTree", VERSION)
    if not new:
        return group
    socket = toon_nodes._socket
    socket(group, "Shader", "NodeSocketShader")
    socket(group, "染色", "NodeSocketColor", default=(1, 1, 1, 1))
    for name, value, high in DIALS:
        socket(group, name, "NodeSocketFloat", default=value, low=1.0 if "折射率" in name else 0.0, high=high)
    socket(group, "Shader", "NodeSocketShader", "OUTPUT")
    t = toon_nodes._Tree(group)
    i, m, vec = t.node("NodeGroupInput").outputs, t.math, t.vec

    # How thick: a pattern that drifts, and a film that hangs is thin above and thick below.
    place = t.node("ShaderNodeTexCoord").outputs
    clock = m("MULTIPLY", t.node("GeometryNodeInputSceneTime").outputs["Frame"], i["流动快慢"])
    pattern = {
        "Vector": place["Object"],
        "W": clock,
        "Scale": i["花纹大小"],
        "Detail": 2.0,
        "Distortion": 1.2,
    }
    swirl = t.node("ShaderNodeTexNoise", pattern, noise_dimensions="4D").outputs["Factor"]
    height = t.node("ShaderNodeSeparateXYZ", {0: place["Generated"]}).outputs[2]
    swirl = m("MULTIPLY", m("SUBTRACT", swirl, 0.5), 2.0)
    hang = m("MULTIPLY", m("SUBTRACT", 0.5, height), m("MULTIPLY", i["往下流"], i["厚度"]))
    thick = m("ADD", m("MULTIPLY_ADD", swirl, i["厚薄差"], i["厚度"]), hang)
    thick = m("MAXIMUM", thick, 0.0)

    about = t.node("ShaderNodeNewGeometry").outputs
    face = m("MAXIMUM", m("ABSOLUTE", vec("DOT_PRODUCT", about["Normal"], about["Incoming"])), 0.02)
    film, under = i["膜的折射率"], i["底下的折射率"]
    # Snell: the slant in the film and under it.
    bent = m("SUBTRACT", 1.0, m("MULTIPLY", face, face))
    inside = m("SQRT", m("MAXIMUM", m("SUBTRACT", 1.0, m("DIVIDE", bent, m("MULTIPLY", film, film))), 1e-4))
    below = m("SQRT", m("MAXIMUM", m("SUBTRACT", 1.0, m("DIVIDE", bent, m("MULTIPLY", under, under))), 1e-4))

    def bounce(a, cos_a, b, cos_b):
        """How much of the wave comes back where a meets b, for light swinging across the slant."""
        x, y = m("MULTIPLY", a, cos_a), m("MULTIPLY", b, cos_b)
        return m("DIVIDE", m("SUBTRACT", x, y), m("ADD", x, y))

    front, rear = bounce(1.0, face, film, inside), bounce(film, inside, under, below)
    both = m("MULTIPLY", front, rear)
    way = m("MULTIPLY", m("MULTIPLY", m("MULTIPLY", film, thick), inside), 12.566371)  # 4 pi n d cos, in nm
    squares = m("ADD", m("MULTIPLY", front, front), m("MULTIPLY", rear, rear))
    seen = []
    for middle, half in BANDS:
        turn = m("COSINE", m("DIVIDE", way, middle))
        # Colours side by side in a band come out of step: a thick film has no rings left.
        blur = m("DIVIDE", m("MULTIPLY", way, half / 2), middle * middle)
        turn = m("MULTIPLY", turn, m("EXPONENT", m("MULTIPLY", m("MULTIPLY", blur, blur), -0.5)))
        cross = m("MULTIPLY", m("MULTIPLY", both, turn), 2.0)
        back = m("DIVIDE", m("ADD", squares, cross), m("ADD", m("MULTIPLY_ADD", both, both, 1.0), cross))
        seen.append(back)
    color = t.node("ShaderNodeCombineColor", dict(enumerate(seen))).outputs[0]
    # Drawn by hand the rings are flat stripes: a few steps round the hues, one brightness.
    ring = m("FRACT", m("DIVIDE", way, 12.566371 * 270.0))
    hue = m("DIVIDE", m("ADD", m("FLOOR", m("MULTIPLY", ring, 7.0)), 0.5), 7.0)
    flat = t.node("ShaderNodeCombineColor", {0: hue, 1: 0.6, 2: squares}, mode="HSV").outputs[0]
    color = vec("MULTIPLY", t.mix(i["色带"], color, flat), i["染色"])
    color = vec("SCALE", color, m("MULTIPLY", i["多亮"], i["Alpha"]))
    shine = t.node("ShaderNodeBsdfAnisotropic", {"Color": color, "Roughness": i["粗糙"]}).outputs[0]
    glow = t.node("ShaderNodeEmission", {0: color, 1: i["自己发光"]}).outputs[0]
    film_ = t.node("ShaderNodeAddShader", {0: shine, 1: glow}).outputs[0]
    t.node("NodeGroupOutput", {0: t.node("ShaderNodeAddShader", {0: i["Shader"], 1: film_}).outputs[0]})
    return group


def strip(mat):
    """The material as it was; whether there was a film on it."""
    tree = mat.node_tree
    nodes = [n for n in tree.nodes if n.get(MARK)] if tree else []
    for node in nodes:
        source = next((k.from_socket for k in node.inputs["Shader"].links), None)
        for link in list(node.outputs[0].links):
            target = link.to_socket
            tree.links.remove(link)
            if source:
                tree.links.new(source, target)
        tree.nodes.remove(node)
    if MARK in mat:
        del mat[MARK]
    return bool(nodes)


def lay(mat, how):
    with material_post.lifted(mat):
        strip(mat)
        tree = mat.node_tree
        ends = [n for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and n.inputs["Surface"].is_linked]
        if not ends:
            raise ValueError(f"材质 {mat.name} 的输出上没有接东西")
        t = toon_nodes._Tree(tree)
        made = {}
        for end in ends:
            source = end.inputs["Surface"].links[0].from_socket
            key = source.node.name, source.name
            if key not in made:
                node = t.node("ShaderNodeGroup", {"Shader": source} | how, node_tree=film_group())
                node.label, node[MARK] = "薄膜干涉", True
                node.location = end.location.x - 200, end.location.y + 60
                made[key] = node
            tree.links.new(made[key].outputs[0], end.inputs["Surface"])
        mat[MARK] = json.dumps({k: v for k, v in how.items() if k != "染色"}, ensure_ascii=False)


def bubble():
    """A material that is nothing but the film: for bubbles."""
    mat = bpy.data.materials.new("泡泡")
    mat.node_tree.nodes.clear()
    t = toon_nodes._Tree(mat.node_tree)
    t.node("ShaderNodeOutputMaterial", {0: t.node("ShaderNodeBsdfTransparent").outputs[0]})
    mat.surface_render_method = "BLENDED"
    return mat


def _run(ctx, v):
    objects = toon_ops._targets(ctx, v["objects"], toon_ops.SHAPES)
    only = {n.strip() for n in v["materials"].replace("，", ",").split(",") if n.strip()}
    mats = {m for o in objects for m in toon_ops._materials(o) if m and m.node_tree}
    if missing := only - {m.name for m in mats}:
        there = "、".join(sorted(m.name for m in mats)) or "无"
        raise ValueError(f"这些物体上没有材质 {'、'.join(sorted(missing))}；现有：{there}")
    mats = sorted((m for m in mats if not only or m.name in only), key=lambda m: m.name)
    if v["remove"]:
        done = 0
        for mat in mats:
            with material_post.lifted(mat):
                done += strip(mat)
        return Result(True, f"{done} 个材质去掉了薄膜", {"removed": done})
    bare = [o for o in objects if not any(toon_ops._materials(o))]
    if bare and not only:
        mats.append(bubble())
        for obj in bare:
            obj.data.materials.clear()
            obj.data.materials.append(mats[-1])
    if not mats:
        raise ValueError("这些物体上没有材质")
    how = {name: value for name, value, _ in DIALS if name != "Alpha"} | PRESETS[v["preset"]]
    for key, name in (("thickness", "厚度"), ("vary", "厚薄差"), ("scale", "花纹大小"), ("flow", "流动快慢")):
        if v[key] >= 0:
            how[name] = v[key]
    how["多亮"] *= v["amount"]
    how["染色"] = eye_tears._linear(v["color"])
    for mat in mats:
        lay(mat, how)
    return Result(True, f"{len(mats)} 个材质有了薄膜", {"materials": [m.name for m in mats]})


REGISTRY.add(
    Operation(
        id="lookdev.thin_film",
        label="薄膜干涉",
        description="肥皂泡、水面油膜、镭射布、甲虫壳那种随角度变的彩色，按膜的厚度算出来。"
        "接在任何材质后面，不改原材质，能单独去掉；没有材质的物体会变成透明的泡泡",
        params=(
            Param("objects", "str", "物体名，逗号分隔；留空为选中的", default=""),
            Param("materials", "str", "只处理这些材质，逗号分隔；留空为全部", default=""),
            Param("preset", "enum", "现成的一种", default="肥皂泡", choices=tuple(PRESETS)),
            Param("amount", "float", "彩色有多亮", default=1.0, min=0.0, max=10.0),
            Param(
                "thickness", "float", "膜有多厚，纳米；-1 为跟着 preset", default=-1.0, min=-1.0, max=5000.0
            ),
            Param(
                "vary", "float", "各处厚薄差多少，纳米；-1 为跟着 preset", default=-1.0, min=-1.0, max=5000.0
            ),
            Param(
                "scale", "float", "花纹的大小，越大越细；-1 为跟着 preset", default=-1.0, min=-1.0, max=1000.0
            ),
            Param("flow", "float", "花纹流动得多快；-1 为跟着 preset", default=-1.0, min=-1.0, max=1.0),
            Param("color", "str", "再染一层颜色 #RRGGBB", default="#FFFFFF"),
            Param("remove", "bool", "去掉", default=False),
        ),
        run=_run,
    )
)
