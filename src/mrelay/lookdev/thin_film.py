# SPDX-License-Identifier: GPL-3.0-only
"""Thin film: the colours of soap bubbles, oil on water, coated cloth and beetles, behind any material.

Light that is sent back by the front and by the rear of a film meets itself; how thick the film is and how
slantwise it is looked at says which colours are left. That is the textbook sum for one film (Airy), worked
out for red, green and blue, each with the width of its band, so that thick films fade to white by themselves.
"""

import bpy

from ..core.ops import REGISTRY, Operation, Param, Result
from . import behind, eye_tears, material_post, real_size, toon_nodes, toon_ops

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
    ("花纹大小", 0.15, 100000.0),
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
        "粗糙": 0.35,
        "色带": 1.0,
    },
}


# How wide the pattern is, mm.
SWIRL = {"肥皂泡": 40, "油膜": 250, "镭射布": 180, "甲虫壳": 12, "赛璐璐": 220}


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
    laid = t.turn(place["Object"], "VECTOR", "OBJECT", "WORLD")  # in the size it has in the scene
    laid = vec("SCALE", laid, m("DIVIDE", 1.0, m("MAXIMUM", i["花纹大小"], 1e-9)))
    pattern = {"Vector": laid, "W": clock, "Scale": 1.0, "Detail": 2.0, "Distortion": 1.2}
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
    color = vec("SCALE", color, m("MULTIPLY", i["多亮"], behind.solid(t, i["Alpha"])))
    shine = t.node("ShaderNodeBsdfAnisotropic", {"Color": color, "Roughness": i["粗糙"]}).outputs[0]
    glow = t.node("ShaderNodeEmission", {0: color, 1: i["自己发光"]}).outputs[0]
    film_ = t.node("ShaderNodeAddShader", {0: shine, 1: glow}).outputs[0]
    t.node("NodeGroupOutput", {0: t.node("ShaderNodeAddShader", {0: i["Shader"], 1: film_}).outputs[0]})
    return group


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
    mats = behind.chosen(objects, v["materials"], toon_ops._materials)
    if v["remove"]:
        done = 0
        for mat in mats:
            with material_post.lifted(mat):
                done += behind.strip(mat, MARK)
            behind.together(objects, mat)
        return Result(True, f"{done} 个材质去掉了薄膜", {"removed": done})
    bare = [o for o in objects if not any(toon_ops._materials(o))]
    if bare and not v["materials"].strip():
        mats.append(bubble())
        for obj in bare:
            obj.data.materials.clear()
            obj.data.materials.append(mats[-1])
    if not mats:
        raise ValueError("这些物体上没有材质")
    how = {name: value for name, value, _ in DIALS if name != "Alpha"} | PRESETS[v["preset"]]
    for key, name in (("thickness", "厚度"), ("vary", "厚薄差"), ("flow", "流动快慢")):
        if v[key] >= 0:
            how[name] = v[key]
    how["花纹大小"] = real_size.mm(ctx, v["scale"] if v["scale"] > 0 else SWIRL[v["preset"]])
    how["多亮"] *= v["amount"]
    how["染色"] = eye_tears._linear(v["color"])
    for mat in mats:
        behind.lay(mat, MARK, film_group(), "薄膜干涉", how)
    return Result(
        True,
        f"{len(mats)} 个材质有了薄膜{real_size.note(ctx, objects)}",
        {"materials": [m.name for m in mats]},
    )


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
                "scale", "float", "花纹有多宽，毫米；-1 为跟着 preset", default=-1.0, min=-1.0, max=100000.0
            ),
            Param("flow", "float", "花纹流动得多快；-1 为跟着 preset", default=-1.0, min=-1.0, max=1.0),
            Param("color", "str", "再染一层颜色 #RRGGBB", default="#FFFFFF"),
            Param("remove", "bool", "去掉", default=False),
        ),
        run=_run,
    )
)
