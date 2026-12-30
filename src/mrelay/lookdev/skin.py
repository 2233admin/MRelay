# SPDX-License-Identifier: GPL-3.0-only
"""Subsurface scattering: skin, wax, jade, milk. Light goes in, wanders about and comes out next to it.

Blender does the wandering (random walk in Cycles, on the screen in EEVEE). A Principled BSDF only has to be
told; behind any other look, a toon one too, a layer of scattering is mixed in with the paint of the material.
"""

import json

from ..core.ops import REGISTRY, Operation, Param, Result
from . import behind, material_post, real_size, toon_nodes, toon_ops, wet

GROUP, DETAIL, VERSION = "MRelay 次表面", "MRelay 皮肤细节", 1
MARK = material_post.SKIN
PRESETS = {  # how far red, green and blue get; how far in all, mm; shine; its roughness
    "皮肤": ((1.0, 0.37, 0.19), 3.7, 0.028, 0.42),
    "蜡": ((1.0, 0.7, 0.42), 12.0, 0.03, 0.4),
    "玉": ((0.45, 1.0, 0.6), 15.0, 0.04, 0.15),
    "牛奶": ((1.0, 0.92, 0.8), 8.0, 0.03, 0.2),
}
TOLD = ("Subsurface Weight", "Subsurface Radius", "Subsurface Scale")


def group():
    tree, new = toon_nodes._group(GROUP, "ShaderNodeTree", VERSION)
    if not new:
        return tree
    socket = toon_nodes._socket
    socket(tree, "Shader", "NodeSocketShader")
    socket(tree, "底色", "NodeSocketColor", default=(0.8, 0.5, 0.4, 1))
    socket(tree, "散多远", "NodeSocketVector", default=(1.0, 0.36, 0.2))
    for key, value, high in (
        ("多少", 0.5, 1.0),
        ("深", 0.01, 1000.0),
        ("油光", 0.03, 1.0),
        ("粗糙", 0.4, 1.0),
        ("Alpha", 1.0, 1.0),
    ):
        socket(tree, key, "NodeSocketFloat", default=value, low=0.0, high=high)
    socket(tree, "Shader", "NodeSocketShader", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i = t.node("NodeGroupInput").outputs
    much = t.math("MULTIPLY", i["多少"], behind.solid(t, i["Alpha"]))
    inside = {"Color": i["底色"], "Scale": i["深"], "Radius": i["散多远"]}
    inside = t.node("ShaderNodeSubsurfaceScattering", inside).outputs[0]
    gloss = t.node("ShaderNodeBsdfAnisotropic", {"Color": (1, 1, 1, 1), "Roughness": i["粗糙"]}).outputs[0]
    inside = t.node("ShaderNodeMixShader", {0: i["油光"], 1: inside, 2: gloss}).outputs[0]
    t.node(
        "NodeGroupOutput",
        {0: t.node("ShaderNodeMixShader", {0: much, 1: i["Shader"], 2: inside}).outputs[0]},
    )
    return tree


def detail_group():
    """What keeps skin from looking like wax: blood and pigment in patches, fine furrows, uneven oil.

    Everything lies on the points at rest and has the size it has on a body, so it blurs into the plain colour
    from far away by itself.
    """
    tree, new = toon_nodes._group(DETAIL, "ShaderNodeTree", VERSION)
    if not new:
        return tree
    socket = toon_nodes._socket
    socket(tree, "底色", "NodeSocketColor", default=(0.8, 0.5, 0.4, 1))
    for key, value, high in (
        ("毫米", 0.001, 1000.0),
        ("血色", 0.5, 2.0),
        ("斑点", 0.4, 2.0),
        ("纹理", 0.5, 4.0),
    ):
        socket(tree, key, "NodeSocketFloat", default=value, low=0.0, high=high)
    for key, kind in (("Color", "Color"), ("Normal", "Vector"), ("Roughness", "Float")):
        socket(tree, key, f"NodeSocket{kind}", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i, m, vec = t.node("NodeGroupInput").outputs, t.math, t.vec
    place = t.node("ShaderNodeAttribute", attribute_name=wet.PLACE).outputs["Vector"]
    place = vec("SCALE", place, m("DIVIDE", 1.0, m("MAXIMUM", i["毫米"], 1e-9)))  # in millimetres

    def noise(size, detail=3.0, rough=0.55):
        given = {"Vector": place, "Scale": 1 / size, "Detail": detail, "Roughness": rough}
        return t.node("ShaderNodeTexNoise", given).outputs["Factor"]

    # Blood: it takes green and blue away. Pigment: it takes blue most, then green, then red.
    blood = m(
        "MULTIPLY", m("ADD", m("SUBTRACT", noise(38.0), 0.5), m("SUBTRACT", noise(6.0), 0.5)), i["血色"]
    )
    dark = m("MULTIPLY", t.step(noise(3.2, 2.0), 0.62, 0.74), t.step(noise(45.0), 0.42, 0.62))
    dark = m("MULTIPLY", m("ADD", dark, m("MULTIPLY", m("SUBTRACT", noise(70.0), 0.5), 0.7)), i["斑点"])
    parts = t.node("ShaderNodeSeparateColor", {0: i["底色"]}).outputs
    takes = ((0.12, 0.55), (1.0, 0.95), (0.85, 1.5))
    kept = {}
    for k, (red, brown) in enumerate(takes):
        lost = m("ADD", m("MULTIPLY", blood, red), m("MULTIPLY", dark, brown))
        kept[k] = m("MULTIPLY", parts[k], m("EXPONENT", m("MULTIPLY", lost, -1.0)))
    color = t.node("ShaderNodeCombineColor", kept).outputs[0]
    # The relief: plates of a millimetre or so between furrows, finer ones on them, pores here and there.
    bent = vec(
        "ADD", place, vec("SCALE", t.node("ShaderNodeTexNoise", {"Vector": place}).outputs["Color"], 0.8)
    )
    tall = 0.0
    for size, deep in ((1.3, 1.0), (0.55, 0.45)):
        given = {"Vector": bent, "Scale": 1 / size}
        edge = t.node("ShaderNodeTexVoronoi", given, feature="DISTANCE_TO_EDGE").outputs["Distance"]
        tall = m("MULTIPLY_ADD", t.step(edge, 0.0, 0.16), deep, tall)
    pore = t.node("ShaderNodeTexVoronoi", {"Vector": place, "Scale": 1 / 4.5}).outputs["Distance"]
    pore = t.step(pore, 0.09, 0.0)
    tall = m("MULTIPLY_ADD", pore, -2.2, tall)
    tall = m("MULTIPLY", m("MULTIPLY", tall, i["纹理"]), m("MULTIPLY", i["毫米"], 0.06))
    normal = t.node("ShaderNodeBump", {"Height": tall, "Distance": 1.0, "Strength": 1.0}).outputs[0]
    oil = m("MULTIPLY_ADD", m("SUBTRACT", noise(22.0), 0.5), 0.35, 0.47)
    t.node("NodeGroupOutput", {0: color, 1: normal, 2: oil})
    return tree


# A second, sharper shine from the oil on top, and the soft edge that the down on skin gives.
OIL = {"Coat Weight": 0.18, "Coat Roughness": 0.24, "Sheen Weight": 0.12, "Sheen Roughness": 0.45}


def _refine(mat, unit, much):
    """Puts the detail on the Principled BSDFs; what it changed, to be put back."""
    told = {}
    for node in _plain(mat):
        socket = node.inputs["Base Color"]
        how = {"毫米": unit, "血色": 0.22 * much, "斑点": 0.16 * much, "纹理": much}
        behind.paint(mat, MARK, detail_group(), "皮肤细节", how, [socket])
        laid = socket.links[0].from_node
        for key in ("Normal", "Roughness"):
            if not node.inputs[key].is_linked:
                mat.node_tree.links.new(laid.outputs[key], node.inputs[key])
        for key, value in OIL.items():
            if not node.inputs[key].is_linked:
                told.setdefault(node.name, {})[key] = node.inputs[key].default_value
                node.inputs[key].default_value = value
    return told


def _plain(mat):
    """The Principled BSDFs, if they are what the material shows."""
    return [n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED" and n.outputs[0].is_linked]


def _strip(mat):
    kept = json.loads(mat[MARK]) if isinstance(mat.get(MARK), str) else None
    behind.strip(mat, MARK)
    behind.unpaint(mat, MARK)
    for name, values in (kept or {}).items():
        if node := mat.node_tree.nodes.get(name):
            for key, value in values.items():
                node.inputs[key].default_value = value
    return kept is not None


def _lay(mat, amount, far, depth, shine, rough, unit, detail):
    _strip(mat)
    if nodes := _plain(mat):
        kept = {}
        for node in nodes:
            told = dict(zip(TOLD, (amount, far, depth), strict=True))
            free = [k for k in TOLD if not node.inputs[k].is_linked]
            olds = {k: node.inputs[k].default_value for k in free}
            kept[node.name] = {k: list(o) if hasattr(o, "__len__") else o for k, o in olds.items()}
            for key in free:
                node.inputs[key].default_value = told[key]
        for name, values in (_refine(mat, unit, detail) if detail else {}).items():
            kept[name] |= values
        mat[MARK] = json.dumps(kept)
        return
    color = behind.painted(mat.node_tree)[0]
    if color is None:
        raise ValueError(f"材质 {mat.name} 没认出底色入口，不知道该散出什么颜色")
    how = {"底色": color, "散多远": far, "多少": amount, "深": depth, "油光": shine, "粗糙": rough}
    behind.lay(mat, MARK, group(), "次表面散射", how)
    mat[MARK] = "{}"


def _run(ctx, v):
    objects = toon_ops._targets(ctx, v["objects"], toon_ops.SHAPES)
    mats = behind.chosen(objects, v["materials"], toon_ops._materials)
    if v["remove"]:
        done = 0
        for mat in mats:
            with material_post.lifted(mat):
                done += _strip(mat)
            behind.together(objects, mat)
        for obj in objects:
            wet.forget(ctx, obj)
        return Result(True, f"{done} 个材质不再散光", {"removed": done})
    if not mats:
        raise ValueError("这些物体上没有材质")
    far, depth, shine, rough = PRESETS[v["preset"]]
    depth = real_size.mm(ctx, v["depth"] or depth)
    detail = v["detail"] if v["preset"] == "皮肤" and all(o.type == "MESH" for o in objects) else 0.0
    for mat in [behind.apart(objects, m, toon_ops._materials) for m in mats]:
        with material_post.lifted(mat):
            _lay(mat, v["amount"], far, depth, shine, rough, real_size.mm(ctx, 1.0), detail)
    for obj in objects if detail else ():
        wet.settle(ctx, obj, True, sky=False)
    return Result(True, f"{len(mats)} 个材质有了次表面散射{real_size.note(ctx, objects)}", {"depth": depth})


REGISTRY.add(
    Operation(
        id="lookdev.skin",
        label="次表面散射",
        description="光钻进皮肤、蜡、玉里再散出来：明暗交界发红，薄的地方透亮。"
        "写实材质直接开 Blender 自己的散射，卡通材质后面掺一层，能单独去掉",
        params=(
            Param("objects", "str", "物体名，逗号分隔；留空为选中的", default=""),
            Param("materials", "str", "只处理这些材质，逗号分隔；留空为全部", default=""),
            Param("preset", "enum", "什么东西", default="皮肤", choices=tuple(PRESETS)),
            Param("amount", "float", "掺多少；写实用 1，卡通用 0.3 到 0.6", default=1.0, min=0.0, max=1.0),
            Param(
                "depth",
                "float",
                "光散多远，毫米；0 为跟着 preset，皮肤是 3.7",
                default=0.0,
                min=0.0,
                max=1000.0,
            ),
            Param(
                "detail",
                "float",
                "皮肤细节：血色、斑点、纹理、油光；只给写实皮肤",
                default=1.0,
                min=0.0,
                max=4.0,
            ),
            Param("remove", "bool", "去掉", default=False),
        ),
        run=_run,
    )
)
