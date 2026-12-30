# SPDX-License-Identifier: GPL-3.0-only
"""Subsurface scattering: skin, wax, jade, milk. Light goes in, wanders about and comes out next to it.

Blender does the wandering (random walk in Cycles, on the screen in EEVEE). A Principled BSDF only has to be
told; behind any other look, a toon one too, a layer of scattering is mixed in with the paint of the material.
"""

import json

from ..core.ops import REGISTRY, Operation, Param, Result
from . import behind, material_post, toon_nodes, toon_ops

GROUP, VERSION = "MRelay 次表面", 1
MARK = material_post.SKIN
PRESETS = {  # how far red, green and blue get; how far in all, for a body 1 high; shine; its roughness
    "皮肤": ((1.0, 0.36, 0.2), 0.006, 0.028, 0.42),
    "蜡": ((1.0, 0.7, 0.42), 0.04, 0.03, 0.4),
    "玉": ((0.45, 1.0, 0.6), 0.05, 0.04, 0.15),
    "牛奶": ((1.0, 0.92, 0.8), 0.03, 0.03, 0.2),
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


def _plain(mat):
    """The Principled BSDFs, if they are what the material shows."""
    return [n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED" and n.outputs[0].is_linked]


def _strip(mat):
    kept = json.loads(mat[MARK]) if isinstance(mat.get(MARK), str) else None
    behind.strip(mat, MARK)
    for name, values in (kept or {}).items():
        if node := mat.node_tree.nodes.get(name):
            for key, value in values.items():
                node.inputs[key].default_value = value
    return kept is not None


def _lay(mat, amount, far, depth, shine, rough):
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
        return Result(True, f"{done} 个材质不再散光", {"removed": done})
    if not mats:
        raise ValueError("这些物体上没有材质")
    far, depth, shine, rough = PRESETS[v["preset"]]
    depth = v["depth"] or depth * (v["height"] or max(max(o.dimensions) for o in objects))
    for mat in [behind.apart(objects, m, toon_ops._materials) for m in mats]:
        with material_post.lifted(mat):
            _lay(mat, v["amount"], far, depth, shine, rough)
    return Result(True, f"{len(mats)} 个材质有了次表面散射", {"depth": depth})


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
            Param("depth", "float", "光散多远，场景单位；0 为按大小算", default=0.0, min=0.0, max=1000.0),
            Param(
                "height",
                "float",
                "整个人多高，只选了头或手时填；0 为选中的大小",
                default=0.0,
                min=0.0,
                max=1e5,
            ),
            Param("remove", "bool", "去掉", default=False),
        ),
        run=_run,
    )
)
