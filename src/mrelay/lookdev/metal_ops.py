# SPDX-License-Identifier: GPL-3.0-only
"""A physically based metal that sits on top of any toon material.

The toon core lights metal like paint and stops every lamp at white. Here the metal part of a material is
real metal instead: no diffuse light, only highlights and reflections in its own colour. Metalness decides
where, so cloth and buckles can share one picture. It reads whatever the toon core is wired to, therefore any
texture works; run it again after changing textures.
"""

from __future__ import annotations

import bpy

from ..core.ops import REGISTRY, Operation, Param, Result
from . import toon_nodes, toon_ops

METAL = "MRelay Metal"
VERSION = 1
# Read from the toon core, by the same names.
SHARED = ("Base Color", "Metal", "Metal Color", "Metal Range", "Roughness", "Normal", "Emission", "Alpha")
SOCKETS = (
    ("Base Color", "NodeSocketColor", (0.8, 0.8, 0.8, 1)),
    ("Metal", "NodeSocketFloat", 0.0),
    ("Metal Color", "NodeSocketColor", (0.8, 0.5, 0.2, 1)),
    ("Metal Range", "NodeSocketFloat", 0.0),
    ("Roughness", "NodeSocketFloat", 0.3),
    ("Normal", "NodeSocketVector", (0, 0, 0)),
    ("Emission", "NodeSocketColor", (0, 0, 0, 1)),
    ("Alpha", "NodeSocketFloat", 1.0),
    ("Edge Color", "NodeSocketColor", (1, 1, 1, 1)),
    ("Brushed", "NodeSocketFloat", 0.0),
    ("Strength", "NodeSocketFloat", 1.0),
)


def metal_group():
    """The one group every metal shares: toon shader in, toon shader with real metal out."""
    group = bpy.data.node_groups.get(METAL)
    if group and group.get("mrelay_metal") == VERSION:
        return group
    group = bpy.data.node_groups.new(METAL, "ShaderNodeTree")
    group["mrelay_metal"] = VERSION
    face = group.interface
    face.new_socket("Toon", in_out="INPUT", socket_type="NodeSocketShader")
    for name, kind, value in SOCKETS:
        socket = face.new_socket(name, in_out="INPUT", socket_type=kind)
        socket.default_value = value
        if kind == "NodeSocketFloat":
            socket.min_value, socket.max_value = 0.0, 1.0
    face.new_socket("Shader", in_out="OUTPUT", socket_type="NodeSocketShader")

    t = toon_nodes._Tree(group)
    i = t.node("NodeGroupInput").outputs
    # A normal nobody wired arrives as zero: the surface has its own.
    wired = t.math("GREATER_THAN", t.vec("LENGTH", i["Normal"]), 0.01)
    normal = t.either(wired, t.node("ShaderNodeNewGeometry").outputs["Normal"], i["Normal"])
    # Metal told by its colour is as polished as the toon core makes it.
    keyed = toon_nodes._metal_key(t, i)
    polished = t.math("MINIMUM", i["Roughness"], 0.3)
    rough = t.math("MULTIPLY_ADD", keyed, t.math("SUBTRACT", polished, i["Roughness"]), i["Roughness"])
    metal = {"Base Color": i["Base Color"], "Edge Tint": i["Edge Color"], "Roughness": rough}
    metal |= {"Anisotropy": i["Brushed"], "Normal": normal}
    metal = t.node("ShaderNodeBsdfMetallic", metal).outputs[0]
    glow = t.node("ShaderNodeEmission", {"Color": i["Emission"]}).outputs[0]
    metal = t.node("ShaderNodeAddShader", {0: metal, 1: glow}).outputs[0]
    clear = t.node("ShaderNodeBsdfTransparent").outputs[0]
    metal = t.node("ShaderNodeMixShader", {0: i["Alpha"], 1: clear, 2: metal}).outputs[0]
    much = t.math("MULTIPLY", t.math("MAXIMUM", i["Metal"], keyed), i["Strength"])
    t.node(
        "NodeGroupOutput", {0: t.node("ShaderNodeMixShader", {0: much, 1: i["Toon"], 2: metal}).outputs[0]}
    )
    return group


def _follow(tree, source, target):
    """target shows what source shows, picture or number."""
    for link in list(target.links):
        tree.links.remove(link)
    if source.is_linked:
        tree.links.new(source.links[0].from_socket, target)
    else:
        target.default_value = source.default_value


def is_metal(core):
    metal = core.inputs["Metal"]
    return metal.is_linked or metal.default_value > 0.0 or core.inputs["Metal Range"].default_value > 0.0


def put(mat, **values):
    """Lays the metal over one toon material. True when the material has any metal."""
    core = toon_ops.npr_node(mat)
    if core is None or not is_metal(core):
        return False
    tree = mat.node_tree
    node = tree.nodes.get(METAL)
    if node is None:
        links = list(core.outputs["Shader"].links)
        node = tree.nodes.new("ShaderNodeGroup")
        node.name = node.label = METAL
        node.node_tree = metal_group()
        node.location = (core.location.x + 250, core.location.y - 150)
        for link in links:
            tree.links.new(node.outputs["Shader"], link.to_socket)
        tree.links.new(core.outputs["Shader"], node.inputs["Toon"])
    for name in SHARED:
        _follow(tree, core.inputs[name], node.inputs[name])
    for name, value in values.items():
        node.inputs[name].default_value = value
    return True


def take_off(mat):
    node = mat.node_tree.nodes.get(METAL) if mat and mat.node_tree else None
    if node is None:
        return False
    tree, toon = mat.node_tree, node.inputs["Toon"].links[0].from_socket
    for link in list(node.outputs["Shader"].links):
        tree.links.new(toon, link.to_socket)
    tree.nodes.remove(node)
    return True


def _metal(ctx, v):
    objects = toon_ops._npr_objects(ctx, v["objects"])
    mats = {m for o in objects for m in toon_ops._materials(o) if toon_ops.npr_node(m)}
    if v["strength"] == 0.0:
        done = [m.name for m in mats if take_off(m)]
        return Result(True, f"{len(done)} 个材质换回卡通金属", {"materials": sorted(done)})
    edge = (*toon_ops._hex(v["edge"])[:3], 1.0)
    values = {"Edge Color": edge, "Brushed": v["brushed"], "Strength": v["strength"]}
    done = [m.name for m in mats if put(m, **values)]
    if not done:
        raise ValueError("这些材质都没有金属：先用 lookdev.toon_metal 按颜色认，或用材质包给 metal 贴图")
    return Result(True, f"{len(done)} 个材质的金属部分换成 PBR 金属", {"materials": sorted(done)})


REGISTRY.add(
    Operation(
        id="lookdev.toon_pbr_metal",
        label="PBR 金属",
        description="把卡通材质里的金属部分换成物理金属：没有漫反射，只有高光和环境反射，按 Metal 贴图混合，"
        "布料和扣子可以共用一张图。读材质现有的底色、粗糙度和法线贴图；换过贴图后重跑一次",
        params=(
            Param("objects", "str", "物体名，逗号分隔；留空为全部卡通材质的物体", default=""),
            Param("strength", "float", "PBR 金属占多少；0 为换回卡通金属", default=1.0, min=0.0, max=1.0),
            Param("edge", "str", "擦边处的颜色 #RRGGBB；白色为普通金属", default="#FFFFFF"),
            Param("brushed", "float", "拉丝：高光沿一个方向拉长的程度", default=0.0, min=0.0, max=1.0),
        ),
        run=_metal,
    )
)
