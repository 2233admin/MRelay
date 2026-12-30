# SPDX-License-Identifier: GPL-3.0-only
"""Operation: pictures at different depths in one sheet, for the eyes of a drawn face."""

from __future__ import annotations

import itertools
import json
import re

import bpy

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result
from . import eye_layers, toon_nodes, toon_ops

MARK, KEPT = "mrelay_eye", "mrelay_eye_was"


def _image(name):
    """A picture of the file, or one from the disk."""
    if name in bpy.data.images:
        return bpy.data.images[name]
    path = prefs.project_root() / bpy.path.abspath(name)
    if not path.is_file():
        raise ValueError(f"找不到图 {name}：写文件里已有的图名，或图的路径")
    return bpy.data.images.load(str(path), check_existing=True)


def parse(text):
    """Layers out of "底.png=0.2; 光.png=0.1 相加 晃; 高光.png=-0.05 大1.2"."""
    layers = []
    for part in filter(None, (p.strip() for p in re.split(r"[;；\n]", text))):
        name, equals, rest = part.rpartition("=")
        words = rest.split()
        try:
            layer = eye_layers.Layer(name.strip(), None, float(words[0]))
            if not equals or not layer.name or abs(layer.depth) > 2:
                raise ValueError
            for word in words[1:]:
                if word in eye_layers.BLENDS:
                    layer.blend = word
                elif word == "晃":
                    layer.sways = True
                elif word.startswith("大") and 0.01 <= float(word[1:]) <= 10:
                    layer.size = float(word[1:])
                else:
                    raise ValueError
        except (ValueError, IndexError):
            raise ValueError(
                f"看不懂这一层：{part}。写成 图=深度，后面可以加 {'、'.join(eye_layers.BLENDS)}、晃、大1.2；"
                "深度在 -2 到 2 之间，正的在里面，负的浮在外面"
            ) from None
        layers.append(layer)
    if len(layers) > 16:
        raise ValueError("最多 16 层")
    if any(a.depth < 0 <= b.depth for a, b in itertools.pairwise(layers)):
        raise ValueError("浮在外面的层（负深度）要排在里面的层后面")
    for layer in layers:
        layer.image = _image(layer.name)
        layer.name = bpy.path.display_name_from_filepath(layer.name) or layer.name
    names = [layer.name for layer in layers]
    for k, layer in enumerate(layers):  # one picture may be used at several depths
        if names.count(layer.name) > 1:
            layer.name = f"{layer.name}{k + 1}"
    return layers


def take_out(mat):
    """The material as it was before."""
    if mat is None or KEPT not in mat:
        return False
    tree, kept = mat.node_tree, json.loads(mat[KEPT])
    groups = {n.node_tree for n in tree.nodes if n.get(MARK) and n.type == "GROUP"}
    out = tree.nodes.get(kept["out"])
    ours = out is not None and out.inputs[0].is_linked and out.inputs[0].links[0].from_node.get(MARK)
    for node in [n for n in tree.nodes if n.get(MARK)]:
        tree.nodes.remove(node)
    if ours and (source := tree.nodes.get(kept["node"])):
        tree.links.new(source.outputs[kept["socket"]], out.inputs[0])
    for group in groups:
        if group and not group.users:
            bpy.data.node_groups.remove(group)
    del mat[KEPT]
    return True


def put_in(mat, group, v):
    tree = mat.node_tree
    out = toon_ops._output(tree)
    link = out.inputs[0].links[0] if out.inputs[0].is_linked else None
    kept = {"out": out.name, "node": "", "socket": 0}
    if link:
        kept |= {
            "node": link.from_node.name,
            "socket": list(link.from_node.outputs).index(link.from_socket),
        }
    before, t = set(tree.nodes), toon_nodes._Tree(tree)
    dials = {"深度倍数": v["depth"], "折射": v["refraction"], "晃动": v["sway"], "晃动快慢": v["speed"]}
    eye = t.node("ShaderNodeGroup", dials, node_tree=group)
    color = eye.outputs["Color"]
    if v["shade"] > 0:  # an eye is painted, so of the light it takes only whether it is in the shade
        lit = t.node("ShaderNodeBsdfDiffuse", {"Color": (1.0, 1.0, 1.0, 1.0)}).outputs[0]
        lit = t.node("ShaderNodeShaderToRGB", {0: lit}).outputs["Color"]
        dark = t.math("MULTIPLY", t.math("SUBTRACT", 1.0, t.step(lit, 0.1, 0.3)), v["shade"])
        color = t.mix(dark, color, t.mix(1.0, color, (0.45, 0.42, 0.6, 1.0), "MULTIPLY"))
    light = t.node("ShaderNodeEmission", {"Color": color}).outputs[0]
    clear = t.node("ShaderNodeBsdfTransparent").outputs[0]
    done = t.node("ShaderNodeMixShader", {0: eye.outputs["Alpha"], 1: clear, 2: light}).outputs[0]
    tree.links.new(done, out.inputs[0])
    for node in set(tree.nodes) - before:
        node[MARK] = True
    eye.label = "分层视差"
    mat[KEPT] = json.dumps(kept, ensure_ascii=False)
    return eye


def _run(ctx, v):
    objects = toon_ops._targets(ctx, v["objects"], toon_ops.SHAPES)
    only = {n.strip() for n in v["materials"].replace("，", ",").split(",") if n.strip()}
    if not v["remove"]:
        for obj in objects:
            if not obj.data.uv_layers:
                raise ValueError(f"{obj.name} 没有 UV，图贴不上去")
            if not any(toon_ops._materials(obj)):
                obj.data.materials.append(bpy.data.materials.new(f"{obj.name} 眼睛"))
    mats = [
        m for m in {m for o in objects for m in toon_ops._materials(o) if m} if not only or m.name in only
    ]
    if only - {m.name for m in mats}:
        raise ValueError(f"这些物体上没有材质 {'、'.join(sorted(only - {m.name for m in mats}))}")
    if v["remove"]:
        done = [m.name for m in mats if take_out(m)]
        return Result(True, f"{len(done)} 个材质恢复原样", {"materials": sorted(done)})
    if v["layers"].strip():
        layers, shape = parse(v["layers"]), _image(v["shape"].strip()) if v["shape"].strip() else None
    else:
        layers, shape = eye_layers.paint_eye(_screen(v["color"]))
    group = eye_layers.group(layers, shape)  # one for all of them
    for mat in mats:
        take_out(mat)
        put_in(mat, group, v)
    names = [layer.name for layer in layers]
    return Result(
        True,
        f"{len(mats)} 个材质里有 {len(layers)} 层：{'、'.join(names)}",
        {"materials": sorted(m.name for m in mats), "layers": names},
    )


def _screen(text):
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", text.strip()):
        raise ValueError(f"颜色要写成 #RRGGBB：{text}")
    text = text.strip()
    return [int(text[k : k + 2], 16) / 255 for k in (1, 3, 5)]


REGISTRY.add(
    Operation(
        id="lookdev.eye_parallax",
        label="分层视差眼睛",
        description="在一张平面上叠好几张图，每张有自己的深度，换个角度看就错开：瞳孔沉在里面，高光浮在外面。"
        "没给 layers 就按 color 画一只。每层的深度、大小和视线、晃动都能在材质的节点上打关键帧。"
        "宝石、玻璃球、招牌也能用",
        params=(
            Param("objects", "str", "物体名，逗号分隔；空着为选中的。要有 UV", default=""),
            Param("materials", "str", "只换这些材质，逗号分隔；空着为全部", default=""),
            Param(
                "layers",
                "str",
                "从底到面，分号隔开，如 底.png=0.2; 光.png=0.1 相加 晃; 高光.png=-0.05 大1.2。"
                "深度按图宽算，正的在里面，负的浮在外面；空着为自己画一只",
                default="",
            ),
            Param("shape", "str", "眼睛的开口：这张图透明的地方看不见里面的层；空着为不裁", default=""),
            Param("color", "str", "自己画时的瞳色，#RRGGBB", default="#3D7FD6"),
            Param("depth", "float", "全部深度的倍数；0 为平的", default=1.0, min=0.0, max=10.0),
            Param(
                "refraction", "float", "里面的层像隔着角膜一样折一下；1 为不折", default=1.0, min=1.0, max=3.0
            ),
            Param(
                "sway", "float", "水润的晃动，占图宽的比例；只动标了 晃 的层", default=0.0, min=0.0, max=1.0
            ),
            Param("speed", "float", "晃得多快，每帧走多少弧度", default=0.25, min=0.0, max=10.0),
            Param("shade", "float", "落在影子里时压暗多少", default=0.6, min=0.0, max=1.0),
            Param("remove", "bool", "去掉，材质恢复原样", default=False),
        ),
        run=_run,
    )
)
