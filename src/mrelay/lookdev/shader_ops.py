# SPDX-License-Identifier: GPL-3.0-only
"""Shader code from the user as a node group, and on a model right away."""

from __future__ import annotations

from pathlib import Path

import bpy

from ..core.ops import REGISTRY, Operation, Param, Result
from . import shader_lang, shader_nodes, toon_nodes, toon_ops

# What an input of this name is given by itself, so a pasted function works at once.
_KNOWN = {
    "normal": {"normal", "n", "worldnormal", "nrm"},
    "view": {"view", "v", "viewdir", "viewdirection", "eye"},
    "position": {"position", "p", "pos", "worldpos", "worldposition"},
    "uv": {"uv", "texcoord", "uv0", "st"},
    "light": {"light", "l", "lightdir", "lightdirection", "sundir"},
}
_COLOR = ("color", "colour", "albedo", "base", "tint", "diffuse", "result")

_ENDINGS = {e: "hlsl" for e in (".hlsl", ".hlsli", ".fx", ".fxh", ".cginc", ".shader", ".usf", ".ush")}
_ENDINGS |= {e: "glsl" for e in (".glsl", ".vert", ".frag", ".vs", ".fs")}


def _plain(name):
    return name.lower().replace("_", "")


def _is_color(param):
    return param.size == 4 or (param.size == 3 and any(w in _plain(param.name) for w in _COLOR))


def build_group(name, code, entry="", language=""):
    """A node group that does what the code does. Nothing is left behind if the code has a mistake."""
    program = shader_lang.parse(code, language)
    fn = program.entry(entry)
    takes, gives = shader_nodes.interface(program, fn)
    group = bpy.data.node_groups.new(name, "ShaderNodeTree")
    try:
        t = toon_nodes._Tree(group)
        socket = group.interface.new_socket
        for p in takes:
            kind = {0: "Closure", 1: "Float"}.get(p.size) or ("Color" if _is_color(p) else "Vector")
            socket(p.name, in_out="INPUT", socket_type=f"NodeSocket{kind}")
            if p.size == 4:
                socket(f"{p.name} Alpha", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 1.0
        for p in gives:
            kind = "Float" if p.size == 1 else "Color" if _is_color(p) else "Vector"
            socket(p.name, in_out="OUTPUT", socket_type=f"NodeSocket{kind}")
            if p.size == 4:
                socket(f"{p.name} Alpha", in_out="OUTPUT", socket_type="NodeSocketFloat")
        begin = t.node("NodeGroupInput").outputs
        given = {}
        for p in takes:
            given[p.name] = shader_nodes.ramp(begin[p.name]) if not p.size else begin[p.name]
            if p.size == 4:
                given[p.name] = shader_nodes.Value(4, whole=begin[p.name], last=begin[f"{p.name} Alpha"])
        out = shader_nodes.draw(t, program, entry, **given)
        end = t.node("NodeGroupOutput")
        for p in gives:
            color, alpha = out[p.name] if p.size == 4 else (out[p.name], None)
            target = end.inputs[p.name]
            t.put(target, (*color, 1.0) if target.type == "RGBA" and isinstance(color, tuple) else color)
            if alpha is not None:
                t.put(end.inputs[f"{p.name} Alpha"], alpha)
        shader_nodes.tidy(group)
        defaults = shader_nodes.constants(program, fn, takes)
        defaults |= {
            f"{p.name} Alpha": defaults[p.name][3] for p in takes if p.size == 4 and p.name in defaults
        }
        for item in group.interface.items_tree:
            if item.in_out == "INPUT" and item.name in defaults:
                value = defaults[item.name]
                item.default_value = (*value, 1.0)[:4] if item.socket_type == "NodeSocketColor" else value
    except Exception:
        bpy.data.node_groups.remove(group)
        raise
    return group, takes, gives


def _material(group, takes, gives, source):
    """A material that shows the first output, with the inputs it can name filled in."""
    mat = bpy.data.materials.new(group.name)
    tree = mat.node_tree
    tree.nodes.clear()
    t = toon_nodes._Tree(tree)
    core = tree.nodes.new("ShaderNodeGroup")
    core.node_tree = group
    place = t.node("ShaderNodeNewGeometry").outputs
    sun = bpy.data.node_groups.get(toon_nodes.LIGHT)
    ready = {
        "normal": place["Normal"],
        "view": place["Incoming"],
        "position": place["Position"],
        "uv": t.node("ShaderNodeTexCoord").outputs["UV"],
        "light": t.node("ShaderNodeGroup", node_tree=sun).outputs["Direction"] if sun else None,
    }
    pictures = (
        [n.image for n in source.node_tree.nodes if n.type == "TEX_IMAGE" and n.image] if source else []
    )
    empty = []
    for p in takes:
        found = next((ready[k] for k, names in _KNOWN.items() if _plain(p.name) in names), None)
        if not p.size and pictures:
            toon_nodes.feed_ramp(tree, core.inputs[p.name], pictures[0], extension="REPEAT")
        elif found is not None and p.size in (2, 3):
            t.put(core.inputs[p.name], found)
        elif p.default is None:
            empty.append(p.name)
    shown = t.node("ShaderNodeEmission", {"Color": core.outputs[gives[0].name]}).outputs[0]
    t.node("ShaderNodeOutputMaterial", {0: shown})
    shader_nodes.tidy(tree)
    return mat, empty


def _shader(ctx, v):
    code = v["code"]
    name, language = "着色器", "" if v["language"] == "auto" else v["language"]
    if v["file"].strip():
        path = Path(bpy.path.abspath(v["file"])).expanduser()
        if not path.is_file():
            raise ValueError(f"找不到文件 {path}")
        try:
            code = path.read_text("utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError(f"{path.name} 不是 UTF-8 文本；编译过的着色器读不了，需要源代码") from None
        name = path.stem
        language = language or _ENDINGS.get(path.suffix.lower(), "")
    if not code.strip():
        raise ValueError("请写着色器代码，或选一个代码文件")
    objects = toon_ops._targets(ctx, v["objects"], toon_ops.SHAPES) if v["objects"].strip() else []
    toon_ops.check_slots(objects)
    group, takes, gives = build_group(name, code, v["function"].strip(), language)
    empty = []
    if objects:
        if any(_plain(p.name) in _KNOWN["light"] and p.size in (2, 3) for p in takes):
            toon_ops._ensure_light(ctx)
        source = next((m for m in toon_ops._materials(objects[0]) if m), None)
        mat, empty = _material(group, takes, gives, source)
        for obj in objects:
            if not obj.data.materials:
                obj.data.materials.append(None)
            for index in range(len(obj.material_slots)):
                toon_ops._show(obj, index, mat)
    message = f"已生成节点组“{group.name}”，{len(group.nodes)} 个节点"
    message += f"，已用到 {len(objects)} 个物体" if objects else "；在着色器编辑器的 添加 > 组 里使用"
    if empty:
        message += f"；这些输入还空着，请自己接：{'、'.join(empty)}"
    return Result(
        True,
        message,
        {
            "group": group.name,
            "nodes": len(group.nodes),
            "inputs": [p.name for p in takes],
            "outputs": [p.name for p in gives],
            "unconnected": empty,
        },
    )


REGISTRY.add(
    Operation(
        id="lookdev.shader_nodes",
        label="着色器代码转节点",
        description="把 GLSL 或 HLSL 代码变成 Blender 节点组：参数是输入，返回值和 out 参数是输出。"
        "支持函数（可以同名）、if、固定次数的 for、mat2 到 mat4、贴图采样；不支持数组、struct、条件编译。"
        "写了 objects 就直接做成材质，normal、view、uv、light 这些名字的参数自动接好",
        params=(
            Param("file", "path", "代码文件；写了它就不看 code", default=""),
            Param("code", "str", "着色器代码", default=""),
            Param("function", "str", "用哪个函数；留空用 main，没有 main 用最后一个", default=""),
            Param(
                "language",
                "enum",
                "代码是哪种语言；auto 看文件后缀和用词。两者对 ?:、&&、|| 里没选中那一边的处理不同",
                default="auto",
                choices=("auto", "glsl", "hlsl"),
            ),
            Param("objects", "str", "做成材质给这些物体，逗号分隔；留空只生成节点组", default=""),
        ),
        run=_shader,
        ask=True,
    )
)
