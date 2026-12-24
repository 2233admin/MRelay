# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/agent/tools/blender_scene/node_tools.py
# (get_node_graph and edit_node_graph)
"""nodes.read and nodes.edit: structured reads and bounded edits of material, geometry-nodes
and compositor trees.

No Python runs here: an edit is a list of named operations (add, remove, set inputs, link,
unlink). bpy lives here; the rules are in logic.py."""

from __future__ import annotations

import json
from typing import Any

import bpy

from ...core.ops import REGISTRY, Operation, Param, Result
from ..observe import ops as observe
from . import logic

_KIND = Param("kind", "enum", "节点树类型", required=True, choices=logic.TREE_KINDS)
_NAME = Param("name", "str", "材质或几何节点组名（合成器留空）", default="")


def _tree(ctx, kind: str, name: str, *, create: bool = False):
    logic.check_tree(kind, name)
    scene = observe.agent_scene(ctx.scene)
    if kind == "compositor":
        tree = scene.compositing_node_group
        if tree is None and create:
            tree = bpy.data.node_groups.new("Compositing", "CompositorNodeTree")
            scene.compositing_node_group = tree
        if tree is None:
            raise ValueError("场景没有合成节点组")
        return tree
    if kind == "material":
        mat = bpy.data.materials.get(name)
        if mat is None:
            raise ValueError(f"没有材质：{name}")
        if mat.node_tree is None:
            raise ValueError(f"材质没有节点树：{name}")
        return mat.node_tree
    group = bpy.data.node_groups.get(name)
    if group is None or group.bl_idname != "GeometryNodeTree":
        raise ValueError(f"没有几何节点组：{name}")
    return group


def _socket_value(socket) -> Any:
    value = getattr(socket, "default_value", None)
    if value is None:
        return None
    if hasattr(value, "__len__") and not isinstance(value, str):
        return [round(float(v), 6) for v in value]
    if isinstance(value, float):
        return round(value, 6)
    return value if isinstance(value, (int, bool, str)) else None


def _socket_entry(index: int, socket, *, with_value: bool) -> dict[str, Any]:
    entry = {"index": index, "name": socket.name, "identifier": socket.identifier, "type": socket.type}
    if with_value:
        entry["value"] = _socket_value(socket)
    return entry


def _node_entry(node) -> dict[str, Any]:
    return {
        "name": node.name,
        "label": node.label,
        "type": node.bl_idname,
        "location": [round(float(v), 3) for v in node.location],
        "inputs": [_socket_entry(i, s, with_value=not s.is_linked) for i, s in enumerate(node.inputs)],
        "outputs": [_socket_entry(i, s, with_value=False) for i, s in enumerate(node.outputs)],
    }


def _read_op(ctx, v: dict[str, Any]) -> Result:
    tree = _tree(ctx, v["kind"], v["name"])
    nodes, cut = logic.bounded(list(tree.nodes))
    rows = [_node_entry(n) for n in nodes]
    links = [
        {
            "from_node": link.from_node.name,
            "from_socket": link.from_socket.identifier,
            "to_node": link.to_node.name,
            "to_socket": link.to_socket.identifier,
        }
        for link in tree.links
    ]
    data = {"kind": v["kind"], "name": v["name"], "nodes": rows, "links": links, "truncated": cut}
    return Result(True, f"{len(rows)} 个节点，{len(links)} 条连线", data)


def _find_node(tree, name: str):
    node = tree.nodes.get(name)
    if node is None:
        raise ValueError(f"没有节点：{name}")
    return node


def _find_socket(sockets, key: str | int, where: str):
    if isinstance(key, int):
        if key >= len(sockets):
            raise ValueError(f"{where}: 没有第 {key} 个插槽")
        return sockets[key]
    for socket in sockets:
        if socket.name == key or socket.identifier == key:
            return socket
    raise ValueError(f"{where}: 没有插槽 {key}")


def _apply_one(tree, op: dict[str, Any], where: str) -> str:
    kind = op["op"]
    if kind == "add_node":
        try:
            node = tree.nodes.new(op["type"])
        except RuntimeError as error:
            raise ValueError(f"{where}: 不支持的节点类型 {op['type']}") from error
        if op["name"]:
            node.name = op["name"]
        if op["label"]:
            node.label = op["label"]
        if op["location"] is not None:
            node.location = op["location"]
        return f"已添加 {node.name}"
    if kind == "remove_node":
        tree.nodes.remove(_find_node(tree, op["node"]))
        return f"已删除 {op['node']}"
    if kind == "set_inputs":
        node = _find_node(tree, op["node"])
        for key, raw in op["inputs"].items():
            socket = _find_socket(list(node.inputs), key, where)
            if socket.is_linked:
                raise ValueError(f"{where}: 插槽 {key} 已连线，不能直接设值")
            socket.default_value = logic.coerce_socket_value(socket.type, raw, f"{where}.inputs.{key}")
        return f"已设置 {op['node']} 的 {len(op['inputs'])} 个插槽"
    if kind == "link":
        src = _find_socket(list(_find_node(tree, op["from_node"]).outputs), op["from_socket"], where)
        dst = _find_socket(list(_find_node(tree, op["to_node"]).inputs), op["to_socket"], where)
        tree.links.new(src, dst)
        return f"已连线 {op['from_node']} -> {op['to_node']}"
    removed = 0
    for link in list(tree.links):
        if op["to_node"] and link.to_node.name != op["to_node"]:
            continue
        if op["from_node"] and link.from_node.name != op["from_node"]:
            continue
        if (
            op["to_socket"] is not None
            and link.to_socket.identifier
            != _find_socket(list(link.to_node.inputs), op["to_socket"], where).identifier
        ):
            continue
        if (
            op["from_socket"] is not None
            and link.from_socket.identifier
            != _find_socket(list(link.from_node.outputs), op["from_socket"], where).identifier
        ):
            continue
        tree.links.remove(link)
        removed += 1
    return f"已断开 {removed} 条连线"


def _edit_op(ctx, v: dict[str, Any]) -> Result:
    try:
        raw = json.loads(v["operations"])
    except json.JSONDecodeError as error:
        raise ValueError(f"operations 不是有效 JSON：{error}") from error
    operations = logic.normalize_operations(raw)
    tree = _tree(ctx, v["kind"], v["name"], create=True)
    notes = []
    for i, op in enumerate(operations):
        try:
            notes.append(_apply_one(tree, op, f"operations[{i}]"))
        except ValueError as error:
            raise ValueError(f"第 {i} 项失败，前 {i} 项已生效（可撤销）：{error}") from error
    return Result(True, f"已完成 {len(notes)} 项节点编辑", {"applied": notes, "nodes": len(tree.nodes)})


REGISTRY.add(
    Operation(
        id="nodes.read",
        label="读取节点图",
        description="材质、几何节点组或合成器的节点、插槽、默认值与连线（有上限，不运行代码）",
        params=(_KIND, _NAME),
        run=_read_op,
        undo=False,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="nodes.edit",
        label="编辑节点图",
        description=(
            "按顺序执行节点编辑（最多 64 项）：add_node、remove_node、set_inputs、link、unlink；"
            "整批作为一次可撤销操作"
        ),
        params=(_KIND, _NAME, Param("operations", "str", "JSON 数组形式的编辑序列", required=True)),
        run=_edit_op,
        effect="undoable",
    )
)
