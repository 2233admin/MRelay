# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/agent/tools/blender_scene/node_tools.py
# (normalize_operations and the value shapes)
"""Node-graph edit rules: operation validation, bounded sizes and value shapes. Pure Python, no bpy."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

TREE_KINDS = ("material", "geometry", "compositor")
OPS = frozenset({"add_node", "remove_node", "set_inputs", "link", "unlink"})
OP_FIELDS: dict[str, frozenset[str]] = {
    "add_node": frozenset({"type", "name", "label", "location"}),
    "remove_node": frozenset({"node"}),
    "set_inputs": frozenset({"node", "inputs"}),
    "link": frozenset({"from_node", "from_socket", "to_node", "to_socket"}),
    "unlink": frozenset({"from_node", "from_socket", "to_node", "to_socket"}),
}
MAX_OPERATIONS = 64
MAX_NAME_CHARS = 63  # Blender ID and node name limit
MAX_NODES = 500
MAX_STRING_CHARS = 1024
MAX_OFFSET = 10_000
_NODE_TYPE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
# Socket types that take a number, and those that take a vector of the given length.
SCALAR_SOCKETS = frozenset({"VALUE", "INT", "BOOLEAN"})
ARRAY_SOCKETS = {"VECTOR": 3, "RGBA": 4, "ROTATION": 3}


def _text(raw: Mapping[str, Any], field: str, where: str, *, required: bool = False) -> str:
    value = raw.get(field)
    if value is None:
        if required:
            raise ValueError(f"{where}.{field} is required")
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{where}.{field} must be a string")
    if len(value) > MAX_STRING_CHARS:
        raise ValueError(f"{where}.{field} is longer than {MAX_STRING_CHARS} characters")
    if required and not value.strip():
        raise ValueError(f"{where}.{field} is required")
    return value


def _name(raw: Mapping[str, Any], field: str, where: str, *, required: bool = False) -> str:
    value = _text(raw, field, where, required=required)
    if len(value) > MAX_NAME_CHARS:
        raise ValueError(f"{where}.{field} is longer than {MAX_NAME_CHARS} characters")
    return value


def _socket(raw: Mapping[str, Any], field: str, where: str) -> str | int:
    value = raw.get(field)
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"{where}.{field} must be a socket name or index")
    if isinstance(value, int):
        if not 0 <= value <= 255:
            raise ValueError(f"{where}.{field} index must be 0 to 255")
        return value
    return _name({field: value}, field, where, required=True)


def _location(raw: Mapping[str, Any], where: str) -> tuple[float, float] | None:
    value = raw.get("location")
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{where}.location must be [x, y]")
    out = tuple(_number(v, f"{where}.location") for v in value)
    if any(abs(v) > MAX_OFFSET for v in out):
        raise ValueError(f"{where}.location is out of range")
    return out  # type: ignore[return-value]


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{where} must be a finite number")
    return float(value)


def coerce_socket_value(socket_type: str, raw: Any, where: str) -> float | list[float]:
    """A JSON value shaped for the socket: a number, or a short list for vectors and colours."""
    if socket_type in SCALAR_SOCKETS:
        return _number(raw, where)
    length = ARRAY_SOCKETS.get(socket_type)
    if length is None:
        raise ValueError(f"{where}: {socket_type} sockets can only be linked, not set")
    if not isinstance(raw, list) or len(raw) != length:
        raise ValueError(f"{where} must be a list of {length} numbers")
    return [_number(v, where) for v in raw]


def normalize_operations(raw_operations: Any) -> list[dict[str, Any]]:
    """Validate the public JSON; return a bounded edit sequence. Raises ValueError naming the field."""
    if not isinstance(raw_operations, list) or not 1 <= len(raw_operations) <= MAX_OPERATIONS:
        raise ValueError(f"operations must contain 1 to {MAX_OPERATIONS} items")
    out: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_operations):
        where = f"operations[{index}]"
        if not isinstance(raw, dict):
            raise ValueError(f"{where} must be an object")
        op = raw.get("op")
        if op not in OPS:
            raise ValueError(f"{where}.op must be one of: {', '.join(sorted(OPS))}")
        unknown = sorted(str(k) for k in raw if k != "op" and k not in OP_FIELDS[op])
        if unknown:
            raise ValueError(f"{where} has unsupported field(s) for {op}: {', '.join(unknown)}")
        out.append(_one(op, raw, where))
    return out


def _one(op: str, raw: Mapping[str, Any], where: str) -> dict[str, Any]:
    if op == "add_node":
        node_type = _text(raw, "type", where, required=True)
        if not _NODE_TYPE.fullmatch(node_type):
            raise ValueError(f"{where}.type must be a node bl_idname such as ShaderNodeBsdfPrincipled")
        return {
            "op": op,
            "type": node_type,
            "name": _name(raw, "name", where),
            "label": _name(raw, "label", where),
            "location": _location(raw, where),
        }
    if op == "remove_node":
        return {"op": op, "node": _name(raw, "node", where, required=True)}
    if op == "set_inputs":
        inputs = raw.get("inputs")
        if not isinstance(inputs, dict) or not inputs:
            raise ValueError(f"{where}.inputs must be a non-empty object")
        if len(inputs) > MAX_OPERATIONS:
            raise ValueError(f"{where}.inputs lists more than {MAX_OPERATIONS} sockets")
        return {"op": op, "node": _name(raw, "node", where, required=True), "inputs": dict(inputs)}
    if op == "link":
        return {
            "op": op,
            "from_node": _name(raw, "from_node", where, required=True),
            "from_socket": _socket(raw, "from_socket", where),
            "to_node": _name(raw, "to_node", where, required=True),
            "to_socket": _socket(raw, "to_socket", where),
        }
    # unlink: name the input side, the output side, or both
    has_input = raw.get("to_node") is not None and raw.get("to_socket") is not None
    has_output = raw.get("from_node") is not None and raw.get("from_socket") is not None
    if not has_input and not has_output:
        raise ValueError(f"{where} unlink needs to_node + to_socket or from_node + from_socket")
    return {
        "op": op,
        "from_node": _name(raw, "from_node", where),
        "from_socket": _socket(raw, "from_socket", where) if has_output else None,
        "to_node": _name(raw, "to_node", where),
        "to_socket": _socket(raw, "to_socket", where) if has_input else None,
    }


def check_tree(kind: str, name: str) -> None:
    if kind not in TREE_KINDS:
        raise ValueError(f"kind must be one of: {', '.join(TREE_KINDS)}")
    if kind != "compositor" and not name.strip():
        raise ValueError("name is required for material and geometry trees")
    if len(name) > MAX_NAME_CHARS:
        raise ValueError(f"name is longer than {MAX_NAME_CHARS} characters")


def bounded(items: list[Any]) -> tuple[list[Any], bool]:
    """The first MAX_NODES items and whether any were cut."""
    return items[:MAX_NODES], len(items) > MAX_NODES
