# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/agent/scene_context.py,
# src/studio/agent/tools/blender_scene/inspect_tools.py
"""Scene state header, paging of the object tree, modifier summaries, frame and unit checks.

Pure Python: no bpy. The bpy reads live in ops.py and hand plain values to these functions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

DEFAULT_MAX_PROMPT_CHARS = 800
# Selected names listed in the header; the rest fold into "+N more".
MAX_SELECTED_NAMES = 6
MAX_NAME_CHARS = 60
MAX_CHILDREN_LISTED = 200
UNIT_SYSTEMS = ("NONE", "METRIC", "IMPERIAL")
MAX_FRAME = 1_000_000

_HEADER = "# Blender session (captured when this run started)"
_FOOTER = (
    "These values can change during the run; verify with the scene tools before "
    "relying on them in a later round."
)

# Modifier summaries: 1-3 key RNA properties per type, as in the original.
MODIFIER_FIELDS: dict[str, tuple[str, ...]] = {
    "SUBSURF": ("levels", "render_levels"),
    "MULTIRES": ("levels", "render_levels"),
    "ARRAY": ("fit_type", "count"),
    "MIRROR": ("use_axis", "mirror_object"),
    "BOOLEAN": ("operation", "operand_type", "object"),
    "BEVEL": ("width", "segments"),
    "SOLIDIFY": ("thickness", "offset"),
    "SHRINKWRAP": ("target", "wrap_method"),
    "DISPLACE": ("strength", "texture"),
    "DECIMATE": ("decimate_type", "ratio"),
    "WELD": ("merge_threshold",),
    "SMOOTH": ("factor", "iterations"),
    "WIREFRAME": ("thickness",),
    "SCREW": ("angle", "steps"),
    "REMESH": ("mode", "voxel_size"),
    "TRIANGULATE": ("quad_method",),
    "EDGE_SPLIT": ("split_angle",),
    "WEIGHTED_NORMAL": ("mode",),
    "CAST": ("cast_type", "factor"),
    "SIMPLE_DEFORM": ("deform_method", "angle", "factor"),
}


@dataclass(frozen=True)
class SceneSnapshot:
    """Plain values only; safe to pass between threads."""

    blender_version: str
    platform: str
    file_path: str
    file_dirty: bool
    scene_name: str
    object_count: int
    collection_count: int
    frame_current: int
    frame_start: int
    frame_end: int
    fps: float
    render_engine: str
    unit_system: str
    mode: str
    active_object: str
    active_type: str
    selected_count: int
    selected: tuple[str, ...]


def clip_name(name: str) -> str:
    return name if len(name) <= MAX_NAME_CHARS else name[: MAX_NAME_CHARS - 1] + "…"


def fps_text(fps: float) -> str:
    return str(int(fps)) if float(fps).is_integer() else f"{fps:.3f}".rstrip("0")


def _file_line(snapshot: SceneSnapshot) -> str:
    if not snapshot.file_path:
        return "- File: not saved yet (unsaved new file)"
    state = " (unsaved changes)" if snapshot.file_dirty else ""
    return f"- File: {snapshot.file_path}{state}"


def _selection_line(snapshot: SceneSnapshot) -> str:
    if snapshot.active_object:
        active = (
            f'Active object: "{clip_name(snapshot.active_object)}" '
            f"({snapshot.active_type}) in {snapshot.mode} mode"
        )
    else:
        active = f"Active object: none ({snapshot.mode} mode)"
    if snapshot.selected_count <= 0:
        return f"- {active}; nothing selected"
    names = ", ".join(clip_name(name) for name in snapshot.selected[:MAX_SELECTED_NAMES])
    more = snapshot.selected_count - min(len(snapshot.selected), MAX_SELECTED_NAMES)
    if more > 0:
        names = f"{names}, +{more} more" if names else f"{snapshot.selected_count} objects"
    return f"- {active}; {snapshot.selected_count} selected: {names}"


def render_scene_prompt(snapshot: SceneSnapshot, *, max_chars: int = DEFAULT_MAX_PROMPT_CHARS) -> str:
    """The header text. Over budget, the selection list is dropped first, then the text is cut."""
    lines = [
        _HEADER,
        f"- Blender {snapshot.blender_version} on {snapshot.platform}",
        _file_line(snapshot),
        (
            f'- Scene "{clip_name(snapshot.scene_name)}": {snapshot.object_count} objects, '
            f"{snapshot.collection_count} collections; "
            f"frame {snapshot.frame_current} of {snapshot.frame_start}–{snapshot.frame_end} "
            f"at {fps_text(snapshot.fps)} fps; render engine {snapshot.render_engine}; "
            f"units {snapshot.unit_system}"
        ),
        _selection_line(snapshot),
        _FOOTER,
    ]
    text = "\n".join(lines)
    if len(text) <= max_chars:
        return text
    lines[4] = _selection_line(replace(snapshot, selected=()))
    text = "\n".join(lines)
    return text if len(text) <= max_chars else text[: max(0, max_chars - 1)].rstrip() + "…"


def page[T](items: Sequence[T], offset: int, limit: int) -> tuple[list[T], int]:
    """Window [offset, offset + limit) of items, and the next offset (len(items) when done)."""
    start = max(0, min(offset, len(items)))
    end = min(len(items), start + max(0, limit))
    return list(items[start:end]), end


def flatten_tree(root: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Depth-first rows for a collection tree. Each node: name, objects (names), children (nodes).

    Objects within a collection sort by name, children sort by name, as in the original."""
    rows: list[dict[str, Any]] = []

    def walk(node: Mapping[str, Any], depth: int) -> None:
        for name in sorted(node.get("objects", ())):
            rows.append({"collection": node["name"], "object": name, "depth": depth})
        for child in sorted(node.get("children", ()), key=lambda c: c["name"]):
            walk(child, depth + 1)

    walk(root, 0)
    return rows


def modifier_summary(mod_type: str, values: Mapping[str, Any]) -> str:
    """'key=value' pairs for the type's key fields; fields missing from values are skipped."""
    parts = []
    for field in MODIFIER_FIELDS.get(mod_type, ()):
        if field in values:
            parts.append(f"{field}={compact(values[field])}")
    return ", ".join(parts)


def compact(value: Any) -> str:
    if isinstance(value, dict):
        return str(value.get("name") or value.get("__type__", "?"))
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(compact(item) for item in value) + "]"
    return str(value)


def check_frame_range(start: int, end: int) -> str:
    """Empty string when valid, else the reason."""
    if not (-MAX_FRAME <= start <= MAX_FRAME and -MAX_FRAME <= end <= MAX_FRAME):
        return "frame out of range"
    if end < start:
        return "frame_end is before frame_start"
    return ""


def match_objects(rows: Sequence[tuple[str, str]], query: str, kind: str = "") -> list[str]:
    """Names whose text contains query (case-insensitive) and whose type equals kind when given.

    rows: (name, type) pairs. An empty query matches every name."""
    needle = query.casefold()
    return [name for name, obj_type in rows if needle in name.casefold() and (not kind or obj_type == kind)]
