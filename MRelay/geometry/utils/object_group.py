# SPDX-License-Identifier: GPL-3.0-only
# Tripo InfHeartOS src/utils/object_group.py
# MRelay 2026-12-14: ported selection, controls, display and module names for the native workspace.
"""Model groups: a marked parent whose parts the transform tool treats as one object.

A group is an object (normally an Empty) carrying ``mrelay_group`` (or a resource
group's ``mrelay_asset_group``, or a Forma assembly's ``mrelay_assembly_id``) with at
least one child. A click on any part selects the outermost group: its root and
every object under it, so Blender's own move, delete and duplicate carry it
whole. A double-click "enters" a group; inside it, clicks select its direct
units (a nested group, or one part). Pure Python over the object API so it can
be tested without Blender.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import bpy

GROUP_PROP = "mrelay_group"
# Resource groups (``ops/asset_drop.py``) and Forma assemblies are groups too.
ASSET_GROUP_PROP = "mrelay_asset_group"
FORMA_PROP = "mrelay_assembly_id"

# The group a double-click entered, by name ("" = none): the transform tool works inside it.
_ENTERED = {"name": ""}


def _prop(obj: bpy.types.Object, key: str):
    getter = getattr(obj, "get", None)
    return getter(key) if callable(getter) else None


def is_group(obj: bpy.types.Object | None) -> bool:
    """Whether ``obj`` is a group's root: marked, and holding at least one part."""
    if obj is None or not getattr(obj, "children", ()):
        return False
    return _prop(obj, GROUP_PROP) == 1 or _prop(obj, ASSET_GROUP_PROP) == 1 or bool(_prop(obj, FORMA_PROP))


def group_chain(obj: bpy.types.Object) -> list[bpy.types.Object]:
    """The groups ``obj`` belongs to, outermost first; ``obj`` itself ends the list when it is a group."""
    chain = []
    node = obj
    while node is not None:
        if is_group(node):
            chain.append(node)
        node = node.parent
    chain.reverse()
    return chain


def selection_unit(obj: bpy.types.Object, entered: bpy.types.Object | None = None) -> bpy.types.Object:
    """What a click on ``obj`` selects: its outermost group, or inside the entered group the next level down."""
    chain = [group for group in group_chain(obj) if group is not obj or is_group(obj)]
    if entered is not None and entered in chain:
        index = chain.index(entered)
        return chain[index + 1] if index + 1 < len(chain) else (obj if obj is not entered else entered)
    return chain[0] if chain else obj


def unit_members(unit: bpy.types.Object) -> tuple[bpy.types.Object, ...]:
    """The objects a unit selects: a group's root and everything under it, or the object alone."""
    return (unit, *unit.children_recursive) if is_group(unit) else (unit,)


def _selectable(obj: bpy.types.Object) -> bool:
    try:
        return not getattr(obj, "hide_select", False) and obj.visible_get()
    except (AttributeError, ReferenceError, RuntimeError):
        return False


def select_unit(unit: bpy.types.Object, value: bool = True) -> None:
    """Select (or deselect) a unit's objects that can be selected."""
    for member in unit_members(unit):
        if _selectable(member):
            member.select_set(value)


def expand_selection(objects: Iterable[bpy.types.Object], entered: bpy.types.Object | None = None) -> int:
    """Grow the selection so every selected part brings its whole unit; returns how many objects were added."""
    added = 0
    seen = set()
    for obj in tuple(objects):
        unit = selection_unit(obj, entered)
        key = id(unit)
        if unit is obj and not is_group(unit) or key in seen:
            continue
        seen.add(key)
        for member in unit_members(unit):
            if _selectable(member) and not member.select_get():
                member.select_set(True)
                added += 1
    return added


def selection_units(objects: Iterable[bpy.types.Object]) -> list[bpy.types.Object]:
    """The selection as the objects to move, align or measure as wholes.

    A selected group stands for all of its parts; parts of a group whose root is not
    selected (the user entered it) stay on their own.
    """
    objects = tuple(objects)
    chosen = set(map(id, objects))
    units, seen = [], set()
    for obj in objects:
        unit = obj
        node = obj.parent
        while node is not None:
            if id(node) in chosen and is_group(node):
                unit = node
            node = node.parent
        if id(unit) not in seen:
            seen.add(id(unit))
            units.append(unit)
    return units


def group_parts(root: bpy.types.Object, kinds: frozenset[str] | set[str] | None = None) -> list[bpy.types.Object]:
    """The objects under a group, optionally only those of the given types."""
    return [obj for obj in root.children_recursive if kinds is None or obj.type in kinds]


def entered_group(objects) -> bpy.types.Object | None:
    """The group a double-click entered, looked up in ``objects`` (a view layer's objects); None once gone."""
    name = _ENTERED["name"]
    if not name:
        return None
    obj = objects.get(name)
    if obj is None or not is_group(obj):
        _ENTERED["name"] = ""
        return None
    return obj


def enter_group(group: bpy.types.Object | None) -> None:
    _ENTERED["name"] = group.name if group is not None else ""


def leave_group() -> None:
    _ENTERED["name"] = ""


def inside(obj: bpy.types.Object, group: bpy.types.Object) -> bool:
    """Whether ``obj`` lies under ``group``."""
    node = obj.parent
    while node is not None:
        if node is group:
            return True
        node = node.parent
    return False


def containing_unit(units: Iterable[bpy.types.Object], obj: bpy.types.Object | None) -> bpy.types.Object | None:
    """The unit ``obj`` is, or lies under; None when it is in none of them."""
    if obj is None:
        return None
    units = tuple(units)
    node = obj
    while node is not None:
        if node in units:
            return node
        node = node.parent
    return None


# Group roots are invisible in the viewport unless the user asks to see them: a 1 m cross on every
# Forma assembly or build hides the model it holds. The root keeps its selection (a hidden object
# cannot be selected); only its drawn size shrinks to Blender's smallest, and the size it had is
# remembered so the preference can bring it back.
SIZE_PROP = "mrelay_group_display_size"
HIDDEN_SIZE = 0.0001


def _concealable(obj: bpy.types.Object) -> bool:
    # An image Empty is a board, not a cross: its size is the picture's size.
    return getattr(obj, "type", "") == "EMPTY" and getattr(obj, "empty_display_type", "") != "IMAGE" and is_group(obj)


def display_size(obj: bpy.types.Object) -> float:
    """The size an Empty is drawn at when it is shown: its remembered size while it is concealed."""
    remembered = _prop(obj, SIZE_PROP)
    return float(remembered) if remembered is not None else float(getattr(obj, "empty_display_size", 1.0))


def conceal_empty(obj: bpy.types.Object) -> bool:
    """Shrink a group root's cross out of sight and remember its size; False when there is nothing to do."""
    if not _concealable(obj) or obj.empty_display_size <= HIDDEN_SIZE * 1.5:
        return False
    obj[SIZE_PROP] = float(obj.empty_display_size)
    obj.empty_display_size = HIDDEN_SIZE
    return True


def reveal_empty(obj: bpy.types.Object) -> bool:
    """Give a concealed group root back the size it had; False when it was not concealed."""
    remembered = _prop(obj, SIZE_PROP)
    if remembered is None or getattr(obj, "type", "") != "EMPTY":
        return False
    obj.empty_display_size = float(remembered)
    del obj[SIZE_PROP]
    return True
