# Ported from InfHeartOS src/utils/object_group.py, src/utils/object_lock.py
# SPDX-License-Identifier: GPL-3.0-only
"""Model groups: a marked parent whose parts the transform tool treats as one object.

A group is an object (normally an Empty) carrying ``mrelay_group`` with at
least one child. A click on any part selects the outermost group: its root and
every object under it, so Blender's own move, delete and duplicate carry it
whole. A double-click "enters" a group; inside it, clicks select its direct
units (a nested group, or one part). Pure Python over the object API so it can
be tested without Blender.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable
from typing import Any

# Blender objects and view layers, duck-typed so this runs (and is tested) without Blender.
Obj = Any
ViewLayer = Any

GROUP_PROP = "mrelay_group"

# The group a double-click entered, by name ("" = none): the transform tool works inside it.
_ENTERED = {"name": ""}


def _prop(obj: Obj, key: str):
    getter = getattr(obj, "get", None)
    return getter(key) if callable(getter) else None


def is_group(obj: Obj | None) -> bool:
    """Whether ``obj`` is a group's root: marked, and holding at least one part."""
    if obj is None or not getattr(obj, "children", ()):
        return False
    return _prop(obj, GROUP_PROP) == 1


def group_chain(obj: Obj) -> list[Obj]:
    """The groups ``obj`` belongs to, outermost first; ``obj`` itself ends the list when it is a group."""
    chain = []
    node = obj
    while node is not None:
        if is_group(node):
            chain.append(node)
        node = node.parent
    chain.reverse()
    return chain


def selection_unit(obj: Obj, entered: Obj | None = None) -> Obj:
    """What a click on ``obj`` selects: its outermost group, or inside the entered group the next level down."""
    chain = [group for group in group_chain(obj) if group is not obj or is_group(obj)]
    if entered is not None and entered in chain:
        index = chain.index(entered)
        return chain[index + 1] if index + 1 < len(chain) else (obj if obj is not entered else entered)
    return chain[0] if chain else obj


def unit_members(unit: Obj) -> tuple[Obj, ...]:
    """The objects a unit selects: a group's root and everything under it, or the object alone."""
    return (unit, *unit.children_recursive) if is_group(unit) else (unit,)


def _selectable(obj: Obj) -> bool:
    try:
        return not getattr(obj, "hide_select", False) and obj.visible_get()
    except (AttributeError, ReferenceError, RuntimeError):
        return False


def select_unit(unit: Obj, value: bool = True) -> None:
    """Select (or deselect) a unit's objects that can be selected."""
    for member in unit_members(unit):
        if _selectable(member):
            member.select_set(value)


def expand_selection(objects: Iterable[Obj], entered: Obj | None = None) -> int:
    """Grow the selection so every selected part brings its whole unit; returns how many objects were added."""
    added = 0
    seen = set()
    for obj in tuple(objects):
        unit = selection_unit(obj, entered)
        key = id(unit)
        if (unit is obj and not is_group(unit)) or key in seen:
            continue
        seen.add(key)
        for member in unit_members(unit):
            if _selectable(member) and not member.select_get():
                member.select_set(True)
                added += 1
    return added


def selection_units(objects: Iterable[Obj]) -> list[Obj]:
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


def group_parts(root: Obj, kinds: frozenset[str] | set[str] | None = None) -> list[Obj]:
    """The objects under a group, optionally only those of the given types."""
    return [obj for obj in root.children_recursive if kinds is None or obj.type in kinds]


def entered_group(objects) -> Obj | None:
    """The group a double-click entered, looked up in ``objects`` (a view layer's objects); None once gone."""
    name = _ENTERED["name"]
    if not name:
        return None
    obj = objects.get(name)
    if obj is None or not is_group(obj):
        _ENTERED["name"] = ""
        return None
    return obj


def enter_group(group: Obj | None) -> None:
    _ENTERED["name"] = group.name if group is not None else ""


def leave_group() -> None:
    _ENTERED["name"] = ""


def inside(obj: Obj, group: Obj) -> bool:
    """Whether ``obj`` lies under ``group``."""
    node = obj.parent
    while node is not None:
        if node is group:
            return True
        node = node.parent
    return False


def containing_unit(units: Iterable[Obj], obj: Obj | None) -> Obj | None:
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


# Objects MRelay locks for itself (a sheet's frame) carry this role and stay out of the list.
_ROLE_PROP = "mrelay_role"
_DECORATION = "decoration"


def asset_root(obj: Obj) -> Obj:
    """The asset ``obj`` belongs to: its top-most parent (the arrangement's asset unit)."""
    while obj.parent is not None:
        obj = obj.parent
    return obj


def asset_members(root: Obj) -> tuple[Obj, ...]:
    """The asset's objects a lock covers: the root and every descendant, without Studio decorations."""
    return tuple(member for member in (root, *root.children_recursive) if not is_decoration(member))


def is_decoration(obj: Obj) -> bool:
    getter = getattr(obj, "get", None)
    return callable(getter) and getter(_ROLE_PROP) == _DECORATION


def is_locked(obj: Obj) -> bool:
    """Whether the user locked ``obj`` (a collection's selection switch is the collection's own setting)."""
    return bool(getattr(obj, "hide_select", False)) and not is_decoration(obj)


def locked_top(obj: Obj) -> Obj:
    """The top of ``obj``'s locked branch: the row the list shows and the name an unlock uses."""
    while obj.parent is not None and is_locked(obj.parent):
        obj = obj.parent
    return obj


def locked_roots(objects: Iterable[Obj], view_layer: ViewLayer | None = None) -> tuple[Obj, ...]:
    """Locked objects to list, by name: one row per locked tree, visible ones only."""
    rows = []
    for obj in objects:
        if not is_locked(obj) or (obj.parent is not None and is_locked(obj.parent)):
            continue
        try:
            visible = obj.visible_get(view_layer=view_layer) if view_layer is not None else obj.visible_get()
        except RuntimeError:
            visible = False
        if visible:
            rows.append(obj)
    return tuple(sorted(rows, key=lambda obj: obj.name.casefold()))


def lock_roots(objects: Iterable[Obj]) -> tuple[Obj, ...]:
    """The assets ``objects`` belong to, each once and in order, without Studio decorations."""
    roots: dict[int, Obj] = {}
    for obj in objects:
        if obj is None or is_decoration(obj):
            continue
        root = asset_root(obj)
        roots.setdefault(root.as_pointer(), root)
    return tuple(roots.values())


def set_locked(objects: Iterable[Obj], locked: bool, view_layer: ViewLayer | None = None) -> tuple[Obj, ...]:
    """Lock or unlock the assets of ``objects``; returns the roots whose lock changed.

    Locking deselects the asset and clears it as the active object, so nothing
    keeps acting on what can no longer be selected.
    """
    changed = []
    members_changed: set[int] = set()
    for root in lock_roots(objects):
        members = asset_members(root)
        if all(bool(member.hide_select) == locked for member in members):
            continue
        for member in members:
            member.hide_select = locked
            members_changed.add(member.as_pointer())
            if locked and view_layer is not None:
                with contextlib.suppress(RuntimeError):  # Not in this view layer.
                    member.select_set(False, view_layer=view_layer)
        changed.append(root)
    if locked and view_layer is not None:
        active = view_layer.objects.active
        if active is not None and active.as_pointer() in members_changed:
            view_layer.objects.active = None
    return tuple(changed)


def lock_targets(selected: Iterable[Obj], under: Obj | None) -> tuple[Obj, ...]:
    """What a right-click locks: the unselected object under the pointer, else the selection."""
    if under is not None and not is_locked(under) and not under.select_get():
        return lock_roots((under,))
    return tuple(root for root in lock_roots(selected) if not is_locked(root))
