"""Group roots out of sight: new groups, opened files and the 「显示组的空物体」 preference.

The rules are in ``utils/object_group.py`` (``conceal_empty`` / ``reveal_empty``); this module applies them to
Blender's data where groups are made, when a file opens and when the preference changes.
"""
from __future__ import annotations

import bpy

from ..logger import logger
from .object_group import conceal_empty, reveal_empty


def show_group_empties() -> bool:
    """The user's choice to see group roots; off when the preferences cannot be read (tests, background runs)."""
    try:
        from . import get_pref

        return bool(get_pref().bas_show_group_empties)
    except (AttributeError, KeyError):
        return False


def settle_group_empty(root: bpy.types.Object | None) -> None:
    """Draw a just-made group root the way the preference asks: out of sight by default."""
    if root is not None and not show_group_empties():
        conceal_empty(root)


def apply_group_empties(show: bool | None = None) -> int:
    """Conceal or reveal every group root in the file; returns how many changed."""
    show = show_group_empties() if show is None else show
    change = reveal_empty if show else conceal_empty
    changed = 0
    for obj in bpy.data.objects:
        if obj.type != "EMPTY" or obj.library is not None:
            continue
        try:
            changed += change(obj)
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Group empty %s left as it is: %s", obj.name, exc)
    return changed


@bpy.app.handlers.persistent
def _group_empties_load_post(*_args) -> None:
    # Older files and files from other machines still draw 1 m crosses on their groups.
    apply_group_empties()


def _apply_once() -> None:
    try:
        apply_group_empties()
    except (AttributeError, RuntimeError) as exc:
        logger.debug("Group empties not settled on enable: %s", exc)


def register() -> None:
    if _group_empties_load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_group_empties_load_post)
    # The file open while the add-on is enabled: bpy.data is restricted during registration.
    bpy.app.timers.register(_apply_once, first_interval=0.1)


def unregister() -> None:
    if _group_empties_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_group_empties_load_post)
    if bpy.app.timers.is_registered(_apply_once):
        bpy.app.timers.unregister(_apply_once)
