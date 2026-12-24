# SPDX-License-Identifier: GPL-3.0-only
# Tripo InfHeartOS src/utils/group_display.py
# MRelay 2026-12-14: ported selection, controls, display and module names for the native workspace.
"""Group roots out of sight: new groups, opened files and the 「显示组的空物体」 preference.

The rules are in ``utils/object_group.py`` (``conceal_empty`` / ``reveal_empty``); this module applies them to
Blender's data where groups are made, when a file opens and when the preference changes.
"""
from __future__ import annotations

import bpy

from ..support import logger
from .object_group import conceal_empty, reveal_empty


def show_group_empties() -> bool:
    """The user's choice to see group roots; off when the preferences cannot be read (tests, background runs)."""
    try:
        from ..support import get_pref

        return bool(get_pref().mrelay_show_group_empties)
    except (AttributeError, KeyError):
        return False


def settle_group_empty(root: bpy.types.Object | None) -> None:
    """Draw a just-made group root the way the preference asks: out of sight by default."""
    if root is not None and not show_group_empties():
        conceal_empty(root)
