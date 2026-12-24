"""PlaceHelper transform_tool 迁入：独立工作区工具 BAS Transform Pro。"""
from __future__ import annotations

from ..utils import group_display
from . import board_drag, custom_gizmos, gzg, mouse_modal, object_group, object_lock, op, tool


def register():
    custom_gizmos.register()
    board_drag.register()
    op.register()
    mouse_modal.register_cls()
    object_lock.register()
    object_group.register()
    group_display.register()
    gzg.register()
    tool.register()


def unregister():
    tool.unregister()
    gzg.unregister()
    group_display.unregister()
    object_group.unregister()
    object_lock.unregister()
    mouse_modal.unregister_cls()
    op.unregister()
    board_drag.unregister()
    custom_gizmos.unregister()
