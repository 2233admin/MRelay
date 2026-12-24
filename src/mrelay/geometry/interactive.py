# SPDX-License-Identifier: GPL-3.0-only
"""Registers the viewport tools' settings, drags, gizmos, brush and labels (operations register in ops.py)."""

from __future__ import annotations

from . import gizmos, hud, modal, props, scatter_brush

_MODULES = (props, modal, scatter_brush, gizmos, hud)


def register():
    for module in _MODULES:
        module.register()


def unregister():
    modal.motion_land()
    for module in reversed(_MODULES):
        module.unregister()
