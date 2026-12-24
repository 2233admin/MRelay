# SPDX-License-Identifier: GPL-3.0-only
"""Blender and MRelay adapters for layout tools. No upstream preference lookup."""
import logging
import bpy

logger = logging.getLogger('MRelay.layout')
DEFAULT_TCTX = PROP_TCTX = OPS_TCTX = '*'

def _T(text):
    return bpy.app.translations.pgettext_iface(text)

def get_pref():
    return bpy.context.window_manager.mrelay_align

def is_layer_object(obj):
    return bool(obj and obj.get("mrelay_picture"))

def is_ime_event(event):
    return event.type in {'NONE','IME_START','IME_COMPOSITE','IME_END'}
