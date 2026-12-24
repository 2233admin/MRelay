# SPDX-License-Identifier: GPL-3.0-only
"""Run with Blender -b -P after installing and opening Studio. No files saved."""
import bpy
from MRelayStudio.native.production import studio_motion as motion
from MRelayStudio.src.studio.gui import effects_policy
from MRelayStudio.src.studio.model_services.config import get_shared_config

prefs = bpy.context.preferences.addons["MRelayStudio"].preferences
assert getattr(prefs, motion.MARKER) is True
for key, value in motion.DEFAULTS.items():
    assert getattr(prefs, key) == value, key
config = get_shared_config()
assert config.role_bar_floating()["visible"]
cards = config.action_card_settings()
assert cards["enabled"] and not cards["reduced_motion"]
try:
    prefs.ui_effects_profile = "HIGH"
    motion.initialize(prefs)
    assert prefs.ui_effects_profile == "HIGH"
finally:
    prefs.ui_effects_profile = "ULTRA"
assert effects_policy.budget().animation_fps == 60
assert not effects_policy.reduced_motion() and effects_policy.header_pattern_enabled()
print("STUDIO_MOTION_PASS")
