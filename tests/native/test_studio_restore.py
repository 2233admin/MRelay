# SPDX-License-Identifier: GPL-3.0-only
"""Run using Python with MRELAY_STUDIO_ROOT pointing at the unified host."""
from pathlib import Path
from types import SimpleNamespace, ModuleType
import importlib.util
import os
import sys

root = Path(__file__).resolve().parents[2]/'src/mrelay/infheart'


def load(key, path):
    spec = importlib.util.spec_from_file_location(key, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    policy = load('motion_test_policy', root / 'src/studio/gui/effects_policy.py')
    motion = load('test_native.native.production.studio_motion',
                  Path(__file__).resolve().parents[2] / 'src/mrelay/infheart/native/production/studio_motion.py')
    gui = ModuleType('test_native.src.studio.gui')
    gui.effects_policy = policy
    sys.modules[gui.__name__] = gui
    prefs = SimpleNamespace(customization_draft='', sound=False)
    setattr(prefs, motion.MARKER, False)
    config = SimpleNamespace(role={}, cards={})
    config.set_role_bar_floating = config.role.update
    config.set_action_card_settings = config.cards.update
    draft = lambda raw, values: raw
    assert motion.apply_defaults(prefs, config, draft)
    assert config.role['visible'] and config.cards['enabled'] and not config.cards['reduced_motion']
    motion.initialize(prefs)
    assert policy.budget().animation_fps == 60 and policy.header_pattern_enabled()
    prefs.ui_effects_profile = 'LOW'
    prefs.ui_reduce_motion = True
    prefs.mr_show_chat = False
    assert not motion.apply_defaults(prefs, config, draft)
    motion.initialize(prefs)
    assert policy.budget().profile == 'LOW' and policy.reduced_motion() and not prefs.mr_show_chat
    motion.apply_defaults(prefs, config, draft, restore=True)
    motion.initialize(prefs)
    assert prefs.mr_show_chat and prefs.mr_show_input and prefs.mr_assets_first
    assert policy.budget().animation_fps == 60 and not policy.reduced_motion() and not prefs.sound
    calls = []
    panel = SimpleNamespace(reveal=lambda: calls.append('reveal'), _set_content_view=calls.append)
    app = SimpleNamespace(history_panel=panel, interface_visible=True, set_scene_mode=calls.append)
    motion.reveal(app)
    assert calls == [False, 'reveal', 'assets']
    print('STUDIO_RESTORE_PASS')


if __name__ == '__main__':
    main()
