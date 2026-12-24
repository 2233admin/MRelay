# SPDX-License-Identifier: GPL-3.0-only
"""One-time visual defaults for the unified Studio host."""

MARKER = "mrelay_full_motion_v1"
DEFAULTS = {
    "ui_effects_profile": "ULTRA",
    "ui_reduce_motion": False,
    "ui_header_pattern": True,
    "activity_island_reduce_motion": False,
    "assistant_presence": "EXPRESSIVE",
    "activity_narration_mode": "DIALOG",
    "activity_narration_frequency": "DETAILED",
    "activity_celebration": "MILESTONE",
    "card_presentation": "CARDS",
    "generation_placeholder": True,
}


PANELS = {
    "mr_show_chat": True,
    "mr_show_input": True,
    "mr_show_hint": False,
    "mr_assets_first": True,
}


def apply_defaults(prefs, config, migrate_draft, *, restore=False):
    # Keep sound, speech and network preferences independent of visual effects.
    if not restore and getattr(prefs, MARKER):
        return False
    prefs.customization_draft = migrate_draft(prefs.customization_draft, DEFAULTS)
    for key, value in DEFAULTS.items():
        setattr(prefs, key, value)
    if restore:
        for key, value in PANELS.items():
            setattr(prefs, key, value)
    config.set_role_bar_floating(visible=True)
    config.set_action_card_settings(enabled=True, reduced_motion=False,
                                    tray_tab="deck", tray_collapsed=False)
    prefs.presence_surfaces_pending = False
    setattr(prefs, MARKER, True)
    return True


def initialize(prefs, *, restore=False):
    from ...src.studio.gui import effects_policy
    if restore or not getattr(prefs, MARKER):
        from ...src.studio.customization.presence import migrate_draft_values
        from ...src.studio.model_services.config import get_shared_config
        apply_defaults(prefs, get_shared_config(), migrate_draft_values, restore=restore)
    # Reloading the host can reset the in-memory effects budget independently
    # of the saved migration flag. Always rehydrate the actual saved choices.
    effects_policy.configure(prefs)
    effects_policy.set_header_pattern(prefs.ui_header_pattern)


def reveal(app):
    if not app.interface_visible:
        app.toggle_interface()
    app.set_scene_mode(False)
    app.history_panel.reveal()
    app.history_panel._set_content_view("assets")
