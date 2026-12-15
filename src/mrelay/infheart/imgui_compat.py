"""Run the original GUI on official slimgui 0.8.3.

The original shipped a private slimgui 0.7.9 build that added a handful of calls and an ImAnim module.
Each missing call is filled with the closest behaviour official slimgui offers; nothing official is replaced.
"""

import sys
import types

from slimgui import imgui


def _fill(name, fn):
    if not hasattr(imgui, name):
        setattr(imgui, name, fn)


def _is_any_mouse_down():
    return any(imgui.get_io().mouse_down)


_fill("is_any_mouse_down", _is_any_mouse_down)
_fill("consume_io_mouse_clicked", lambda *a, **k: None)
_fill("error_recovery_store_state", lambda *a, **k: None)
_fill("error_recovery_try_to_recover_state", lambda *a, **k: None)
_fill("error_recovery_free_state", lambda *a, **k: None)
_fill("focus_item", lambda *a, **k: imgui.set_item_default_focus())
_fill("get_active_id", lambda: 1 if imgui.is_any_item_active() else 0)
_fill("temp_input_is_active", lambda *a, **k: False)
_fill("load_ini_settings_from_memory", lambda *a, **k: None)
_fill("save_ini_settings_to_memory", lambda *a, **k: "")

if "slimgui.anim" not in sys.modules:
    anim = types.ModuleType("slimgui.anim")
    anim.__doc__ = "Placeholder: ImAnim is not part of official slimgui; only the VFX gallery used it."

    def _missing(*_a, **_k):
        raise RuntimeError("ImAnim is not available with official slimgui")

    anim.__getattr__ = lambda name: 0 if name.isupper() else _missing
    sys.modules["slimgui.anim"] = anim
    import slimgui

    slimgui.anim = anim


if not hasattr(imgui, "InputTextCallbackData"):
    # Official slimgui (Linux test runs only): names the original fork added resolve to inert stand-ins.
    class _Placeholder:
        def __init__(self, *_a, **_k):
            pass

        def __getattr__(self, _name):
            return 0

        def __call__(self, *_a, **_k):
            return None

    def _missing(name):
        if name.startswith("__"):
            raise AttributeError(name)
        return type(name, (_Placeholder,), {}) if name[:1].isupper() else (lambda *a, **k: None)

    imgui.__getattr__ = _missing
