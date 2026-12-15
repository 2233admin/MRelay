"""Blender's relationship lines in the Studio's viewport: hidden while the Studio shows its Scene mode.

Groups have their own box and handles, so the dashed line from every part's origin to its group root only clutters
the scene. Entering Scene mode remembers the viewport's own setting and applies the preference
(``bas_show_relationship_lines``, off by default); leaving Scene mode, or closing the Studio, gives the viewport its
own setting back.
"""
from __future__ import annotations

# The viewport's own setting, by the View3D space's pointer, while Scene mode overrides it.
_kept: dict[int, bool] = {}


def show_preference() -> bool:
    """The user's choice to see relationship lines in Scene mode; off when the preferences cannot be read."""
    try:
        from . import get_pref

        return bool(get_pref().bas_show_relationship_lines)
    except (AttributeError, KeyError, ImportError):
        return False


def apply(spaces, scene_mode: bool, show: bool | None = None) -> int:
    """Apply Scene mode's relationship lines to ``spaces`` (View3D spaces), or give them back; how many changed."""
    show = show_preference() if show is None else show
    changed = 0
    for space in spaces:
        overlay = getattr(space, "overlay", None)
        if overlay is None:
            continue
        key = space.as_pointer()
        if scene_mode:
            _kept.setdefault(key, bool(overlay.show_relationship_lines))
            value = show
        elif key in _kept:
            value = _kept.pop(key)
        else:
            continue
        if bool(overlay.show_relationship_lines) != value:
            overlay.show_relationship_lines = value
            changed += 1
    return changed


__all__ = ["apply", "show_preference"]
