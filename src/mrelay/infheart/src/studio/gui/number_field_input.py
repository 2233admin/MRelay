"""Blender number-field hover shortcuts: Backspace restores the default, Ctrl+Wheel steps the value.

A hovered window is never a keyboard owner, so these keys never reach Dear ImGui
on their own. The modal handler asks ``claim_event`` first: while a numeric
control was hovered in the last drawn frame it consumes the key or wheel edge and
queues it here; the hovered control picks it up during the next draw through
``hover_actions``. Anything no control picked up is dropped at the end of that
frame, so a stale edge never lands on a control hovered later.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from slimgui import imgui

if TYPE_CHECKING:
    import bpy

_WHEEL_STEPS = {"WHEELUPMOUSE": 1, "WHEELDOWNMOUSE": -1}


class NumberHoverInput:
    """One Studio window's hover shortcuts, kept between its modal handler and its draw."""

    __slots__ = ("_hovered", "_hovered_now", "_reset", "_steps", "_backspace_owned")

    def __init__(self) -> None:
        self._hovered = False
        self._hovered_now = False
        self._reset = False
        self._steps = 0
        self._backspace_owned = False

    @property
    def hovered(self) -> bool:
        """Whether a numeric control was hovered in the last completed frame."""
        return self._hovered

    def claim_event(self, event: bpy.types.Event) -> bool:
        """Consume Backspace or Ctrl+Wheel aimed at the hovered numeric control."""
        if event.type == "BACK_SPACE":
            if event.value == "RELEASE":
                owned = self._backspace_owned
                self._backspace_owned = False
                return owned
            if (event.value != "PRESS" or not self._hovered
                    or event.ctrl or event.alt or event.shift or event.oskey):
                return False
            self._backspace_owned = True
            if not event.is_repeat:
                self._reset = True
            return True
        step = _WHEEL_STEPS.get(event.type)
        if step is None or not event.ctrl or not self._hovered:
            return False
        self._steps += step
        return True

    def take(self) -> tuple[bool, int]:
        """Mark a numeric control hovered this frame and hand it the queued reset and wheel steps."""
        self._hovered_now = True
        reset, steps = self._reset, self._steps
        self._reset = False
        self._steps = 0
        return reset, steps

    def end_frame(self) -> None:
        self._hovered = self._hovered_now
        self._hovered_now = False
        self._reset = False
        self._steps = 0

    def clear(self) -> None:
        self._hovered = self._hovered_now = False
        self._reset = False
        self._steps = 0
        self._backspace_owned = False


_drawing: NumberHoverInput | None = None


def set_drawing_number_hover(state: NumberHoverInput | None) -> None:
    global _drawing
    _drawing = state


def hover_actions() -> tuple[bool, int]:
    """Queued ``(reset, wheel_steps)`` for the item just submitted, when it is hovered and idle.

    Call right after the numeric item. Outside a Studio draw, or when the item is
    not hovered or is being dragged/edited, nothing is consumed.
    """
    if _drawing is None or not imgui.is_item_hovered() or imgui.is_item_active():
        return False, 0
    return _drawing.take()
