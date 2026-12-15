"""The chat's task line (对话 B): while a task runs, the last line under the conversation says how far it is — a thin
ring, the phase with its objectives ("建模 2/3") and a thin bar. No card: it reads as the reply's last line.

A click brings the viewport's tracker forward (``QuestTracker.flash``). The start card flies into this line
(``LINE_RECTS``) when the chat shows it; the line goes when the run ends and the result card takes its place.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

from slimgui import imgui

from ..visibility.finish_clock import run_share
from ..visibility.quest import QUEST, QuestState
from ..visibility.run_progress import PROGRESS
from ...gui.run_progress_text import phase_word, time_left_text
from ...gui.tooltip import request_item_tooltip
from ....i18n import _T
from ....i18n.translations.quest import CONTEXT as QUEST_TCTX
from . import task_style as style

if TYPE_CHECKING:
    from ...panels.app import AIStudio

# Where each conversation's line was last drawn (screen min, max), by session id: the start card flies into it.
LINE_RECTS: dict[str, tuple[tuple[float, float], tuple[float, float], float]] = {}
# How long a drawn rect counts as on screen (the chat may scroll it away or close).
FRESH = .25


def fraction(state: QuestState) -> float:
    """How far the run is (0..1): the runtime's estimate when it has one, else the objectives done."""
    return run_share(state, PROGRESS.current(state.session_id))


def phase_text(state: QuestState) -> str:
    """"建模 2/3": the phase word and the objectives done; the phase word alone while the objectives are only the
    run's phases (no task list: "0/3" would count phases as tasks)."""
    progress = PROGRESS.current(state.session_id)
    word = phase_word(state.phase or (progress.phase if progress is not None else "") or "analyze")
    if state.total and not state.from_phase:
        return f"{word} {state.done}/{state.total}" if word else f"{state.done}/{state.total}"
    return word


def remaining_text(state: QuestState) -> str:
    progress = PROGRESS.current(state.session_id)
    if progress is None or not progress.remaining:
        return ""
    return time_left_text(*progress.remaining)


def line_rect(session_id: str) -> tuple[float, float, float, float] | None:
    """The line's (x, y, w, h) when it was drawn just now; None when the chat does not show it."""
    drawn = LINE_RECTS.get(session_id)
    if drawn is None or time.monotonic() - drawn[2] > FRESH:
        return None
    (x0, y0), (x1, y1), _at = drawn
    return x0, y0, x1 - x0, y1 - y0


def draw_task_line(app: AIStudio, session_id: str) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Draw the line under the conversation while its task runs; returns its rect, or None when nothing runs."""
    state = QUEST.state(session_id)
    if state is None or not state.live:
        LINE_RECTS.pop(session_id, None)
        return None
    palette = style.colors()
    fonts = app.font_manager
    size = imgui.get_font_size()
    unit = max(.65, size / 20.)
    avail = imgui.get_content_region_avail()[0]
    width = max(1., min(avail, 560 * unit))
    pad = 11 * unit
    line_h = size * 1.3
    bar_h = 3 * unit
    height = pad + line_h + 8 * unit + bar_h + pad
    x, y = imgui.get_cursor_screen_pos()
    clicked = imgui.invisible_button("##task-line:" + session_id, (width, height))
    hovered = imgui.is_item_hovered()
    dl = imgui.get_window_draw_list()
    rounding = 12 * unit
    dl.add_rect_filled((x, y), (x + width, y + height), style.col(palette["surface"]), rounding)
    if hovered:
        dl.add_rect((x, y), (x + width, y + height), style.col(palette["edge"]), rounding, thickness=max(1., unit))
    share = fraction(state)
    radius = size * .38
    cy = y + pad + line_h * .5
    style.ring(dl, (x + pad + radius, cy), radius, share, unit, spin=None if share > 0 else time.monotonic())
    text_x = x + pad + radius * 2 + 9 * unit
    rest = remaining_text(state)
    rest_w = style.text_width(fonts.medium_font, size, rest) if rest else 0.
    room = x + width - pad - text_x - (rest_w + 12 * unit if rest else 0.)
    label = style.fit(fonts.medium_font, size, phase_text(state), max(1., room))
    dl.add_text(fonts.medium_font, size, (text_x, cy - size * .5), style.col(palette["text"]), label)
    if rest and room > size * 3:
        dl.add_text(fonts.medium_font, size, (x + width - pad - rest_w, cy - size * .5), style.col(palette["muted"]),
                    rest)
    style.bar(dl, (x + pad, y + height - pad - bar_h), (x + width - pad, y + height - pad), share)
    rect = ((x, y), (x + width, y + height))
    if len(LINE_RECTS) > 32:
        LINE_RECTS.clear()
    LINE_RECTS[session_id] = (rect[0], rect[1], time.monotonic())
    tracker = app.__dict__.get("quest_tracker")
    if hovered and tracker is not None and tracker.tracks(session_id):
        imgui.set_mouse_cursor(imgui.MouseCursor.HAND)
        request_item_tooltip(_T("Show the tracker card", QUEST_TCTX))
    if clicked and tracker is not None:
        tracker.flash(session_id)
    imgui.dummy((width, 4 * unit))
    return rect


__all__ = ["LINE_RECTS", "draw_task_line", "fraction", "line_rect", "phase_text", "remaining_text"]
