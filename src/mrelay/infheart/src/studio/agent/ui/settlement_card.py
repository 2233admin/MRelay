"""The chat's result card (对话 C), under the message a task ended on.

A finished task: its title with the heroes' initials, "完成 · 3:42" and "3 件", the works it made (their pictures
while the viewport has them; a click frames one), then 回放 and 保存回放 — which becomes "回放保存中 42%" and then
"查看视频" (it plays). The title row shows the finish window again. An interrupted task says so and why, with
"查看结算", which opens its interrupted window (``component/stop_window.py``); one whose turn ended with work left
says 还差 N 项 and offers 继续完成 first (no window pops up for it).

The summary is saved with the conversation (``Session.settlements``), so the card survives a restart (its pictures
and its replay buttons do not: they belong to this Blender session's latest task). Local only, never model input.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

from slimgui import imgui

from ..visibility.ceremony import clock_text
from ..visibility.settlement import REASON_WORDS, Settlement
from ...gui.tooltip import request_item_tooltip
from ....i18n import _T
from ....i18n.translations.ceremony import CONTEXT as CEREMONY_TCTX
from . import task_style as style

if TYPE_CHECKING:
    from ..sessions.session import Session
    from ..transcript import Message
    from ...panels.app import AIStudio

# Parsed summaries by message id, with the saved dict they came from (re-parsed when it is replaced).
_PARSED: dict[str, tuple[dict, Settlement | None]] = {}
# Where each card's reopening target (the title row, or "查看结算") was last drawn, by message id: the native checks
# click it.
CARD_RECTS: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
# Each card's controls last drawn, by message id: {"replay" | "film" | "film_open" | "loot:<name>": rect}.
CARD_CONTROLS: dict[str, dict[str, tuple[tuple[float, float], tuple[float, float]]]] = {}
# When each card was last drawn (monotonic): a card scrolled away is no target for the finish window's fold.
_DRAWN_AT: dict[str, float] = {}
FRESH = .25
MAX_TILES = 4
MAX_AVATARS = 4
# 还差 N 项: a run that ended with work left (the interrupted window's amber).
AMBER = (1., .72, .27)


def settlement_for(session: Session, message_id: str) -> Settlement | None:
    data = session.settlements.get(message_id)
    if not data:
        return None
    cached = _PARSED.get(message_id)
    if cached is None or cached[0] is not data:
        if len(_PARSED) > 256:
            _PARSED.clear()
        cached = (data, Settlement.from_dict(dict(data, session_id=session.id)))
        _PARSED[message_id] = cached
    return cached[1]


def settlement_line(settlement: Settlement) -> str:
    """"7/7 objectives · 5:15 · 12 works · MVP Leia"; an interrupted task says where it stopped."""
    parts = []
    if settlement.stopped:
        word = REASON_WORDS.get(settlement.reason, "")
        if word:
            parts.append(_T(word, CEREMONY_TCTX))
        elif not settlement.steps:
            parts.append(_T("Stopped before any change", CEREMONY_TCTX))
    if settlement.total:
        parts.append(_T("{done}/{total} objectives", CEREMONY_TCTX).format(done=settlement.done,
                                                                          total=settlement.total))
    if settlement.seconds > 0:
        parts.append(clock_text(settlement.seconds))
    if settlement.works and not settlement.stopped:
        parts.append(_T("{count} works", CEREMONY_TCTX).format(count=settlement.works))
    if settlement.mvp and not settlement.stopped:
        parts.append(_T("MVP {name}", CEREMONY_TCTX).format(name=settlement.mvp))
    return " · ".join(parts)


def done_line(settlement: Settlement) -> str:
    """"完成 · 3:42" (the time goes when it is unknown)."""
    word = _T("Complete", CEREMONY_TCTX)
    return f"{word} · {clock_text(settlement.seconds)}" if settlement.seconds > 0 else word


def film_button(app: AIStudio, session_id: str) -> tuple[str, str, bool]:
    """The replay video's button as (key, label, enabled): 保存回放, 回放保存中 42% (off) or 查看视频."""
    film = app.__dict__.get("director_film")
    state, _path, percent = film.film_for(session_id) if film is not None else ("none", None, None)
    if state == "done":
        return "film_open", _T("Show video", CEREMONY_TCTX), True
    if state == "making":
        label = (_T("Saving replay…", CEREMONY_TCTX) if percent is None
                 else _T("Saving replay {percent}%", CEREMONY_TCTX).format(percent=percent))
        return "film", label, False
    return "film", _T("Save replay", CEREMONY_TCTX), True


def _hero_names(settlement: Settlement) -> list[str]:
    return [item.name for item in settlement.contributions if item.name][:MAX_AVATARS]


def draw_settlement_card(app: AIStudio, session: Session, message: Message) -> None:
    """The card under ``message`` when a task ended on it; nothing otherwise. Sizes follow the chat's font."""
    settlement = settlement_for(session, message.message_id)
    if settlement is None:
        return
    if settlement.stopped:
        _draw_stopped(app, session, message, settlement)
    else:
        _draw_done(app, session, message, settlement)


def _frame(app: AIStudio, size: float) -> tuple[float, float, float, float, float]:
    unit = max(.65, size / 20.)
    avail = imgui.get_content_region_avail()[0]
    width = max(1., min(avail, 560 * unit))
    return unit, width, 12 * unit, 36 * unit, 12 * unit


def _draw_done(app: AIStudio, session: Session, message: Message, settlement: Settlement) -> None:
    palette = style.colors()
    fonts = app.font_manager
    size = imgui.get_font_size()
    unit, width, pad, button_h, gap = _frame(app, size)
    ceremony = app.__dict__.get("ceremony")
    replayable = ceremony is not None and ceremony.can_replay(settlement)
    loot = list(settlement.loot)[:MAX_TILES]
    tile_side = 50 * unit
    line_h = size * 1.3
    height = pad + line_h + 6 * unit + line_h + (gap + tile_side if loot else 0.) + (gap + button_h if replayable
                                                                                      else 0.) + pad
    x, y = imgui.get_cursor_screen_pos()
    dl = imgui.get_window_draw_list()
    rounding = 12 * unit
    dl.add_rect_filled((x, y), (x + width, y + height), style.col(palette["surface"]), rounding)
    controls: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
    # The title row: the heroes' initials at its right; a click shows the finish window again.
    names = _hero_names(settlement)
    radius = size * .48
    left = x + width - pad
    if names:
        left = style.avatars(dl, names, x + width - pad, y + pad + line_h * .5, radius, fonts.bold_font, unit)
    imgui.set_cursor_screen_pos((x, y))
    reopen = imgui.invisible_button("##settlement-card:" + message.message_id, (width, pad + line_h))
    title_hovered = imgui.is_item_hovered()
    title_rect = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
    title = style.fit(fonts.bold_font, size, settlement.title or _T("Task", CEREMONY_TCTX),
                      max(1., left - x - pad - 10 * unit))
    dl.add_text(fonts.bold_font, size, (x + pad, y + pad), style.col(palette["text"]), title)
    if title_hovered and ceremony is not None:
        imgui.set_mouse_cursor(imgui.MouseCursor.HAND)
        request_item_tooltip(_T("Show the results again", CEREMONY_TCTX))
    if reopen and ceremony is not None:
        ceremony.open_settlement(session.id, message.message_id)
    cursor = y + pad + line_h + 6 * unit
    status = done_line(settlement)
    dl.add_text(fonts.medium_font, size, (x + pad, cursor), style.col(palette["muted"]), status)
    if settlement.works:
        count = _T("{count} pieces", CEREMONY_TCTX).format(count=settlement.works)
        count_w = style.text_width(fonts.medium_font, size, count)
        dl.add_text(fonts.medium_font, size, (x + width - pad - count_w, cursor), style.col(palette["muted"]), count)
    cursor += line_h
    if loot:
        cursor += gap
        tx = x + pad
        for name in loot:
            lo, hi = (tx, cursor), (tx + tile_side, cursor + tile_side)
            imgui.set_cursor_screen_pos(lo)
            clicked = imgui.invisible_button(f"##settlement-card-loot:{message.message_id}:{name}",
                                             (tile_side, tile_side))
            hovered = imgui.is_item_hovered()
            texture = ceremony.loot_texture(name) if ceremony is not None else 0
            style.tile(dl, lo, hi, unit, texture=texture, letter=name[:1].upper(), font=fonts.bold_font,
                       hovered=hovered)
            if hovered:
                imgui.set_mouse_cursor(imgui.MouseCursor.HAND)
                request_item_tooltip(_T("Frame {name}", CEREMONY_TCTX).format(name=name))
            if clicked and ceremony is not None:
                ceremony.frame(name)
            controls[f"loot:{name}"] = (lo, hi)
            tx += tile_side + 8 * unit
        cursor += tile_side
    if replayable:
        cursor += gap
        bx = x + pad
        replay = _T("Replay", CEREMONY_TCTX)
        replay_w = style.button_width(replay, fonts.bold_font, size, unit)
        if style.button("##settlement-card-replay:" + message.message_id, replay, (bx, cursor), (replay_w, button_h),
                        fonts.bold_font, size, unit, primary=True):
            ceremony.replay(session.id)
        controls["replay"] = ((bx, cursor), (bx + replay_w, cursor + button_h))
        bx += replay_w + 8 * unit
        key, label, enabled = film_button(app, session.id)
        icon = key == "film_open"
        film_w = style.button_width(label, fonts.bold_font, size, unit, icon=icon)
        if style.button(f"##settlement-card-{key}:" + message.message_id, label, (bx, cursor), (film_w, button_h),
                        fonts.bold_font, size, unit, enabled=enabled, icon=icon):
            ceremony.film(session.id)
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Play the saved replay" if icon else "Make a video from the replay",
                                    CEREMONY_TCTX))
        controls[key] = ((bx, cursor), (bx + film_w, cursor + button_h))
    _remember(message.message_id, title_rect, controls)
    imgui.set_cursor_screen_pos((x, y + height))
    imgui.dummy((width, 4 * unit))


def _draw_stopped(app: AIStudio, session: Session, message: Message, settlement: Settlement) -> None:
    """An interrupted task: its title and why. One that ended with work left says 还差 N 项 in amber and offers
    继续完成 first (no window popped up for it); 查看结算 shows the interrupted window."""
    palette = style.colors()
    fonts = app.font_manager
    size = imgui.get_font_size()
    unit, width, pad, button_h, gap = _frame(app, size)
    line_h = size * 1.3
    height = pad + line_h + 6 * unit + line_h + 12 * unit + button_h + pad
    x, y = imgui.get_cursor_screen_pos()
    dl = imgui.get_window_draw_list()
    dl.add_rect_filled((x, y), (x + width, y + height), style.col(palette["surface"]), 12 * unit)
    left = len(settlement.unfinished) if settlement.reason == "unfinished" else 0
    status = (_T("{count} left", CEREMONY_TCTX).format(count=left) if left
              else _T("Task interrupted", CEREMONY_TCTX))
    status_w = style.text_width(fonts.bold_font, size, status)
    title = style.fit(fonts.bold_font, size, settlement.title or _T("Task", CEREMONY_TCTX),
                      width - pad * 2 - status_w - 12 * unit)
    dl.add_text(fonts.bold_font, size, (x + pad, y + pad), style.col(palette["text"]), title)
    dl.add_text(fonts.bold_font, size, (x + width - pad - status_w, y + pad),
                style.col(AMBER if left else palette["muted"]), status)
    line = style.fit(fonts.medium_font, size, settlement_line(settlement), width - pad * 2)
    dl.add_text(fonts.medium_font, size, (x + pad, y + pad + line_h + 6 * unit), style.col(palette["muted"]), line)
    ceremony = app.__dict__.get("ceremony")
    controls = {}
    lo = (x + pad, y + height - pad - button_h)
    if left:
        label = _T("Finish the rest", CEREMONY_TCTX)
        button_w = min(width - pad * 2, style.button_width(label, fonts.bold_font, size, unit))
        if style.button("##settlement-continue:" + message.message_id, label, lo, (button_w, button_h),
                        fonts.bold_font, size, unit, primary=True, enabled=ceremony is not None):
            ceremony.finish_rest(settlement)
        if imgui.is_item_hovered():
            request_item_tooltip(_T("The Agent finishes the unfinished objectives", CEREMONY_TCTX))
        controls["continue"] = (lo, (lo[0] + button_w, lo[1] + button_h))
        lo = (lo[0] + button_w + gap, lo[1])
        service = getattr(getattr(app, "agent_panel", None), "service", None)
        if service is not None and service.unconfirmed_left(session.id):
            # An external agent ended with its plan unchecked: the user may know it is all done.
            label = _T("Mark all done", CEREMONY_TCTX)
            button_w = min(x + width - pad - lo[0], style.button_width(label, fonts.bold_font, size, unit))
            if style.button("##settlement-confirm:" + message.message_id, label, lo, (button_w, button_h),
                            fonts.bold_font, size, unit):
                service.confirm_unfinished(session.id, message.message_id)
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Count the unconfirmed items as done", CEREMONY_TCTX))
            controls["confirm"] = (lo, (lo[0] + button_w, lo[1] + button_h))
            lo = (lo[0] + button_w + gap, lo[1])
    label = _T("View results", CEREMONY_TCTX)
    button_w = min(x + width - pad - lo[0], style.button_width(label, fonts.bold_font, size, unit))
    if style.button("##settlement-card:" + message.message_id, label, lo, (button_w, button_h), fonts.bold_font, size,
                    unit, primary=not left, enabled=ceremony is not None):
        ceremony.open_settlement(session.id, message.message_id)
    controls["view"] = (lo, (lo[0] + button_w, lo[1] + button_h))
    _remember(message.message_id, controls["view"], controls)
    imgui.set_cursor_screen_pos((x, y + height))
    imgui.dummy((width, 4 * unit))


def _remember(message_id: str, rect: tuple[tuple[float, float], tuple[float, float]],
              controls: dict[str, tuple[tuple[float, float], tuple[float, float]]]) -> None:
    if len(CARD_RECTS) > 64:
        CARD_RECTS.clear()
        CARD_CONTROLS.clear()
        _DRAWN_AT.clear()
    _DRAWN_AT[message_id] = time.monotonic()
    CARD_RECTS[message_id] = rect
    CARD_CONTROLS[message_id] = controls


def card_rect(message_id: str) -> tuple[float, float, float, float] | None:
    """The result card's title row (x, y, w, h) when it was drawn just now (the finish window folds into it); None
    when the chat does not show it."""
    rect = CARD_RECTS.get(message_id)
    if rect is None or time.monotonic() - _DRAWN_AT.get(message_id, 0.) > FRESH:
        return None
    (x0, y0), (x1, y1) = rect
    return x0, y0, x1 - x0, y1 - y0


__all__ = ["CARD_CONTROLS", "CARD_RECTS", "card_rect", "done_line", "draw_settlement_card", "film_button",
           "settlement_for", "settlement_line"]
