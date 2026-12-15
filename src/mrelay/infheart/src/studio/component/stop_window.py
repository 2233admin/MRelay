"""The interrupted task's window (中断 · 时间线): where a stopped run got to, low in the stage like the finish window.

The header says why in the reason's colour (还差 3 项 amber, CP 不足 purple, 任务中断 red), the task and its time,
and ✕. Under it the run's phases sit in one line, 分析 · 分派 · 建模·生成 · 收尾 (分派 only for a crew), filled up to
where it stopped; a flag there names the objective it stopped on. The footer says why and what is left, then 回放
and the one thing to do next: 继续完成, 兑换 Genesis CP (the run goes on by itself after), or 重试.

It opens centred between the side panels with its bottom on the panels' bottom line, and stays until closed.
``CeremonyOverlay`` draws it for a stopped run; the state lives on the overlay.
"""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from slimgui import imgui

from ..agent.ui import task_style as style
from ..agent.visibility.ceremony import pop
from ..agent.visibility.settlement import REASON_WORDS, stop_point, stopped_at
from ..gui.camera_director import ease
from ..gui.run_progress_text import phase_word
from ..gui.scene_surfaces import control_icon_button, scene_button, scene_button_width
from ..gui.tooltip import request_item_tooltip
from ..gui.typography import ACTION, BODY, CARD_TITLE, TextRole, font_px
from ...i18n import _T
from ...i18n.translations.ceremony import CONTEXT as CEREMONY_TCTX

if TYPE_CHECKING:
    from ..agent.visibility.settlement import Settlement

STOP_WIDTH = 780.
WORD = TextRole(20., heavy=True)
# Each phase's share of the line (分析 · 分派 · 建模·生成 · 收尾).
PHASE_WEIGHTS = {"analyze": 1., "dispatch": .7, "build": 2.4, "finish": 1.}
TONES = {"amber": (1., .72, .27), "purple": (.62, .57, 1.), "red": (1., .45, .45)}
# The reasons whose primary button retries (something failed) rather than goes on.
RETRY_REASONS = {"error", "stalled", "service_busy"}


def stop_tone(page: Settlement) -> str:
    """amber for a run that ended with work left, purple for one the user fixes (CP ran out), red otherwise."""
    if page.reason == "unfinished":
        return "amber"
    return "purple" if page.reason == "balance" else "red"


def stop_word(page: Settlement) -> str:
    if page.reason == "unfinished" and page.unfinished:
        return _T("{count} left", CEREMONY_TCTX).format(count=len(page.unfinished))
    if page.reason == "balance":
        return _T("Out of CP" if page.official else "Out of balance", CEREMONY_TCTX)
    return _T("Task interrupted", CEREMONY_TCTX)


def stop_reason(page: Settlement) -> str:
    """The footer's why: the reason's words (no "原因：")."""
    if page.reason == "balance":
        word = ("Genesis CP ran out · the task goes on after you exchange" if page.official
                else "Your API service ran out of balance")
    else:
        word = REASON_WORDS.get(page.reason, "")
    return _T(word, CEREMONY_TCTX) if word else ""


class StopWindowMixin:
    """The stopped run's window, mixed into ``CeremonyOverlay``."""

    def _stop_rest(self, page: Settlement) -> str:
        """剩 统一材质、整理编组: what is left after the objective it stopped on."""
        current = stopped_at(page)
        rest = [self._row_text(row) for row in page.unfinished if row is not current]
        if not rest:
            return ""
        return _T("Left: {items}", CEREMONY_TCTX).format(items=_T(", ", CEREMONY_TCTX).join(rest))

    def _stop_buttons(self, page: Settlement) -> list:
        """回放 (when there is one) then the primary: the first thing ``_actions`` offers."""
        actions = [action for action in self._actions(page) if action.key not in ("close", "check")]
        primary = next((action for action in actions if action.key != "replay"), None)
        if primary is not None and primary.key == "continue" and page.reason in RETRY_REASONS:
            primary = replace(primary, label=_T("Retry", CEREMONY_TCTX))
        replay = next((action for action in actions if action.key == "replay"), None)
        return [action for action in (replay, primary) if action is not None]

    def _draw_stop_window(self, page: Settlement, now: float, unit: float, stage, reduced: bool,
                          snapshot: dict) -> None:
        palette = style.colors()
        tone_key = stop_tone(page)
        tone = TONES[tone_key]
        width = max(1., min(stage.x_max - stage.x_min - 24 * unit, STOP_WIDTH * unit))
        pad, top = 18 * unit, 12 * unit
        head_h, flag_h, line_h, foot_gap, foot_h, bottom = (36 * unit, 28 * unit, 30 * unit, 14 * unit, 40 * unit,
                                                             16 * unit)
        height = top + head_h + 8 * unit + flag_h + line_h + foot_gap + foot_h + bottom
        cx = (stage.x_min + stage.x_max) * .5
        key = (round(stage.x_min), round(stage.y_min), round(stage.x_max), round(stage.y_max), round(height),
               round(self._panels_bottom(stage, unit)))
        if self._page_place is None or self._page_place[0] != key:
            self._page_place = (key, self._bottom_top(stage, cx, width, height, unit))
        age = 9. if reduced else now - self._page_at
        grow = ease(pop(age, 0., .3))
        x0, y0 = cx - width * .5, self._page_place[1] + 24 * unit * (1. - grow)
        x1, y1 = x0 + width, y0 + height
        rect = self._rect_type(x0, y0, x1, y1)
        self._page_rect = rect
        phases, stop, share = stop_point(page)
        current = stopped_at(page)
        flag = self._row_text(current) if current is not None else phase_word(phases[stop])
        word, reason, rest = stop_word(page), stop_reason(page), self._stop_rest(page)
        buttons = self._stop_buttons(page)
        snapshot["page"] = {"variant": page.variant, "title": page.title, "key": page.key, "age": round(age, 2),
                            "rect": (x0, y0, x1, y1), "stage": (stage.x_min, stage.y_min, stage.x_max, stage.y_max),
                            "sub": self._subline(page), "stats": self._stats(page),
                            "objectives": [self._row_text(row) for row in page.unfinished], "more": 0,
                            "buttons": [action.key for action in buttons] + ["close"], "reason": page.reason,
                            "reason_text": reason, "word": word, "tone": tone_key, "phases": list(phases),
                            "stop": stop, "flag": flag, "rest": rest, "timeline": True,
                            "panels_bottom": round(self._panels_bottom(stage, unit), 1)}
        if age < .05 and not imgui.get_io().want_text_input:
            imgui.set_next_window_focus()
        imgui.set_next_window_pos((x0, y0), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        imgui.push_style_var(imgui.StyleVar.ALPHA, max(.01, grow))
        try:
            if imgui.begin("##TaskSettlement", False, self._window_flags):
                self._publish()
                dl = imgui.get_window_draw_list()
                rounding = 16 * unit
                dl.add_rect_filled((x0, y0 + 8 * unit), (x1, y1 + 14 * unit), style.col((0., 0., 0.), .3),
                                   rounding + 2 * unit)
                dl.add_rect_filled((x0, y0), (x1, y1), style.col(palette["surface"]), rounding)
                dl.add_rect((x0, y0), (x1, y1), style.col(palette["edge"]), rounding, thickness=max(1., unit))
                mid = y0 + top + head_h * .5
                self._draw_stop_header(dl, page, word, tone, (x0 + pad, x1 - pad), mid, unit, palette)
                line_top = y0 + top + head_h + 8 * unit + flag_h
                self._draw_stop_line(dl, phases, stop, share, flag, tone, (x0 + pad, x1 - pad),
                                     (line_top, line_top + line_h), flag_h, unit, palette)
                foot = (line_top + line_h + foot_gap, line_top + line_h + foot_gap + foot_h)
                self._draw_stop_footer(dl, reason, rest, buttons, (x0 + pad, x1 - pad), foot, unit, palette)
                self.control_rects["page"] = ((x0, y0), (x1, y1))
            imgui.end()
        finally:
            imgui.pop_style_var(2)

    def _draw_stop_header(self, dl, page: Settlement, word: str, tone, span: tuple[float, float], mid: float,
                          unit: float, palette) -> None:
        left, right = span
        word_px, title_px, sub_px = font_px(WORD, unit), font_px(CARD_TITLE, unit) * .85, font_px(BODY, unit)
        self._text(dl, word, word_px, (left, mid - word_px * .55), style.col(tone))
        x = left + self._width(word, word_px) + 16 * unit
        close = 32 * unit
        clock = self._stop_clock(page)
        clock_w = self._width(clock, sub_px, False) if clock else 0.
        room = right - close - 16 * unit - x - (clock_w + 14 * unit if clock else 0.)
        title = self._fit(page.title or _T("Task", CEREMONY_TCTX), title_px, max(1., room))
        self._text(dl, title, title_px, (x, mid - title_px * .55), style.col(palette["text"]))
        if clock:
            cx = x + self._width(title, title_px) + 14 * unit
            self._text(dl, clock, sub_px, (cx, mid - sub_px * .55), style.col(palette["muted"]), heavy=False)
        imgui.set_cursor_screen_pos((right - close, mid - close * .5))
        if control_icon_button("##settlement-close", "close", size=close, unit=unit):
            self.close_settlement()
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Close", CEREMONY_TCTX))
        self.control_rects["close"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))

    @staticmethod
    def _stop_clock(page: Settlement) -> str:
        if page.seconds <= 0:
            return ""
        seconds = int(round(page.seconds))
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    def _draw_stop_line(self, dl, phases: tuple[str, ...], stop: int, share: float, flag: str, tone,
                        span: tuple[float, float], band: tuple[float, float], flag_h: float, unit: float,
                        palette) -> None:
        """The phases in a row, filled to the stop; the flag stands at the stop with the objective's name."""
        left, right = span
        y0, y1 = band
        gap, rounding = 4 * unit, 7 * unit
        weights = [PHASE_WEIGHTS.get(phase, 1.) for phase in phases]
        room = right - left - gap * (len(phases) - 1)
        total = sum(weights) or 1.
        filled = style.mix(palette["accent"], palette["surface"], .28)
        empty = style.col((1., 1., 1.), .08)
        size = font_px(BODY, unit) * .92
        x, stop_x = left, left
        for index, (phase, weight) in enumerate(zip(phases, weights)):
            w = room * weight / total
            dl.add_rect_filled((x, y0), (x + w, y1), empty, rounding)
            fill = w if index < stop else w * share if index == stop else 0.
            if fill > 0.:
                flags = imgui.DrawFlags.ROUND_CORNERS_ALL if fill >= w else imgui.DrawFlags.ROUND_CORNERS_LEFT
                dl.add_rect_filled((x, y0), (x + fill, y1), style.col(filled), rounding, flags)
            if index == stop:
                stop_x = x + fill
            label = self._fit(phase_word(phase), size, w - 14 * unit) if w > 28 * unit else ""
            if label:
                ink = palette["text"] if index <= stop else palette["muted"]
                self._text(dl, label, size, (x + 8 * unit, (y0 + y1 - size) * .5), style.col(ink))
            x += w + gap
        # The flag: a pole through the line, a pennant on top, the objective's name beside it.
        pole_top = y0 - flag_h + 2 * unit
        dl.add_line((stop_x, pole_top), (stop_x, y1 + 4 * unit), style.col(tone), max(1., 2.5 * unit))
        pennant = 10 * unit
        name_px = font_px(BODY, unit)
        name = self._fit(flag, name_px, max(1., (right - left) * .5))
        name_w = self._width(name, name_px)
        flip = stop_x + 6 * unit + pennant + 6 * unit + name_w > right
        side = -1. if flip else 1.
        tip = stop_x + side * pennant
        dl.add_triangle_filled((stop_x, pole_top), (tip, pole_top + pennant * .45), (stop_x, pole_top + pennant * .9),
                               style.col(tone))
        nx = stop_x + side * (pennant + 6 * unit) - (name_w if flip else 0.)
        self._text(dl, name, name_px, (nx, pole_top + pennant * .45 - name_px * .55), style.col(tone))
        self.control_rects["flag"] = ((stop_x - 2 * unit, pole_top), (stop_x + 2 * unit, y1 + 4 * unit))

    def _draw_stop_footer(self, dl, reason: str, rest: str, buttons: list, span: tuple[float, float],
                          band: tuple[float, float], unit: float, palette) -> None:
        left, right = span
        y0, y1 = band
        gap = 10 * unit
        imgui.push_font(self._font(True), font_px(ACTION, unit))
        try:
            widths = [scene_button_width(action.label, unit=unit, label_size=ACTION.px) for action in buttons]
            x = right - sum(widths) - gap * max(0, len(widths) - 1)
            buttons_left = x
            for action, w in zip(buttons, widths):
                imgui.set_cursor_screen_pos((x, y0))
                if scene_button(f"##ceremony-{action.key}", action.label, size=(w, y1 - y0), unit=unit, kind="tile",
                                label_size=ACTION.px, primary=action is buttons[-1] and action.key != "replay",
                                enabled=action.enabled):
                    action.run()
                if action.tooltip and imgui.is_item_hovered():
                    request_item_tooltip(action.tooltip)
                self.control_rects[action.key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
                x += w + gap
        finally:
            imgui.pop_font()
        size = font_px(BODY, unit)
        words = " · ".join(part for part in (reason, rest) if part)
        if words:
            shown = self._fit(words, size, max(1., buttons_left - 16 * unit - left), heavy=False)
            self._text(dl, shown, size, (left, (y0 + y1 - size) * .5), style.col(palette["muted"]), heavy=False)
