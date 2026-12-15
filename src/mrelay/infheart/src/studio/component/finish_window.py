"""The finish window (完成 D26): a finished task's one window, low in the stage above the bars already there.

A film strip carries the whole task: its first frame plays the replay (看回放), the works are the frames between,
each with the time it was made, its phase's colour and, when a hero on an external agent made it, that agent's
name; its last frame saves the replay as a video (存成视频, then 回放保存中 42%, then 查看视频). The header says
"任务完成", the task and its time; ✕ wears a ring that runs down over 15 s: the window closes by itself and folds
into the chat's result card. The count waits while the pointer is on the window or the replay is being saved, and
starts again from 15 s once it is saved; 保持 (or dragging the window) stops it until closed or let go.

It opens centred between the side panels with its bottom on the panels' bottom line; the header drags it.

``CeremonyOverlay`` draws it for a finished run (an interrupted run keeps its page); the state lives on the overlay.
"""
from __future__ import annotations

import math
from time import monotonic
from typing import TYPE_CHECKING

from slimgui import imgui

from ..agent.ui import task_style as style
from ..agent.ui.settlement_card import card_rect, film_button
from ..agent.visibility.ceremony import flight, pop
from ..agent.visibility.finish_clock import WINDOW_SECONDS, FinishClock, stat_text, stat_values
from ..gui.camera_director import ease
from ..gui.tooltip import request_item_tooltip
from ..gui.typography import ACTION, BODY, NOTE, TextRole, font_px
from ...i18n import _T
from ...i18n.translations.ceremony import CONTEXT as CEREMONY_TCTX

if TYPE_CHECKING:
    from ..agent.visibility.settlement import Settlement

FOLD_SECONDS = .45
WINDOW_WIDTH = 860.
FRAME_H = 74.
END_W = 122.
WORK_MAX = 210.
MAX_FRAMES = 5
STAMP = TextRole(21., heavy=True)
# The entrance, in seconds from the window's arrival.
STAMP_IN = .35
SWEEP = (.3, 1.1)
SPARKS = 12
FRAMES_AT, FRAMES_STEP = .45, .12
# Kept for the chat card and older callers.
TILE = 66.
MAX_TILES = 4
NUMBERS_AT, NUMBERS_STEP, NUMBERS_FOR = .45, .2, .8
TILES_AT, TILES_STEP = 1., .15


def ease_out(t: float) -> float:
    t = max(0., min(1., t))
    return 1. - (1. - t) ** 3


_LABELS = {"goals": "Goals", "time": "Time", "works": "Works"}


def window_stats(page: Settlement) -> list[tuple[str, str, str, float, float]]:
    """(key, label, kind, value, total) of the three numbers: objectives (done of total), time, works."""
    return [(key, _T(_LABELS[key], CEREMONY_TCTX), kind, value, total) for key, kind, value, total in stat_values(page)]


def countdown_text(clock: FinishClock) -> str:
    return _T("{seconds} s", CEREMONY_TCTX).format(seconds=clock.seconds)


class FinishWindowMixin:
    """The finish window's drawing and clock, mixed into ``CeremonyOverlay``."""

    def _window_reset(self, now: float) -> None:
        self._clock = FinishClock()
        self._clock.reset(now)

    @property
    def _window_closing(self) -> float | None:
        return self._clock.closing

    def _window_clock(self, page: Settlement, now: float) -> str:
        """Run the 15 s count; returns why it waits ("hovered", "saving") or ""."""
        film_key, _label, enabled = film_button(self.app, page.session_id)
        return self._clock.step(now, "saved" if film_key == "film_open" else "saving" if not enabled else "")

    def fold_window(self) -> None:
        """✕: fold into the chat's result card now."""
        if self._page is not None:
            self._clock.fold(monotonic())

    def _window_actions(self, page: Settlement) -> list[tuple[str, str, bool, bool]]:
        """(key, label, enabled, icon) of the window's buttons: 回放, then the replay video's button."""
        if not self._replayable:
            return []
        actions = []
        if self.app.__dict__.get("agent_presence") is not None:
            actions.append(("replay", _T("Replay", CEREMONY_TCTX), True, False))
        if self.app.__dict__.get("director_film") is not None:
            key, label, enabled = film_button(self.app, page.session_id)
            actions.append((key, label, enabled, key == "film_open"))
        return actions

    def _panels_bottom(self, stage, unit: float) -> float:
        """The side panels' bottom line (Agent panel on the left, assets on the right), else the stage's foot."""
        bottoms = []
        for owner, attribute in (("studio_shell", "win_rect"), ("history_panel", "window_rect"),
                                 ("sidebar_panel", "win_rect")):
            panel = self.app.__dict__.get(owner)
            bounds = getattr(panel, attribute, None) if panel is not None else None
            if bounds and getattr(panel, "visible", True) and bounds[2] > 0 and bounds[3] > 0:
                bottoms.append(bounds[1] + bounds[3])
        bottom = max(bottoms) if bottoms else stage.y_max - 14 * unit
        return min(bottom, stage.y_max)

    def _bottom_top(self, stage, cx: float, width: float, height: float, unit: float) -> float:
        """The window's top: its bottom on the side panels' bottom line (over the bars at the stage's foot, which
        show again once it closes), never above the stage."""
        return max(stage.y_min + 8 * unit, self._panels_bottom(stage, unit) - height)

    def _place_dragged(self, stage, box: tuple[float, float, float, float], unit: float) -> tuple[float, float]:
        """The drag offset kept inside the stage (a little may leave it, never the header)."""
        dx, dy = self._page_offset
        width, height = box[2] - box[0], box[3] - box[1]
        margin = 40 * unit
        dx = max(stage.x_min - margin - box[0], min(stage.x_max + margin - width - box[0], dx))
        dy = max(stage.y_min - box[1], min(stage.y_max + margin - height - box[1], dy))
        return dx, dy

    def _draw_window(self, page: Settlement, now: float, unit: float, stage, reduced: bool, snapshot: dict) -> None:
        palette = style.colors()
        fonts = self.app.font_manager
        bold, medium = fonts.bold_font, fonts.medium_font
        waiting = self._window_clock(page, now)
        width = max(1., min(stage.x_max - stage.x_min - 24 * unit, WINDOW_WIDTH * unit))
        metrics = {"pad": 18 * unit, "top": 12 * unit, "bottom": 16 * unit, "head": 34 * unit, "gap": 10 * unit,
                   "strip": 15 * unit, "frame": FRAME_H * unit}
        height = (metrics["top"] + metrics["head"] + metrics["gap"] + metrics["strip"] * 2 + metrics["frame"]
                  + metrics["bottom"])
        stats = window_stats(page)
        loot = self._loot[:MAX_FRAMES]
        actions = self._window_actions(page)
        cx = (stage.x_min + stage.x_max) * .5
        key = (round(stage.x_min), round(stage.y_min), round(stage.x_max), round(stage.y_max), round(height),
               round(self._panels_bottom(stage, unit)))
        if self._page_place is None or self._page_place[0] != key:
            self._page_place = (key, self._bottom_top(stage, cx, width, height, unit))
        age = 9. if reduced else now - self._page_at
        grow = ease(pop(age, 0., .3))
        x0, y0 = cx - width * .5, self._page_place[1] + 24 * unit * (1. - grow)
        dx, dy = self._place_dragged(stage, (x0, y0, x0 + width, y0 + height), unit)
        self._page_offset = (dx, dy)
        x0, y0 = x0 + dx, y0 + dy
        box = (x0, y0, x0 + width, y0 + height)
        alpha = grow
        fold = 0.
        if self._window_closing is not None:
            fold = (now - self._window_closing) / FOLD_SECONDS if not reduced else 1.
            if fold >= 1.:
                self.close_settlement()
                snapshot["page"] = {"variant": page.variant, "key": page.key, "closed": "timeout"}
                return
            anchor = card_rect(page.key)
            rect, alpha = flight(box, anchor, fold)
            box = rect
        rect = self._rect_type(*box)
        self._page_rect = rect
        snapshot["page"] = {"variant": page.variant, "title": page.title, "key": page.key, "age": round(age, 2),
                            "rect": box, "stage": (stage.x_min, stage.y_min, stage.x_max, stage.y_max),
                            "stats": [stat_text(kind, value, total) for _key, _label, kind, value, total in stats],
                            "loot": len(loot), "rendered": sum(1 for item in loot if item.texture),
                            "buttons": [action[0] for action in actions], "left": round(self._clock.left, 2),
                            "waiting": waiting, "folding": round(fold, 3), "window": True, "film": True,
                            "kept": self._clock.kept, "offset": tuple(round(value, 1) for value in self._page_offset),
                            "panels_bottom": round(self._panels_bottom(stage, unit), 1),
                            "marks": [(mark.seconds, mark.phase, mark.agent) for mark in
                                      (page.mark(item.name) for item in loot) if mark is not None]}
        if age < .05 and not imgui.get_io().want_text_input:
            imgui.set_next_window_focus()
        w, h = max(1., box[2] - box[0]), max(1., box[3] - box[1])
        imgui.set_next_window_pos((box[0], box[1]), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((w, h), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        imgui.push_style_var(imgui.StyleVar.ALPHA, max(.01, min(1., alpha)))
        try:
            if imgui.begin("##TaskSettlement", False, self._window_flags):
                self._publish()
                if fold > 0.:
                    self._draw_folding(page, box, unit, palette, bold, alpha)
                else:
                    self._draw_window_body(page, box, age, now, reduced, unit, palette, bold, medium, loot, actions,
                                           metrics)
                self._clock.hovered = imgui.is_window_hovered(imgui.HoveredFlags.CHILD_WINDOWS
                                                              | imgui.HoveredFlags.ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM)
                self.control_rects["page"] = ((box[0], box[1]), (box[2], box[3]))
            else:
                self._clock.hovered = False
            imgui.end()
        finally:
            imgui.pop_style_var(2)

    def _draw_folding(self, page: Settlement, box, unit: float, palette, bold, alpha: float) -> None:
        """On its way into the chat card: a shrinking card with the stamp's words."""
        dl = imgui.get_window_draw_list()
        x0, y0, x1, y1 = box
        dl.add_rect_filled((x0, y0), (x1, y1), style.col(palette["surface"]), 14 * unit)
        word = _T("Task complete", CEREMONY_TCTX)
        size = max(8., min(font_px(STAMP, unit), (y1 - y0) * .4))
        shown = style.fit(bold, size, word, max(1., x1 - x0 - 12 * unit))
        width = style.text_width(bold, size, shown)
        dl.add_text(bold, size, ((x0 + x1 - width) * .5, (y0 + y1 - size) * .5), style.col(palette["text"]), shown)

    def _draw_window_body(self, page: Settlement, box, age: float, now: float, reduced: bool, unit: float, palette,
                          bold, medium, loot, actions, metrics: dict) -> None:
        x0, y0, x1, y1 = box
        rounding = 16 * unit
        pad = metrics["pad"]
        dl = imgui.get_window_draw_list()
        dl.add_rect_filled((x0, y0 + 8 * unit), (x1, y1 + 14 * unit), style.col((0., 0., 0.), .3), rounding + 2 * unit)
        dl.add_rect_filled((x0, y0), (x1, y1), style.col(palette["surface"]), rounding)
        dl.add_rect((x0, y0), (x1, y1), style.col(palette["edge"]), rounding, thickness=max(1., unit))
        if not reduced:
            self._draw_sweep(dl, box, age, rounding)
        head_y, head_h = y0 + metrics["top"], metrics["head"]
        mid = head_y + head_h * .5
        # 任务完成 lands from larger, letter-spaced.
        # The grip: the header drags the window (it is drawn first so the controls on it win their clicks).
        grip_w = 14 * unit
        self._draw_grip(dl, (x0 + pad - 4 * unit, mid), unit, palette)
        stamp_px = font_px(STAMP, unit)
        k = 1. if reduced else ease_out(pop(age, 0., STAMP_IN))
        size = stamp_px * (1. + .5 * (1. - k))
        word = _T("Task complete", CEREMONY_TCTX)
        spacing = size * .18
        widths = [style.text_width(bold, size, char) for char in word]
        left = x0 + pad + grip_w
        tx = left
        for char, char_w in zip(word, widths):
            dl.add_text(bold, size, (tx, mid - size * .55), style.col(palette["text"], k), char)
            tx += char_w + spacing
        stamp_end = left + sum(widths) + spacing * max(0, len(word) - 1)
        if not reduced:
            self._draw_sparks((left + stamp_end) * .5, mid, age, palette, unit)
        # ✕ inside a ring that runs down with the 15 s, the seconds beside it.
        close = 30 * unit
        cx1 = x1 - pad - close
        imgui.set_cursor_screen_pos((cx1, mid - close * .5))
        clicked = imgui.invisible_button("##settlement-close", (close, close))
        hovered = imgui.is_item_hovered()
        center = (cx1 + close * .5, mid)
        dl.add_circle(center, 12 * unit, style.col(palette["edge"]), 32, max(1., 2.4 * unit))
        share = 0. if self._clock.kept else max(0., min(1., self._clock.share))
        if share > 0.:
            start = -math.pi * .5
            dl.path_arc_to(center, 12 * unit, start, start + math.tau * share, 32)
            dl.path_stroke(style.col(palette["accent"]), 0, max(1., 2.4 * unit))
        arm = 4.5 * unit
        ink = style.col(palette["text"] if hovered else palette["muted"])
        dl.add_line((center[0] - arm, center[1] - arm), (center[0] + arm, center[1] + arm), ink, max(1., 1.6 * unit))
        dl.add_line((center[0] - arm, center[1] + arm), (center[0] + arm, center[1] - arm), ink, max(1., 1.6 * unit))
        if hovered:
            request_item_tooltip(_T("Close", CEREMONY_TCTX))
        if clicked:
            self.fold_window()
        self.control_rects["close"] = ((cx1, mid - close * .5), (cx1 + close, mid + close * .5))
        label_px = font_px(NOTE, unit)
        # 保持 / 恢复: keep the window open, or let it close by itself again.
        kept = self._clock.kept
        chip_label = _T("Resume" if kept else "Keep", CEREMONY_TCTX)
        chip_w = style.text_width(bold, label_px, chip_label) + 20 * unit
        chip_h = label_px + 12 * unit
        chip_x = cx1 - 8 * unit - chip_w
        imgui.set_cursor_screen_pos((chip_x, mid - chip_h * .5))
        if imgui.invisible_button("##settlement-keep", (chip_w, chip_h)):
            self._clock.keep(not kept)
            kept = self._clock.kept
        chip_hover = imgui.is_item_hovered()
        if chip_hover:
            imgui.set_mouse_cursor(imgui.MouseCursor.HAND)
            request_item_tooltip(_T("Close by itself again" if kept else "Keep this window open", CEREMONY_TCTX))
        chip_lo, chip_hi = (chip_x, mid - chip_h * .5), (chip_x + chip_w, mid + chip_h * .5)
        if kept:
            dl.add_rect_filled(chip_lo, chip_hi, style.col(palette["chip_hover" if chip_hover else "chip"]), 8 * unit)
            dl.add_rect(chip_lo, chip_hi, style.col(palette["chip_edge"]), 8 * unit, thickness=max(1., unit))
        else:
            dl.add_rect_filled(chip_lo, chip_hi, style.col(palette["raised_hover" if chip_hover else "raised"]),
                               8 * unit)
        dl.add_text(bold, label_px, (chip_x + 10 * unit, mid - label_px * .55), style.col(palette["text"]), chip_label)
        self.control_rects["keep"] = (chip_lo, chip_hi)
        count = _T("Kept open", CEREMONY_TCTX) if kept else countdown_text(self._clock)
        count_w = style.text_width(medium, label_px, count)
        count_x = chip_x - 8 * unit - count_w
        dl.add_text(medium, label_px, (count_x, mid - label_px * .55), style.col(palette["muted"]), count)
        # The rest of the header drags the window (dragging keeps it open).
        drag_lo = (x0 + pad - 10 * unit, head_y)
        drag_w = max(1., count_x - 8 * unit - drag_lo[0])
        imgui.set_cursor_screen_pos(drag_lo)
        imgui.invisible_button("##settlement-drag", (drag_w, head_h))
        if imgui.is_item_hovered() or imgui.is_item_active():
            imgui.set_mouse_cursor(imgui.MouseCursor.RESIZE_ALL)
            if imgui.is_item_hovered() and not imgui.is_item_active():
                request_item_tooltip(_T("Drag to move", CEREMONY_TCTX))
        if imgui.is_item_active():
            delta = imgui.get_io().mouse_delta
            if delta[0] or delta[1]:
                self._page_offset = (self._page_offset[0] + delta[0], self._page_offset[1] + delta[1])
                self._clock.keep()
        self.control_rects["drag"] = (drag_lo, (drag_lo[0] + drag_w, head_y + head_h))
        # The task, its time and how many works, after the stamp.
        sub_px = font_px(BODY, unit)
        parts = [page.title or _T("Task", CEREMONY_TCTX)]
        for _key, _label, kind, value, total in window_stats(page):
            if kind == "time":
                parts.append(stat_text(kind, value, total))
        if page.works:
            parts.append(_T("{count} works", CEREMONY_TCTX).format(count=page.works))
        room = count_x - 16 * unit - (stamp_end + 14 * unit)
        sub = style.fit(medium, sub_px, " · ".join(parts), max(1., room))
        dl.add_text(medium, sub_px, (stamp_end + 14 * unit, mid - sub_px * .55), style.col(palette["muted"]), sub)
        # The film strip.
        strip = (x0 + pad, head_y + head_h + metrics["gap"], x1 - pad,
                 head_y + head_h + metrics["gap"] + metrics["strip"] * 2 + metrics["frame"])
        self._draw_film(dl, page, strip, age, reduced, unit, palette, bold, medium, loot, actions, metrics)

    @staticmethod
    def _draw_grip(dl, center: tuple[float, float], unit: float, palette) -> None:
        """⋮⋮: two columns of three dots."""
        ink = style.col(palette["muted"], .85)
        for column in (-2.5, 2.5):
            for row in (-5., 0., 5.):
                dl.add_circle_filled((center[0] + column * unit, center[1] + row * unit), 1.4 * unit, ink, 8)

    def _draw_film(self, dl, page: Settlement, strip, age: float, reduced: bool, unit: float, palette, bold, medium,
                   loot, actions, metrics: dict) -> None:
        """The strip: sprocket holes along both edges, 看回放 first, the works by when they were made, 存成视频 last."""
        sx0, sy0, sx1, sy1 = strip
        dark = style.mix(palette["surface"], (0., 0., 0.), .5)
        dl.add_rect_filled((sx0, sy0), (sx1, sy1), style.col(dark), 10 * unit)
        hole, step = 9 * unit, 18 * unit
        for hy in (sy0 + 5 * unit, sy1 - 10 * unit):
            hx = sx0 + 12 * unit
            while hx + hole <= sx1 - 12 * unit:
                dl.add_rect_filled((hx, hy), (hx + hole, hy + 5 * unit), style.col(palette["edge"]), unit)
                hx += step
        gap = 6 * unit
        fy0, fy1 = sy0 + metrics["strip"], sy1 - metrics["strip"]
        left, right = sx0 + 10 * unit, sx1 - 10 * unit
        end_w = END_W * unit
        action = {key: (label, enabled, icon) for key, label, enabled, icon in actions}
        film = next(((key, value) for key, value in action.items() if key in ("film", "film_open")), None)
        if "replay" in action:
            self._film_end(dl, "replay", _T("Watch replay", CEREMONY_TCTX), True, (left, fy0, left + end_w, fy1),
                           age, reduced, unit, palette, bold, medium, page, lead=True)
            left += end_w + gap
        if film is not None:
            key, (label, enabled, _icon) = film
            if key == "film" and enabled:
                label = _T("Save as video", CEREMONY_TCTX)
            self._film_end(dl, key, label, enabled, (right - end_w, fy0, right, fy1), age, reduced, unit, palette,
                           bold, medium, page, lead=False)
            right -= end_w + gap
        if not loot:
            return
        count = len(loot)
        frame_w = min(WORK_MAX * unit, (right - left - gap * (count - 1)) / count)
        tones = style.phase_tones()
        for index, item in enumerate(loot):
            fx = left + index * (frame_w + gap)
            t = 1. if reduced else pop(age, FRAMES_AT + FRAMES_STEP * index, .3)
            lift = 0. if reduced else 10 * unit * (1. - ease_out(t))
            lo, hi = (fx, fy0 + lift), (fx + frame_w, fy1 + lift)
            imgui.set_cursor_screen_pos((fx, fy0))
            clicked = imgui.invisible_button(f"##ceremony-loot-{index}", (max(1., frame_w), max(1., fy1 - fy0)))
            hovered = imgui.is_item_hovered()
            if hovered:
                imgui.set_mouse_cursor(imgui.MouseCursor.HAND)
                request_item_tooltip(_T("Frame {name}", CEREMONY_TCTX).format(name=item.name))
            if clicked:
                self.frame(item.name)
            rounding = 6 * unit
            dl.add_rect_filled(lo, hi, style.col(palette["raised"], t), rounding)
            if item.texture:
                aspect = (hi[0] - lo[0]) / max(1., hi[1] - lo[1])
                span = min(1., 1. / aspect) if aspect > 1. else 1.
                across = min(1., aspect) if aspect < 1. else 1.
                dl.add_image_rounded(item.texture, lo, hi, (.5 - across * .5, .5 + span * .5),
                                     (.5 + across * .5, .5 - span * .5), style.col((1., 1., 1.), t), rounding)
            else:
                letter = item.name[:1].upper()
                size = (hi[1] - lo[1]) * .4
                letter_w = style.text_width(bold, size, letter)
                dl.add_text(bold, size, ((lo[0] + hi[0] - letter_w) * .5, (lo[1] + hi[1] - size) * .5),
                            style.col(palette["muted"], t), letter)
            mark = page.mark(item.name)
            if mark is not None:
                dl.add_rect_filled((lo[0], hi[1] - 4 * unit), hi, style.col(tones[min(2, max(0, mark.phase))], t),
                                   rounding, imgui.DrawFlags.ROUND_CORNERS_BOTTOM)
                stamp = f"{int(mark.seconds) // 60}:{int(mark.seconds) % 60:02d}"
                size = font_px(NOTE, unit) * .9
                stamp_w = style.text_width(bold, size, stamp)
                dl.add_rect_filled((lo[0] + 5 * unit, lo[1] + 5 * unit),
                                   (lo[0] + 17 * unit + stamp_w, lo[1] + 9 * unit + size),
                                   style.col((0., 0., 0.), .62 * t), 5 * unit)
                dl.add_text(bold, size, (lo[0] + 11 * unit, lo[1] + 7 * unit), style.col((1., 1., 1.), t), stamp)
                if mark.agent:
                    # Made by a hero on an external agent: its name rides the frame's corner.
                    badge = font_px(NOTE, unit) * .85
                    badge_w = style.text_width(bold, badge, mark.agent) + 12 * unit
                    self._badge(dl, mark.agent, (hi[0] - 6 * unit - badge_w * .5, hi[1] - 14 * unit - badge * .5),
                                badge, unit, t)
            if hovered:
                dl.add_rect(lo, hi, style.col(palette["text"], .8), rounding, thickness=max(1., 1.5 * unit))
            self.control_rects[f"loot:{item.name}"] = ((fx, fy0), (fx + frame_w, fy1))

    def _film_end(self, dl, key: str, label: str, enabled: bool, rect, age: float, reduced: bool, unit: float, palette,
                  bold, medium, page: Settlement, *, lead: bool) -> None:
        """The strip's first frame (▶ 看回放 and the task's length) or its last (⤓ 存成视频, its progress, 查看视频)."""
        x0, y0, x1, y1 = rect
        imgui.set_cursor_screen_pos((x0, y0))
        imgui.begin_disabled(not enabled)
        try:
            clicked = imgui.invisible_button(f"##ceremony-{key}", (max(1., x1 - x0), max(1., y1 - y0)))
            hovered = imgui.is_item_hovered() and enabled
        finally:
            imgui.end_disabled()
        a = 1. if reduced else ease(pop(age, .35, .3))
        rounding = 6 * unit
        if lead:
            fill = style.mix(palette["accent"], (1., 1., 1.), .12) if hovered else palette["accent"]
            dl.add_rect_filled((x0 - 3 * unit, y0 - 3 * unit), (x1 + 3 * unit, y1 + 3 * unit),
                               style.col(palette["accent"], .18 * a), rounding + 3 * unit)
            dl.add_rect_filled((x0, y0), (x1, y1), style.col(fill, a), rounding)
        else:
            dl.add_rect_filled((x0, y0), (x1, y1), style.col(palette["raised_hover" if hovered else "raised"], a),
                               rounding)
            dl.add_rect((x0, y0), (x1, y1), style.col(palette["edge"], a), rounding, thickness=max(1., unit))
        size = font_px(ACTION, unit)
        ink = style.col(palette["text"] if enabled else palette["muted"], a)
        cx = (x0 + x1) * .5
        icon = 16 * unit
        lines = [label]
        if lead and page.seconds > 0:
            lines.append(stat_text("time", page.seconds, 0.))
        total_h = icon + 6 * unit + size * 1.2 + (font_px(NOTE, unit) * 1.2 if len(lines) > 1 else 0.)
        top = (y0 + y1 - total_h) * .5
        if lead or key == "film_open":
            style.play_icon(dl, (cx, top + icon * .5), icon * .85, style.col((1., 1., 1.), a) if lead else ink)
        else:
            style.save_icon(dl, (cx, top + icon * .5), icon, ink, unit)
        shown = style.fit(bold, size, lines[0], x1 - x0 - 10 * unit)
        text_w = style.text_width(bold, size, shown)
        dl.add_text(bold, size, (cx - text_w * .5, top + icon + 6 * unit), style.col((1., 1., 1.), a) if lead else ink,
                    shown)
        if len(lines) > 1:
            small = font_px(NOTE, unit)
            small_w = style.text_width(medium, small, lines[1])
            dl.add_text(medium, small, (cx - small_w * .5, top + icon + 6 * unit + size * 1.2),
                        style.col((1., 1., 1.), .7 * a), lines[1])
        if hovered:
            imgui.set_mouse_cursor(imgui.MouseCursor.HAND)
            tip = {"replay": "Play this task back step by step", "film": "Make a video from the replay",
                   "film_open": "Play the saved replay"}.get(key, "")
            if tip:
                request_item_tooltip(_T(tip, CEREMONY_TCTX))
        if clicked:
            self._run_window_action(page, key)
        self.control_rects[key] = ((x0, y0), (x1, y1))

    def _run_window_action(self, page: Settlement, key: str) -> None:
        if key == "replay":
            self.replay(page.session_id)
        elif key in ("film", "film_open"):
            self.film(page.session_id)

    @staticmethod
    def _draw_sweep(dl, box, age: float, rounding: float) -> None:
        """One light sweeps across the window as it lands."""
        t = pop(age, SWEEP[0], SWEEP[1] - SWEEP[0])
        if t <= 0. or t >= 1.:
            return
        x0, y0, x1, y1 = box
        width = x1 - x0
        band = width * .35
        left = x0 - band + (width + band * 2) * ease(t)
        dl.push_clip_rect((x0, y0), (x1, y1), True)
        white = imgui.get_color_u32((1., 1., 1., .07))
        clear = imgui.get_color_u32((1., 1., 1., 0.))
        dl.add_rect_filled_multi_color((left, y0), (left + band * .5, y1), clear, white, white, clear)
        dl.add_rect_filled_multi_color((left + band * .5, y0), (left + band, y1), white, clear, clear, white)
        dl.pop_clip_rect()

    @staticmethod
    def _draw_sparks(cx: float, cy: float, age: float, palette, unit: float) -> None:
        """A few sparks burst from the stamp as it lands (white, every third in the accent)."""
        t = pop(age, .25, .85)
        if t <= 0. or t >= 1.:
            return
        dl = imgui.get_foreground_draw_list()
        k = ease_out(t)
        for index in range(SPARKS):
            angle = index / SPARKS * math.tau
            reach = (70 + (index % 4) * 18) * unit * k
            point = (cx + math.cos(angle) * reach * 1.6, cy + math.sin(angle) * reach)
            color = palette["accent"] if index % 3 == 0 else (1., 1., 1., 1.)
            dl.add_circle_filled(point, 3 * unit * (1. - t * .5), style.col(color, (1. - t)), 12)


__all__ = ["FOLD_SECONDS", "FinishWindowMixin", "WINDOW_SECONDS", "countdown_text", "window_stats"]
