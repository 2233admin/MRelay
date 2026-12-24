"""The task list as a drawer above the composer (chat readability P4).

Long Agent task lists used to live only in a hover card that shrank steps and
cut them to fit the screen. The drawer opens from the activity row above the
composer: one line per step (state icon and a short title), a step opens to
its whole text, the current step opens and scrolls into view, and the text
can be selected and copied. The activity island and the speaker status open
the same drawer. Its open state is remembered by the Agent config.

``short_title`` is pure; ``TaskDrawer`` draws with ImGui.
"""
from __future__ import annotations

from slimgui import imgui

from .selectable_text import SelectablePlainText
from ...gui.app.themes import get_theme
from ...gui.paint import draw_ellipsized_text, draw_smooth_rect_filled
from ...gui.scene_surfaces import scene_button
from ...gui.task_status_text import task_state_text
from ...gui.tooltip import request_item_tooltip
from ... import task_status
from ..visibility.quest import QUEST
from ....i18n import _T
from ....i18n.translations.quest import CONTEXT as QUEST_TCTX

# The run-phase steps' identifier prefix (quest.PHASE_PREFIX).
PHASE_STEP_PREFIX = "phase:"


def drawer_title(steps) -> str:
    """任务清单, or 阶段进度 when the steps are only the run's phases (the model wrote no task list): they are
    where the run is, not the user's tasks."""
    if steps and all(str(getattr(step, "identifier", "")).startswith(PHASE_STEP_PREFIX) for step in steps):
        return _T("Phases")
    return _T("Task list")


# An external agent ended its turn with the step unchecked: amber, "未确认".
AMBER = (1., .72, .27, 1.)


def drawer_heading(steps) -> str:
    """任务清单  2/4 · 还差 2 项 · Codex: the title, the count, what is left unconfirmed and where the list came from."""
    done = sum(step.status == "completed" for step in steps)
    parts = [f"{drawer_title(steps)}  {done}/{len(steps)}"]
    unconfirmed = sum(getattr(step, "status", "") == "unconfirmed" for step in steps)
    if unconfirmed:
        parts.append(_T("{count} left", QUEST_TCTX).format(count=unconfirmed))
    sources = {getattr(step, "source", "") for step in steps}
    if len(sources) == 1 and "" not in sources:
        parts.append(sources.pop())
    return " · ".join(parts)


# Separators after which a step's title ends: the model writes "S1 穿模清零：爪尖…".
_TITLE_SEPARATORS = ("：", ": ", " — ", " - ", "；", "; ")
_TITLE_MAX_CHARS = 28
_DETAIL_MIN_EXTRA = 6
# Of the conversation area, the drawer takes at most this share; longer lists scroll inside it.
MAX_SHARE = .45
STATE_WORDS = {"pending": task_status.QUEUED, "in_progress": task_status.WORKING,
               "completed": task_status.COMPLETED, "cancelled": task_status.CANCELLED,
               "failed": task_status.FAILED}
# How the last task ended, on its folded "上个任务" row.
PREVIOUS_WORDS = {"completed": task_status.COMPLETED, "incomplete": task_status.INCOMPLETE,
                  "interrupted": task_status.INTERRUPTED}


def previous_line(previous: dict) -> str:
    """"上个任务  做几个摩托 · 已中断 0/4": the folded row of the task a new request set aside ("" for none)."""
    steps = [step for step in previous.get("steps", ()) if isinstance(step, dict)] if previous else []
    if not steps:
        return ""
    done = sum(step.get("status") == "completed" for step in steps)
    word = task_state_text(PREVIOUS_WORDS.get(str(previous.get("status", "")), task_status.INCOMPLETE))
    title = " ".join(str(previous.get("title", "")).split())
    rest = " · ".join(part for part in (title, f"{word} {done}/{len(steps)}") if part)
    return f"{_T('Previous task', QUEST_TCTX)}  {rest}"


def short_title(content: str) -> tuple[str, str]:
    """A step's short title and the rest of its text ("" when the title is all of it).

    The title is the text before the first separator when that part is short;
    otherwise the step's first words, up to about 28 characters. The rest is
    shown when the step opens; the whole text is always one click away.
    """
    text = " ".join(str(content or "").split())
    if not text:
        return "", ""
    cut = min((index for index in (text.find(mark) for mark in _TITLE_SEPARATORS) if index > 0), default=-1)
    if 0 < cut <= _TITLE_MAX_CHARS:
        head = text[:cut].rstrip()
        rest = text[cut:].lstrip("：:;；—- ").strip()
        return head, rest
    if len(text) <= _TITLE_MAX_CHARS + _DETAIL_MIN_EXTRA:
        return text, ""
    space = text.rfind(" ", 0, _TITLE_MAX_CHARS + 1)
    head = text[:space] if space > _TITLE_MAX_CHARS // 2 else text[:_TITLE_MAX_CHARS]
    return head.rstrip() + "…", text


def current_index(steps) -> int:
    """The step in progress, else the first pending one, else the last."""
    for wanted in ("in_progress", "pending", "unconfirmed"):
        for index, step in enumerate(steps):
            if step.status == wanted:
                return index
    return max(0, len(steps) - 1)


def _draw_state_mark(dl, center, radius, status, palette) -> None:
    """A step's state as a small drawn mark: done, current, open, cancelled or failed."""
    x, y = center
    u32 = imgui.get_color_u32
    if status == "completed":
        dl.add_circle_filled(center, radius, u32((*palette.success[:3], .9)), 20)
        stroke = max(1.5, radius * .28)
        dl.add_line((x - radius * .45, y + radius * .02), (x - radius * .1, y + radius * .38), u32(palette.bg_base), stroke)
        dl.add_line((x - radius * .1, y + radius * .38), (x + radius * .5, y - radius * .35), u32(palette.bg_base), stroke)
    elif status == "in_progress":
        dl.add_circle(center, radius, u32((*palette.accent[:3], .35)), 20, max(1.5, radius * .3))
        start = imgui.get_time() * 4.0
        dl.path_arc_to(center, radius, start, start + 2.2, 12)
        dl.path_stroke(u32(palette.accent), 0, max(1.5, radius * .3))
    elif status == "failed":
        dl.add_circle_filled(center, radius, u32((*palette.danger[:3], .9)), 20)
        dl.add_line((x, y - radius * .5), (x, y + radius * .1), u32(palette.bg_base), max(1.5, radius * .28))
        dl.add_circle_filled((x, y + radius * .42), radius * .14, u32(palette.bg_base), 8)
    elif status == "unconfirmed":
        # A dashed amber ring: maybe done, maybe not.
        for index in range(8):
            start = index * 6.2832 / 8
            dl.path_arc_to(center, radius, start, start + 6.2832 / 16, 4)
            dl.path_stroke(u32(AMBER), 0, max(1.5, radius * .26))
    elif status == "cancelled":
        dl.add_circle(center, radius, u32(palette.text_muted), 20, max(1.2, radius * .2))
        dl.add_line((x - radius * .45, y), (x + radius * .45, y), u32(palette.text_muted), max(1.2, radius * .2))
    else:
        dl.add_circle(center, radius, u32(palette.text_muted), 20, max(1.2, radius * .2))


def checklist_text(steps) -> str:
    """The whole list as plain text, as "Copy" puts it on the clipboard."""
    marks = {"completed": "[x]", "in_progress": "[>]", "cancelled": "[-]", "failed": "[!]", "unconfirmed": "[?]"}
    return "\n".join(f"{marks.get(step.status, '[ ]')} {index}. {' '.join(step.content.split())}"
                     for index, step in enumerate(steps, 1))


class TaskDrawer:
    """The drawer's state for one panel; the open state is persisted by its owner."""

    def __init__(self) -> None:
        self.open = False
        self.rect: tuple[tuple[float, float], tuple[float, float]] | None = None
        self.control_rects: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        self._session_id = ""
        self._expanded: set[str] = set()
        self._followed = ""
        self._scroll_to = ""
        self._texts: dict[str, SelectablePlainText] = {}
        self._heights: dict[tuple, float] = {}
        # Chats whose task list already opened on its own, so it does not reopen after a close.
        self._auto_opened: set[str] = set()
        # A step to scroll to once (a click on the tracker card), by its key.
        self._reveal_step = ""
        # The task a new request set aside (``Session.previous_task``), set by the owner each frame; its row
        # opens to show its steps.
        self.previous: dict = {}
        self.previous_open = False

    def reset_for(self, session_id: str) -> None:
        """Another chat: forget which steps were opened by hand."""
        if session_id != self._session_id:
            self._session_id = session_id
            self._expanded.clear()
            self._followed = ""
            self._texts.clear()
            self._heights.clear()
            self.previous_open = False

    def auto_open(self, session_id: str, steps, closed_by_user: set[str]) -> bool:
        """Open once when a chat's task list appears; not in a chat where the user closed it.

        Returns True when this call opened the drawer (the owner persists that).
        """
        if self.open or not steps or session_id in closed_by_user or session_id in self._auto_opened:
            return False
        self._auto_opened.add(session_id)
        self.reveal()
        return True

    def reveal(self) -> None:
        """Open the drawer at the current step (the island and the speaker status call this)."""
        self.open = True
        self._followed = ""

    def reveal_step(self, key: str) -> None:
        """Open the drawer scrolled to the step ``key`` (its identifier; the tracker card calls this)."""
        self.reveal()
        self._reveal_step = key

    @staticmethod
    def header_height() -> float:
        return max(30.0, imgui.get_text_line_height() + 12.0)

    @staticmethod
    def row_height() -> float:
        return max(28.0, imgui.get_text_line_height() + 10.0)

    @staticmethod
    def preview_height() -> float:
        return imgui.get_text_line_height() + 4.0

    def _shows_preview(self, step) -> bool:
        """A step not done yet shows one line of its detail without being opened."""
        return step.status not in {"completed", "cancelled"} and bool(self._detail_text(step))

    def content_height(self, steps, width: float) -> float:
        """Header plus every row, with opened steps' detail measured at ``width``."""
        rows = self.header_height() + 12.0
        detail_width = max(40.0, width - 52.0)
        for step in steps:
            rows += self.row_height()
            if self._is_open(step):
                rows += self._detail_view(step).prepare(self._detail_text(step), detail_width) + 6.0
            elif self._shows_preview(step):
                rows += self.preview_height()
        if previous_line(self.previous):
            rows += self.row_height() + 6.0
            if self.previous_open:
                rows += self.row_height() * len(self.previous.get("steps", ()))
        return rows

    def height(self, steps, width: float, available: float) -> float:
        """The drawer's height: all rows, or ``MAX_SHARE`` of ``available`` with a scrollbar."""
        if not self.open or not steps:
            return 0.0
        return min(self.content_height(steps, width), max(self.header_height() * 3, available * MAX_SHARE))

    def _key(self, step) -> str:
        return step.identifier or step.content

    def _is_open(self, step) -> bool:
        return self._key(step) in self._expanded

    @staticmethod
    def _detail_text(step) -> str:
        title, rest = short_title(step.content)
        return rest or (step.content if title.endswith("…") else "") or getattr(step, "note", "")

    def _detail_view(self, step) -> SelectablePlainText:
        key = self._key(step)
        view = self._texts.get(key)
        if view is None:
            view = self._texts[key] = SelectablePlainText()
        return view

    def _follow_current(self, steps) -> None:
        """Open the current step when it changes, and scroll it into view."""
        if not steps:
            return
        current = steps[current_index(steps)]
        key = self._key(current)
        if key != self._followed:
            if self._followed:
                self._expanded.discard(self._followed)
            self._followed = key
            if self._detail_text(current):
                self._expanded.add(key)
            self._scroll_to = key

    def draw(self, app, steps, *, height: float, selection_controller=None, selection_scope=()) -> bool:
        """Draw at the cursor in ``height``; returns True when the user closed it."""
        theme = get_theme()
        palette = theme.palette
        width = max(1.0, imgui.get_content_region_avail()[0])
        origin = tuple(imgui.get_cursor_screen_pos())
        self.rect = (origin, (origin[0] + width, origin[1] + height))
        toggle = self.control_rects.get("toggle")
        self.control_rects.clear()
        if toggle is not None:
            self.control_rects["toggle"] = toggle
        self._follow_current(steps)
        if self._reveal_step:
            self._scroll_to, self._reveal_step = self._reveal_step, ""
        dl = imgui.get_window_draw_list()
        draw_smooth_rect_filled(dl, *self.rect, imgui.get_color_u32(palette.surface_raised),
                                theme.radius.control_inner, target="surfaces")
        closed = False
        header = self.header_height()
        unit = max(.65, imgui.get_font_size() / 20.)
        tile = min(header - 6.0, 28.0 * unit)
        tracking = self._tracking_label(app)
        tracking_w = self._tracking_width(tracking) if tracking else 0.0
        title_right = min(width * .6, width - 2 * tile - 26.0 - tracking_w) if tracking else width * .6
        imgui.push_font(app.font_manager.bold_font, imgui.get_font_size())
        try:
            draw_ellipsized_text(dl, (origin[0] + 12.0, origin[1]), (origin[0] + title_right, origin[1] + header),
                                 drawer_heading(steps), palette.text, (0., .5))
        finally:
            imgui.pop_font()
        if tracking:
            self._draw_tracking(app, dl, tracking, origin, width - 2 * tile - 18.0, header)
        imgui.set_cursor_screen_pos((origin[0] + width - 2 * tile - 10.0, origin[1] + (header - tile) * .5))
        if scene_button("##TaskDrawerCopy", icon="context_menu/clipboard", size=(tile, tile), unit=unit, kind="tile"):
            imgui.set_clipboard_text(checklist_text(steps))
            app.push_success_message(_T("Copied to clipboard"))
        self.control_rects["copy"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Copy the task list"))
        imgui.same_line(spacing=4.0)
        if scene_button("##TaskDrawerClose", icon="material_symbols/expand_more", size=(tile, tile), unit=unit,
                        kind="tile"):
            closed = True
        self.control_rects["close"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Collapse"))
        imgui.set_cursor_screen_pos((origin[0], origin[1] + header))
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (6.0, 4.0))
        try:
            if imgui.begin_child("##TaskDrawerSteps", (width, max(1.0, height - header - 4.0)),
                                 window_flags=imgui.WindowFlags.NO_BACKGROUND):
                self._draw_steps(app, steps, selection_controller, selection_scope)
            imgui.end_child()
        finally:
            imgui.pop_style_var()
        # End exactly ``height`` below the top: ImGui needs an item to grow the
        # window, and the item's spacing is taken out of the drawer's own height.
        spacing = imgui.get_style().item_spacing[1]
        imgui.set_cursor_screen_pos((origin[0], origin[1] + max(0.0, height - spacing)))
        imgui.dummy((0.0, 0.0))
        return closed

    def _tracking_label(self, app) -> str:
        """"Tracking" while the tracker card follows this chat's run, else ""."""
        tracker = app.__dict__.get("quest_tracker")
        state = QUEST.state(self._session_id) if self._session_id else None
        if tracker is None or state is None or not state.live or not tracker.tracks(self._session_id):
            return ""
        return _T("Tracking", QUEST_TCTX)

    @staticmethod
    def _tracking_width(label: str) -> float:
        return imgui.get_text_line_height() * .44 + 8.0 + imgui.calc_text_size(label)[0]

    def _draw_tracking(self, app, dl, label: str, origin: tuple[float, float], right: float, header: float) -> None:
        """"● Tracking" in the header; a click flashes the tracker card."""
        tracker = app.__dict__["quest_tracker"]
        palette = get_theme().palette
        line = imgui.get_text_line_height()
        dot = line * .22
        width = self._tracking_width(label)
        lo = (origin[0] + right - width, origin[1])
        imgui.set_cursor_screen_pos(lo)
        clicked = imgui.invisible_button("##TaskDrawerTracking", (max(1.0, width), header))
        hovered = imgui.is_item_hovered()
        self.control_rects["tracking"] = (lo, (lo[0] + width, lo[1] + header))
        accent = palette.accent
        dl.add_circle_filled((lo[0] + dot, lo[1] + header * .5), dot, imgui.get_color_u32(accent), 12)
        dl.add_text((lo[0] + dot * 2 + 8.0, lo[1] + (header - line) * .5),
                    imgui.get_color_u32(palette.text if hovered else accent), label)
        if hovered:
            request_item_tooltip(_T("Show the tracker card", QUEST_TCTX))
        if clicked:
            tracker.flash(self._session_id)

    def _draw_steps(self, app, steps, selection_controller, selection_scope) -> None:
        palette = get_theme().palette
        width = max(1.0, imgui.get_content_region_avail()[0])
        row = self.row_height()
        line = imgui.get_text_line_height()
        icon_side = min(row - 8.0, line)
        current = current_index(steps)
        for index, step in enumerate(steps):
            key = self._key(step)
            title, _rest = short_title(step.content)
            detail = self._detail_text(step)
            imgui.push_id(key)
            try:
                lo = tuple(imgui.get_cursor_screen_pos())
                clicked = imgui.invisible_button("##step", (width, row))
                hi = (lo[0] + width, lo[1] + row)
                hovered = imgui.is_item_hovered()
                self.control_rects["step:" + str(index)] = (lo, hi)
                dl = imgui.get_window_draw_list()
                if hovered:
                    draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(palette.surface_hovered), 8.0,
                                            target="controls")
                status = step.status
                _draw_state_mark(dl, (lo[0] + 6.0 + icon_side * .5, (lo[1] + hi[1]) * .5), icon_side * .42,
                                 status, palette)
                text_left = lo[0] + 14.0 + icon_side
                word = task_state_text(STATE_WORDS["in_progress"]) if index == current and status == "in_progress" else ""
                word_color = palette.accent
                if status == "unconfirmed":
                    word, word_color = _T("Unconfirmed", QUEST_TCTX), AMBER
                elif getattr(step, "owner", ""):
                    word, word_color = step.owner, palette.text_muted
                word_width = imgui.calc_text_size(word)[0] + 8.0 if word else 0.0
                color = palette.text_muted if status in {"completed", "cancelled"} else palette.text
                truncated = draw_ellipsized_text(dl, (text_left, lo[1]), (hi[0] - 8.0 - word_width, hi[1]),
                                                 f"{index + 1}. {title}", color, (0., .5))
                if word:
                    draw_ellipsized_text(dl, (hi[0] - 8.0 - word_width, lo[1]), (hi[0] - 6.0, hi[1]), word,
                                         word_color, (1., .5))
                if hovered and truncated and not detail:
                    request_item_tooltip(step.content)
                if clicked and detail:
                    if key in self._expanded:
                        self._expanded.discard(key)
                    else:
                        self._expanded.add(key)
                if key == self._scroll_to:
                    imgui.set_scroll_here_y(.35)
                    self._scroll_to = ""
                if key in self._expanded and detail:
                    imgui.set_cursor_screen_pos((text_left, hi[1]))
                    self._detail_view(step).draw(
                        detail, max(40.0, width - (text_left - lo[0]) - 14.0), palette.text_muted,
                        selection_controller=selection_controller,
                        selection_key=(*selection_scope, "task", key))
                    imgui.dummy((0.0, 6.0))
                elif self._shows_preview(step):
                    # One line of the step's detail, visible without opening it.
                    preview_lo = (text_left, hi[1])
                    preview_hi = (lo[0] + width - 8.0, hi[1] + self.preview_height())
                    imgui.set_cursor_screen_pos((lo[0], hi[1]))
                    if imgui.invisible_button("##preview", (width, self.preview_height())):
                        self._expanded.add(key)
                    over = imgui.is_item_hovered()
                    cut = draw_ellipsized_text(dl, preview_lo, (preview_hi[0], preview_hi[1] - 4.0),
                                               " ".join(detail.split()), palette.text_muted, (0., .5))
                    if over and cut:
                        request_item_tooltip(step.content)
            finally:
                imgui.pop_id()
        self._draw_previous(width, row, icon_side)

    def _draw_previous(self, width: float, row: float, icon_side: float) -> None:
        """The last task folded into one dashed row; a click shows its steps, dimmed."""
        line = previous_line(self.previous)
        if not line:
            return
        palette = get_theme().palette
        imgui.dummy((0.0, 6.0))
        lo = tuple(imgui.get_cursor_screen_pos())
        clicked = imgui.invisible_button("##TaskDrawerPrevious", (width, row))
        hi = (lo[0] + width, lo[1] + row)
        hovered = imgui.is_item_hovered()
        self.control_rects["previous"] = (lo, hi)
        dl = imgui.get_window_draw_list()
        edge = imgui.get_color_u32((*palette.text_muted[:3], .45 if not hovered else .8))
        x, y0, y1 = lo[0] + 2.0, lo[1] + 2.0, hi[1] - 2.0
        right = hi[0] - 2.0
        dash, gap = 6.0, 4.0
        position = x
        while position < right:
            end = min(right, position + dash)
            dl.add_line((position, y0), (end, y0), edge, 1.0)
            dl.add_line((position, y1), (end, y1), edge, 1.0)
            position = end + gap
        dl.add_line((x, y0), (x, y1), edge, 1.0)
        dl.add_line((right, y0), (right, y1), edge, 1.0)
        middle = (lo[1] + hi[1]) * .5
        arrow = icon_side * .22
        cx = lo[0] + 6.0 + icon_side * .5
        if self.previous_open:
            dl.add_triangle_filled((cx - arrow, middle - arrow * .5), (cx + arrow, middle - arrow * .5),
                                   (cx, middle + arrow * .6), imgui.get_color_u32(palette.text_muted))
        else:
            dl.add_triangle_filled((cx - arrow * .5, middle - arrow), (cx - arrow * .5, middle + arrow),
                                   (cx + arrow * .6, middle), imgui.get_color_u32(palette.text_muted))
        draw_ellipsized_text(dl, (lo[0] + 14.0 + icon_side, lo[1]), (hi[0] - 8.0, hi[1]), line,
                             palette.text if hovered else palette.text_muted, (0., .5))
        if hovered:
            request_item_tooltip(_T("Hide the previous task", QUEST_TCTX) if self.previous_open
                                 else _T("Show the previous task", QUEST_TCTX))
        if clicked:
            self.previous_open = not self.previous_open
        if not self.previous_open:
            return
        for index, step in enumerate(self.previous.get("steps", ())):
            if not isinstance(step, dict):
                continue
            lo = tuple(imgui.get_cursor_screen_pos())
            imgui.dummy((width, row))
            hi = (lo[0] + width, lo[1] + row)
            status = str(step.get("status", "pending"))
            _draw_state_mark(dl, (lo[0] + 6.0 + icon_side * .5, (lo[1] + hi[1]) * .5), icon_side * .42, status,
                             palette)
            owner = str(step.get("owner", ""))
            owner_width = imgui.calc_text_size(owner)[0] + 8.0 if owner else 0.0
            title, _rest = short_title(str(step.get("content", "")))
            draw_ellipsized_text(dl, (lo[0] + 14.0 + icon_side, lo[1]), (hi[0] - 8.0 - owner_width, hi[1]),
                                 f"{index + 1}. {title}", palette.text_muted, (0., .5))
            if owner:
                draw_ellipsized_text(dl, (hi[0] - 8.0 - owner_width, lo[1]), (hi[0] - 6.0, hi[1]), owner,
                                     palette.text_muted, (1., .5))
