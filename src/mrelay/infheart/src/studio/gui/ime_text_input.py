"""Project-wide text inputs that show the IME composition (pinyin) inline.

The native ImGui editor only receives committed characters, so a composing
string would otherwise appear only in the OS candidate window. These inputs
splice the composition into their display buffer at the caret (display only,
never into the value) and underline it, like the prompt editors do.

``input_text`` / ``input_text_with_hint`` / ``input_text_multiline`` are
drop-in replacements for the ``imgui`` functions of the same name; every
plain text field in the add-on goes through them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

from slimgui import imgui

from ..core.prompt_wrap import visual_line_ranges


Rect = tuple[tuple[float, float], tuple[float, float]]
InputCallback = Callable[[imgui.InputTextCallbackData], int]
NativeInput = Callable[[str, int, "InputCallback | None"], tuple[bool, str]]


class ImeHost(Protocol):
    def ime_preedit_text(self, input_id: int) -> str: ...

    def note_ime_caret(self, input_id: int, cursor_raw: int, preedit: str) -> None: ...

    def publish_ime_preedit_rects(self, rects: Sequence[Rect]) -> None: ...


def char_index(text: str, byte_index: int) -> int:
    return len(text.encode("utf-8")[:max(0, byte_index)].decode("utf-8", errors="ignore"))


def byte_index(text: str, index: int) -> int:
    return len(text[:max(0, index)].encode("utf-8"))


def with_preedit(raw: str, cursor: int, preedit: str) -> str:
    """Display text: the composition sits at the caret and is not part of the value."""
    cursor = max(0, min(cursor, len(raw)))
    return raw[:cursor] + preedit + raw[cursor:]


def display_to_raw(position: int, cursor: int, preedit_len: int) -> int:
    """Map a display index to the value; the composition span collapses onto the caret."""
    if position <= cursor:
        return position
    if position <= cursor + preedit_len:
        return cursor
    return position - preedit_len


def reconcile_edit(raw: str, cursor: int, preedit: str, edited: str) -> tuple[str, int]:
    """Apply a native edit of the display buffer to the value; returns (value, caret)."""
    cursor = max(0, min(cursor, len(raw)))
    display = with_preedit(raw, cursor, preedit)
    if edited == display:
        return raw, cursor
    limit = min(len(display), len(edited))
    prefix = 0
    while prefix < limit and display[prefix] == edited[prefix]:
        prefix += 1
    suffix = 0
    limit -= prefix
    while suffix < limit and display[-(suffix + 1)] == edited[-(suffix + 1)]:
        suffix += 1
    inserted = edited[prefix:len(edited) - suffix]
    start = display_to_raw(prefix, cursor, len(preedit))
    end = max(start, display_to_raw(len(display) - suffix, cursor, len(preedit)))
    value = raw[:start] + inserted + raw[end:]
    return value, start + len(inserted)


@dataclass
class ImeTextInput:
    """One instance per input field: it keeps that field's caret between frames."""

    label: str
    cursor: int = 0
    _value: str = ""
    _preedit: str = ""
    # The composition the native buffer currently holds (it lags by a frame).
    _buffer_preedit: str = ""
    _edited: bool = False
    _rect: Rect = ((0.0, 0.0), (0.0, 0.0))
    _wrap_width: float = 0.0
    # Estimated editor scroll for drop-in inputs (x for one line, y for multiline).
    _scroll: float = 0.0

    def draw(self, app: ImeHost, value: str, size: tuple[float, float],
             flags: int = 0) -> tuple[bool, str]:
        """Draw the input; returns (changed, value). Call ``finish`` after reading the item rect."""
        style = imgui.get_style()
        width = imgui.get_content_region_avail()[0] if size[0] < 0 else size[0]
        # Match InputText's WrapKeepBlanks line index (one FramePadding).
        self._wrap_width = max(1.0, width - style.frame_padding[0] - style.scrollbar_size)
        return self._edit(app, value, flags, lambda text, edit_flags, callback: (
            imgui.input_text_multiline(self.label, text, size, edit_flags, callback)))

    def _edit(self, app: ImeHost, value: str, flags: int, native: NativeInput) -> tuple[bool, str]:
        input_id = imgui.get_id(self.label)
        self.cursor = max(0, min(self.cursor, len(value)))
        self._value = value
        self._edited = False
        self._preedit = app.ime_preedit_text(input_id)
        display = with_preedit(value, self.cursor, self._preedit)
        validated = False
        if flags & imgui.InputTextFlags.READ_ONLY:
            # SlimGUI's read-only callback exposes a borrowed buffer: never rewrite it.
            native(display, flags, None)
        else:
            flags |= imgui.InputTextFlags.CALLBACK_EDIT | imgui.InputTextFlags.CALLBACK_ALWAYS
            validated = native(display, flags, self._callback(display))[0]
        self._rect = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        if imgui.is_item_active():
            app.note_ime_caret(input_id, self.cursor, self._preedit)
        else:
            self._buffer_preedit = ""
        if flags & imgui.InputTextFlags.ENTER_RETURNS_TRUE:
            return validated, self._value
        return self._edited, self._value

    def publish_estimated(self, app: ImeHost, multiline: bool, frame_width: float, flags: int) -> None:
        """Underline the composition without touching LastItem (drop-in inputs).

        The editor scroll is estimated with ImGui's keep-the-caret-visible rule
        instead of sampled from the input's child window, so callers can keep
        reading ``is_item_*`` for the input after the call. The estimate follows
        the caret on every active frame so it is current when composing starts.
        """
        (x0, y0), (x1, y1) = self._rect
        if not multiline and frame_width > 0.0:
            x1 = min(x1, x0 + frame_width)
        style = imgui.get_style()
        pad_x, pad_y = style.frame_padding
        line_height = imgui.get_text_line_height()
        display = with_preedit(self._value, self.cursor, self._preedit)
        end = self.cursor + len(self._preedit)

        def measure(text: str) -> float:
            return imgui.calc_text_size(text)[0]

        if multiline:
            wrap = (max(1.0, x1 - x0 - pad_x - style.scrollbar_size)
                    if flags & imgui.InputTextFlags.WORD_WRAP else math.inf)
            rows = visual_line_ranges(display, wrap, measure)
            caret_row = next((row for row, (lo, hi) in enumerate(rows) if lo <= end <= hi), len(rows) - 1)
            caret_bottom = (caret_row + 1) * line_height
            inner = y1 - y0 - pad_y * 2.0
            if len(rows) * line_height <= inner:
                self._scroll = 0.0
            elif caret_bottom - line_height < self._scroll:
                self._scroll = max(0.0, caret_bottom - line_height)
            elif caret_bottom - inner >= self._scroll:
                self._scroll = caret_bottom - inner
            origin = (x0 + pad_x, y0 + pad_y - self._scroll)
        else:
            wrap = math.inf
            width = x1 - x0
            caret_x = measure(display[:end])
            if caret_x < self._scroll:
                self._scroll = max(0.0, caret_x - width * 0.25)
            elif caret_x - (width - pad_x) >= self._scroll:
                self._scroll = float(math.floor(caret_x - (width - pad_x) + width * 0.25))
            origin = (x0 + pad_x - self._scroll, y0 + pad_y)
        if not self._preedit:
            return
        rects: list[Rect] = []
        for (lo_x, lo_y), (hi_x, hi_y) in preedit_rects(
                display, self.cursor, len(self._preedit), wrap, measure, origin, line_height):
            lo_x, hi_x = max(lo_x, x0), min(hi_x, x1)
            if lo_x < hi_x and lo_y >= y0 - 0.5 and hi_y <= y1 + 0.5:
                rects.append(((lo_x, lo_y), (hi_x, hi_y)))
        app.publish_ime_preedit_rects(rects)

    def finish(self, app: ImeHost) -> None:
        """Underline the composition; samples the editor scroll, so it moves LastItem."""
        if not self._preedit:
            return
        pmin, pmax = self._rect
        scroll_y = 0.0
        if imgui.begin_child(self.label, (max(1.0, pmax[0] - pmin[0]), max(1.0, pmax[1] - pmin[1]))):
            scroll_y = imgui.get_scroll_y()
        imgui.end_child()
        display = with_preedit(self._value, self.cursor, self._preedit)
        app.publish_ime_preedit_rects(preedit_rects(
            display, self.cursor, len(self._preedit), self._wrap_width,
            lambda text: imgui.calc_text_size(text)[0],
            (pmin[0] + imgui.get_style().frame_padding[0], pmin[1] + imgui.get_style().frame_padding[1] - scroll_y),
            imgui.get_text_line_height(),
        ))

    def _callback(self, display: str) -> InputCallback:
        def callback(data: imgui.InputTextCallbackData) -> int:
            if data.event_flag & imgui.InputTextFlags.CALLBACK_EDIT:
                # The edit applies to the buffer drawn last frame, which may
                # still hold a composition that has just been committed.
                self._value, self.cursor = reconcile_edit(self._value, self.cursor, self._buffer_preedit, data.buf)
                self._preedit = self._buffer_preedit = ""
                self._edited = True
                _replace_buffer(data, self._value, self.cursor)
                return 0
            if data.buf != display:
                # The active editor keeps its own buffer; resync it when the
                # composition appears, changes, or ends.
                _replace_buffer(data, display, self.cursor + len(self._preedit))
            self._buffer_preedit = self._preedit
            position = char_index(data.buf, data.cursor_pos)
            self.cursor = display_to_raw(position, self.cursor, len(self._preedit))
            return 0
        return callback


def _replace_buffer(data: imgui.InputTextCallbackData, text: str, caret: int) -> None:
    if data.buf != text:
        data.delete_chars(0, data.buf_text_len)
        data.insert_chars(0, text)
    data.cursor_pos = byte_index(text, caret)
    data.selection_start = data.selection_end = data.cursor_pos


def preedit_rects(display: str, start: int, length: int, wrap_width: float,
                  measure: Callable[[str], float], origin: tuple[float, float],
                  line_height: float) -> tuple[Rect, ...]:
    """Screen rects of the composition span, one per wrapped visual line."""
    if length <= 0:
        return ()
    end = start + length
    rects: list[Rect] = []
    for row, (line_start, line_end) in enumerate(visual_line_ranges(display, wrap_width, measure)):
        lo, hi = max(line_start, start), min(line_end, end)
        if lo >= hi:
            continue
        top = origin[1] + row * line_height
        rects.append(((origin[0] + measure(display[line_start:lo]), top),
                      (origin[0] + measure(display[line_start:hi]), top + line_height)))
    return tuple(rects)


@dataclass
class _Field:
    editor: ImeTextInput
    # The value the caller passed last frame: when it passes the same text
    # again it did not edit the value itself, so the editor's own value wins
    # (this keeps ENTER_RETURNS_TRUE and draft-only callers typing normally).
    caller_value: str


_host: ImeHost | None = None
_fields: dict[int, _Field] = {}


def set_ime_host(host: ImeHost | None) -> None:
    """The app drawing this frame; it reports the composition for drop-in inputs.

    Field state is keyed by ImGui id, which each app already scopes with its own id.
    """
    global _host
    _host = host


def input_text(label: str, text: str, flags: int = 0) -> tuple[bool, str]:
    """``imgui.input_text`` that shows the IME composition inline."""
    return _draw_field(label, text, flags, False, imgui.calc_item_width(), lambda value, edit_flags, callback: (
        imgui.input_text(label, value, edit_flags, callback)))


def input_text_with_hint(label: str, hint: str, text: str, flags: int = 0) -> tuple[bool, str]:
    """``imgui.input_text_with_hint`` that shows the IME composition inline."""
    return _draw_field(label, text, flags, False, imgui.calc_item_width(), lambda value, edit_flags, callback: (
        imgui.input_text_with_hint(label, hint, value, edit_flags, callback)))


def input_text_multiline(label: str, text: str, size: tuple[float, float] = (0.0, 0.0),
                         flags: int = 0) -> tuple[bool, str]:
    """``imgui.input_text_multiline`` that shows the IME composition inline."""
    return _draw_field(label, text, flags, True, 0.0, lambda value, edit_flags, callback: (
        imgui.input_text_multiline(label, value, size, edit_flags, callback)))


def _draw_field(label: str, text: str, flags: int, multiline: bool, frame_width: float,
                native: NativeInput) -> tuple[bool, str]:
    host = _host
    input_id = imgui.get_id(label)
    if (host is None or int(imgui.get_active_id()) != int(input_id)
            or flags & (imgui.InputTextFlags.PASSWORD | imgui.InputTextFlags.READ_ONLY)):
        # Only the focused, visible-text field can compose; idle fields keep no state.
        _fields.pop(input_id, None)
        return native(text, flags, None)
    field = _fields.get(input_id)
    if field is None:
        field = _fields[input_id] = _Field(ImeTextInput(label), text)
        field.editor._value = text
    value = field.editor._value if text == field.caller_value else text
    field.caller_value = text
    result = field.editor._edit(host, value, flags, native)
    field.editor.publish_estimated(host, multiline, frame_width, flags)
    return result
