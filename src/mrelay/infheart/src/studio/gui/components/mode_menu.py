"""The composer's mode menu: one trigger names how the Agent works in this conversation.

Execute and Plan are one choice; Team and Demo are switches, and a row of segments picks a value
(the demo's speed) or steps one ("−" and "+" around the demo's hero count). Rows that belong to a switch (the
demo's speed and hero count) share a ``group``: they sit on a slightly lighter, rounded panel under it. The trigger names the mode and any switch that is on ("Execute · Team · Demo")
and takes the accent when either differs from the default, so the composer's top row stays two
dropdowns wide at every width. The owner builds the rows and applies a clicked row; this control
draws and reports ("key" for a row, "key:value" for a segment). A choice closes the popup; a switch
or a segment keeps it open so the next one can follow. A row with a ``submenu`` (the creation method) shows its value
and a "›": a click, 200 ms of rest, → or Enter open its choices beside the menu (on the left near the viewport's
right edge), ← or Esc close them again, and a choice reports "key:child key".
"""
from __future__ import annotations

from dataclasses import dataclass

from slimgui import imgui

from ..app.themes import Theme, get_theme
from ..app.themes.const import _TRANSPARENT
from ..app.themes.scheme import Color, state
from ..controls import Button, TextButtonStyle, text_button_style
from ..paint import Vec2, draw_centered_icon, draw_smooth_rect_filled
from ..settings_surfaces import draw_settings_selection_rim
from ..tooltip import request_item_tooltip
from ..widgets import mouse_hovering_rect
from .floating_panel import draw_switch
from .menu_trigger import draw_menu_trigger

Rect = tuple[Vec2, Vec2]

# Proportions of the control height inside the popup: its padding, a row's icon and insets,
# the divider's band and the gap between the popup and its trigger.
_PAD = .2
_ROW_INSET = .25
_ROW_ICON = .5
_DIVIDER = .3
_OFFSET = .15
# A row's switch is the floating panels' 32 x 18 switch at this fraction of the control height.
_SWITCH_UNIT = 1 / 42
# The popup is at least this many control heights wide, so short labels still read as a menu.
_MIN_WIDTH = 5.5
# Segments that step a value ("less", "more" around a count) report every click, not only a change.
_STEPS = frozenset({"less", "more"})
# A segment's side padding and height, as fractions of the control height.
_SEGMENT_PAD = .22
_SEGMENT_HEIGHT = .68
# A group's panel: its inset from the popup's rows and its rows' height, as fractions of the control height.
_GROUP_INSET = .12
_GROUP_ROW = .86
# A submenu opens after the pointer rests this long on its row (seconds); resting as long on another row closes it.
_SUBMENU_DELAY = .2
# The gap between a submenu and its menu, and a submenu row's "›": its half height and the room it takes at the
# row's right, as fractions of the control height.
_SUBMENU_GAP = .06
_CHEVRON = .11
_CHEVRON_SPACE = .34


@dataclass(frozen=True)
class ModeMenuItem:
    """A popup row. Without ``switch`` it is a choice, checked while ``selected``; an empty key is a divider."""

    key: str
    label: str = ""
    icon: str = ""
    tip: str = ""
    selected: bool = False
    switch: bool | None = None
    enabled: bool = True
    # A row of segments: (value, label) pairs, the one chosen marked by ``segment``.
    segments: tuple[tuple[str, str], ...] = ()
    segment: str = ""
    # Rows of one group (the demo's speed and hero count under Demo) sit together on a slightly lighter, rounded
    # panel without a stroke, under the switch they belong to.
    group: str = ""
    # Segment values drawn dimmed while not chosen (the hero count's number while Auto is on: kept, not used).
    dimmed: tuple[str, ...] = ()
    # Choices that open beside the menu (the creation method); ``value`` names the one in use before the "›".
    submenu: tuple[ModeMenuItem, ...] = ()
    value: str = ""


@dataclass(frozen=True)
class ModeMenuSpec:
    """The trigger's icon, hover card and look, and the rows its popup offers."""

    icon: str
    items: tuple[ModeMenuItem, ...]
    tip: str = ""
    accent: bool = False
    enabled: bool = True


@dataclass(frozen=True)
class _Visuals:
    theme: Theme
    row: TextButtonStyle
    selected_row: TextButtonStyle
    switch: dict[str, Color]


def menu_size(items: tuple[ModeMenuItem, ...], label_widths: tuple[float, ...], height: float) -> Vec2:
    """Width and height of the popup for these rows, ``label_widths`` measured per row."""
    rows = [item for item in items if item.key]
    dividers = len(items) - len(rows)
    grouped = sum(1 for item in rows if item.group)
    groups = len(_group_runs(items))
    switch = 32 * height * _SWITCH_UNIT
    content = max((width for width in label_widths), default=0.0)
    width = max(_MIN_WIDTH * height,
                (2 * _ROW_INSET + _ROW_ICON + _ROW_INSET + .4) * height + content + switch + 2 * _PAD * height
                + 2 * _GROUP_INSET * height * (groups > 0))
    tall = ((len(rows) - grouped) * height + grouped * float(round(_GROUP_ROW * height))
            + groups * 2 * _GROUP_INSET * height
            + dividers * _DIVIDER * height + 2 * _PAD * height)
    return width, tall


def _group_runs(items: tuple[ModeMenuItem, ...]) -> list[tuple[int, int]]:
    """The (first, last) indexes of each run of rows that share a group."""
    runs: list[tuple[int, int]] = []
    for index, item in enumerate(items):
        if not item.group:
            continue
        if runs and runs[-1][1] == index - 1 and items[index - 1].group == item.group:
            runs[-1] = (runs[-1][0], index)
        else:
            runs.append((index, index))
    return runs


def menu_position(anchor: Rect, size: Vec2, height: float, viewport: Rect) -> Vec2:
    """Above the trigger, aligned to its left edge; below it when the space above is short."""
    (left, top), (_right, bottom) = anchor
    (view_left, view_top), (view_right, view_bottom) = viewport
    x = max(view_left, min(left, view_right - size[0]))
    above = top - _OFFSET * height - size[1]
    if above >= view_top:
        return x, above
    return x, min(bottom + _OFFSET * height, max(view_top, view_bottom - size[1]))


def submenu_position(row: Rect, size: Vec2, height: float, viewport: Rect) -> Vec2:
    """Beside ``row`` (as wide as its menu), its first choice level with it: on the right, or on the left when the
    viewport's right edge is too close."""
    (left, top), (right, _bottom) = row
    (view_left, view_top), (view_right, view_bottom) = viewport
    gap = _SUBMENU_GAP * height
    x = right + gap
    if x + size[0] > view_right:
        x = max(view_left, left - gap - size[0])
    return x, max(view_top, min(top - _PAD * height, view_bottom - size[1]))


def _pressed(*keys: imgui.Key) -> bool:
    return any(imgui.is_key_pressed(key, repeat=False) for key in keys)


class ModeControl:
    """A trigger and its native popup; ``render`` returns the key of the row the user clicked."""

    POPUP = "##AgentModeMenu"
    SUBMENU = "##AgentModeSubmenu"

    def __init__(self) -> None:
        self.trigger_rect: Rect | None = None
        self.popup_rect: Rect | None = None
        self.submenu_rect: Rect | None = None
        self.item_rects: dict[str, Rect] = {}
        self._visuals: _Visuals | None = None
        self._label_font: imgui.Font | None = None
        # The row whose submenu is open, the row under the pointer and since when, and whether the submenu took
        # this frame's Esc (so the menu under it stays open).
        self._submenu = ""
        self._resting: tuple[str, float] = ("", 0.0)
        self._consumed = False

    def _styles(self) -> _Visuals:
        theme = get_theme()
        if self._visuals is not None and self._visuals.theme is theme:
            return self._visuals
        palette = theme.palette
        row_fill = state(_TRANSPARENT, palette.surface_hovered, palette.surface)
        selected_fill = state(palette.surface, palette.surface_hovered)
        if theme.name == "neon":
            selected = theme.controls.buttons.selected.fill
            idle = theme.controls.buttons.default.fill
            row_fill = state(palette.surface, selected.hovered, selected.pressed, idle.disabled)
            selected_fill = selected
        self._visuals = _Visuals(
            theme,
            text_button_style(row_fill, state(palette.text), rounding=theme.radius.control_inner),
            text_button_style(selected_fill, state(palette.text), rounding=theme.radius.control_inner),
            {"accent": palette.accent, "border": palette.border, "text": palette.text},
        )
        return self._visuals

    def render(self, spec: ModeMenuSpec, label: str, width: float, height: float, *,
               label_font: imgui.Font | None = None) -> str:
        """Draw the trigger with ``label`` ("" for its icon alone) and, while open, the popup."""
        self.trigger_rect = None
        self.popup_rect = None
        self.submenu_rect = None
        self.item_rects.clear()
        self._label_font = label_font
        is_open = imgui.is_popup_open(self.POPUP)
        clicked, rect = draw_menu_trigger("##AgentModeTrigger", label, spec.icon, size=(width, height),
                                          accent=spec.accent, opened=is_open, enabled=spec.enabled)
        self.trigger_rect = rect
        if spec.tip and not is_open and imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
            request_item_tooltip(spec.tip)
        if clicked:
            imgui.open_popup(self.POPUP)
        if not (is_open or clicked):
            self._submenu = ""
            return ""
        return self._draw_popup(spec, rect, height)

    def _draw_popup(self, spec: ModeMenuSpec, anchor: Rect, height: float) -> str:
        visuals = self._styles()
        theme = visuals.theme
        # Bold labels can run a little wider than the current font measures them.
        widths = tuple(imgui.calc_text_size(item.label)[0] * 1.06 + segments_width(item, height)
                       for item in spec.items if item.key)
        size = menu_size(spec.items, widths, height)
        viewport = imgui.get_main_viewport()
        lo = tuple(viewport.work_pos)
        view = (lo, (lo[0] + viewport.work_size[0], lo[1] + viewport.work_size[1]))
        imgui.set_next_window_pos(menu_position(anchor, size, height, view), imgui.Cond.ALWAYS)
        imgui.set_next_window_size(size, imgui.Cond.ALWAYS)
        pad = _PAD * height
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.popup)
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (pad, pad))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (0.0, 0.0))
        imgui.push_style_color(imgui.Col.POPUP_BG, theme.controls.dropdown.popup_bg)
        chosen = ""
        try:
            if not imgui.begin_popup(self.POPUP):
                return ""
            try:
                # The trigger can be disabled by a turn that starts while the menu is open.
                if not spec.enabled:
                    imgui.close_current_popup()
                    return ""
                window = tuple(imgui.get_window_pos())
                extent = tuple(imgui.get_window_size())
                self.popup_rect = (window, (window[0] + extent[0], window[1] + extent[1]))
                chosen = self.draw_rows(spec.items, extent[0] - 2 * pad, height)
                row = next((item for item in spec.items if item.key == chosen.split(":", 1)[0]), None)
                if chosen and row is not None and row.switch is None and not row.segments:
                    imgui.close_current_popup()
                elif imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False) and not self._consumed:
                    imgui.close_current_popup()
                return chosen
            finally:
                imgui.end_popup()
        finally:
            imgui.pop_style_color()
            imgui.pop_style_var(4)

    def draw_rows(self, items: tuple[ModeMenuItem, ...], width: float, height: float) -> str:
        """Draw the rows at the cursor, publishing each in ``item_rects``; return a clicked row's key.

        The popup and the gallery's specimen both draw through here.
        """
        chosen = opening = ""
        self._consumed = False
        dl = imgui.get_window_draw_list()
        visuals = self._styles()
        starts = {first: last for first, last in _group_runs(items)}
        inset = _GROUP_INSET * height
        group_end = -1
        for index, item in enumerate(items):
            if index in starts:
                # A group's panel: a slightly lighter, rounded, solid plate without a stroke, behind its rows.
                last = starts[index]
                rows = last - index + 1
                lo = tuple(imgui.get_cursor_screen_pos())
                hi = (lo[0] + width, lo[1] + rows * float(round(_GROUP_ROW * height)) + 2 * inset)
                draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(_group_fill(visuals.theme)),
                                        visuals.theme.radius.control_inner, target="controls")
                imgui.dummy((width, inset))
                group_end = last
            if item.group and index <= group_end:
                lo = tuple(imgui.get_cursor_screen_pos())
                imgui.set_cursor_screen_pos((lo[0] + inset, lo[1]))
                # Whole pixels, so a group's rows meet without a hairline gap.
                tall = float(round(_GROUP_ROW * height))
                if item.segments:
                    chosen = self._draw_segments(item, width - 2 * inset, tall, grouped=True) or chosen
                elif self._draw_row(item, width - 2 * inset, tall):
                    opening, chosen = (item.key, chosen) if item.submenu else (opening, item.key)
                imgui.set_cursor_screen_pos((lo[0], lo[1] + tall))
                imgui.dummy((0., 0.))
                if index == group_end:
                    imgui.dummy((width, inset))
                continue
            if not item.key:
                self._draw_divider(width, height)
                continue
            if item.segments:
                chosen = self._draw_segments(item, width, height) or chosen
            elif self._draw_row(item, width, height):
                opening, chosen = (item.key, chosen) if item.submenu else (opening, item.key)
        if self._submenu or any(item.submenu for item in items):
            chosen = self._follow_submenu(items, opening, height) or chosen
        return chosen

    def _draw_divider(self, width: float, height: float) -> None:
        lo = imgui.get_cursor_screen_pos()
        middle = lo[1] + _DIVIDER * height * .5
        imgui.get_window_draw_list().add_line(
            (lo[0] + _ROW_INSET * height * .5, middle), (lo[0] + width - _ROW_INSET * height * .5, middle),
            imgui.get_color_u32(self._styles().theme.palette.border), max(1.0, height / 30))
        imgui.dummy((width, _DIVIDER * height))

    def _row_under_pointer(self, items: tuple[ModeMenuItem, ...]) -> str:
        """The key of the row under the pointer in this window, also while the submenu above it has the focus."""
        if not imgui.is_window_hovered(imgui.HoveredFlags.ALLOW_WHEN_BLOCKED_BY_POPUP):
            return ""
        for item in items:
            rect = self.item_rects.get(item.key) if item.key else None
            if rect is not None and imgui.is_mouse_hovering_rect(rect[0], rect[1], clip=False):
                return item.key
        return ""

    def _follow_submenu(self, items: tuple[ModeMenuItem, ...], opening: str, height: float) -> str:
        """Open, keep or close the submenu (``opening`` names a row just clicked), then draw it; return
        "key:child key" for a choice in it. Runs in the menu's window, after its rows."""
        rows = {item.key: item for item in items if item.key}
        now = imgui.get_time()
        resting = self._row_under_pointer(items)
        if resting != self._resting[0]:
            self._resting = (resting, now)
        rested = bool(resting) and now - self._resting[1] >= _SUBMENU_DELAY
        if self._submenu and not imgui.is_popup_open(self.SUBMENU):
            self._submenu = ""
        row = rows.get(resting)
        target = opening or self._submenu
        if not opening and row is not None:
            if row.submenu and row.enabled:
                if rested or _pressed(imgui.Key.KEY_RIGHT_ARROW, imgui.Key.KEY_ENTER, imgui.Key.KEY_KEYPAD_ENTER):
                    target = row.key
            elif rested:
                target = ""
        parent = rows.get(target)
        if parent is None or not parent.submenu or not parent.enabled:
            parent = None
        if parent is not None and not self._submenu:
            imgui.open_popup(self.SUBMENU)
        elif parent is None and not self._submenu:
            return ""
        return self._draw_submenu(parent, height)

    def _draw_submenu(self, parent: ModeMenuItem | None, height: float) -> str:
        """The choices of ``parent`` beside its row; ``None`` closes them (from inside, so nothing else closes)."""
        theme = self._styles().theme
        pad = _PAD * height
        flags = imgui.WindowFlags.NO_FOCUS_ON_APPEARING
        if parent is None:
            # One invisible frame: a popup closes from inside it.
            imgui.set_next_window_bg_alpha(0.0)
            if imgui.begin_popup(self.SUBMENU, flags):
                imgui.close_current_popup()
                imgui.end_popup()
            self._submenu = ""
            return ""
        children = parent.submenu
        widths = tuple(imgui.calc_text_size(child.label)[0] * 1.06 + segments_width(child, height)
                       for child in children if child.key)
        size = menu_size(children, widths, height)
        (lo, hi) = self.item_rects[parent.key]
        viewport = imgui.get_main_viewport()
        view_lo = tuple(viewport.work_pos)
        view = (view_lo, (view_lo[0] + viewport.work_size[0], view_lo[1] + viewport.work_size[1]))
        imgui.set_next_window_pos(submenu_position(((lo[0] - pad, lo[1]), (hi[0] + pad, hi[1])), size, height, view),
                                  imgui.Cond.ALWAYS)
        imgui.set_next_window_size(size, imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.popup)
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (pad, pad))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (0.0, 0.0))
        imgui.push_style_color(imgui.Col.POPUP_BG, theme.controls.dropdown.popup_bg)
        chosen = ""
        try:
            if not imgui.begin_popup(self.SUBMENU, flags):
                self._submenu = ""
                return ""
            try:
                self._submenu = parent.key
                window = tuple(imgui.get_window_pos())
                extent = tuple(imgui.get_window_size())
                self.submenu_rect = (window, (window[0] + extent[0], window[1] + extent[1]))
                inner = extent[0] - 2 * pad
                for child in children:
                    key = f"{parent.key}:{child.key}"
                    if not child.key:
                        self._draw_divider(inner, height)
                    elif self._draw_row(child, inner, height, rect_key=key):
                        chosen = key
                if not chosen and _pressed(imgui.Key.KEY_ESCAPE, imgui.Key.KEY_LEFT_ARROW):
                    imgui.close_current_popup()
                    self._submenu = ""
                    self._consumed = True
            finally:
                imgui.end_popup()
        finally:
            imgui.pop_style_color()
            imgui.pop_style_var(4)
        return chosen

    def _draw_segments(self, item: ModeMenuItem, width: float, height: float, *, grouped: bool = False) -> str:
        """A row of choices, such as the demo's speed: the label, then one segment per value. A grouped row (on
        its switch's panel) has a slightly smaller label in the muted text color."""
        visuals = self._styles()
        theme = visuals.theme
        lo = tuple(imgui.get_cursor_screen_pos())
        hi = (lo[0] + width, lo[1] + height)
        self.item_rects[item.key] = (lo, hi)
        dl = imgui.get_window_draw_list()
        color = theme.palette.text if item.enabled else theme.palette.text_disabled
        left = lo[0] + _ROW_INSET * height
        side = _ROW_ICON * height
        if item.icon:
            draw_centered_icon(dl, (left, lo[1]), (left + side, hi[1]), item.icon, (side, side), color)
        font = self._label_font or imgui.get_font()
        size = imgui.get_font_size()
        label_color = (theme.palette.text_muted if item.enabled else theme.palette.text_disabled) if grouped else color
        # A grouped row has no icon of its own: its label lines up with the switch row's label above it.
        label_x = left + side + _ROW_INSET * height - (_GROUP_INSET * height if grouped else 0.)
        dl.add_text(font, size, (label_x, (lo[1] + hi[1] - size) * .5), imgui.get_color_u32(label_color), item.label)
        pad, tall = height * _SEGMENT_PAD, height * _SEGMENT_HEIGHT
        widths = [imgui.calc_text_size(label)[0] + 2 * pad for _value, label in item.segments]
        x = hi[0] - _ROW_INSET * height - sum(widths)
        top = (lo[1] + hi[1] - tall) * .5
        radius = theme.radius.control_inner
        draw_smooth_rect_filled(dl, (x, top), (x + sum(widths), top + tall), imgui.get_color_u32(theme.palette.surface),
                                radius, target="controls")
        chosen = ""
        selected = theme.controls.buttons.selected
        for (value, label), segment_width in zip(item.segments, widths):
            imgui.set_cursor_screen_pos((x, top))
            imgui.begin_disabled(not item.enabled)
            try:
                clicked = imgui.invisible_button(f"##AgentModeSegment_{item.key}_{value}", (segment_width, tall))
                hovered = imgui.is_item_hovered()
            finally:
                imgui.end_disabled()
            segment_lo, segment_hi = (x, top), (x + segment_width, top + tall)
            self.item_rects[f"{item.key}:{value}"] = (segment_lo, segment_hi)
            on = value == item.segment
            if on or (hovered and item.enabled):
                fill = selected.fill.normal if on else theme.palette.surface_hovered
                draw_smooth_rect_filled(dl, segment_lo, segment_hi, imgui.get_color_u32(fill), radius, target="controls")
            ink = (selected.label.normal if on else
                   theme.palette.text_disabled if value in item.dimmed else color)
            text_width = imgui.calc_text_size(label)[0]
            dl.add_text(font, size, (x + (segment_width - text_width) * .5, top + (tall - size) * .5),
                        imgui.get_color_u32(ink), label)
            if clicked and item.enabled and (not on or value in _STEPS):
                chosen = f"{item.key}:{value}"
            x += segment_width
        if item.tip and mouse_hovering_rect(lo, hi):
            request_item_tooltip(item.tip)
        imgui.set_cursor_screen_pos(lo)
        imgui.dummy((width, height))
        return chosen

    def _draw_row(self, item: ModeMenuItem, width: float, height: float, *, rect_key: str = "") -> bool:
        visuals = self._styles()
        theme = visuals.theme
        # A row whose submenu is open stays lit, as a chosen row does.
        opened = bool(item.submenu) and item.key == self._submenu
        style = visuals.selected_row if item.selected or opened else visuals.row
        if not item.enabled:
            imgui.begin_disabled()
        try:
            clicked = Button(style, "##AgentModeRow_" + item.key).size(width, height).sound("switch").render("")
            lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
            self.item_rects[rect_key or item.key] = (lo, hi)
            hovered = imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED)
            dl = imgui.get_window_draw_list()
            if (theme.name == "neon" and item.enabled and not item.selected
                    and (imgui.is_item_hovered() or imgui.is_item_active())):
                draw_settings_selection_rim(dl, lo, hi, radius=theme.radius.control_inner)
            color = theme.palette.text if item.enabled else theme.palette.text_disabled
            left = lo[0] + _ROW_INSET * height
            side = _ROW_ICON * height
            if item.icon:
                draw_centered_icon(dl, (left, lo[1]), (left + side, hi[1]), item.icon, (side, side), color)
            text_x = left + side + _ROW_INSET * height
            size = imgui.get_font_size()
            dl.add_text(self._label_font or imgui.get_font(), size, (text_x, (lo[1] + hi[1] - size) * .5),
                        imgui.get_color_u32(color), item.label)
            right = hi[0] - _ROW_INSET * height
            if item.submenu:
                # The value in use, muted, then a "›".
                ink = imgui.get_color_u32(theme.palette.text_muted if item.enabled else theme.palette.text_disabled)
                middle, half = (lo[1] + hi[1]) * .5, _CHEVRON * height
                point = right - height * .06
                dl.add_polyline(((point - half * .6, middle - half), (point, middle),
                                 (point - half * .6, middle + half)),
                                ink, imgui.DrawFlags.NONE, max(1.5, height / 26))
                if item.value:
                    value_x = right - _CHEVRON_SPACE * height - imgui.calc_text_size(item.value)[0]
                    dl.add_text(imgui.get_font(), size, (value_x, (lo[1] + hi[1] - size) * .5), ink, item.value)
            elif item.switch is not None:
                unit = height * _SWITCH_UNIT
                draw_switch(dl, (right - 32 * unit, (lo[1] + hi[1] - 18 * unit) * .5), item.switch, unit,
                            visuals.switch)
            elif item.selected:
                center = (right - height * .2, (lo[1] + hi[1]) * .5)
                half = height * .13
                dl.add_polyline(((center[0] - half, center[1]), (center[0] - half * .25, center[1] + half * .7),
                                 (center[0] + half, center[1] - half * .7)),
                                imgui.get_color_u32(color), imgui.DrawFlags.NONE, max(2.0, height / 24))
            if hovered and item.tip and not opened:
                request_item_tooltip(item.tip)
            return bool(clicked and item.enabled)
        finally:
            if not item.enabled:
                imgui.end_disabled()


def _group_fill(theme: Theme) -> Color:
    """A group panel's fill: the popup's background lifted a little toward the surface, no stroke."""
    base, lift = theme.controls.dropdown.popup_bg, theme.palette.surface_hovered
    return (base[0] + (lift[0] - base[0]) * .55, base[1] + (lift[1] - base[1]) * .55,
            base[2] + (lift[2] - base[2]) * .55, 1.)


def segments_width(item: ModeMenuItem, height: float) -> float:
    """The width a row's segments, or its submenu's value and "›", take beside its label (0 for other rows)."""
    if item.submenu:
        return imgui.calc_text_size(item.value)[0] + (_CHEVRON_SPACE + .4) * height
    if not item.segments:
        return 0.0
    pad = height * _SEGMENT_PAD
    return sum(imgui.calc_text_size(label)[0] + 2 * pad for _value, label in item.segments) + height * .4


__all__ = ["ModeControl", "ModeMenuItem", "ModeMenuSpec", "menu_position", "menu_size", "segments_width",
           "submenu_position"]
