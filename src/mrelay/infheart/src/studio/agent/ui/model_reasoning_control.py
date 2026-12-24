"""Native composer popup for a model and its actual reasoning capabilities."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Literal

from slimgui import imgui

from ....i18n import _T
from ....i18n.translations.acp_connect import CONTEXT as ACP_CONNECT_TCTX
from ....i18n.translations.model_reasoning import CONTEXT as MODEL_REASONING_TCTX
from ....utils import get_pref
from ...gui import effects_policy
from ...gui.app.style_scopes import push_text_input
from ...gui.app.themes import Theme, get_theme
from ...gui.app.themes.const import _TRANSPARENT
from ...gui.app.themes.scheme import StateColor, state
from ...gui.controls import (
    Button, DropdownItemContext, IconButton, IconButtonStyle, TextButtonStyle,
    icon_button_style, text_button_style,
)
from ...gui.material_symbols import material_icon
from ...gui.panel_resize import draw_resize_edge_highlights
from ...gui.refresh_icon_button import draw_refresh_icon_visual
from ...gui.paint import Vec2, draw_dropdown_arrow, draw_ellipsized_text, draw_smooth_rect_filled
from ...gui.tooltip import request_item_tooltip
from ...gui.widgets import CustomWidgets, mouse_hovering_rect
from .reasoning_gauge import ReasoningGauge, layout
from .reasoning_led import LedLayout, draw_led_cell, led_layout
from ...gui import ime_text_input as ime_input

if TYPE_CHECKING:
    from ...gui.generation_controls import ModelPinOrder
    from ..config import AgentConfig, ModelOption
    from ..sessions.session import Session

Rect = tuple[Vec2, Vec2]
Color = tuple[float, float, float, float]
# Popup motion: the card fades in while rising a few pixels, the two panes
# slide sideways, and the card height eases between them.
_OPEN_SECONDS = .16
_OPEN_RISE = 6.0
_PANE_SECONDS = .14
_PANE_SHIFT = 12.0
_HEIGHT_RATE = 18.0
_MODEL_ROWS_VISIBLE = 7
_MODEL_ROW_SPACING = 2.0
_MIN_MODEL_ROWS = 2
_FIXED_PRESETS = frozenset({"always_on", "kimi_fixed"})
_LEVEL_LABELS = {
    "auto": "Auto", "none": "Direct", "minimal": "Minimal", "low": "Low",
    "medium": "Medium", "high": "High", "xhigh": "Extra high",
    "max": "Maximum", "enabled": "On",
}
_HINTS = (
    "Changes are available after this turn finishes.", "Select a model to configure reasoning.",
    "This model always thinks; its level is fixed.", "This model does not expose adjustable reasoning.",
    "This model exposes one reasoning level.",
    "Uses the saved default for this model; choose a level to override.",
    "Uses automatic reasoning for this conversation.", "Remembered for this model in this conversation.",
    "Direct response without extra reasoning; tools remain available.",
)


def reasoning_label(value: str, names: dict[str, str] | None = None) -> str:
    """Translate presentation only; stored provider enum values stay intact."""
    return _T(_LEVEL_LABELS.get(value, names.get(value, value) if names else value), MODEL_REASONING_TCTX)


Setting = Literal["model", "level", "reset"]
ChooseSetting = Callable[[Setting, str], bool]


@dataclass(frozen=True)
class ModelReasoningChoices:
    """Resolved display values for one conversation. The owner applies the selected wire value."""
    key: str
    name: str
    levels: tuple[str, ...]
    level: str
    hint: str
    follows_default: bool = False
    fixed: bool = False
    automatic: bool = False
    # A local default can be restored only when the owner has an override.
    overridden: bool | None = None
    level_names: dict[str, str] | None = None


@dataclass(frozen=True)
class _Visuals:
    theme: Theme
    trigger: TextButtonStyle
    ghost: IconButtonStyle
    row_hover: Color
    row_selected: Color
    separator: Color


@dataclass(frozen=True)
class ModelGroup:
    """Where a model row is listed: under a collapsible provider header, by its short name."""
    id: str
    title: str
    label: str


@dataclass(frozen=True)
class ModelRow:
    key: str
    label: str
    # Listed under a provider header (indented; its provider's status word is on the header).
    nested: bool = False


@dataclass(frozen=True)
class GroupHeader:
    group: str
    title: str
    keys: tuple[str, ...]
    expanded: bool


def model_list_entries(items: list[tuple[str, str]], groups: dict[str, ModelGroup], pinned: frozenset[str],
                       expanded: frozenset[str], *, searching: bool) -> list[ModelRow | GroupHeader]:
    """Rows in ``items`` order, each provider's rows gathered under one header where its first row was.

    Starred rows and rows without a group stay flat, as does a provider with a single row (it
    keeps its full label). A search shows every matching provider expanded.
    """
    members: dict[str, list[str]] = {}
    for key, _label in items:
        group = groups.get(key)
        if group is not None and key not in pinned:
            members.setdefault(group.id, []).append(key)
    entries: list[ModelRow | GroupHeader] = []
    listed: set[str] = set()
    for key, label in items:
        group = groups.get(key)
        if group is None or key in pinned or len(members[group.id]) < 2:
            entries.append(ModelRow(key, label))
            continue
        if group.id in listed:
            continue
        listed.add(group.id)
        keys = tuple(members[group.id])
        is_open = searching or group.id in expanded
        entries.append(GroupHeader(group.id, group.title, keys, is_open))
        if is_open:
            entries.extend(ModelRow(member, groups[member].label, nested=True) for member in keys)
    return entries


def _ease_out(value: float) -> float:
    t = max(0.0, min(1.0, value))
    return 1.0 - (1.0 - t) ** 3


def _draw_chevron(dl: imgui.DrawList, center: Vec2, size: float, color: Color, *, left: bool = False) -> None:
    cx, cy = center
    dx = size * (-.25 if left else .25)
    dl.add_polyline(((cx - dx, cy - size * .5), (cx + dx, cy), (cx - dx, cy + size * .5)),
                    imgui.get_color_u32(color), imgui.DrawFlags.NONE, max(1.2, size * .16))


def _draw_disclosure(dl: imgui.DrawList, center: Vec2, size: float, color: Color, *, expanded: bool) -> None:
    cx, cy = center
    if not expanded:
        _draw_chevron(dl, center, size, color)
        return
    dy = size * .25
    dl.add_polyline(((cx - size * .5, cy - dy), (cx, cy + dy), (cx + size * .5, cy - dy)),
                    imgui.get_color_u32(color), imgui.DrawFlags.NONE, max(1.2, size * .16))


def _draw_check(dl: imgui.DrawList, center: Vec2, size: float, color: Color) -> None:
    cx, cy = center
    dl.add_polyline(((cx - size * .5, cy), (cx - size * .15, cy + size * .35), (cx + size * .5, cy - size * .35)),
                    imgui.get_color_u32(color), imgui.DrawFlags.NONE, max(1.4, size * .18))


class ModelReasoningControl:
    """One compact popup: the reasoning pane, and a model list that slides in over it."""

    def __init__(
        self,
        model_overlay: Callable[[DropdownItemContext], None] | None = None,
        model_pins: ModelPinOrder | None = None,
        add_provider: Callable[[], None] | None = None,
        saved_size: tuple[float, float] = (0.0, 0.0),
        store_size: Callable[[float, float], None] | None = None,
        saved_expanded: tuple[str, ...] = (),
        store_expanded: Callable[[tuple[str, ...]], None] | None = None,
    ) -> None:
        self.trigger_rect: Rect | None = None
        # Opens the custom-provider flow from the model list header; None hides the entry.
        self._add_provider = add_provider
        self.rects: dict[str, Rect] = {}
        # A hover note per model row (an external agent says whose account it uses); set by the owner.
        self.notes: dict[str, str] = {}
        # A status word at a row's end (an external agent's 已连接 / 未安装 …); with an action it is a button.
        self.badges: dict[str, tuple[str, Color, Callable[[], bool] | None]] = {}
        # The provider each model row is listed under; rows without one stay flat. Set by the owner.
        self.groups: dict[str, ModelGroup] = {}
        # Only groups with a catalogue action have a refresh button. None keeps its space while busy.
        self.group_refresh: dict[str, Callable[[], bool] | None] = {}
        # Called when the popup opens, and by the model list's re-check button (shown when set).
        self.on_popup_open: Callable[[], None] | None = None
        self.on_recheck: Callable[[], None] | None = None
        self._visuals: _Visuals | None = None
        self._metric_font: imgui.Font | None = None
        self._metric_key: tuple = ()
        self._hint_height = 0.0
        self._title_width = 0.0
        self._preview_font: imgui.Font | None = None
        # (preview, suffix, font size, then the widths of the preview, the suffix, "Default" and
        # "Default · ") of the trigger label.
        self._preview_metric: tuple[str, str, float, float, float, float, float] = ("", "", 0.0, 0.0, 0.0, 0.0, 0.0)
        self._level_font: imgui.Font | None = None
        self._level_metric: tuple = ()
        self._level_widths: tuple[float, ...] = ()
        self._level_names: dict[str, str] | None = None
        self._display_style = "ENERGY"
        self._led_focus: int | None = None
        self._led_context: tuple[str, tuple[str, ...]] | None = None
        # Popup state; reset whenever the popup is closed.
        self._pane = "effort"
        self._pane_at = -1.0
        self._pane_dir = 1.0
        self._opened_at: float | None = None
        self._popup_above: bool | None = None
        self._height = 0.0
        self._last_time = 0.0
        self._scroll_to_selected = False
        self._model_overlay = model_overlay
        self._gauge = ReasoningGauge()
        self._model_pins = model_pins
        self._pinned_items: tuple[list[tuple[str, str]], tuple[str, ...], list[tuple[str, str]]] | None = None
        # Model search; cleared whenever the model list is left.
        self._search_open = False
        self._search_text = ""
        self._search_focus = False
        self._scroll_top = False
        self._filtered: tuple[list[tuple[str, str]], str, list[tuple[str, str]]] | None = None
        # A size the user dragged the card to; kept across openings and, through
        # ``store_size`` (called when a drag ends), across sessions. 0 = not set.
        self._user_width: float | None = saved_size[0] if saved_size[0] > 0.0 else None
        self._user_list_h: float | None = saved_size[1] if saved_size[1] > 0.0 else None
        self._store_size = store_size
        self._layout_size = (0.0, 0.0)
        self._resize_anchor: tuple[Vec2, float, float] | None = None
        # Provider groups the user expanded, kept across sessions through ``store_expanded``;
        # the current model's group also opens (for this popup only) when the list slides in.
        self._expanded: set[str] = set(saved_expanded)
        self._store_expanded = store_expanded
        self._revealed: set[str] = set()
        self._reveal_current = False
        self._entries: tuple[tuple, list[ModelRow | GroupHeader]] | None = None

    def _ordered_items(self, items: list[tuple[str, str]]) -> list[tuple[str, str]]:
        pins = self._model_pins
        if pins is None:
            return items
        pinned = pins.pinned()
        cached = self._pinned_items
        if cached is not None and cached[0] is items and cached[1] == pinned:
            return cached[2]
        ordered = pins.order_items(items)
        self._pinned_items = (items, pinned, ordered)
        return ordered

    def _filtered_items(self, items: list[tuple[str, str]]) -> list[tuple[str, str]]:
        query = self._search_text.strip().casefold() if self._search_open else ""
        if not query:
            return items
        cached = self._filtered
        if cached is not None and cached[0] is items and cached[1] == query:
            return cached[2]
        tokens = query.split()
        matched = [(key, label) for key, label in items
                   if all(token in (label + " " + key).casefold() for token in tokens)]
        self._filtered = (items, query, matched)
        return matched

    def _list_entries(self, items: list[tuple[str, str]], current: str) -> list[ModelRow | GroupHeader]:
        if self._reveal_current:
            self._reveal_current = False
            group = self.groups.get(current)
            if group is not None:
                self._revealed.add(group.id)
        pins = self._model_pins
        pinned = frozenset(pins.pinned()) if pins is not None else frozenset()
        expanded = frozenset(self._expanded | self._revealed)
        searching = bool(self._search_text.strip()) and self._search_open
        signature = (items, self.groups, pinned, expanded, searching)
        cached = self._entries
        if (cached is not None and cached[0][0] is items and cached[0][1] is self.groups
                and cached[0][2:] == signature[2:]):
            return cached[1]
        entries = model_list_entries(items, self.groups, pinned, expanded, searching=searching)
        self._entries = (signature, entries)
        return entries

    def _toggle_group(self, group: str, expanded: bool) -> None:
        if expanded:
            self._expanded.discard(group)
            self._revealed.discard(group)
        else:
            self._expanded.add(group)
        if self._store_expanded is not None:
            self._store_expanded(tuple(sorted(self._expanded)))

    def _close_search(self) -> None:
        self._search_open = self._search_focus = self._scroll_top = False
        self._search_text = ""
        self._filtered = None

    def _styles(self) -> _Visuals:
        theme = get_theme()
        if self._visuals is not None and self._visuals.theme is theme:
            return self._visuals
        palette = theme.palette
        def blend(first: tuple[float, ...], second: tuple[float, ...], amount: float) -> tuple[float, float, float, float]:
            return (first[0] * (1 - amount) + second[0] * amount,
                    first[1] * (1 - amount) + second[1] * amount,
                    first[2] * (1 - amount) + second[2] * amount, 1.0)
        self._visuals = _Visuals(
            theme,
            text_button_style(theme.skins.segment.default.fill, state(theme.palette.text),
                              rounding=theme.radius.control_inner),
            icon_button_style(state(_TRANSPARENT, blend(palette.surface, palette.text, .08),
                                    blend(palette.surface, palette.text, .12)),
                              state(palette.text_muted, palette.text, palette.text, palette.text_muted),
                              rounding=theme.radius.control_inner),
            blend(palette.surface, palette.text, .08),
            blend(palette.surface, palette.text, .12),
            blend(palette.surface, palette.text, .14),
        )
        return self._visuals

    def _set_display_style(self, style: str) -> None:
        resolved = "LED" if style == "LED" else "ENERGY"
        if resolved != self._display_style:
            self._display_style = resolved
            self._gauge.reset()
            self._led_focus = None
            self._led_context = None

    def _level_labels(self, levels: tuple[str, ...]) -> tuple[str, ...]:
        labels = tuple(reasoning_label(level, self._level_names) for level in levels)
        font, fs = imgui.get_font(), imgui.get_font_size()
        metric = (fs, labels)
        if self._level_font is not font or self._level_metric != metric:
            self._level_font, self._level_metric = font, metric
            self._level_widths = tuple(imgui.calc_text_size(label)[0] for label in labels)
        return labels

    def _led_geometry(self, start: Vec2, width: float, levels: tuple[str, ...]) -> LedLayout:
        self._level_labels(levels)
        fs = imgui.get_font_size()
        return led_layout(start, width, fs, len(levels),
                          max(self._level_widths, default=0.0) + fs * 1.5)

    def _measure(self, width: float, hint: str = "") -> None:
        font, size = imgui.get_font(), imgui.get_font_size()
        title = _T("Reasoning level", MODEL_REASONING_TCTX)
        hints = (*(_T(message, MODEL_REASONING_TCTX) for message in _HINTS), hint)
        key = (size, width, title, hints)
        if self._metric_font is font and self._metric_key == key:
            return
        self._metric_font, self._metric_key = font, key
        self._hint_height = max(imgui.calc_text_size(message, wrap_width=width)[1] for message in hints)
        self._title_width = imgui.calc_text_size(title)[0]

    def _draw_model_overlay(self, item: DropdownItemContext) -> None:
        x, y = item.position
        w, h = item.size
        self.rects["model:" + (str(item.value) or "default")] = ((x, y), (x + w, y + h))
        if self._model_overlay is not None:
            self._model_overlay(item)

    @staticmethod
    def _selection(session: Session, model: ModelOption | None, config: AgentConfig) -> str:
        if model is None:
            return ""
        if model.reasoning_levels:
            return config.genesis_reasoning_level(session, model)
        return "enabled" if model.reasoning_preset in _FIXED_PRESETS else ""

    @staticmethod
    def _hint(model: ModelOption | None, selected: str, running: bool, *, inherited: bool = False) -> str:
        if running:
            return _T("Changes are available after this turn finishes.", MODEL_REASONING_TCTX)
        if model is None:
            return _T("Select a model to configure reasoning.", MODEL_REASONING_TCTX)
        if not model.reasoning_levels:
            return _T("This model always thinks; its level is fixed." if model.reasoning_preset in _FIXED_PRESETS
                      else "This model does not expose adjustable reasoning.", MODEL_REASONING_TCTX)
        if len(model.reasoning_levels) == 1:
            return _T("This model exposes one reasoning level.", MODEL_REASONING_TCTX)
        if inherited:
            return _T("Uses the saved default for this model; choose a level to override.", MODEL_REASONING_TCTX)
        if selected == "none":
            return _T("Direct response without extra reasoning; tools remain available.", MODEL_REASONING_TCTX)
        return _T("Uses automatic reasoning for this conversation." if selected == "auto"
                  else "Remembered for this model in this conversation.", MODEL_REASONING_TCTX)

    def minimum_width(self, session: Session, config: AgentConfig, height: float) -> float:
        """The narrowest trigger that shows "Default" (or two glyphs of the name) and the level whole.

        The composer wraps its footer below this, instead of cutting the level to "…".
        """
        model = config.resolve_model(session.model_key or config.default_model_key)
        selected = self._selection(session, model, config)
        lead = (_T("Default") if not session.model_key
                else "".join((model.label if model is not None else "")[:2]) or _T("Default"))
        return self.trigger_width(lead, reasoning_label(selected) if selected else "", height)

    @staticmethod
    def trigger_width(lead: str, level: str, height: float) -> float:
        suffix = " · " + level if level else ""
        text = imgui.calc_text_size(lead)[0] + imgui.calc_text_size(suffix)[0]
        # The label starts a quarter of the height in and the arrow takes the last 0.8 of it.
        return text + height * 1.05 + 2.0

    def render(self, session: Session, config: AgentConfig, items: list[tuple[str, str]],
               labels: dict[str, str], width: float, height: float, *, running: bool = False,
               on_external: Callable[[str], bool] | None = None) -> bool:
        """The built-in Agent's model and reasoning; a row of ``on_external``'s kind ("acp/…") goes to it."""
        model = config.resolve_model(session.model_key or config.default_model_key)
        selected = self._selection(session, model, config)
        key = session.model_key or config.default_model_key
        levels = model.reasoning_levels if model is not None else ()
        overridden = session.has_reasoning_override(model.key) if model is not None and levels else False
        choices = ModelReasoningChoices(key, model.label if model else labels.get(key, key or _T("No model configured")),
            levels, selected, self._hint(model, selected, running, inherited=not overridden),
            follows_default=not session.model_key, fixed=model is not None and model.reasoning_preset in _FIXED_PRESETS,
            automatic=True, overridden=overridden)

        def choose(setting: Setting, value: str) -> bool:
            if setting == "model" and on_external is not None and value.startswith("acp/"):
                return on_external(value)
            if session.claim_write():
                return False
            if setting == "model":
                if session.model_key == value:
                    return False
                session.model_key = value
                session.mark_updated()
                return True
            if model is None:
                return False
            if setting == "reset":
                return session.reset_reasoning_level(model.key)
            return session.set_reasoning_level(model.key, value, levels)

        return self.render_choices(session.id, choices, items, labels, width, height, choose, running=running)

    def render_choices(self, session_id: str, choices: ModelReasoningChoices, items: list[tuple[str, str]],
                       labels: dict[str, str], width: float, height: float, choose: ChooseSetting, *,
                       running: bool = False, on_open: Callable[[], None] | None = None) -> bool:
        self.rects.clear()
        self._level_names = choices.level_names
        visuals = self._styles()
        full_name = labels.get(choices.key, choices.name)
        preview = choices.name
        if choices.follows_default:
            preview = _T("Default") + " · " + preview
        suffix = " · " + reasoning_label(choices.level, choices.level_names) if choices.level else ""
        font, font_size = imgui.get_font(), imgui.get_font_size()
        if self._preview_font is not font or self._preview_metric[:3] != (preview, suffix, font_size):
            self._preview_font = font
            self._preview_metric = (preview, suffix, font_size, imgui.calc_text_size(preview)[0],
                                    imgui.calc_text_size(suffix)[0], imgui.calc_text_size(_T("Default"))[0],
                                    imgui.calc_text_size(_T("Default") + " · ")[0])
        preview_w, suffix_full, default_w, prefix_w = self._preview_metric[3:]
        imgui.push_id(session_id)
        try:
            popup_id = "##AgentModelControl"
            opened = imgui.is_popup_open(popup_id)
            clicked = (Button(visuals.trigger, "##AgentModelControlTrigger")
                       .size(width, height).sound("model_select").render(""))
            self.trigger_rect = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            lo, hi = self.trigger_rect
            dl = imgui.get_window_draw_list()
            text_lo, text_hi = (lo[0] + height * .25, lo[1]), (hi[0] - height * .8, hi[1])
            text_w = max(0.0, text_hi[0] - text_lo[0])
            # The reasoning level is interface text and stays whole while the
            # model's name keeps two glyphs; the name ellipsizes first.
            suffix_w = min(suffix_full, max(text_w * .48, text_w - font_size * 2.0))
            if choices.follows_default and preview_w + suffix_full > text_w:
                # A narrow trigger keeps "Default" and the reasoning level whole. The model's name
                # gets what is left and leaves when that is under two glyphs; the tooltip and the
                # popup still name it.
                suffix_w = min(suffix_full, max(0.0, text_w - default_w))
                if text_w - suffix_w - prefix_w < font_size * 2.0:
                    preview = _T("Default")
            name_hi = (text_hi[0] - suffix_w, hi[1])
            truncated = draw_ellipsized_text(dl, text_lo, name_hi, preview, visuals.theme.palette.text)
            if suffix:
                truncated = draw_ellipsized_text(dl, (name_hi[0], lo[1]), text_hi, suffix,
                                                visuals.theme.palette.text_muted, align=(1.0, .5)) or truncated
            if imgui.is_item_hovered():
                shortened = truncated or preview == _T("Default")
                request_item_tooltip(full_name + suffix if shortened else _T("Model and reasoning", MODEL_REASONING_TCTX))
            draw_dropdown_arrow(dl, (hi[0] - height * .65, lo[1]),
                                (hi[0] - height * .2, hi[1]), visuals.theme.palette.text_muted,
                                expanded=opened or clicked)
            if clicked:
                imgui.open_popup(popup_id)
                if on_open is not None and not running:
                    on_open()
                if self.on_popup_open is not None:
                    self.on_popup_open()
            if not opened:
                self._reset_popup()
            if not opened and not clicked:
                self._gauge.reset()
                return False
            return self._draw_popup(popup_id, session_id, choices, items, labels, height, running, choose)
        finally:
            imgui.pop_id()

    def _reset_popup(self) -> None:
        self._pane, self._pane_at, self._pane_dir = "effort", -1.0, 1.0
        self._opened_at = self._popup_above = None
        self._height = 0.0
        self._scroll_to_selected = False
        self._resize_anchor = None
        self._revealed.clear()
        self._reveal_current = False
        self._close_search()

    def _show_pane(self, pane: str, now: float) -> None:
        if pane == self._pane:
            return
        self._pane, self._pane_at = pane, now
        self._pane_dir = 1.0 if pane == "models" else -1.0
        self._scroll_to_selected = self._reveal_current = pane == "models"
        self._close_search()

    def _gauge_height(self, width: float, levels: tuple[str, ...]) -> float:
        if self._display_style == "LED" and len(levels) > 1:
            return self._led_geometry((0.0, 0.0), width, levels).height
        return layout((0.0, 0.0), width, imgui.get_font_size()).height

    def _draw_popup(self, popup_id: str, session_id: str, choices: ModelReasoningChoices,
                    items: list[tuple[str, str]], labels: dict[str, str],
                    control_height: float, running: bool, choose: ChooseSetting) -> bool:
        visuals = self._styles()
        self._set_display_style(get_pref().genesis_reasoning_display_style)
        theme = visuals.theme
        fs = imgui.get_font_size()
        pad, gap = max(8.0, fs * .6), max(5.0, fs * .4)
        vp = imgui.get_main_viewport()
        width = max(264.0, fs * 19.5) if self._user_width is None else max(fs * 13.0, self._user_width)
        width = min(width, max(1.0, vp.work_size[0] - pad * 2))
        inner_w = max(1.0, width - pad * 2)
        row_h = max(fs * 1.7, min(control_height, fs * 2.1))
        self._measure(inner_w, choices.hint)
        levels = choices.levels
        ordered = self._ordered_items(items)
        effort_h = row_h * 2 + gap * 5 + 1.0 + self._gauge_height(inner_w, levels) + self._hint_height
        visible_rows = max(1, min(len(ordered), _MODEL_ROWS_VISIBLE))
        list_h = visible_rows * row_h + (visible_rows - 1) * _MODEL_ROW_SPACING
        max_h = max(1.0, vp.work_size[1] - pad * 2)
        if self._user_list_h is not None:
            list_cap = max(row_h, max_h - pad * 2 - row_h - gap)
            list_min = _MIN_MODEL_ROWS * row_h + (_MIN_MODEL_ROWS - 1) * _MODEL_ROW_SPACING
            list_h = max(min(list_min, list_cap), min(self._user_list_h, list_cap))
        self._layout_size = (width, list_h)
        models_h = row_h + gap + list_h
        content_h = effort_h if self._pane == "effort" else models_h
        target = min(content_h + pad * 2, max_h)

        now = effects_policy.animation_time(imgui.get_time())
        reduced = effects_policy.reduced_motion()
        if self._opened_at is None:
            self._opened_at = now
        dt = max(0.0, min(.1, now - self._last_time))
        self._last_time = now
        if reduced or self._height <= 0.0 or self._resize_anchor is not None:
            self._height = target
        else:
            self._height += (target - self._height) * (1.0 - math.exp(-dt * _HEIGHT_RATE))
            if abs(target - self._height) < .5:
                self._height = target
        height = self._height
        opening = 1.0 if reduced else _ease_out((now - self._opened_at) / _OPEN_SECONDS)
        sliding = 1.0 if reduced else _ease_out((now - self._pane_at) / _PANE_SECONDS)

        lo, hi = self.trigger_rect
        wx, wy = vp.work_pos
        if self._popup_above is None:
            # Decided once per opening so the card never jumps sides while its height eases.
            self._popup_above = lo[1] - gap - max(effort_h, models_h) - pad * 2 >= wy + pad
        x = max(wx + pad, min(lo[0], wx + vp.work_size[0] - width - pad))
        y = lo[1] - gap - height if self._popup_above else hi[1] + gap
        y = max(wy + pad, min(y, wy + vp.work_size[1] - height - pad))
        y += (1.0 - opening) * _OPEN_RISE * (1.0 if self._popup_above else -1.0)
        imgui.set_next_window_pos((x, y))
        imgui.set_next_window_size((width, height))
        stroke = theme.controls.dropdown.popup_stroke
        border = stroke.outer
        if isinstance(border, StateColor):
            border = border.normal
        base_alpha = imgui.get_style().alpha
        imgui.push_style_var(imgui.StyleVar.ALPHA, base_alpha * (.15 + .85 * opening))
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.popup)
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, stroke.thickness if border else 0.0)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (pad, pad))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (gap, 0.0))
        imgui.push_style_color(imgui.Col.POPUP_BG, theme.controls.dropdown.popup_bg)
        imgui.push_style_color(imgui.Col.BORDER, border or _TRANSPARENT)
        try:
            if not imgui.begin_popup(popup_id, imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE):
                self._gauge.reset()
                return False
            try:
                # Blender leaves keyboard navigation disabled globally. An
                # open settings popup still owns arrows/Escape after a mouse
                # release; otherwise they leak into timeline/viewport tools.
                imgui.set_next_frame_want_capture_keyboard(True)
                if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                    if self._pane == "models" and self._search_open:
                        self._close_search()
                    elif self._pane == "models":
                        self._show_pane("effort", now)
                    else:
                        imgui.close_current_popup()
                        self._gauge.reset()
                        return False
                pos, size = imgui.get_window_pos(), imgui.get_window_size()
                self.rects["popup"] = (tuple(pos), (pos[0] + size[0], pos[1] + size[1]))
                # Submitted before the panes so the edges win the hover over rows near them.
                self._draw_resize_handles(tuple(pos), tuple(size), pad, vertical=self._pane == "models")
                content_h = effort_h if self._pane == "effort" else models_h
                top = pos[1] + pad
                if self._popup_above and content_h + pad * 2 <= max_h:
                    # Bottom-aligned above the trigger: the model row stays put while the height eases.
                    top = pos[1] + size[1] - pad - content_h
                shift = (1.0 - sliding) * _PANE_SHIFT * self._pane_dir
                imgui.push_style_var(imgui.StyleVar.ALPHA, base_alpha * (.15 + .85 * opening) * (.25 + .75 * sliding))
                try:
                    origin = (pos[0] + pad + shift, top)
                    if self._pane == "models":
                        selected = "" if choices.follows_default else choices.key
                        return self._draw_models_pane(selected, ordered, origin, inner_w, row_h, gap, list_h,
                                                      now=now, running=running, choose=choose)
                    return self._draw_effort_pane(session_id, choices, labels, origin, inner_w, row_h, gap,
                                                  now=now, running=running, has_models=bool(items), choose=choose)
                finally:
                    imgui.pop_style_var()
            finally:
                imgui.end_popup()
        finally:
            imgui.pop_style_color(2)
            imgui.pop_style_var(5)

    def _draw_effort_pane(self, session_id: str, choices: ModelReasoningChoices,
                          labels: dict[str, str], origin: Vec2, width: float, row_h: float, gap: float,
                          *, now: float, running: bool, has_models: bool, choose: ChooseSetting) -> bool:
        visuals = self._styles()
        palette = visuals.theme.palette
        fs = imgui.get_font_size()
        x, top = origin
        imgui.set_cursor_screen_pos(origin)
        imgui.begin_disabled(running)
        try:
            changed = self._draw_reasoning(session_id, choices, row_h, gap, choose=choose, running=running, width=width)
        finally:
            imgui.end_disabled()
        hint_top = top + row_h + gap + self._gauge_height(width, choices.levels) + gap
        imgui.set_cursor_screen_pos((x, hint_top))
        window_x = imgui.get_window_pos()[0]
        imgui.push_text_wrap_pos(x - window_x + width)
        imgui.push_style_color(imgui.Col.TEXT, palette.text_muted)
        try:
            imgui.text(choices.hint)
        finally:
            imgui.pop_style_color()
            imgui.pop_text_wrap_pos()
        line_y = hint_top + self._hint_height + gap * 1.5
        dl = imgui.get_window_draw_list()
        dl.add_line((x, line_y), (x + width, line_y), imgui.get_color_u32(visuals.separator), 1.0)

        row_lo = (x, line_y + 1.0 + gap * 1.5)
        row_hi = (x + width, row_lo[1] + row_h)
        imgui.set_cursor_screen_pos(row_lo)
        imgui.begin_disabled(running or not has_models)
        try:
            open_models = CustomWidgets.invisible_button("##AgentModelRow", (width, row_h), "model_select",
                                                         hover_sound=False)
        finally:
            imgui.end_disabled()
        hovered = imgui.is_item_hovered()
        self.rects["model_trigger"] = row_lo, row_hi
        if hovered and not running:
            draw_smooth_rect_filled(dl, row_lo, row_hi, imgui.get_color_u32(visuals.row_hover),
                                    visuals.theme.radius.control_inner, target="controls")
        inset = fs * .5
        caption = _T("Model", MODEL_REASONING_TCTX)
        caption_w = min(imgui.calc_text_size(caption)[0], width * .4)
        draw_ellipsized_text(dl, (row_lo[0] + inset, row_lo[1]), (row_lo[0] + inset + caption_w, row_hi[1]),
                             caption, palette.text_muted)
        key = "" if choices.follows_default else choices.key
        name = labels.get(key, choices.name)
        chevron_x = row_hi[0] - inset - fs * .2
        truncated = draw_ellipsized_text(dl, (row_lo[0] + inset * 2 + caption_w, row_lo[1]),
                                         (chevron_x - fs * .5, row_hi[1]), name,
                                         palette.text_muted if running else palette.text, align=(1.0, .5))
        nudge = fs * .12 if hovered and not running else 0.0
        _draw_chevron(dl, (chevron_x + nudge, (row_lo[1] + row_hi[1]) * .5), fs * .5, palette.text_muted)
        if hovered and truncated:
            request_item_tooltip(name)
        if open_models and not running and has_models:
            self._show_pane("models", now)
        return changed

    def _draw_models_pane(self, current: str, items: list[tuple[str, str]], origin: Vec2, width: float,
                          row_h: float, gap: float, list_h: float, *, now: float, running: bool,
                          choose: ChooseSetting) -> bool:
        visuals = self._styles()
        palette = visuals.theme.palette
        rounding = visuals.theme.radius.control_inner
        fs = imgui.get_font_size()
        x, top = origin
        dl = imgui.get_window_draw_list()
        toggle_side = row_h
        recheck = self.on_recheck
        recheck_w = toggle_side + gap if recheck is not None else 0.0
        # The add-provider button sits left of re-check and search; the search field takes its place.
        show_add = self._add_provider is not None and not self._search_open
        add_w = toggle_side + gap if show_add else 0.0
        back_w = fs * 1.2 if self._search_open else max(1.0, width - toggle_side - gap - recheck_w - add_w)
        imgui.set_cursor_screen_pos(origin)
        back = CustomWidgets.invisible_button("##AgentModelBack", (back_w, row_h), "button", hover_sound=False)
        back_hovered = imgui.is_item_hovered()
        self.rects["model_back"] = (x, top), (x + back_w, top + row_h)
        if back_hovered:
            request_item_tooltip(_T("Back", MODEL_REASONING_TCTX))
        nudge = -fs * .12 if back_hovered else 0.0
        _draw_chevron(dl, (x + fs * .55 + nudge, top + row_h * .5), fs * .5,
                      palette.text if back_hovered else palette.text_muted, left=True)
        if self._search_open:
            # The field takes every pixel between the back chevron and the close button.
            field_lo = (x + back_w + gap * .5, top)
            field_w = max(1.0, x + width - toggle_side - gap - recheck_w - field_lo[0])
            self._draw_search_field(field_lo, field_w, row_h)
        else:
            draw_ellipsized_text(dl, (x + fs * 1.2, top), (x + back_w, top + row_h),
                                 _T("Choose model", MODEL_REASONING_TCTX), palette.text)
        add_provider = False
        if show_add:
            imgui.set_cursor_screen_pos((x + width - toggle_side * 2 - gap - recheck_w, top))
            add_provider = (IconButton(visuals.ghost, "##AgentModelAddProvider").size(toggle_side, toggle_side)
                            .icon_size(toggle_side * .55).sound("button").render(material_icon("add")))
            self.rects["model_add_provider"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Add custom provider", MODEL_REASONING_TCTX))
        if recheck is not None:
            imgui.set_cursor_screen_pos((x + width - toggle_side * 2.0 - gap, top))
            if (IconButton(visuals.ghost, "##AgentModelRecheck").size(toggle_side, toggle_side)
                    .icon_size(toggle_side * .55).sound("switch").render(material_icon("refresh"))):
                recheck()
            self.rects["model_recheck"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Check external agents again", ACP_CONNECT_TCTX))
        imgui.set_cursor_screen_pos((x + width - toggle_side, top))
        toggle = (IconButton(visuals.ghost, "##AgentModelSearch").size(toggle_side, toggle_side)
                  .icon_size(toggle_side * .55).sound("switch")
                  .render(material_icon("close" if self._search_open else "search")))
        self.rects["model_search_toggle"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Close search" if self._search_open else "Search models", MODEL_REASONING_TCTX))
        if toggle:
            if self._search_open:
                self._close_search()
                self._scroll_to_selected = True
            else:
                self._search_open = self._search_focus = True
        if back:
            self._show_pane("effort", now)
        if add_provider and self._add_provider is not None:
            # The provider dialog opens over the viewport; the picker closes so it never covers it.
            imgui.close_current_popup()
            self._add_provider()
        entries = self._list_entries(self._filtered_items(items), current)

        list_lo = (x, top + row_h + gap)
        self.rects["model_menu"] = list_lo, (x + width, list_lo[1] + list_h)
        imgui.set_cursor_screen_pos(list_lo)
        pins = self._model_pins
        tail = pins.tail_width if pins is not None else 0.0
        changed = False
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (0.0, _MODEL_ROW_SPACING))
        imgui.push_style_var(imgui.StyleVar.SCROLLBAR_SIZE, max(4.0, fs * .35))
        try:
            if imgui.begin_child("##AgentModelList", (width, list_h)):
                row_dl = imgui.get_window_draw_list()
                if self._scroll_top:
                    imgui.set_scroll_y(0.0)
                    self._scroll_top = False
                if not entries:
                    lo = tuple(imgui.get_cursor_screen_pos())
                    draw_ellipsized_text(row_dl, (lo[0] + fs * 1.3, lo[1]), (lo[0] + width, lo[1] + row_h),
                                         _T("No matching models", MODEL_REASONING_TCTX), palette.text_muted)
                    imgui.dummy((1.0, row_h))
                for index, entry in enumerate(entries):
                    imgui.push_id(index)
                    try:
                        if isinstance(entry, GroupHeader):
                            self._draw_group_header(entry, current, row_dl, row_h, running=running)
                            continue
                        key, label = entry.key, entry.label
                        indent = fs * .7 if entry.nested else 0.0
                        row_w = imgui.get_content_region_avail()[0]
                        # A provider's status word is on its header, not repeated on its rows.
                        badge = None if entry.nested else self.badges.get(key)
                        badge_w = imgui.calc_text_size(badge[0])[0] + fs * .9 if badge else 0.0
                        action = badge[2] if badge else None
                        hit_w = row_w - tail - (badge_w if action is not None else 0.0)
                        clicked = CustomWidgets.invisible_button("##model", (max(1.0, hit_w), row_h),
                                                                 "model_select", hover_sound=False)
                        lo = tuple(imgui.get_item_rect_min())
                        hi = (lo[0] + row_w, lo[1] + row_h)
                        badge_hover = False
                        if action is not None:
                            imgui.same_line(0.0, 0.0)
                            if CustomWidgets.invisible_button("##badge", (max(1.0, badge_w), row_h), "button",
                                                              hover_sound=False):
                                action()
                            badge_hover = imgui.is_item_hovered()
                            self.rects["badge:" + key] = (tuple(imgui.get_item_rect_min()),
                                                          tuple(imgui.get_item_rect_max()))
                        hovered = mouse_hovering_rect(lo, hi)
                        selected = key == current
                        if hovered or selected:
                            fill = visuals.row_selected if selected else visuals.row_hover
                            draw_smooth_rect_filled(row_dl, lo, hi, imgui.get_color_u32(fill), rounding,
                                                    target="controls")
                        if selected:
                            _draw_check(row_dl, (lo[0] + indent + fs * .65, lo[1] + row_h * .5), fs * .55,
                                        palette.accent)
                        draw_ellipsized_text(row_dl, (lo[0] + indent + fs * 1.3, lo[1]),
                                             (hi[0] - tail - badge_w - fs * .3, hi[1]), label, palette.text)
                        if badge:
                            self._draw_badge(row_dl, badge, (hi[0] - tail - badge_w, lo[1]), (hi[0] - tail, hi[1]),
                                             button=action is not None, hovered=badge_hover)
                        note = self.notes.get(key)
                        if hovered and note:
                            request_item_tooltip(label + "\n" + note)
                        item = DropdownItemContext(
                            index=index, value=key, text=label, selected=selected, hovered=hovered,
                            position=lo, size=(row_w, row_h), tail_position=(hi[0] - tail, lo[1]),
                            tail_size=(tail, row_h))
                        self._draw_model_overlay(item)
                        if pins is not None:
                            imgui.same_line(0.0, 0.0)
                            if action is None and badge_w:
                                imgui.set_cursor_screen_pos((hi[0] - tail, lo[1]))
                            pins.draw_tail(item)
                        if selected and self._scroll_to_selected:
                            imgui.set_scroll_here_y(.5)
                            self._scroll_to_selected = False
                        if clicked and not running:
                            if key != current:
                                changed = choose("model", key)
                            self._show_pane("effort", now)
                    finally:
                        imgui.pop_id()
                self._scroll_to_selected = False
            imgui.end_child()
        finally:
            imgui.pop_style_var(2)
        return changed

    def _draw_badge(self, dl: imgui.DrawList, badge: tuple[str, Color, Callable[[], bool] | None],
                    lo: Vec2, hi: Vec2, *, button: bool, hovered: bool) -> None:
        """A status word at a row's end; one with an action gets a button plate behind it."""
        visuals = self._styles()
        fs = imgui.get_font_size()
        if button:
            pad = (hi[1] - lo[1]) * .14
            draw_smooth_rect_filled(
                dl, (lo[0] + fs * .15, lo[1] + pad), (hi[0] - fs * .15, hi[1] - pad),
                imgui.get_color_u32(visuals.row_selected if hovered else visuals.row_hover),
                visuals.theme.radius.control_inner, target="controls")
        draw_ellipsized_text(dl, lo, hi, badge[0], badge[1], align=(.5, .5))

    def _draw_group_header(self, header: GroupHeader, current: str, dl: imgui.DrawList, row_h: float, *,
                           running: bool) -> None:
        """A provider row: click to fold its models; it carries the provider's status word."""
        visuals = self._styles()
        palette = visuals.theme.palette
        fs = imgui.get_font_size()
        row_w = imgui.get_content_region_avail()[0]
        has_refresh = header.group in self.group_refresh
        if has_refresh:
            row_w -= row_h
        badge_key = next((key for key in header.keys if key in self.badges), "")
        badge = self.badges.get(badge_key)
        badge_w = imgui.calc_text_size(badge[0])[0] + fs * .9 if badge else 0.0
        action = badge[2] if badge else None
        clicked = CustomWidgets.invisible_button(
            "##group", (max(1.0, row_w - (badge_w if action is not None else 0.0)), row_h), "switch",
            hover_sound=False)
        lo = tuple(imgui.get_item_rect_min())
        hi = (lo[0] + row_w, lo[1] + row_h)
        self.rects["group:" + header.group] = (lo, hi)
        badge_hover = False
        if action is not None:
            imgui.same_line(0.0, 0.0)
            if CustomWidgets.invisible_button("##badge", (max(1.0, badge_w), row_h), "button", hover_sound=False):
                action()
            badge_hover = imgui.is_item_hovered()
            self.rects["badge:" + badge_key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        hovered = mouse_hovering_rect(lo, hi)
        if hovered:
            draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(visuals.row_hover),
                                    visuals.theme.radius.control_inner, target="controls")
            note = self.notes.get(header.keys[0])
            if note:
                request_item_tooltip(header.title + "\n" + note)
        # A folded provider holding the chosen model shows it in the accent color.
        holds_current = not header.expanded and current in header.keys
        _draw_disclosure(dl, (lo[0] + fs * .65, lo[1] + row_h * .5), fs * .45,
                         palette.text if hovered else palette.text_muted, expanded=header.expanded)
        count = str(len(header.keys))
        count_w = imgui.calc_text_size(count)[0]
        text_hi = hi[0] - badge_w - fs * .3
        title_hi = max(lo[0] + fs * 1.3, text_hi - count_w - fs * .5)
        draw_ellipsized_text(dl, (lo[0] + fs * 1.3, lo[1]), (title_hi, hi[1]), header.title,
                             palette.accent if holds_current else palette.text)
        title_w = min(imgui.calc_text_size(header.title)[0], title_hi - lo[0] - fs * 1.3)
        count_lo = lo[0] + fs * 1.3 + title_w + fs * .5
        draw_ellipsized_text(dl, (count_lo, lo[1]), (max(count_lo, text_hi), hi[1]), count, palette.text_muted)
        if badge:
            self._draw_badge(dl, badge, (hi[0] - badge_w, lo[1]), hi, button=action is not None, hovered=badge_hover)
        if has_refresh:
            refresh = self.group_refresh[header.group]
            imgui.same_line(0.0, 0.0)
            imgui.begin_disabled(running or refresh is None)
            try:
                pressed = (IconButton(visuals.ghost, "##RefreshModels").size(row_h, row_h)
                           .icon_size(row_h * .55).sound("switch").render(material_icon("refresh")))
            finally:
                imgui.end_disabled()
            self.rects["refresh:" + header.group] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Refresh models and reasoning levels for {agent}", ACP_CONNECT_TCTX)
                                     .format(agent=header.title))
            if pressed and not running and refresh is not None:
                refresh()
        if clicked:
            self._toggle_group(header.group, header.expanded)

    def _draw_search_field(self, lo: Vec2, width: float, height: float) -> None:
        visuals = self._styles()
        fs = imgui.get_font_size()
        dl = imgui.get_window_draw_list()
        hi = (lo[0] + width, lo[1] + height)
        draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(visuals.row_hover),
                                visuals.theme.radius.control_inner, target="controls")
        self.rects["model_search"] = lo, hi
        inset = fs * .45
        imgui.set_cursor_screen_pos((lo[0] + inset, lo[1]))
        if self._search_focus:
            imgui.set_keyboard_focus_here()
            self._search_focus = False
        scope = push_text_input()
        # The rounded plate above is the visible field; the input draws no frame of its own.
        for col in (imgui.Col.FRAME_BG, imgui.Col.FRAME_BG_HOVERED, imgui.Col.FRAME_BG_ACTIVE, imgui.Col.BORDER):
            imgui.push_style_color(col, _TRANSPARENT)
        imgui.push_style_var(imgui.StyleVar.FRAME_BORDER_SIZE, 0.0)
        imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (0.0, max(0.0, (height - fs) * .5)))
        imgui.set_next_item_width(max(1.0, width - inset * 2))
        try:
            edited, text = ime_input.input_text_with_hint("##AgentModelSearchInput",
                                                          _T("Search models", MODEL_REASONING_TCTX),
                                                          self._search_text)
        finally:
            imgui.pop_style_var(2)
            imgui.pop_style_color(4)
            scope.pop()
        if edited and text != self._search_text:
            self._search_text = text
            self._scroll_top = True

    def _draw_resize_handles(self, pos: Vec2, size: Vec2, pad: float, *, vertical: bool) -> None:
        """Right edge resizes the width; on the model list the outer edge also resizes its height."""
        entry = imgui.get_cursor_screen_pos()
        handle = max(4.0, pad * .6)
        x0, y0 = pos
        x1, y1 = x0 + size[0], y0 + size[1]
        # Above the trigger the card grows upward, so its top edge is the one to drag.
        top_edge = bool(self._popup_above)
        edge_y = y0 if top_edge else y1 - handle
        targets: list[tuple[str, Vec2, Vec2, int, bool, bool]] = [
            ("##AgentModelResizeR", (x1 - handle, y0 + handle), (handle, max(1.0, size[1] - handle * 2)),
             imgui.MouseCursor.RESIZE_EW, True, False)]
        if vertical:
            targets.append(("##AgentModelResizeV", (x0 + handle, edge_y), (max(1.0, size[0] - handle * 2), handle),
                            imgui.MouseCursor.RESIZE_NS, False, True))
            targets.append(("##AgentModelResizeC", (x1 - handle, edge_y), (handle, handle),
                            imgui.MouseCursor.RESIZE_NESW if top_edge else imgui.MouseCursor.RESIZE_NWSE,
                            True, True))
        lit_x = lit_y = active_any = False
        for ident, at, extent, cursor, horizontal, vert in targets:
            imgui.set_cursor_screen_pos(at)
            imgui.invisible_button(ident, extent)
            self.rects[ident.lstrip("#")] = (at, (at[0] + extent[0], at[1] + extent[1]))
            hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
            if not (hovered or active):
                continue
            imgui.set_mouse_cursor(cursor)
            lit_x, lit_y = lit_x or horizontal, lit_y or vert
            active_any = active_any or active
            if not active:
                continue
            mouse = tuple(imgui.get_mouse_pos())
            if imgui.is_item_activated() or self._resize_anchor is None:
                self._resize_anchor = (mouse, self._layout_size[0], self._layout_size[1])
            start, width0, list0 = self._resize_anchor
            if horizontal:
                self._user_width = width0 + mouse[0] - start[0]
            if vert:
                dy = mouse[1] - start[1]
                self._user_list_h = max(1.0, list0 + (-dy if top_edge else dy))
        if not active_any:
            if self._resize_anchor is not None and self._store_size is not None:
                self._store_size(self._user_width or 0.0, self._user_list_h or 0.0)
            self._resize_anchor = None
        if lit_x or lit_y:
            draw_resize_edge_highlights(imgui.get_window_draw_list(), pos, size[0], size[1],
                                        right=lit_x, top=lit_y and top_edge,
                                        bottom=lit_y and not top_edge, active=active_any)
        imgui.set_cursor_screen_pos(entry)

    def _draw_reasoning(self, session_id: str, choices: ModelReasoningChoices,
                        row_h: float, gap: float, *, choose: ChooseSetting, running: bool,
                        width: float | None = None) -> bool:
        theme = self._styles().theme
        fs = imgui.get_font_size()
        start = tuple(imgui.get_cursor_screen_pos())
        if width is None:
            width = imgui.get_content_region_avail()[0]
        selected = choices.level
        levels = choices.levels
        adjustable = len(levels) > 1
        dl = imgui.get_window_draw_list()
        reset_side = row_h * .8 if adjustable and choices.overridden is not None else 0.0
        auto_width = row_h * 1.8 if adjustable and choices.automatic else 0.0
        label = reasoning_label(levels[0] if len(levels) == 1 else selected, choices.level_names) if levels else _T(
            "Fixed reasoning" if choices.fixed else "No adjustable reasoning",
            MODEL_REASONING_TCTX)
        label_end = start[0] + width - reset_side - auto_width - gap * (bool(reset_side) + bool(auto_width))
        title_w = min(self._title_width, width * .5)
        draw_ellipsized_text(dl, start, (start[0] + title_w, start[1] + row_h),
                            _T("Reasoning level", MODEL_REASONING_TCTX), theme.palette.text_muted)
        if not adjustable:
            # Adjustable models show their level on the gauge below; a readout here would repeat it.
            draw_ellipsized_text(dl, (start[0] + title_w + gap, start[1]), (label_end, start[1] + row_h),
                                 label, theme.palette.text, align=(1.0, .5))
        imgui.dummy((width, row_h))
        changed = False
        if auto_width:
            imgui.set_cursor_screen_pos((label_end + gap, start[1]))
            imgui.begin_disabled(running or (choices.overridden is not False and selected == "auto"))
            try:
                auto = (Button(self._styles().trigger, "##AgentReasoningServerAuto")
                        .size(auto_width, row_h).sound("switch").render(reasoning_label("auto")))
            finally:
                imgui.end_disabled()
            self.rects["reasoning_server_auto"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED) or imgui.is_item_focused():
                request_item_tooltip(_T("Use automatic reasoning for this conversation.", MODEL_REASONING_TCTX))
            if auto:
                changed = choose("level", "auto")
                selected = "auto"
        if reset_side:
            imgui.set_cursor_screen_pos((start[0] + width - reset_side, start[1] + (row_h - reset_side) * .5))
            imgui.begin_disabled(running or not choices.overridden)
            try:
                reset = self._draw_reset(reset_side)
            finally:
                imgui.end_disabled()
            self.rects["reasoning_auto"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED) or imgui.is_item_focused():
                request_item_tooltip(_T("Already following this model's saved default." if not choices.overridden
                                        else "Restore saved default\nFollow this model's default from Settings.", MODEL_REASONING_TCTX))
            if reset:
                changed = choose("reset", "") or changed
        imgui.set_cursor_screen_pos((start[0], start[1] + row_h + gap))
        if adjustable:
            draw_levels = self._draw_led if self._display_style == "LED" else self._draw_slider
            level = draw_levels(levels, selected, width, disabled=running,
                                model_key=session_id + ":" + choices.key)
            if level is not None:
                changed = choose("level", level) or changed
        else:
            fixed_start = tuple(imgui.get_cursor_screen_pos())
            # Single-level and fixed-thinking models must not imply a range
            # of provider capabilities which does not exist.
            self._gauge.reset()
            fixed_h = layout(fixed_start, width, fs).height
            imgui.dummy((width, fixed_h))
            self.rects["reasoning_fixed"] = (fixed_start, (fixed_start[0] + width, fixed_start[1] + fixed_h))
        return changed

    def _draw_reset(self, side: float) -> bool:
        """The bare refresh glyph of the asset bench: a hover plate, and the arrow spins while hovered."""
        visuals = self._styles()
        palette = visuals.theme.palette
        clicked = CustomWidgets.invisible_button("##AgentReasoningAuto", (side, side), "switch", hover_sound=False)
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        hovered = imgui.is_item_hovered() or imgui.is_item_active()
        if hovered:
            draw_smooth_rect_filled(imgui.get_window_draw_list(), lo, hi, imgui.get_color_u32(visuals.row_hover),
                                    visuals.theme.radius.control_inner, target="controls")
        draw_refresh_icon_visual("##AgentReasoningAuto", material_icon("refresh"), (lo[0] + hi[0]) * .5,
                                 (lo[1] + hi[1]) * .5, side * .6, hovered=hovered,
                                 tint_col=palette.text if hovered else palette.text_muted)
        return clicked

    def _draw_slider(self, levels: tuple[str, ...], selected: str, width: float, *, disabled: bool,
                     model_key: str = "", interactive: bool = True) -> str | None:
        theme = self._styles().theme
        fs = imgui.get_font_size()
        index = levels.index(selected) if selected in levels else 0
        automatic = selected == "auto"
        level_labels = self._level_labels(levels)
        start = tuple(imgui.get_cursor_screen_pos())
        geometry = layout(start, width, fs)
        slider_h = geometry.slider_rect[1][1] - geometry.slider_rect[0][1]
        # Keep native focus/navigation and disabled/popup hit testing. The
        # painted track uses our exact endpoint geometry for absolute clicks.
        imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (0.0, (slider_h - fs) * .5))
        for color in (imgui.Col.FRAME_BG, imgui.Col.FRAME_BG_HOVERED, imgui.Col.FRAME_BG_ACTIVE,
                      imgui.Col.SLIDER_GRAB, imgui.Col.SLIDER_GRAB_ACTIVE):
            imgui.push_style_color(color, _TRANSPARENT)
        imgui.set_next_item_width(width)
        try:
            if interactive:
                changed, new_index = imgui.slider_int("##AgentReasoningSlider", index, 0, len(levels) - 1,
                                                    "", imgui.SliderFlags.NO_INPUT | imgui.SliderFlags.ALWAYS_CLAMP)
            else:
                imgui.dummy((width, slider_h))
                changed, new_index = False, index
        finally:
            imgui.pop_style_color(5)
            imgui.pop_style_var()
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        self.rects["reasoning_slider"] = lo, hi
        track_l, track_r = geometry.axis_left, geometry.axis_right
        self.rects["reasoning_track"] = geometry.track_rect
        active = interactive and imgui.is_item_active()
        hovered = interactive and imgui.is_item_hovered()
        focused = interactive and imgui.is_item_focused()
        dragging = active and imgui.is_mouse_down(imgui.MouseButton.LEFT) and not disabled
        if dragging:
            ratio = max(0.0, min(1.0, (imgui.get_mouse_pos()[0] - track_l) / max(1.0, track_r - track_l)))
            new_index = int(ratio * (len(levels) - 1) + .5)
            changed = automatic or new_index != index
        elif focused and imgui.is_window_focused() and not disabled:
            if imgui.is_key_pressed(imgui.Key.KEY_HOME):
                new_index, changed = 0, True
            elif imgui.is_key_pressed(imgui.Key.KEY_END):
                new_index, changed = len(levels) - 1, True
            elif imgui.is_key_pressed(imgui.Key.KEY_LEFT_ARROW):
                new_index, changed = max(0, index - 1), True
            elif imgui.is_key_pressed(imgui.Key.KEY_RIGHT_ARROW):
                new_index, changed = (0 if automatic else min(len(levels) - 1, index + 1)), True
        changed = changed and not disabled
        if changed:
            automatic = False
            index = new_index
        dl = imgui.get_window_draw_list()
        frame = self._gauge.draw(
            dl, geometry, levels, "auto" if automatic else levels[index],
            now=effects_policy.animation_time(imgui.get_time()) if interactive else 0.0, disabled=disabled,
            reduced_motion=not interactive or effects_policy.reduced_motion(), dragging=dragging,
            hovered=hovered, focus=focused, model_key=model_key,
        )
        step = (track_r - track_l) / (len(levels) - 1)
        self.rects["reasoning_ticks"] = ((track_l, geometry.tick_top),
                                        (track_r, geometry.tick_bottom))
        if not automatic:
            cx, cy, radius = track_l + (track_r - track_l) * frame.fraction, geometry.center_y, geometry.thumb_radius
            self.rects["reasoning_thumb"] = ((cx - radius, cy - radius), (cx + radius, cy + radius))
        for i, level in enumerate(levels):
            x = track_l + step * i
            self.rects["reasoning_tick:" + level] = ((x - geometry.scale, geometry.tick_top),
                                                    (x + geometry.scale, geometry.tick_bottom))
            self.rects["reasoning:" + level] = ((x - min(geometry.thumb_radius, step * .45), lo[1]),
                                               (x + min(geometry.thumb_radius, step * .45), hi[1]))
            left = lo[0] if i == 0 else x - step * .5
            right = hi[0] if i == len(levels) - 1 else x + step * .5
            # Center on the major tick where space permits. Long translations
            # may shift within their own cell to stay readable at the ends.
            spare = right - left - self._level_widths[i]
            align_x = max(0.0, min(1.0, (x - left - self._level_widths[i] * .5) / spare)) if spare > 0 else .5
            draw_ellipsized_text(dl, (left, geometry.label_top),
                                (right, geometry.label_top + geometry.label_height), level_labels[i],
                                frame.palette.ink if not automatic and i == index else theme.palette.text_muted,
                                (align_x, .5))
        imgui.set_cursor_screen_pos((start[0], start[1] + slider_h))
        imgui.dummy((width, geometry.height - slider_h))
        return levels[index] if changed else None

    def _draw_led(self, levels: tuple[str, ...], selected: str, width: float, *, disabled: bool,
                  model_key: str = "", interactive: bool = True) -> str | None:
        """Use native button targets while sharing the same provider level values."""
        theme = self._styles().theme
        fs = imgui.get_font_size()
        start = tuple(imgui.get_cursor_screen_pos())
        labels = self._level_labels(levels)
        geometry = self._led_geometry(start, width, levels)
        context = (model_key, levels)
        if self._led_context != context:
            self._led_context, self._led_focus = context, None
            self._gauge.reset()
        selected_index = levels.index(selected) if selected in levels else -1
        chosen: str | None = None
        interactions: list[tuple[bool, bool, bool]] = []
        for index, (lo, hi) in enumerate(geometry.cells):
            imgui.set_cursor_screen_pos(lo)
            if interactive:
                clicked = imgui.invisible_button("##AgentReasoningLED:" + levels[index],
                                                 (hi[0] - lo[0], hi[1] - lo[1]), imgui.ButtonFlags.ENABLE_NAV)
                if self._led_focus == index and not disabled:
                    imgui.focus_item()
                    self._led_focus = None
                hovered, active, focused = imgui.is_item_hovered(), imgui.is_item_active(), imgui.is_item_focused()
                if clicked and not disabled:
                    chosen = levels[index]
                if focused and imgui.is_window_focused() and not disabled:
                    new_index: int | None = None
                    if imgui.is_key_pressed(imgui.Key.KEY_HOME):
                        new_index = 0
                    elif imgui.is_key_pressed(imgui.Key.KEY_END):
                        new_index = len(levels) - 1
                    elif imgui.is_key_pressed(imgui.Key.KEY_LEFT_ARROW):
                        new_index = 0 if selected_index < 0 else max(0, selected_index - 1)
                    elif imgui.is_key_pressed(imgui.Key.KEY_RIGHT_ARROW):
                        new_index = 0 if selected_index < 0 else min(len(levels) - 1, selected_index + 1)
                    if new_index is not None and chosen is None:
                        chosen, self._led_focus = levels[new_index], new_index
                if hovered and self._level_widths[index] > hi[0] - lo[0] - fs:
                    request_item_tooltip(labels[index])
            else:
                imgui.dummy((hi[0] - lo[0], hi[1] - lo[1]))
                hovered = active = focused = False
            self.rects["reasoning:" + levels[index]] = lo, hi
            self.rects["reasoning_led:" + levels[index]] = lo, hi
            interactions.append((hovered, active, focused))
        selected = chosen or selected
        selected_index = levels.index(selected) if selected in levels else -1
        frame = self._gauge.frame(levels, selected,
                                  now=effects_policy.animation_time(imgui.get_time()) if interactive else 0.0,
                                  disabled=disabled, reduced_motion=not interactive or effects_policy.reduced_motion(),
                                  model_key=model_key)
        dl = imgui.get_window_draw_list()
        for index, ((lo, hi), (hovered, active, focused)) in enumerate(zip(geometry.cells, interactions)):
            is_selected = index == selected_index
            draw_led_cell(dl, lo, hi, frame.palette, lit=0 <= index <= selected_index,
                          selected=is_selected, hovered=hovered, active=active, focused=focused,
                          disabled=disabled, scale=geometry.scale)
            ink = frame.palette.ink if is_selected else theme.palette.text_muted
            label_lo, label_hi = geometry.label_rects[index]
            draw_ellipsized_text(dl, label_lo, label_hi, labels[index], ink, align=(.5, .5))
        imgui.set_cursor_screen_pos(start)
        imgui.dummy((width, geometry.height))
        return chosen


_preview_control: ModelReasoningControl | None = None
_PREVIEW_LEVELS = ("none", "low", "medium", "high", "xhigh", "max")


def measure_reasoning_style_preview(style: str, width: float) -> float:
    """Reserve the same translated layout used by the detached preview."""
    global _preview_control
    if _preview_control is None:
        _preview_control = ModelReasoningControl()
    if style == "LED":
        return _preview_control._led_geometry((0.0, 0.0), width, _PREVIEW_LEVELS).height
    return layout((0.0, 0.0), width, imgui.get_font_size()).height


def draw_reasoning_style_preview(style: str, width: float) -> None:
    """Draw the actual component without reading or writing any conversation."""
    global _preview_control
    if _preview_control is None:
        _preview_control = ModelReasoningControl()
    control = _preview_control
    control._set_display_style(style)
    imgui.push_id("ReasoningStylePreview")
    try:
        draw = control._draw_led if control._display_style == "LED" else control._draw_slider
        draw(_PREVIEW_LEVELS, "max", width, disabled=False, model_key="preview", interactive=False)
    finally:
        imgui.pop_id()
