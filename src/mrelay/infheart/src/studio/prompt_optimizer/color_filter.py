"""Color filter shared by the preset page and the optimization point library.

The prompt library keeps one list of color tags for presets and points. Both pages put a
palette toggle at the right end of their category row; it shows or hides a swatch row under
the categories. Clicking a swatch filters the gallery by that one color (clicking it again
clears the filter), and the row lets the user add, recolor and delete colors. Dragging a
preset or point card onto a swatch assigns that color; while such a drag runs the row shows
even when it is hidden. Item editors assign colors with the same swatches.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from slimgui import imgui

from .drag_payload import PromptDragPayload
from .models import MAX_COLOR_TAGS, PromptLibrarySnapshot, color_hex
from ..gui.app.scale import GLOBAL_SCALE
from ..gui.components.color_tags import (
    SWATCH_PRESETS,
    ColorEditorAction,
    ColorEditorState,
    ColorSwatch,
    Rgb,
    SwatchRect,
    draw_color_editor,
    draw_color_filter_row,
    draw_color_filter_toggle,
    draw_swatch_row,
    swatch_cell_size,
)
from ..gui.prompt_drag import get_prompt_drag
from ..gui.tooltip import request_item_tooltip
from ...i18n import _T

if TYPE_CHECKING:
    from ..gui.app.app import AIStudio
    from .preset_page import PresetPage

_FILTER_EDITOR_ID = "##PromptOptColorEditor"
_ASSIGN_EDITOR_ID = "##PromptOptColorAssignEditor"


@dataclass(frozen=True)
class _ColorDropItem:
    """One dragged preset (``mode`` empty) or point, with the colors it has now."""

    item_id: str
    mode: str
    colors: tuple[str, ...]


class ColorFilterBar:
    """The color filter's open state, selection and color editor, owned by the preset page."""

    def __init__(self, page: "PresetPage") -> None:
        self.page = page
        self.expanded = False
        # The one color the gallery is filtered by; empty for none.
        self.selected = ""
        self.editor = ColorEditorState(SWATCH_PRESETS[0])
        self._swatch_source: PromptLibrarySnapshot | None = None
        self._swatches: tuple[ColorSwatch, ...] = ()
        self._rgb: dict[str, Rgb] = {}

    # -- data ---------------------------------------------------------------

    def swatches(self, snapshot: PromptLibrarySnapshot) -> tuple[ColorSwatch, ...]:
        """The library's colors as swatches, rebuilt only when the snapshot changes."""
        if self._swatch_source is not snapshot:
            self._swatch_source = snapshot
            self._swatches = tuple(ColorSwatch(tag.id, tag.rgb()) for tag in snapshot.colors)
            self._rgb = {swatch.id: swatch.rgb for swatch in self._swatches}
            # A deleted color stops filtering.
            if self.selected not in self._rgb:
                self.selected = ""
        return self._swatches

    def active(self, snapshot: PromptLibrarySnapshot) -> frozenset[str]:
        """The color the gallery is filtered by; empty while the row is hidden.

        Hiding the row keeps the selection, so showing it again restores the filter.
        """
        self.swatches(snapshot)
        return frozenset((self.selected,)) if self.expanded and self.selected else frozenset()

    def rgbs(self, snapshot: PromptLibrarySnapshot, color_ids: list[str]) -> list[Rgb]:
        """Colors of ``color_ids`` that still exist, for card dots."""
        if not color_ids:
            return []
        self.swatches(snapshot)
        return [self._rgb[color_id] for color_id in color_ids if color_id in self._rgb]

    @staticmethod
    def toggle_width() -> float:
        return swatch_cell_size()

    # -- drawing ------------------------------------------------------------

    def draw_toggle(self, snapshot: PromptLibrarySnapshot, ident: str, row_x: float, width: float) -> float:
        """The palette toggle at the right end of the row starting at the cursor.

        The cursor returns to the row start, so the caller lays its chips out in the
        returned width, which leaves room for the toggle.
        """
        start = imgui.get_cursor_pos()
        side = self.toggle_width()
        imgui.set_cursor_pos((row_x + max(0.0, width - side), start[1]))
        if draw_color_filter_toggle(ident, size=side, expanded=self.expanded):
            self.expanded = not self.expanded
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Hide color filter") if self.expanded else _T("Filter by color"))
        imgui.set_cursor_pos(start)
        return max(1.0, width - side - imgui.get_style().item_spacing[0])

    def draw_inline_toggle(self, snapshot: PromptLibrarySnapshot, ident: str) -> None:
        """The toggle right after the previous item, for compact rows."""
        imgui.same_line()
        if draw_color_filter_toggle(ident, size=self.toggle_width(), expanded=self.expanded):
            self.expanded = not self.expanded

    def draw_row(self, app: "AIStudio", snapshot: PromptLibrarySnapshot, ident: str) -> None:
        """The filter swatches under the categories while the toggle is on or a card is dragged."""
        dropped = self._dragged_items(app, snapshot)
        if not self.expanded and dropped is None:
            return
        swatches = self.swatches(snapshot)
        editable = not snapshot.read_only
        selected = (self.selected,) if self.expanded and self.selected else ()
        row = draw_color_filter_row(ident, swatches, selected,
                                    can_add=editable and len(swatches) < MAX_COLOR_TAGS)
        if dropped is not None:
            self._register_drops(app, row.rects, dropped)
        if row.toggled:
            self.selected = "" if row.toggled == self.selected else row.toggled
        if row.clear:
            self.selected = ""
        if editable and row.add:
            self.editor = ColorEditorState(self._next_color(snapshot))
            imgui.open_popup(_FILTER_EDITOR_ID)
        if editable and row.context in self._rgb:
            self.editor = ColorEditorState(self._rgb[row.context], row.context)
            imgui.open_popup(_FILTER_EDITOR_ID)
        self._apply(app, snapshot, draw_color_editor(_FILTER_EDITOR_ID, self.editor))

    # -- drag to assign -------------------------------------------------------

    @staticmethod
    def _dragged_items(app: "AIStudio", snapshot: PromptLibrarySnapshot) -> tuple[_ColorDropItem, ...] | None:
        """The presets or points a prompt drag carries, or None when nothing can take a color."""
        if snapshot.read_only:
            return None
        controller = get_prompt_drag(app)
        payload = controller.payload
        if not controller.dragging or not isinstance(payload, PromptDragPayload):
            return None
        if payload.content_kind == "preset" and payload.preset_id:
            preset = snapshot.find_preset(payload.preset_id)
            if preset is None:
                return None
            return (_ColorDropItem(preset.id, "", tuple(preset.color_ids)),)
        if payload.content_kind == "points" and payload.items:
            return tuple(_ColorDropItem(item.id, payload.mode, tuple(snapshot.item_color_ids(payload.mode, item.id)))
                         for item in payload.items)
        return None

    def _register_drops(self, app: "AIStudio", rects: tuple[SwatchRect, ...],
                        items: tuple[_ColorDropItem, ...]) -> None:
        """Make every swatch a drop target that adds its color to the dragged items."""
        controller = get_prompt_drag(app)
        for color_id, lo, hi in rects:
            missing = tuple(item for item in items if color_id not in item.colors)

            def accepts(_payload: PromptDragPayload, ok: bool = bool(missing)) -> bool | str:
                return True if ok else _T("Already has this color")

            controller.register_target(
                f"color-assign:{color_id}", (lo[0], lo[1], hi[0], hi[1]), accepts,
                lambda _payload, color=color_id, targets=missing: self._assign(app, color, targets),
                _T("Add this color"),
                priority=60,
            )

    def _assign(self, app: "AIStudio", color_id: str, items: tuple[_ColorDropItem, ...]) -> bool:
        """Add ``color_id`` to each dropped item, keeping the colors it already has."""
        changed = False
        for item in items:
            colors = (*item.colors, color_id)
            if item.mode:
                changed |= self.page._mutate(app, "set_item_colors", item.mode, item.item_id, colors)
            else:
                changed |= self.page._mutate(app, "set_preset_colors", item.item_id, colors)
        if changed:
            app.push_success_message(_T("Color added"))
        return changed

    def draw_assign(self, app: "AIStudio", snapshot: PromptLibrarySnapshot, ident: str,
                    assigned: list[str]) -> list[str] | None:
        """The color row of an item editor; return the new assignment when it changed.

        Clicking a swatch adds or removes it; a color added here is assigned at once.
        """
        swatches = self.swatches(snapshot)
        editable = not snapshot.read_only
        imgui.begin_disabled(not editable)
        row = draw_swatch_row(ident, swatches, assigned, add=True,
                              add_enabled=len(swatches) < MAX_COLOR_TAGS,
                              add_tooltip=_T("Add a color"))
        imgui.end_disabled()
        if not editable:
            return None
        result: list[str] | None = None
        if row.clicked:
            result = [color for color in assigned if color != row.clicked] if row.clicked in assigned \
                else [*assigned, row.clicked]
        if row.add:
            self.editor = ColorEditorState(self._next_color(snapshot))
            imgui.open_popup(_ASSIGN_EDITOR_ID)
        action = draw_color_editor(_ASSIGN_EDITOR_ID, self.editor, can_delete=False)
        added = self._apply(app, snapshot, action)
        if added and added not in assigned:
            result = [*(result if result is not None else assigned), added]
        return result

    # -- editing ------------------------------------------------------------

    def _next_color(self, snapshot: PromptLibrarySnapshot) -> Rgb:
        """The first quick pick not in the library yet, so repeated adds differ."""
        used = {tag.color for tag in snapshot.colors}
        return next((rgb for rgb in SWATCH_PRESETS if color_hex(rgb) not in used), SWATCH_PRESETS[0])

    def _apply(self, app: "AIStudio", snapshot: PromptLibrarySnapshot, action: ColorEditorAction) -> str:
        """Apply the editor's action; return the id of a color it added or kept."""
        editor = self.editor
        if action is ColorEditorAction.DELETE and editor.tag_id:
            self.page.request_delete("color", editor.tag_id, "")
            return ""
        if action is not ColorEditorAction.CONFIRM:
            return ""
        value = color_hex(editor.rgb)
        if editor.tag_id:
            self.page._mutate(app, "set_color", editor.tag_id, value)
            return editor.tag_id
        if not self.page._mutate(app, "add_color", value):
            return ""
        added = next((tag.id for tag in self.page.snapshot().colors if tag.color == value), "")
        return added

    def forget(self, color_id: str) -> None:
        if self.selected == color_id:
            self.selected = ""


def dot_radius() -> float:
    """Card color dots: small enough to sit beside a footer line."""
    return 3.5 * GLOBAL_SCALE
