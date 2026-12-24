"""Preset Prompts section of the prompt optimizer window.

A user snippet library grouped as Characters / Scenes / Props plus custom
groups. Inserting a preset puts its text at the prompt's last caret, replacing
a selection such as a placeholder word, or appends it when the caret is
unknown; no model call is involved. A preset card can also be dragged onto a
generation prompt or the Agent Mode draft, which inserts it the same way. The
same module owns the per-mode custom optimization rules editor shown in the
optimizer's editor column.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import bpy
from slimgui import imgui

from .models import (
    BUILTIN_PRESET_GROUPS,
    DEFAULT_COLORS_SEED_KEY,
    MAX_CUSTOM_RULES_CHARS,
    MAX_GROUP_LABEL_CHARS,
    MAX_PRESET_NOTE_CHARS,
    MAX_PRESET_TEXT_CHARS,
    MAX_PRESET_REFERENCES,
    MAX_PRESET_TITLE_CHARS,
    PRESET_MARKER_RE,
    OptimizationDraft,
    PointBundle,
    PresetBundle,
    PresetReference,
    PromptLibrarySnapshot,
    PromptPreset,
    compose_preset_insert,
    export_point_bundle,
    export_preset_bundle,
    point_bundle_asset_ids,
    compose_preset_insert_at,
    fill_reference_placeholders,
    inserted_range,
    placeholder_prompt_references,
    preset_reference_marker,
    remap_preset_markers,
    remove_reference_markers,
    strip_preset_markers,
    token_safe_range,
)
from .color_filter import ColorFilterBar, dot_radius
from .agent_presets import AGENT_PRESET_GROUP, AGENT_PRESET_SEED_KEY, AGENT_PRESETS_ENABLED, BUILTIN_AGENT_PRESETS
from .drag_payload import PromptDragPayload, PromptDragPayloadError
from .image_slot import ImageSlot, image_asset
from .preset_editor import PresetTokenEditor, draw_cover_image, draw_reference_tiles, reference_tile_size
from .preset_references import (
    accepts_payload,
    import_media_files,
    import_payload,
    library_assets,
    library_media_files,
    library_payload,
    reference_texture,
)
from .preset_transfer import (
    POINTS_MEMBER,
    preset_asset_ids,
    read_point_file,
    read_preset_file,
    remap_bundle_assets,
    remap_point_assets,
    write_preset_archive,
)
from ..assets.paths import app_temp_dir
from ..assets.service import AssetImportBusy
from .gallery import gallery_columns
from .reorder import PRESET_GROUP_ORDER, ReorderDrop, reorder_source, reorder_target
from .store import PromptLibraryStore
from ..ops import FileCallbackRegistry
from ..gui.app.scale import GLOBAL_SCALE
from ..gui.app.style_scopes import push_scrollbar, push_text_input
from ..gui.app.themes import Theme, get_theme, state
from ..gui.asset_drag import current_asset_payload, get_asset_drag
from ..gui.asset_drag_payload import AssetDragPayload, bundle_asset_payloads
from ..gui.controls import (
    Button,
    IconButton,
    IconButtonStyle,
    TextButtonStyle,
    icon_button_style,
    text_button_style,
)
from ..gui.components.color_tags import Rgb, draw_color_dots
from ..gui.dialog import DialogAction, ModalDialog
from ..gui.material_symbols import material_icon
from ..gui.prompt_drag import get_prompt_drag
from ..gui.paint import draw_ellipsized_text, draw_smooth_rect, draw_smooth_rect_filled
from ..gui.texture import TexturePool
from ..gui.reference_drop_targets import (
    drop_reference_asset,
    freeze_reference_destination,
    reference_payload,
    reference_token,
)
from ..gui.tooltip import anchored_tooltip_window, draw_item_tooltip, request_custom_hover
from ..gui.window_bounds import get_viewport_safe_rect
from ..gui.widgets import mouse_hovering_rect
from ...i18n import _T
from ...logger import logger
from ..gui import ime_text_input as ime_input

if TYPE_CHECKING:
    from ..assets.models import ManagedAsset
    from ..cards.prompt_inputs import PromptTarget as CardPromptTarget
    from ..descriptors.base import WidgetDescriptor
    from ..core.asset_list import SequentialAssetLike
    from ..panels.app import AIStudio
    from .ui import PromptOptimizerUI


ALL_GROUPS = ""
UNGROUPED_LABEL = "Ungrouped"
DELETE_POPUP_ID = "##PromptOptPresetConfirm"

_RELOAD_INTERVAL = 1.0
_TILE_GAP = 16.0
_TILE_EXCERPT_CHARS = 280
_PICK_PADDING = 10.0
# Preset import/export buttons; exports are ZIPs carrying the referenced library files.
PRESET_TRANSFER_ENABLED = True

# What a click on :meth:`PresetPage.draw_pick_row` asked for.
PICK_NONE = ""
PICK_INSERT = "insert"
PICK_EDIT = "edit"
_PICK_GAP = 4.0
_PREVIEW_SCAN_CHARS = 400
_HOVER_TEXT_CHARS = 600
_HOVER_MAX_WIDTH = 560.0
_HOVER_IMAGE_SIZE = 440.0
# Tallest the hover image may get, as a share of the screen height.
_HOVER_IMAGE_MAX_SCREEN_RATIO = 0.6
_MODE_LABELS = {"image": "Image", "video": "Video", "model": "Model"}
# Reference kinds whose preview can stand for a preset on its card.
_COVER_KINDS = frozenset({"image", "video", "model"})
# Confirmation dialogs owned by the Writing Reference point editor.
_POINT_KINDS = frozenset({"point_group", "point", "point_reset"})


@dataclass
class PresetForm:
    """Inline editor state; an empty ``preset_id`` creates a new preset."""

    preset_id: str = ""
    group_id: str = ""
    title: str = ""
    text: str = ""
    references: list[PresetReference] = field(default_factory=list)
    # Card preview image; empty shows the first visual reference.
    cover_asset_id: str = ""
    # Private remark: where the preset came from, how to use it.
    note: str = ""
    # Shared color tags assigned to the preset.
    color_ids: list[str] = field(default_factory=list)
    # A dropped reference is being imported into the asset library.
    importing: bool = False

    def has_content(self) -> bool:
        return bool(self.text.strip() or self.references)


@dataclass
class GroupForm:
    """Inline group name editor; an empty ``group_id`` adds a group."""

    group_id: str = ""
    label: str = ""


@dataclass(frozen=True)
class PendingDelete:
    """Target of the open confirmation dialog.

    ``kind`` is preset, group, rules or color, or one of the point editor's
    point_group, point and point_reset, whose ``target`` is ``mode:id``.
    """

    kind: str
    target: str
    label: str


def preview_lines(text: str, width: float, measure: Callable[[str], float]) -> tuple[str, str]:
    """Split ``text`` into a fitting first line and the (ellipsized later) remainder."""
    flat = " ".join(text[:_PREVIEW_SCAN_CHARS].split())
    if not flat or width <= 0.0 or measure(flat) <= width:
        return flat, ""
    low, high = 1, len(flat)
    while low < high:
        middle = (low + high + 1) // 2
        if measure(flat[:middle]) <= width:
            low = middle
        else:
            high = middle - 1
    split = low
    space = flat.rfind(" ", 0, split + 1)
    # Break Latin text at a word boundary; CJK text breaks at any character.
    if space > split * 0.6 and flat[split:split + 1] not in ("", " "):
        split = space
    return flat[:split].rstrip(), flat[split:].lstrip()


class TextMeasure:
    """Width of a string in the current font."""

    def __call__(self, text: str) -> float:
        return imgui.calc_text_size(text)[0]


class PresetPage:
    def __init__(self, owner: "PromptOptimizerUI") -> None:
        self.owner = owner
        self.group = ALL_GROUPS
        self.search = ""
        self.form: PresetForm | None = None
        self.group_form: GroupForm | None = None
        self.rules_expanded = False
        self.rules_edit: dict[str, str] = {}
        self.dialog = ModalDialog(DELETE_POPUP_ID, "##PromptOptPresetConfirmHeader")
        self._pending: PendingDelete | None = None
        self._open_requested = False
        self._snapshot: PromptLibrarySnapshot | None = None
        self._loaded_at = 0.0
        self._seed_tried = False
        self._colors_seed_tried = False
        self._load_error = ""
        self._preview_cache: dict[tuple[str, str, int, int], tuple[str, str]] = {}
        self._measure = TextMeasure()
        self._icon_theme: Theme | None = None
        self._icon_styles: tuple[IconButtonStyle, IconButtonStyle] | None = None
        self._primary_theme: Theme | None = None
        self._primary_cache: TextButtonStyle | None = None
        self._editor = PresetTokenEditor()
        self._cover_slot = ImageSlot("PromptOptPresetCover")
        self._paste_theme: Theme | None = None
        self._paste_style: TextButtonStyle | None = None
        # Shared with the point library, so both pages filter by the same colors.
        self.colors = ColorFilterBar(self)

    # ------------------------------------------------------------------
    # Library access
    # ------------------------------------------------------------------

    @property
    def library(self) -> PromptLibraryStore:
        return self.owner.service.library

    def snapshot(self, *, force: bool = False) -> PromptLibrarySnapshot:
        now = time.monotonic()
        if force or self._snapshot is None or now - self._loaded_at >= _RELOAD_INTERVAL:
            self._loaded_at = now
            try:
                self._snapshot = self.library.load(force=force)
                self._load_error = ""
                self._seed_builtin_presets()
                self._seed_default_colors()
            except Exception as exc:
                logger.warning("Prompt library load failed: %s", exc)
                self._load_error = str(exc)
                if self._snapshot is None:
                    self._snapshot = PromptLibrarySnapshot()
        return self._snapshot

    def _seed_builtin_presets(self) -> None:
        """Add the built-in Agent presets to the library the first time it is opened."""
        snapshot = self._snapshot
        if (not AGENT_PRESETS_ENABLED or self._seed_tried or snapshot is None or snapshot.read_only
                or AGENT_PRESET_SEED_KEY in snapshot.seeded):
            return
        self._seed_tried = True
        presets = tuple(PromptPreset(group_id=AGENT_PRESET_GROUP, title=_T(title), text=_T(text))
                        for title, text in BUILTIN_AGENT_PRESETS)
        try:
            if self.library.seed_presets(AGENT_PRESET_SEED_KEY, presets):
                self._snapshot = self.library.load(force=True)
        except Exception as exc:
            logger.warning("Built-in Agent presets could not be added: %s", exc)

    def _seed_default_colors(self) -> None:
        """Give the color filter a starting palette the first time the library is opened."""
        snapshot = self._snapshot
        if (self._colors_seed_tried or snapshot is None or snapshot.read_only
                or DEFAULT_COLORS_SEED_KEY in snapshot.seeded):
            return
        self._colors_seed_tried = True
        try:
            if self.library.seed_default_colors():
                self._snapshot = self.library.load(force=True)
        except Exception as exc:
            logger.warning("Default colors could not be added: %s", exc)

    def agent_presets(self, search: str = "") -> tuple[PromptPreset, ...]:
        """Presets in the Agent group whose title or text contains ``search``, in library order."""
        return self.snapshot().filtered_presets(AGENT_PRESET_GROUP, search)

    @staticmethod
    def pick_row_height() -> float:
        """Height of one :meth:`draw_pick_row`: a title over two lines of text."""
        return (_PICK_PADDING * GLOBAL_SCALE * 2.0 + imgui.get_text_line_height() * 3.0
                + _PICK_GAP * GLOBAL_SCALE * 2.0)

    def draw_pick_row(
        self, app: "AIStudio", preset: PromptPreset, width: float, assets: "dict[str, ManagedAsset]",
    ) -> str:
        """A preset row for pickers outside the library: cover, title and two text lines.

        Hovering shows the same full preview as the library cards and, while the library is
        writable, an edit button. Returns ``PICK_INSERT``, ``PICK_EDIT`` or ``PICK_NONE``.
        """
        theme = get_theme()
        scale = GLOBAL_SCALE
        pad = _PICK_PADDING * scale
        inner_gap = _PICK_GAP * scale
        line_h = imgui.get_text_line_height()
        height = self.pick_row_height()
        origin = imgui.get_cursor_screen_pos()
        pmin = (origin[0], origin[1])
        pmax = (origin[0] + width, origin[1] + height)
        imgui.set_next_item_allow_overlap()
        clicked = imgui.invisible_button(f"##PromptPresetPick_{preset.id}", (width, height))
        action = PICK_INSERT if clicked else PICK_NONE
        if not imgui.is_item_visible():
            return action
        body_hovered = imgui.is_item_hovered()
        hovered = mouse_hovering_rect(pmin, pmax, allow_when_blocked_by_active_item=True)
        draw_list = imgui.get_window_draw_list()
        if hovered:
            draw_smooth_rect_filled(draw_list, pmin, pmax, imgui.get_color_u32(theme.palette.surface_hovered),
                                    theme.radius.control_inner, target="surfaces")
        cover = preset_cover(preset.cover_asset_id, preset.references, assets)
        x, right = pmin[0] + pad, pmax[0] - pad
        editable = hovered and not self.snapshot().read_only
        edit_hovered = False
        if editable:
            icon_w = 26.0 * scale
            right -= icon_w + inner_gap * 2.0
            imgui.set_cursor_screen_pos((pmax[0] - pad - icon_w, pmin[1] + (height - icon_w) * 0.5))
            if IconButton(self._icon_style(), f"##PromptPresetPickEdit_{preset.id}").size(icon_w, icon_w).icon_size(
                16.0 * scale
            ).render(material_icon("edit")):
                action = PICK_EDIT
            edit_hovered = imgui.is_item_hovered()
            draw_item_tooltip(app, _T("Edit"), hover_key=f"preset_pick_edit_{preset.id}")
        y = pmin[1] + pad
        if cover is not None:
            side = height - pad * 2.0
            draw_cover_image(draw_list, reference_texture(cover), (x, y), (x + side, y + side),
                             imgui.get_color_u32((1.0, 1.0, 1.0, 1.0)), theme.radius.control_inner)
            x += side + pad
        title = preset.display_title() or _T("Untitled")
        title_right = right
        if preset.references:
            meta = _T("{count} refs").format(count=len(preset.references))
            meta_w = min((right - x) * 0.4, imgui.calc_text_size(meta)[0])
            title_right = right - meta_w - inner_gap * 2.0
            draw_ellipsized_text(draw_list, (right - meta_w, y), (right, y + line_h), meta,
                                 theme.palette.text_muted)
        app.font_manager.push_bold_font()
        try:
            draw_ellipsized_text(draw_list, (x, y), (title_right, y + line_h), title, theme.palette.text)
        finally:
            app.font_manager.pop_font()
        y += line_h + inner_gap
        first, rest = self._preview(preset, right - x)
        draw_ellipsized_text(draw_list, (x, y), (right, y + line_h), first, theme.palette.text_muted)
        if rest:
            draw_ellipsized_text(draw_list, (x, y + line_h), (right, y + line_h * 2.0), rest,
                                 theme.palette.text_muted)
        if body_hovered and not edit_hovered:
            self._draw_hover_preview(app, preset, title, cover, (pmin, pmax))
        imgui.set_cursor_screen_pos(pmin)
        imgui.dummy((width, height))
        return action

    def saved_rules(self, mode: str) -> str:
        return self.snapshot().rules_for(mode)

    def _mutate(
        self, app: "AIStudio", action: str,
        *args: str | int | bool | tuple[str, ...] | tuple[PresetReference, ...],
    ) -> bool:
        """Run one store mutation by name and refresh the cached snapshot."""
        store = self.library
        operations = {
            "add_preset": store.add_preset,
            "update_preset": store.update_preset,
            "delete_preset": store.delete_preset,
            "add_group": store.add_group,
            "rename_group": store.rename_group,
            "delete_group": store.delete_group,
            "set_rules": store.set_rules,
            "reset_rules": store.reset_rules,
            "add_optimizer_group": store.add_optimizer_group,
            "rename_optimizer_group": store.rename_optimizer_group,
            "delete_optimizer_group": store.delete_optimizer_group,
            "add_optimizer_item": store.add_optimizer_item,
            "update_optimizer_item": store.update_optimizer_item,
            "reset_optimizer_item": store.reset_optimizer_item,
            "delete_optimizer_item": store.delete_optimizer_item,
            "reorder_preset": store.reorder_preset,
            "set_preset_group": store.set_preset_group,
            "swap_presets": store.swap_presets,
            "reorder_group": store.reorder_group,
            "reorder_optimizer_category": store.reorder_optimizer_category,
            "reorder_optimizer_item": store.reorder_optimizer_item,
            "swap_optimizer_items": store.swap_optimizer_items,
            "link_optimizer_items": store.link_optimizer_items,
            "unlink_optimizer_item": store.unlink_optimizer_item,
            "add_color": store.add_color,
            "set_color": store.set_color,
            "delete_color": store.delete_color,
            "set_preset_colors": store.set_preset_colors,
            "set_item_colors": store.set_item_colors,
        }
        try:
            result = operations[action](*args)
        except Exception as exc:
            logger.warning("Prompt library %s failed: %s", action, exc)
            app.push_error_message(_T(str(exc)) or _T("Prompt library update failed"))
            self.snapshot(force=True)
            return False
        self.snapshot(force=True)
        if action == "add_group":
            self.group = result.id
        elif action == "add_optimizer_group":
            self.owner.active_category_id = result.id
        return True

    def group_label(self, group_id: str) -> str:
        for builtin_id, label in BUILTIN_PRESET_GROUPS:
            if builtin_id == group_id:
                return _T(label)
        for group in self.snapshot().groups:
            if group.id == group_id:
                return group.label
        return _T(UNGROUPED_LABEL)

    def _group_choices(self, snapshot: PromptLibrarySnapshot) -> list[tuple[str, str]]:
        """Built-in and custom groups in the user's saved order."""
        labels = {group_id: _T(label) for group_id, label in BUILTIN_PRESET_GROUPS}
        labels.update((group.id, group.label) for group in snapshot.groups)
        if not AGENT_PRESETS_ENABLED:
            labels.pop(AGENT_PRESET_GROUP, None)
        return [(group_id, labels[group_id]) for group_id in snapshot.ordered_group_ids() if group_id in labels]

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def insert(self, app: "AIStudio", draft: OptimizationDraft, preset: PromptPreset) -> None:
        owner = self.owner
        if not owner._sync_source(app, draft):
            app.push_warning_message(_T("The target changed. Use Current Target to continue here."))
            return
        external = owner._external_targets.get((draft.mode, draft.model_name)) is not None
        widget = None if external or not preset.references else app.client_wrapper.visible_prompt_asset_widget()
        self._insert_preset(app, preset, widget, lambda text: self._insert_text(app, draft, text),
                            lambda: owner._target_is_current(app, draft))

    def drop_on_prompt(self, app: "AIStudio", preset_id: str, target: "CardPromptTarget") -> bool:
        """Insert a dragged preset into a prompt field at its caret, like the Insert button."""
        preset = self.snapshot().find_preset(preset_id)
        if preset is None:
            app.push_warning_message(_T("This preset no longer exists"))
            return False
        if not preset.text.strip() and not preset.references:
            app.push_warning_message(_T("This preset is empty"))
            return False
        origin = target.origin if isinstance(target.origin, dict) else {}
        # Only a generation prompt owns a reference list the preset's assets can join.
        model_name = str(origin.get("model_name", "")) if origin.get("kind") == "generation" else ""
        widget = app.client_wrapper.visible_prompt_asset_widget() if model_name and preset.references else None
        self._insert_preset(app, preset, widget, lambda text: self._insert_into(app, target, model_name, text),
                            target.valid)
        return True

    def _insert_preset(
        self,
        app: "AIStudio",
        preset: PromptPreset,
        widget: "WidgetDescriptor | None",
        put: Callable[[str], None],
        current: Callable[[], bool],
    ) -> None:
        """Add the preset's references to ``widget``, then ``put`` its text with their tokens."""
        references = preset.references
        if not references:
            put(preset.text)
            return
        if widget is None:
            app.push_warning_message(_T("This prompt takes no references; only the text was inserted"))
            put(strip_preset_markers(preset.text))
            return
        assets = library_assets()
        order: list[str] = []
        payloads: list[AssetDragPayload] = []
        for reference in references:
            asset = assets.get(reference.asset_id)
            if asset is None or asset.hidden or reference.asset_id in order:
                continue
            try:
                payloads.append(library_payload(asset))
            except Exception as exc:
                logger.warning("Preset reference %s unavailable: %s", reference.asset_id, exc)
                continue
            order.append(reference.asset_id)
        if len(order) < len({reference.asset_id for reference in references}):
            app.push_warning_message(_T("Some preset references are no longer in the asset library"))
        if not payloads:
            put(remap_preset_markers(preset.text, references, {}))
            return

        def on_added(added: "SequentialAssetLike | tuple[SequentialAssetLike, ...]") -> None:
            items = added if isinstance(added, tuple) else (added,)
            token_by_asset = {asset_id: reference_token(item) for asset_id, item in zip(order, items)}
            put(self._resolved_text(preset, token_by_asset))

        target_valid = freeze_reference_destination(app, widget)

        def valid() -> bool:
            return target_valid() and current()

        payload = payloads[0] if len(payloads) == 1 else bundle_asset_payloads(payloads)
        if not drop_reference_asset(app, widget, payload, mode="reference",
                                    on_added=on_added, valid=valid):
            app.push_error_message(_T("Some assets are incompatible or the reference limit is reached"))
            put(strip_preset_markers(preset.text))

    @staticmethod
    def _resolved_text(preset: PromptPreset, token_by_asset: dict[str, str]) -> str:
        """Preset text with destination tokens; references the text never marks are appended."""
        references = preset.references
        tokens = {index: token_by_asset[reference.asset_id]
                  for index, reference in enumerate(references) if reference.asset_id in token_by_asset}
        text = remap_preset_markers(preset.text, references, tokens)
        unmarked: list[str] = []
        for index, token in tokens.items():
            if preset_reference_marker(references, index) not in preset.text and token not in unmarked:
                unmarked.append(token)
        return " ".join(part for part in (text, " ".join(unmarked)) if part)

    def _insert_text(self, app: "AIStudio", draft: OptimizationDraft, text: str) -> None:
        owner = self.owner
        if not owner._sync_source(app, draft):
            app.push_warning_message(_T("The target changed. Use Current Target to continue here."))
            return
        if not text.strip():
            app.push_warning_message(_T("This preset is empty"))
            return
        source = draft.source_prompt
        caret = owner._insertion_range(app, draft)
        if caret is None:
            value = compose_preset_insert(source, text)
            cursor = len(value)
        else:
            value, cursor = compose_preset_insert_at(source, text, *caret)
        if value == source:
            return
        owner._apply_text(app, draft, value, replace_current=True, message=_T("Preset inserted"))
        if draft.source_prompt == value != source:
            # The next preset continues after this one instead of before it.
            owner._place_caret(app, draft, cursor)

    @staticmethod
    def _insert_into(app: "AIStudio", target: "CardPromptTarget", model_name: str, text: str) -> None:
        """Insert ``text`` into a dropped-on prompt field where it was dropped.

        A drop inside the selection replaces it; a drop elsewhere inserts at the pointer.
        Without a pointer index the field's last caret or selection is used.
        """
        if not target.valid():
            app.push_warning_message(_T("The prompt target changed; drag again"))
            return
        if not text.strip():
            app.push_warning_message(_T("This preset is empty"))
            return
        source = str(target.read())
        if model_name:
            # The generation prompt remembers its caret after focus moves to the optimizer.
            caret = app.client_wrapper.prompt_insertion_range(model_name, source)
        else:
            caret = target.selection_range()
        dropped = target.drop_index()
        if dropped is not None and not (caret is not None and caret[0] < caret[1] and caret[0] <= dropped <= caret[1]):
            caret = (dropped, dropped)
        if caret is None:
            value = compose_preset_insert(source, text)
            cursor = len(value)
        else:
            start, end = token_safe_range(caret[0], caret[1], target.token_spans())
            value, cursor = compose_preset_insert_at(source, text, start, end)
        if value == source:
            return
        try:
            target.write(value, cursor)
        except ValueError:
            app.push_warning_message(_T("The prompt target changed; drag again"))
            return
        if model_name:
            app.client_wrapper.remember_prompt_caret(model_name, value, cursor, cursor)
        app.push_success_message(_T("Preset inserted"))

    def start_new(self) -> None:
        group_id = self.group if self.group != ALL_GROUPS else ""
        self.form = PresetForm(group_id=group_id)
        self.group_form = None

    def start_from_prompt(self, app: "AIStudio", draft: OptimizationDraft) -> None:
        self.owner._sync_source(app, draft)
        text = draft.source_prompt.strip()
        if not text:
            app.push_warning_message(_T("The current prompt is empty"))
            return
        group_id = self.group if self.group != ALL_GROUPS else ""
        form = PresetForm(group_id=group_id, text=text[:MAX_PRESET_TEXT_CHARS])
        self.form = form
        self.group_form = None
        self.adopt_prompt_references(app, draft, form, 0, len(form.text))

    def start_edit(self, preset: PromptPreset) -> None:
        self.form = PresetForm(preset.id, preset.group_id, preset.title, preset.text,
                               list(preset.references), cover_asset_id=preset.cover_asset_id,
                               note=preset.note, color_ids=list(preset.color_ids))
        self.group_form = None

    def save_form(self, app: "AIStudio") -> None:
        form = self.form
        if form is None or form.importing or self._cover_slot.importing:
            return
        if not form.has_content():
            app.push_warning_message(_T("Preset text is empty"))
            return
        references = tuple(form.references)
        if form.preset_id:
            saved = self._mutate(app, "update_preset", form.preset_id, form.group_id,
                                 form.title, form.text, references, form.cover_asset_id, form.note,
                                 tuple(form.color_ids))
        else:
            saved = self._mutate(app, "add_preset", form.group_id, form.title, form.text, references,
                                 form.cover_asset_id, form.note, tuple(form.color_ids))
        if saved:
            self.form = None
            app.push_success_message(_T("Preset saved"))

    def drop_references(self, app: "AIStudio", payload: AssetDragPayload) -> bool:
        """Import a drag into the asset library as needed and add it to the open form."""
        form = self.form
        if form is None or form.importing:
            return False
        form.importing = True

        def done(references: list[PresetReference], error: Exception | None) -> None:
            form.importing = False
            if self.form is not form:
                return
            if error is not None:
                app.push_error_message(_T("Could not add the reference: {error}").format(error=str(error)))
            self.add_references(app, form, references)

        started = import_payload(app, payload, done)
        if not started:
            form.importing = False
        return started

    @staticmethod
    def add_references(app: "AIStudio", form: PresetForm, references: list[PresetReference]) -> None:
        """Append new references and their markers; existing assets are not duplicated."""
        known = {reference.asset_id for reference in form.references}
        for reference in references:
            if reference.asset_id in known:
                continue
            if len(form.references) >= MAX_PRESET_REFERENCES:
                app.push_warning_message(_T("A preset holds at most {count} references").format(
                    count=MAX_PRESET_REFERENCES))
                break
            form.references.append(reference)
            known.add(reference.asset_id)
            marker = preset_reference_marker(form.references, len(form.references) - 1)
            separator = " " if form.text and not form.text[-1].isspace() else ""
            if len(form.text) + len(separator) + len(marker) <= MAX_PRESET_TEXT_CHARS:
                form.text = f"{form.text}{separator}{marker}"

    def adopt_prompt_references(
        self, app: "AIStudio", draft: OptimizationDraft, form: PresetForm, start: int, end: int,
    ) -> None:
        """Turn generation prompt reference tokens in ``form.text[start:end]`` into preset references.

        Tokens become placeholders while their assets are imported into the
        library, then resolve to preset markers; tokens with no importable
        reference in the current generation prompt are dropped.
        """
        segment = form.text[start:end]
        found = {match.group(0) for match in PRESET_MARKER_RE.finditer(segment)}
        if not found or form.importing:
            return
        external = self.owner._external_targets.get((draft.mode, draft.model_name)) is not None
        widget = None if external else app.client_wrapper.visible_prompt_asset_widget()
        pending: dict[str, int] = {}
        payloads: list[AssetDragPayload] = []
        for index, asset in enumerate(widget.value if widget is not None else ()):
            token = reference_token(asset)
            if token not in found or token in pending:
                continue
            payload = reference_payload(widget, asset, index)
            if not accepts_payload(payload):
                continue
            pending[token] = len(payloads)
            payloads.append(payload)
        if len(pending) < len(found):
            app.push_warning_message(_T("Some prompt references cannot be kept in a preset"))
        form.text = form.text[:start] + placeholder_prompt_references(segment, pending) + form.text[end:]
        if not payloads:
            return
        form.importing = True

        def done(references: list[PresetReference], error: Exception | None) -> None:
            form.importing = False
            current = self.form is form
            if error is not None and current:
                app.push_error_message(_T("Could not add the reference: {error}").format(error=str(error)))
            markers: dict[int, str] = {}
            if len(references) == len(payloads):
                for index, reference in enumerate(references):
                    marker = self._reference_marker(form, reference)
                    if marker:
                        markers[index] = marker
                if len(markers) < len(references) and current:
                    app.push_warning_message(_T("A preset holds at most {count} references").format(
                        count=MAX_PRESET_REFERENCES))
            elif current:
                self.add_references(app, form, references)
            form.text = fill_reference_placeholders(form.text, markers)[:MAX_PRESET_TEXT_CHARS]

        payload = payloads[0] if len(payloads) == 1 else bundle_asset_payloads(payloads)
        if not import_payload(app, payload, done):
            form.importing = False
            form.text = fill_reference_placeholders(form.text, {})

    @staticmethod
    def _reference_marker(form: PresetForm, reference: PresetReference) -> str:
        """Marker of ``reference`` in ``form``, appended when new; empty when the form is full."""
        for index, existing in enumerate(form.references):
            if existing.asset_id == reference.asset_id:
                return preset_reference_marker(form.references, index)
        if len(form.references) >= MAX_PRESET_REFERENCES:
            return ""
        form.references.append(reference)
        return preset_reference_marker(form.references, len(form.references) - 1)

    @staticmethod
    def remove_reference(form: PresetForm, index: int) -> None:
        if 0 <= index < len(form.references):
            form.text = remove_reference_markers(form.text, form.references, index)
            del form.references[index]

    def save_group_form(self, app: "AIStudio") -> None:
        form = self.group_form
        if form is None:
            return
        if not form.label.strip():
            app.push_warning_message(_T("Group name is empty"))
            return
        if form.group_id:
            saved = self._mutate(app, "rename_group", form.group_id, form.label)
        else:
            saved = self._mutate(app, "add_group", form.label)
        if saved:
            self.group_form = None

    def request_delete(self, kind: str, target: str, label: str) -> None:
        # Opened from draw_dialog so the popup id resolves in the window that begins it;
        # these buttons sit inside child windows with a different id stack.
        self._pending = PendingDelete(kind, target, label)
        self._open_requested = True

    def _confirm_delete(self, app: "AIStudio", pending: PendingDelete) -> None:
        if pending.kind in _POINT_KINDS:
            self.owner.points.confirm(app, pending.kind, pending.target)
        elif pending.kind == "preset":
            if self._mutate(app, "delete_preset", pending.target) and self.form is not None \
                    and self.form.preset_id == pending.target:
                self.form = None
        elif pending.kind == "group":
            if self._mutate(app, "delete_group", pending.target):
                if self.group == pending.target:
                    self.group = ALL_GROUPS
                self.group_form = None
        elif pending.kind == "rules":
            if self._mutate(app, "reset_rules", pending.target):
                self.rules_edit.pop(pending.target, None)
        elif pending.kind == "color":
            if self._mutate(app, "delete_color", pending.target):
                self.colors.forget(pending.target)
                if self.form is not None:
                    self.form.color_ids = [item for item in self.form.color_ids if item != pending.target]
                self.owner.points.forget_color(pending.target)

    # ------------------------------------------------------------------
    # Shared styles
    # ------------------------------------------------------------------

    def _primary_style(self) -> TextButtonStyle:
        theme = get_theme()
        if self._primary_theme is not theme or self._primary_cache is None:
            self._primary_theme = theme
            primary = theme.controls.buttons.primary
            self._primary_cache = text_button_style(primary.fill, primary.label,
                                                    rounding=theme.radius.control_inner)
        return self._primary_cache

    def _icon_style(self, danger: bool = False, *, selected: bool = False) -> IconButtonStyle:
        theme = get_theme()
        if self._icon_theme is not theme or self._icon_styles is None:
            self._icon_theme = theme
            fill = state(theme.palette.surface_hovered, disabled=theme.palette.surface)
            rounding = theme.radius.control_inner
            chosen = theme.controls.buttons.selected
            self._icon_styles = (
                icon_button_style(fill, state(theme.palette.text, disabled=theme.palette.text_disabled),
                                  rounding=rounding),
                icon_button_style(fill, state(theme.palette.danger, disabled=theme.palette.text_disabled),
                                  rounding=rounding),
                icon_button_style(chosen.fill, chosen.label, rounding=rounding),
            )
        return self._icon_styles[2 if selected else int(danger)]

    # ------------------------------------------------------------------
    # Page drawing
    # ------------------------------------------------------------------

    def draw(self, app: "AIStudio", draft: OptimizationDraft) -> None:
        snapshot = self.snapshot()
        theme = get_theme()
        if self.group not in (ALL_GROUPS, "") and self.group not in snapshot.group_ids():
            self.group = ALL_GROUPS
        if self._load_error:
            self.owner._wrapped_colored_text(_T(self._load_error), theme.palette.danger)
        elif snapshot.read_only:
            self.owner._wrapped_colored_text(
                _T("The preset library was saved by a newer version and is read-only."),
                theme.palette.warning,
            )
        self._draw_toolbar(app, draft)
        self._draw_group_chips(app, snapshot)
        if self.group_form is not None:
            self._draw_group_form(app)
        if self.form is not None:
            # Same text size as the optimizer's prompt editor and point form.
            self.owner.push_body_font(app)
            try:
                self._draw_preset_form(app, draft, snapshot)
            finally:
                app.font_manager.pop_font()
            return
        presets = snapshot.filtered_presets(self.group, self.search, self.colors.active(snapshot))
        self.owner._muted_text(_T("{count} presets").format(count=len(presets)))
        scrollbar_scope = push_scrollbar(theme.palette.bg_base)
        if imgui.begin_child("##PromptOptPresetGrid", (0.0, 0.0)):
            if not presets:
                self.owner._wrapped_colored_text(
                    _T("No presets yet. Create one or save the current prompt as a preset.")
                    if not snapshot.presets else _T("No presets match this filter."),
                    theme.palette.text_disabled,
                )
            else:
                self._draw_cards(app, draft, presets, snapshot.read_only)
        imgui.end_child()
        scrollbar_scope.pop()

    def _draw_toolbar(self, app: "AIStudio", draft: OptimizationDraft) -> None:
        owner = self.owner
        width = imgui.get_content_region_avail()[0]
        gap = imgui.get_style().item_spacing[0]
        height = imgui.get_frame_height()
        pad = 14.0 * GLOBAL_SCALE
        new_label = "+ " + _T("New Preset")
        save_label = _T("Save Current Prompt as Preset")
        labels = (new_label, save_label)
        widths = [imgui.calc_text_size(label)[0] + pad * 2.0 for label in labels]
        buttons_w = sum(widths) + gap * (len(widths) - 1)
        if buttons_w > width:
            widths = [max(1.0, (width - gap * (len(widths) - 1)) / len(widths))] * len(widths)
            buttons_w = width
        new_w, save_w = widths[:2]
        snapshot = self.snapshot()
        read_only = snapshot.read_only
        imgui.begin_disabled(read_only)
        if Button(self._primary_style(), "##PromptOptPresetNew").size(new_w, height).sound(
            "click"
        ).render(new_label):
            self.start_new()
        imgui.same_line(0.0, gap)
        if Button(owner._gallery_style(), "##PromptOptPresetFromPrompt").size(save_w, height).render(
            save_label
        ):
            self.start_from_prompt(app, draft)
        imgui.end_disabled()
        inline = width - buttons_w - gap >= 200.0 * GLOBAL_SCALE
        if inline:
            imgui.same_line(0.0, gap)
        input_scope = push_text_input()
        imgui.set_next_item_width(max(1.0, width - buttons_w - gap) if inline else -1.0)
        _, self.search = ime_input.input_text_with_hint(
            "##PromptOptPresetSearch", _T("Search presets"), self.search,
        )
        input_scope.pop()

    def visible_presets(self) -> tuple[PromptPreset, ...]:
        """The presets the grid shows for the current group, search and colors; what Export saves."""
        snapshot = self.snapshot()
        return snapshot.filtered_presets(self.group, self.search, self.colors.active(snapshot))

    def has_points_to_export(self, mode: str) -> bool:
        custom = self.snapshot().customization(mode)
        return custom is not None and bool(custom.groups or custom.items or custom.overrides)

    def request_point_import(self, app: "AIStudio", mode: str) -> None:
        """Pick an exported point file and merge it into ``mode``'s writing reference."""

        def on_pick(paths: list[str]) -> None:
            for path in paths[:1]:
                self.import_point_file(app, Path(path), mode)

        self._open_file_picker(app, on_pick, "file_importer", filter_glob="*.zip")

    def request_point_export(self, app: "AIStudio", mode: str) -> None:
        """Save ``mode``'s groups, points and edits with their images to a ZIP file the user picks."""

        def on_pick(path: str) -> None:
            self.export_point_file(app, Path(path), mode)

        self._open_file_picker(app, on_pick, "file_exporter", filename="prompt_points.zip")

    def request_import(self, app: "AIStudio") -> None:
        """Pick an exported preset file and add its presets to the library."""

        def on_pick(paths: list[str]) -> None:
            for path in paths[:1]:
                self.import_file(app, Path(path))

        self._open_file_picker(app, on_pick, "file_importer")

    def request_export(self, app: "AIStudio", presets: tuple[PromptPreset, ...]) -> None:
        """Save ``presets`` to a ZIP file the user picks."""
        chosen = tuple(presets)

        def on_pick(path: str) -> None:
            self.export_file(app, Path(path), chosen)

        self._open_file_picker(app, on_pick, "file_exporter")

    @staticmethod
    def _open_file_picker(
        app: "AIStudio", callback: Callable[[list[str]], None] | Callable[[str], None], operator: str,
        *, filter_glob: str = "*.zip;*.json", filename: str = "prompt_presets.zip",
    ) -> None:
        callback_id = FileCallbackRegistry.register_callback(callback)
        if not callback_id:
            app.push_error_message(_T("The file picker is busy. Close it and try again."))
            return
        try:
            if operator == "file_importer":
                result = bpy.ops.bas.file_importer("INVOKE_DEFAULT", callback_id=callback_id,
                                                   filter_glob=filter_glob)
            else:
                result = bpy.ops.bas.file_exporter("INVOKE_DEFAULT", callback_id=callback_id,
                                                   filter_glob="*.zip", filename_ext=".zip",
                                                   filepath=filename)
        except RuntimeError as exc:
            logger.warning("Prompt preset file picker failed: %s", exc)
            result = set()
        if not ({"FINISHED", "RUNNING_MODAL"} & set(result or ())):
            FileCallbackRegistry.unregister_callback(callback_id)
            app.push_error_message(_T("Could not open the file picker"))

    def import_file(self, app: "AIStudio", path: Path) -> None:
        """Import a preset export; files packed with it go into the asset library first."""
        unpack_root = app_temp_dir("prompt_presets")
        unpack_root.mkdir(parents=True, exist_ok=True)
        unpack_dir = Path(tempfile.mkdtemp(dir=unpack_root))
        try:
            archive = read_preset_file(path, unpack_dir)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, zipfile.BadZipFile) as exc:
            shutil.rmtree(unpack_dir, ignore_errors=True)
            logger.warning("Prompt preset import from %s failed: %s", path, exc)
            app.push_error_message(_T("This file is not a prompt preset export"))
            return
        self._import_media(app, archive.media, unpack_dir,
                           lambda mapping: self._import_bundle(app, remap_bundle_assets(archive.bundle, mapping)))

    @staticmethod
    def _import_media(app: "AIStudio", media: dict[str, Path], unpack_dir: Path,
                      finish: Callable[[dict[str, str]], None]) -> None:
        """Add the unpacked files the library lacks, then ``finish`` with exported id -> library id."""
        known = library_assets()
        missing = [(asset_id, file) for asset_id, file in media.items() if asset_id not in known]
        if not missing:
            shutil.rmtree(unpack_dir, ignore_errors=True)
            finish({})
            return

        def done(assets: "list[ManagedAsset]", error: Exception | None) -> None:
            shutil.rmtree(unpack_dir, ignore_errors=True)
            mapping: dict[str, str] = {}
            if error is not None:
                logger.warning("Prompt library media import failed: %s", error)
                app.push_warning_message(_T("Images could not be added to the asset library"))
            else:
                mapping = {asset_id: asset.id for (asset_id, _file), asset in zip(missing, assets)}
            finish(mapping)

        try:
            import_media_files([str(file) for _asset_id, file in missing], done)
        except AssetImportBusy as exc:
            done([], exc)

    def import_point_file(self, app: "AIStudio", path: Path, mode: str) -> None:
        """Import a point export into ``mode``; its images go into the asset library first."""
        unpack_root = app_temp_dir("prompt_presets")
        unpack_root.mkdir(parents=True, exist_ok=True)
        unpack_dir = Path(tempfile.mkdtemp(dir=unpack_root))
        try:
            archive = read_point_file(path, unpack_dir)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, zipfile.BadZipFile) as exc:
            shutil.rmtree(unpack_dir, ignore_errors=True)
            logger.warning("Prompt point import from %s failed: %s", path, exc)
            app.push_error_message(_T("This file is not a writing reference export"))
            return
        if archive.bundle.mode != mode:
            shutil.rmtree(unpack_dir, ignore_errors=True)
            app.push_error_message(_T("These points were exported from another prompt type"))
            return
        self._import_media(app, archive.media, unpack_dir,
                           lambda mapping: self._import_points(app, remap_point_assets(archive.bundle, mapping)))

    def _import_points(self, app: "AIStudio", bundle: PointBundle) -> None:
        try:
            count = self.library.import_optimizer_points(bundle, frozenset(library_assets()))
        except Exception as exc:
            logger.warning("Prompt point import failed: %s", exc)
            app.push_error_message(_T(str(exc)) or _T("Prompt library update failed"))
            self.snapshot(force=True)
            return
        self.snapshot(force=True)
        message = _T("Imported {count} points").format(count=count)
        if count:
            app.push_success_message(message)
        else:
            app.push_error_message(message)

    def export_point_file(self, app: "AIStudio", path: Path, mode: str) -> None:
        """Write ``mode``'s groups, points, edits and links with their images to a ZIP at ``path``."""
        if path.suffix.lower() != ".zip":
            path = path.with_suffix(".zip")
        custom = self.snapshot().customization(mode)
        if custom is None:
            return
        try:
            write_preset_archive(path, export_point_bundle(mode, custom),
                                 library_media_files(point_bundle_asset_ids(custom)), POINTS_MEMBER)
        except (OSError, zipfile.LargeZipFile) as exc:
            logger.warning("Prompt point export to %s failed: %s", path, exc)
            app.push_error_message(_T("Could not write the export file"))
            return
        app.push_success_message(_T("Exported {count} points").format(
            count=len(custom.items) + len(custom.overrides)))

    def _import_bundle(self, app: "AIStudio", bundle: PresetBundle) -> None:
        try:
            imported, skipped = self.library.import_presets(bundle, frozenset(library_assets()))
        except Exception as exc:
            logger.warning("Prompt preset import failed: %s", exc)
            app.push_error_message(_T(str(exc)) or _T("Prompt library update failed"))
            self.snapshot(force=True)
            return
        self.snapshot(force=True)
        self.group = ALL_GROUPS
        message = _T("Imported {count} presets").format(count=imported)
        if skipped:
            message += " · " + _T("{count} skipped").format(count=skipped)
        if imported:
            app.push_success_message(message)
        else:
            app.push_error_message(message)

    def export_file(self, app: "AIStudio", path: Path, presets: tuple[PromptPreset, ...]) -> None:
        """Write ``presets`` and the library files they reference to a ZIP at ``path``."""
        if path.suffix.lower() != ".zip":
            path = path.with_suffix(".zip")
        payload = export_preset_bundle(self.snapshot(), presets)
        try:
            write_preset_archive(path, payload, library_media_files(preset_asset_ids(presets)))
        except (OSError, zipfile.LargeZipFile) as exc:
            logger.warning("Prompt preset export to %s failed: %s", path, exc)
            app.push_error_message(_T("Could not write the preset file"))
            return
        app.push_success_message(_T("Exported {count} presets").format(count=len(presets)))

    @staticmethod
    def _reorder_chip(group_id: str, label: str) -> ReorderDrop | None:
        """Let a group chip be dragged along the row; return the drop that landed on it."""
        reorder_source(PRESET_GROUP_ORDER, group_id, label)
        return reorder_target(PRESET_GROUP_ORDER, group_id)

    def _draw_group_chips(self, app: "AIStudio", snapshot: PromptLibrarySnapshot) -> None:
        row_x = imgui.get_cursor_pos_x()
        width = self.colors.draw_toggle(snapshot, "##PromptOptPresetColorToggle", row_x,
                                        imgui.get_content_region_avail()[0])
        self._draw_group_chip_row(app, snapshot, row_x, width)
        self.colors.draw_row(app, snapshot, "##PromptOptPresetColors")

    def _draw_group_chip_row(self, app: "AIStudio", snapshot: PromptLibrarySnapshot, row_x: float,
                             width: float) -> None:
        owner = self.owner
        gap = imgui.get_style().item_spacing[0]
        height = imgui.get_frame_height()
        pad = 12.0 * GLOBAL_SCALE
        chips = [(ALL_GROUPS, _T("All"))] + self._group_choices(snapshot)
        dragged = None if snapshot.read_only else self._dragged_preset(app, snapshot)
        add_label = "+ " + _T("Group")
        used = 0.0
        for index, (group_id, label) in enumerate(chips):
            chip_w = min(width, imgui.calc_text_size(label)[0] + pad * 2.0)
            if used and used + gap + chip_w <= width:
                imgui.same_line(0.0, gap)
                used += gap + chip_w
            else:
                used = chip_w
            selected = self.group == group_id
            if Button(owner._gallery_style(selected, navigation=True),
                      f"##PromptOptPresetGroup_{index}").size(chip_w, height).sound(
                "tab_switch"
            ).render(label):
                self.group = group_id
            if group_id != ALL_GROUPS and not snapshot.read_only:
                # Like the point library's category chips: while a preset card is dragged the
                # chip is only its group target, registered right after the chip is drawn.
                if dragged is not None:
                    self._register_group_target(app, dragged, group_id, label)
                else:
                    drop = self._reorder_chip(group_id, label)
                    if drop is not None:
                        self._mutate(app, "reorder_group", drop.source, drop.target, drop.after)
        chip_w = min(width, imgui.calc_text_size(add_label)[0] + pad * 2.0)
        if used and used + gap + chip_w <= width:
            imgui.same_line(0.0, gap)
            used += gap + chip_w
        else:
            used = chip_w
        imgui.begin_disabled(snapshot.read_only)
        if Button(owner._gallery_style(), "##PromptOptPresetAddGroup").size(chip_w, height).render(
            add_label
        ):
            self.group_form = GroupForm()
            self.form = None
        imgui.end_disabled()
        custom = next((group for group in snapshot.groups if group.id == self.group), None)
        if custom is None or snapshot.read_only:
            return
        rename, delete = draw_row_actions(
            owner._gallery_style(), "##PromptOptPresetRenameGroup", "##PromptOptPresetDeleteGroup",
            _T("Rename Group"), _T("Delete Group"), row_x, width, used,
        )
        if rename:
            self.group_form = GroupForm(custom.id, custom.label)
            self.form = None
        if delete:
            self.request_delete("group", custom.id, custom.label)

    @staticmethod
    def _dragged_preset(app: "AIStudio", snapshot: PromptLibrarySnapshot) -> PromptPreset | None:
        """The library preset a prompt drag is carrying, if any."""
        controller = get_prompt_drag(app)
        payload = controller.payload
        if (not controller.dragging or not isinstance(payload, PromptDragPayload)
                or payload.content_kind != "preset" or not payload.preset_id):
            return None
        return snapshot.find_preset(payload.preset_id)

    def _register_group_target(self, app: "AIStudio", preset: PromptPreset, group_id: str, label: str) -> None:
        """Let the group chip just drawn take a dragged preset card into its group."""
        pmin, pmax = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        accepts = preset.group_id != group_id
        preset_id = preset.id
        get_prompt_drag(app).register_target(
            f"preset-group:{group_id}", (pmin[0], pmin[1], pmax[0], pmax[1]), accepts,
            lambda _payload: self._move_to_group(app, preset_id, group_id, label),
            _T("Move to {group}").format(group=label) if accepts else _T("Already in this group"),
            priority=60,
        )

    def _move_to_group(self, app: "AIStudio", preset_id: str, group_id: str, label: str) -> bool:
        """Drop handler of a group chip; confirms the move, which "All" would not show."""
        if not self._mutate(app, "set_preset_group", preset_id, group_id):
            return False
        app.push_success_message(_T("Moved to {group}").format(group=label))
        return True

    def _draw_group_form(self, app: "AIStudio") -> None:
        form = self.group_form
        assert form is not None
        owner = self.owner
        gap = imgui.get_style().item_spacing[0]
        height = imgui.get_frame_height()
        button_w = 96.0 * GLOBAL_SCALE
        width = imgui.get_content_region_avail()[0]
        owner._muted_text(_T("Rename Group") if form.group_id else _T("New Group"))
        input_scope = push_text_input()
        imgui.set_next_item_width(max(1.0, width - (button_w + gap) * 2.0))
        submitted, form.label = ime_input.input_text_with_hint(
            "##PromptOptPresetGroupName", _T("Group name"), form.label,
            imgui.InputTextFlags.ENTER_RETURNS_TRUE,
        )
        input_scope.pop()
        form.label = form.label[:MAX_GROUP_LABEL_CHARS]
        imgui.same_line(0.0, gap)
        if Button(self._primary_style(), "##PromptOptPresetGroupSave").size(button_w, height).render(
            _T("Save")
        ) or submitted:
            self.save_group_form(app)
        imgui.same_line(0.0, gap)
        if Button(owner._gallery_style(), "##PromptOptPresetGroupCancel").size(button_w, height).sound(
            "close"
        ).render(_T("Cancel")):
            self.group_form = None
        imgui.spacing()

    def _draw_preset_form(
        self, app: "AIStudio", draft: OptimizationDraft, snapshot: PromptLibrarySnapshot,
    ) -> None:
        form = self.form
        assert form is not None
        owner = self.owner
        read_only = snapshot.read_only
        gap = imgui.get_style().item_spacing[0]
        height = imgui.get_frame_height()
        line_h = imgui.get_text_line_height()
        imgui.spacing()

        def set_cover(asset_id: str) -> None:
            if self.form is form:
                form.cover_asset_id = asset_id

        owner._muted_text(_T("Edit Preset") if form.preset_id else _T("New Preset"))
        if not read_only:
            imgui.same_line(0.0, gap)
            if self._draw_paste_cover_button(app):
                self._cover_slot.paste(app, set_cover)
        spacing_y = imgui.get_style().item_spacing[1]
        assets = library_assets()
        # The card preview sits left of the title and group rows; with no image
        # and no image reference the slot stays empty with a "+" glyph.
        fallback = preset_cover("", form.references, assets)
        self._cover_slot.draw(
            app, height * 2.0 + spacing_y, image_asset(form.cover_asset_id, assets),
            reference_texture(fallback) if fallback is not None else 0,
            not read_only, set_cover,
        )
        imgui.same_line(0.0, gap)
        imgui.begin_group()
        width = imgui.get_content_region_avail()[0]
        input_scope = push_text_input()
        imgui.set_next_item_width(width)
        _, form.title = ime_input.input_text_with_hint(
            "##PromptOptPresetTitle", _T("Title (optional)"), form.title,
        )
        form.title = form.title[:MAX_PRESET_TITLE_CHARS]
        imgui.set_next_item_width(width)
        current = self.group_label(form.group_id) if form.group_id else _T(UNGROUPED_LABEL)
        if imgui.begin_combo("##PromptOptPresetGroupPick", current):
            for group_id, label in [("", _T(UNGROUPED_LABEL))] + self._group_choices(snapshot):
                if imgui.selectable(f"{label}##{group_id}", group_id == form.group_id)[0]:
                    form.group_id = group_id
            imgui.end_combo()
        imgui.end_group()
        tiles_h = self._reference_tiles_height(form, imgui.get_content_region_avail()[0])
        note_box_h = line_h * 3.0 + imgui.get_style().frame_padding[1] * 2.0
        colors_h = line_h + spacing_y + height + spacing_y
        footer_h = height + spacing_y + line_h + spacing_y + note_box_h + spacing_y + colors_h
        text_h = max(line_h * 6.0, imgui.get_content_region_avail()[1] - footer_h - tiles_h)

        def register_drop(pmin: tuple[float, float], pmax: tuple[float, float]) -> None:
            self._register_drop_target(app, form, read_only, pmin, pmax)

        frame = self._editor.draw(
            app, "##PromptOptPresetText", form.text, form.references, assets, text_h, read_only,
            _T("Preset text inserted into the prompt"), register_drop,
        )
        input_scope.pop()
        if frame.text is not None and not read_only:
            previous = form.text
            form.text = frame.text[:MAX_PRESET_TEXT_CHARS]
            if frame.pasted:
                start, end = inserted_range(previous, form.text)
                if PRESET_MARKER_RE.search(form.text, start, end):
                    self.adopt_prompt_references(app, draft, form, start, end)
        self._draw_reference_tiles(app, form, assets, read_only)
        owner._muted_text(_T("Colors"))
        colors = self.colors.draw_assign(app, snapshot, "##PromptOptPresetFormColors", form.color_ids)
        if colors is not None and self.form is form:
            form.color_ids = colors
        owner._muted_text(_T("Note"))
        draw_item_tooltip(app, _T("Note"), (_T("Only for you: where the preset came from, how to use it. "
                                               "It is never inserted into the prompt."),),
                          hover_key="preset_form_note")
        input_scope = push_text_input()
        imgui.begin_disabled(read_only)
        _, note = ime_input.input_text_multiline("##PromptOptPresetNote", form.note, (-1.0, note_box_h),
                                                 imgui.InputTextFlags.WORD_WRAP)
        imgui.end_disabled()
        input_scope.pop()
        if not read_only:
            form.note = note[:MAX_PRESET_NOTE_CHARS]
        button_w = max(1.0, (imgui.get_content_region_avail()[0] - gap) * 0.5)
        imgui.begin_disabled(read_only or form.importing or self._cover_slot.importing
                             or not form.has_content())
        if Button(self._primary_style(), "##PromptOptPresetSave").size(button_w, height).render(
            _T("Save")
        ):
            self.save_form(app)
        imgui.end_disabled()
        imgui.same_line(0.0, gap)
        if Button(owner._gallery_style(), "##PromptOptPresetCancel").size(button_w, height).sound(
            "close"
        ).render(_T("Cancel")):
            self.form = None

    def _draw_paste_cover_button(self, app: "AIStudio") -> bool:
        """Compact text button beside the form heading that pastes the preview image."""
        theme = get_theme()
        if self._paste_theme is not theme or self._paste_style is None:
            self._paste_theme = theme
            ghost = theme.controls.buttons.ghost
            self._paste_style = text_button_style(
                ghost.fill,
                state(theme.palette.accent, hovered=theme.palette.text, disabled=theme.palette.text_disabled),
                rounding=theme.radius.control_inner,
            )
        label = _T("Paste Image")
        pad_x = 4.0 * GLOBAL_SCALE
        imgui.begin_disabled(self._cover_slot.importing)
        clicked = Button(self._paste_style, "##PromptOptPresetPasteCover").size(
            imgui.calc_text_size(label)[0] + pad_x * 2.0, imgui.get_text_line_height(),
        ).padding(pad_x, 0.0).render(label)
        imgui.end_disabled()
        draw_item_tooltip(app, _T("Paste the clipboard image as the preview image"),
                          hover_key="preset_paste_cover")
        return clicked

    def _register_drop_target(
        self, app: "AIStudio", form: PresetForm, read_only: bool,
        pmin: tuple[float, float], pmax: tuple[float, float],
    ) -> None:
        """Make the text box a drop target for assets dragged from anywhere in the studio."""
        payload = current_asset_payload(app)
        if payload is None:
            return
        accepts = (not read_only and not form.importing and accepts_payload(payload)
                   and len(form.references) < MAX_PRESET_REFERENCES)
        label = _T("Add as preset reference") if accepts else _T("Drop not supported")

        def on_drop(value: AssetDragPayload) -> bool:
            return self.form is form and self.drop_references(app, value)

        get_asset_drag(app).register_target(
            "prompt_preset_form", (pmin[0], pmin[1]), (pmax[0], pmax[1]), label, on_drop,
            accepts=accepts, priority=20,
        )

    @staticmethod
    def _reference_tiles_height(form: PresetForm, width: float) -> float:
        """Height of the status line and preview tile rows below the text box."""
        spacing = imgui.get_style().item_spacing
        status_h = imgui.get_text_line_height() + spacing[1]
        count = len(form.references)
        if not count:
            return status_h
        size = reference_tile_size()
        columns = max(1, int((width + spacing[0]) // (size + spacing[0])))
        rows = -(-count // columns)
        return rows * (size + spacing[1]) + (status_h if form.importing else 0.0)

    def _draw_reference_tiles(
        self, app: "AIStudio", form: PresetForm, assets: "dict[str, ManagedAsset]", read_only: bool,
    ) -> None:
        theme = get_theme()
        if form.importing:
            self.owner._muted_text(_T("Adding references to the asset library..."))
        elif not form.references:
            imgui.text_colored(theme.palette.text_disabled,
                               _T("Drag images, videos, audio or models here to add references"))
        if not form.references:
            return
        removed = draw_reference_tiles(app, form.references, assets, not read_only and not form.importing)
        if removed >= 0:
            self.remove_reference(form, removed)

    def _draw_cards(
        self,
        app: "AIStudio",
        draft: OptimizationDraft,
        presets: tuple[PromptPreset, ...],
        read_only: bool,
    ) -> None:
        # Inset the grid so card borders are not clipped by the child edges.
        inset = 2.0 * GLOBAL_SCALE
        imgui.set_cursor_pos((imgui.get_cursor_pos()[0] + inset, imgui.get_cursor_pos()[1] + inset))
        width = imgui.get_content_region_avail()[0] - inset * 2.0
        columns, card_w = gallery_columns(width, GLOBAL_SCALE)
        gap = _TILE_GAP * GLOBAL_SCALE
        card_h = self._tile_height(card_w)
        assets = library_assets()
        row_x = imgui.get_cursor_screen_pos()[0]
        row_y = imgui.get_cursor_screen_pos()[1]
        snapshot = self.snapshot()
        cells: list[tuple[str, tuple[float, float]]] = []
        for index, preset in enumerate(presets):
            column = index % columns
            if index and not column:
                row_y += card_h + gap
            origin = (row_x + column * (card_w + gap), row_y)
            imgui.set_cursor_screen_pos(origin)
            cover = preset_cover(preset.cover_asset_id, preset.references, assets)
            self._draw_tile(app, draft, preset, card_w, card_h, read_only, cover,
                            self.colors.rgbs(snapshot, preset.color_ids))
            cells.append((preset.id, origin))
        if not read_only:
            self._register_reorder_targets(app, cells, card_w, card_h)
        imgui.set_cursor_screen_pos((row_x, row_y + card_h))
        imgui.dummy((width, inset))

    def _register_reorder_targets(
        self, app: "AIStudio", cells: list[tuple[str, tuple[float, float]]], card_w: float, card_h: float,
    ) -> None:
        """While a preset is dragged over the grid, each other card offers insert-left, swap and insert-right.

        The zones follow the reference strip: a thin band on either edge inserts beside the card,
        the middle lets the two presets trade places.
        """
        controller = get_prompt_drag(app)
        payload = controller.payload
        if (not controller.dragging or not isinstance(payload, PromptDragPayload)
                or payload.content_kind != "preset" or not payload.preset_id):
            return
        if not imgui.is_window_hovered(imgui.HoveredFlags.ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM):
            return
        source = payload.preset_id
        window_pos, window_size = imgui.get_window_pos(), imgui.get_window_size()
        clip_top, clip_bottom = window_pos[1], window_pos[1] + window_size[1]
        edge = min(14.0 * GLOBAL_SCALE, max(6.0 * GLOBAL_SCALE, card_w * 0.18))
        for preset_id, (x, y) in cells:
            if preset_id == source:
                continue
            top, bottom = max(y, clip_top), min(y + card_h, clip_bottom)
            if bottom <= top:
                continue
            for suffix, left, right in (
                ("before", x, x + edge),
                ("swap", x + edge, x + card_w - edge),
                ("after", x + card_w - edge, x + card_w),
            ):
                controller.register_target(
                    f"preset-order:{preset_id}:{suffix}", (left, top, right, bottom), True,
                    lambda _payload, target=preset_id, mode=suffix: self._drop_reorder(app, source, target, mode),
                    _T("Swap") if suffix == "swap" else _T("Move"),
                    priority=40,
                )

    def _drop_reorder(self, app: "AIStudio", source: str, target: str, mode: str) -> bool:
        """Apply one preset-grid drop: ``before``/``after`` insert beside ``target``, ``swap`` trades places."""
        if mode == "swap":
            return self._mutate(app, "swap_presets", source, target)
        return self._mutate(app, "reorder_preset", source, target, mode == "after")

    @staticmethod
    def _tile_height(width: float) -> float:
        """A card-style preset: a 3:4 cover above the title and first text line, like a point card."""
        return width * 4.0 / 3.0 + imgui.get_text_line_height() * 2.0 + 29.0 * GLOBAL_SCALE

    def _draw_tile(
        self,
        app: "AIStudio",
        draft: OptimizationDraft,
        preset: PromptPreset,
        width: float,
        height: float,
        read_only: bool,
        cover: "ManagedAsset | None",
        colors: list[Rgb],
    ) -> None:
        """Card-style preset: click inserts it, hover offers edit and delete; colors show as dots."""
        owner = self.owner
        theme = get_theme()
        scale = GLOBAL_SCALE
        pad = 12.0 * scale
        line_h = imgui.get_text_line_height()
        origin = imgui.get_cursor_screen_pos()
        pmin = (origin[0], origin[1])
        pmax = (origin[0] + width, origin[1] + height)
        draw_list = imgui.get_window_draw_list()
        imgui.set_next_item_allow_overlap()
        clicked = imgui.invisible_button(f"##PromptOptPresetTile_{preset.id}", (width, height))
        if not imgui.is_item_visible():
            return
        body_hovered = imgui.is_item_hovered()
        dragging = self._draw_drag_source(app, draft, preset, cover)
        can_insert = owner._target_is_current(app, draft) and not draft.running
        if clicked and can_insert:
            self.insert(app, draft, preset)
        # While anything is dragged the drop outline is the only frame on the grid.
        drag_active = get_prompt_drag(app).dragging
        hovered = not drag_active and mouse_hovering_rect(pmin, pmax, allow_when_blocked_by_active_item=True)
        draw_smooth_rect_filled(
            draw_list, pmin, pmax,
            imgui.get_color_u32(theme.palette.surface_hovered if hovered else theme.palette.surface),
            theme.radius.card, target="surfaces",
        )
        cover_max = (pmax[0], pmin[1] + width * 4.0 / 3.0)
        if cover is not None:
            _draw_top_cover(draw_list, reference_texture(cover), pmin, cover_max,
                            imgui.get_color_u32((1.0, 1.0, 1.0, 1.0)), theme.radius.card)
        else:
            # No image: the cover shows the start of the preset text instead.
            draw_list.add_rect_filled(pmin, cover_max, imgui.get_color_u32(theme.palette.bg_base),
                                      theme.radius.card, imgui.DrawFlags.ROUND_CORNERS_TOP)
            excerpt = strip_preset_markers(preset.text)[:_TILE_EXCERPT_CHARS].strip()
            if excerpt:
                inner = (pmin[0] + pad, pmin[1] + pad, cover_max[0] - pad, cover_max[1] - pad)
                draw_list.add_text(imgui.get_font(), imgui.get_font_size(), (inner[0], inner[1]),
                                   imgui.get_color_u32(theme.palette.text_muted), excerpt,
                                   inner[2] - inner[0], inner)
        x, right = pmin[0] + pad, pmax[0] - pad
        y = cover_max[1] + pad
        title = preset.display_title() or _T("Untitled")
        meta = [self.group_label(preset.group_id)] if self.group == ALL_GROUPS else []
        if preset.references:
            meta.append(_T("{count} refs").format(count=len(preset.references)))
        meta_text = " · ".join(item for item in meta if item)
        title_right = right
        if meta_text:
            meta_w = min((right - x) * 0.45, imgui.calc_text_size(meta_text)[0])
            title_right = right - meta_w - 8.0 * scale
            draw_ellipsized_text(draw_list, (right - meta_w, y), (right, y + line_h), meta_text,
                                 theme.palette.text_muted)
        draw_ellipsized_text(draw_list, (x, y), (title_right, y + line_h), title, theme.palette.text)
        y += line_h + 5.0 * scale
        # A noted preset shows its note here; others show the start of the text.
        note = " ".join(preset.note.split())
        footer_right = right
        if colors:
            dots_w = draw_color_dots(draw_list, (right, y + line_h * 0.5), colors, radius=dot_radius(),
                                     right_aligned=True)
            footer_right = right - dots_w - 6.0 * scale
        footer = note or self._preview(preset, footer_right - x)[0]
        draw_ellipsized_text(draw_list, (x, y), (footer_right, y + line_h), footer, theme.palette.text_muted)
        draw_smooth_rect(
            draw_list, pmin, pmax,
            imgui.get_color_u32(theme.palette.accent if hovered else theme.palette.border),
            theme.radius.card, 1.0 * scale, target="surfaces",
        )
        badge_r = 13.0 * scale
        if hovered and not read_only:
            icon_w = badge_r * 2.0
            icon_gap = 4.0 * scale
            imgui.set_cursor_screen_pos((pmax[0] - pad - icon_w * 2.0 - icon_gap, pmin[1] + pad))
            for slot, key in enumerate(("edit", "delete")):
                if slot:
                    imgui.same_line(0.0, icon_gap)
                if IconButton(self._icon_style(key == "delete"), f"##PromptOptPresetTile_{key}_{preset.id}").size(
                    icon_w, icon_w
                ).icon_size(16.0 * scale).render(material_icon(key)):
                    if key == "edit":
                        self.start_edit(preset)
                    else:
                        self.request_delete("preset", preset.id, preset.display_title())
                draw_item_tooltip(app, _T("Edit") if key == "edit" else _T("Delete"),
                                  hover_key=f"preset_tile_{key}_{preset.id}")
        if body_hovered and not dragging:
            self._draw_hover_preview(app, preset, title, cover, (pmin, pmax))
        imgui.set_cursor_screen_pos(pmin)
        imgui.dummy((width, height))

    @staticmethod
    def _draw_drag_source(
        app: "AIStudio", draft: OptimizationDraft, preset: PromptPreset, cover: "ManagedAsset | None",
    ) -> bool:
        """Make the last item (the card body) drag the preset; return whether it is dragging."""
        if not imgui.is_item_active():
            return False
        preview = strip_preset_markers(preset.text) or preset.display_title() or _T("Untitled")
        try:
            payload = PromptDragPayload(mode=draft.mode, content_kind="preset", prompt_fragment=preview,
                                        preset_id=preset.id)
        except PromptDragPayloadError as exc:
            logger.debug("Preset %s cannot be dragged: %s", preset.id, exc)
            return False
        controller = get_prompt_drag(app)
        was_dragging = controller.dragging
        if not controller.begin_drag_drop_source(payload):
            return False
        if cover is not None and not was_dragging:
            # The ghost shows the preset's preview image, like a dragged reference image.
            texture = reference_texture(cover)
            info = TexturePool.get_tex(texture) if texture else None
            controller.set_preview_image(texture, info.width / max(info.height, 1) if info else 1.0)
        controller.end_drag_drop_source()
        return True

    @staticmethod
    def _draw_hover_preview(
        app: "AIStudio", preset: PromptPreset, title: str, cover: "ManagedAsset | None",
        anchor: tuple[tuple[float, float], tuple[float, float]],
    ) -> None:
        """Queue a hover card with the preset's preview image and full text beside the card."""
        text = strip_preset_markers(preset.text).strip()
        if len(text) > _HOVER_TEXT_CHARS:
            text = text[:_HOVER_TEXT_CHARS].rstrip() + "…"
        note = preset.note.strip()
        note_label = _T("Note")

        def draw() -> None:
            # Texture work waits until the preview actually opens.
            texture = reference_texture(cover) if cover is not None else 0
            info = TexturePool.get_tex(texture) if texture else None
            aspect = info.width / max(info.height, 1) if info else 1.0
            app.font_manager.push_content_font()
            safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
            try:
                with anchored_tooltip_window(anchor, safe, f"preset:{preset.id}"):
                    padding_x = imgui.get_style().window_padding[0]
                    width_limit = max(1.0, min(_HOVER_MAX_WIDTH * GLOBAL_SCALE,
                        app.screen_width - 40.0 * GLOBAL_SCALE - padding_x * 2.0))
                    content_width = min(width_limit, max(
                        imgui.calc_text_size(line)[0]
                        for line in (title, *text.splitlines(), *note.splitlines(), "")
                    ))
                    image_w = image_h = 0.0
                    if texture:
                        image_w = min(_HOVER_IMAGE_SIZE * GLOBAL_SCALE, width_limit)
                        image_h = min(image_w / aspect, app.screen_height * _HOVER_IMAGE_MAX_SCREEN_RATIO)
                        image_w = image_h * aspect
                        content_width = max(content_width, image_w)
                    content_x = imgui.get_cursor_pos_x()
                    imgui.dummy((content_width, 0.0))
                    imgui.push_text_wrap_pos(content_x + content_width)
                    try:
                        imgui.text_wrapped(title)
                        if note:
                            # The note leads: it says what the preset is for before its content.
                            imgui.push_style_color(imgui.Col.TEXT, get_theme().palette.text_muted)
                            imgui.text(note_label)
                            imgui.pop_style_color()
                            imgui.text_wrapped(note)
                            if texture or text:
                                imgui.separator()
                        if texture:
                            imgui.set_cursor_pos_x(content_x + (content_width - image_w) * 0.5)
                            imgui.image(texture, (image_w, image_h))
                            imgui.set_cursor_pos_x(content_x)
                        if text:
                            imgui.push_style_color(imgui.Col.TEXT, get_theme().palette.text_muted)
                            imgui.text_wrapped(text)
                            imgui.pop_style_color()
                    finally:
                        imgui.pop_text_wrap_pos()
            finally:
                app.font_manager.pop_font()

        request_custom_hover(draw)

    def _preview(self, preset: PromptPreset, width: float) -> tuple[str, str]:
        key = (preset.id, preset.updated_at, int(width), int(imgui.get_font_size() * 10.0))
        cached = self._preview_cache.get(key)
        if cached is None:
            if len(self._preview_cache) > 1024:
                self._preview_cache.clear()
            cached = preview_lines(preset.text, width, self._measure)
            self._preview_cache[key] = cached
        return cached

    # ------------------------------------------------------------------
    # Custom optimization rules (drawn inside the optimizer editor)
    # ------------------------------------------------------------------

    def draw_rules_editor(self, app: "AIStudio", draft: OptimizationDraft) -> None:
        owner = self.owner
        theme = get_theme()
        mode = draft.mode
        snapshot = self.snapshot()
        saved = snapshot.rules_for(mode)
        current = self.rules_edit.get(mode, saved)
        dirty = current != saved
        status = (_T("Unsaved changes") if dirty else _T("On") if saved.strip() else "")
        label = ("v " if self.rules_expanded else "> ") + _T("Custom Optimization Rules")
        if status:
            label = f"{label}  ({status})"
        width = imgui.get_content_region_avail()[0]
        if Button(owner._gallery_style(), "##PromptOptRulesToggle").size(
            width, imgui.get_frame_height()
        ).align(0.0, 0.5).padding(12.0 * GLOBAL_SCALE, 0.0).render(label):
            self.rules_expanded = not self.rules_expanded
        if not self.rules_expanded:
            return
        owner._wrapped_colored_text(
            _T("Added after the built-in rules for {mode} prompts. Placeholders and the output "
               "format stay protected.").format(mode=_T(_MODE_LABELS.get(mode, mode))),
            theme.palette.text_muted,
        )
        line_h = imgui.get_text_line_height()
        input_scope = push_text_input()
        imgui.begin_disabled(snapshot.read_only)
        changed, value = ime_input.input_text_multiline(
            "##PromptOptRules", current, (-1.0, line_h * 4.0), imgui.InputTextFlags.WORD_WRAP,
        )
        imgui.end_disabled()
        input_scope.pop()
        if changed:
            self.rules_edit[mode] = value[:MAX_CUSTOM_RULES_CHARS]
        if not current:
            owner._draw_input_hint(_T("E.g. Always keep the original art style keywords"))
        gap = imgui.get_style().item_spacing[0]
        height = imgui.get_frame_height()
        button_w = max(1.0, (imgui.get_content_region_avail()[0] - gap) * 0.5)
        imgui.begin_disabled(snapshot.read_only or not dirty)
        if Button(self._primary_style(), "##PromptOptRulesSave").size(button_w, height).render(
            _T("Save Rules")
        ):
            if self._mutate(app, "set_rules", mode, current):
                self.rules_edit.pop(mode, None)
                app.push_success_message(_T("Optimization rules saved"))
        imgui.end_disabled()
        imgui.same_line(0.0, gap)
        imgui.begin_disabled(snapshot.read_only or not (saved.strip() or dirty))
        if Button(owner._gallery_style(), "##PromptOptRulesReset").size(button_w, height).render(
            _T("Reset")
        ):
            if saved.strip():
                self.request_delete("rules", mode, _T(_MODE_LABELS.get(mode, mode)))
            else:
                self.rules_edit.pop(mode, None)
        imgui.end_disabled()

    # ------------------------------------------------------------------
    # Confirmation dialog (drawn every frame by the window)
    # ------------------------------------------------------------------

    def draw_dialog(self, app: "AIStudio") -> None:
        pending = self._pending
        if self._open_requested:
            self._open_requested = False
            imgui.open_popup(DELETE_POPUP_ID, imgui.PopupFlags.NO_REOPEN)
        titles = {
            "preset": "Delete preset?",
            "group": "Delete group?",
            "rules": "Reset optimization rules?",
            "point_group": "Delete category?",
            "point": "Delete point?",
            "point_reset": "Reset point?",
            "color": "Delete color?",
        }
        title = titles.get(pending.kind, "Delete preset?") if pending is not None else "Delete preset?"
        opened, closed = self.dialog.begin(app, title, "common/status/info")
        try:
            if not opened:
                if pending is not None and not imgui.is_popup_open(DELETE_POPUP_ID):
                    self._pending = None
                return
            if closed or pending is None:
                imgui.close_current_popup()
                self._pending = None
                return
            if pending.kind == "preset":
                message = _T('Delete "{name}"? This cannot be undone.').format(name=pending.label)
            elif pending.kind == "group":
                message = _T('Delete the group "{name}"? Its presets become ungrouped.').format(
                    name=pending.label)
            elif pending.kind == "point_group":
                message = _T('Delete the category "{name}" and the points in it? This cannot be undone.').format(
                    name=pending.label)
            elif pending.kind == "point":
                message = _T('Delete the point "{name}"? This cannot be undone.').format(name=pending.label)
            elif pending.kind == "color":
                message = _T("Delete this color? It is removed from every preset and point that uses it.")
            elif pending.kind == "point_reset":
                message = _T('Restore the default wording of "{name}"? Your edits are discarded.').format(
                    name=pending.label)
            else:
                message = _T("Clear the custom optimization rules for {mode} prompts?").format(
                    mode=pending.label)
            imgui.text_wrapped(message)
            confirm_label = _T("Reset") if pending.kind in ("rules", "point_reset") else _T("Delete")
            choice = self.dialog.actions((
                DialogAction("cancel", _T("Cancel"), "##PromptOptPresetConfirmCancel"),
                DialogAction("confirm", confirm_label, "##PromptOptPresetConfirmOk",
                             tone="danger", sound="delete"),
            ))
            if choice:
                imgui.close_current_popup()
                self._pending = None
                if choice == "confirm":
                    self._confirm_delete(app, pending)
        finally:
            self.dialog.end()


def preset_cover(
    cover_asset_id: str, references: list[PresetReference], assets: "dict[str, ManagedAsset]",
) -> "ManagedAsset | None":
    """The chosen preview image, else the first image, video or model reference still in the library."""
    chosen = image_asset(cover_asset_id, assets)
    if chosen is not None:
        return chosen
    for reference in references:
        if reference.media_kind not in _COVER_KINDS:
            continue
        asset = assets.get(reference.asset_id)
        if asset is not None and not asset.hidden:
            return asset
    return None


def _draw_top_cover(
    draw_list: imgui.DrawList, texture: int, lo: tuple[float, float], hi: tuple[float, float],
    color: int, rounding: float,
) -> None:
    """Fill a card's top cover area with the texture center-cropped to fit."""
    info = TexturePool.get_tex(texture)
    aspect = info.width / max(info.height, 1) if info else 1.0
    target = (hi[0] - lo[0]) / max(hi[1] - lo[1], 1.0)
    if aspect > target:
        visible = target / aspect
        uv0, uv1 = ((1.0 - visible) * 0.5, 0.0), ((1.0 + visible) * 0.5, 1.0)
    else:
        visible = aspect / target
        uv0, uv1 = (0.0, (1.0 - visible) * 0.5), (1.0, (1.0 + visible) * 0.5)
    draw_list.add_image_rounded(texture, lo, hi, uv0, uv1, color, rounding, imgui.DrawFlags.ROUND_CORNERS_TOP)


def draw_row_actions(
    style: TextButtonStyle, first_id: str, second_id: str, first_label: str, second_label: str,
    row_x: float, width: float, used: float,
) -> tuple[bool, bool]:
    """Two buttons at the right end of a chip row, or on the next line when the row is full.

    ``row_x`` is the row's start cursor x and ``used`` the width its chips take.
    """
    gap = imgui.get_style().item_spacing[0]
    height = imgui.get_frame_height()
    pad = 12.0 * GLOBAL_SCALE
    first_w = imgui.calc_text_size(first_label)[0] + pad * 2.0
    second_w = imgui.calc_text_size(second_label)[0] + pad * 2.0
    buttons_w = first_w + gap + second_w
    if used and used + gap + buttons_w <= width:
        imgui.same_line(0.0, gap)
    imgui.set_cursor_pos_x(row_x + max(0.0, width - buttons_w))
    first = Button(style, first_id).size(first_w, height).render(first_label)
    imgui.same_line(0.0, gap)
    second = Button(style, second_id).size(second_w, height).render(second_label)
    return first, second
