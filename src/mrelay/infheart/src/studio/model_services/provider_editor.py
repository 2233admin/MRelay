"""One-stop editor for a custom model provider and its model list.

The draft (``ProviderDraft``) holds unsaved provider fields, custom headers and
model rows, and saves them with ``AgentConfig.save_provider_with_models`` in one
atomic write. ``ProviderEditorDialog`` draws the draft in a ``ModalDialog``:
fetching models uses the unsaved address, key and headers, and any fetch or
save error stays in a danger banner until the next attempt instead of closing
the dialog. Owners call ``open`` from their UI and ``draw`` every frame in the
same ID stack (as a child of their own modal when they are one).
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Literal

from slimgui import imgui

from ...i18n import _T
from ...logger import logger
from ..agent.config import AgentConfig, ProviderModelDraft
from ..agent.model_capabilities import infer_supports_vision
from ..agent.provider_discovery import fetch_openai_models
from ..agent.request_headers import (
    HeaderConfigError,
    default_provider_headers,
    provider_headers,
    resolve_request_headers,
    validate_header_entries,
)
from ..gui.app.style_scopes import push_text_input
from ..gui.app.themes import Theme, get_theme
from ..gui.app.themes.const import _TRANSPARENT
from ..gui.app.themes.scheme import state
from ..gui.components.banner import BannerSpec, BannerTone, draw_banner
from ..gui.components.loading_spinner import draw_loading_spinner
from ..gui.controls import (
    Button,
    Dropdown,
    IconButton,
    IconButtonStyle,
    TextButtonStyle,
    Toggle,
    dropdown_style,
    icon_button_style,
    text_button_style,
)
from ..gui.dialog import DialogAction, DialogHost, ModalDialog
from ..gui.dialog_layout import DETAIL_WIDTH
from ..gui.material_symbols import material_icon
from ..gui.tooltip import request_item_tooltip
from ..gui import ime_text_input as ime_input

POPUP_ID = "##ProviderEditor"
ApiMode = Literal["", "chat_completions", "responses"]
_API_MODES: tuple[tuple[ApiMode, str], ...] = (
    ("", "Automatic"),
    ("chat_completions", "Chat Completions"),
    ("responses", "Responses"),
)
# Rows shown before the model list scrolls inside the dialog.
_VISIBLE_MODEL_ROWS = 8
# A model list this long gets a search box.
_SEARCH_THRESHOLD = 8


@dataclass
class ModelRow:
    """One model in the draft; unchecked rows are dropped on save."""

    id: str
    original_id: str = ""
    included: bool = True
    supports_vision: bool = False
    context_window: int = 0
    max_output_tokens: int = 0


@dataclass
class HeaderRow:
    name: str = ""
    value: str = ""


def _api_mode(value: str) -> ApiMode:
    mode = str(value or "").strip().lower()
    if mode == "responses":
        return "responses"
    if mode in {"chat", "chat_completion", "chat_completions"}:
        return "chat_completions"
    return ""


def _token_limit(value: int | str | float | bool | None) -> int:
    return value if type(value) is int and value > 0 else 0


@dataclass
class ProviderDraft:
    """Unsaved provider fields, headers and models; free of any UI state."""

    original_name: str = ""
    name: str = ""
    base_url: str = ""
    api_key: str = ""
    api_mode: ApiMode = ""
    headers: list[HeaderRow] = field(default_factory=list)
    models: list[ModelRow] = field(default_factory=list)
    # Headers in effect when the draft opened; unchanged rows keep the saved state.
    initial_headers: dict[str, str] = field(default_factory=dict)
    saved_provider: dict | None = None

    @classmethod
    def new(cls) -> ProviderDraft:
        return cls()

    @classmethod
    def from_provider(cls, provider: dict) -> ProviderDraft:
        """A draft of a saved provider snapshot from ``AgentConfig.list_provider_configs``."""
        headers = provider_headers(provider)
        rows: list[ModelRow] = []
        models = provider.get("models")
        for model in models if isinstance(models, list) else ():
            if not isinstance(model, dict):
                continue
            identifier = str(model.get("id", "")).strip()
            if not identifier or any(row.id == identifier for row in rows):
                continue
            rows.append(ModelRow(
                id=identifier,
                original_id=identifier,
                supports_vision=bool(model.get("supports_vision", infer_supports_vision(identifier))),
            ))
        name = str(provider.get("name", "")).strip()
        return cls(
            original_name=name,
            name=name,
            base_url=str(provider.get("base_url", "")).strip(),
            api_key=str(provider.get("api_key", "")).strip(),
            api_mode=_api_mode(str(provider.get("api_mode", ""))),
            headers=[HeaderRow(key, value) for key, value in headers.items()],
            models=rows,
            initial_headers=dict(headers),
            saved_provider=provider,
        )

    @property
    def editing(self) -> bool:
        return bool(self.original_name)

    def selected_count(self) -> int:
        return sum(1 for row in self.models if row.included)

    def header_entries(self) -> dict[str, str]:
        """Filled header rows; raises ``ValueError`` on a repeated or invalid name."""
        entries: dict[str, str] = {}
        for row in self.headers:
            name = row.name.strip()
            if not name:
                continue
            if any(existing.lower() == name.lower() for existing in entries):
                raise ValueError(_T("Header '{name}' is declared more than once").format(name=name))
            entries[name] = row.value.strip()
        try:
            return validate_header_entries(entries, allow_empty_values=False)
        except HeaderConfigError as exc:
            raise ValueError(str(exc)) from exc

    def saved_headers(self) -> dict[str, str] | None:
        """Headers to save: None while the rows still show what the draft opened with."""
        headers = self.header_entries()
        return None if headers == self.initial_headers else headers

    def request_headers(self) -> dict[str, str]:
        """Headers a fetch sends, including the host default a new provider starts with."""
        headers = self.saved_headers()
        if headers is None:
            headers = (provider_headers({**self.saved_provider, "base_url": self.base_url})
                       if self.saved_provider is not None else default_provider_headers(self.base_url))
        return resolve_request_headers(headers, "")

    def connection_problem(self) -> str:
        """Why the address or key cannot be used yet; empty when both can."""
        url = self.base_url.strip()
        if not url.startswith(("http://", "https://")):
            return _T("Enter an API address starting with http:// or https://")
        if not self.api_key.strip():
            return _T("Enter the API key")
        return ""

    def add_model(self, model_id: str) -> str:
        """Append a checked model row; returns a problem message, or empty on success."""
        identifier = model_id.strip()
        if not identifier:
            return _T("Enter a model ID")
        if any(row.id == identifier for row in self.models):
            return _T("Model '{model}' is already in the list").format(model=identifier)
        self.models.append(ModelRow(id=identifier, supports_vision=infer_supports_vision(identifier)))
        return ""

    def rename_model(self, index: int, model_id: str) -> str:
        identifier = model_id.strip()
        if not identifier:
            return _T("Enter a model ID")
        if any(row.id == identifier for position, row in enumerate(self.models) if position != index):
            return _T("Model '{model}' is already in the list").format(model=identifier)
        self.models[index].id = identifier
        return ""

    def merge_fetched(self, entries: list[dict]) -> int:
        """Merge a fetched catalog; returns how many models were new.

        An empty list takes every fetched model checked. Otherwise new models
        are appended unchecked so a long catalog never floods the picker, and
        known models only refresh their token limits.
        """
        take_all = not self.models
        by_id = {row.id: row for row in self.models}
        added = 0
        for entry in entries:
            identifier = str(entry.get("id", "")).strip()
            if not identifier:
                continue
            row = by_id.get(identifier)
            if row is None:
                row = ModelRow(id=identifier, included=take_all,
                               supports_vision=infer_supports_vision(identifier))
                self.models.append(row)
                by_id[identifier] = row
                added += 1
            row.context_window = _token_limit(entry.get("context_window")) or row.context_window
            row.max_output_tokens = _token_limit(entry.get("max_output_tokens")) or row.max_output_tokens
        return added

    def problem(self, config: AgentConfig) -> str:
        """The first reason the draft cannot be saved, worded for the dialog; empty when it can."""
        name = self.name.strip()
        if not name:
            return _T("Enter a provider name")
        if "/" in name:
            return _T("Provider name cannot contain '/'")
        if name != self.original_name and config.get_provider_config(name) is not None:
            return _T("A provider with this name already exists")
        problem = self.connection_problem()
        if problem:
            return problem
        try:
            self.header_entries()
        except ValueError as exc:
            return str(exc)
        return ""

    def save(self, config: AgentConfig) -> str:
        """Write the draft; returns the saved provider name. Raises ``ValueError``/``OSError``."""
        problem = self.problem(config)
        if problem:
            raise ValueError(problem)
        name = self.name.strip()
        config.save_provider_with_models(
            name,
            base_url=self.base_url,
            api_key=self.api_key,
            api_mode=self.api_mode,
            original_name=self.original_name,
            extra_headers=self.saved_headers(),
            models=[ProviderModelDraft(
                id=row.id,
                supports_vision=row.supports_vision,
                original_id=row.original_id,
                context_window=row.context_window,
                max_output_tokens=row.max_output_tokens,
            ) for row in self.models if row.included],
        )
        return name


@dataclass
class _FetchJob:
    done: threading.Event = field(default_factory=threading.Event)
    models: list[dict] = field(default_factory=list)
    error: str = ""


def _run_fetch(job: _FetchJob, base_url: str, api_key: str, headers: dict[str, str]) -> None:
    try:
        job.models = fetch_openai_models(base_url, api_key, extra_headers=headers)
    except Exception as exc:  # The worker reports every failure back to the dialog.
        logger.warning("Provider model fetch failed: %s", exc)
        job.error = str(exc) or type(exc).__name__
    finally:
        job.done.set()


@dataclass(frozen=True)
class _Visuals:
    theme: Theme
    ghost: IconButtonStyle
    secondary: TextButtonStyle


class ProviderEditorDialog:
    """Modal editor for one provider and its models; never closes on an error."""

    def __init__(self, popup_id: str = POPUP_ID) -> None:
        self._dialog = ModalDialog(popup_id, popup_id + "Header", width=DETAIL_WIDTH)
        self._mode_dropdown = Dropdown(dropdown_style(), popup_id + "ApiMode")
        self.draft: ProviderDraft | None = None
        self.error = ""
        self.notice = ""
        self._open_requested = False
        self._fetch_on_open = False
        self._job: _FetchJob | None = None
        self._headers_open = False
        self._new_model = ""
        self._search = ""
        self._renaming = -1
        self._rename_text = ""
        self._rename_focus = False
        self._visuals: _Visuals | None = None
        self.saved_name = ""

    # ------------------------------------------------------------------
    def open(self, config: AgentConfig, provider_name: str = "") -> None:
        """Start a draft of ``provider_name`` (empty: a new provider); ``draw`` shows it."""
        provider = config.get_provider_config(provider_name) if provider_name else None
        self.draft = ProviderDraft.from_provider(provider) if provider is not None else ProviderDraft.new()
        self.error = ""
        self.notice = ""
        self._job = None
        self._headers_open = bool(self.draft.headers) and self.draft.editing
        self._new_model = ""
        self._search = ""
        self._renaming = -1
        self.saved_name = ""
        self._open_requested = True

    @property
    def is_open(self) -> bool:
        return self._open_requested or imgui.is_popup_open(self._dialog.popup_id)

    @property
    def fetching(self) -> bool:
        return self._job is not None and not self._job.done.is_set()

    def start_fetch(self) -> bool:
        """Fetch the catalog with the draft's unsaved address, key and headers."""
        draft = self.draft
        if draft is None or self.fetching:
            return False
        problem = draft.connection_problem()
        headers: dict[str, str] = {}
        if not problem:
            try:
                headers = draft.request_headers()
            except ValueError as exc:
                problem = str(exc)
        if problem:
            self.error = problem
            return False
        self.error = ""
        self.notice = ""
        job = _FetchJob()
        self._job = job
        threading.Thread(target=_run_fetch, args=(job, draft.base_url.strip(), draft.api_key.strip(), headers),
                         name="ProviderEditorFetch", daemon=True).start()
        return True

    def poll(self) -> None:
        """Merge a finished fetch into the draft."""
        job, draft = self._job, self.draft
        if job is None or not job.done.is_set():
            return
        self._job = None
        if draft is None:
            return
        if job.error:
            self.error = _T("Couldn't fetch models: {error}").format(error=job.error)
            return
        added = draft.merge_fetched(job.models)
        self.notice = _T("Fetched {count} models, {added} new").format(count=len(job.models), added=added)

    def save(self, config: AgentConfig) -> bool:
        draft = self.draft
        if draft is None:
            return False
        try:
            self.saved_name = draft.save(config)
        except (OSError, ValueError) as exc:
            self.error = str(exc)
            return False
        self.error = ""
        return True

    # ------------------------------------------------------------------
    def draw(self, host: DialogHost, config: AgentConfig) -> bool:
        """Draw the dialog when open; returns True on the frame a save succeeds."""
        if self._open_requested:
            self._open_requested = False
            imgui.open_popup(self._dialog.popup_id)
        draft = self.draft
        if draft is None:
            return False
        self.poll()
        theme = get_theme()
        title = _T("Edit Provider") if draft.editing else _T("Add custom provider")
        saved = False
        opened, closed = self._dialog.begin(host, title, "settings/categories/agent", theme=theme)
        try:
            if closed:
                imgui.close_current_popup()
            elif opened:
                visuals = self._resolve_visuals(theme)
                self._draw_fields(draft, visuals)
                self._dialog.gap(6)
                self._draw_models(draft, visuals, theme)
                if self.error:
                    self._dialog.gap(4)
                    width = imgui.get_content_region_avail()[0]
                    draw_banner(self._dialog.popup_id + "Error",
                                BannerSpec(self.error, BannerTone.DANGER, material_icon("warning")),
                                width, unit=self._dialog.unit, theme=theme)
                    if imgui.is_item_hovered():
                        request_item_tooltip(self.error, max_width=self._dialog.px(520))
                choice = self._dialog.actions((
                    DialogAction("cancel", _T("Cancel"), self._dialog.popup_id + "Cancel", sound="close"),
                    DialogAction("save", _T("Save"), self._dialog.popup_id + "Save", tone="primary"),
                ), theme=theme)
                if choice == "cancel":
                    imgui.close_current_popup()
                elif choice == "save" and self.save(config):
                    saved = True
                    imgui.close_current_popup()
        finally:
            self._dialog.end()
        return saved

    def _resolve_visuals(self, theme: Theme) -> _Visuals:
        visuals = self._visuals
        if visuals is None or visuals.theme is not theme:
            palette = theme.palette
            buttons = theme.controls.buttons
            visuals = _Visuals(
                theme=theme,
                ghost=icon_button_style(state(_TRANSPARENT, palette.input_area_bg, palette.input_area_bg),
                                        state(palette.text_muted, palette.text, palette.text),
                                        rounding=theme.radius.control_inner),
                secondary=text_button_style(buttons.secondary.fill, buttons.secondary.label,
                                            rounding=theme.radius.pill),
            )
            self._visuals = visuals
        return visuals

    def _label(self, text: str, label_w: float) -> None:
        imgui.align_text_to_frame_padding()
        imgui.text_disabled(text)
        imgui.same_line(label_w)

    def _draw_fields(self, draft: ProviderDraft, visuals: _Visuals) -> None:
        ident = self._dialog.popup_id
        label_w = self._dialog.px(132)
        scope = push_text_input()
        try:
            self._label(_T("Provider name"), label_w)
            imgui.set_next_item_width(-imgui.FLT_MIN)
            _, draft.name = ime_input.input_text_with_hint(ident + "Name", _T("e.g. my-openai"), draft.name)
            self._label(_T("API address"), label_w)
            imgui.set_next_item_width(-imgui.FLT_MIN)
            _, draft.base_url = ime_input.input_text_with_hint(ident + "Url", "https://api.example.com/v1",
                                                            draft.base_url)
            self._label(_T("API Key"), label_w)
            imgui.set_next_item_width(-imgui.FLT_MIN)
            _, draft.api_key = ime_input.input_text_with_hint(ident + "Key", "sk-...", draft.api_key,
                                                           imgui.InputTextFlags.PASSWORD)
        finally:
            scope.pop()
        self._label(_T("Default API mode"), label_w)
        items = [(value, _T(label)) for value, label in _API_MODES]
        preview = next(label for value, label in items if value == draft.api_mode)
        changed, mode = self._mode_dropdown.size(-1, imgui.get_frame_height()).render(preview, items,
                                                                                      draft.api_mode)
        if changed:
            draft.api_mode = _api_mode(str(mode))
        self._draw_headers(draft, visuals)

    def _draw_headers(self, draft: ProviderDraft, visuals: _Visuals) -> None:
        ident = self._dialog.popup_id
        side = imgui.get_frame_height()
        icon = material_icon("collapse" if self._headers_open else "expand")
        if (IconButton(visuals.ghost, ident + "HeadersToggle").size(side, side).icon_size(side * .6)
                .sound("button").render(icon)):
            self._headers_open = not self._headers_open
        imgui.same_line()
        imgui.align_text_to_frame_padding()
        count = sum(1 for row in draft.headers if row.name.strip())
        imgui.text(_T("Custom headers ({count})").format(count=count))
        if not self._headers_open:
            return
        gap = imgui.get_style().item_spacing[0]
        width = imgui.get_content_region_avail()[0]
        field_w = max(1.0, (width - side - gap * 2.0) * .5)
        remove = -1
        for index, row in enumerate(draft.headers):
            imgui.push_id(f"header_{index}")
            scope = push_text_input()
            imgui.set_next_item_width(field_w)
            _, row.name = ime_input.input_text_with_hint("##name", _T("Name"), row.name)
            imgui.same_line(0.0, gap)
            imgui.set_next_item_width(field_w)
            _, row.value = ime_input.input_text_with_hint("##value", _T("Value"), row.value)
            scope.pop()
            imgui.same_line(0.0, gap)
            if (IconButton(visuals.ghost, "##remove").size(side, side).icon_size(side * .55)
                    .sound("button").render(material_icon("delete"))):
                remove = index
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Remove header"))
            imgui.pop_id()
        if remove >= 0:
            del draft.headers[remove]
        add_label = _T("Add header")
        add_w = imgui.calc_text_size(add_label)[0] + self._dialog.px(28)
        if Button(visuals.secondary, ident + "AddHeader").size(add_w, side).sound("button").render(add_label):
            draft.headers.append(HeaderRow())

    def _draw_models(self, draft: ProviderDraft, visuals: _Visuals, theme: Theme) -> None:
        ident = self._dialog.popup_id
        side = imgui.get_frame_height()
        gap = imgui.get_style().item_spacing[0]
        imgui.separator()
        imgui.align_text_to_frame_padding()
        imgui.text(_T("Models ({selected}/{total} selected)").format(
            selected=draft.selected_count(), total=len(draft.models)))
        fetch_label = _T("Fetch models")
        fetch_w = imgui.calc_text_size(fetch_label)[0] + self._dialog.px(28)
        right = imgui.get_cursor_pos_x() + imgui.get_content_region_avail()[0]
        imgui.same_line(max(0.0, right - fetch_w))
        fetching = self.fetching
        if fetching:
            imgui.begin_disabled(True)
        if Button(visuals.secondary, ident + "Fetch").size(fetch_w, side).sound("button").render(fetch_label):
            self.start_fetch()
        if fetching:
            imgui.end_disabled()
            low, high = imgui.get_item_rect_min(), imgui.get_item_rect_max()
            draw_loading_spinner(imgui.get_window_draw_list(), (low[0] - side, low[1]), (low[0], high[1]),
                                 unit=self._dialog.unit, theme=theme)
        elif imgui.is_item_hovered():
            request_item_tooltip(_T("List the models this address offers, using the key above"))
        if self.notice and not self.error:
            imgui.text_disabled(self.notice)

        # Manual add.
        scope = push_text_input()
        imgui.set_next_item_width(max(1.0, imgui.get_content_region_avail()[0] - side - gap))
        submitted, self._new_model = ime_input.input_text_with_hint(
            ident + "NewModel", _T("Add a model ID"), self._new_model, imgui.InputTextFlags.ENTER_RETURNS_TRUE)
        scope.pop()
        imgui.same_line(0.0, gap)
        add = (IconButton(visuals.ghost, ident + "AddModel").size(side, side).icon_size(side * .6)
               .sound("button").render(material_icon("add")))
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Add model"))
        if add or submitted:
            problem = draft.add_model(self._new_model)
            if problem:
                self.error = problem
            else:
                self._new_model = ""
                self.error = ""

        if not draft.models:
            imgui.text_disabled(_T("No models yet. Fetch them from the provider or add an ID."))
            return
        if len(draft.models) > _SEARCH_THRESHOLD:
            self._draw_search(draft)
        query = self._search.strip().lower()
        rows = [index for index, row in enumerate(draft.models) if not query or query in row.id.lower()]
        row_h = side + imgui.get_style().item_spacing[1]
        height = min(len(rows), _VISIBLE_MODEL_ROWS) * row_h + imgui.get_style().window_padding[1]
        imgui.begin_child(ident + "Models", (0.0, max(row_h, height)))
        try:
            remove = -1
            for index in rows:
                if self._draw_model_row(draft, index, visuals):
                    remove = index
            if remove >= 0:
                del draft.models[remove]
                self._renaming = -1
        finally:
            imgui.end_child()

    def _draw_search(self, draft: ProviderDraft) -> None:
        ident = self._dialog.popup_id
        gap = imgui.get_style().item_spacing[0]
        all_label = _T("Select all")
        toggle_w = imgui.calc_text_size(all_label)[0] + imgui.get_frame_height() + self._dialog.px(12)
        scope = push_text_input()
        imgui.set_next_item_width(max(1.0, imgui.get_content_region_avail()[0] - toggle_w - gap))
        _, self._search = ime_input.input_text_with_hint(ident + "Search", _T("Search models"), self._search)
        scope.pop()
        imgui.same_line(0.0, gap)
        query = self._search.strip().lower()
        shown = [row for row in draft.models if not query or query in row.id.lower()]
        changed, value = Toggle(ident + "All").render(bool(shown) and all(row.included for row in shown),
                                                      all_label + ident + "All")
        if changed:
            for row in shown:
                row.included = value

    def _draw_model_row(self, draft: ProviderDraft, index: int, visuals: _Visuals) -> bool:
        """Draw one model row; returns True when its delete button was clicked."""
        row = draft.models[index]
        side = imgui.get_frame_height()
        gap = imgui.get_style().item_spacing[0]
        vision_label = _T("Vision")
        vision_w = imgui.calc_text_size(vision_label)[0] + side + self._dialog.px(8)
        tail_w = vision_w + (side + gap) * 2.0
        imgui.push_id(f"model_{index}")
        try:
            tail_x = imgui.get_cursor_pos_x() + imgui.get_content_region_avail()[0] - tail_w
            _, row.included = Toggle("##include").render(row.included, "##include")
            imgui.same_line(0.0, gap)
            name_w = max(1.0, tail_x - imgui.get_cursor_pos_x() - gap)
            if self._renaming == index:
                scope = push_text_input(focused=True)
                imgui.set_next_item_width(name_w)
                if self._rename_focus:
                    self._rename_focus = False
                    imgui.set_keyboard_focus_here()
                done, self._rename_text = ime_input.input_text("##rename", self._rename_text,
                                                               imgui.InputTextFlags.ENTER_RETURNS_TRUE)
                scope.pop()
                if done or imgui.is_item_deactivated():
                    problem = draft.rename_model(index, self._rename_text)
                    self.error = problem
                    self._renaming = -1
            else:
                imgui.align_text_to_frame_padding()
                imgui.text(row.id)
                if row.original_id and row.original_id != row.id:
                    imgui.same_line()
                    imgui.text_disabled(_T("(was {model})").format(model=row.original_id))
            imgui.same_line(tail_x)
            _, row.supports_vision = Toggle("##vision").render(row.supports_vision, vision_label + "##vision")
            if imgui.is_item_hovered():
                request_item_tooltip(_T("The model can read images"))
            imgui.same_line(0.0, gap)
            if (IconButton(visuals.ghost, "##rename_btn").size(side, side).icon_size(side * .55)
                    .sound("button").render(material_icon("edit"))):
                self._renaming = index
                self._rename_text = row.id
                self._rename_focus = True
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Rename model ID"))
            imgui.same_line(0.0, gap)
            removed = (IconButton(visuals.ghost, "##remove").size(side, side).icon_size(side * .55)
                       .sound("button").render(material_icon("delete")))
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Remove from list"))
            return removed
        finally:
            imgui.pop_id()


__all__ = ["HeaderRow", "ModelRow", "ProviderDraft", "ProviderEditorDialog"]
