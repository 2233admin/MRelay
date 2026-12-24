# SPDX-License-Identifier: GPL-3.0-only
# Adapted from Tripo InfHeartOS src/studio/assets/browser_model.py. MRelay uses the existing BrowserAsset search text, BrowserState, query and filter; no generation cache or splat preview adapters.
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from functools import cached_property
from datetime import date, datetime
from .asset_collections import asset_matches_category_filter
from .asset_models import AssetLibrarySnapshot, ManagedAsset
from .media_colors import normalize_hex, palette_distance

@dataclass(frozen=True)
class BrowserAsset:
    key: str
    name: str
    kind: str
    path: str
    created_at: float
    managed: ManagedAsset | None = None
    generations: tuple[dict, ...] = ()
    generation_keys: tuple[str, ...] = ()

    @property
    def favorite(self) -> bool:
        return self.managed is not None and self.managed.favorite

    @property
    def hidden(self) -> bool:
        return self.managed is not None and self.managed.hidden

    @property
    def prompt(self) -> str:
        if not self.generations:
            return ""
        spec = self.generations[0].get("spec", {})
        params = spec.get("params", {}) if isinstance(spec, dict) else {}
        value = params.get("prompt", "") if isinstance(params, dict) else ""
        return value if isinstance(value, str) else ""

    @property
    def task_id(self) -> str:
        return str(self.generations[0].get("task_id", "")) if self.generations else ""

    @cached_property
    def search_text(self) -> str:
        tags = " ".join(self.managed.tags) if self.managed else ""
        note = f"{self.managed.note} {self.managed.source_url}" if self.managed else ""
        sources = " ".join(f"{record.get('model', '')} {record.get('task_id', '')} {record.get('spec', '')}"
                           for record in self.generations)
        return f"{self.name} {sources} {tags} {note}".casefold()

SIDEBAR_WIDTHS = (120.0, 320.0)
INSPECTOR_WIDTHS = (200.0, 520.0)
GRID_MIN_WIDTH = 320.0


def browser_sidebar_width(width: float, preferred: float) -> float:
    """Left column width for a browser ``width`` wide; narrow browsers keep the compact 120."""
    low, high = SIDEBAR_WIDTHS
    if width < 650:
        return low
    return max(low, min(preferred, high, width * .3))


def browser_inspector_width(width: float, sidebar: float, preferred: float) -> float:
    """Right column width beside a ``sidebar`` column; 0 when the browser is too narrow for one."""
    low, high = INSPECTOR_WIDTHS
    if width < 700:
        return 0.0
    return max(low, min(preferred, high, width - sidebar - GRID_MIN_WIDTH - 20))


# Right-inspector sections in their default order; the user reorders them by dragging a title.
INSPECTOR_SECTIONS: tuple[str, ...] = ("tags", "generation", "folders", "properties", "source", "note")


def inspector_section_order(raw: list[str] | None) -> list[str]:
    """Known section keys from ``raw`` in its order, then any missing ones in the default order."""
    kept = list(dict.fromkeys(value for value in raw or () if value in INSPECTOR_SECTIONS))
    return kept + [key for key in INSPECTOR_SECTIONS if key not in kept]


def move_inspector_section(order: list[str], visible: tuple[str, ...], key: str, index: int) -> list[str]:
    """Move ``key`` to slot ``index`` among the ``visible`` sections other than itself.

    Sections hidden for the current asset keep their places relative to the rest.
    """
    others = [value for value in visible if value != key]
    result = [value for value in order if value != key]
    if key not in order or not others:
        return list(order)
    index = max(0, min(index, len(others)))
    position = result.index(others[index]) if index < len(others) else result.index(others[-1]) + 1
    result.insert(position, key)
    return result


@dataclass
class BrowserState:
    section: str = "all"
    theme_key: str = ""
    theme_tab: str = "overview"
    search: str = ""
    kind: str = "all"
    category: str = "all"
    sort: str = "newest"
    sort_reverse: bool = False
    pinned_filters: list[str] = field(default_factory=lambda: ["colors", "tags", "kind", "format"])
    hover_size: int = 420
    model_views: dict[str, dict] = field(default_factory=dict)
    thumbnail: float = 205.0
    inspector: bool = True
    selected: list[str] = field(default_factory=list)
    preview: str = ""
    zoom: float = 1.0
    pan: tuple[float, float] = (0.0, 0.0)
    scroll: float = 0.0
    inspector_width: float = 218.0
    sidebar_width: float = 164.0
    inspector_sections: list[str] = field(default_factory=lambda: list(INSPECTOR_SECTIONS))
    layout: str = "masonry"
    show_names: bool = False
    show_types: bool = True
    filters_open: bool = False
    tag_language: str = "auto"
    name_language: str = "auto"
    recent_tags: list[str] = field(default_factory=list)
    folders: str = ""
    colors: str = ""
    color_hex: str = ""
    color_tolerance: float = 18.0
    color_mode: str = "contains"
    format: str = ""
    tags: str = ""
    shape: str = "all"
    min_width: int = 0
    min_height: int = 0
    min_duration: float = 0.0
    max_duration: float = 0.0
    rating: int = 0
    date_after: str = ""
    date_before: str = ""
    checker: bool = False
    playback_positions: dict[str, float] = field(default_factory=dict)
    volume: float = 1.0
    playback_rate: float = 1.0
    loop: bool = False

    def encode(self) -> str:
        return json.dumps({"version": 1, **self.__dict__}, ensure_ascii=True, separators=(",", ":"))

    @classmethod
    def decode(cls, raw: str) -> BrowserState:
        state = cls()
        try:
            data = json.loads(raw)
            if not isinstance(data, dict) or data.get("version") != 1:
                return state
            for name in ("theme_key", "theme_tab", "section", "search", "kind", "category", "sort", "preview",
                         "format", "tags", "shape", "date_after", "date_before", "layout", "folders", "colors"):
                value = data.get(name)
                if isinstance(value, str):
                    setattr(state, name, value)
            state.color_hex = normalize_hex(data.get("color_hex", "")) if isinstance(data.get("color_hex", ""), str) else ""
            state.color_mode = "dominant" if data.get("color_mode") == "dominant" else "contains"
            # The theme page is temporarily hidden; retain its data, not its route.
            if state.section not in {"all", "generated", "imported", "favorites", "trash", "tasks", "tags", "linked"}:
                state.section = "all"
            for attr, allowed in (("kind", {"image", "model", "splat", "video", "audio", "group"}),
                                  ("shape", {"landscape", "portrait", "square"})):
                setattr(state, attr, ",".join(dict.fromkeys(v for v in state.__dict__[attr].split(",") if v in allowed)) or "all")
            if state.theme_tab not in {"overview", "assets", "scenes", "plan", "settings"}:
                state.theme_tab = "overview"
            if state.sort not in {"newest", "oldest", "name", "modified", "size", "resolution", "duration", "rating"}:
                state.sort = "newest"
            for name, low, high in (("thumbnail", 100, 360), ("zoom", .1, 256), ("scroll", 0, 1e8),
                                    ("inspector_width", 200, 520), ("sidebar_width", 120, 320),
                                    ("min_width", 0, 100000), ("min_height", 0, 100000),
                                    ("min_duration", 0, 1e8), ("max_duration", 0, 1e8), ("rating", 0, 5),
                                    ("volume", 0, 1), ("playback_rate", .25, 4), ("color_tolerance", 10, 70)):
                value = data.get(name)
                if type(value) in (int, float) and math.isfinite(value):
                    setattr(state, name, min(high, max(low, value)))
            pan = data.get("pan")
            if isinstance(pan, (list, tuple)) and len(pan) == 2 and all(type(v) in (int, float) and math.isfinite(v) for v in pan):
                state.pan = tuple(pan)
            state.selected = list(dict.fromkeys(v for v in data.get("selected", []) if isinstance(v, str))) if isinstance(data.get("selected"), list) else []
            if state.layout not in {"masonry", "grid"}:
                state.layout = "masonry"
            state.sort_reverse = data.get("sort_reverse") is True
            if isinstance(data.get("pinned_filters"), list):
                state.pinned_filters = list(dict.fromkeys(v for v in data["pinned_filters"] if v in {"colors", "tags", "kind", "format", "folders", "shape", "rating", "date", "size"}))
            if data.get("hover_size") in (320, 420, 560):
                state.hover_size = data["hover_size"]
            if isinstance(data.get("model_views"), dict):
                state.model_views = {k: v for k, v in list(data["model_views"].items())[-128:] if isinstance(k, str) and isinstance(v, dict)}
            state.show_names = data.get("show_names") is True
            state.show_types = data.get("show_types", True) is not False
            state.filters_open = data.get("filters_open") is True
            if data.get("tag_language") in ("auto", "zh", "en", "ja", "ko"):
                state.tag_language = data["tag_language"]
            if data.get("name_language") in ("auto", "zh", "en", "ja", "ko"):
                state.name_language = data["name_language"]
            if isinstance(data.get("recent_tags"), list):
                state.recent_tags = list(dict.fromkeys(tag for tag in data["recent_tags"] if isinstance(tag, str)))[:20]
            state.inspector = data.get("inspector", True) is not False
            state.inspector_sections = inspector_section_order(
                data["inspector_sections"] if isinstance(data.get("inspector_sections"), list) else None)
            state.checker = data.get("checker") is True
            state.loop = data.get("loop") is True
            positions = data.get("playback_positions", {})
            if isinstance(positions, dict):
                state.playback_positions = {key: value for key, value in positions.items()
                    if isinstance(key, str) and type(value) in (int, float) and math.isfinite(value) and value >= 0}
        except (ValueError, TypeError):
            pass
        return state

    def reconcile(self, rows: list[BrowserAsset]) -> None:
        aliases = {key: row.key for row in rows for key in (row.key, *row.generation_keys)}
        self.selected = list(dict.fromkeys(aliases[key] for key in self.selected if key in aliases))
        self.preview = aliases.get(self.preview, "")

    def query(self) -> dict:
        return {key: self.__dict__[key] for key in QUERY_FIELDS}

    def use_query(self, query: dict) -> None:
        checked = self.decode(json.dumps({"version": 1, **query}))
        for key in QUERY_FIELDS:
            setattr(self, key, checked.__dict__[key])

    def filter(self, rows: list[BrowserAsset], snapshot: AssetLibrarySnapshot | None = None,
               media_info: dict[str, dict] | None = None) -> list[BrowserAsset]:
        terms = self.search.casefold().split()
        result = []
        smart = snapshot.collections.get(self.category) if snapshot is not None else None
        if smart is not None and smart.query:
            query = BrowserState()
            query.use_query(smart.query)
            allowed = {row.key for row in query.filter(rows, snapshot, media_info)}
        else:
            allowed = None
        after = date_boundary(self.date_after)
        before = date_boundary(self.date_before, end=True)
        for row in rows:
            if row.hidden != (self.section == "trash"):
                continue
            if self.section == "linked" and (not row.managed or row.managed.storage_mode != "external"):
                continue
            if self.section == "favorites" and not row.favorite:
                continue
            if self.section == "generated" and not row.generations:
                continue
            if self.section == "imported" and row.generations:
                continue
            if self.kind != "all" and row.kind not in self.kind.split(","):
                continue
            if self.folders and (not row.managed or snapshot is None or not any(
                    asset_matches_category_filter(snapshot, row.managed, folder) for folder in self.folders.split(","))):
                continue
            if allowed is not None:
                if row.key not in allowed:
                    continue
            elif self.category != "all":
                if row.managed and snapshot is not None:
                    if not asset_matches_category_filter(snapshot, row.managed, self.category):
                        continue
                elif (row.managed.category if row.managed else "") != ("" if self.category == "uncategorized" else self.category):
                    continue
            if self.format.strip() and Path(row.path).suffix.lstrip(".").casefold() not in {
                    ext.strip().lstrip(".").casefold() for ext in self.format.split(",")}:
                continue
            tags = {tag.casefold() for tag in row.managed.tags} if row.managed else set()
            if self.tags and not {tag.strip().casefold() for tag in self.tags.split(",") if tag.strip()}.issubset(tags):
                continue
            if self.rating and (row.managed.rating if row.managed else 0) < self.rating:
                continue
            if after and row.created_at < after or before and row.created_at >= before:
                continue
            info = (media_info or {}).get(row.path, row.managed.media_info if row.managed else {})
            if self.colors and not set(self.colors.split(",")).intersection(info.get("colors", [])):
                continue
            if self.color_hex and palette_distance(info.get("palette", []), self.color_hex, self.color_mode) > self.color_tolerance:
                continue
            width, height, duration = info.get("width", 0), info.get("height", 0), info.get("duration", 0)
            if width < self.min_width or height < self.min_height or duration < self.min_duration:
                continue
            if self.max_duration and (not duration or duration > self.max_duration):
                continue
            if self.shape != "all":
                if not width or not height:
                    continue
                shape = "square" if .95 <= width / height <= 1.05 else "portrait" if width < height else "landscape"
                if shape not in self.shape.split(","):
                    continue
            if terms and not all(term in row.search_text for term in terms):
                continue
            result.append(row)
        # Stable ID ties are independent of direction; unknown values always trail.
        result.sort(key=lambda row: row.key)
        def sort_value(row: BrowserAsset) -> str | float | None:
            info = (media_info or {}).get(row.path, row.managed.media_info if row.managed else {})
            if self.sort == "name":
                return row.name.casefold()
            if self.sort == "modified":
                return info.get("modified")
            if self.sort == "rating":
                return row.managed.rating if row.managed else None
            if self.sort == "resolution":
                return info["width"] * info["height"] if info.get("width") and info.get("height") else None
            if self.sort in {"size", "duration"}:
                return info.get(self.sort)
            return row.created_at or None
        known = [row for row in result if sort_value(row) is not None]
        unknown = [row for row in result if sort_value(row) is None]
        descending = self.sort not in {"oldest", "name"}
        known.sort(key=sort_value, reverse=descending != self.sort_reverse)
        return known + unknown

QUERY_FIELDS = ("search", "kind", "sort", "sort_reverse", "format", "tags", "shape", "min_width", "min_height",
                "min_duration", "max_duration", "rating", "date_after", "date_before", "folders", "colors",
                "color_hex", "color_tolerance", "color_mode")


def date_boundary(value: str, *, end: bool = False) -> float:
    if not value:
        return 0.0
    try:
        day = date.fromisoformat(value)
        return datetime.combine(day, datetime.min.time()).timestamp() + (86400 if end else 0)
    except ValueError:
        return 0.0
