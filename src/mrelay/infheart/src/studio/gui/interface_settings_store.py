"""Interface size, panel layout and placement choices kept in a file of the add-on's own.

Blender writes add-on preferences only when its preference auto-save runs and
the preferences are marked changed; edits made from Python (the Studio settings
center, sliders, panel drags) are not reliably saved, so these choices kept
reverting after a restart. This store writes its own file shortly after every
change and on exit, and is shared by every Blender version the add-on is
installed in.
"""
from __future__ import annotations

import atexit
import json
import os
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Callable
from uuid import uuid4

from ..assets.paths import app_data_dir
from ...logger import logger

SCALE_MODES = ("AUTO", "CUSTOM")
_VERSION = 1
# Layout and browser state strings are small JSON documents; this only stops
# a runaway value from bloating the file.
_MAX_TEXT_LENGTH = 65536

Value = str | int | float | bool | tuple[float, ...]


def _mode(raw: Value) -> str | None:
    return raw if isinstance(raw, str) and raw in SCALE_MODES else None


def _text(raw: Value) -> str | None:
    return raw if isinstance(raw, str) and len(raw) <= _MAX_TEXT_LENGTH else None


def _flag(raw: Value) -> bool | None:
    return raw if isinstance(raw, bool) else None


def _number(raw: Value) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not isfinite(raw):
        return None
    return float(raw)


def _float_in(low: float, high: float) -> Callable[[Value], float | None]:
    def normalize(raw: Value) -> float | None:
        number = _number(raw)
        return None if number is None else min(high, max(low, number))
    return normalize


def _int_in(low: int, high: int) -> Callable[[Value], int | None]:
    def normalize(raw: Value) -> int | None:
        number = _number(raw)
        return None if number is None else min(high, max(low, int(round(number))))
    return normalize


def _vector_in(size: int, low: float, high: float) -> Callable[[Value], tuple[float, ...] | None]:
    def normalize(raw: Value | list[float]) -> tuple[float, ...] | None:
        if not isinstance(raw, (list, tuple)) or len(raw) != size:
            return None
        numbers = [_number(item) for item in raw]
        if any(number is None for number in numbers):
            return None
        return tuple(min(high, max(low, number)) for number in numbers)
    return normalize


@dataclass(frozen=True)
class Field:
    default: Value
    normalize: Callable[[Value], Value | None]


# Defaults and ranges match the RNA declarations in preferences/__init__.py.
FIELDS: dict[str, Field] = {
    "ui_scale_mode": Field("AUTO", _mode),
    "ui_pre_scale": Field(0.5, _float_in(0.3, 2.0)),
    "ui_text_scale_percent": Field(100, _int_in(100, 200)),
    "agent_chat_font_percent": Field(100, _int_in(100, 200)),
    "studio_left_panel_width": Field(0.0, _float_in(0.0, 1600.0)),
    "studio_right_panel_width": Field(0.0, _float_in(0.0, 1600.0)),
    "studio_panel_margin_top": Field(20.0, _float_in(0.0, 100000.0)),
    "studio_panel_margin_bottom": Field(20.0, _float_in(0.0, 100000.0)),
    "asset_bench_card_size_percent": Field(100, _int_in(50, 180)),
    "studio_discovery_panel_places": Field("", _text),
    "studio_master_move_panel_places": Field("", _text),
    "studio_companion_places": Field("", _text),
    "studio_companion_shown": Field(False, _flag),
    "studio_companion_silent": Field(False, _flag),
    "studio_companion_scale": Field(80, _int_in(60, 140)),
    "studio_companion_opacity": Field(90, _int_in(30, 100)),
    "studio_companion_brightness": Field(90, _int_in(50, 100)),
    "studio_companion_fade": Field(0, _int_in(0, 40)),
    "scene_toolbar_place": Field((-1.0, -1.0), _vector_in(2, -1.0, 1.0)),
    "scene_toolbar_gap_px": Field(48.0, _float_in(12.0, 240.0)),
    "scene_toolbar_collapsed": Field(False, _flag),
    "scene_rail_gap_px": Field(24.0, _float_in(12.0, 240.0)),
    "activity_narration_position": Field((-1.0, -1.0), _vector_in(2, -1.0, 1.0)),
    "online_history_window_layout": Field("", _text),
    "prompt_optimizer_window_layout": Field("", _text),
    "online_history_page_size": Field(20, _int_in(20, 50)),
    "online_history_source": Field("LOCAL", _text),
    "online_history_state": Field("SUCCESS", _text),
    "online_history_gen_type": Field("", _text),
    "online_history_preview_size": Field(220.0, _float_in(140.0, 360.0)),
    "asset_browser_state": Field("", _text),
    "reference_asset_cell_size": Field(88, _int_in(60, 200)),
    "video_hover_preview_scale": Field(1.0, _float_in(0.1, 10.0)),
    "video_hover_preview_fixed_width": Field(1080, _int_in(64, 8192)),
}


def default_path() -> Path:
    return app_data_dir() / "interface" / "settings.json"


class InterfaceSettingsStore:
    """Reads the file once; changes apply at once and reach the file on flush().

    Panel drags and sliders change values every frame. ``on_change`` lets the
    host schedule one deferred flush instead of a disk write per frame.
    """

    def __init__(self, path: Path, on_change: Callable[[], None] | None = None):
        self.path = path
        self.on_change = on_change
        self._values: dict[str, Value] | None = None
        self._seeded: set[str] = set()
        self._dirty = False

    def exists(self) -> bool:
        return self.path.is_file()

    @property
    def dirty(self) -> bool:
        return self._dirty

    def value(self, key: str) -> Value:
        return self._load().get(key, FIELDS[key].default)

    def set(self, key: str, value: Value) -> None:
        normalized = FIELDS[key].normalize(value)
        if normalized is None:
            raise ValueError(f"Invalid interface setting {key}: {value!r}")
        values = self._load()
        if key in values and values[key] == normalized:
            return
        values[key] = normalized
        self._dirty = True
        if self.on_change is not None:
            self.on_change()

    def seed(self, legacy: dict[str, Value]) -> bool:
        """Adopt choices Blender's preferences held before each field moved here.

        Every field is considered once; a value already in the file always wins.
        Returns whether any legacy choice was adopted.
        """
        values = self._load()
        pending = [key for key in FIELDS if key not in self._seeded]
        if not pending:
            return False
        adopted = False
        for key in pending:
            if key in values or key not in legacy:
                continue
            normalized = FIELDS[key].normalize(legacy[key])
            if normalized is not None:
                values[key] = normalized
                adopted = True
        if adopted or self.exists():
            self._seeded.update(pending)
            self._dirty = True
            self.flush()
        return adopted

    def flush(self) -> None:
        """Write pending changes; a failed write keeps them pending for the next flush."""
        if not self._dirty or self._values is None:
            return
        payload = {"version": _VERSION, "seeded": sorted(self._seeded), **self._values}
        data = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
        temporary = self.path.with_name(f".{self.path.name}.{uuid4().hex}.tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with temporary.open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
            self._dirty = False
        except OSError:
            logger.exception("Could not save interface settings to %s", self.path)
        finally:
            temporary.unlink(missing_ok=True)

    def _load(self) -> dict[str, Value]:
        if self._values is not None:
            return self._values
        values: dict[str, Value] = {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raw = {}
        except (OSError, ValueError):
            # Keep defaults for this session; the next change rewrites the file.
            logger.warning("Ignoring unreadable interface settings at %s", self.path, exc_info=True)
            raw = {}
        if isinstance(raw, dict):
            for key, field in FIELDS.items():
                if key in raw:
                    normalized = field.normalize(raw[key])
                    if normalized is not None:
                        values[key] = normalized
            seeded = raw.get("seeded")
            if isinstance(seeded, list):
                self._seeded = {key for key in seeded if key in FIELDS}
        self._values = values
        return values


_store: InterfaceSettingsStore | None = None


def interface_settings_store() -> InterfaceSettingsStore:
    global _store
    if _store is None:
        _store = InterfaceSettingsStore(default_path())
    return _store


def release_interface_settings_store() -> None:
    """Write pending changes and forget the cached file (unregister, exit)."""
    global _store
    if _store is not None:
        _store.flush()
    _store = None


atexit.register(release_interface_settings_store)
