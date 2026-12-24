"""Global prompt-optimization history persistence.

The history lives in the OS user data root (``BlenderAIStudio/prompt_optimizer``)
so every Blender version shares one file. Writes follow the asset-library
pattern: short cross-process lock, re-read, validated temp file, ``fsync``,
``os.replace``. Newer schemas become read-only; corrupt files are backed up and
rebuilt instead of blocking new history.
"""

from __future__ import annotations

import copy
import json
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Mapping, TypeVar

from .models import (
    BUILTIN_PRESET_GROUP_IDS,
    CATEGORY_IDS,
    HISTORY_SCHEMA_VERSION,
    LIBRARY_SCHEMA_VERSION,
    DEFAULT_COLOR_TAGS,
    DEFAULT_COLORS_SEED_KEY,
    MAX_COLOR_TAGS,
    MAX_CUSTOM_RULES_CHARS,
    MAX_GROUP_LABEL_CHARS,
    MAX_HISTORY_ITEMS,
    MAX_ITEM_EXAMPLE_CHARS,
    MAX_ITEM_LABEL_CHARS,
    MAX_ITEM_NOTE_CHARS,
    MAX_OPTIMIZER_GROUPS,
    MAX_OPTIMIZER_ITEMS,
    MAX_ORDER_IDS,
    MAX_PRESET_GROUPS,
    MAX_PRESET_REFERENCES,
    MAX_PRESET_NOTE_CHARS,
    MAX_PRESET_TEXT_CHARS,
    MAX_PRESET_TITLE_CHARS,
    MAX_PRESETS,
    OPTIMIZER_MODES,
    ColorTag,
    HistoryRecord,
    HistorySnapshot,
    OptimizerCustomization,
    OptimizerGroup,
    OptimizerItem,
    OptimizerItemText,
    PointBundle,
    PresetBundle,
    PromptLibrarySnapshot,
    PromptPreset,
    PromptPresetGroup,
    PresetReference,
    clean_asset_id,
    clean_color,
    drop_unknown_references,
    moved_ids,
    swapped_ids,
    ordered_ids,
    utc_now_iso,
)
from ..assets.paths import app_data_dir


PROMPT_OPTIMIZER_ROOT_ENV = "BLENDER_AI_STUDIO_PROMPT_OPTIMIZER_ROOT"
STALE_LOCK_MINIMUM_AGE = 30.0

ResultT = TypeVar("ResultT")


class PromptHistoryError(RuntimeError):
    pass


class PromptHistoryLocked(PromptHistoryError):
    pass


class PromptHistoryReadOnly(PromptHistoryError):
    pass


def resolve_history_root(*, environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    override = str(env.get(PROMPT_OPTIMIZER_ROOT_ENV) or "").strip()
    if override:
        return Path(os.path.expandvars(override)).expanduser().resolve(strict=False)
    return app_data_dir(environ=env) / "prompt_optimizer"


class _LockedJsonStore:
    """Cross-process lock-file protocol shared by the prompt optimizer stores."""

    LOCK_NAME = ""

    def __init__(self, root: Path | str | None = None, *, lock_timeout: float = 5.0):
        resolved = Path(root) if root is not None else resolve_history_root()
        self.root = resolved.resolve(strict=False)
        self.lock_path = self.root / self.LOCK_NAME
        self.lock_timeout = max(0.1, float(lock_timeout))

    def ensure_directories(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _file_mtime(path: Path) -> int:
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return -1

    @staticmethod
    def _backup_corrupt(path: Path) -> str:
        backup_name = f"{path.name}.corrupt-{int(time.time())}-{uuid.uuid4().hex[:8]}"
        try:
            os.replace(path, path.with_name(backup_name))
        except OSError:
            return ""
        return backup_name

    def _write_json_atomic(self, path: Path, payload: dict, validate: Callable[[dict], None]) -> None:
        self.ensure_directories()
        temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temp.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            validate(json.loads(temp.read_text(encoding="utf-8")))
            os.replace(temp, path)
        finally:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass

    def lock_info(self) -> dict | None:
        try:
            raw = json.loads(self.lock_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else None
        except (OSError, ValueError, TypeError):
            return None

    @staticmethod
    def _process_is_running(pid: int) -> bool:
        if pid <= 4 or pid == os.getpid():
            return True
        if os.name == "nt":
            try:
                import ctypes
                from ctypes import wintypes

                query_limited_information = 0x1000
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.OpenProcess.argtypes = (
                    wintypes.DWORD,
                    wintypes.BOOL,
                    wintypes.DWORD,
                )
                kernel32.OpenProcess.restype = wintypes.HANDLE
                kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
                kernel32.CloseHandle.restype = wintypes.BOOL
                handle = kernel32.OpenProcess(
                    query_limited_information, False, pid
                )
                if handle:
                    kernel32.CloseHandle(handle)
                    return True
                # Access denied is inconclusive; only invalid PID proves exit.
                return ctypes.get_last_error() != 87
            except (AttributeError, OSError, ValueError):
                return True
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except (PermissionError, OSError):
            return True
        return True

    def repair_stale_lock(
        self,
        *,
        minimum_age: float = STALE_LOCK_MINIMUM_AGE,
    ) -> bool:
        info = self.lock_info()
        if info is None:
            return False
        try:
            token = str(info["token"])
            pid = int(info["pid"])
            created_at = float(info["created_at"])
        except (KeyError, TypeError, ValueError):
            return False
        if not token or time.time() - created_at < max(1.0, minimum_age):
            return False
        if self._process_is_running(pid):
            return False
        current = self.lock_info()
        if current != info:
            return False
        try:
            self.lock_path.unlink()
        except FileNotFoundError:
            return True
        except OSError:
            return False
        return True

    @contextmanager
    def _exclusive_lock(self):
        self.ensure_directories()
        token = uuid.uuid4().hex
        deadline = time.monotonic() + self.lock_timeout
        stale_repair_attempted = False
        while True:
            try:
                fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError as exc:
                if time.monotonic() >= deadline:
                    if not stale_repair_attempted:
                        stale_repair_attempted = True
                        if self.repair_stale_lock():
                            deadline = time.monotonic() + self.lock_timeout
                            continue
                    raise PromptHistoryLocked(
                        f"Prompt optimizer data is busy: {self.lock_path}"
                    ) from exc
                time.sleep(0.05)
                continue
            try:
                payload = json.dumps(
                    {"token": token, "pid": os.getpid(), "created_at": time.time()}
                )
                os.write(fd, payload.encode("utf-8"))
                os.fsync(fd)
            finally:
                os.close(fd)
            break
        try:
            yield
        finally:
            try:
                payload = json.loads(self.lock_path.read_text(encoding="utf-8"))
                if payload.get("token") == token:
                    self.lock_path.unlink(missing_ok=True)
            except (OSError, ValueError, TypeError):
                pass


class PromptHistoryStore(_LockedJsonStore):
    HISTORY_NAME = "history.json"
    LOCK_NAME = "history.lock"

    def __init__(self, root: Path | str | None = None, *, lock_timeout: float = 5.0):
        super().__init__(root, lock_timeout=lock_timeout)
        self.history_path = self.root / self.HISTORY_NAME
        self._cached_snapshot: HistorySnapshot | None = None
        self._cached_mtime_ns: int = -1

    def _history_mtime(self) -> int:
        return self._file_mtime(self.history_path)

    def load(self, *, force: bool = False) -> HistorySnapshot:
        mtime = self._history_mtime()
        if not force and self._cached_snapshot is not None and mtime == self._cached_mtime_ns:
            return copy.deepcopy(self._cached_snapshot)
        try:
            snapshot = self._read_unlocked()
        except (OSError, ValueError, TypeError) as exc:
            with self._exclusive_lock():
                snapshot = self._load_or_repair_locked(exc)
        self._cached_snapshot = snapshot
        self._cached_mtime_ns = self._history_mtime()
        return copy.deepcopy(snapshot)

    def _backup_corrupt_file(self) -> str:
        return self._backup_corrupt(self.history_path)

    def _read_unlocked(self) -> HistorySnapshot:
        if not self.history_path.exists():
            return HistorySnapshot()
        raw = json.loads(self.history_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("history root must be an object")
        schema = int(raw.get("schema_version") or 0)
        if schema > HISTORY_SCHEMA_VERSION:
            return HistorySnapshot(
                schema_version=schema,
                revision=int(raw.get("revision") or 0),
                read_only=True,
                diagnostics=("prompt_history_schema_too_new",),
            )
        if schema < 1:
            raise ValueError("history schema version is invalid")
        return HistorySnapshot.from_dict(raw)

    def _load_or_repair_locked(
        self,
        initial_error: Exception | None = None,
    ) -> HistorySnapshot:
        try:
            return self._read_unlocked()
        except (OSError, ValueError, TypeError) as exc:
            error = exc if initial_error is None else initial_error
            backup_name = self._backup_corrupt_file()
            diagnostics = (
                f"prompt_history_corrupt:{type(error).__name__}",
                *((f"prompt_history_backup:{backup_name}",) if backup_name else ()),
            )
            return HistorySnapshot(diagnostics=diagnostics)

    def _atomic_write(self, snapshot: HistorySnapshot) -> None:
        self._write_json_atomic(self.history_path, snapshot.to_dict(), HistorySnapshot.from_dict)

    def transaction(
        self,
        mutator: Callable[[HistorySnapshot], ResultT],
    ) -> tuple[HistorySnapshot, ResultT]:
        with self._exclusive_lock():
            current = self._load_or_repair_locked()
            if current.read_only:
                raise PromptHistoryReadOnly(
                    "Prompt history was created by a newer add-on version"
                )
            working = HistorySnapshot.from_dict(current.to_dict())
            result = mutator(working)
            working.schema_version = HISTORY_SCHEMA_VERSION
            working.revision = current.revision + 1
            del working.items[MAX_HISTORY_ITEMS:]
            self._atomic_write(working)
            self._cached_snapshot = copy.deepcopy(working)
            self._cached_mtime_ns = self._history_mtime()
            return copy.deepcopy(working), result

    def add_record(self, record: HistoryRecord) -> HistoryRecord:
        def mutate(snapshot: HistorySnapshot) -> HistoryRecord:
            snapshot.items.insert(0, copy.deepcopy(record))
            return record

        _snapshot, result = self.transaction(mutate)
        return result

    def mark_applied(self, record_id: str, final_text: str) -> HistoryRecord:
        def mutate(snapshot: HistorySnapshot) -> HistoryRecord:
            for index, item in enumerate(snapshot.items):
                if item.id == record_id:
                    snapshot.items[index] = item.applied_copy(final_text)
                    return copy.deepcopy(snapshot.items[index])
            raise KeyError(record_id)

        _snapshot, result = self.transaction(mutate)
        return result


def _bounded_references(references: tuple[PresetReference, ...]) -> tuple[PresetReference, ...]:
    """Distinct references (by asset id) in order, capped at ``MAX_PRESET_REFERENCES``."""
    seen: set[str] = set()
    kept: list[PresetReference] = []
    for reference in references:
        if reference.asset_id and reference.asset_id not in seen:
            seen.add(reference.asset_id)
            kept.append(reference)
    return tuple(kept[:MAX_PRESET_REFERENCES])


class PromptLibraryStore(_LockedJsonStore):
    """User prompt presets, custom groups and per-mode optimization rules."""

    LIBRARY_NAME = "library.json"
    LOCK_NAME = "library.lock"

    def __init__(self, root: Path | str | None = None, *, lock_timeout: float = 5.0):
        super().__init__(root, lock_timeout=lock_timeout)
        self.library_path = self.root / self.LIBRARY_NAME
        self._cached_snapshot: PromptLibrarySnapshot | None = None
        self._cached_mtime_ns: int = -1

    def load(self, *, force: bool = False) -> PromptLibrarySnapshot:
        mtime = self._file_mtime(self.library_path)
        if not force and self._cached_snapshot is not None and mtime == self._cached_mtime_ns:
            return copy.deepcopy(self._cached_snapshot)
        try:
            snapshot = self._read_unlocked()
        except (OSError, ValueError, TypeError) as exc:
            with self._exclusive_lock():
                snapshot = self._load_or_repair_locked(exc)
        self._cached_snapshot = snapshot
        self._cached_mtime_ns = self._file_mtime(self.library_path)
        return copy.deepcopy(snapshot)

    def _read_unlocked(self) -> PromptLibrarySnapshot:
        if not self.library_path.exists():
            return PromptLibrarySnapshot()
        raw = json.loads(self.library_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("prompt library root must be an object")
        schema = int(raw.get("schema_version") or 0)
        if schema > LIBRARY_SCHEMA_VERSION:
            return PromptLibrarySnapshot(
                schema_version=schema,
                revision=int(raw.get("revision") or 0),
                read_only=True,
                diagnostics=("prompt_library_schema_too_new",),
            )
        if schema < 1:
            raise ValueError("prompt library schema version is invalid")
        return PromptLibrarySnapshot.from_dict(raw)

    def _load_or_repair_locked(
        self,
        initial_error: Exception | None = None,
    ) -> PromptLibrarySnapshot:
        try:
            return self._read_unlocked()
        except (OSError, ValueError, TypeError) as exc:
            error = exc if initial_error is None else initial_error
            backup_name = self._backup_corrupt(self.library_path)
            diagnostics = (
                f"prompt_library_corrupt:{type(error).__name__}",
                *((f"prompt_library_backup:{backup_name}",) if backup_name else ()),
            )
            return PromptLibrarySnapshot(diagnostics=diagnostics)

    def transaction(
        self,
        mutator: Callable[[PromptLibrarySnapshot], ResultT],
    ) -> tuple[PromptLibrarySnapshot, ResultT]:
        with self._exclusive_lock():
            current = self._load_or_repair_locked()
            if current.read_only:
                raise PromptHistoryReadOnly(
                    "Prompt presets were created by a newer add-on version"
                )
            working = PromptLibrarySnapshot.from_dict(current.to_dict())
            result = mutator(working)
            working.schema_version = LIBRARY_SCHEMA_VERSION
            working.revision = current.revision + 1
            self._write_json_atomic(self.library_path, working.to_dict(), PromptLibrarySnapshot.from_dict)
            self._cached_snapshot = copy.deepcopy(working)
            self._cached_mtime_ns = self._file_mtime(self.library_path)
            return copy.deepcopy(working), result

    # -- presets -----------------------------------------------------------

    def add_preset(
        self, group_id: str, title: str, text: str, references: tuple[PresetReference, ...] = (),
        cover_asset_id: str = "", note: str = "", color_ids: tuple[str, ...] = (),
    ) -> PromptPreset:
        body = text[:MAX_PRESET_TEXT_CHARS]
        kept = _bounded_references(references)
        if not body.strip() and not kept:
            raise ValueError("Preset text is empty")

        def mutate(snapshot: PromptLibrarySnapshot) -> PromptPreset:
            if len(snapshot.presets) >= MAX_PRESETS:
                raise ValueError("Too many presets")
            preset = PromptPreset(
                group_id=group_id if group_id in snapshot.group_ids() else "",
                title=title.strip()[:MAX_PRESET_TITLE_CHARS],
                text=body,
                references=list(kept),
                cover_asset_id=clean_asset_id(cover_asset_id),
                note=note.strip()[:MAX_PRESET_NOTE_CHARS],
                color_ids=_known_colors(snapshot, color_ids),
            )
            snapshot.presets.append(preset)
            return copy.deepcopy(preset)

        return self.transaction(mutate)[1]

    def update_preset(
        self,
        preset_id: str,
        group_id: str,
        title: str,
        text: str,
        references: tuple[PresetReference, ...] = (),
        cover_asset_id: str = "",
        note: str = "",
        color_ids: tuple[str, ...] = (),
    ) -> PromptPreset:
        body = text[:MAX_PRESET_TEXT_CHARS]
        kept = _bounded_references(references)
        if not body.strip() and not kept:
            raise ValueError("Preset text is empty")

        def mutate(snapshot: PromptLibrarySnapshot) -> PromptPreset:
            preset = snapshot.find_preset(preset_id)
            if preset is None:
                raise KeyError(preset_id)
            preset.group_id = group_id if group_id in snapshot.group_ids() else ""
            preset.title = title.strip()[:MAX_PRESET_TITLE_CHARS]
            preset.text = body
            preset.references = list(kept)
            preset.cover_asset_id = clean_asset_id(cover_asset_id)
            preset.note = note.strip()[:MAX_PRESET_NOTE_CHARS]
            preset.color_ids = _known_colors(snapshot, color_ids)
            preset.updated_at = utc_now_iso()
            return copy.deepcopy(preset)

        return self.transaction(mutate)[1]

    def set_preset_group(self, preset_id: str, group_id: str) -> bool:
        """Move a preset into ``group_id``; return whether its group changed."""

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            preset = snapshot.find_preset(preset_id)
            if preset is None or group_id not in snapshot.group_ids() or preset.group_id == group_id:
                return False
            preset.group_id = group_id
            preset.updated_at = utc_now_iso()
            return True

        return self.transaction(mutate)[1]

    def delete_preset(self, preset_id: str) -> bool:
        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            before = len(snapshot.presets)
            snapshot.presets = [item for item in snapshot.presets if item.id != preset_id]
            return len(snapshot.presets) != before

        return self.transaction(mutate)[1]

    def move_preset(self, preset_id: str, offset: int, visible_ids: tuple[str, ...] = ()) -> bool:
        """Swap a preset with its neighbour among ``visible_ids`` (all presets when empty)."""

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            ids = [item.id for item in snapshot.presets]
            order = [item_id for item_id in visible_ids if item_id in ids] or ids
            if preset_id not in order:
                return False
            target = order.index(preset_id) + offset
            if target < 0 or target >= len(order):
                return False
            first, second = ids.index(preset_id), ids.index(order[target])
            presets = snapshot.presets
            presets[first], presets[second] = presets[second], presets[first]
            return True

        return self.transaction(mutate)[1]

    def reorder_preset(self, source_id: str, target_id: str, after: bool) -> bool:
        """Place a preset before (or ``after``) another one in the library order."""

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            order = moved_ids([item.id for item in snapshot.presets], source_id, target_id, after)
            if order is None:
                return False
            by_id = {item.id: item for item in snapshot.presets}
            snapshot.presets = [by_id[item_id] for item_id in order]
            return True

        return self.transaction(mutate)[1]

    def swap_presets(self, first_id: str, second_id: str) -> bool:
        """Let two presets trade places in the library order."""

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            order = swapped_ids([item.id for item in snapshot.presets], first_id, second_id)
            if order is None:
                return False
            by_id = {item.id: item for item in snapshot.presets}
            snapshot.presets = [by_id[item_id] for item_id in order]
            return True

        return self.transaction(mutate)[1]

    def seed_presets(self, key: str, presets: tuple[PromptPreset, ...]) -> bool:
        """Add a built-in preset set once; return whether it was added now."""

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            if key in snapshot.seeded:
                return False
            snapshot.seeded.append(key)
            room = max(0, MAX_PRESETS - len(snapshot.presets))
            now = utc_now_iso()
            for preset in presets[:room]:
                snapshot.presets.append(PromptPreset(
                    group_id=preset.group_id if preset.group_id in snapshot.group_ids() else "",
                    title=preset.title.strip()[:MAX_PRESET_TITLE_CHARS],
                    text=preset.text[:MAX_PRESET_TEXT_CHARS],
                    created_at=now,
                    updated_at=now,
                ))
            return True

        return self.transaction(mutate)[1]

    def import_presets(self, bundle: PresetBundle, known_asset_ids: frozenset[str]) -> tuple[int, int]:
        """Add a bundle's presets as new ones; return how many were imported and skipped.

        Custom groups join an existing group with the same name or become new
        groups; when no group slot is left the preset is imported ungrouped.
        References to assets missing from this library are dropped.
        """

        def mutate(snapshot: PromptLibrarySnapshot) -> tuple[int, int]:
            by_label = {group.label.strip().casefold(): group.id for group in snapshot.groups}
            group_map: dict[str, str] = {}
            for group in bundle.groups:
                key = group.label.strip().casefold()
                if not key:
                    continue
                if key not in by_label and len(snapshot.groups) < MAX_PRESET_GROUPS:
                    created = PromptPresetGroup(id="g_" + uuid.uuid4().hex[:12],
                                                label=group.label.strip()[:MAX_GROUP_LABEL_CHARS])
                    snapshot.groups.append(created)
                    by_label[key] = created.id
                if key in by_label:
                    group_map[group.id] = by_label[key]
            imported = 0
            skipped = bundle.skipped
            now = utc_now_iso()
            for source in bundle.presets:
                if len(snapshot.presets) >= MAX_PRESETS:
                    skipped += 1
                    continue
                preset = drop_unknown_references(source, known_asset_ids)
                if not preset.text.strip() and not preset.references:
                    skipped += 1
                    continue
                group_id = (preset.group_id if preset.group_id in BUILTIN_PRESET_GROUP_IDS
                            else group_map.get(preset.group_id, ""))
                snapshot.presets.append(PromptPreset(
                    group_id=group_id,
                    title=preset.title.strip()[:MAX_PRESET_TITLE_CHARS],
                    text=preset.text[:MAX_PRESET_TEXT_CHARS],
                    created_at=now,
                    updated_at=now,
                    references=list(_bounded_references(tuple(preset.references))),
                    cover_asset_id=preset.cover_asset_id,
                    note=preset.note.strip()[:MAX_PRESET_NOTE_CHARS],
                ))
                imported += 1
            return imported, skipped

        return self.transaction(mutate)[1]

    # -- groups ------------------------------------------------------------

    def reorder_group(self, source_id: str, target_id: str, after: bool) -> bool:
        """Place a preset group chip before (or ``after``) another one; built-in groups move too."""

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            order = moved_ids(snapshot.ordered_group_ids(), source_id, target_id, after)
            if order is None:
                return False
            snapshot.group_order = order
            return True

        return self.transaction(mutate)[1]

    def add_group(self, label: str) -> PromptPresetGroup:
        name = label.strip()[:MAX_GROUP_LABEL_CHARS]
        if not name:
            raise ValueError("Group name is empty")

        def mutate(snapshot: PromptLibrarySnapshot) -> PromptPresetGroup:
            if len(snapshot.groups) >= MAX_PRESET_GROUPS:
                raise ValueError("Too many preset groups")
            group = PromptPresetGroup(id="g_" + uuid.uuid4().hex[:12], label=name)
            snapshot.groups.append(group)
            return copy.deepcopy(group)

        return self.transaction(mutate)[1]

    def rename_group(self, group_id: str, label: str) -> bool:
        name = label.strip()[:MAX_GROUP_LABEL_CHARS]
        if not name or group_id in BUILTIN_PRESET_GROUP_IDS:
            return False

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            for group in snapshot.groups:
                if group.id == group_id:
                    group.label = name
                    return True
            return False

        return self.transaction(mutate)[1]

    def delete_group(self, group_id: str) -> bool:
        """Remove a custom group; its presets stay, ungrouped."""
        if group_id in BUILTIN_PRESET_GROUP_IDS:
            return False

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            before = len(snapshot.groups)
            snapshot.groups = [group for group in snapshot.groups if group.id != group_id]
            snapshot.group_order = [item for item in snapshot.group_order if item != group_id]
            for preset in snapshot.presets:
                if preset.group_id == group_id:
                    preset.group_id = ""
            return len(snapshot.groups) != before

        return self.transaction(mutate)[1]

    # -- color tags --------------------------------------------------------

    def add_color(self, color: str) -> ColorTag:
        """Append a shared color tag; the same color may be added once."""
        value = clean_color(color)
        if not value:
            raise ValueError(f"Invalid color: {color!r}")

        def mutate(snapshot: PromptLibrarySnapshot) -> ColorTag:
            for tag in snapshot.colors:
                if tag.color == value:
                    return copy.deepcopy(tag)
            if len(snapshot.colors) >= MAX_COLOR_TAGS:
                raise ValueError("Too many colors")
            tag = ColorTag(id="c_" + uuid.uuid4().hex[:12], color=value)
            snapshot.colors.append(tag)
            return copy.deepcopy(tag)

        return self.transaction(mutate)[1]

    def seed_default_colors(self) -> bool:
        """Add the default colors once; return whether they were added now.

        Colors already in the library are kept and not duplicated, and a library at
        the color limit just records the seed.
        """

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            if DEFAULT_COLORS_SEED_KEY in snapshot.seeded:
                return False
            snapshot.seeded.append(DEFAULT_COLORS_SEED_KEY)
            present = {tag.color for tag in snapshot.colors}
            for value in DEFAULT_COLOR_TAGS:
                if value in present or len(snapshot.colors) >= MAX_COLOR_TAGS:
                    continue
                snapshot.colors.append(ColorTag(id="c_" + uuid.uuid4().hex[:12], color=value))
            return True

        return self.transaction(mutate)[1]

    def set_color(self, color_id: str, color: str) -> bool:
        """Change a color tag's swatch; items keep the tag."""
        value = clean_color(color)
        if not value:
            return False

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            tag = snapshot.find_color(color_id)
            if tag is None or tag.color == value:
                return False
            tag.color = value
            return True

        return self.transaction(mutate)[1]

    def delete_color(self, color_id: str) -> bool:
        """Remove a color tag and take it off every preset and point."""

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            before = len(snapshot.colors)
            snapshot.colors = [tag for tag in snapshot.colors if tag.id != color_id]
            if len(snapshot.colors) == before:
                return False
            for preset in snapshot.presets:
                if color_id in preset.color_ids:
                    preset.color_ids = [item for item in preset.color_ids if item != color_id]
            for custom in snapshot.optimizer.values():
                for item_id, ids in list(custom.item_colors.items()):
                    kept = [item for item in ids if item != color_id]
                    if kept:
                        custom.item_colors[item_id] = kept
                    else:
                        custom.item_colors.pop(item_id)
            return True

        return self.transaction(mutate)[1]

    def set_preset_colors(self, preset_id: str, color_ids: tuple[str, ...]) -> bool:
        """Replace a preset's color tags; return whether they changed."""

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            preset = snapshot.find_preset(preset_id)
            if preset is None:
                return False
            kept = _known_colors(snapshot, color_ids)
            if kept == preset.color_ids:
                return False
            preset.color_ids = kept
            preset.updated_at = utc_now_iso()
            return True

        return self.transaction(mutate)[1]

    def set_item_colors(self, mode: str, item_id: str, color_ids: tuple[str, ...]) -> bool:
        """Replace the color tags of a built-in or user point; return whether they changed."""
        _checked_mode(mode)

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            custom = _customization(snapshot, mode)
            kept = _known_colors(snapshot, color_ids)
            if kept == custom.item_colors.get(item_id, []):
                return False
            if kept:
                custom.item_colors[item_id] = kept
            else:
                custom.item_colors.pop(item_id, None)
            return True

        return self.transaction(mutate)[1]

    # -- custom optimization rules ----------------------------------------

    def set_rules(self, mode: str, rules: str) -> str:
        if mode not in OPTIMIZER_MODES:
            raise ValueError(f"Unknown optimizer mode: {mode}")
        value = rules[:MAX_CUSTOM_RULES_CHARS]

        def mutate(snapshot: PromptLibrarySnapshot) -> str:
            if value.strip():
                snapshot.rules[mode] = value
            else:
                snapshot.rules.pop(mode, None)
            return snapshot.rules.get(mode, "")

        return self.transaction(mutate)[1]

    def reset_rules(self, mode: str) -> str:
        return self.set_rules(mode, "")

    # -- writing-reference customizations -----------------------------------

    def add_optimizer_group(self, mode: str, label: str) -> OptimizerGroup:
        _checked_mode(mode)
        name = label.strip()[:MAX_GROUP_LABEL_CHARS]
        if not name:
            raise ValueError("Group name is empty")

        def mutate(snapshot: PromptLibrarySnapshot) -> OptimizerGroup:
            custom = _customization(snapshot, mode)
            if len(custom.groups) >= MAX_OPTIMIZER_GROUPS:
                raise ValueError("Too many optimizer groups")
            group = OptimizerGroup(id="ug_" + uuid.uuid4().hex[:12], label=name)
            custom.groups.append(group)
            return copy.deepcopy(group)

        return self.transaction(mutate)[1]

    def rename_optimizer_group(self, mode: str, group_id: str, label: str) -> bool:
        _checked_mode(mode)
        name = label.strip()[:MAX_GROUP_LABEL_CHARS]
        if not name:
            return False

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            for group in _customization(snapshot, mode).groups:
                if group.id == group_id:
                    group.label = name
                    return True
            return False

        return self.transaction(mutate)[1]

    def delete_optimizer_group(self, mode: str, group_id: str) -> bool:
        """Remove a user category together with the points the user added to it."""
        _checked_mode(mode)

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            custom = _customization(snapshot, mode)
            before = len(custom.groups)
            custom.groups = [group for group in custom.groups if group.id != group_id]
            removed = {item.id for item in custom.items if item.category_id == group_id}
            custom.items = [item for item in custom.items if item.category_id != group_id]
            custom.category_order = [item for item in custom.category_order if item != group_id]
            custom.item_order.pop(group_id, None)
            custom.item_links.pop(group_id, None)
            _drop_links(custom, removed)
            for item_id in removed:
                custom.item_colors.pop(item_id, None)
            return len(custom.groups) != before

        return self.transaction(mutate)[1]

    def add_optimizer_item(self, mode: str, category_id: str, label: str,
                           note: str = "", example: str = "", image_asset_id: str = "",
                           color_ids: tuple[str, ...] = ()) -> OptimizerItem:
        """Add a user point to ``category_id``; it is listed before every older point."""
        _checked_mode(mode)
        text = _item_text(label, note, example, image_asset_id)

        def mutate(snapshot: PromptLibrarySnapshot) -> OptimizerItem:
            custom = _customization(snapshot, mode)
            if category_id not in custom.category_ids():
                raise ValueError(f"Unknown optimizer category: {category_id}")
            if len(custom.items) >= MAX_OPTIMIZER_ITEMS:
                raise ValueError("Too many optimizer points")
            item = OptimizerItem(id="u_" + uuid.uuid4().hex[:12], category_id=category_id,
                                 label=text.label, note=text.note, example=text.example,
                                 image_asset_id=text.image_asset_id)
            custom.items.insert(0, item)
            _set_item_colors(snapshot, custom, item.id, color_ids)
            return copy.deepcopy(item)

        return self.transaction(mutate)[1]

    def update_optimizer_item(self, mode: str, item_id: str, label: str,
                              note: str = "", example: str = "", image_asset_id: str = "",
                              color_ids: tuple[str, ...] = ()) -> bool:
        """Rewrite a user point, or store an override for a built-in point."""
        _checked_mode(mode)
        text = _item_text(label, note, example, image_asset_id)

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            custom = _customization(snapshot, mode)
            _set_item_colors(snapshot, custom, item_id, color_ids)
            for item in custom.items:
                if item.id == item_id:
                    item.label, item.note, item.example = text.label, text.note, text.example
                    item.image_asset_id = text.image_asset_id
                    return True
            custom.overrides[item_id] = text
            return True

        return self.transaction(mutate)[1]

    def reset_optimizer_item(self, mode: str, item_id: str) -> bool:
        """Drop the override of a built-in point so its packaged wording returns."""
        _checked_mode(mode)

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            return _customization(snapshot, mode).overrides.pop(item_id, None) is not None

        return self.transaction(mutate)[1]

    def delete_optimizer_item(self, mode: str, item_id: str) -> bool:
        _checked_mode(mode)

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            custom = _customization(snapshot, mode)
            before = len(custom.items)
            custom.items = [item for item in custom.items if item.id != item_id]
            for category_id, order in list(custom.item_order.items()):
                if item_id in order:
                    custom.item_order[category_id] = [item for item in order if item != item_id]
            _drop_links(custom, {item_id})
            custom.item_colors.pop(item_id, None)
            return len(custom.items) != before

        return self.transaction(mutate)[1]

    def import_optimizer_points(self, bundle: PointBundle, known_asset_ids: frozenset[str]) -> int:
        """Merge an exported point file into its mode; return how many points were added or rewritten.

        User groups join an existing group with the same name or become new
        groups. User points get new ids; one whose group already has a point
        with the same name and example is reused instead. Edited built-in points
        replace the current wording. Images missing from this library are dropped.
        """
        mode = bundle.mode
        _checked_mode(mode)
        source = bundle.custom
        source_ids = frozenset(item.id for item in source.items)

        def known(asset_id: str) -> str:
            return asset_id if asset_id in known_asset_ids else ""

        def mutate(snapshot: PromptLibrarySnapshot) -> int:
            custom = _customization(snapshot, mode)
            by_label = {group.label.strip().casefold(): group.id for group in custom.groups}
            category_map: dict[str, str] = {category_id: category_id for category_id in CATEGORY_IDS}
            for group in source.groups:
                key = group.label.strip().casefold()
                if key not in by_label and len(custom.groups) < MAX_OPTIMIZER_GROUPS:
                    created = OptimizerGroup(id="ug_" + uuid.uuid4().hex[:12], label=group.label)
                    custom.groups.append(created)
                    by_label[key] = created.id
                if key in by_label:
                    category_map[group.id] = by_label[key]
            existing = {(item.category_id, item.label.casefold(), item.example): item.id for item in custom.items}
            item_map: dict[str, str] = {}
            added: list[OptimizerItem] = []
            count = 0
            for item in source.items:
                category_id = category_map.get(item.category_id)
                if category_id is None:
                    continue
                key = (category_id, item.label.casefold(), item.example)
                if key in existing:
                    item_map[item.id] = existing[key]
                    continue
                if len(custom.items) + len(added) >= MAX_OPTIMIZER_ITEMS:
                    break
                created = OptimizerItem(id="u_" + uuid.uuid4().hex[:12], category_id=category_id,
                                        label=item.label, note=item.note, example=item.example,
                                        image_asset_id=known(item.image_asset_id))
                added.append(created)
                existing[key] = created.id
                item_map[item.id] = created.id
                count += 1
            custom.items[0:0] = added
            for item_id, text in source.overrides.items():
                custom.overrides[item_id] = OptimizerItemText(text.label, text.note, text.example,
                                                              known(text.image_asset_id))
                count += 1
            for category_id, ids in source.item_links.items():
                target = category_map.get(category_id)
                if target is None:
                    continue
                links = custom.item_links.setdefault(target, [])
                for item_id in ids:
                    mapped = item_map.get(item_id, "" if item_id in source_ids else item_id)
                    if mapped and mapped not in links and len(links) < MAX_ORDER_IDS:
                        links.append(mapped)
                if not links:
                    custom.item_links.pop(target, None)
            return count

        return self.transaction(mutate)[1]

    def link_optimizer_items(self, mode: str, category_id: str, item_ids: tuple[str, ...]) -> int:
        """Also show ``item_ids`` in ``category_id``; returns how many were newly linked there.

        User points the category owns and points already linked are skipped; a
        built-in point linked into its own category is ignored by the catalog.
        """
        _checked_mode(mode)

        def mutate(snapshot: PromptLibrarySnapshot) -> int:
            custom = _customization(snapshot, mode)
            if category_id not in custom.category_ids():
                raise ValueError(f"Unknown optimizer category: {category_id}")
            own = {item.id for item in custom.items if item.category_id == category_id}
            links = custom.item_links.setdefault(category_id, [])
            added = 0
            for item_id in dict.fromkeys(item_ids):
                if item_id in own or item_id in links or len(links) >= MAX_ORDER_IDS:
                    continue
                links.append(item_id)
                added += 1
            if not links:
                custom.item_links.pop(category_id, None)
            return added

        return self.transaction(mutate)[1]

    def unlink_optimizer_item(self, mode: str, category_id: str, item_id: str) -> bool:
        """Stop showing a linked point in ``category_id``; its own category keeps it."""
        _checked_mode(mode)

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            custom = _customization(snapshot, mode)
            links = custom.item_links.get(category_id, [])
            if item_id not in links:
                return False
            links.remove(item_id)
            if not links:
                custom.item_links.pop(category_id, None)
            order = custom.item_order.get(category_id)
            if order and item_id in order:
                order.remove(item_id)
            return True

        return self.transaction(mutate)[1]

    def reorder_optimizer_category(self, mode: str, current_ids: tuple[str, ...],
                                   source_id: str, target_id: str, after: bool) -> bool:
        """Save ``current_ids`` (the displayed category order) with ``source_id`` moved next to ``target_id``."""
        _checked_mode(mode)

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            custom = _customization(snapshot, mode)
            known = custom.category_ids()
            base = ordered_ids([item for item in current_ids if item in known], custom.category_order)
            order = moved_ids(base, source_id, target_id, after)
            if order is None:
                return False
            custom.category_order = order
            return True

        return self.transaction(mutate)[1]

    def reorder_optimizer_item(self, mode: str, category_id: str, current_ids: tuple[str, ...],
                               source_id: str, target_id: str, after: bool) -> bool:
        """Save ``current_ids`` (the category's displayed point order) with ``source_id`` moved next to ``target_id``."""
        _checked_mode(mode)

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            custom = _customization(snapshot, mode)
            if category_id not in custom.category_ids():
                return False
            order = moved_ids(list(dict.fromkeys(current_ids)), source_id, target_id, after)
            if order is None:
                return False
            custom.item_order[category_id] = order
            return True

        return self.transaction(mutate)[1]

    def swap_optimizer_items(self, mode: str, category_id: str, current_ids: tuple[str, ...],
                             first_id: str, second_id: str) -> bool:
        """Save ``current_ids`` (the category's displayed point order) with two points trading places."""
        _checked_mode(mode)

        def mutate(snapshot: PromptLibrarySnapshot) -> bool:
            custom = _customization(snapshot, mode)
            if category_id not in custom.category_ids():
                return False
            order = swapped_ids(list(dict.fromkeys(current_ids)), first_id, second_id)
            if order is None:
                return False
            custom.item_order[category_id] = order
            return True

        return self.transaction(mutate)[1]


def _checked_mode(mode: str) -> None:
    if mode not in OPTIMIZER_MODES:
        raise ValueError(f"Unknown optimizer mode: {mode}")


def _customization(snapshot: PromptLibrarySnapshot, mode: str) -> OptimizerCustomization:
    return snapshot.optimizer.setdefault(mode, OptimizerCustomization())


def _known_colors(snapshot: PromptLibrarySnapshot, color_ids: tuple[str, ...] | list[str]) -> list[str]:
    """``color_ids`` that name existing color tags, in the shared color order."""
    wanted = set(color_ids)
    return [tag.id for tag in snapshot.colors if tag.id in wanted]


def _set_item_colors(snapshot: PromptLibrarySnapshot, custom: OptimizerCustomization,
                     item_id: str, color_ids: tuple[str, ...]) -> None:
    kept = _known_colors(snapshot, color_ids)
    if kept:
        custom.item_colors[item_id] = kept
    else:
        custom.item_colors.pop(item_id, None)


def _drop_links(custom: OptimizerCustomization, item_ids: set[str]) -> None:
    """Forget deleted points everywhere they were linked."""
    if not item_ids:
        return
    for category_id, links in list(custom.item_links.items()):
        kept = [item for item in links if item not in item_ids]
        if kept:
            custom.item_links[category_id] = kept
        else:
            custom.item_links.pop(category_id)


def _item_text(label: str, note: str, example: str, image_asset_id: str = "") -> OptimizerItemText:
    name = label.strip()[:MAX_ITEM_LABEL_CHARS]
    if not name:
        raise ValueError("Point name is empty")
    return OptimizerItemText(label=name, note=note.strip()[:MAX_ITEM_NOTE_CHARS],
                             example=example.strip()[:MAX_ITEM_EXAMPLE_CHARS],
                             image_asset_id=clean_asset_id(image_asset_id))
