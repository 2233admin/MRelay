# SPDX-License-Identifier: GPL-3.0-only
# Tripo / InfHeartOS, src/studio/assets/export.py. Original implementation, MRelay adds this attribution.
"""Copy library assets out to a folder or a ZIP archive.

Exports are plain copies named after each asset's display name; the library
itself is never changed. Existing files in a target folder are never
overwritten: clashing names get a `` (2)`` style suffix.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
import os
import re
import shutil
import zipfile

# Already compressed media gains nothing from deflate; storing keeps big videos fast.
_STORED_SUFFIXES = frozenset({
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".avif", ".heic",
    ".mp4", ".mov", ".webm", ".mkv", ".m4v", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".flac",
    ".zip", ".7z", ".rar", ".gz", ".glb", ".spz", ".sog",
})
_INVALID_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED_NAMES = frozenset({"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                             *(f"LPT{i}" for i in range(1, 10))})
_MAX_STEM = 120

Progress = Callable[[int, int], None]
Cancelled = Callable[[], bool]


@dataclass(frozen=True)
class ExportItem:
    name: str
    source: Path


@dataclass(frozen=True)
class ExportResult:
    target: Path
    exported: int
    # Display names of assets whose file no longer exists.
    missing: tuple[str, ...] = ()
    cancelled: bool = False


def export_file_name(name: str, source: Path) -> str:
    """A file system safe name for ``name`` that keeps the source's extension."""
    suffix = source.suffix
    stem = _INVALID_CHARS.sub("_", name).strip().rstrip(".").strip()
    if suffix and stem.lower().endswith(suffix.lower()):
        stem = stem[:-len(suffix)].rstrip(" .")
    stem = stem[:_MAX_STEM].rstrip(" .") or source.stem or "asset"
    if stem.split(".", 1)[0].upper() in _RESERVED_NAMES:
        stem = "_" + stem
    return stem + suffix


def unique_name(name: str, taken: set[str]) -> str:
    """``name``, or ``stem (n).ext`` when it is already in ``taken`` (case-insensitive); records the result."""
    path = Path(name)
    candidate, index = name, 2
    while candidate.casefold() in taken:
        candidate = f"{path.stem} ({index}){path.suffix}"
        index += 1
    taken.add(candidate.casefold())
    return candidate


def zip_archive_path(path: Path) -> Path:
    return path if path.suffix.lower() == ".zip" else path.with_name(path.name + ".zip")


def _split_missing(items: Iterable[ExportItem]) -> tuple[list[ExportItem], tuple[str, ...]]:
    present: list[ExportItem] = []
    missing: list[str] = []
    for item in items:
        if item.source.is_file():
            present.append(item)
        else:
            missing.append(item.name)
    return present, tuple(missing)


def export_to_folder(items: Iterable[ExportItem], directory: Path, *,
                     cancelled: Cancelled = lambda: False, progress: Progress = lambda _done, _total: None) -> ExportResult:
    present, missing = _split_missing(items)
    if not present:
        return ExportResult(directory, 0, missing)
    directory.mkdir(parents=True, exist_ok=True)
    taken = {entry.name.casefold() for entry in directory.iterdir()}
    exported = 0
    progress(0, len(present))
    for item in present:
        if cancelled():
            return ExportResult(directory, exported, missing, cancelled=True)
        shutil.copy2(item.source, directory / unique_name(export_file_name(item.name, item.source), taken))
        exported += 1
        progress(exported, len(present))
    return ExportResult(directory, exported, missing)


def export_to_zip(items: Iterable[ExportItem], archive: Path, *,
                  cancelled: Cancelled = lambda: False, progress: Progress = lambda _done, _total: None) -> ExportResult:
    """Write the assets into ``archive``; the archive only appears once it is complete."""
    archive = zip_archive_path(archive)
    present, missing = _split_missing(items)
    if not present:
        return ExportResult(archive, 0, missing)
    archive.parent.mkdir(parents=True, exist_ok=True)
    partial = archive.with_name(archive.name + ".part")
    taken: set[str] = set()
    exported = 0
    progress(0, len(present))
    try:
        with zipfile.ZipFile(partial, "w", allowZip64=True) as bundle:
            for item in present:
                if cancelled():
                    break
                compression = (zipfile.ZIP_STORED if item.source.suffix.lower() in _STORED_SUFFIXES
                               else zipfile.ZIP_DEFLATED)
                bundle.write(item.source, unique_name(export_file_name(item.name, item.source), taken),
                             compress_type=compression)
                exported += 1
                progress(exported, len(present))
        if exported < len(present):
            partial.unlink(missing_ok=True)
            return ExportResult(archive, 0, missing, cancelled=True)
        os.replace(partial, archive)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return ExportResult(archive, exported, missing)
