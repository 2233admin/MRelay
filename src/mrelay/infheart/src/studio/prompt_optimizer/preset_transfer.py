"""Preset and point export files: the JSON body plus the library files it uses.

An export is a ZIP holding ``presets.json`` (the :func:`export_preset_bundle` body
with a ``media`` map from exported asset id to archive member) and one
``media/<n>/<name>`` file per asset. Plain JSON exports from earlier builds still
import; they carry no files, so their references only resolve against assets the
library already has. Point exports have the same layout with ``points.json``
(the :func:`export_point_bundle` body).
"""

from __future__ import annotations

import json
import re
import shutil
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Iterable

from .models import (
    PointBundle,
    PresetBundle,
    PromptPreset,
    parse_point_bundle,
    parse_preset_bundle,
    point_bundle_asset_ids,
)

BUNDLE_MEMBER = "presets.json"
POINTS_MEMBER = "points.json"
MEDIA_DIR = "media"
# Refuse archives that would unpack more than this; presets reference a few images or clips.
MAX_MEDIA_BYTES = 4 * 1024 ** 3
_MAX_NAME_CHARS = 120
_UNSAFE_NAME = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


@dataclass(frozen=True)
class PresetArchive:
    """An imported preset file: its presets and the unpacked file of each exported asset id."""

    bundle: PresetBundle
    media: dict[str, Path]


@dataclass(frozen=True)
class PointArchive:
    """An imported point file: its points and the unpacked file of each exported asset id."""

    bundle: PointBundle
    media: dict[str, Path]


def preset_asset_ids(presets: Iterable[PromptPreset]) -> list[str]:
    """Every library asset the presets use, references then covers, without repeats."""
    ids: dict[str, None] = {}
    for preset in presets:
        for reference in preset.references:
            ids.setdefault(reference.asset_id, None)
        if preset.cover_asset_id:
            ids.setdefault(preset.cover_asset_id, None)
    return list(ids)


def _safe_name(label: str, source: Path) -> str:
    """A portable file name from the asset label that keeps the source file's extension."""
    suffix = source.suffix.lower()
    stem = _UNSAFE_NAME.sub("_", label.strip()).strip(" .")
    if stem.lower().endswith(suffix):
        stem = stem[:len(stem) - len(suffix)]
    stem = stem[:_MAX_NAME_CHARS - len(suffix)] or "file"
    return stem + suffix


def write_preset_archive(path: Path, bundle: dict, media: dict[str, tuple[str, Path]],
                         member_name: str = BUNDLE_MEMBER) -> int:
    """Write ``bundle`` and the ``media`` files (asset id -> label, file) to ``path``; return the files packed."""
    entries: dict[str, str] = {}
    partial = path.with_name(path.name + ".part")
    try:
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as archive:
            for index, (asset_id, (label, source)) in enumerate(media.items()):
                member = f"{MEDIA_DIR}/{index}/{_safe_name(label, source)}"
                # Images and videos are already compressed; storing them keeps export fast.
                archive.write(source, member, compress_type=zipfile.ZIP_STORED)
                entries[asset_id] = member
            body = dict(bundle)
            body["media"] = entries
            archive.writestr(member_name, json.dumps(body, ensure_ascii=False, indent=2) + "\n")
        partial.replace(path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return len(entries)


def _media_member(member: object) -> PurePosixPath | None:
    """``media/<n>/<name>`` members only; anything else could escape the unpack folder."""
    if not isinstance(member, str):
        return None
    parts = PurePosixPath(member).parts
    if len(parts) != 3 or parts[0] != MEDIA_DIR or not parts[1].isdigit():
        return None
    if parts[2] in {".", ".."} or _UNSAFE_NAME.search(parts[2]):
        return None
    return PurePosixPath(member)


def read_preset_file(path: Path, unpack_dir: Path) -> PresetArchive:
    """Read a preset export; files of a ZIP export are unpacked under ``unpack_dir``.

    Raises ``ValueError`` (or ``OSError``/``json.JSONDecodeError``) for files that are not preset exports.
    """
    if not zipfile.is_zipfile(path):
        return PresetArchive(parse_preset_bundle(json.loads(path.read_text(encoding="utf-8"))), {})
    with zipfile.ZipFile(path) as archive:
        try:
            raw = json.loads(archive.read(BUNDLE_MEMBER).decode("utf-8"))
        except KeyError as exc:
            raise ValueError("Preset archive has no presets.json") from exc
        bundle = parse_preset_bundle(raw)
        return PresetArchive(bundle, _unpack_media(archive, raw, set(preset_asset_ids(bundle.presets)), unpack_dir))


def read_point_file(path: Path, unpack_dir: Path) -> PointArchive:
    """Read a point export (a ZIP); its images are unpacked under ``unpack_dir``.

    Raises ``ValueError`` (or ``OSError``/``json.JSONDecodeError``/``zipfile.BadZipFile``) otherwise.
    """
    with zipfile.ZipFile(path) as archive:
        try:
            raw = json.loads(archive.read(POINTS_MEMBER).decode("utf-8"))
        except KeyError as exc:
            raise ValueError("Point archive has no points.json") from exc
        bundle = parse_point_bundle(raw)
        used = set(point_bundle_asset_ids(bundle.custom))
        return PointArchive(bundle, _unpack_media(archive, raw, used, unpack_dir))


def _unpack_media(archive: zipfile.ZipFile, raw: dict, used: set[str], unpack_dir: Path) -> dict[str, Path]:
    """Unpack the ``media`` files of ``raw`` whose asset id is in ``used``."""
    entries = raw.get("media")
    if not isinstance(entries, dict):
        return {}
    media: dict[str, Path] = {}
    total = 0
    for asset_id, member in entries.items():
        relative = _media_member(member)
        if asset_id not in used or relative is None:
            continue
        try:
            info = archive.getinfo(str(member))
        except KeyError:
            continue
        total += info.file_size
        if total > MAX_MEDIA_BYTES:
            raise ValueError("Archive media is too large")
        target = unpack_dir.joinpath(*relative.parts[1:])
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(info) as source, target.open("wb") as destination:
            shutil.copyfileobj(source, destination)
        media[asset_id] = target
    return media


def remap_bundle_assets(bundle: PresetBundle, mapping: dict[str, str]) -> PresetBundle:
    """``bundle`` with exported asset ids replaced by the ids their files got in this library."""
    if not mapping:
        return bundle
    presets = tuple(
        replace(
            preset,
            references=[replace(reference, asset_id=mapping.get(reference.asset_id, reference.asset_id))
                        for reference in preset.references],
            cover_asset_id=mapping.get(preset.cover_asset_id, preset.cover_asset_id),
        )
        for preset in bundle.presets
    )
    return replace(bundle, presets=presets)


def remap_point_assets(bundle: PointBundle, mapping: dict[str, str]) -> PointBundle:
    """``bundle`` with exported image ids replaced by the ids their files got in this library."""
    if not mapping:
        return bundle
    custom = bundle.custom
    items = [replace(item, image_asset_id=mapping.get(item.image_asset_id, item.image_asset_id))
             for item in custom.items]
    overrides = {item_id: replace(text, image_asset_id=mapping.get(text.image_asset_id, text.image_asset_id))
                 for item_id, text in custom.overrides.items()}
    return replace(bundle, custom=replace(custom, items=items, overrides=overrides))
