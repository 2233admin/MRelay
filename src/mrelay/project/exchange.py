# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/assets/export.py (folder and ZIP export), src/studio/assets/lifecycle.py
# (relink of missing files, found by name and hash) and src/studio/assets/library_move.py (library move).
# A library move cannot write outside the project folder here, so it becomes bundle export plus bundle import.
"""Export to folder or ZIP, self-contained library bundles, and relinking missing files. Pure Python."""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import library, logic

MANIFEST = "manifest.json"
_UNSAFE = re.compile(r'[\\/:*?"<>|\x00-\x1f]')
_MEMBER = re.compile(r"[^/\\]{1,200}")
Cancelled = Callable[[], bool]


def _stem(record: dict[str, Any]) -> str:
    name = str(record["name"])
    suffix = Path(str(record["result"])).suffix
    if suffix and name.lower().endswith(suffix.lower()):
        name = name[: -len(suffix)]
    base = _UNSAFE.sub("_", name).strip(" .") or "asset"
    return base[:120]


def export_names(records: list[dict[str, Any]]) -> dict[str, str]:
    """A distinct file name per asset: the asset's name plus its file's extension, numbered on clashes."""
    names: dict[str, str] = {}
    used: set[str] = set()
    for record in records:
        suffix = Path(str(record["result"])).suffix.lower()
        base, count = _stem(record), 2
        candidate = base + suffix
        while candidate.casefold() in used:
            candidate = f"{base} ({count}){suffix}"
            count += 1
        used.add(candidate.casefold())
        names[record["id"]] = candidate
    return names


def _meta(record: dict[str, Any], filename: str) -> dict[str, Any]:
    return {
        "id": record["id"],
        "file": filename,
        "name": record["name"],
        "media": record["media"],
        "tags": record["tags"],
        "favorite": record["favorite"],
        "group": record["group"],
        "version": record["version"],
        "params": record["params"],
        "op": record["op"],
        "sha256": record["sha256"],
    }


def export_folder(
    root: Path, records: list[dict[str, Any]], dest: Path, *, cancelled: Cancelled | None = None
):
    """Copies each file into ``dest``. A cancel removes what was copied and reports ``cancelled``."""
    dest.mkdir(parents=True, exist_ok=True)
    names = export_names(records)
    written: list[Path] = []
    for record in records:
        if cancelled and cancelled():
            for path in written:
                path.unlink(missing_ok=True)
            return [], True
        target = dest / names[record["id"]]
        shutil.copyfile(record["result"], target)
        written.append(target)
    return written, False


def export_zip(
    root: Path, records: list[dict[str, Any]], zip_path: Path, *, cancelled: Cancelled | None = None
):
    """A bundle: the files plus ``manifest.json`` with tags, favourites, versions and parameters."""
    names = export_names(records)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    temp = zip_path.with_name(f".{zip_path.name}.{uuid.uuid4().hex}.part")
    entries = []
    try:
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for record in records:
                if cancelled and cancelled():
                    raise RuntimeError("导出已取消")
                bundle.write(record["result"], arcname=names[record["id"]])
                entries.append(_meta(record, names[record["id"]]))
            bundle.writestr(MANIFEST, json.dumps({"assets": entries}, ensure_ascii=False, indent=2))
        os.replace(temp, zip_path)
    finally:
        temp.unlink(missing_ok=True)
    return zip_path, len(entries)


def read_bundle(bundle_path: Path, inbox: Path, guard: logic.Guard | None) -> list[dict[str, Any]]:
    """Extracts a bundle into the project inbox, checking each file's hash against the manifest.

    Member names may not contain folders; anything not in the manifest or with a bad hash is refused.
    Returns the manifest entries whose files were written.
    """
    inbox.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_path) as bundle:
        manifest = json.loads(bundle.read(MANIFEST).decode("utf-8"))
        listed = {entry["file"]: entry for entry in manifest.get("assets", [])}
        written = []
        for member in bundle.namelist():
            if member == MANIFEST:
                continue
            if not _MEMBER.fullmatch(member) or member not in listed:
                raise ValueError(f"资产包中有未登记的文件：{member}")
            if Path(member).suffix.lower() not in logic.MEDIA:
                raise ValueError(f"资产包中有不支持的文件类型：{member}")
            target = _free_name(inbox, member)
            if guard:
                guard(target)
            with bundle.open(member) as source, target.open("wb") as sink:
                shutil.copyfileobj(source, sink)
            if logic.digest(target) != listed[member]["sha256"]:
                target.unlink(missing_ok=True)
                raise ValueError(f"资产包校验失败：{member}")
            written.append({**listed[member], "inbox_file": target.name})
    return written


def _free_name(folder: Path, member: str) -> Path:
    target = folder / member
    stem, suffix, count = Path(member).stem, Path(member).suffix, 2
    while target.exists():
        target = folder / f"{stem} ({count}){suffix}"
        count += 1
    return target


def apply_bundle_metadata(root: Path, entries: list[dict[str, Any]], ingested: list[dict[str, Any]]) -> int:
    """Gives ingested bundle files their tags, favourites, versions and parameters back, matched by hash."""
    by_hash = {entry["sha256"]: entry for entry in entries}
    applied = 0
    for job in ingested:
        entry = by_hash.get(job.get("sha256"))
        if entry is None:
            continue
        library.update(
            root,
            job["id"],
            {
                "tags": list(entry.get("tags", [])),
                "favorite": bool(entry.get("favorite", False)),
                "params": dict(entry.get("params", {})),
                "op": str(entry.get("op", "")),
            },
        )
        applied += 1
    return applied


def missing(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in records if not Path(str(r["result"])).is_file()]


def relink_matches(records: list[dict[str, Any]], search_dir: Path, *, limit: int = 20000) -> dict[str, Path]:
    """Finds a moved copy of each missing file under ``search_dir``: same name first, then same hash."""
    wanted = {r["id"]: r for r in missing(records)}
    if not wanted or not search_dir.is_dir():
        return {}
    by_name: dict[str, list[dict[str, Any]]] = {}
    for record in wanted.values():
        for label in {str(record["name"]), Path(str(record["result"])).name}:
            by_name.setdefault(label, []).append(record)
    found: dict[str, Path] = {}
    scanned = 0
    for dirpath, _dirs, files in os.walk(search_dir):
        for filename in files:
            scanned += 1
            if scanned > limit:
                return found
            candidates = by_name.get(filename)
            if not candidates:
                continue
            path = Path(dirpath) / filename
            digest = logic.digest(path)
            for record in candidates:
                if record["id"] not in found and digest == record["sha256"]:
                    found[record["id"]] = path
    return found


def relink(root: Path, matches: dict[str, Path]) -> list[str]:
    """Copies each found file back into its asset's folder, so the asset stays inside the project."""
    from ..core.ops import inside

    done = []
    for ident, path in matches.items():
        record = library.get(root, ident)
        target = inside(logic.job_folder(root, ident) / path.name, root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        if logic.digest(target) != record["sha256"]:
            target.unlink(missing_ok=True)
            raise ValueError(f"找到的文件校验不一致：{path.name}")
        library.update(root, ident, {"result": str(target), "source": str(target)})
        done.append(ident)
    return done
