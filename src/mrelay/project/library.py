# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/assets/store.py (favourites, tags, hide and restore, folders, smart
# queries), src/studio/assets/lifecycle.py (purge), src/studio/assets/collections.py (groups) and
# src/studio/assets/models.py.
"""Asset library on the project ledger: records, tags, favourites, recently removed, collections.

Assets are the ledger's ``kind == "asset"`` jobs, so every file keeps one folder under ``jobs/``. Collections
(folders, smart queries and theme plans) live in ``collections.json``. Pure Python: no bpy, no network.
"""

from __future__ import annotations

import contextlib
import copy
import datetime
import json
import os
import re
import shutil
import time
import unicodedata
import uuid
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from . import logic

MEDIA_KINDS = ("image", "model", "video", "other")
MODEL_SUFFIXES = frozenset({".glb", ".obj", ".fbx", ".stl", ".usd", ".usdz"})
VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".webm"})
QUERY_KEYS = frozenset({"media", "favorite", "tag", "text", "collection", "removed"})
TAG_MAX = 40
TAGS_MAX = 32
COLLECTIONS_FILE = "collections.json"
LOCK_FILE = ".library.lock"
LOCK_TIMEOUT = 5.0
LOCK_STALE = 300.0
_ID = re.compile(r"[a-f0-9]{16}")
_DEFAULTS: dict[str, Any] = {
    "tags": [],
    "favorite": False,
    "removed_at": "",
    "collections": [],
    "group": "",
    "version": 1,
    "params": {},
    "op": "",
    "thumb": "",
    "name_revision": 0,
}


class LibraryBusy(RuntimeError):
    pass


def media_kind(name: str) -> str:
    suffix = Path(name).suffix.lower()
    if suffix in logic.IMAGES:
        return "image"
    if suffix in MODEL_SUFFIXES:
        return "model"
    if suffix in VIDEO_SUFFIXES:
        return "video"
    return "other"


def now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


@contextlib.contextmanager
def locked(root: Path):
    """Exclusive lock for multi-record edits. A lock older than LOCK_STALE is left by a crashed run."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / LOCK_FILE
    token = uuid.uuid4().hex
    deadline = time.monotonic() + LOCK_TIMEOUT
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as error:
            with contextlib.suppress(OSError):
                if time.time() - path.stat().st_mtime > LOCK_STALE:
                    path.unlink()
                    continue
            if time.monotonic() >= deadline:
                raise LibraryBusy("资产库正忙，请稍后再试") from error
            time.sleep(0.05)
            continue
        os.write(fd, token.encode())
        os.close(fd)
        break
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            if path.read_text(encoding="utf-8") == token:
                path.unlink()


def normalize(job: dict[str, Any]) -> dict[str, Any]:
    """A record with every library field present; ledger jobs written before M10 read as defaults."""
    out = copy.deepcopy({**_DEFAULTS, **job})
    out["media"] = media_kind(str(out.get("name") or out.get("result") or ""))
    return out


def ids_from(text: str) -> list[str]:
    """Comma or line separated record ids, de-duplicated in order. Anything but a 16-hex id is refused."""
    found = [part.strip() for part in re.split(r"[,\n]", text or "") if part.strip()]
    if not found:
        raise ValueError("请先选择资产")
    for ident in found:
        if not _ID.fullmatch(ident):
            raise ValueError(f"无效资产编号：{ident}")
    return list(dict.fromkeys(found))


def records(root: Path, *, removed: bool | None = False) -> list[dict[str, Any]]:
    """Asset records. ``removed=None`` returns both live and recently removed ones."""
    items = [normalize(job) for job in logic.list_jobs(root) if job.get("kind") == "asset"]
    return [item for item in items if removed is None or bool(item["removed_at"]) == removed]


def get(root: Path, ident: str) -> dict[str, Any]:
    try:
        return normalize(logic.read_job(root, ident))
    except (OSError, ValueError) as error:
        raise ValueError(f"找不到资产 {ident}") from error


def update(root: Path, ident: str, changes: dict[str, Any]) -> dict[str, Any]:
    folder = logic.job_folder(root, ident)
    current = get(root, ident)
    current.update(changes)
    stored = {key: value for key, value in current.items() if key != "media"}
    return logic.save_job(folder, stored)


def clean_tag(text: str) -> str:
    value = " ".join(unicodedata.normalize("NFC", text).split())
    if not value:
        raise ValueError("标签不能为空")
    if len(value) > TAG_MAX or any(unicodedata.category(c).startswith("C") for c in value):
        raise ValueError("标签 1–40 个字符，不含控制字符")
    return value


def _unique(values: Iterable[str]) -> list[str]:
    seen: dict[str, str] = {}
    for value in values:
        seen.setdefault(value.casefold(), value)
    return list(seen.values())


def change_tags(root: Path, ids: list[str], tags: Iterable[str], mode: str) -> dict[str, list[str]]:
    if mode not in ("add", "remove", "set"):
        raise ValueError("标签操作只能是 add、remove 或 set")
    wanted = _unique(clean_tag(tag) for tag in tags)
    if not wanted and mode != "set":
        raise ValueError("请给出至少一个标签")
    keys = {tag.casefold() for tag in wanted}
    result: dict[str, list[str]] = {}
    for ident in ids:
        current = get(root, ident)["tags"]
        if mode == "add":
            fresh = _unique([*current, *wanted])
        elif mode == "remove":
            fresh = [tag for tag in current if tag.casefold() not in keys]
        else:
            fresh = wanted
        if len(fresh) > TAGS_MAX:
            raise ValueError(f"每个资产最多 {TAGS_MAX} 个标签")
        update(root, ident, {"tags": fresh})
        result[ident] = fresh
    return result


def set_favorite(root: Path, ids: list[str], value: bool) -> list[str]:
    for ident in ids:
        update(root, ident, {"favorite": bool(value)})
    return ids


def remove(root: Path, ids: list[str]) -> list[str]:
    """Moves assets to recently removed. Nothing is deleted until purge."""
    for ident in ids:
        if not get(root, ident)["removed_at"]:
            update(root, ident, {"removed_at": now()})
    return ids


def restore(root: Path, ids: list[str]) -> list[str]:
    for ident in ids:
        if get(root, ident)["removed_at"]:
            update(root, ident, {"removed_at": ""})
    return ids


def purge(root: Path, ids: list[str]) -> list[str]:
    """Deletes removed assets: their folder (the only copy of the file), thumbnail and collection links."""
    from ..core.ops import inside

    removed = {record["id"]: record for record in records(root, removed=True)}
    targets = [ident for ident in ids if ident in removed]
    with locked(root):
        store = _read_store(root)
        for ident in targets:
            folder = inside(logic.job_folder(root, ident), root)
            shutil.rmtree(folder, ignore_errors=True)
            thumb = removed[ident].get("thumb")
            if thumb:
                with contextlib.suppress(OSError):
                    inside(root / thumb, root).unlink(missing_ok=True)
            for entry in store["collections"].values():
                entry["members"] = [m for m in entry.get("members", []) if m != ident]
        _write_store(root, store)
    return targets


def _read_store(root: Path) -> dict[str, Any]:
    path = root / COLLECTIONS_FILE
    if not path.is_file():
        return {"collections": {}, "batches": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("collections.json 格式错误")
    data.setdefault("collections", {})
    data.setdefault("batches", [])
    return data


def _write_store(root: Path, data: dict[str, Any]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    path = root / COLLECTIONS_FILE
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def read_store(root: Path) -> dict[str, Any]:
    return _read_store(root)


def parse_query(text: str) -> dict[str, Any]:
    """Smart-collection query as ``key=value`` pairs separated by ``;``. Unknown keys are refused."""
    query: dict[str, Any] = {}
    for part in (p.strip() for p in (text or "").split(";")):
        if not part:
            continue
        key, sep, value = part.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or key not in QUERY_KEYS or not value:
            raise ValueError(f"智能集合条件无效：{part}")
        if key == "media":
            if value not in MEDIA_KINDS:
                raise ValueError(f"媒体类型只能是 {', '.join(MEDIA_KINDS)}")
            query[key] = value
        elif key in ("favorite", "removed"):
            if value not in ("0", "1", "true", "false"):
                raise ValueError(f"{key} 只能是 1 或 0")
            query[key] = value in ("1", "true")
        else:
            query[key] = value
    return query


def matches(record: dict[str, Any], query: dict[str, Any], store: dict[str, Any] | None = None) -> bool:
    """Whether a record satisfies a smart query. An empty query matches live records."""
    if bool(record["removed_at"]) != bool(query.get("removed", False)):
        return False
    if "media" in query and record["media"] != query["media"]:
        return False
    if "favorite" in query and bool(record["favorite"]) != query["favorite"]:
        return False
    if "tag" in query and query["tag"].casefold() not in {t.casefold() for t in record["tags"]}:
        return False
    if "text" in query and query["text"].casefold() not in str(record.get("name", "")).casefold():
        return False
    if "collection" in query:
        entry = (store or {}).get("collections", {}).get(query["collection"], {})
        if record["id"] not in entry.get("members", []):
            return False
    return True


def create_collection(
    root: Path, name: str, *, kind: str = "folder", query: str = "", plan: dict[str, Any] | None = None
) -> dict[str, Any]:
    text = " ".join(name.split())
    if not text or len(text) > 80:
        raise ValueError("集合名称 1–80 个字符")
    if kind not in ("folder", "smart", "theme"):
        raise ValueError("集合类型只能是 folder、smart 或 theme")
    if kind == "theme" and not plan:
        raise ValueError("主题集合需要生产计划")
    with locked(root):
        store = _read_store(root)
        ident = uuid.uuid4().hex[:16]
        entry = {
            "id": ident,
            "name": text,
            "kind": kind,
            "members": [],
            "query": parse_query(query) if kind == "smart" else {},
            "plan": dict(plan) if kind == "theme" and plan else {},
            "created": now(),
        }
        store["collections"][ident] = entry
        _write_store(root, store)
    return entry


def _entry(store: dict[str, Any], collection_id: str) -> dict[str, Any]:
    entry = store["collections"].get(collection_id)
    if entry is None:
        raise ValueError("找不到集合")
    return entry


def rename_collection(root: Path, collection_id: str, name: str) -> None:
    text = " ".join(name.split())
    if not text or len(text) > 80:
        raise ValueError("集合名称 1–80 个字符")
    with locked(root):
        store = _read_store(root)
        _entry(store, collection_id)["name"] = text
        _write_store(root, store)


def delete_collection(root: Path, collection_id: str) -> None:
    """Removes the grouping only; the assets stay in the library."""
    with locked(root):
        store = _read_store(root)
        _entry(store, collection_id)
        del store["collections"][collection_id]
        _write_store(root, store)


def change_members(root: Path, collection_id: str, ids: list[str], *, remove_from: bool = False) -> None:
    with locked(root):
        store = _read_store(root)
        entry = _entry(store, collection_id)
        if entry["kind"] == "smart":
            raise ValueError("智能集合按条件自动包含资产，不能手动编辑")
        members = list(entry["members"])
        if remove_from:
            members = [m for m in members if m not in ids]
        else:
            members = list(dict.fromkeys([*members, *ids]))
        entry["members"] = members
        _write_store(root, store)


def collection_members(root: Path, collection_id: str) -> list[dict[str, Any]]:
    """Live assets in a folder or a smart collection, in library order."""
    store = _read_store(root)
    entry = _entry(store, collection_id)
    everything = records(root, removed=None)
    if entry["kind"] == "smart":
        query = dict(entry["query"])
        query.setdefault("removed", False)
        return [r for r in everything if matches(r, query, store)]
    wanted = set(entry["members"])
    return [r for r in everything if r["id"] in wanted and not r["removed_at"]]


def pending_inbox(root: Path) -> list[Path]:
    """Files in the inbox folder that the ledger has not recorded yet (same rule as ingest)."""
    known = {(job.get("name"), job.get("sha256")) for job in logic.list_jobs(root) if job["kind"] == "asset"}
    return [f for f in logic.inbox_candidates(root) if (f.name, logic.digest(f)) not in known]


def thumb_relpath(ident: str) -> str:
    """Thumbnail location inside the project, relative to the project folder."""
    if not _ID.fullmatch(ident):
        raise ValueError(f"无效资产编号：{ident}")
    return f"cache/thumbs/{ident}.png"


def fit(width: int, height: int, max_side: int) -> tuple[int, int]:
    """Thumbnail size: the longer side becomes ``max_side`` (or stays if smaller), aspect kept."""
    if width <= 0 or height <= 0:
        raise ValueError("图像尺寸必须为正")
    if not 8 <= max_side <= 4096:
        raise ValueError("缩略图边长须在 8–4096 之间")
    scale = min(1.0, max_side / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))
