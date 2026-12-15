# SPDX-License-Identifier: GPL-3.0-only
"""Project ledger: inbox ingestion, job records and result lookup. Pure Python."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import shutil
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

IMAGES = frozenset({".jpg", ".jpeg", ".png", ".webp"})
MEDIA = IMAGES | frozenset(
    {".obj", ".glb", ".fbx", ".mp4", ".mov", ".webm", ".exr", ".wav", ".blend", ".usd", ".usdz", ".stl"}
)
IMPORTABLE = frozenset({".png", ".jpg", ".jpeg", ".webp", ".glb", ".obj", ".fbx", ".stl"})
_JOB_ID = re.compile(r"[a-f0-9]{16}")


def ensure(root: Path) -> Path:
    for sub in ("inbox", "jobs"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def job_folder(root: Path, ident: str) -> Path:
    if not _JOB_ID.fullmatch(ident):
        raise ValueError("无效任务编号")
    return ensure(root) / "jobs" / ident


def _save(folder: Path, item: dict[str, Any]) -> dict[str, Any]:
    tmp = folder / (uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, folder / "job.json")
    return item


save_job = _save


def read_job(root: Path, ident: str) -> dict[str, Any]:
    return json.loads((job_folder(root, ident) / "job.json").read_text(encoding="utf-8"))


def list_jobs(root: Path) -> list[dict[str, Any]]:
    jobs = [read_job(root, path.parent.name) for path in (ensure(root) / "jobs").glob("*/job.json")]
    return sorted(jobs, key=lambda job: job["created"], reverse=True)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


Guard = Callable[[Path], object]


def new_asset_folder(root: Path, guard: Guard | None = None) -> tuple[str, Path]:
    ident = uuid.uuid4().hex[:16]
    folder = job_folder(root, ident)
    if guard:
        guard(folder)
    folder.mkdir()
    return ident, folder


def record_asset(folder: Path, ident: str, file: Path, name: str | None = None) -> dict[str, Any]:
    now = datetime.datetime.now(datetime.UTC).isoformat()
    return _save(
        folder,
        {
            "id": ident,
            "created": now,
            "kind": "asset",
            "status": "done",
            "prompt": "",
            "source": str(file),
            "result": str(file),
            "error": "",
            "name": name or file.name,
            "sha256": digest(file),
        },
    )


def store_asset(root: Path, source: Path, guard: Guard | None = None) -> dict[str, Any]:
    if not source.is_file() or source.suffix.lower() not in MEDIA:
        raise ValueError("素材文件不存在或格式不支持")
    ident, folder = new_asset_folder(root, guard)
    target = folder / ("input" + source.suffix.lower())
    shutil.copyfile(source, target)
    return record_asset(folder, ident, target, source.name)


def inbox_candidates(root: Path) -> list[Path]:
    inbox = ensure(root) / "inbox"
    return [
        f
        for f in sorted(inbox.iterdir())
        if f.is_file() and not f.is_symlink() and f.suffix.lower() in MEDIA and ".partial." not in f.name
    ]


def ingest_inbox(root: Path, guard: Guard | None = None) -> list[dict[str, Any]]:
    known = {(job.get("name"), job.get("sha256")) for job in list_jobs(root) if job["kind"] == "asset"}
    return [store_asset(root, f, guard) for f in inbox_candidates(root) if (f.name, digest(f)) not in known]


def adopt(root: Path, source: Path, guard: Guard | None = None) -> Path:
    """Use a file already in the project as is; copy anything else in as an asset."""
    resolved = source.expanduser().resolve()
    if resolved.is_file() and resolved.is_relative_to(ensure(root).resolve()):
        return resolved
    return Path(store_asset(root, resolved, guard)["result"])


def importable_result(root: Path, ident: str) -> Path:
    try:
        record = read_job(root, ident)
    except OSError as error:
        raise ValueError("未找到结果，请刷新任务") from error
    if not record.get("result"):
        raise ValueError("未找到结果，请刷新任务")
    path = Path(record["result"]).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("结果文件缺失或不在项目内")
    if path.suffix.lower() not in IMPORTABLE:
        raise ValueError("暂不支持此格式，请打开项目目录查看")
    return path
