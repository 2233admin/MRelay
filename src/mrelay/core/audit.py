from __future__ import annotations

import datetime
import json
import threading
from pathlib import Path

_lock = threading.Lock()


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


def append(path: Path | None, record: dict) -> None:
    if path is None:
        return
    line = json.dumps({"ts": now(), **record}, ensure_ascii=False, sort_keys=True)
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")


def read(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
