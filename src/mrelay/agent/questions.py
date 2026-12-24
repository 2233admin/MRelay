# SPDX-License-Identifier: GPL-3.0-only
# Tripo InfHeartOS src/studio/agent/tools/question_tools.py (parse_question_arguments,
# normalize_question_answers, render_question_result); MRelay keeps one question card per call,
# stored in the project and answered from the panel. The plan waits while its question is open.
"""Clarifying questions for the human, stored in <project>/.mrelay/questions.json. No bpy here."""

from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import logic as plan_logic

MAX_TEXT = 512
MAX_OPTION = 64
MAX_OPTIONS = 4
MAX_OPEN = 32
MAX_KEPT = 256
OPEN, ANSWERED, SKIPPED = "open", "answered", "skipped"


def _file(root: Path) -> Path:
    return Path(root) / ".mrelay" / "questions.json"


def load(root: Path) -> list[dict[str, Any]]:
    file = _file(root)
    if not file.is_file():
        return []
    data = json.loads(file.read_text(encoding="utf-8"))
    rows = data.get("questions") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise ValueError("提问文件无效")
    return rows


def _save(root: Path, rows: list[dict[str, Any]]) -> None:
    file = _file(root)
    file.parent.mkdir(parents=True, exist_ok=True)
    temp = file.with_suffix(".tmp")
    temp.write_text(
        json.dumps({"questions": rows[-MAX_KEPT:]}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    os.replace(temp, file)


def parse_options(options_json: str) -> list[str]:
    """Zero to four short answers; an empty list means a free-text answer."""
    if not options_json.strip():
        return []
    raw = json.loads(options_json)
    if not isinstance(raw, list) or len(raw) > MAX_OPTIONS:
        raise ValueError(f"options_json must be a list of up to {MAX_OPTIONS} strings")
    options: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip() or len(item) > MAX_OPTION:
            raise ValueError(f"each option must be 1 to {MAX_OPTION} characters")
        if item.strip() not in options:
            options.append(item.strip())
    return options


def ask(root: Path, text: str, options: list[str], plan_id: str = "") -> dict[str, Any]:
    text = text.strip()
    if not text or len(text) > MAX_TEXT:
        raise ValueError(f"问题须为 1 到 {MAX_TEXT} 字")
    if plan_id and not plan_logic.valid_plan_id(plan_id):
        raise ValueError("plan_id is not a valid plan id")
    rows = load(root)
    if sum(1 for row in rows if row["state"] == OPEN) >= MAX_OPEN:
        raise ValueError(f"待回答的问题已达 {MAX_OPEN} 个")
    item = {
        "id": uuid.uuid4().hex,
        "text": text,
        "options": options,
        "plan_id": plan_id,
        "state": OPEN,
        "answer": "",
        "created": datetime.now(UTC).isoformat(),
    }
    _save(root, [*rows, item])
    return item


def _update(root: Path, ident: str, change) -> dict[str, Any]:
    rows = load(root)
    for row in rows:
        if row["id"] == ident:
            if row["state"] != OPEN:
                raise ValueError("这个问题已经处理过")
            change(row)
            _save(root, rows)
            return row
    raise ValueError("没有这个问题")


def answer(root: Path, ident: str, value: str) -> dict[str, Any]:
    value = value.strip()
    if not value or len(value) > MAX_TEXT:
        raise ValueError(f"回答须为 1 到 {MAX_TEXT} 字")

    def change(row):
        if row["options"] and value not in row["options"]:
            raise ValueError("回答须是给出的选项之一")
        row.update(state=ANSWERED, answer=value, answered=datetime.now(UTC).isoformat())

    return _update(root, ident, change)


def skip(root: Path, ident: str) -> dict[str, Any]:
    return _update(root, ident, lambda row: row.update(state=SKIPPED))


def open_questions(root: Path) -> list[dict[str, Any]]:
    return [row for row in load(root) if row["state"] == OPEN]


def open_for_plan(root: Path, plan_id: str) -> list[dict[str, Any]]:
    return [row for row in open_questions(root) if row.get("plan_id") == plan_id]


def answered_for_plan(root: Path, plan_id: str) -> list[dict[str, Any]]:
    """Answers given for a plan, so the next planning round can read them."""
    return [row for row in load(root) if row.get("plan_id") == plan_id and row["state"] == ANSWERED]
