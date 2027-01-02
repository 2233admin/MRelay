# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""One clean row for every look at a figure: what was being made, how near it is to the drawing, how long it took,
and what a person said of it. Few rows, all of one kind, to learn from which change was worth its time."""

from __future__ import annotations

import json
import time

FILE = "tries.jsonl"


def read(home):
    path = home / FILE
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()] if path.is_file() else []


def _write(home, rows):
    home.mkdir(parents=True, exist_ok=True)
    (home / FILE).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")


def add(home, row, now=None):
    """Adds the row with its time, and the seconds since the look before it."""
    rows, now = read(home), time.time() if now is None else now
    row = {
        "at": round(now),
        "took": round(now - rows[-1]["at"]) if rows else None,
        **row,
        "good": None,
        "words": "",
    }
    _write(home, [*rows, row])
    return row


def judge(home, number, good, words):
    if not words.strip():
        raise ValueError("words 要写人的原话")
    rows = read(home)
    for row in rows:
        if row["try"] == number:
            row |= {"good": good, "words": words.strip()}
            _write(home, rows)
            return row
    raise ValueError(f"没有第 {number} 次，现有 {[r['try'] for r in rows]}")
