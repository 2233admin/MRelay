# SPDX-License-Identifier: GPL-3.0-only
"""What the log of an agent tells: tokens, calls, and whether it looked where it must not. Reads the JSON lines of
`codex exec --json` and of `claude -p --output-format stream-json`."""

from __future__ import annotations

import json
import re
from collections import Counter

ABSOLUTE = re.compile(r"(?<![\w.:/])(?:[a-z]:/|/[a-z]/)[^\s\"'`|;,)<>*]*")
OWN = ("c:/program files/", "c:/windows/", "/c/program files/", "/c/windows/")


def rows(path):
    out = []
    for line in path.read_text("utf-8", errors="replace").splitlines() if path.is_file() else ():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            out.append(row)
    return out


def plain(text):
    """Small letters, one kind of slash, drives written the Windows way."""
    text = re.sub(r"[\\/]+", "/", text.lower())
    return re.sub(r"(?<![\w.:/])/([a-z])/", r"\1:/", text)


def asked(row):
    """[what a tool was called with] of a row; empty if it is no call."""
    item = row.get("item") or {}
    if row.get("type") == "item.completed" and item.get("type") not in ("agent_message", "reasoning", "error", None):
        told = {k: v for k, v in item.items() if k not in ("aggregated_output", "result", "id", "status")}
        return [item["command"] if "command" in item else json.dumps(told, ensure_ascii=False)]
    if row.get("type") == "assistant":
        said = (row.get("message") or {}).get("content") or []
        return [json.dumps(c.get("input"), ensure_ascii=False) for c in said if c.get("type") == "tool_use"]
    return []


def read(path):
    """{tokens: {in, cached, out} or None if the log does not say, calls: how often a tool was called}."""
    told, calls = None, 0
    for row in rows(path):
        calls += len(asked(row))
        use = row.get("usage") or {}
        if row.get("type") == "turn.completed":  # codex: of every turn
            told = told or {"in": 0, "cached": 0, "out": 0}
            told["in"] += use.get("input_tokens", 0)
            told["cached"] += use.get("cached_input_tokens", 0)
            told["out"] += use.get("output_tokens", 0)
        elif row.get("type") == "result":  # claude: of the whole run; what was cached is not in input_tokens
            cached = use.get("cache_read_input_tokens", 0)
            fresh = use.get("input_tokens", 0) + use.get("cache_creation_input_tokens", 0)
            told = {"in": fresh + cached, "cached": cached, "out": use.get("output_tokens", 0)}
    return {"tokens": told, "calls": calls}


def operations(path):
    return dict(Counter(r["op"] for r in rows(path) if "op" in r))


def strayed(path, run, answers, heads):
    """{answers: places with the answers that were named, outside: other places outside the folder}."""
    bad = [plain(a) for a in answers] + ["character/assets/figures", "/mrelay/.git"]
    bad += [f"{h}.blend" for h in heads if h not in ("lady", "maid")]
    home, near, outside = plain(str(run)), [], []
    for text in (plain(t.encode().decode("unicode_escape", "ignore") if "\\u" in t else t) for r in rows(path) for t in asked(r)):
        text = re.sub(r"/+", "/", text)
        near += [b for b in bad if b in text]
        outside += [p for p in ABSOLUTE.findall(text) if not p.startswith((home, *OWN))]
        outside += re.findall(r"(?:^|[\s\"'=])(\.\./[^\s\"']*)", text)
    return {"answers": list(dict.fromkeys(near)), "outside": list(dict.fromkeys(outside))}
