# SPDX-License-Identifier: GPL-3.0-only
"""The history of a figure as a cutting table: every moment names, for each part, which version of it was there.
Nothing is ever overwritten; going back is a new moment made of older versions."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from . import checks

FOLDER = "moments"
PAGE = Path(__file__).with_name("moments.html")


def read(home):
    path = home / FOLDER / "moments.jsonl"
    return [json.loads(q) for q in path.read_text("utf-8").splitlines()] if path.is_file() else []


def add(home, row):
    """Adds a moment after the newest one. `row`: parts {part: version}, and whatever is to be remembered."""
    rows = read(home)
    row = {"number": len(rows) + 1, **row}
    (home / FOLDER).mkdir(parents=True, exist_ok=True)
    with (home / FOLDER / "moments.jsonl").open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def find(rows, number):
    for row in rows:
        if row["number"] == number:
            return row
    raise ValueError(f"时间轴上没有第 {number} 步，现有 {len(rows)} 步")


def mixed(now, then, parts):
    """The versions after the named parts went back to `then`, all of them if none is named."""
    known = {**now, **then}
    if strange := [p for p in parts if p not in known]:
        raise ValueError(f"时间轴上没有 {'、'.join(strange)}；有 {'、'.join(known)}")
    out = dict(now)
    for part in parts or known:
        if part in then:
            out[part] = then[part]
        else:
            out.pop(part, None)
    return out


def lanes(rows):
    """{part: [(version, first moment, last moment)]}: the clips on each track."""
    out = {}
    for i, row in enumerate(rows):
        for part, version in row["parts"].items():
            clips = out.setdefault(part, [])
            if clips and clips[-1][0] == version and clips[-1][2] == i - 1:
                clips[-1] = (version, clips[-1][1], i)
            else:
                clips.append((version, i, i))
    return out


def failed(row):
    """What did not pass at that moment, short."""
    out = []
    for key, value in row.get("checks", {}).items():
        code, _, of = key.partition("/")
        c = checks.BY_CODE.get(code)
        if c and c.fails(value) and (not c.kind or c.kind == row.get("kind", "anime")):
            out.append(
                f"{of if code.startswith('RING') else ''}{c.what} {value:{c.show}}（{'至少' if c.low else '最多'} {c.gate:{c.show}}）"
            )
    return out


def page(home, name, pane, heads=()):
    """One file that plays the whole history, with its pictures inside. `heads`: what the tries say, by moment."""
    rows = read(home)
    shown = []
    for row in rows:
        pictures = {}
        for kind, file in row.get("pictures", {}).items():
            data = (home / FOLDER / file).read_bytes()
            pictures[kind] = "data:image/png;base64," + base64.b64encode(data).decode()
        shown.append(
            {**row, "pictures": pictures, "failed": failed(row), "said": dict(heads).get(row.get("try"))}
        )
    data = json.dumps(
        {"name": name, "moments": shown, "lanes": lanes(rows), "pane": pane}, ensure_ascii=False
    )
    return PAGE.read_text("utf-8").replace("/*DATA*/null", data.replace("</", "<\\/"))
