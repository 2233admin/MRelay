# SPDX-License-Identifier: GPL-3.0-only
"""The history of a figure as a cutting table: every moment names, for each part, which version of it was there.
Nothing is ever overwritten; going back is a new moment made of older versions."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from ..vision import parcel
from . import checks, steps, tries

FOLDER = "moments"
KINDS = "own", "whole", "head"  # what is being worked on, all of it, the head close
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


def own(parts, step):
    return [p for p in parts if steps.step_of(p) == step]


def near(kind, step, parts):
    """Whether a picture shows only the head of the figure."""
    return kind == "head" or (kind == "own" and step in ("head", "hair") and bool(own(parts, step)))


def marks_of(file):
    return file.removesuffix(".png") + "_marks.png"


def marked(whose, top, wires):
    """Two things in one grey picture: whose part is seen at each pixel, and where the edge of a face runs. 0 is
    paper, else twice the number of the part in the moment, from 1, and one more on an edge."""
    there = np.where(top >= 0, np.minimum(whose[top], 125) + 1, 0)
    return (there * 2 + ((there > 0) & wires)).astype(np.uint8)


def drawing(home):
    """What is known of the original drawing: pictures {whole, head, bare}, and for each which sides are drawn."""
    path = home / FOLDER / "drawing.json"
    return json.loads(path.read_text("utf-8")) if path.is_file() else {}


def lay(home, told):
    (home / FOLDER / "drawing.json").write_text(json.dumps(told, ensure_ascii=False), "utf-8")


def stamp(home):
    """Changes when there is something new to show."""
    files = home / FOLDER / "moments.jsonl", home / FOLDER / "drawing.json", home / tries.FILE
    return "-".join(f"{q.stat().st_mtime_ns:x}.{q.stat().st_size:x}" if q.is_file() else "0" for q in files)


def told(home, name, pane):
    """Everything the page shows but the pictures, which are named only."""
    rows, sheet = read(home), drawing(home)
    said = {
        t["try"]: {"good": t["good"], "words": t["words"]} for t in tries.read(home) if t["good"] is not None
    }
    shown = []
    for row in rows:
        pictures = row.get("pictures", {})
        marks = {f: marks_of(f) for f in pictures.values() if (home / FOLDER / marks_of(f)).is_file()}
        close = {k: near(k, row.get("step"), row["parts"]) for k in pictures}
        shown.append(
            {
                **{k: row[k] for k in ("number", "at", "step", "note", "parts", "from") if k in row},
                "pictures": pictures,
                "marks": marks,
                "near": close,
                "checked": bool(row.get("checks")),
                "failed": failed(row),
                "said": said.get(row.get("try")),
            }
        )
    return {
        "name": name,
        "pane": pane,
        "moments": shown,
        "lanes": lanes(rows),
        "names": {p: parcel.label(p) for row in rows for p in row["parts"]},
        "steps": {n: what for n, what, _ in steps.STEPS},
        "drawing": sheet.get("pictures", {}),
        "sides": sheet.get("sides", {}),
    }


def page(home, name, pane):
    """One file that plays the whole history, with its pictures inside."""
    data = told(home, name, pane)
    files = {f for m in data["moments"] for q in (m["pictures"], m["marks"]) for f in q.values()}
    data["files"] = {
        f: "data:image/png;base64," + base64.b64encode((home / FOLDER / f).read_bytes()).decode()
        for f in sorted(files | set(data["drawing"].values()))
    }
    return PAGE.read_text("utf-8").replace(
        "/*DATA*/null", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    )
