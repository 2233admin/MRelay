# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""The history of a figure as a cutting table: every moment names, for each part, which version of it was there.
Nothing is ever overwritten; going back is a new moment made of older versions."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from ..vision import parcel
from . import checks, record, steps, tries

FOLDER = "moments"
MOST = 3000  # operations the page lists
ORANGE = 224, 138, 40  # what changed
HERE = Path(FOLDER) / "here.json"  # only there when the work does not stand at the newest moment
AGAIN = Path(FOLDER) / "checks.jsonl"  # moments that were measured again
NOTES = Path(FOLDER) / "notes.jsonl"
MAIN = "主线"
KINDS = "own", "whole", "head"  # what is being worked on, all of it, the head close
PAGE = Path(__file__).with_name("moments.html")


def read(home):
    """All moments. Where one was measured again with a newer set of checks, that is what it says."""
    path, newer = home / FOLDER / "moments.jsonl", home / AGAIN
    rows = [json.loads(q) for q in path.read_text("utf-8").splitlines()] if path.is_file() else []
    for line in newer.read_text("utf-8").splitlines() if newer.is_file() else ():
        found = json.loads(line)
        rows[found["number"] - 1] |= found
    return rows


def measured(home, number, found, **more):
    """Remembers what the present set of checks says of an older moment; what was said then stays in its own row."""
    with (home / AGAIN).open("a", encoding="utf-8", newline="\n") as file:
        row = {"number": number, "set": checks.version(), "checks": found, **more}
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


def add(home, row):
    """Adds a moment after the one where the work stands. `row`: parts {part: version}, and whatever is to be
    remembered. Work that started anew from an older moment is a line of its own."""
    rows = read(home)
    at = here(home, rows)
    line = {"line": at["line"]} if at["line"] != MAIN else {}
    row = {"number": len(rows) + 1, "came": at["number"], **line, **row}
    (home / FOLDER).mkdir(parents=True, exist_ok=True)
    (home / HERE).unlink(missing_ok=True)  # the newest one is where the work stands
    with (home / FOLDER / "moments.jsonl").open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def line_of(row):
    return row.get("line", MAIN)


def came(rows, row):
    """The moment that this one was made from; None for the first. Old histories are one line without a word of it."""
    number = row.get("came", row["number"] - 1)
    return find(rows, number) if number else None


def path(rows, number):
    """All moments that led to this one, and it."""
    out, row = [], find(rows, number) if number else None
    while row:
        out.append(row)
        row = came(rows, row)
    return out[::-1]


def lines(rows):
    """{name: {"from": the moment it left the other line at, 0 for the first, "first", "last"}}"""
    out = {}
    for row in rows:
        at = out.setdefault(
            line_of(row), {"from": row.get("came", row["number"] - 1) or 0, "first": row["number"]}
        )
        at["last"] = row["number"]
    return out


def here(home, rows):
    """Where the work stands: {"number", "line"}. That is the newest moment, unless an older one was gone to."""
    path = home / HERE
    if path.is_file():
        at = json.loads(path.read_text("utf-8"))
        if at["number"] <= len(rows):
            return at
    return {"number": rows[-1]["number"], "line": line_of(rows[-1])} if rows else {"number": 0, "line": MAIN}


def go(home, number, line):
    """From now on the work stands at this moment, and what comes next belongs to the line."""
    (home / HERE).write_text(json.dumps({"number": number, "line": line}, ensure_ascii=False), "utf-8")


def compared(rows, one, other):
    """Two moments next to each other: the checks of both, and the parts that are not the same."""
    a, b = find(rows, one), find(rows, other)
    was, now = a.get("checks") or {}, b.get("checks") or {}
    return {
        "parts": [p for p in {**a["parts"], **b["parts"]} if a["parts"].get(p) != b["parts"].get(p)],
        "better": checks.better(was, now),
        "worse": checks.worse(was, now),
        "failed": [failed(a) if was else None, failed(b) if now else None],
    }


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


def spoken(rows, looks):
    """{number of a moment: what a person last said of it}. A look at which nothing had changed has no moment of its
    own: what was said of it goes to the one that was there."""
    out = {}
    for look in looks:
        if look.get("good") is None:
            continue
        there = [r for r in rows if r.get("try") == look["try"]]
        there = there or [r for r in rows if r.get("at", 0) <= look.get("at", 0)]
        if there:
            out[there[-1]["number"]] = {"good": look["good"], "words": look["words"]}
    return out


def good(rows, looks, after=0):
    """The number of the last moment that a person liked, 0 if there is none."""
    said = spoken(rows, looks)
    return max((n for n, q in said.items() if q["good"] and n > after), default=0)


def strayed(rows, only):
    """The parts that changed in the newest moment though only others were to; `only`: parts, from which moment."""
    if not only or not rows:
        return []
    was, now = find(rows, only["from"])["parts"], rows[-1]["parts"]
    return [p for p in {**was, **now} if was.get(p) != now.get(p) and p not in only["parts"]]


def done(rows, log, looks):
    """The operations as the page lists them. `at`: the place of the moment they led to, one past the last if it is
    not kept yet; what a person said stands where it was said of."""
    place = {r["number"]: n for n, r in enumerate(rows)}
    said = {r["try"]: n for n, r in enumerate(rows) if "try" in r}
    out = []
    for q in log[-MOST:]:
        at = place.get(q["to"], len(rows))
        if q["op"] == "asset.said":
            at = said.get(q.get("params", {}).get("number"), at - 1)
        out.append({**{k: q[k] for k in q if k != "to"}, "at": at})
    return sorted(out, key=lambda q: q["at"])


def own(parts, step):
    return [p for p in parts if steps.step_of(p) == step]


def near(kind, step, parts):
    """Whether a picture shows only the head of the figure."""
    return kind == "head" or (kind == "own" and step in ("head", "hair") and bool(own(parts, step)))


def show(row, was):
    """The kind of picture in which the change since the moment before is best seen."""
    step, have = row.get("step"), row.get("pictures", {})
    changed = (
        [p for p in {**row["parts"], **was["parts"]} if row["parts"].get(p) != was["parts"].get(p)]
        if was
        else []
    )
    if changed and len(own(changed, step)) < len(changed):
        kind = "head" if all(steps.step_of(p) in ("head", "hair") for p in changed) else "whole"
    else:
        kind = "own"
    return kind if kind in have else next(iter(have), "whole")


def marks_of(file):
    return file.removesuffix(".png") + "_marks.png"


def marked(whose, top, wires):
    """Two things in one grey picture: whose part is seen at each pixel, and where the edge of a face runs. 0 is
    paper, else twice the number of the part in the moment, from 1, and one more on an edge."""
    there = np.where(top >= 0, np.minimum(whose[top], 125) + 1, 0)
    return (there * 2 + ((there > 0) & wires)).astype(np.uint8)


def moved(row, was, marks, marks_was):
    """Where a part is seen that is another version than in the moment before, or was seen then."""
    out = np.zeros(marks.shape, bool)
    for one, other, seen in ((row, was, marks), (was, row, marks_was)):
        hot = [False] + [other["parts"].get(p) != v for p, v in one["parts"].items()]
        out |= np.array(hot)[np.minimum(seen >> 1, len(hot) - 1)]
    return out


def wrapped(text, wide, most=2):
    """Broken into lines of so many Chinese signs; Blender breaks a line only at a blank."""
    lines, used = [""], 0
    for sign in text.replace("\n", " "):
        room = 1 if ord(sign) > 0x2E7F or sign in "“”…" else 0.62
        if used + room > wide:
            if len(lines) == most:
                lines[-1] = lines[-1][:-1] + "…"
                break
            lines.append("")
            used = 0
        lines[-1] += sign
        used += room
    return "\n".join(lines)


def lit(now, was, where):
    """Grey clay, 0 to 1, in three colours, with what differs from the clay before in orange, as on the page."""
    far = abs(now - was) * 255
    much = (far > 2) & where
    paper = now > 0.955
    share = np.where(much, np.where(paper, 0.3, 0.3 + 0.5 * np.minimum(1, (far - 2) / 14)), 0)[..., None]
    light = np.where(paper, 1, 0.45 + 0.55 * now / 0.8)[..., None]
    return now[..., None] * (1 - share) + np.array(ORANGE) / 255 * light * share


def drawing(home):
    """What is known of the original drawing: pictures {whole, head, bare}, and for each which sides are drawn."""
    path = home / FOLDER / "drawing.json"
    return json.loads(path.read_text("utf-8")) if path.is_file() else {}


def lay(home, told):
    (home / FOLDER / "drawing.json").write_text(json.dumps(told, ensure_ascii=False), "utf-8")


def stamp(home):
    """Changes when there is something new to show."""
    names = f"{FOLDER}/moments.jsonl", f"{FOLDER}/drawing.json", record.FILE, tries.FILE
    files = [home / n for n in (*names, HERE, AGAIN, NOTES)]
    return "-".join(f"{q.stat().st_mtime_ns:x}.{q.stat().st_size:x}" if q.is_file() else "0" for q in files)


def told(home, name, pane):
    """Everything the page shows but the pictures, which are named only."""
    from . import loop, story  # they are made of moments

    rows, sheet, looks = read(home), drawing(home), tries.read(home)
    said = spoken(rows, looks)
    shown = []
    for row in rows:
        was = came(rows, row)
        pictures = {k: f for k, f in row.get("pictures", {}).items() if (home / FOLDER / f).is_file()}
        marks = {f: marks_of(f) for f in pictures.values() if (home / FOLDER / marks_of(f)).is_file()}
        close = {k: near(k, row.get("step"), row["parts"]) for k in pictures}
        shown.append(
            {
                **{
                    k: row[k]
                    for k in ("number", "at", "step", "note", "parts", "from", "outside", "strayed")
                    if k in row
                },
                "pictures": pictures,
                "marks": marks,
                "near": close,
                "show": show(row, was),
                "checked": bool(row.get("checks")),
                "failed": failed(row),
                "did": [story.brief(q, story.usual(q), False) for q in story.steps_of(rows, row)]
                if "by" in row
                else [],
                "said": said.get(row["number"]),
            }
        )
    return {
        "name": name,
        "pane": pane,
        "moments": shown,
        "here": here(home, rows),
        "notes": loop.notes(home)[-3:],
        "lines": [
            {
                "name": n,
                "from": q["from"],
                "moments": [r["number"] - 1 for r in way],
                "own": [r["number"] - 1 for r in way if line_of(r) == n],
                "lanes": lanes(way),
            }
            for n, q in lines(rows).items()
            for way in (path(rows, q["last"]),)
        ],
        "done": done(rows, record.read(home), looks),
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
