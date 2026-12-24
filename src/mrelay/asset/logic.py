# SPDX-License-Identifier: GPL-3.0-only
"""What an asset is made of, in which order, and what to do next. Pure Python.

Each step owns its objects and is published as a numbered version that never changes. A step works on published
versions of the steps it needs. A new version of a need sends the later steps back: `redo` if its topology changed
(weights, shape keys and fitted parts are lost), `recheck` if only points moved.

A modelled step is split twice: into parts (breakdown.json), and into passes over all of them: form, build, flow,
detail. No part starts a pass before every part has finished the one before. Changing a part reopens that part only.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

BREAKDOWN = json.loads((Path(__file__).parent / "breakdown.json").read_text(encoding="utf-8"))
PASSES = [ident for ident, _ in BREAKDOWN["passes"]]
PASS_LABELS = dict(BREAKDOWN["passes"])
REGIONS = {"base": BREAKDOWN["base"]}  # parts of one mesh; other steps have one part per object
PLAN = json.loads((Path(__file__).parent / "plan.json").read_text(encoding="utf-8"))
MOVED = 0.05  # share of a part's size its box may shift before form and build are looked at again


@dataclass(frozen=True)
class Step:
    id: str
    label: str
    needs: tuple[str, ...]
    how: str
    owns: tuple[str, ...] = ()  # object names; empty: the caller names them, or the step has no objects
    skips: tuple[str, ...] = ()
    open_ends: tuple[str, ...] = ()  # meshes that may have a boundary
    clear_of: str = ""  # step whose surface these parts must not sink into
    objects: bool = True
    signoff: bool = False  # the user has to like it before anything is built on it
    moves: tuple[tuple[str, tuple[str, ...]], ...] = ()  # object, the shape keys it must have to be animated


KINDS: dict[str, tuple[Step, ...]] = {
    "character": (
        Step("plan", "拆件与描线", (), "列部件表；character.trace 描正视图", objects=False),
        Step("base", "素体", ("plan",), "先从参考图量比例，character.proportion 调到位，character.measure 核对；只移动点，不改布线",
             ("Doll.Body", "Doll.Head"), open_ends=("Doll.Body", "Doll.Head"), signoff=True),
        Step("face", "眼睛和嘴", ("base",), "睫毛和眉用 character.plate，一件成形", ("Doll.*",),
             ("Doll.Body", "Doll.Head", "*.Rig"), open_ends=("Doll.Sclera*", "Doll.Iris*", "Doll.Amber*", "Doll.Pupil*", "Doll.Shine*", "Doll.Spark*", "Doll.Shade*", "Doll.Accent*", "Doll.Lip"), signoff=True),
        Step("hair", "头发", ("base", "face"), "character.hair，几大片，先画边线", ("Hair.*",), clear_of="base", signoff=True),
        Step("clothes", "衣服", ("base",), "character.garment，从内到外", clear_of="base", signoff=True),
        Step("extras", "鞋和配饰", ("base", "hair", "clothes"), "重复件只做一次", clear_of="base", signoff=True),
        Step("rig", "绑定", ("base", "face", "hair", "clothes", "extras"), "character.rig；模型全部点头以后才开始", ("*",),
             moves=(("Doll.Head", ("eyeBlink", "jawOpen")),)),
        Step("surface", "上色", ("base", "face", "hair", "clothes", "extras"), "结构都发布以后再做", objects=False),
    )
}  # fmt: skip


def steps(kind: str) -> tuple[Step, ...]:
    if kind not in KINDS:
        raise ValueError(f"没有 {kind} 这类资产，现有 {sorted(KINDS)}")
    return KINDS[kind]


def step(kind: str, ident: str) -> Step:
    for s in steps(kind):
        if s.id == ident:
            return s
    raise ValueError(f"没有 {ident} 这一步，现有 {[s.id for s in steps(kind)]}")


def unread(data: dict[str, Any]) -> list[str]:
    """What a traced sheet still lacks before a face and a body can be fitted to it."""
    marks, lines = data.get("marks", {}), data.get("lines", {})
    out = [f"标记点 {m['id']}：{m['what']}" for m in PLAN["marks"] if m["need"] and m["id"] not in marks]
    for row in PLAN["lines"]:
        names = [f"{row['id']}.{side}" for side in "LR"] if row.get("sides") else [row["id"]]
        if row["need"] and not any(n in lines for n in names):
            out.append(f"线 {' 或 '.join(names)}：{row['what']}")
    return out


def owned(s: Step, names: list[str]) -> list[str]:
    return [
        n
        for n in names
        if any(fnmatchcase(n, p) for p in s.owns) and not any(fnmatchcase(n, p) for p in s.skips)
    ]


def plain(name: str) -> str:
    """Left and right are one part."""
    return re.sub(r"\.[LR](?=\.|$)", "", name)


def split(s: Step) -> bool:
    return s.id in REGIONS or s.id in BREAKDOWN["each"]


def part(s: Step, ident: str) -> dict[str, Any]:
    """Label and what to look for in each pass."""
    if s.id not in REGIONS:
        return {"id": ident, "label": ident, **BREAKDOWN["each"][s.id]}
    return next(p for p in REGIONS[s.id] if p["id"] == ident)


def passed(marks: dict[str, Any], now: dict[str, Any]) -> int:
    """How many passes of a part still hold for its present mesh."""
    for count, ident in enumerate(PASSES):
        mark = marks.get(ident)
        if not mark:
            return count
        if ident == "detail":
            holds = mark["exact"] == now["exact"]
        elif ident == "flow":
            holds = mark["flow"] == now["flow"]
        else:
            size = max(b - a for a, b in zip(mark["box"][:3], mark["box"][3:], strict=True))
            holds = all(abs(a - b) <= MOVED * size for a, b in zip(mark["box"], now["box"], strict=True))
        if not holds:
            return count
    return len(PASSES)


def progress(sheet: dict[str, Any], s: Step, now: dict[str, dict[str, Any]]) -> dict[str, int]:
    marks = sheet.get("parts", {}).get(s.id, {})
    return {ident: passed(marks.get(ident, {}), p) for ident, p in now.items()}


def mark(sheet: dict[str, Any], s: Step, now: dict[str, Any], ident: str, seen: str) -> str:
    """Record the next pass of a part. The picture has to be of the mesh as it is."""
    have = progress(sheet, s, now)
    if have[ident] == len(PASSES):
        raise ValueError(f"{part(s, ident)['label']}四遍都过了")
    behind = [part(s, k)["label"] for k, n in have.items() if n < have[ident]]
    if behind:
        raise ValueError(f"先把{PASS_LABELS[PASSES[min(have.values())]]}这一遍做完：{'、'.join(behind)}")
    mine = sheet.setdefault("parts", {}).setdefault(s.id, {}).setdefault(ident, {})
    if mine.get("shown") != now[ident]["exact"]:
        raise ValueError("先不带 seen 调一次，看过现在这个样子的图再记")
    done = PASSES[have[ident]]
    for later in PASSES[have[ident] :]:
        mine.pop(later, None)
    mine[done] = {**now[ident], "seen": seen.strip()}
    return done


def new(name: str, kind: str) -> dict[str, Any]:
    steps(kind)
    return {"name": name, "kind": kind, "steps": {}, "parts": {}}


def unfinished(sheet: dict[str, Any], s: Step) -> str:
    """The pass a published step still needs, or nothing. Assets from before the split have no `parts`."""
    record = sheet["steps"].get(s.id, {})
    if "parts" not in sheet or not split(s) or not record.get("version"):
        return ""
    return next(iter(PASSES[record.get("passes", 0) :]), "")


def state(sheet: dict[str, Any], s: Step) -> tuple[str, str]:
    """(state, why). blocked, todo, notes, redo, recheck, review or done."""
    have = sheet["steps"]
    missing = [n for n in s.needs if not have.get(n, {}).get("version")]
    if missing:
        labels = "、".join(step(sheet["kind"], n).label for n in missing)
        return "blocked", f"先发布{labels}"
    rough = [step(sheet["kind"], n) for n in s.needs if unfinished(sheet, step(sheet["kind"], n))]
    if rough:
        return "blocked", "、".join(f"{r.label}还差{PASS_LABELS[unfinished(sheet, r)]}" for r in rough)
    mine = have.get(s.id, {})
    if not mine.get("version"):
        for need in (step(sheet["kind"], n) for n in s.needs):
            if need.signoff and have[need.id].get("approved") != have[need.id]["version"]:
                return "blocked", f"用户还没认可{need.label} v{have[need.id]['version']}"
        return "todo", s.how
    waiting = [n["text"] for n in mine.get("notes", []) if not n.get("done")]
    if waiting:
        return "notes", "；".join(waiting)
    moved = []
    for need, used in mine.get("used", {}).items():
        now = have[need]
        label = step(sheet["kind"], need).label
        if now["topology"] != used["topology"]:
            return "redo", f"{label} v{now['version']} 改了布线"
        if now["shape"] != used["shape"]:
            moved.append(f"{label} v{now['version']} 动了形状")
    if moved:
        return "recheck", "，".join(moved)
    if s.signoff and mine.get("approved") != mine["version"]:
        return "review", f"v{mine['version']} 等用户看图点头"
    if left := unfinished(sheet, s):
        return "todo", f"v{mine['version']} 已认可，接着逐个部件做{PASS_LABELS[left]}，用 asset.part"
    return "done", f"v{mine['version']}"


def overview(sheet: dict[str, Any]) -> list[dict[str, str]]:
    out = []
    for s in steps(sheet["kind"]):
        name, why = state(sheet, s)
        out.append({"step": s.id, "label": s.label, "state": name, "why": why})
    return out


def upcoming(sheet: dict[str, Any]) -> dict[str, str] | None:
    """The one step to work on now: the earliest that is not done. Nothing later starts before it."""
    return next((row for row in overview(sheet) if row["state"] not in ("done", "blocked")), None)


def publish(sheet: dict[str, Any], s: Step, record: dict[str, Any]) -> int:
    """Add a version. It answers the open notes, so it has to differ from the last one."""
    name, why = state(sheet, s)
    if name == "blocked":
        raise ValueError(f"{s.label}还不能发布：{why}")
    have = sheet["steps"]
    last = have.get(s.id)
    if (
        name in ("notes", "review", "done", "todo")
        and last
        and all(last.get(k) == record.get(k) for k in ("topology", "shape", "passes"))
    ):
        raise ValueError(
            f"和 v{last['version']} 一模一样" + (f"，意见还没处理：{why}" if name == "notes" else "")
        )
    mine = have.setdefault(s.id, {"version": 0, "notes": []})
    version = mine["version"] + 1
    for note in mine["notes"]:
        note.setdefault("done", version)
    used = {n: {k: have[n][k] for k in ("version", "topology", "shape")} for n in s.needs}
    mine.update(record, version=version, used=used)
    return version


def note(sheet: dict[str, Any], s: Step, text: str) -> None:
    mine = sheet["steps"].get(s.id)
    if not mine or not mine.get("version"):
        raise ValueError(f"{s.label}还没有发布过，没有可以提意见的版本")
    if not text.strip():
        raise ValueError("意见不能为空")
    mine.setdefault("notes", []).append({"text": text.strip(), "on": mine["version"]})


def approve(sheet: dict[str, Any], s: Step, words: str) -> None:
    """The user's yes to the version on show. It lapses with the next version."""
    name, why = state(sheet, s)
    if name == "done":
        return
    if name != "review":
        raise ValueError(f"{s.label}现在不能认可：{why}")
    if not words.strip():
        raise ValueError("写下用户的原话")
    mine = sheet["steps"][s.id]
    mine.update(approved=mine["version"], words=words.strip())
