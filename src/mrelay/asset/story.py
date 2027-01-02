# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""The history as steps that can be done again: each is a function and its numbers. An operation and a function of a
script kept with the figure are run again; an edit made by hand is the difference that it made, put on top."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np

from ..core.ops import REGISTRY
from . import moments, record

FOLDER = "steps"  # the scripts of a figure, as they are now
KEPT = Path(moments.FOLDER) / FOLDER  # each text that was run, by its sign
SCRIPT = "asset.step"
HAND = "手改"
LARGE = 200_000  # signs; what is longer is data, not a number
ROOM = 6000  # signs of the history as text


class Misfit(ValueError):
    """A step that cannot be put on top of what is there now."""


def sign(raw):
    return hashlib.sha256(raw).hexdigest()[:12]


def portable(values, root):
    """(parameters that mean the same wherever the figure goes, the names of those that cannot be kept, {file inside
    the project that they name: its sign})"""
    out, lost, files = {}, [], {}
    for key, value in values.items():
        if isinstance(value, str) and value and root is not None:
            try:
                place = Path(value)
                if place.is_absolute() and place.resolve().is_relative_to(root.resolve()):
                    value = place.resolve().relative_to(root.resolve()).as_posix()
                if len(value) < 300 and (root / value).is_file():
                    files[value] = sign((root / value).read_bytes())
            except (OSError, ValueError):
                pass  # a text, not a place
        if record.clean(value, key, short=False) != value or len(str(value)) > LARGE:
            lost.append(key)
        else:
            out[key] = value
    return out, lost, files


def label(action):
    if action["do"] == "script":
        return f"脚本 {action['file']} 的 {action['function']}"
    if action["do"] == "op":
        return action["op"]
    return {"hand": HAND, "tag": "登记零件", "take": f"取第 {action.get('from')} 步的"}[action["do"]]


def usual(action):
    """The parameters that a function has anyway."""
    if action["do"] != "op":
        return {"amount": 1.0} if action["do"] == "hand" else {}
    try:
        return {p.name: p.default for p in REGISTRY.get(action["op"]).params}
    except KeyError:
        return {}


def _short(value):
    text = (
        f"{value:.4g}" if isinstance(value, float) else value if isinstance(value, str) else json.dumps(value)
    )
    return text if len(text) <= 40 else text[:39] + "…"


def brief(action, usual=None, where=True):
    """One step in a few words, and `where` it was done; `usual`: the parameters that the function has anyway, which are left out."""
    told = [
        f"{k}={_short(q)}"
        for k, q in action.get("params", {}).items()
        if k != "name" and q is not None and q != (usual or {}).get(k, "")
    ]
    parts = action.get("parts") or action.get("changed") or []
    at = (
        f" → {'、'.join(parts[:6])}{f'…共 {len(parts)} 件' if len(parts) > 6 else ''}"
        if parts and where
        else ""
    )
    bad = f"（{why}）" if (why := stuck(action)) else ""
    return " ".join([label(action), *told]) + at + bad


def stuck(action):
    """Why this step cannot be done again at all, "" if it can."""
    if action.get("lost"):
        return f"{'、'.join(action['lost'])} 没法存，不能重放"
    if action.get("mixed"):
        return f"{'、'.join(action['mixed'])} 又用命令又用手改过，分不开"
    return ""


def steps_of(rows, row):
    """What led from the moment before to this one. Older histories do not say: then it was all done by hand."""
    if "by" in row:
        return row["by"]
    was = moments.came(rows, row)
    before, now = was["parts"] if was else {}, row["parts"]
    parts = [p for p in {**before, **now} if before.get(p) != now.get(p)]
    return [by_hand(parts)] if parts else []


def by_hand(parts, mixed=()):
    return {"do": "hand", "parts": sorted(parts), "params": {"amount": 1.0}} | (
        {"mixed": sorted(mixed)} if mixed else {}
    )


def chosen(rows, where, given):
    """(the moment, the place of the step in it) for "4" or "4.2"; without a second number the names of the numbers
    that are given tell which one is meant."""
    number, _, place = str(where).strip().partition(".")
    if not number.isdigit() or (place and not place.isdigit()):
        raise ValueError(f"step 写成 4 或 4.2，给的是 {where}")
    row = moments.find(rows, int(number))
    did = steps_of(rows, row)
    if not did:
        raise ValueError(f"第 {number} 步没有改任何东西")
    if place:
        if not 1 <= int(place) <= len(did):
            raise ValueError(f"第 {number} 步里只有 {len(did)} 件事：{numbered(row, did)}")
        return row, int(place) - 1
    fits = [n for n, q in enumerate(did) if set(given) <= set(q.get("params", {}))]
    if len(did) == 1:
        return row, 0
    if len(fits) != 1:
        raise ValueError(f"第 {number} 步里有几件事，说清是哪件：{numbered(row, did)}")
    return row, fits[0]


def numbered(row, did):
    return "；".join(f"{row['number']}.{n} {brief(q)}" for n, q in enumerate(did, 1))


def with_numbers(action, given):
    """The same step with other numbers."""
    have = action.get("params", {})
    if strange := [k for k in given if k not in have]:
        raise ValueError(f"{label(action)} 没有 {'、'.join(strange)}；有 {'、'.join(have) or '（没有数）'}")
    for key, value in given.items():
        usual = have[key]
        number = isinstance(usual, int | float) and not isinstance(usual, bool)
        if number and (
            isinstance(value, bool) or not isinstance(value, int | float) or not np.isfinite(value)
        ):
            raise ValueError(f"{key} 要给一个数，给的是 {value}")
    return action | {"params": have | given}


def signature(text, function):
    """{name: value it has if none is given} of a function in a script; None where one must be given."""
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef) and node.name == function:
            a = node.args
            if a.vararg or a.kwarg or a.posonlyargs:
                raise ValueError(f"{function} 的每个数都要有名字，不用 *args、**kwargs")
            plain, late = a.args, [None] * (len(a.args) - len(a.defaults)) + a.defaults
            out = {}
            for arg, default in [
                *zip(plain, late, strict=True),
                *zip(a.kwonlyargs, a.kw_defaults, strict=True),
            ]:
                try:
                    out[arg.arg] = None if default is None else ast.literal_eval(default)
                except ValueError:
                    raise ValueError(f"{function} 的 {arg.arg} 默认值要直接写成数") from None
            return out
    raise ValueError(f"脚本里没有 {function} 这个函数")


def keep_text(home, file):
    """The script as it is now, kept under its sign, so that a step can be run again as it was."""
    if Path(file).name != file or not file.endswith(".py"):
        raise ValueError(f"file 写 {FOLDER} 里的文件名，像 hair.py")
    path = home / FOLDER / file
    if not path.is_file():
        raise ValueError(f"没有 {path.name}，先把脚本放进 {FOLDER} 文件夹")
    raw = path.read_bytes()
    kept = home / KEPT / f"{sign(raw)}.py"
    if not kept.is_file():
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_bytes(raw)
    return sign(raw), raw.decode("utf-8")


def text_of(home, action):
    path = home / KEPT / f"{action['text']}.py"
    raw = path.read_bytes() if path.is_file() else b""
    if sign(raw) != action["text"]:
        raise Misfit(f"{action['file']} 当时的内容不见了或被改过")
    return raw.decode("utf-8")


def call(home, actions, last):
    """What is to be run through the gate for scripts (run_python, or a Blender of one's own) when steps are scripts:
    the texts themselves, so that whoever says yes sees them, and then `last`, which may use `have`."""
    out, names = ["have = {}"], {}
    for action in actions:
        if action["do"] != "script" or action["text"] in names.values():
            continue
        text = text_of(home, action)
        for node in ast.parse(text).body:
            if isinstance(node, ast.FunctionDef | ast.ClassDef):
                if node.name in names:
                    raise Misfit(f"两个脚本里都有 {node.name}，改掉一个的名字再用 now=true 重放")
                names[node.name] = action["text"]
        out += [text.rstrip(), f'have["{action["text"]}"] = dict(globals())']
    return "\n\n".join([*out, last]) + "\n"


def ordered(corners, starts):
    """(the faces as they hang together, whatever their order in the file, [the order of the corners, of the faces]):
    a script that makes the same thing twice may get its faces in another order."""
    corners, starts = np.asarray(corners), np.asarray(starts)
    sizes = np.diff(np.append(starts, len(corners)))
    first = np.arange(len(starts))
    whole, loops, faces = [], [], []
    for size in np.unique(sizes):
        own = first[sizes == size]
        at = starts[own][:, None] + np.arange(size)
        turn = np.argmin(corners[at], axis=1)[:, None]  # each face begins at its first point
        at = starts[own][:, None] + (turn + np.arange(size)) % size
        row = corners[at]
        order = np.lexsort(row.T[::-1])
        whole.append(f"{size}".encode() + row[order].astype(np.int32).tobytes())
        loops.append(at[order].ravel())
        faces.append(own[order])
    if not loops:
        return b"", [np.zeros(0, int), np.zeros(0, int)]
    return b"".join(whole), [np.concatenate(loops), np.concatenate(faces)]


def _same(a, b):
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)


def merged(base, new, mine, amount, name=""):
    """Puts what changed from `base` to `new` on top of `mine`, which came from `base` too: (whether the thing itself
    is to be the "new" one or stays "mine", its numbers). Each is {"build": how the points hang together, "faces":
    how many, "points": {name: numbers}, "rest": all that is not numbers}. That comes whole, whatever the amount."""
    if base["build"] != new["build"] or base["points"].keys() - new["points"].keys():
        if (
            mine["build"] == base["build"]
            and _same(mine["points"], base["points"])
            and mine["rest"] == base["rest"]
        ):
            if amount == 1:
                return "new", new["points"]
            raise Misfit(f"{name} 这次手改换了布线（{base['faces']} 面 → {new['faces']} 面），不能只用一部分")
        raise Misfit(
            f"{name} 这次手改换了布线（{base['faces']} 面 → {new['faces']} 面），而它前面已经不一样了，对不上点"
        )
    if mine["build"] != base["build"]:
        raise Misfit(f"{name} 的布线和当时不一样（{base['faces']} 面 → {mine['faces']} 面），挪动套不上")
    if gone := base["points"].keys() - mine["points"].keys():
        raise Misfit(f"{name} 没有了 {'、'.join(sorted(gone))}")
    source = "mine"
    if new["rest"] != base["rest"] and mine["rest"] != new["rest"]:
        if mine["rest"] != base["rest"]:
            raise Misfit(f"{name} 的修改器、材质这类设置两边都改了，不知道听谁的")
        source = "new"
    points = dict(mine["points"])
    for key, then in new["points"].items():
        if key not in base["points"]:  # a shape that was added
            points[key] = then
            continue
        was, now = base["points"][key], mine["points"][key]
        if was.shape != now.shape or was.shape != then.shape:
            raise Misfit(f"{name} 的 {key} 点数对不上")
        out = np.where(was == then, now, now + amount * (then.astype(float) - was))
        points[key] = np.where((was == now) & (amount == 1), then, out)
    return source, points


def _spans(rows, name):
    """1–6、11: the moments of a line."""
    out = []
    for n in (r["number"] for r in rows if moments.line_of(r) == name):
        if out and out[-1][1] == n - 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return "、".join(f"{a}–{b}" if a != b else f"{a}" for a, b in out)


def _lines(rows, at):
    out = []
    for name, q in moments.lines(rows).items():
        started = f"从 {q['from']} 分出，" if q["from"] and name != moments.MAIN else ""
        out.append(f"{name}（{started}{_spans(rows, name)}{'，现在在这' if name == at['line'] else ''}）")
    if at["line"] not in moments.lines(rows):
        out.append(f"{at['line']}（从 {at['number']} 分出，还没有新的步，现在在这）")
    return "线：" + "；".join(out)


def told(rows, looks, number, at, usual, room=ROOM):
    """The way to one moment as text for who is to go on with it, never longer than `room`. `usual`: a function that
    gives the parameters an operation has anyway."""
    said = moments.spoken(rows, looks)
    head = [_lines(rows, at)]
    full, short = [], []
    before = set()
    for row in moments.path(rows, number):
        did = steps_of(rows, row)
        line = f"{row['number']}"
        if len(did) == 1:
            line += f" {brief(did[0], usual(did[0]))}"
        elif did:
            line += "".join(f"\n  {row['number']}.{n} {brief(q, usual(q))}" for n, q in enumerate(did, 1))
        line += f"　“{row['note'][:60]}”" if row.get("note") else ""
        bad = moments.failed(row) if row.get("checks") else None
        if bad is not None:
            new = [q for q in bad if q.split(" ")[0] not in before]
            line += (
                f"\n  没过 {len(bad)} 项" + (f"，新的：{'；'.join(new[:4])}" if new else "")
                if bad
                else "\n  检查都过了"
            )
            before = {q.split(" ")[0] for q in bad}
        if words := said.get(row["number"]):
            line += f"\n  人说{'好' if words['good'] else '不好'}：{words['words'][:200]}"
        full.append(line if len(line) <= room // 2 else line[: room // 2] + "…")
        short.append(f"{row['number']} {'；'.join(label(q) for q in did)}"[:60])
    used = len(head[0]) + 1
    kept = []
    for line in reversed(full):
        if used + len(line) + 1 > room - 200:
            break
        kept.insert(0, line)
        used += len(line) + 1
    left = short[: len(full) - len(kept)]
    if left:
        text = "更早的：" + "｜".join(left)
        spare = max(room - used - 1, 0)
        head.append(text if len(text) <= spare else text[: max(spare - 1, 0)] + "…")
    return "\n".join([*head, *kept])
