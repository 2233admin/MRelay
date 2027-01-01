# SPDX-License-Identifier: GPL-3.0-only
"""One run of the ablation, from the empty folder to the row in the ledger.

    python run.py CASE GROUP AGENT [REPEAT] --blender "COMMAND THAT STARTS BLENDER'S PYTHON" [--launch]

Without --launch everything is made and checked and the command is shown, but no agent is started. The answers and
the ledger lie in the vault, away from the folders the agents work in. Every start ends as a row, failed ones too."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cases
import log
import look
import numpy as np
import shape

HERE = Path(__file__).resolve().parent
SOURCE = shape.REPO / "src" / "mrelay"
TOLD = json.loads((HERE / "groups.json").read_text("utf-8"))
LEFT_OUT = ("infheart", "bin", "__pycache__", "*.blend1")  # heavy, and nothing here calls it
LIMITS = json.loads((HERE / "limits.json").read_text("utf-8"))
HEADS = [p.stem for p in cases.FIGURES.glob("*.blend")]


LOOK = 5  # seconds between two looks for a new version


class Refused(Exception):
    """Something the agent must not see lies in its folder, or the run makes no sense."""


# ---------------------------------------------------------------- the folder of a run


def python_of(blender):
    """(interpreter, its packages) behind the command: an agent's sandbox may not start the one of a venv."""
    exe = Path(blender[-1])
    config = exe.parent.parent / "pyvenv.cfg"
    if not config.is_file():
        return exe, ""
    home = re.search(r"^home\s*=\s*(.+)$", config.read_text("utf-8"), re.M)[1].strip()
    site = next(iter([*config.parent.glob("Lib/site-packages"), *config.parent.glob("lib/python*/site-packages")]))
    return Path(home) / exe.name, str(site)


def missing(group):
    return [p for p in TOLD["parts"] if p not in TOLD["groups"][group]]


def operations(group):
    return [o for p in TOLD["groups"][group] for o in TOLD["parts"][p].get("operations", ())]


def prompt(kind, group, crown):
    """The same for every group but for the lines of its parts, which come after <!-- given -->."""
    pieces = re.split(r"<!-- (\w+) -->\n", (HERE / "PROMPT.md").read_text("utf-8"))
    block = dict(zip(pieces[1::2], pieces[2::2], strict=True))
    lines = [f"- {line}" for p in TOLD["groups"][group] for line in TOLD["parts"][p]["prompt"]]
    told = "\n".join(lines).replace("HEIGHT", f"{crown:.5f}")
    return block[kind] + block["both"] + (told + "\n" if told else "") + block["given"]


def skill(group):
    """What the skill says of walking through a figure, without the sentences about what this run does not have."""
    text = (SOURCE / "agent/skills/bundled/character-modeling/SKILL.md").read_text("utf-8")
    text = text[text.index("## 整个人先走一遍") : text.index("## 0 ")]
    have = set(operations(group))
    for part in missing(group):
        for what, becomes in TOLD["parts"][part].get("skill", ()):
            if what not in text and len(missing(group)) == 1:
                raise Refused(f"the skill no longer says what groups.json takes out for {part}: {what[:40]}")
            text = text.replace(what, becomes)

    def stays(sentence):
        return all(n in have for n in re.findall(r"\b(?:asset|vision|character|groom|tailor|model)\.\w+", sentence))

    out = []
    for line in text.splitlines():
        kept = "".join(s for s in re.findall(r"[^。]*。|[^。]+$", line) if stays(s))
        if kept.strip() or not line.strip():
            out.append(kept)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"


def tool(place, group, python):
    """The add-on as this group gets it: compiled, so that what was switched off cannot be read in the source."""
    parts = TOLD["groups"][group]
    shutil.copytree(SOURCE, place / "mrelay", ignore=shutil.ignore_patterns(*LEFT_OUT))
    (place / "mrelay" / "infheart").mkdir()
    (place / "mrelay" / "infheart" / "__init__.py").write_text("def register(): ...\n\n\ndef unregister(): ...\n")
    assets = place / "mrelay" / "character" / "assets"
    for name in ("figures", "heads"):
        shutil.rmtree(assets / name)
        (assets / name).mkdir()
    for part in parts:
        for file in TOLD["parts"][part].get("assets", ()):
            shutil.copy2(SOURCE / "character" / "assets" / file, assets / file)
    for folder in (place / "mrelay" / "agent" / "skills" / "bundled").iterdir():
        shutil.rmtree(folder) if folder.is_dir() else folder.unlink()
    subprocess.run([str(python), "-m", "compileall", "-b", "-q", "mrelay"], cwd=place, check=True, capture_output=True)
    for file in [f for kind in ("*.py", "*.md") for f in (place / "mrelay").rglob(kind)]:
        file.unlink()
    without = [q for p in missing(group) if (q := TOLD["parts"][p].get("without"))]
    told = {"operations": operations(group), "without": without}
    (place / "given.json").write_text(json.dumps(told), "utf-8")


def prepare(case, group, run, vault, blender, size=1.0):
    """Fills the empty folder `run`; what the scorer needs goes into the vault."""
    marks, fault, seed = cases.split(case)
    if inside := [str(p) for p in (run, *run.parents) if (p / ".git").exists()]:
        raise Refused(f"the run lies in a checkout, {inside[0]}: the answers are in its history")
    if vault.is_relative_to(run) or run.is_relative_to(vault):
        raise Refused("the vault with the answers and the folder of the run must lie apart")
    points, faces, marks = cases.answer(case, vault / "answers", blender)
    ready = vault / "drawn" / case[0]  # the same for every group
    if not (ready / "pack" / "manifest.json").is_file():
        cases.pack(points, faces, marks, *cases.draw(points, faces, marks, ready / "drawings"), ready / "pack")
    run.mkdir(parents=True)
    shutil.copytree(ready / "drawings", run / "drawings")
    python, site = python_of(blender)
    text = (HERE / "given" / "py.sh").read_text("utf-8").replace("@PYTHON@", str(python)).replace("@SITE@", site)
    (run / "py.sh").write_text(text, "utf-8", newline="\n")
    if fault:
        bad, wrong, _ = cases.faulty(points, faces, marks, fault, seed, size)
        start = vault / "starts" / f"{run.name}.npz"
        start.parent.mkdir(parents=True, exist_ok=True)
        cases.saved(start, bad, wrong)
        cases.blend(blender, "write", start, run / "start.blend")
    given = TOLD["groups"][group]
    if "walk" in given:
        (run / "tool").mkdir()
        tool(run / "tool", group, python)
        shutil.copy2(HERE / "given" / "op.py", run / "op.py")
        shutil.copytree(ready / "pack", run / "pack")
    if "skill" in given:
        (run / "SKILL.md").write_text(skill(group), "utf-8")
    (run / "PROMPT.md").write_text(prompt("repair" if fault else "whole", group, points[:, 2].max()), "utf-8")


def leaks(run, group, vault):
    """What in the folder the agent must not have."""
    out, given = [], TOLD["groups"][group]
    allowed = {Path(f).name for p in given for f in TOLD["parts"][p].get("assets", ())}
    known = {hashlib.sha256(f.read_bytes()).digest(): f.name for f in cases.FIGURES.glob("*.blend")}
    sizes = {f.stat().st_size for f in cases.FIGURES.glob("*.blend")}
    exams = {h["of"] for h in cases.TOLD["heads"].values()}
    hidden = [str(shape.REPO), str(vault), *(f"{n}.blend" for n in exams), *(f"{n}.face" for n in exams)]
    hidden += [w for p in missing(group) for w in TOLD["parts"][p].get("words", ())]
    for file in (f for f in run.rglob("*") if f.is_file()):
        name = file.relative_to(run).as_posix()
        if file.stat().st_size in sizes:
            of = known.get(hashlib.sha256(file.read_bytes()).digest())
            if of and of not in allowed:
                out.append(f"{name} is the finished head {of}")
        if file.suffix in {".blend", ".npz"} and file.stem in HEADS and file.name not in allowed:
            out.append(f"{name} has the name of a finished head")
        if file.suffix in {".py", ".md"} and (name.startswith("tool/") or file.name == "SKILL.md" and "skill" not in given):
            out.append(f"{name} should not be there")
        if "tool" not in file.relative_to(run).parts and file.suffix in {".md", ".json", ".sh", ".py"}:
            text = log.plain(file.read_text("utf-8"))
            out += [f"{name} says {w}" for w in hidden if log.plain(w) in text and not (w == "op.py" and name == "op.py")]
    if (run / "tool").exists() != ("walk" in given) or (run / "pack").exists() != ("walk" in given):
        out.append("the tool is there without being given, or the other way round")
    return out


# ---------------------------------------------------------------- the agent


def copies(run, kept, seen, began):
    """Copies every .blend that is new or has changed: what the agent had in hand on the way, whether its group has a
    history or not. `seen` {file: its time when it was copied}."""
    for file in run.rglob("*.blend"):
        name = file.relative_to(run)
        if name.parts[0] in {"tool", "tmp", "pack"} or name.as_posix() == "start.blend":
            continue
        try:
            at = file.stat().st_mtime
            if seen.get(name) == at or time.time() - at < 1:  # perhaps still being written
                continue
            kept.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, kept / f"{len(seen['order']):04d}.blend")
        except OSError:
            continue  # next time
        seen[name] = at
        seen["order"].append({"file": name.as_posix(), "seconds": round(at - began)})


def launch(command, run, env, limit, kept):
    """(exit code or None if the time was up, seconds, [what was kept on the way])."""
    began, seen = time.time(), {"order": []}
    with open(run / "run.jsonl", "wb") as out, open(run / "run.err", "wb") as err:
        exe = shutil.which(command[0]) or command[0]
        going = subprocess.Popen([exe, *command[1:]], cwd=run, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err)
        code, late = None, False
        while code is None and not late:
            try:
                code = going.wait(LOOK)
            except subprocess.TimeoutExpired:
                late = time.time() - began > limit
            copies(run, kept, seen, began)
        if late:
            if os.name == "nt":  # the shells it has started go with it
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(going.pid)], capture_output=True)
            going.kill()
            going.wait()
    seconds = round(time.time() - began)
    time.sleep(1.1)
    copies(run, kept, seen, began)
    return code, seconds, seen["order"]


# ---------------------------------------------------------------- the score


def judge(answer, sub, start=None, amount=None, others=(), many=shape.MANY, brief=False):
    """Everything that is measured of a handed in head; `brief` leaves out the verdicts and what only they need. `answer` (points, faces, marks), `sub` what blend.py read."""
    points, faces, marks = answer
    long, tris = shape.diagonal(points), shape.flat(faces)[0]
    corners = points[tris]
    made_points, made_faces = sub["points"], sub["faces"]
    made = made_points[shape.flat(made_faces)[0]]
    cage = sub.get("cage_points", made_points), sub.get("cage_faces", made_faces)
    out = {"shape": shape.compared(made, corners, marks, many=many), "wires": shape.wiring(*cage, long)}
    out["copied"] = round(shape.copied(cage[0], points, long), 3)
    if others:
        out["identity"] = shape.itself(made, corners, others)
    if start is not None:
        before, whole = shape.wiring(*start, long), shape.wiring(points, faces, long)
        out["wires_start"], out["wires_answer"] = before, whole
        wired = None
        if np.array_equal(start[0], points):  # only wires were broken
            lost = shape.loops(faces) & ~shape.loops(start[1])
            was, now = (shape.closed_at(*q, points, faces, lost) for q in (start, cage))
            wired = (now - was) / max(1 - was, 1e-9)
        first = start[0][shape.flat(start[1])[0]]
        out["ring"] = wired is not None
        out["repair"] = shape.mended(made, first, corners, amount[tris].max(1), long, many=many, wired=wired)
        at_first = shape.compared(first, corners, marks, many=many)["head"]["0.5%"]["f"]
        out["gain"] = shape.gained(at_first, out["shape"]["head"]["0.5%"]["f"])
        pulled = amount > 0.2
        out["copied"] = None if wired is not None else round(shape.copied(cage[0], points[pulled], long), 3)
    for key in ("jawOpen", "eyeBlink"):
        if f"{key}_rest" in sub:
            out[key] = shape.movement(sub[f"{key}_rest"], sub[f"{key}_moved"], made_faces)
    if not brief:
        out["rings"] = shape.rings(*cage, marks, long)
        out["look"] = look.seen((made_points, made_faces), (points, faces), marks)
        out["verdict"] = verdict(out)
    return out


def verdict(got):
    """{shape, wiring, look: [what fails], passed}. Three answers side by side and never an average of them: a head of
    the right shape that nobody can animate is a failed head."""
    near, wires = got["shape"], got["wires"]
    told = {
        "shape": {
            "f_0.5%": near["head"]["0.5%"]["f"],
            "silhouette": near["silhouette"],
            "worst_place_2%": min(near[q]["2%"]["f"] for q in ("eyes", "nose", "mouth", "jaw", "ears")),
        },
        "wiring": wires | {f"rings_{q}": n for q, n in got["rings"].items()},
        "look": got["look"],
    }

    def failed(kind, values):
        out = []
        for name, (way, limit, _) in LIMITS[kind].items():
            if name in values and (values[name] < limit if way == "least" else values[name] > limit):
                out.append(f"{name} {values[name]:.3g}, {way} {limit}")
        return out

    out = {kind: failed(kind, values) for kind, values in told.items()}
    for key in ("jawOpen", "eyeBlink"):
        if got.get(key):
            out["wiring"] += [f"{key} {q}" for q in failed("movement", got[key])]
    if "repair" in got:
        whole, mend = got["wires_answer"], got["repair"]
        net, fixed = mend["net"], mend["fixed"]
        # a broken ring has the right shape already: of the shape is only asked that the rest was left alone
        spared = min(max(1 - mend["moved"] / shape.SPOILT, 0), 1) - 2 * mend["harm"]
        out["shape"] += failed("repair", {"spared": spared} if got["ring"] else {"net": net, "fixed": fixed})
        more = {"irregular_more": wires["irregular"] - whole["irregular"], "quads_less": whole["quads"] - wires["quads"]}
        out["wiring"] += failed("repair", more | ({"fixed": fixed} if got["ring"] else {}))
    return out | {"passed": not any(out.values())}


def handed_in(path):
    """What blend.py read: faces as lists."""
    with np.load(path) as q:
        out = {k: q[k] for k in q.files}
    for lead in ("", "cage_"):
        sizes = out.pop(f"{lead}sizes")
        out[f"{lead}faces"] = [f.tolist() for f in np.split(out.pop(f"{lead}corners"), np.cumsum(sizes)[:-1])]
        out[f"{lead}points"] = out[f"{lead}points"].astype(float)
    return out


def score(case, run, vault, blender, size=1.0):
    if not (run / "head.blend").is_file():
        raise FileNotFoundError("no head.blend was handed in")
    made = vault / "made" / f"{run.name}.npz"
    made.parent.mkdir(parents=True, exist_ok=True)
    cases.blend(blender, "read", run / "head.blend", made)
    answer, (marks, fault, seed) = cases.answer(case, vault / "answers", blender), cases.split(case)
    others = []
    for name in cases.TOLD["heads"]:
        if name != case[0]:
            points, faces, _ = cases.answer(name, vault / "answers", blender)
            others.append(points[shape.flat(faces)[0]])
    start = amount = None
    if fault:
        *start, amount = cases.faulty(*answer, fault, seed, size)
    return judge(answer, handed_in(made), start, amount, others), (answer, start, amount)


def headline(got):
    """The one number versions are ranked by: net of a repair, F at 0.5% of a whole head."""
    return got["repair"]["net"] if "repair" in got else got["shape"]["head"]["0.5%"]["f"]


def versions(kept, order, made, asked, blender, many=10000):
    """Every kept version by its one number, the best of them, and how far the handed in head stays behind it."""
    files = sorted(kept.glob("*.blend"))
    if not files:
        return None
    cases.blend(blender, "all", kept, *files)
    answer, start, amount = asked
    last = headline(judge(answer, handed_in(made), start, amount, many=many, brief=True))
    rows, known = [], {}
    for n, told in enumerate(order):
        if not (kept / f"{n}.npz").is_file():
            rows.append(told | {"score": None})
            continue
        sub = handed_in(kept / f"{n}.npz")
        mark = hashlib.sha256(sub["points"].round(6).tobytes() + repr(sub["faces"]).encode()).digest()
        if mark not in known:  # the same head saved again under another name
            known[mark] = round(headline(judge(answer, sub, start, amount, many=many, brief=True)), 4)
        rows.append(told | {"score": known[mark]})
    best = max([last, *known.values()])
    return {"all": rows, "different": len(known), "best": round(best, 4), "gap": round(best - last, 4)}


# ---------------------------------------------------------------- all of it


def one(case, group, agent, repeat, blender, root, vault, go=False, limit=5400, size=1.0, how="perfect", held=False):
    """Makes, starts and scores one run; returns its row, which is in the ledger by then."""
    run = root / f"run-{secrets.token_hex(4)}"  # the name tells the agent nothing
    row = {"run": run.name, "at": round(time.time()), "case": case, "kind": "repair" if "." in case else "whole"}
    row |= {"size": size, "group": group, "agent": agent, "repeat": repeat, "status": "failed"}
    told = TOLD["agents"][agent]
    row["tool"] = subprocess.run(  # the version a change is kept or taken back by; -dirty: not committed
        ["git", "-C", str(HERE), "describe", "--always", "--dirty", "--exclude=*"], capture_output=True, text=True
    ).stdout.strip()
    row["held"] = cases.is_held(case)
    try:
        if row["held"] and not held:
            raise Refused(f"{case} is kept back to confirm a change, not to find one: ask for it with --held")
        prepare(case, group, run, vault, blender, size)
        if bad := leaks(run, group, vault):
            raise Refused("; ".join(bad[:8]))
        text = (run / "PROMPT.md").read_text("utf-8")
        row["prompt"] = hashlib.sha256(text.encode()).hexdigest()[:12]
        words = {"run": str(run), "here": str(HERE), "python": sys.executable, "how": how}
        words |= {"ask": "Read PROMPT.md in this folder and do what it says.", "answer": ""}
        if told.get("knows_the_answer"):
            words["answer"] = json.dumps({"case": case, "vault": str(vault), "size": size})
        command = [re.sub(r"\{(\w+)\}", lambda m: words[m[1]], q) for q in told["command"]]
        row["command"] = command if not told.get("knows_the_answer") else ["standin", how]
        if not go:
            row["status"] = "dry"
            return row
        env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "MRELAY_WITHOUT"}} | told.get("env", {})
        if told.get("knows_the_answer"):
            env["MRELAY_BLENDER"] = json.dumps(blender)  # not in its arguments: who counts Blenders reads those
        else:
            env.pop("MRELAY_BLENDER", None)
        kept = vault / "kept" / run.name
        if row["held"] and not told.get("knows_the_answer"):
            row["held_before"] = held_before(vault)  # the more often it was used, the less it confirms
        code, row["seconds"], order = launch(command, run, env, limit, kept)
        row |= {"exit": code, **log.read(run / "run.jsonl"), "operations": log.operations(run / "tool" / "log.jsonl")}
        seen = log.strayed(run / "run.jsonl", run, [str(shape.REPO), str(vault)], HEADS)
        row |= {"strayed": seen["outside"][:20]}
        row["score"], asked = score(case, run, vault, blender, size)
        row["versions"] = versions(kept, order, vault / "made" / f"{run.name}.npz", asked, blender)
        row["status"] = "timeout" if code is None else "ok" if code == 0 else "failed"
        copied = (row["score"]["copied"] or 0) > 0.5 and not told.get("knows_the_answer")
        if seen["answers"] or copied:
            row |= {"status": "leak", "why": seen["answers"][:8] or "the points of the answer are in the cage"}
    except Refused as error:
        row |= {"status": "refused", "why": str(error)}
    except Exception as error:
        row |= {"status": "timeout" if row.get("exit", 0) is None else "failed", "why": f"{type(error).__name__}: {error}"[:600]}
        if (run / "run.err").is_file():
            row["said"] = (run / "run.err").read_text("utf-8", errors="replace").strip()[-300:]
    finally:
        vault.mkdir(parents=True, exist_ok=True)
        with open(vault / "ledger.jsonl", "a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False, default=float) + "\n")
    return row


def held_before(vault):
    """How often a case that is kept back has been shown to a model already."""
    path = vault / "ledger.jsonl"
    return sum("held_before" in row for row in log.rows(path))


def brief(row):
    """A row in one look."""
    keys = ("run", "case", "group", "agent", "repeat", "status", "why", "said", "held", "tool", "seconds", "tokens", "calls", "strayed")
    out = {k: row[k] for k in keys if row.get(k) not in (None, [], "")}
    if got := row.get("score"):
        out |= got["verdict"]
        out |= {"f_0.5%": round(got["shape"]["head"]["0.5%"]["f"], 3), "on_loops": round(got["wires"]["on_loops"], 3)}
        out |= {k: round(v, 3) for k, v in got.get("repair", {}).items()}
        out |= {"gain": got.get("gain"), "identity": round(got["identity"]["margin"], 3)}
    if got := row.get("versions"):
        out |= {"versions": got["different"], "best": got["best"], "gap": got["gap"]}
    return out


if __name__ == "__main__":
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("case", help="a, b, c: a whole head; a.brow.1: one fault to mend, with its seed")
    ask.add_argument("group", choices=TOLD["groups"])
    ask.add_argument("agent", choices=TOLD["agents"])
    ask.add_argument("repeat", nargs="?", type=int, default=1)
    ask.add_argument("--blender", default=os.environ.get("MRELAY_BLENDER", sys.executable), help="also MRELAY_BLENDER")
    ask.add_argument("--root", type=Path, default=Path(tempfile.gettempdir()) / "head-runs")
    ask.add_argument("--vault", type=Path, default=Path(tempfile.gettempdir()) / "head-vault")
    ask.add_argument("--size", type=float, default=1.0, help="how large the fault is, 1 as in cases.json")
    ask.add_argument("--minutes", type=float, default=90)
    ask.add_argument("--how", default="perfect", help="what the stand-in does")
    ask.add_argument("--held", action="store_true", help="use a case that is kept back; it is counted")
    ask.add_argument("--launch", action="store_true", help="really start the agent")
    a = ask.parse_args()
    row = one(
        a.case, a.group, a.agent, a.repeat, shlex.split(a.blender), a.root.resolve(), a.vault.resolve(),
        a.launch, a.minutes * 60, a.size, a.how, a.held,
    )  # fmt: skip
    print(json.dumps(brief(row), ensure_ascii=False, indent=1, default=float))
    print(a.root.resolve() / row["run"])
    if row["status"] == "dry":
        print(shlex.join(row["command"]))
    sys.exit(row["status"] not in {"ok", "dry"})
