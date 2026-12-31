# SPDX-License-Identifier: GPL-3.0-only
"""The book of an experiment: a goal, how its parts are measured, every round, and the rules that came out
of it.

Two judges look at a round. The ruler judges every one, at once and always the same way. The person
judges the few the ruler calls better, and is right by definition. Where they disagree the ruler is
wrong, and the next thing to work on is the ruler, not the model. How often they agree is therefore kept
as a number of its own.

Every measure says what is worth nothing (`floor`: what luck or something unrelated gets) and what is
worth everything (`good`: what finished work of a person gets), so that a share of 46 % where luck gives
30 % is not read as half done.

Whoever works on one thing for long goes round in circles, so a part that is stuck is given to several
fresh starts from the same round, and the best of them is carried on. And what was only ever measured on
the subject it was tuned on may fit that subject alone, so a goal can name others that are `held` back:
they are measured, never worked on."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

KINDS = {
    "激活": "模型本来会，要求没说对",
    "示范": "模型不会，人做起来不难：要给步骤和例子",
    "都难": "人做也难：拆小，或者做成工具",
}
SAID = ("可以", "不行")
STUCK = 3  # so many rounds in a row that did not get better: another way, not another round
TRUST = 0.8  # below this the ruler is not to be believed alone
FRESH = 4  # new starts from the same round when one line of work is stuck
FEW = 3  # rounds both have judged before that share means anything


def _file(root: str | Path, goal: str) -> Path:
    if not goal or goal != Path(goal).name or goal.startswith("."):
        raise ValueError(f"目标的名字不能当文件名：{goal!r}")
    return Path(root) / ".mrelay" / "loop" / f"{goal}.json"


def names(root: str | Path) -> list[str]:
    return sorted(p.stem for p in (Path(root) / ".mrelay" / "loop").glob("*.json"))


def load(root: str | Path, goal: str) -> dict[str, Any]:
    path = _file(root, goal)
    if not path.is_file():
        raise ValueError(f"没有目标 {goal}；现有：{'、'.join(names(root)) or '无，先用 loop.goal'}")
    return json.loads(path.read_text(encoding="utf-8"))


def save(root: str | Path, book: dict[str, Any]) -> None:
    path = _file(root, book["goal"])
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_suffix(".tmp")
    new.write_text(json.dumps(book, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(new, path)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def goal(root: str | Path, told: dict[str, Any]) -> dict[str, Any]:
    """Set up a goal, or change how it is measured; the rounds and rules it has stay."""
    for key in ("goal", "purpose", "subject", "systems"):
        if not told.get(key):
            raise ValueError(f"目标缺 {key}")
    for name, system in told["systems"].items():
        if not system.get("measures"):
            raise ValueError(f"{name} 没有量法：说不出怎么量，就还不知道什么算成功")
        for what, m in system["measures"].items():
            missing = [k for k in ("floor", "good", "noise") if not isinstance(m.get(k), int | float)]
            if missing:
                raise ValueError(
                    f"{name}.{what} 缺 {'、'.join(missing)}（瞎碰能得多少、做得好得多少、重复量会差多少）"
                )
            if m["floor"] == m["good"]:
                raise ValueError(f"{name}.{what} 的 floor 和 good 一样，量不出好坏")
            if m["noise"] <= 0:
                raise ValueError(f"{name}.{what} 的 noise 要大于 0：同一个东西量两次差多少")
    path = _file(root, told["goal"])
    old = load(root, told["goal"]) if path.is_file() else {"rounds": [], "rules": []}
    book = {k: told[k] for k in ("goal", "purpose", "subject", "systems")}
    held = told.get("held") or []
    if not isinstance(held, list) or told["subject"] in held:
        raise ValueError("held 写一串没拿来调过的对象，不能有 subject 自己")
    book |= {"held": held, "rounds": old["rounds"], "rules": old["rules"]}
    save(root, book)
    return book


def share(measure: dict[str, Any], value: float) -> float:
    """0: no better than luck. 1: as good as finished work."""
    return min(max((value - measure["floor"]) / (measure["good"] - measure["floor"]), 0.0), 1.0)


def score(book: dict[str, Any], system: str, values: dict[str, float]) -> float | None:
    """How far a part of the work has come. The weakest measure counts: a strong one must not hide it."""
    got = [share(m, values[k]) for k, m in book["systems"][system]["measures"].items() if k in values]
    return round(min(got), 3) if got else None


def _worked(book, system):
    """The rounds of a part on the subject that is worked on, without the checks on others."""
    return [r for r in book["rounds"] if r["system"] == system and not r.get("on")]


def _best(book, system, arm=None):
    """The round to beat: the last one the person took; without one, the furthest by the ruler that nobody
    refused."""
    mine = [r for r in _worked(book, system) if r.get("said") != "不行" and arm in (None, r.get("arm"))]
    taken = [r for r in mine if r.get("said") == "可以"]
    if taken:
        return taken[-1]
    return max((r for r in mine if r["ruler"] != "worse"), key=lambda r: r["score"], default=None)


def compared(book, system, values, before) -> tuple[str, dict[str, float]]:
    """better, worse or same as `before`, measure by measure; one that got worse is enough for worse."""
    moved, up, down = {}, False, False
    for name, m in book["systems"][system]["measures"].items():
        if name not in values or name not in before:
            continue
        d = (values[name] - before[name]) * (1 if m["good"] > m["floor"] else -1)
        moved[name] = round(d, 4)
        up |= d > m["noise"]
        down |= d < -m["noise"]
    return ("worse" if down else "better" if up else "same"), moved


def broken(book, values) -> list[str]:
    """Accepted rules a round does not keep."""
    out = []
    for rule in book["rules"]:
        c = rule.get("check")
        if rule["state"] != "可以" or not c or c["measure"] not in values:
            continue
        v = values[c["measure"]]
        if v < c.get("at_least", -float("inf")) or v > c.get("at_most", float("inf")):
            out.append(rule["text"])
    return out


def add_round(root: str | Path, name: str, told: dict[str, Any]) -> dict[str, Any]:
    book = load(root, name)
    system = told.get("system")
    if system not in book["systems"]:
        raise ValueError(f"没有子系统 {system}；有：{'、'.join(book['systems'])}")
    if told.get("kind") not in KINDS:
        raise ValueError(f"kind 要说难在哪：{'、'.join(KINDS)}")
    for key in ("changed", "why"):
        if not str(told.get(key) or "").strip():
            raise ValueError(f"缺 {key}：一轮只改一件事，写清改了什么、为什么会更好")
    measures = book["systems"][system]["measures"]
    values = told.get("values") or {}
    if set(values) != set(measures):
        raise ValueError(f"values 要量全：{'、'.join(measures)}；收到：{'、'.join(values) or '无'}")
    values = {k: float(v) for k, v in values.items()}
    on = told.get("on") or ""
    if on and on not in book.get("held", []):
        raise ValueError(f"on 只能写目标里 held 的对象：{'、'.join(book.get('held', [])) or '还没有'}")
    if on:
        checks = [r for r in book["rounds"] if r["system"] == system and r.get("on") == on]
        before = checks[-1] if checks else None
    else:
        before = _best(book, system)
    verdict, moved = compared(book, system, values, before["values"]) if before else ("first", {})
    broke = broken(book, values)
    one = {
        "n": len(book["rounds"]) + 1,
        "at": _now(),
        "system": system,
        "kind": told["kind"],
        "changed": told["changed"],
        "why": told["why"],
        "arm": told.get("arm") or "",
        "on": on,
        "picture": told.get("picture") or "",
        "values": values,
        "score": score(book, system, values),
        "against": before["n"] if before else None,
        "moved": moved,
        "ruler": "worse" if broke else verdict,
        "broke": broke,
    }
    book["rounds"].append(one)
    save(root, book)
    return one


def judge(root: str | Path, name: str, n: int, said: str, words: str = "") -> dict[str, Any]:
    """What the person says about a round. Only a person may call this."""
    if said not in SAID:
        raise ValueError(f"只能说 {'、'.join(SAID)}")
    book = load(root, name)
    one = next((r for r in book["rounds"] if r["n"] == n), None)
    if one is None:
        raise ValueError(f"没有第 {n} 轮")
    if said == "不行" and not words.strip():
        raise ValueError("不行要写一句哪里不行，不然下一轮不知道改什么")
    one |= {"said": said, "words": words.strip(), "said_at": _now()}
    save(root, book)
    return one


def add_rule(root: str | Path, name: str, told: dict[str, Any]) -> dict[str, Any]:
    """Propose something to keep to from now on. It counts once the person has said yes."""
    book = load(root, name)
    text = str(told.get("text") or "").strip()
    if not text:
        raise ValueError("规则缺 text")
    if not told.get("check") and not told.get("no_check"):
        raise ValueError("规则要能自动查（check），查不了就写 no_check 说明为什么")
    check = told.get("check")
    if check:
        known = {k for s in book["systems"].values() for k in s["measures"]}
        if check.get("measure") not in known:
            raise ValueError(f"check.measure 不认识；有：{'、'.join(sorted(known))}")
        if "at_least" not in check and "at_most" not in check:
            raise ValueError("check 要有 at_least 或 at_most")
    have = {r["n"] for r in book["rounds"]}
    learnt = told.get("from") or []
    if not learnt or not set(learnt) <= have:
        raise ValueError("规则要写从哪几轮学来的（from）")
    rule = {
        "id": f"r{len(book['rules']) + 1}",
        "text": text,
        "check": check,
        "no_check": told.get("no_check") or "",
        "from": learnt,
        "subjects": told.get("subjects") or [book["subject"]],
        "state": "待定",
        "at": _now(),
    }
    book["rules"].append(rule)
    save(root, book)
    return rule


def judge_rule(root: str | Path, name: str, ident: str, said: str) -> dict[str, Any]:
    if said not in SAID:
        raise ValueError(f"只能说 {'、'.join(SAID)}")
    book = load(root, name)
    rule = next((r for r in book["rules"] if r["id"] == ident), None)
    if rule is None:
        raise ValueError(f"没有规则 {ident}")
    rule |= {"state": said, "said_at": _now()}
    save(root, book)
    return rule


def agreement(book, system=None) -> tuple[float | None, int]:
    """How often the ruler and the person were of one mind, and over how many rounds."""
    both = [
        r
        for r in book["rounds"]
        if r.get("said") and r["ruler"] in ("better", "worse") and system in (None, r["system"])
    ]
    if not both:
        return None, 0
    return round(sum((r["ruler"] == "better") == (r["said"] == "可以") for r in both) / len(both), 2), len(
        both
    )


def telling(book, system) -> str:
    """Whether the task can tell two ways of working apart. One that is too easy or too hard shows nothing
    about either."""
    arms = sorted({r["arm"] for r in _worked(book, system) if r["arm"]})
    if len(arms) < 2:
        return ""
    best = {a: _best(book, system, a) for a in arms}
    best = {a: r for a, r in best.items() if r}
    if len(best) < 2:
        return ""
    scores = {a: r["score"] for a, r in best.items()}
    top, low = max(scores.values()), min(scores.values())
    told = "，".join(f"{a} {s:.2f}" for a, s in scores.items())
    first, last = max(best.values(), key=lambda r: r["score"]), min(best.values(), key=lambda r: r["score"])
    if compared(book, system, first["values"], last["values"])[0] != "same":
        return f"能分出做法的高下：{told}"
    if low > 0.9:
        return f"这道题太容易，分不出做法的高下：{told}"
    if top < 0.1:
        return f"这道题太难，都没起色，分不出做法的高下：{told}"
    return f"两种做法差得比误差还小：{told}"


def _unseen(book, system) -> tuple[str, str] | None:
    """What the subjects that are held back ask for: a look at what the person took last, or a repair."""
    taken = next((r for r in reversed(_worked(book, system)) if r.get("said") == "可以"), None)
    for name in book.get("held", []) if taken else []:
        check = next(
            (r for r in reversed(book["rounds"]) if r["system"] == system and r.get("on") == name), None
        )
        if check is None or check["n"] < taken["n"]:
            return "换对象验", f"第 {taken['n']} 轮定了。用同样的工具做一遍没调过的 {name}，on 写它，只量不调"
        if check["ruler"] == "worse":
            return (
                "改工具",
                f"{name} 反而变差（第 {check['n']} 轮）：找出只对 {book['subject']} 有用的改动，改成通用的",
            )
    return None


def next_step(book, system) -> tuple[str, str]:
    """(what to do, why). Never more than one thing."""
    rounds = _worked(book, system)
    if not rounds:
        return "量", "先把现在的样子量一次，当第一轮"
    last = rounds[-1]
    for r in reversed(rounds):
        if r.get("said"):
            if r["said"] == "不行" and r["ruler"] == "better":
                return "改尺子", f"第 {r['n']} 轮尺子说好，人说不行（{r['words']}）：先让尺子量得出这个毛病"
            if r["said"] == "可以" and r["ruler"] == "worse":
                return "改尺子", f"第 {r['n']} 轮尺子说差，人说可以：尺子罚错了东西"
            break
    if last["ruler"] in ("first", "better") and not last.get("said"):
        return (
            "问人",
            f"第 {last['n']} 轮尺子说{'是起点' if last['ruler'] == 'first' else '变好了'}，等人看一眼",
        )
    if unseen := _unseen(book, system):
        return unseen
    if last["broke"]:
        return "退回", f"第 {last['n']} 轮违反了定下的规则：{'；'.join(last['broke'])}"
    stale, tried = 0, set()
    for r in reversed(rounds):
        if r["ruler"] in ("better", "first") or r.get("said") == "可以" or r["kind"] != last["kind"]:
            break
        stale += 1
        tried.add(r["arm"])
    if stale >= STUCK and len(tried - {""}) < 2:
        best = _best(book, system)
        return (
            "分头试",
            f"连着 {stale} 轮没进步，同一个思路在打转。都从第 {best['n'] if best else 1} 轮起，"
            f"开 {FRESH} 个新会话各改一版，arm 各写各的，留最好的那版接着做",
        )
    if stale >= STUCK:
        way = {
            "激活": "模型大概真不会：给步骤和做好的例子，改成“示范”",
            "示范": "示范了也不行：拆成更小的步，或做成工具，改成“都难”",
            "都难": "停下来问人：换目标，还是由人来做这一步",
        }[last["kind"]]
        return "换做法", f"连着 {stale} 轮没进步。{way}"
    if last["ruler"] == "worse":
        return "退回", f"第 {last['n']} 轮变差了，从第 {last['against']} 轮接着做，换一处改"
    if last.get("said") == "不行":
        return "接着改", f"人说：{last['words']}"
    return "接着改", "改最弱的一项：" + min(
        book["systems"][system]["measures"].items(), key=lambda q: share(q[1], last["values"][q[0]])
    )[0]


def state(book) -> dict[str, Any]:
    """Where the whole stands: every part, how far, how far the ruler is to be believed, and what to do
    next."""
    parts, left, weight = {}, 0.0, 0.0
    for name, system in book["systems"].items():
        best = _best(book, name)
        agreed, many = agreement(book, name)
        what, why = next_step(book, name)
        parts[name] = {
            "score": best["score"] if best else None,
            "round": best["n"] if best else None,
            "accepted": bool(best and best.get("said") == "可以"),
            "ruler_agrees": agreed,
            "judged": many,
            "believe": agreed is not None and many >= FEW and agreed >= TRUST,
            "next": what,
            "because": why,
            "telling": telling(book, name),
        }
        w = float(system.get("weight", 1))
        weight += w
        left += w * (1 - (best["score"] if best else 0))
    waiting = []  # of every part only the newest that got better: what it replaced needs no word any more
    for name in book["systems"]:
        good = [r for r in _worked(book, name) if r["ruler"] in ("first", "better")]
        waiting += [r["n"] for r in good[-1:] if not r.get("said")]
    worst = max(
        parts, key=lambda k: float(book["systems"][k].get("weight", 1)) * (1 - (parts[k]["score"] or 0))
    )
    return {
        "goal": book["goal"],
        "purpose": book["purpose"],
        "whole": round(1 - left / weight, 3) if weight else None,
        "done": all(p["accepted"] for p in parts.values()),
        "work_on": worst,
        "systems": parts,
        "rules": [r for r in book["rules"] if r["state"] == "可以"],
        "waiting": {
            "rounds": sorted(waiting),
            "rules": [r["id"] for r in book["rules"] if r["state"] == "待定"],
        },
    }
