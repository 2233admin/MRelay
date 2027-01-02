# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""What someone who works on a figure round after round is told: what the last change moved and whether that was what
was meant, which version is the best so far, what the person said meanwhile, and when to stop and show it."""

from __future__ import annotations

import json
import time

import numpy as np

from . import checks, moments, tries

REGIONS = {
    "forehead": "额头",
    "eyes": "眼睛",
    "nose": "鼻子",
    "mouth": "嘴",
    "jaw": "下巴和脸颊",
    "ears": "耳朵",
    "neck": "脖子",
    "skull": "头顶和后脑",
}
STILL = 0.003  # of the height of the head: less is not seen
NEARER = 0.01  # of the drawn lines: less is chance
TIRED = 3  # rounds without anything getting better
LONGEST = 1000  # signs of a note


def regions(points, at):
    """For each point of a head the place in REGIONS; `at`: where the checks know eyes, nose, mouth, ears and chin."""
    x, y, z = np.abs(points[:, 0]), points[:, 1], points[:, 2]
    eye, nose, mouth, ear, chin = (at[q] for q in ("eye", "nose", "mouth", "ear", "chin"))
    far = eye[2] - chin
    front = y < (nose[1] + ear[1]) / 2  # the face looks along -y
    places = (
        ("neck", z < chin - 0.12 * far),
        ("ears", (x > 0.85 * ear[0]) & (np.abs(z - ear[2]) < 0.6 * far) & (y > (nose[1] + ear[1]) / 2)),
        ("eyes", front & (np.hypot(x - abs(eye[0]), z - eye[2]) < 0.38 * far)),
        ("nose", front & (x < 0.2 * far) & (np.abs(z - nose[2]) < 0.2 * far)),
        ("mouth", front & (x < 0.35 * far) & (np.abs(z - mouth[2]) < 0.2 * far)),
        ("jaw", (y < ear[1]) & (z < eye[2])),
        ("forehead", front & (z < eye[2] + 1.1 * far)),
    )
    names = list(REGIONS)
    return np.select([q for _, q in places], [names.index(n) for n, _ in places], names.index("skull"))


def travel(far, where=None):
    """{"most": the farthest a point went, "regions": {name: [the farthest, its share of all movement]}}"""
    out = {"most": round(float(far.max(initial=0)), 5)}
    if where is not None and far.any():
        out["regions"] = {
            name: [round(float(far[own].max()), 5), round(float(far[own].sum() / far.sum()), 3)]
            for n, name in enumerate(REGIONS)
            if (own := where == n).any() and far[own].max() > 1e-5
        }
    return out


def _named(name):
    return next((k for k, q in REGIONS.items() if name in (k, q)), name)


def told_moved(moved, aim=""):
    """(what moved in a few words, what is wrong with it if `aim`, regions or parts, was meant)"""
    if not moved:
        return "", f"说要改{aim}，可从上次存档到现在什么都没动" if aim else ""
    spots = {}
    for part, q in moved.items():
        for name, (most, share) in q["regions"].items() if "regions" in q else [(part, (q["most"], 1))]:
            spots[name] = most, share
    order = sorted(spots, key=lambda n: -spots[n][0])
    words = "、".join(
        f"{REGIONS.get(n, n)} {spots[n][0]:.1%}" + (f"（占 {spots[n][1]:.0%}）" if spots[n][1] < 1 else "")
        for n in order[:4]
    )
    said = f"最远动了：{words}，按头高算" if spots else ""
    wanted = {_named(q.strip()) for q in aim.replace("、", ",").split(",") if q.strip()}
    if not wanted:
        return said, ""
    if strange := wanted - REGIONS.keys() - spots.keys() - moved.keys():
        return said, f"不认得 {'、'.join(strange)}，或者它没有动；头上的地方有 {'、'.join(REGIONS)}"
    inside = {n: spots[n] for n in spots if n in wanted}
    if "head" in wanted:
        inside |= {n: q for n, q in spots.items() if n in REGIONS}
    called = "、".join(REGIONS.get(q, q) for q in sorted(wanted))
    most = max((q for q, _ in inside.values()), default=0)
    if most < STILL:
        return said, f"说要改{called}，几乎没动，最多 {most:.1%}"
    outside = {n: q for n, q in spots.items() if n not in inside}
    if outside:
        other = max(outside, key=lambda n: outside[n])
        share = sum(s for n, (_, s) in outside.items() if n in REGIONS)
        if outside[other][0] > most or (share > 0.5 and wanted & REGIONS.keys()):
            return (
                said,
                f"说要改{called}，动得更多的是{REGIONS.get(other, other)}，最多 {outside[other][0]:.1%}",
            )
    return said, ""


# which version is the best


def _close(row, looks):
    """(what was looked at, the share of its drawn lines that is met); None if nobody looked."""
    look = looks.get(row.get("try"))
    if not look:
        return None
    met = [q for q in (look.get("near_met") or look.get("met") or ()) if q is not None]
    return (tuple(look.get("near") or ()), sum(met) / len(met)) if met else None


def against(a, b, looks):
    """How `a` stands to `b`: (checks failed more, lines met more, in words), None where they cannot be compared."""
    fails = lines = None
    was, now = a.get("checks") or {}, b.get("checks") or {}
    if (both := was.keys() & now.keys()) and a.get("set") == b.get("set"):

        def bad(row, have):
            kind = row.get("kind", "anime")
            known = ((checks.BY_CODE.get(k.split("/")[0]), have[k]) for k in both)
            return sum(bool(c and (not c.kind or c.kind == kind) and c.fails(v)) for c, v in known)

        fails = bad(a, was), bad(b, now)
    one, other = _close(a, looks), _close(b, looks)
    if one and other and one[0] == other[0]:
        lines = one[1], other[1]
    more = fails[0] - fails[1] if fails else 0
    nearer = lines[0] - lines[1] if lines else 0
    return more, nearer if abs(nearer) >= NEARER else 0, fails, lines


def beats(a, b, looks):
    more, nearer, *_ = against(a, b, looks)
    return more <= 0 and nearer >= 0 and (more < 0 or nearer > 0)


def best(rows, looks, number):
    """The best moments on the way to this one, never more than are better in different things: one that a person
    liked comes first; what was made since stands beside it only if nothing of it is worse."""
    way = moments.path(rows, number)
    if not way:
        return []
    said, by_try = moments.spoken(rows, looks), {q["try"]: q for q in looks}
    liked = [r for r in way if said.get(r["number"], {}).get("good")]
    fine = [r for r in way if r.get("checks") and said.get(r["number"], {}).get("good") is not False]
    if liked:
        later = [r for r in fine if r["number"] > liked[-1]["number"] and beats(r, liked[-1], by_try)]
        return [liked[-1]["number"], *_undone(later, by_try)]
    step = way[-1].get("step")
    return _undone([r for r in fine if r.get("step") == step], by_try)


def _undone(pool, looks):
    """Those that no other one beats; of equal ones the newest."""
    out = []
    for n, row in enumerate(pool):
        later = pool[n + 1 :]
        same = any(against(q, row, looks)[:2] == (0, 0) for q in later)
        if not same and not any(beats(q, row, looks) for q in pool):
            out.append(row["number"])
    return out


def told_best(rows, looks, number):
    """What is to be said of the version that is there now, "" if none is better."""
    top, by_try = best(rows, looks, number), {q["try"]: q for q in looks}
    if not top or (number in top and len(top) == 1):
        return ""
    now, said = moments.find(rows, number), moments.spoken(rows, looks)
    out = []
    for n in top:
        if n == number:
            continue
        more, nearer, fails, lines = against(moments.find(rows, n), now, by_try)
        good = [f"没过 {fails[0]} 项，现在 {fails[1]} 项"] if more < 0 else []
        good += [f"线对上 {lines[0]:.0%}，现在 {lines[1]:.0%}"] if nearer > 0 else []
        bad = ["现在没过的少"] if more > 0 else []
        bad += ["现在离原画更近"] if nearer < 0 else []
        liked = said.get(n, {}).get("good")
        refused = said.get(number, {}).get("good") is False
        if not good and not (liked and refused):
            continue
        out.append(
            f"第 {n} 步{'（人说好）' if liked else ''}"
            + (f"：{'；'.join(good)}" if good else "，现在这步人说不好")
            + (f"。但{'，'.join(bad)}，两个都给人看" if bad else f"。退回去：asset.back number={n}")
        )
    return "；".join(out)


def tired(rows, looks, number):
    """How many looks in a row, up to this moment and at the same step, brought nothing better than there was."""
    way, by_try = moments.path(rows, number), {q["try"]: q for q in looks}
    way = [r for r in way if r.get("checks") and r.get("step") == way[-1].get("step")]
    count = 0
    for n, row in enumerate(way[1:], 1):
        found = [against(row, q, by_try) for q in way[:n]]
        known = [q for q in found if q[2] or q[3]]
        lower = [q for q in known if q[2]]
        nearer = [q for q in known if q[3]]
        gain = (lower and all(q[0] < 0 for q in lower)) or (nearer and all(q[1] > 0 for q in nearer))
        count = 0 if gain or not known else count + 1
    return count


def told_stop(rows, looks, number, budget):
    """When to stop and show it to the person; `budget`: {"rounds", "from"}, how many looks there were then."""
    out = []
    if (n := tired(rows, looks, number)) >= TIRED:
        out.append(f"连着 {n} 轮检查和线都没变好")
    if budget and len(looks) - budget["from"] >= budget["rounds"]:
        out.append(f"说好的 {budget['rounds']} 轮用完了")
    return "，".join(out) + "：先停下，把最好的那步给人看，问清楚再改" if out else ""


# what the person says meanwhile


def _add(home, row):
    path = home / moments.NOTES
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


def say(home, words):
    words = words.strip()
    if not words or len(words) > LONGEST:
        raise ValueError(f"写 1 到 {LONGEST} 个字")
    _add(home, {"at": round(time.time()), "words": words})


def notes(home):
    """[{"number", "at", "words", "shown", "reply"}], the oldest first."""
    path, out = home / moments.NOTES, []
    for line in path.read_text("utf-8").splitlines() if path.is_file() else ():
        row = json.loads(line)
        if "words" in row:
            out.append({"number": len(out) + 1, **row, "shown": False, "reply": ""})
            continue
        for q in out:
            if q["number"] in row.get("shown", ()):
                q["shown"] = True
            if q["number"] in row.get("to", ()):
                q["reply"] = row["reply"]
    return out


def reply(home, words):
    """The agent says what it does with what it was told; only notes that it has seen count as answered."""
    if words.strip() and (to := [q["number"] for q in notes(home) if q["shown"] and not q["reply"]]):
        _add(home, {"reply": words.strip()[:LONGEST], "to": to})


def remind(home):
    """What goes into the next answer: a new note whole, after that only that it waits for an answer."""
    waiting = [q for q in notes(home) if not q["reply"]]
    if not waiting:
        return "", []
    new = [q for q in waiting if not q["shown"]]
    if new:
        _add(home, {"shown": [q["number"] for q in new]})
        said = "；".join(f"“{q['words']}”" for q in new)
        return f"。人刚说：{said}。下次 asset.walk 或 asset.keep 带 reply 说你怎么做", [
            q["words"] for q in new
        ]
    return f"。人说的第 {'、'.join(str(q['number']) for q in waiting)} 句还没回，带 reply", []


def news(home, moved, aim, budget, number):
    """(all of it in words, as fields) after a look or a moment that was kept."""
    rows, looks = moments.read(home), tries.read(home)
    went, wrong = told_moved(moved, aim) if moved is not None or aim else ("", "")
    fields = {
        "moved": moved or None,
        "aim": wrong,
        "best": best(rows, looks, number),
        "better": told_best(rows, looks, number),
        "stop": told_stop(rows, looks, number, budget),
    }
    words = "".join(f"。{q}" for q in (went, wrong, fields["better"], fields["stop"]) if q)
    return words, {k: q for k, q in fields.items() if q}
