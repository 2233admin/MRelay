# SPDX-License-Identifier: GPL-3.0-only
"""Is the hair locks lying on one another, or a few wide sheets with grooves in them?

Seen from outside, level cuts round the head are taken apart into locks: where the surface jumps, one lock lies on the
next; where it only runs into a valley, two parts of one sheet meet. Finished heads (`finished-game-hair.json`) have many
such jumps and narrow locks. Thickness does not tell the two apart, and neither does how round a single lock is.
"""

from __future__ import annotations

import json
from collections import Counter
from functools import cache
from itertools import pairwise
from pathlib import Path

import numpy as np

from . import live, plan, store, strata

_FILE = Path(__file__).parents[2] / "agent/skills/bundled/hair-modeling/references/finished-game-hair.json"
ANYWAY = "mrelay_groom_anyway"
LEAST = 4  # so many columns are enough for a round section; more is detail
_PARTS = {  # (which way round, from, to): heights in face heights above the chin
    "前面": (lambda a: np.cos(a) > 0.35, 0.55, 1.15, 14),
    "后面": (lambda a: np.cos(a) < -0.1, 0.15, 1.15, 16),
}


@cache
def numbers():
    return json.loads(_FILE.read_text(encoding="utf8"))["panels"]


def _parts_of(far, turn, broad):
    """Where one lock ends and the next begins along a cut: (from, to, lies on or under a neighbour), and the jumps."""
    at = np.flatnonzero(~np.isnan(far))
    if len(at) < 40:
        return [], 0
    ends, jumps = [at[0]], set()
    for i in range(at[0] + 1, at[-1]):
        if np.isnan(far[i]) or np.isnan(far[i - 1]):
            ends.append(i)
            continue
        if abs(far[i] - far[i - 1]) > 0.03 * broad:
            ends.append(i)
            jumps.add(i)
            continue
        near = far[max(i - 2, 0) : i + 3]
        if not np.isnan(near).any() and np.isclose(far[i], near.min()) and turn[i - 1] - turn[i + 1] > 14:
            ends.append(i)
    ends.append(at[-1] + 1)
    parts = [(i, j) for i, j in pairwise(ends) if j - i >= 4 and not np.isnan(far[i:j]).any()]
    return [(i, j, i in jumps or j in jumps) for i, j in parts], len(jumps)


def measure(tree, points, face, owner=None):
    """{part: {"over": places a level cut goes from one lock onto another, "wide": usual width of a lock over that of the
    face, "sheet": {lock: how much of it is seen that lies on nothing and under nothing}}}

    `face` is (lowest corner, highest corner) of the face, `owner` the lock of every face of the tree.
    """
    low, high = np.asarray(face[0], float), np.asarray(face[1], float)
    broad, tall, side = high[0] - low[0], high[2] - low[2], (low[0] + high[0]) / 2
    near = (points[:, 2] > low[2] + 0.5 * tall) & (points[:, 2] < high[2] + 0.3 * tall)
    near &= np.abs(points[:, 0] - side) < 0.9 * broad
    deep = (low[1] + (np.percentile(points[near, 1], 99) if near.any() else high[1])) / 2
    out = {}
    for part, (which, first, last, many) in _PARTS.items():
        # behind, begin in front, so that no lock is cut in two
        round_ = np.radians(np.roll(np.arange(-180, 180), 180 if part == "后面" else 0))
        wides, over, sheet = [], [], Counter()
        for z in np.linspace(low[2] + first * tall, low[2] + last * tall, many):
            far, turn, who = np.full(362, np.nan), np.full(362, np.nan), np.full(362, -1)
            for k, a in enumerate(round_):
                if not which(a):
                    continue
                way = np.array([np.sin(a), -np.cos(a), 0.0])
                start = np.array([side, deep, z]) + way * 2.5 * broad
                hit = tree.ray_cast(start.tolist(), (-way).tolist(), 2.2 * broad)
                if hit[0] is None:
                    continue
                n = np.array(hit[1])
                n = n if n @ way > 0 else -n
                off = np.arctan2(n[0], -n[1]) - a
                far[k], who[k] = 2.5 * broad - hit[3], -1 if owner is None else owner[hit[2]]
                turn[k] = np.degrees((off + np.pi) % (2 * np.pi) - np.pi)
            parts, jumps = _parts_of(far, turn, broad)
            if parts:
                over.append(jumps)
            for i, j, lies in parts:
                a = np.radians([i, j - 1])
                p = np.stack([np.sin(a), np.cos(a)], 1) * far[[i, j - 1], None]
                wide = float(np.linalg.norm(p[1] - p[0])) / broad
                if wide < 0.02:
                    continue
                wides.append(wide)
                if not lies:
                    sheet[int(Counter(who[i:j].tolist()).most_common(1)[0][0])] += wide
        out[part] = {
            "over": round(float(np.mean(over)), 1) if over else 0.0,
            "wide": round(float(np.median(wides)), 3) if wides else 0.0,
            "sheet": {k: round(v, 2) for k, v in sheet.most_common()},
        }
    return out


def score(found):
    """How often locks lie on one another, for how wide they are."""
    return sum(one["over"] for one in found.values()) / max(found["前面"]["wide"], 0.03)


def told(found, names):
    """(all right, what was found, the locks to blame) in words."""
    seen, much, blame = numbers(), score(found), Counter()
    for one in found.values():
        blame.update({names[k]: v for k, v in one["sheet"].items() if k >= 0})
    over = sum(one["over"] for one in found.values())
    said = (
        f"一圈里一束压着另一束的地方 {over:.0f} 处（成品多是 {seen['over']}），"
        f"前面每束宽是脸的 {found['前面']['wide']:.0%}（成品多是 {seen['wide']:.0%}），"
        f"两样合起来 {much:.0f} 分（至少 {seen['least']}，成品多是 {seen['usual']}）"
    )
    return much >= seen["least"], said, [n for n, _ in blame.most_common()]


def of(head, locks):
    return measure(locks.tree, np.concatenate(locks.points), head.face, locks.owner)


def hold(scene, head, where, what, anyway=""):
    """No detail on hair whose big shape is wrong. Only where the work goes by a plan: nobody at the sliders is stopped."""
    if plan.read(scene) is None:
        return
    locks = strata.Locks()
    for obj in live.hair(scene):
        if obj.visible_get():
            x = store.read(obj)
            locks.add(obj.name, x[5]["name"], where.into(obj, x[0]), x[1], x[5]["face"])
    good, found, blame = told(of(head, locks.done()), locks.names)
    if good:
        return
    if not str(anyway or "").strip():
        raise ValueError(
            f"先别{what}：头发还是整片的。{found}。先改 {'、'.join(blame[:4])}：{GO}。"
            "用户看过、说画里就是这样，才写 anyway=用户的原话"
        )
    kept = json.loads(scene.get(ANYWAY, "[]"))
    scene[ANYWAY] = json.dumps([*kept, f"{what}：{anyway}"], ensure_ascii=False)


GO = "照画里的线把整片拆成窄束，错开前后、一束压着一束，再用 groom.finish 的 form、round 让每束自己鼓起来；在大片上压沟不算"


# ---------------------------------------------------------------- is it getting any better?
_KEPT = 40
ROUNDS = 3


def stuck(root, rows):
    """Keeps what every round of `groom.steps` failed at, and says so when the first failure has not moved for ROUNDS."""
    left = [r for r in rows if not r["ok"]]
    file = Path(root) / ".mrelay" / "groom-steps.json"
    try:
        past = json.loads(file.read_text(encoding="utf8"))
    except (OSError, ValueError):
        past = []
    now = {"first": left[0]["n"] if left else None, "bad": left[0]["bad"] if left else 0}
    past = [*past, now][-_KEPT:]
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(past), encoding="utf8")
    if not left:
        return 0
    same = 0
    for one in reversed(past):
        if one["first"] != now["first"]:
            break
        same += 1
    began = past[-same]["bad"]
    return same if same >= ROUNDS and now["bad"] > 0.8 * began else 0
