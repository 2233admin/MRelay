# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Edits of a figure that say where something should be in the drawing, not how far it goes. No bpy here.

An edit takes hold of a point seen in one view and names the place in the drawing it belongs to; how far that is in
the world is worked out here, from two views together where both are given. What was taken hold of is written down by
its place on the untouched part, so the same edit still finds it when an earlier one has changed or the part has got
a new mesh. Every place once reached is kept as a promise. Later edits of the part bend round it, and where one
breaks it all the same, as when the part is moved whole, it is named. That is the memory: what was got right, and who
lost it. And because the outcome is computed, not guessed, an edit can be tried in thought: `ahead` tells for each of
several what it would do, with nothing done."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from . import layers

LOST = 2.0  # pixels of the drawing a point may drift from where it was put before it counts as lost
PICK = 4.0  # pixels round the named place in which the nearest surface is the one that is meant
WHOLE = -1  # a layer that is no layer: the part goes as one


@dataclass(frozen=True)
class View:
    """One figure on the drawing: where the middle of the floor under her is, and how long a metre is, in pixels."""

    turn: float
    x: float
    y: float
    scale: float
    tilt: float = 0.0  # degrees the eye looks up, as figures on a model sheet are often drawn

    def axes(self):
        """Right, down and away in the picture as directions in the world."""
        a, b = np.radians(self.turn), np.radians(self.tilt)
        right = np.array([np.cos(a), np.sin(a), 0])
        back = np.array([-np.sin(a), np.cos(a), 0])
        return (
            right,
            back * np.sin(b) - np.array([0, 0, np.cos(b)]),
            back * np.cos(b) + np.array([0, 0, np.sin(b)]),
        )

    def see(self, points):
        """Pixels of points, and how far away each is in metres."""
        right, down, away = self.axes()
        points = np.asarray(points, float)
        flat = np.stack([points @ right, points @ down], -1) * self.scale + [self.x, self.y]
        return flat, points @ away


def pick(points, view, at):
    """The point of the part that is seen at a place of the picture, and how many pixels beside it that one is."""
    flat, away = view.see(points)
    off = np.linalg.norm(flat - np.asarray(at, float), axis=1)
    close = np.flatnonzero(off <= max(PICK, off.min() * 1.2))
    n = int(close[np.argmin(away[close])])
    return n, float(off[n])


def needed(point, wishes):
    """The shortest way for a point to be seen at every [(view, (x, y))]: one view leaves the depth as it was."""
    rows, want = [], []
    for view, to in wishes:
        right, down, _ = view.axes()
        flat = view.see(point[None])[0][0]
        rows += [right * view.scale, down * view.scale]
        want += list(np.asarray(to, float) - flat)
    return np.linalg.lstsq(np.array(rows), np.array(want), rcond=1e-6)[0]


def reach(centres):
    """How far an edit of a layer spreads: one and a half times the usual way from a handle to the next."""
    if len(centres) < 2:
        return np.inf
    away = np.linalg.norm(centres[:, None] - centres[None], axis=2)
    np.fill_diagonal(away, np.inf)
    return 1.5 * float(np.median(away.min(1)))


def _slid(points, moved, away, surface):
    """`moved`, brought nearer or farther until each point is as high above the surface as it was."""
    high = surface(points)
    for _ in range(4):
        moved = moved - np.outer(high - surface(moved), away)
    return moved


def play(parts, edits, views, surfaces=None):
    """Every edit in turn on {name: (points, faces)}. Returns (ticks, notes, promises).

    An edit: {"part", "layer", "pull": [{"turn", "from": [x, y], "to": [x, y], "also": [{"turn", "to"}]}]}, and if
    wanted "with": parts that go along as they are, "on": the part it keeps its height above, "reach" in metres, "off", "loose"
    to let go of what earlier edits had put right.
    A pull gets "held" written into it: the place on the untouched part that it holds."""
    views = {float(v.turn): v for v in views}
    views_scale = max(v.scale for v in views.values())
    first = {name: np.asarray(p, float) for name, (p, _) in parts.items()}
    known, now, ticks, notes, promises = {}, dict(first), [dict(first)], [], []
    for n, edit in enumerate(edits, 1):
        name = edit["part"]
        for part in (name, *edit.get("with", [])):
            if part not in parts:
                raise ValueError(f"第 {n} 条：没有叫“{part}”的件")
        if edit.get("off"):
            notes.append({"edit": n, "off": True})
            ticks.append(dict(now))
            continue
        points, faces, layer = now[name], parts[name][1], int(edit.get("layer", 0))
        held, goes, missed = [], [], 0.0
        for pull in edit["pull"]:
            wishes = []
            for wish in ({"turn": pull["turn"], "to": pull["to"]}, *pull.get("also", [])):
                if float(wish["turn"]) not in views:
                    raise ValueError(f"第 {n} 条：画里没有 {wish['turn']} 度，只有 {sorted(views)}")
                wishes.append((views[float(wish["turn"])], wish["to"]))
            if "held" not in pull:
                found, off = pick(points, wishes[0][0], pull["from"])
                missed = max(missed, off)
                pull["held"] = [round(float(v), 5) for v in first[name][found]]
            at = int(np.argmin(np.linalg.norm(first[name] - pull["held"], axis=1)))
            held.append(at)
            goes.append(needed(points[at], wishes))
            promises.append({"edit": n, "part": name, "point": at, "wishes": wishes, "by": None})
        goes = np.array(goes)
        if edit.get("on"):
            surface = (surfaces or {}).get(edit["on"])
            if surface is None:
                raise ValueError(f"第 {n} 条：没有“{edit['on']}”可以贴着")
            away = views[float(edit["pull"][0]["turn"])].axes()[2]
            alone = [k for k, pull in enumerate(edit["pull"]) if not pull.get("also")]
            at = points[[held[k] for k in alone]]
            goes[alone] = _slid(at, at + goes[alone], away, surface) - at
        if layer == WHOLE:
            centres = np.empty((0, 3))
        else:
            if name not in known:
                known[name] = layers.handles(first[name], faces)
            if not 0 <= layer < len(known[name]):
                raise ValueError(f"第 {n} 条：只有 {WHOLE} 到 {len(known[name]) - 1} 层")
            centres = layers.middles(points, known[name][layer])
            far = float(edit.get("reach", reach(centres)))
            centres = centres[np.linalg.norm(centres[:, None] - points[held][None], axis=2).min(1) > far]
            kept = [p["point"] for p in promises if p["edit"] < n and p["part"] == name]
            if kept and not edit.get("loose"):
                kept = points[sorted(set(kept))]
                beside = np.linalg.norm(kept[:, None] - points[held][None], axis=2).min(1)
                centres = np.concatenate([centres, kept[beside * views_scale > PICK]])
                centres = np.unique(centres.round(6), axis=0)
        after = layers.warp(
            points, np.concatenate([points[held], centres]), np.concatenate([goes, np.zeros_like(centres)])
        )
        for other in edit.get("with", []):  # goes as it is, as far as the place it sits on goes
            gap = np.linalg.norm(
                now[other][:, None][:: max(1, len(now[other]) // 200)] - points[None], axis=2
            )
            now[other] = now[other] + (after - points)[np.unravel_index(gap.argmin(), gap.shape)[1]]
        now[name] = after
        ticks.append(dict(now))
        notes.append({"edit": n, "missed": missed, **layers.harm(points, after, faces)})
        _look(promises, now, n)
    return ticks, notes, [{k: v for k, v in p.items() if k != "wishes"} for p in _ends(promises, now)]


def ahead(parts, edits, tries, views, surfaces=None):
    """What each of several next edits would do: [(pixels lost in all, folded, pulled, farthest)] in the order given. Nothing is changed, and the tries do not see each other."""
    out = []
    for one in tries:
        _, notes, kept = play(parts, copy.deepcopy([*edits, one]), views, surfaces)
        lost = sum(p["off"] for p in kept if p["lost"])
        out.append({"lost": lost, **{k: notes[-1][k] for k in ("folded", "pulled", "farthest")}})
    return out


def _off(promise, now):
    point = now[promise["part"]][promise["point"]][None]
    return max(float(np.linalg.norm(view.see(point)[0][0] - to)) for view, to in promise["wishes"])


def _look(promises, now, n):
    """Puts down which edit was the first to take a point away from where an earlier one had put it."""
    for p in promises:
        if p["edit"] < n and _off(p, now) > LOST:
            p["by"] = p["by"] or n
        elif p["edit"] < n:
            p["by"] = None


def _ends(promises, now):
    """The promises as they stand; one whose point a later edit took hold of again is that edit's now."""
    out = []
    for k, p in enumerate(promises):
        again = any(
            q["edit"] > p["edit"]
            and q["part"] == p["part"]
            and {v.turn for v, _ in p["wishes"]} <= {v.turn for v, _ in q["wishes"]}
            and np.linalg.norm(now[p["part"]][p["point"]] - now[q["part"]][q["point"]])
            * p["wishes"][0][0].scale
            < PICK
            for q in promises[k + 1 :]
        )
        if not again:
            out.append({**p, "off": _off(p, now), "lost": _off(p, now) > LOST})
    return out


def told(edits, notes, promises):
    """What happened, a line for every edit, and then what was got right and lost again."""
    out = []
    for edit, note in zip(edits, notes, strict=True):
        line = f"第 {note['edit']} 条 {edit['part']} {edit.get('why', '')}"
        if note.get("off"):
            out.append(line + "：停用")
            continue
        line += f"：最远挪 {note['farthest'] * 1000:.1f} 毫米"
        if note["folded"]:
            line += f"，翻面 {note['folded']}"
        if note["pulled"]:
            line += f"，拉坏的边 {note['pulled']}"
        if note["missed"] > PICK:
            line += f"，抓的地方离这件还有 {note['missed']:.0f} 像素，看看 from 写对没有"
        out.append(line)
    lost = [p for p in promises if p["lost"]]
    out.append(f"做到过的 {len(promises)} 处，还在的 {len(promises) - len(lost)} 处")
    out += [
        f"丢了：第 {p['edit']} 条放好的 {p['part']}，被第 {p['by']} 条带偏 {p['off']:.1f} 像素" for p in lost
    ]
    return out
