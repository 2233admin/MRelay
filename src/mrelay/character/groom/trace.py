# SPDX-License-Identifier: GPL-3.0-only
"""Bring the locks of hair that is already there onto lines drawn in the views of a picture, one lock at a time.

Nothing is made anew: the rings of a lock ride to the new line, the faces stay the faces they were, and what the lock
shares with its neighbours stays shared. Down to the fork a lock is part of its sheet and does not move, unless `hold`
says from where on it may; then the neighbours give way with it.

With two views from different sides the line is known in space. With one view only what the picture shows is changed: a
place keeps its distance from the head, so a lock that is moved aside goes round the head and not straight through it.

Drawn views hardly ever agree. The view that shows the lock broadest is followed; the others only say how near it is to
the eye there, and never nearer to the skin than hair can be: a place inside the head cannot come out of this.
"""

from __future__ import annotations

import json

import numpy as np

from . import operators
from .operators import _turn, smooth, unit
from .store import HEAD, MIDDLE
from .views import FINE, crosses, even, in_space, lock_in, points_of

SPEC = {
    "id": "TRACE",
    "like": "照着四视图描",
    "text": "发束跟着图上画的线走；线用 groom.trace 给",
    "params": {"amount": {"text": "力度", "lo": 0, "hi": 1, "start": 1, "step": 0.01}},
}
ROOM = 0.08  # the middle of a lock is this far off the skin, or as far as it was if that was less
FADE = 0.35  # over how much of the free part a lock finds its way from where it is held to the drawn line


def load(text):
    """{lock: {"seen": {view: line}, "aim": {view: line}, "hold": 0..1 or -1, "lead": view}}"""
    return json.loads(text) if text else {}


def dump(table):
    return json.dumps(table, ensure_ascii=False)


# ---------------------------------------------------------------- lines in a picture
def _lengths(line):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(line[:, :2], axis=0), axis=1))]


def nearest(line, spot):
    """How far along the line, in its own length, it comes nearest to a spot."""
    p, far = np.asarray(line, float)[:, :2], _lengths(np.asarray(line, float))
    a, d = p[:-1], np.diff(p, axis=0)
    t = np.clip(((spot - a) * d).sum(1) / ((d * d).sum(1) + 1e-12), 0, 1)
    i = int(np.linalg.norm(a + d * t[:, None] - spot, axis=1).argmin())
    return far[i] + t[i] * (far[i + 1] - far[i])


def cut(line, begin):
    """The line from `begin` of its length on."""
    line = np.asarray(line, float)
    far = _lengths(line)
    first = [np.interp(begin, far, line[:, k]) for k in range(line.shape[1])]
    return np.vstack([first, line[far > begin + 1e-9]])


def from_spot(now, told):
    """The part of a lock as it is seen that a drawn line speaks of: from where the line begins down to the tip."""
    now = np.asarray(now, float)
    begin = nearest(now, np.asarray(told, float)[0, :2]) if len(now) > 1 else 0
    return cut(now, min(begin, 0.9 * _lengths(now)[-1])) if len(now) > 1 else now


def to_spot(now, told):
    """The part of a lock down to where its drawn line ends: what goes on under other hair cannot be seen."""
    now = np.asarray(now, float)
    if len(now) < 2:
        return now
    far = _lengths(now)
    end = max(nearest(now, np.asarray(told, float)[-1, :2]), 0.1 * far[-1])
    last = [np.interp(end, far, now[:, k]) for k in range(now.shape[1])]
    return np.vstack([now[far < end - 1e-9], last])


def _whole(now, told, anchor):
    """The way from the ring that is held (`now[anchor]`) to the drawn tip. A line that begins higher up is cut there; one
    that begins further down takes over from the lock as it is."""
    here = now[anchor]
    held = _lengths(now)[anchor]
    begin = nearest(now, told[0, :2])
    if begin <= held + 1e-6:
        far = _lengths(told)
        return cut(told, min(nearest(told, here), 0.6 * far[-1]))[:, :2]
    far = _lengths(now)
    kept = now[(far >= held - 1e-9) & (far < begin - 0.05 * far[-1])]
    return np.vstack([kept, told[:, :2]]) if len(kept) else told[:, :2]


# ---------------------------------------------------------------- one lock
def _steps(now, anchor):
    """How far along its free part every ring is, as the picture shows it."""
    far = _lengths(now[anchor:])
    if far[-1] < 1e-9:
        raise ValueError("这一束在这个视图里只有一个点，换个视图画")
    return far / far[-1]


def _at(line, t):
    grid = np.linspace(0, 1, len(line))
    return np.stack([np.interp(t, grid, line[:, k]) for k in range(line.shape[1])], 1)


def _soft(values):
    """Without the jumps from one ring to the next; the ends stay."""
    v = np.asarray(values, float)
    for _ in range(2):
        if len(v) > 2:
            v = np.r_[v[0], (v[:-2] + 2 * v[1:-1] + v[2:]) / 4, v[-1]]
    return v


def _outside(line, floor, view, net):
    """Every place moved out of the skin: towards the eye, or away from it on the far side, so that the picture stays as
    it was; where the skin is seen from the side it has to go sideways."""
    out = line.copy()
    for _ in range(4):
        _, now, way = net.locate(out)
        short = floor - now
        bad = short > 1e-4
        if not bad.any():
            break
        face = way @ view.eye
        go = unit(
            np.sign(face)[:, None] * view.eye * np.abs(face)[:, None] + way * (1 - np.abs(face))[:, None]
        )
        out[bad] += (go * (short / np.maximum((go * way).sum(1), 0.3))[:, None])[bad]
    return out


def _middle(lock, anchor, lines, views, net, lead=""):
    """The new middle line: rings from `anchor` on go to the drawn lines. With it, how far it had to be kept out of the
    skin."""
    old = lock.middle
    names = list(lines)
    now = {k: views[k].pixels(old) for k in names}
    way = {k: _whole(now[k], np.asarray(lines[k], float), anchor) for k in names}
    # the view that shows the lock longest and broadest says where every ring goes
    broad = {k: 0.3 + np.abs(lock.across[anchor:] @ views[k].right).mean() for k in names}
    names.sort(key=lambda k: (k != lead, -_lengths(now[k][anchor:])[-1] / views[k].scale * broad[k]))
    lead = names[0]
    t = _steps(now[lead], anchor)
    if crosses(views, names):
        line, _ = in_space(None, views, {k: way[k] for k in names})
        new = _at(line, t)
        # as high and as far aside as the leading view has it
        view, told = views[lead], views[lead].plane(_at(even(way[lead], FINE), t))
        new = told + ((new - told) @ view.eye)[:, None] * view.eye
    else:
        view = views[lead]
        flat = view.plane(_at(even(way[lead], FINE), t))
        was = view.plane(now[lead][anchor:])
        deep = (old[anchor:] - MIDDLE) @ view.eye
        slide = np.zeros(len(t))
        for i, (a, b) in enumerate(zip(was, flat, strict=True)):
            behind = deep[i] < 0
            slide[i] = (net.meet(b, view.eye, behind) - net.meet(a, view.eye, behind)) @ view.eye
        most = 1.5 * np.linalg.norm(flat - was, axis=1)
        slide = np.clip(slide, -most, most)
        new = flat + ((deep + _soft(slide))[:, None]) * view.eye
    # it leaves the held ring without a jump
    new += (old[anchor] - new[0]) * (1 - smooth(t / FADE))[:, None]
    _, lift, _ = net.locate(old[anchor:])
    legal = _outside(new, np.minimum(lift, ROOM), view, net)
    legal[0] = old[anchor]
    kept = float(np.linalg.norm(legal - new, axis=1).max())
    return np.vstack([old[:anchor], legal]), t, kept


def _widths(lock, points, anchor, lines, views, t):
    """How much wider every ring has to get, from the widths in the lines; None if there are none."""
    found, sure = [], []
    for name, line in lines.items():
        line = np.asarray(line, float)
        if line.shape[1] < 3:
            continue
        view = views[name]
        told = _at(even(line, FINE), t)[:, 2] / view.scale
        flat = view.pixels(lock.middle)
        way = unit(np.gradient(flat, axis=0))
        size, seen = [], []
        for r in range(anchor, len(flat)):
            side = np.array([-way[r, 1], way[r, 0]])
            size.append(np.ptp((view.pixels(points[lock.ids[r]]) - flat[r]) @ side) / view.scale)
            seen.append(abs(float(lock.across[r] @ view.right)) + 0.05)
        ratio = np.clip(told / np.maximum(size, 1e-4), 0.2, 5)
        found.append(np.log(ratio))
        sure.append(np.array(seen) ** 2)
    if not found:
        return None
    log = (np.array(found) * sure).sum(0) / np.sum(sure, 0)
    log[-1] = 0  # the tip is a ring of its own small size
    return np.exp(np.r_[np.zeros(anchor), _soft(log) * smooth(t / FADE)])


def _ride(points, lock, anchor, middle, wide):
    """The rings turn with the line, never sheared; wider only across, and thinner when they get narrower."""
    a, b = np.gradient(lock.middle, axis=0), np.gradient(middle, axis=0)
    for r in range(anchor + 1, len(middle)):
        arm = points[lock.ids[r]] - lock.middle[r]
        if wide is not None:
            side = np.outer(arm @ lock.across[r], lock.across[r])
            arm = side * wide[r] + (arm - side) * min(1, wide[r])
        points[lock.ids[r]] = middle[r] + arm @ _turn(a[r], b[r]).T


def _follow(points, before, every, moved_by):
    """Neighbours that share an edge with a lock that moved above its fork: their other edge stays, what lies between goes
    along by its share, and below the shared part it runs out. `moved_by`: the points the drawn lines moved."""
    move = points - before
    for other in every:
        if all(int(v) in moved_by for v in other.ids[other.free - 1]) and other.name in moved_by.names:
            continue
        shared = [
            r
            for r, q in enumerate(other.ids)
            if any(int(v) in moved_by for v in q) and not all(int(v) in moved_by for v in q)
        ]
        if not shared:
            continue
        last, carry = max(shared), None
        for r, q in enumerate(other.ids):
            fade = 1.0
            at = (before[q] - other.middle[r]) @ other.across[r]
            t = (at - at.min()) / max(np.ptp(at), 1e-9)
            if r in shared:
                held = np.array([int(v) in moved_by for v in q])
                left, right = (
                    move[q[held & half]].mean(0) if (held & half).any() else np.zeros(3)
                    for half in (t < 0.5, t >= 0.5)
                )
                carry = left, right
            elif carry is None:
                continue
            elif r > last:
                fade = 1 - smooth((r - last) / 5)
            for v, u in zip(q, t, strict=True):
                if int(v) not in moved_by:
                    points[v] = before[v] + fade * ((1 - u) * carry[0] + u * carry[1])


class _Moved(set):
    """Points, and the locks they are of."""

    def __init__(self):
        super().__init__()
        self.names = set()


def anchor_of(lock, hold):
    """The last ring that stays where it is."""
    if hold is None or hold < 0:
        return lock.free - 1
    return int(np.clip(np.searchsorted(lock.s, hold, "right") - 1, 0, len(lock.s) - 3))


def run(meshes, table, points, views, net, amount=1.0):
    """{lock: entry} over {name: (V, F, .., meta)}: gives {name: V}, the locks that were found and what has to be said."""
    out = {k: np.array(v, float) for k, v in points.items()}
    done, said = [], []
    known = {n for x in meshes.values() for n in x[5]["name"]}
    said += [f"没有叫 {n} 的发束了" for n in table if n not in known]
    # what moves the sheet itself goes first, the free ends follow on it
    for upper in (True, False):
        for key, x in meshes.items():
            mine = [n for n in x[5]["name"] if n in table and (table[n].get("hold", -1) >= 0) == upper]
            if mine:
                told = {n: table[n] for n in mine}
                got = _together(out, key, x, _spread(x, told, out[key], views), views, net, amount, said)
                done += [n for n in mine if n in got]
    return out, done, said


def alone(x, lock, table):
    """Whether a line is of this one point only: it has no others, or one of them has a line of its own."""
    return any(i != lock and x[5]["name"][i] in table for i in points_of(x, lock))


def _spread(x, table, points, views):
    """A line drawn for a lock with several points is for all of them: each gets the line, set off by where it lies in the
    lock now."""
    out = {}
    for name, entry in table.items():
        lock = x[5]["name"].index(name)
        parts = points_of(x, lock)
        if len(parts) < 2 or alone(x, lock, table):
            out[name] = entry
            continue
        lines = {k: v for k, v in (entry.get("aim") or entry["seen"]).items() if k in views}
        if not lines:
            out[name] = entry
            continue
        for i in parts:
            mine = {}
            for k, told in lines.items():
                whole = lock_in(views[k], x, points, lock)
                part = lock_in(views[k], x, points, i, alone=True)[: len(whole)]
                whole = whole[: len(part)]
                fine, far = even(np.array(told, float), FINE), _lengths(whole)
                begin = min(nearest(whole, fine[0, :2]), 0.9 * far[-1])
                at, t = (far - begin) / (far[-1] - begin), np.linspace(0, 1, len(fine))
                for c in (0, 1):
                    fine[:, c] += np.interp(t, at, part[:, c] - whole[:, c])
                if fine.shape[1] > 2:
                    fine[:, 2] *= np.interp(t, at, part[:, 2] / np.maximum(whole[:, 2], 1e-6))
                mine[k] = fine
            out[x[5]["name"][i]] = {k: v for k, v in entry.items() if k != "aim"} | {"seen": mine}
    return out


def _together(out, key, x, table, views, net, amount, said):
    """All locks of one mesh at once: an edge two of them share goes where both want it, half way, and not to who comes
    last."""
    before, done = out[key].copy(), []
    every = operators.locks(key, x, before)
    total, many, moved = np.zeros_like(before), np.zeros(len(before)), _Moved()
    for lock in every:
        entry = table.get(lock.name)
        if entry is None:
            continue
        name = lock.name
        lines = {k: np.array(v, float) for k, v in (entry.get("aim") or entry["seen"]).items() if k in views}
        if not lines:
            said.append(f"{name}：画它的视图没有标定")
            continue
        anchor = anchor_of(lock, entry.get("hold", -1))
        if len(lock.middle) - anchor < 3:
            said.append(f"{name}：没有能动的一段")
            continue
        middle, t, kept = _middle(lock, anchor, lines, views, net, entry.get("lead", ""))
        if kept > 0.04 * HEAD:
            said.append(
                f"{name}：照几张图一起解会插进头里 {kept / HEAD:.0%} 头高，已挡在头外。图之间对不上，用 lead 指定哪张说了算"
            )
        middle = lock.middle + (middle - lock.middle) * amount
        wide = _widths(lock, before, anchor, lines, views, t)
        new = before.copy()
        _ride(new, lock, anchor, middle, wide if wide is None else wide**amount)
        mine = np.concatenate(lock.ids[anchor + 1 :])
        total[mine] += new[mine]
        many[mine] += 1
        moved |= set(mine.tolist())
        moved.names.add(name)
        done.append(name)
    at = many > 0
    out[key][at] = total[at] / many[at, None]
    if any(entry.get("hold", -1) >= 0 for entry in table.values()):
        _follow(out[key], before, every, moved)
    return done
