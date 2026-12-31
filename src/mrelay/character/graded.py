# SPDX-License-Identifier: GPL-3.0-only
"""Grade a clothing pattern from the body it was drawn for to another one.

What a pattern drafts from its size card follows the card by itself. The rest is plain metres: how long a cuff is, how
high a collar hangs, where a line runs on a piece. Each of those belongs to a place on the body, and grows by as much as
the two cards differ there. Nothing here knows the name of a piece.
"""

from __future__ import annotations

import copy

import numpy as np

from ..tailor import pattern as cloth

NEEDED = ("bust", "waist", "hip", "back length", "front length", "waist height", "hip depth", "bust drop")
SMALL = 0.05  # metres: a band, a cuff, a collar keeps its height


class Grade:
    def __init__(self, was, now, ease=0.0):
        missing = [k for k in NEEDED if not (was.get(k) and now.get(k))]
        if missing:
            raise ValueError(f"尺寸卡里缺 {'、'.join(missing)}：版型的 size 要写它原来那具身体的尺寸")
        self.was, self.now, self.ease = was, now, ease
        rungs = []
        for s in (was, now):
            hip = s["waist height"] - s["hip depth"]
            bust = s["waist height"] + s["back length"] - s["bust drop"]
            rungs.append((0.0, hip, s["waist height"], bust, s["waist height"] + s["back length"]))
        self.levels, self.goes = (np.array(r) for r in rungs)
        around = [(s["hip"], s["waist"] + ease, s["bust"], self._neck(s)) for s in (was, now)]
        self.around = np.array(around[1]) / np.array(around[0])

    @staticmethod
    def _neck(size):
        return size.get("neck") or size["bust"] / 12 + 0.21  # a neck grows a twelfth as fast as the bust

    def ratio(self, name):
        a, b = self.was.get(name), self.now.get(name)
        return b / a if a and b else self.now["bust"] / self.was["bust"]

    def height(self, z):
        """Where a level of the old body lies on the new one."""
        top = self.goes[-1] + z - self.levels[-1]
        return float(np.interp(z, self.levels, self.goes)) if z <= self.levels[-1] else float(top)

    def at(self, place):
        """(ratio around, ratio along) at a place of the body."""
        axis, at = str(place.get("axis", "body")), place.get("at", place.get("z", self.levels[2]))
        if axis.startswith("arm"):
            whole = self.was.get("arm length", 0.5)
            part = np.clip((at / whole - 0.2) / 0.7, 0, 1)
            around = (1 - part) * self.ratio("upper arm") + part * self.ratio("wrist")
            return float(around), self.ratio("arm length")
        if axis.startswith("neck"):
            return float(self.around[3]), self.ratio("back length")
        if axis.startswith("leg"):
            return float(self.around[0]), float(self.goes[1] / self.levels[1])
        around = float(np.interp(at, self.levels[1:], self.around))
        return around, self.ratio("front length") if at > self.levels[2] else float(
            self.goes[1] / self.levels[1]
        )

    def placed(self, place):
        out = dict(place)
        for k in ("at", "z"):
            if k in out:
                arm = str(out.get("axis", "")).startswith("arm")
                out[k] = out[k] * self.ratio("arm length") if arm else self.height(out[k])
        return out


def _grown(points, wide, high):
    """The same nest of [x, y] pairs, stretched; an edge told as text or by a kind stays."""
    if isinstance(points, dict):
        return {k: _grown(v, wide, high) for k, v in points.items()}
    if isinstance(points, list):
        if len(points) == 2 and all(isinstance(v, int | float) for v in points):
            return [points[0] * wide, points[1] * high]
        return [_grown(v, wide, high) for v in points]
    return points


def _meets(told):
    """{piece with a shape of its own: (its length, the length it is sewn to)} along its seams to drafted pieces."""
    plan, out = cloth.Pattern(told), {}
    own = {
        n for told_as in told["pieces"] if "shape" in told["pieces"][told_as] for n in _names(plan, told_as)
    }
    for (a, b), (x, y) in zip(plan.seams, plan.seam_lengths(), strict=True):
        for me, other, mine, theirs in ((a, b, x, y), (b, a, y, x)):
            if me[0] in own and other[0] not in own and mine > 0:
                was = out.get((me[0], me[1]), (0.0, 0.0))
                out[me[0], me[1]] = was[0] + mine, was[1] + theirs
    return out


def _names(plan, told):
    head, star, tail = told.partition("*")
    return [n for n in plan.outline if n == told or (star and n.startswith(head) and n.endswith(tail))]


def _widened(piece, by):
    shape = piece["shape"]
    for k in ("long", "top", "inner"):
        if isinstance(shape.get(k), int | float):
            shape[k] *= by
    if "edges" in shape:
        shape["edges"] = _grown(shape["edges"], by, by if piece["place"].get("kind") == "cone" else 1.0)
    if "lines" in piece:
        piece["lines"] = _grown(piece["lines"], by, 1.0)


def _follow_seams(was, now):
    """The drafted pieces share the waist out anew between front and back, so what hangs on them follows its seam."""
    before, after = _meets(was), _meets(now)
    plan = cloth.Pattern(now)
    for told, piece in now["pieces"].items():
        mine = [k for k in after if k in before and k[0] in _names(plan, told)]
        if not piece.get("shape") or not mine:
            continue
        tried = copy.deepcopy(now)
        _widened(tried["pieces"][told], 1.05)
        wider = _meets(tried)
        across = [k for k in mine if wider[k][0] > 1.03 * after[k][0]]  # not the sides, which only hang
        if across:
            by = [after[k][1] / after[k][0] * before[k][0] / before[k][1] for k in across]
            _widened(piece, float(np.mean(by)))


def graded(pattern, size):
    """The pattern for a body of another `size`, a new one."""
    out = copy.deepcopy(pattern)
    was = pattern.get("size")
    if not was:
        raise ValueError("版型里没有 size，不知道它原来是给谁做的；先写上那具身体的 tailor.measure 结果")
    size = {k: float(v) for k, v in size.items()}
    first = next((s for s in pattern.get("draft", []) if "waist ease" in s), {})
    grade = Grade(was, size, float(first.get("waist ease", 0.0)))
    out["size"] = {k: size.get(k, v) for k, v in was.items()}
    cut = (size["bust"] / was["bust"], grade.ratio("front length"))  # for the pieces that are drafted
    scale = {}
    for name, piece in out.get("pieces", {}).items():
        place, shape = piece.get("place", {}), piece.get("shape")
        wide, high = grade.at(place) if shape or place else cut
        if shape:
            if place.get("kind") == "cone" and "edges" in shape:
                high = wide  # laid round a cone, its curves must stay curves
            for k in ("long", "top", "inner"):
                if isinstance(shape.get(k), int | float):
                    shape[k] *= wide
            if shape.get("high", 0) > SMALL:
                shape["high"] *= high
            elif "high" in shape:
                high = 1.0
            if "edges" in shape:
                shape["edges"] = _grown(shape["edges"], wide, high)
        if place:
            piece["place"] = grade.placed(place)
        if "lines" in piece:
            piece["lines"] = _grown(piece["lines"], wide, high)
        scale[name] = wide, high

    def of(name):
        for told, both in scale.items():
            if told == name or ("*" in told and name.startswith(told.split("*")[0])):
                return both
        return cut

    for frill in out.get("frills", {}).values():
        wide = min(of(str(on).split(".")[0])[0] for on in frill["on"])
        if "waves" in frill:
            frill["waves"] = max(3, round(frill["waves"] * wide))
        frill["high"] *= wide
    for bow in out.get("bows", {}).values():
        if "z" in bow:
            bow["z"] = grade.height(bow["z"])
    for told in out.get("trims", []):
        if "at" in told and "on" in told:
            told["at"] = _grown(told["at"], *of(told["on"]))
    for told in out.get("tacks", []):
        told[1] = _grown(told[1], *of(told[0]))
    _follow_seams(pattern, out)
    return out
