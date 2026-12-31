# SPDX-License-Identifier: GPL-3.0-only
"""How well a mesh is wired: numbers that part a mesh one can pose, paint and sell from one that only looks right.

NumPy only. What to look for (one volume with a shared row where a lock forks, two volumes with a buried start where it
only lies over another, a budget of faces before the first face) follows the Anime Character AI Guide by toyxyz,
https://github.com/toyxyz/Anime-Character-AI-Guide, CC BY 4.0, put into measures here.
"""

from __future__ import annotations

import numpy as np

FLAT = 2.0  # degrees: an edge that turns less than this shapes nothing
# Where finished work ends and trouble begins. Measured on 2026-12-31: a hand-made hairstyle, a game character and the CC0
# MakeHuman body have 2 to 16 % flat edges, at most 12 % of the hair inside other hair; a head built of dense tubes 99 and 40 %.
LIMITS = {"flat": 0.3, "buried": 0.2, "fan": 16, "rings": 3}


def islands(count, edges):
    """A number for every point: points of one connected piece share it."""
    root = np.arange(count)
    while len(edges):
        low = np.minimum(root[edges[:, 0]], root[edges[:, 1]])
        new = root.copy()
        np.minimum.at(new, edges[:, 0], low)
        np.minimum.at(new, edges[:, 1], low)
        new = new[new]
        if (new == root).all():
            break
        root = new
    return root


class Wires:
    """A mesh as arrays: points, the corner list, and where each face starts in it and how many corners it has."""

    def __init__(self, points, corners, start, total):
        self.points = np.asarray(points, float)
        self.corners, start = np.asarray(corners, int), np.asarray(start, int)
        self.total = np.asarray(total, int)
        n = len(self.points)
        self.face = np.repeat(np.arange(len(start)), self.total)
        self.next = np.arange(len(self.corners)) + 1
        self.next[start + self.total - 1] = start
        a, b = self.corners, self.corners[self.next]
        key = np.minimum(a, b) * n + np.maximum(a, b)
        found, self.edge, self.uses = np.unique(key, return_inverse=True, return_counts=True)
        self.edges = np.stack([found // n, found % n], 1)
        self.fan = np.bincount(self.edges.ravel(), minlength=n)
        rim = np.zeros(n, bool)
        rim[self.edges[self.uses != 2].ravel()] = True
        self.inner = (self.fan > 0) & ~rim
        order = np.argsort(self.edge, kind="stable")
        first = np.r_[0, np.cumsum(self.uses)[:-1]].astype(int)
        two = self.uses == 2
        self.pair = np.stack([order[first[two]], order[first[two] + 1]], 1)  # both corners of an edge

    def turns(self):
        """How far the surface turns at every edge with two faces, in degrees."""
        p, q = self.points[self.corners], self.points[self.corners[self.next]]
        normal = np.zeros((len(self.total), 3))
        np.add.at(normal, self.face, np.cross(p - self.points[0], q - self.points[0]))
        normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-20)[:, None]
        one, two = normal[self.face[self.pair[:, 0]]], normal[self.face[self.pair[:, 1]]]
        return np.degrees(np.arccos(np.clip((one * two).sum(1), -1, 1)))

    def rings(self):
        """Closed edge loops that go straight on through points where four edges meet.

        Each as (middle, width, edges, width of the piece it is on)."""
        # the corner across an edge, and with it the edge opposite at a point of four
        other = np.full(len(self.corners), -1)
        other[self.pair[:, 0]], other[self.pair[:, 1]] = self.pair[:, 1], self.pair[:, 0]
        good = self.inner & (self.fan == 4)
        before = np.empty_like(self.next)
        before[self.next] = np.arange(len(self.next))
        # corner c walks its edge from corners[c] to the next point; straight on is: next corner, across, next corner
        across = other[self.next]
        onward = np.where(across >= 0, self.next[across], -1)
        ends = self.corners[self.next]
        same = np.where(across >= 0, self.corners[self.next[across]] == ends, False)
        onward = np.where(good[ends] & same, onward, -1)
        root = islands(len(self.points), self.edges)
        low, high = np.full((len(root), 3), np.inf), np.full((len(root), 3), -np.inf)
        np.minimum.at(low, root, self.points)
        np.maximum.at(high, root, self.points)
        seen, out = np.zeros(len(self.edges), bool), []
        for c in range(len(self.corners)):
            if seen[self.edge[c]]:
                continue
            path, at = [], c
            while at >= 0 and not seen[self.edge[at]]:
                seen[self.edge[at]] = True
                path.append(at)
                at = onward[at]
            if at == c and len(path) > 2:
                p = self.points[self.corners[path]]
                r = root[self.corners[path[0]]]
                out.append(
                    (p.mean(0), float(np.ptp(p, axis=0).max()), len(path), float((high[r] - low[r]).max()))
                )
        return out


def around(rings, place, across):
    """How many rings of the skin lie around a place and are no wider than `across`.

    A ball in the socket has rings of its own, and the end of a dense ball sends rings past everything near it: neither
    lets a lid close. So the ring has to be on a piece clearly wider than itself and has to have the place in its middle.
    """
    place = np.asarray(place, float)
    return sum(
        bool(w <= across and span > 1.5 * across and np.linalg.norm(m - place) < w / 4)
        for m, w, _, span in rings
    )


def measure(wires):
    turn = wires.turns()
    p, q = wires.corners[wires.pair[:, 0]], wires.corners[wires.pair[:, 1]]
    inner = wires.fan[wires.inner]
    root = islands(len(wires.points), wires.edges)
    return {
        "faces": len(wires.total),
        "pieces": len(np.unique(root[wires.fan > 0])),
        "quads": round(float((wires.total == 4).mean()), 4),
        "flat": round(float((turn < FLAT).mean()), 4) if len(turn) else 0.0,
        "poles": round(float((inner != 4).mean()), 4) if len(inner) else 0.0,
        "fan": int(inner.max()) if len(inner) else 0,
        "torn": int((wires.uses > 2).sum()),
        "open": int((wires.uses == 1).sum()),
        "flipped": int((p == q).sum()),
    }


def faults(told, most=0):
    """What to put right, worst first, each with what to do about it."""
    out = []
    if most and told["faces"] > most:
        out.append(f"面数 {told['faces']}，超过定好的 {most}：先回到低模，形状对了再加密")
    if told["torn"]:
        out.append(f"{told['torn']} 条边连着三个以上的面：里面藏着多余的面，删掉")
    if told["flipped"]:
        out.append(f"{told['flipped']} 条边两侧的面朝向相反：重算法线朝向")
    if told["flat"] > LIMITS["flat"]:
        out.append(f"{told['flat']:.0%} 的边几乎不转弯，面白白加密了：减到转弯的地方才有线")
    if told["fan"] >= LIMITS["fan"]:
        out.append(f"有一个点挤了 {told['fan']} 条线：别从球或圆锥收口，改成四边面的端头")
    if told.get("buried", 0) > LIMITS["buried"]:
        out.append(
            f"{told['buried']:.0%} 的面埋在别的块里，{told['crossings']} 对互相插着："
            "真分叉的共用一排点焊成一张网，只是压着的前后拉开、把根藏到上一层下面"
        )
    for name, n in (told.get("rings") or {}).items():
        if n < LIMITS["rings"]:
            out.append(f"{name} 周围只有 {n} 圈环线，做不了表情：换成有环线的素体来改，不要从球捏")
    return out
