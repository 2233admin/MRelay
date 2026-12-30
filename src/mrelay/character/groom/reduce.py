# SPDX-License-Identifier: GPL-3.0-only
"""All hair as one mesh with fewer faces, for handing it on. The hair it is made from stays as it is.

Whole rings and whole columns of a lock go, the ones that are missed least first, so that what is left is still made of
four-sided faces running down the lock. The root and the tip always stay.
"""

from __future__ import annotations

import heapq

import numpy as np


def grid(x, lock):
    """The points of a lock as rows of rings: (rings, columns) of point numbers, and is the ring closed. None if it has forks
    or holes; then nothing is taken from it."""
    faces = np.array([f for f, w in zip(x[1], x[5]["face"], strict=True) if w == lock and len(f) == 4])
    if len(faces) != sum(w == lock for w in x[5]["face"]) or not x[5]["lines"][lock]:
        return None
    ring = np.asarray(x[5]["at"])[:, 2]
    down, side = {}, {}
    for f in faces.tolist():
        for a, b in zip(f, f[1:] + f[:1], strict=True):
            if ring[a] == ring[b]:
                side.setdefault(a, set()).add(b)
                side.setdefault(b, set()).add(a)
            elif abs(ring[a] - ring[b]) == 1:
                a, b = (a, b) if ring[a] < ring[b] else (b, a)
                if down.setdefault(a, b) != b:
                    return None
            else:
                return None
    points = np.unique(faces)
    top = [v for v in points.tolist() if ring[v] == ring[points].min()]
    ends = [v for v in top if len(side.get(v, ())) == 1]
    if len(ends) not in (0, 2) or any(len(side.get(v, ())) > 2 for v in top):
        return None
    row = [min(ends or top)]
    while len(row) < len(top):
        on = [v for v in sorted(side[row[-1]]) if v not in row]
        if not on:
            return None
        row.append(on[0])
    rows = [row]
    while all(v in down for v in rows[-1]):
        rows.append([down[v] for v in rows[-1]])
    out = np.array(rows)
    if len(np.unique(out)) != len(points) or out.size != len(points):
        return None
    return out, not ends


def _to_triangle(p, a, b, c):
    """The distance of points to triangles, one each."""

    def edge(a, b):
        way = b - a
        t = np.clip(((p - a) * way).sum(1) / ((way**2).sum(1) + 1e-18), 0, 1)
        return np.linalg.norm(p - a - t[:, None] * way, axis=1)

    normal = np.cross(b - a, c - a)
    size = np.linalg.norm(normal, axis=1)
    over = np.all([(np.cross(w - v, p - v) * normal).sum(1) >= 0 for v, w in ((a, b), (b, c), (c, a))], 0)
    flat = np.abs(((p - a) * normal).sum(1)) / (size + 1e-18)
    return np.where(over & (size > 1e-12), flat, np.minimum(np.minimum(edge(a, b), edge(b, c)), edge(c, a)))


class _Lock:
    def __init__(self, points, closed, tips):
        self.p, self.closed, self.tips = points, closed, tips
        self.rings, self.columns = list(range(len(points))), list(range(points.shape[1]))
        self.stamp = 0
        self.lost = {"ring": 0.0, "column": 0.0}

    def faces(self, rings=0, columns=0):
        return (len(self.rings) - 1 - rings) * (len(self.columns) - columns - (not self.closed))

    @staticmethod
    def _off(p, a, b, between):
        """How far the lines in between lie from the straight way from line a to line b."""
        if not len(between):
            return 0.0
        way = p[b] - p[a]
        q = p[between] - p[a]
        t = np.clip((q * way).sum(2) / ((way**2).sum(1) + 1e-18), 0, 1)
        return float(np.linalg.norm(q - t[..., None] * way, axis=2).max())

    def best(self):
        """(loss, "ring" or "column", which, how far off by itself) of what is missed least. A point may lose its ring and its
        column: each way is measured on all points there were, and both together are the loss."""
        out = []

        def add(off, kind, i):
            both = max(off, self.lost[kind]) + self.lost["column" if kind == "ring" else "ring"]
            out.append((both, kind, i, off))

        if len(self.rings) > 3:
            p = self.p
            for i in range(1, len(self.rings) - 1):
                a, b = self.rings[i - 1], self.rings[i + 1]
                add(self._off(p, a, b, np.arange(a + 1, b)), "ring", i)
        n, many = len(self.columns), self.p.shape[1]
        if n > (3 if self.closed else 2):
            p = np.swapaxes(self.p, 0, 1)
            for i in range(n) if self.closed else range(1, n - 1):
                a, b = self.columns[i - 1], self.columns[(i + 1) % n]
                between = np.arange(a + 1, b if b > a else b + many) % many
                add(self._off(p, a, b, between), "column", i)
        return min(out) if out else None

    def all(self):
        """Every line is there again."""
        self.rings, self.columns = list(range(len(self.p))), list(range(self.p.shape[1]))
        self.lost = {"ring": 0.0, "column": 0.0}

    def real(self):
        """How far any point there was lies from the faces that are left, whichever way these are cut into triangles."""
        n, many = self.p.shape[:2]
        columns = [*self.columns, self.columns[0] + many] if self.closed else self.columns
        r, c = (q.ravel() for q in np.meshgrid(np.arange(n), columns[0] + np.arange(many), indexing="ij"))
        i = np.clip(np.searchsorted(self.rings, r, "right") - 1, 0, len(self.rings) - 2)
        j = np.clip(np.searchsorted(columns, c, "right") - 1, 0, len(columns) - 2)
        rings, columns = np.array(self.rings), np.array(columns)
        a, b, d, e = (
            self.p[rings[i + k], columns[j + m] % many] for k, m in ((0, 0), (1, 0), (0, 1), (1, 1))
        )
        p = self.p[r, c % many]
        one = np.minimum(_to_triangle(p, a, b, e), _to_triangle(p, a, e, d))
        return float(np.maximum(one, np.minimum(_to_triangle(p, a, b, d), _to_triangle(p, b, e, d))).max())

    def drop(self, kind, i, off):
        self.lost[kind] = max(self.lost[kind], off)
        (self.rings if kind == "ring" else self.columns).pop(i)
        self.stamp += 1


def reduce(meshes, faces=0, loss=0.01):
    """{name: mesh} -> points, faces, lock and object of every face, and a report.

    `faces`: go on until no more than so many are left. Without it: as long as nothing moves by more than `loss`."""
    locks, whole, total = [], [], 0
    for k, x in meshes.items():
        points = np.asarray(x[0], float)
        for i in range(len(x[5]["name"])):
            found = grid(x, i)
            if found:
                locks.append((k, i, _Lock(points[found[0]], found[1], np.isin(found[0], x[4]))))
                total += locks[-1][2].faces()
            else:
                mine = [f for f, w in zip(x[1], x[5]["face"], strict=True) if w == i]
                whole.append((k, i, points, mine))
                total += len(mine)
    before = total
    heap = [(b[0], n, 0, *b[1:]) for n, (*_, q) in enumerate(locks) if (b := q.best())] if faces else []
    heapq.heapify(heap)
    while heap and total > faces:
        _, n, stamp, kind, i, off = heapq.heappop(heap)
        q = locks[n][2]
        if stamp != q.stamp:
            continue
        total -= q.faces()
        q.drop(kind, i, off)
        total += q.faces()
        if b := q.best():
            heapq.heappush(heap, (b[0], n, q.stamp, *b[1:]))
    for *_, q in () if faces else locks:
        most = loss
        while True:
            while (b := q.best()) and b[0] <= most:
                q.drop(*b[1:])
            if (off := q.real()) <= loss:
                break
            most *= 0.9 * loss / off  # faces that got twisted lie off by more than their lines
            q.all()
    worst = max((q.real() for *_, q in locks), default=0.0)
    out, quads, lock, owner, tips, count = [], [], [], [], [], 0
    names = []
    for k, i, q in locks:
        p = q.p[np.ix_(q.rings, q.columns)]
        ids = count + np.arange(p.shape[0] * p.shape[1]).reshape(p.shape[:2])
        nxt = np.roll(ids, -1, 1) if q.closed else ids[:, 1:]
        here = ids if q.closed else ids[:, :-1]
        new = np.stack([here[:-1], here[1:], nxt[1:], nxt[:-1]], -1).reshape(-1, 4).tolist()
        out.append(p.reshape(-1, 3))
        tips += ids[q.tips[np.ix_(q.rings, q.columns)]].tolist()
        count += len(out[-1])
        quads += map(tuple, new)
        lock += [len(names)] * len(new)
        owner += [k] * len(new)
        names.append(meshes[k][5]["name"][i])
    for k, i, points, mine in whole:
        used = np.unique(np.concatenate([np.array(f) for f in mine])) if mine else np.zeros(0, int)
        new = {int(v): count + n for n, v in enumerate(used)}
        out.append(points[used])
        tips += [new[v] for v in meshes[k][4] if v in new]
        count += len(used)
        quads += [tuple(new[v] for v in f) for f in mine]
        lock += [len(names)] * len(mine)
        owner += [k] * len(mine)
        names.append(meshes[k][5]["name"][i])
    report = {"before": before, "after": len(quads), "loss": worst, "names": names, "tips": tips}
    return np.concatenate(out), quads, lock, owner, report
