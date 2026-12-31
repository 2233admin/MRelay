# SPDX-License-Identifier: GPL-3.0-only
"""Everything known of one view, pixel upon pixel, in one OpenEXR: the drawing, where each pixel lies on the
figure, the part on top, every part whole with what is hidden of it, and the locks of the hair with how near
they are. Names, order and frame travel in the head of the file, so the file alone is enough.

Channels:
    R G B A             the drawing, linear light; A is the figure
    P.X P.Z / P.Y P.Z   where the pixel lies, Blender's axes, in heights of the figure (float)
    id.part             number of the part on top, 0 for none; the names are in the head
    <part>.R G B A      the part whole, linear light, also where another covers it
    line                the line drawing of what shows: 1 for an outline, below for lines within a part
    <part>.line         the same of the part whole, also where another covers it
    <hair>.lock         number of the lock, as in locks.json
    <hair>.near         how near it is within its part, 0 to 1, more is nearer
"""

from __future__ import annotations

import json

import numpy as np

from . import cards, exr, ink, palette, parcel, pixels, stack


def _half(v):
    return np.asarray(v).astype(np.float16)


def _spread(plane, box, shape):
    """`plane`, which covers `box` of the picture, on the grid of the picture; numbers stay whole."""
    left, top, right, low = box
    out = np.zeros(shape, np.float32)
    rows, columns = np.arange(shape[0]) + 0.5, np.arange(shape[1]) + 0.5
    y = np.floor((rows - top) / (low - top) * plane.shape[0]).astype(int)
    x = np.floor((columns - left) / (right - left) * plane.shape[1]).astype(int)
    down, across = (y >= 0) & (y < plane.shape[0]), (x >= 0) & (x < plane.shape[1])
    out[np.ix_(down, across)] = plane[np.ix_(y[down], x[across])]
    return out


def bound(sheet, there, parts, order, ids, at, side, hair=(), lines=()):
    """The bytes of the file. `parts`: {name: layer}, `order` their names, front first, `ids` {name: number},
    `at` the frame, `hair` {name: (lock, near, box in the picture)}, `lines` {name: rows of `ink.read`}."""
    shape = sheet.shape[:2]
    channels = {q: _half(exr.linear(sheet)[..., i]) for i, q in enumerate("RGB")} | {"A": _half(there)}
    rows, columns = np.mgrid[: shape[0], : shape[1]].astype(np.float32) + 0.5
    axis, way = cards.ACROSS.get(side, ("x", 1))
    if side != parcel.DETAIL:
        channels[f"P.{axis.upper()}"] = (way * (columns - at["middle"]) / at["high"]).astype(np.float32)
        channels["P.Z"] = ((at["ground"] - rows) / at["high"]).astype(np.float32)
    top = np.zeros(shape, np.float32)
    for name in reversed(order):
        layer = parts[name]
        kind, own = (name[:-2], name[-2:]) if name[-2:] in ("_L", "_R") else (name, "")
        inside = parts.get(f"{parcel.INSIDE[kind]}{own}") if kind in parcel.INSIDE else None
        shown = layer if inside is None else stack.within(layer, inside)
        top[shown[..., 3] > 0.5] = ids[name]
        colour = exr.linear(layer[..., :3]) * (layer[..., 3:] > 0)
        channels |= {f"{name}.{q}": _half(colour[..., i]) for i, q in enumerate("RGB")}
        channels[f"{name}.A"] = _half(layer[..., 3])
    channels["id.part"] = _half(top)
    if lines:
        seen = np.zeros(shape)
        for name in order:
            own = np.zeros(shape)
            for q in lines.get(name, ()):
                ink.laid(own, q["pixels"], ink.strength(q))
            channels[f"{name}.line"] = _half(own)
            seen = np.maximum(seen, own * pixels.grown(top == ids[name], 1))
        channels["line"] = _half(seen)
    for name, (lock, near, box) in dict(hair).items():
        whole = parts[name][..., 3] > 0.5
        channels[f"{name}.lock"] = _half(_spread(lock, box, shape) * whole)
        channels[f"{name}.near"] = _half(_spread(near, box, shape) * whole)
    told = {"side": side, "ids": {n: ids[n] for n in order}, "order": list(order), "frame": at}
    return exr.encode(channels, json.dumps(told, ensure_ascii=False))


class Sheaf:
    """A file of `bound`, to be asked."""

    def __init__(self, raw):
        self.channels, text = exr.decode(raw), exr.notes(raw)
        if not text or "id.part" not in self.channels:
            raise ValueError("不是素材包里的多通道图；要 vision.pack 打出来的 <视图>.exr")
        self.told = json.loads(text)
        self.order = self.told["order"]
        self.names = {v: k for k, v in self.told["ids"].items()}

    def _colour(self, name, y, x):
        v = np.array([float(self.channels[f"{name}{q}"][y, x]) for q in "RGB"])
        return palette.hexed(
            np.where(v <= 0.0031308, v * 12.92, 1.055 * np.maximum(v, 0) ** (1 / 2.4) - 0.055)
        )

    def at(self, x, y):
        """What lies at a pixel, from front to back, hidden parts too."""
        c = self.channels
        tall, wide = c["A"].shape
        if not (0 <= x < wide and 0 <= y < tall):
            raise ValueError(f"({x}, {y}) 在图外面；图宽 {wide} 高 {tall}")
        y, x = int(y), int(x)
        out = {"pixel": [x, y], "colour": self._colour("", y, x), "through": []}
        out["place"] = {q[2:].lower(): round(float(c[q][y, x]), 4) for q in sorted(c) if q.startswith("P.")}
        out["top"] = self.names.get(int(c["id.part"][y, x]))
        for name in self.order:
            if c[f"{name}.A"][y, x] > 0.5:
                row = {"part": name, "label": parcel.label(name), "colour": self._colour(f"{name}.", y, x)}
                if f"{name}.lock" in c and c[f"{name}.lock"][y, x]:
                    row["lock"] = int(c[f"{name}.lock"][y, x])
                    row["near"] = round(float(c[f"{name}.near"][y, x]), 3)
                out["through"].append(row)
        return out

    def outline(self, name, rows=12):
        """How wide a part is at so many heights, hidden places too: [[z, from, to, share that shows]]."""
        if name not in self.order:
            raise ValueError(f"这个视图没有 {name}；有 {'、'.join(self.order)}")
        there = self.channels[f"{name}.A"] > 0.5
        shown = self.channels["id.part"] == self.told["ids"][name]
        across = next((q for q in self.channels if q in ("P.X", "P.Y")), None)
        lines = np.nonzero(there.any(1))[0]
        if across is None or not len(lines):
            return []
        out = []
        for y in np.unique(np.linspace(lines[0], lines[-1], rows).round().astype(int)):
            x = np.nonzero(there[y])[0]
            if len(x):
                ends = sorted(float(self.channels[across][y, q]) for q in (x[0], x[-1]))
                seen = float((shown[y] & there[y]).sum() / len(x))
                level = float(self.channels["P.Z"][y, 0])
                out.append([*(round(q, 4) for q in (level, *ends)), round(seen, 2)])
        return out

    def locks(self, name, rows=8, least=0.002):
        """Every lock of a hair part as two edges, from its upper end down: {number: {"near", "share",
        "edges": [[z, left, right]]}}, in heights of the figure. Where a lock parts, the wider
        piece is followed."""
        if f"{name}.lock" not in self.channels:
            raise ValueError(f"{name} 没有分束")
        number, near = self.channels[f"{name}.lock"].astype(int), self.channels[f"{name}.near"]
        across = next(self.channels[q][0] for q in ("P.X", "P.Y") if q in self.channels)
        down = self.channels["P.Z"][:, 0]
        half = abs(float(across[1] - across[0])) / 2  # to the rim of the pixel, not its middle
        whole, out = (number > 0).sum(), {}
        for lock in np.unique(number[number > 0]):
            mine = number == lock
            if mine.sum() < least * whole:
                continue
            lines = np.nonzero(mine.any(1))[0]
            edges = []
            for y in np.unique(np.linspace(lines[0], lines[-1], rows).round().astype(int)):
                x = np.nonzero(mine[y])[0]
                if len(x):
                    run = max(np.split(x, np.nonzero(np.diff(x) > 1)[0] + 1), key=len)
                    ends = sorted(float(across[q]) for q in (run[0], run[-1]))
                    edges.append([round(q, 4) for q in (float(down[y]), ends[0] - half, ends[1] + half)])
            told = {"near": round(float(near[mine].mean()), 3), "share": round(float(mine.sum() / whole), 3)}
            out[int(lock)] = told | {"edges": edges}
        return out

    def drafted(self, name, shapes):
        """A plan laid on the drawing before anything is built. `shapes`: {lock: [[z, left, right]]}.
        (part of the drawn hair that is covered, part of the plan that lies outside of it, picture)."""
        there = self.channels[f"{name}.A"] > 0.5
        across = next(self.channels[q][0] for q in ("P.X", "P.Y") if q in self.channels)
        down = self.channels["P.Z"][:, 0]
        planned = np.zeros(there.shape, int)
        for i, edges in enumerate(shapes.values()):
            e = np.array(sorted(edges), float)
            if e.ndim != 2 or e.shape[1] != 3 or len(e) < 2:
                raise ValueError("每束至少两行 [高, 左, 右]")
            left, right = (np.interp(down, e[:, 0], e[:, q], np.nan, np.nan) for q in (1, 2))
            planned[(across >= left[:, None]) & (across <= right[:, None])] = i + 1
        covered = float((there & (planned > 0)).sum() / max(1, there.sum()))
        beyond = float((~there & (planned > 0)).sum() / max(1, (planned > 0).sum()))
        base = self._plain(f"{name}.") * there[..., None] + 0.93 * ~there[..., None]
        laid = np.where((planned > 0)[..., None], 0.45 * base + 0.55 * _colours(planned), base)
        laid[there & (planned == 0)] = (1, 0.1, 0.1)
        y, x = np.nonzero(there | (planned > 0))
        here = slice(max(0, y.min() - 8), y.max() + 9), slice(max(0, x.min() - 8), x.max() + 9)
        return covered, beyond, np.concatenate([base[here], laid[here]], 1)

    def _plain(self, name=""):
        v = np.dstack([self.channels[f"{name}{q}"] for q in "RGB"]).astype(float)
        return np.where(v <= 0.0031308, v * 12.92, 1.055 * np.maximum(v, 0) ** (1 / 2.4) - 0.055).clip(0, 1)

    def seen_at_once(self, lines=True):
        """Six pictures of the same view, each pixel in the same place: the drawing, the parts, the locks,
        the lines (how near the hair is in a file without lines), the drawing without its hair, the back
        hair."""
        c = self.channels
        shape = c["A"].shape
        ground = np.full((*shape, 3), 0.93)
        flat, locks, near, bare = (ground.copy() for _ in range(4))
        ids = c["id.part"].astype(int)
        flat = np.where((ids > 0)[..., None], _colours(ids), flat)
        hairs = [n for n in self.order if f"{n}.lock" in c]
        for i, name in enumerate(reversed(hairs)):
            mine = (c[f"{name}.lock"] > 0) & (ids == self.told["ids"][name])
            locks[mine] = _colours(c[f"{name}.lock"].astype(int) + 31 * i)[mine]
            near[mine] = c[f"{name}.near"][mine][:, None]
        for name in reversed([n for n in self.order if parcel.group(n) != "头发"]):
            a = c[f"{name}.A"].astype(float)[..., None]
            bare = self._plain(f"{name}.") * a + bare * (1 - a)
        inner = hairs[-1] if hairs else self.order[-1]
        a = c[f"{inner}.A"].astype(float)[..., None]
        whole = self._plain(f"{inner}.") * a + ground * (1 - a)
        if lines and "line" in c:
            near = np.repeat(1 - c["line"].astype(float)[..., None], 3, 2)
        return _tiled([self._plain(), flat, locks, near, bare, whole])

    def hair_at_once(self, wide=900):
        """The hair alone, large: the drawing, the locks, how near they are; and under them the head without
        hair, the hair farthest back whole, its locks whole. None where there is no hair."""
        c = self.channels
        hairs = [n for n in self.order if f"{n}.lock" in c]
        if not hairs:
            return None
        y, x = np.nonzero(np.any([c[f"{n}.A"] > 0.5 for n in hairs], 0))
        here = slice(max(0, y.min() - 8), y.max() + 9), slice(max(0, x.min() - 8), x.max() + 9)
        picture = self.seen_at_once(lines=False)
        tall, long = c["A"].shape
        cut = [picture[i * tall :][:tall, j * long :][:, :long][here] for i in (0, 1) for j in range(3)]
        last = c[f"{hairs[-1]}.lock"][here].astype(int)
        cut = [cut[0], cut[2], cut[3], cut[4], cut[5], np.where((last > 0)[..., None], _colours(last), 0.93)]
        k = wide / cut[0].shape[1]
        size = round(cut[0].shape[0] * k), wide
        full = np.ones((*cut[0].shape[:2], 1))
        return _tiled([stack.moved(np.dstack([q, full]), k, 0, 0, size)[..., :3].clip(0, 1) for q in cut])


def _tiled(six):
    return np.concatenate([np.concatenate(six[i : i + 3], 1) for i in (0, 3)], 0)


def _colours(numbers):
    """A colour for each number, far from that of its neighbours."""
    turn = (numbers * 0.61803) % 1.0
    light = 0.62 + 0.3 * ((numbers * 0.37) % 1.0)
    wave = [np.cos(2 * np.pi * (turn - q / 3)) for q in range(3)]
    return np.dstack([np.clip(light * (0.68 + 0.42 * q), 0, 1) for q in wave])
