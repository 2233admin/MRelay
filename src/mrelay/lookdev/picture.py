# SPDX-License-Identifier: GPL-3.0-only
"""A reference picture against a render of ours, told in numbers and in words.

Two pictures seldom match pixel by pixel, so what is compared is what an eye compares: the colour of each
part, how large, how many and how long the spots of light are, which way reflections hang, how blotchy light
and dark surfaces are, and how strong, thin and broken the light lines are. Pure numpy, no bpy.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

WIDTH = 560  # both pictures are brought to this width first
# What two renders of the same scene may differ by in one cell before it counts. The same code run twice stays
# under 0.003, 0.9 and 1.06; the faintest part of the film look moves a cell by 0.010.
COLOR_MOVED, DETAIL_LOST, DETAIL_ADDED = 0.006, 0.8, 1.35
GRID = (6, 4)
SPOT = 0.03  # how much lighter than its surroundings a spot of light is, in OKLab lightness


def small(rgb: np.ndarray, width: int = WIDTH, height: int | None = None) -> np.ndarray:
    """Averages blocks of pixels down to that size. rgb: rows from the top, 0..1."""
    h, w = rgb.shape[:2]
    height = height or max(1, round(h * width / w))
    for axis, (have, want) in enumerate(((h, height), (w, width))):
        if have <= want:
            rgb = np.take(rgb, np.arange(want) * have // want, axis=axis)
            continue
        cuts = np.linspace(0, have, want + 1).astype(int)
        shape = [1] * rgb.ndim
        shape[axis] = want
        rgb = np.add.reduceat(rgb, cuts[:-1], axis=axis) / np.diff(cuts).reshape(shape)
    return rgb


def oklab(rgb: np.ndarray) -> np.ndarray:
    """OKLab of display sRGB."""
    rgb = np.clip(rgb, 0.0, 1.0)
    light = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    cone = light @ np.array(
        [
            [0.4122215, 0.2119035, 0.0883025],
            [0.5363325, 0.6806995, 0.2817188],
            [0.0514460, 0.1073970, 0.6299787],
        ]
    )
    return np.cbrt(cone) @ np.array(
        [
            [0.2104543, 1.9779985, 0.0259040],
            [0.7936178, -2.4285922, 0.7827718],
            [-0.0040720, 0.4505937, -0.8086758],
        ]
    )


def blur(a: np.ndarray, radius: float) -> np.ndarray:
    """Three box averages, close to a gaussian."""
    n = max(round(radius), 0)
    if n == 0:
        return a
    for axis in (0, 1) * 3:
        wide = np.pad(a, [(n + 1, n) if k == axis else (0, 0) for k in range(a.ndim)], mode="edge")
        total = np.cumsum(wide, axis=axis, dtype=np.float64)
        end = total.shape[axis]
        a = (
            np.take(total, range(2 * n + 1, end), axis) - np.take(total, range(0, end - 2 * n - 1), axis)
        ) / (2 * n + 1)
    return a


def _window(a: np.ndarray, n: int, pick) -> np.ndarray:
    for axis in (0, 1):
        wide = np.pad(a, [(n, n) if k == axis else (0, 0) for k in range(2)], mode="edge")
        a = pick(np.lib.stride_tricks.sliding_window_view(wide, 2 * n + 1, axis=axis), axis=-1)
    return a


def standing_out(light: np.ndarray, n: int) -> np.ndarray:
    """How much lighter than its surroundings: nothing broader than the window is left. Edges do not count."""
    return light - np.minimum(_window(_window(light, n, np.min), n, np.max), light)


def pieces(mask: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Rows and columns of each connected piece, eight neighbours."""
    runs, parent, before = [], [], []

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for y, row in enumerate(mask):
        edge = np.flatnonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))))
        now = []
        for a, b in zip(edge[::2], edge[1::2], strict=True):
            k = len(runs)
            runs.append((y, a, b))
            parent.append(k)
            now.append(k)
            for other in before:
                if runs[other][1] <= b and a <= runs[other][2]:
                    parent[root(other)] = root(k)
        before = now
    groups: dict[int, list] = {}
    for k, run in enumerate(runs):
        groups.setdefault(root(k), []).append(run)
    return [
        (
            np.concatenate([np.full(b - a, y) for y, a, b in group]),
            np.concatenate([np.arange(a, b) for _, a, b in group]),
        )
        for group in groups.values()
    ]


def _gauss(light: np.ndarray, sizes) -> list[np.ndarray]:
    """The picture softened by each size in pixels, its border carried on outwards."""
    pad = int(min(max(sizes) * 3, max(light.shape)))
    wide = np.pad(light, pad, mode="edge")
    waves = np.fft.rfft2(wide)
    fy, fx = np.fft.fftfreq(wide.shape[0])[:, None], np.fft.rfftfreq(wide.shape[1])[None]
    square = -2 * np.pi**2 * (fy**2 + fx**2)
    cut = slice(pad, pad + light.shape[0]), slice(pad, pad + light.shape[1])
    return [np.fft.irfft2(waves * np.exp(square * s * s), wide.shape)[cut] for s in sizes]


def spots(light: np.ndarray, keep: np.ndarray) -> list[dict]:
    """The spots of light that lie on a surface: place and size in parts of the width, how much taller than
    wide, how strong. Each is found at its own size. Edges and whole light things are no spots."""
    height, width = light.shape
    sizes = [width * 0.0035 * 1.3**k for k in range(11)]
    soft = _gauss(light, [*sizes, sizes[-1] * 1.3])
    rise = np.stack([(one - two) for one, two in pairwise(soft)])
    around = np.stack([_window(r, max(1, int(s * 0.7)), np.max) for r, s in zip(rise, sizes, strict=True)])
    found = []
    for k in range(len(sizes)):
        best = np.max(rise[max(k - 1, 0) : k + 2], axis=0)
        peak = (rise[k] >= around[k]) & (rise[k] >= best) & (rise[k] > SPOT * 0.16) & keep
        for y, x in np.argwhere(peak):
            size = sizes[k]
            step = max(1, round(size * 0.7))
            if not (step <= y < height - step and step <= x < width - step):
                continue
            r = rise[k]
            up = 2 * r[y, x] - r[y - step, x] - r[y + step, x]
            over = 2 * r[y, x] - r[y, x - step] - r[y, x + step]
            slant = (
                r[y + step, x + step] + r[y - step, x - step] - r[y + step, x - step] - r[y - step, x + step]
            ) / 4
            if up * over - slant**2 <= 0 or (up + over) ** 2 / (up * over - slant**2) > 9.0:
                continue  # a ridge or an edge
            turns = np.arange(16) * np.pi / 8
            reach = 2.6 * size
            ys = np.clip((y + reach * np.sin(turns)).round().astype(int), 0, height - 1)
            xs = np.clip((x + reach * np.cos(turns)).round().astype(int), 0, width - 1)
            drop = soft[0][y, x] - soft[0][ys, xs]
            if np.median(drop) < SPOT or np.percentile(drop, 65) > 0.22 or np.percentile(drop, 15) < 0.0:
                continue  # not on a surface, or no lighter than it
            found.append(
                {
                    "x": float(x / width),
                    "y": float(y / width),
                    "size": float(2.0 * size / width),
                    "tall": float(np.sqrt(max(over, 1e-9) / max(up, 1e-9))),
                    "strength": float(np.median(drop)),
                }
            )
    out: list[dict] = []
    for s in sorted(found, key=lambda s: -s["strength"] * s["size"] ** 0.5):
        if all(np.hypot(s["x"] - o["x"], s["y"] - o["y"]) > 0.6 * max(s["size"], o["size"]) for o in out):
            out.append(s)
    return out


def lines(light: np.ndarray, keep: np.ndarray) -> dict:
    """The thin light lines: how much of the picture, how strong, how long the pieces."""
    width = light.shape[1]
    rise = standing_out(light, 2) * keep
    thin = rise > 0.06
    parts = [max(np.ptp(y), np.ptp(x)) + 1 for y, x in pieces(thin) if len(y) >= 4]
    return {
        "share": float(thin.sum() / max(keep.sum(), 1)),
        "strength": float(rise[thin].mean()) if thin.any() else 0.0,
        "length": float(np.median(parts) / width) if parts else 0.0,
    }


def surfaces(light: np.ndarray, keep: np.ndarray) -> dict:
    """Blotches on light and on dark surfaces, away from every edge, and which way soft light runs there."""
    width = light.shape[1]
    broad = blur(light, width * 0.03)
    slope = np.hypot(*np.gradient(blur(light, 1)))
    plain = keep & (_window(slope, max(2, width // 140), np.max) < 0.035)
    middle = blur(light, width * 0.004) - blur(light, width * 0.02)
    soft = blur(light, width * 0.006) - blur(light, width * 0.05)
    down, over = np.gradient(soft)
    out: dict[str, float | None] = {}
    for name, part in (("light", plain & (broad >= 0.55)), ("dark", plain & (broad < 0.55))):
        enough = part.sum() > 0.01 * keep.sum()
        out[f"{name}_share"] = float(part.sum() / max(keep.sum(), 1))
        out[f"{name}_blotch"] = float(middle[part].std()) if enough else None
        energy = [(g[part] ** 2).sum() if enough else 0.0 for g in (over, down)]
        # 1: bands that stand upright, 0: bands that lie, a half: neither.
        out[f"{name}_upright"] = float(energy[0] / sum(energy)) if sum(energy) > 0 else None
    return out


def outlines(want: np.ndarray, have: np.ndarray, keep: np.ndarray) -> tuple[float, float, str]:
    """How much of the reference's outlines the render has in the same place, and the other way about, beyond
    what chance would give; and where most of them are missing."""
    reach = max(2, round(want.shape[1] * 0.006))
    slopes = [np.hypot(*np.gradient(blur(p, 1))) for p in (want, have)]
    # As many of each as there are strong ones in the reference, so that a darker picture is not at fault.
    share = min(max(float((slopes[0][keep] > 0.03).mean()), 0.02), 0.15)
    marks = [(p > max(np.quantile(p[keep], 1 - share), 1e-4)) & keep for p in slopes]
    out = []
    for one, two in (marks, marks[::-1]):
        near = _window(two, reach, np.max)
        by_chance = near[keep].mean()
        out.append(float((near[one].mean() - by_chance) / max(1 - by_chance, 1e-6)) if one.any() else 1.0)
    missing = marks[0] & ~_window(marks[1], reach, np.max).astype(bool)
    rows, columns = (np.linspace(0, n, k + 1).astype(int) for n, k in zip(missing.shape, (4, 6), strict=True))
    counts = [[missing[a:b, c:d].sum() for c, d in pairwise(columns)] for a, b in pairwise(rows)]
    row, column = np.unravel_index(np.argmax(counts), (4, 6))
    return out[0], out[1], f"第 {column + 1} 列第 {row + 1} 行"


def _place(x: float, y: float) -> str:
    row = "上" if y < 1 / 3 else "下" if y > 2 / 3 else ""
    side = "左" if x < 1 / 3 else "右" if x > 2 / 3 else ""
    return side + row or "中间"


def _colors(want, have, keep):
    """The mean colour of each cell, the worst first."""
    down, over = np.flatnonzero(keep.any(axis=1)), np.flatnonzero(keep.any(axis=0))
    rows = np.linspace(down[0], down[-1] + 1, GRID[1] + 1).astype(int)
    cols = np.linspace(over[0], over[-1] + 1, GRID[0] + 1).astype(int)
    out = []
    for j in range(GRID[1]):
        for i in range(GRID[0]):
            cell = slice(rows[j], rows[j + 1]), slice(cols[i], cols[i + 1])
            if keep[cell].mean() < 0.3:
                continue
            a, b = (p[cell][keep[cell]].mean(axis=0) for p in (want, have))
            d = b - a
            words = []
            if abs(d[0]) > 0.04:
                words.append("偏亮" if d[0] > 0 else "偏暗")
            if np.hypot(d[1], d[2]) > 0.02:
                names = ("红", "橙黄", "绿", "蓝")
                turn = int(np.round(np.arctan2(d[2], d[1]) / (np.pi / 2))) % 4
                words.append("偏" + names[turn])
            where = _place((i + 0.5) / GRID[0], (j + 0.5) / GRID[1])
            out.append({"cell": [i, j], "where": where, "off": float(np.linalg.norm(d)), "words": words})
    return sorted(out, key=lambda c: -c["off"])


def _busy(lightness: np.ndarray, tall: int, wide: int, cell: int) -> np.ndarray:
    """How much fine drawing each cell holds: what two small blurs differ by."""
    fine = np.abs(blur(lightness, 1.4) - blur(lightness, 2.8))
    return fine[: tall * cell, : wide * cell].reshape(tall, cell, wide, cell).mean(axis=(1, 3))


def detail(want: np.ndarray, have: np.ndarray, area=None, ignore=()) -> dict:
    """Where the reference is drawn finely and the render is bare. An average hides it: a noisy wall makes
    up for a blank slab. short: the share of finely drawn cells that hold less than half."""
    cell, width = 32, 1280
    height = max(cell, round(want.shape[0] * width / want.shape[1]))
    want, have = (oklab(small(p[..., :3].astype(np.float64), width, height))[..., 0] for p in (want, have))
    tall, wide = height // cell, width // cell
    keep = kept(height, width, area, ignore)[: tall * cell, : wide * cell]
    keep = keep.reshape(tall, cell, wide, cell).mean(axis=(1, 3)) > 0.9
    one, two = (_busy(p, tall, wide, cell) for p in (want, have))
    drawn = keep & (one > 0.006)
    if not drawn.any():
        return {"short": 0.0, "where": "", "bare": []}
    short = drawn & (two < 0.5 * one)
    # The emptiest patch of three by three cells, to say where to look first.
    lack = np.where(short, one - two, 0.0)
    patch = sum(np.roll(np.roll(np.pad(lack, 1), y, 0), x, 1) for y in (-1, 0, 1) for x in (-1, 0, 1))
    row, column = np.unravel_index(np.argmax(patch[1:-1, 1:-1]), lack.shape)
    bare = [[int(x), int(y)] for y, x in zip(*np.nonzero(short), strict=True)]
    where = f"({(column + 0.5) / wide:.2f}, {(row + 0.5) * cell / height:.2f})" if bare else ""
    return {"short": round(float(short.sum() / drawn.sum()), 3), "where": where, "bare": bare}


def changed(base: np.ndarray, have: np.ndarray) -> list[dict]:
    """What a render of the same scene has lost or shifted since the one kept. Both are the same size."""
    if base.shape != have.shape:
        raise ValueError(
            f"两张图大小不同：{base.shape[1]}x{base.shape[0]} 和 {have.shape[1]}x{have.shape[0]}"
        )
    cell = max(8, base.shape[1] // 40)
    tall, wide = base.shape[0] // cell, base.shape[1] // cell
    one, two = oklab(base[..., :3]), oklab(have[..., :3])

    def cells(p):
        return p[: tall * cell, : wide * cell].reshape(tall, cell, wide, cell, 3).mean(axis=(1, 3))

    off = np.linalg.norm(cells(one) - cells(two), axis=2)
    before, after = (_busy(p[..., 0], tall, wide, cell) for p in (one, two))
    floor = 0.003
    ratio = (after + floor) / (before + floor)
    found = []
    for what, bad, size in (
        ("颜色变了", off > COLOR_MOVED, off),
        ("细节少了", ratio < DETAIL_LOST, 1 - ratio),
        ("细节或噪点多了", ratio > DETAIL_ADDED, ratio - 1),
    ):
        if bad.any():
            row, column = np.unravel_index(np.argmax(np.where(bad, size, 0)), bad.shape)
            place = f"({(column + 0.5) / wide:.2f}, {(row + 0.5) / tall:.2f})"
            text = f"{what}：{int(bad.sum())} 格，占 {bad.mean():.1%}，最重在 {place}"
            found.append({"what": what, "cells": int(bad.sum()), "share": round(float(bad.mean()), 4),
                        "worst": round(float(size[row, column]), 3), "at": place, "text": text})  # fmt: skip
    return found


def kept(height: int, width: int, area=None, ignore=()) -> np.ndarray:
    """Which pixels count. ignore: boxes, or a picture that is light where nothing counts."""

    def box(x, y, w, h):
        rows = slice(int(y * height), int(np.ceil((y + h) * height)))
        return rows, slice(int(x * width), int(np.ceil((x + w) * width)))

    keep = np.ones((height, width), bool)
    if isinstance(ignore, np.ndarray):
        keep = small(ignore, width, height).mean(axis=2) < 0.5
    else:
        for one in ignore:
            keep[box(*one)] = False
    if area:
        inside = np.zeros_like(keep)
        inside[box(*area)] = True
        keep &= inside
    return keep


def compare(want: np.ndarray, have: np.ndarray, area=None, ignore=()) -> dict:
    """want: the reference, have: the render, both rows from the top, 0..1. area and the boxes to ignore are
    (x, y, width, height) in parts of the frame. Problems come worst first, each with both numbers."""
    fine = detail(want, have, area, ignore)
    height = max(1, round(want.shape[0] * WIDTH / want.shape[1]))
    want, have = (small(p[..., :3].astype(np.float64), WIDTH, height) for p in (want, have))
    keep = kept(height, WIDTH, area, ignore)
    if keep.sum() < 100:
        raise ValueError("要比较的区域太小，或者全被忽略了")
    a, b = oklab(want), oklab(have)
    problems = []

    def tell(weight, text, reference, ours):
        problems.append(
            {"weight": round(float(weight), 2), "text": text, "reference": reference, "ours": ours}
        )

    cells = _colors(a, b, keep)
    for c in cells[:4]:
        if c["words"]:
            col, row = c["cell"][0] + 1, c["cell"][1] + 1
            text = f"{c['where']}（第 {col} 列第 {row} 行）{'、'.join(c['words'])}"
            tell(c["off"] * 12, text, 0.0, round(c["off"], 3))

    first, second = spots(a[..., 0], keep), spots(b[..., 0], keep)
    pairs = []
    free = list(second)
    for s in first[:12]:
        near = [o for o in free if np.hypot(o["x"] - s["x"], o["y"] - s["y"]) < 0.05 + 0.5 * o["size"]]
        if near:
            best = min(near, key=lambda o: np.hypot(o["x"] - s["x"], o["y"] - s["y"]))
            free.remove(best)
            pairs.append((s, best))
    ratio = float(np.median([o["size"] / s["size"] for s, o in pairs])) if pairs else None
    if first and len(pairs) < 0.6 * min(len(first), 12):
        lost = min(len(first), 12)
        text = "参考里的光斑有一部分没对上：位置不对、太淡或没有"
        tell(1.0 + 0.5 * (1 - len(pairs) / lost), text, lost, len(pairs))
    wrong = []
    for s, o in pairs:
        grown, lit = o["size"] / s["size"], o["strength"] / s["strength"]
        words = []
        if not 0.7 < grown < 1.45:
            words.append(f"太{'大' if grown > 1 else '小'}（{grown:.1f} 倍）")
        if not 0.6 < lit < 1.7:
            words.append(f"太{'亮' if lit > 1 else '淡'}（{lit:.1f} 倍）")
        if words:
            text = f"({s['x']:.2f}, {s['y'] * WIDTH / height:.2f}) 处的光斑{'、'.join(words)}"
            wrong.append((abs(np.log2(grown)) + 0.7 * abs(np.log2(lit)), text, s, o))
    for weight, text, s, o in sorted(wrong, key=lambda w: -w[0])[:3]:
        tell(weight, text, *({k: round(p[k], 4) for k in ("size", "strength")} for p in (s, o)))

    held, meant, missed = outlines(a[..., 0], b[..., 0], keep)
    if held < 0.25:
        text = (
            f"轮廓只对上 {max(held, 0):.0%}：形状、位置或镜头和参考不同，{missed}缺得最多，先改这个再调材质"
        )
        tell(3 * (1 - max(held, 0)), text, 1.0, round(held, 2))

    if fine["short"] > 0.12:
        text = f"细节不够：参考里画得细的地方有 {fine['short']:.0%} 是空的，先看 {fine['where']}"
        tell(1 + 4 * fine["short"], text, 0.0, fine["short"])

    one, two = lines(a[..., 0], keep), lines(b[..., 0], keep)
    for name, more, less in (
        ("share", "细亮线太多", "细亮线太少"),
        ("length", "细亮线太连，缺断续", "细亮线太碎"),
    ):
        if one["share"] > 0.001 and two[name] > 0 and not 0.5 < two[name] / max(one[name], 1e-6) < 2.0:
            big = two[name] > one[name]
            tell(
                abs(np.log2(two[name] / one[name])) * 0.5,
                more if big else less,
                round(one[name], 4),
                round(two[name], 4),
            )

    here, there = surfaces(a[..., 0], keep), surfaces(b[..., 0], keep)
    for part, word in (("light", "亮面"), ("dark", "暗面")):
        s, o = here[f"{part}_blotch"], there[f"{part}_blotch"]
        if s and o and not 0.6 < o / s < 1.7:
            tell(
                abs(np.log2(o / s)) * 0.8,
                f"{word}{'斑驳太重' if o > s else '太平，缺水彩的深浅'}",
                round(s, 4),
                round(o, 4),
            )
        s, o = here[f"{part}_upright"], there[f"{part}_upright"]
        if s and o and abs(o - s) > 0.15:
            way = "反光该竖着往下拖，现在太横" if s > o else "反光竖条太重"
            tell(abs(o - s) * 4, f"{word}{way}", round(s, 2), round(o, 2))
    problems.sort(key=lambda p: -p["weight"])
    away = np.linalg.norm(a - b, axis=2)[keep]
    return {
        "color_off": round(float(away.mean()) * 100, 2),
        "cells_off": round(float(np.mean([c["off"] for c in cells])) * 100, 2) if cells else 0.0,
        "spots": {"reference": len(first), "ours": len(second), "matched": len(pairs), "size_ratio": ratio},
        "lines": {"reference": one, "ours": two},
        "detail": {"short": fine["short"], "where": fine["where"]},
        "outlines": {"held": round(held, 3), "meant": round(meant, 3), "missed": missed},
        "surfaces": {"reference": here, "ours": there},
        "problems": problems,
    }


def sheet(want: np.ndarray, have: np.ndarray, area=None, ignore=()) -> np.ndarray:
    """Reference, render and where the colours part, side by side; the last from black over red to yellow,
    striped where nothing was compared."""
    height = max(1, round(want.shape[0] * 960 / want.shape[1]))
    want, have = (small(p[..., :3].astype(np.float64), 960, height) for p in (want, have))
    off = np.clip(np.linalg.norm(oklab(blur(want, 3)) - oklab(blur(have, 3)), axis=2) / 0.3, 0, 1)[..., None]
    heat = np.clip(off * np.array([2.0, 1.4, 0.3]) - [0, 0.4, 0], 0, 1)
    y, x = np.mgrid[:height, :960]
    stripes = np.where((x + y) % 16 < 8, 0.35, 0.25)[..., None] * np.ones(3)
    heat = np.where(kept(height, 960, area, ignore)[..., None], heat, stripes)
    return np.concatenate([want, have, heat], axis=1)
