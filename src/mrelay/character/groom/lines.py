# SPDX-License-Identifier: GPL-3.0-only
"""The drawn lines of the hair against the relief of the model: `groom.lines`.

A drawn line stands for a step or a crease. So only those of the model count, read from its depth and the way its surface
faces; that two locks have different names or colours counts for nothing. Lines lie close together in hair, so some always
meet by luck: what a shifted copy of the model meets is taken off."""

from __future__ import annotations

import json

import numpy as np

from ...core.ops import REGISTRY, Operation, Param, Result
from ...vision import closer
from . import look, store, views

SIDE = 0.95  # half the side of the picture in heads
HEAD = 517  # pixels of a head, whatever the size of the drawing: all lengths below are such pixels
NEAR = 5  # a line of the model this near to a drawn one is the same line
STEP = 2.0  # how far a step in depth has to be to throw a line
CREASE = 0.5  # how much the surface has to turn from one pixel to the next (difference of the normals)
SHIFTS = (23, -23, 37, -37)  # far enough to be another place, near enough to be the same kind of hair
LONG = 40  # a drawn line shorter than this is not worth a word
WAYS = 12


def near(mask, r):
    """Every pixel within `r` of the mask."""
    out, wide = np.zeros(mask.shape, bool), mask.shape[1]
    total = np.pad(np.cumsum(mask, 1, dtype=np.int32), ((0, 0), (1, 0)))
    at = np.arange(wide)
    for dy in range(-min(r, len(mask) - 1), min(r, len(mask) - 1) + 1):
        half = int((r * r + r - dy * dy) ** 0.5)
        row = total[:, np.minimum(at + half + 1, wide)] > total[:, np.maximum(at - half, 0)]
        if dy >= 0:
            out[dy:] |= row[: len(row) - dy]
        else:
            out[:dy] |= row[-dy:]
    return out


def _soft(a, times):
    for _ in range(times):
        for axis in (0, 1):
            a = (np.roll(a, 1, axis) + 2 * a + np.roll(a, -1, axis)) / 4
    return a


def ways(a):
    """Which of 12 ways a line runs, at every pixel."""
    down, right = np.gradient(_soft(np.asarray(a, float), 2))
    xx, yy, xy = _soft(right * right, 4), _soft(down * down, 4), _soft(right * down, 4)
    return np.floor(np.arctan2(2 * xy, xx - yy) / (2 * np.pi) * WAYS + 0.5).astype(int) % WAYS


def relief(depth, normal):
    """Where the model has a step or a crease. Depth in pixels; a slope, however steep, is neither."""
    d = np.where(np.isfinite(depth), depth, -1e4)
    seen, out = np.isfinite(depth), np.zeros(depth.shape, bool)
    for axis in (0, 1):
        one, two = np.roll(d, 1, axis), np.roll(d, -1, axis)
        step = np.abs(one - 2 * d + two) > STEP
        turn = np.linalg.norm(normal - np.roll(normal, 1, axis), axis=-1) > CREASE
        out |= step | (turn & seen & np.roll(seen, 1, axis))
    out[[0, -1]], out[:, [0, -1]] = False, False
    return out


def _reach(line, way):
    """For every way: the pixels near a line that runs about that way."""
    return np.stack(
        [near(line & np.isin(way, [(k - 1) % WAYS, k, (k + 1) % WAYS]), NEAR) for k in range(WAYS)]
    )


def _runs(mask):
    """Connected pixels of a mask, a list of (row, column) for each."""
    left = {(int(y), int(x)) for y, x in np.argwhere(mask)}
    while left:
        pile, run = [left.pop()], []
        while pile:
            y, x = pile.pop()
            run.append((y, x))
            for q in ((y + a, x + b) for a in (-1, 0, 1) for b in (-1, 0, 1)):
                if q in left:
                    left.remove(q)
                    pile.append(q)
        yield np.array(run)


def held(ink, hair, model):
    """One view. `ink`: how much of a line every pixel of the drawing is; `hair`: where the drawing is hair; `model`: its
    relief. {"score": 0 is luck and 1 every line, "found", "luck", "noise", "stray": share of the model's own lines drawn
    nowhere}, the pixels met, the ones missing and the strays."""
    drawn = (ink > 0.6) & hair
    if drawn.sum() < LONG:
        raise ValueError("图里的头发上几乎没有线：看看 groom.views 的标定和 colours 取的颜色对不对")
    whole, edge = hair.shape, max(SHIFTS) + 3 * NEAR
    rows, columns = (np.flatnonzero(hair.any(k)) for k in (1, 0))
    part = tuple(slice(max(q[0] - edge, 0), q[-1] + edge) for q in (rows, columns))
    ink, hair, model, drawn = ink[part], hair[part], model[part], drawn[part]
    faint = ink > 0.35
    way, course = ways(ink), ways(model)

    reach = _reach(model, course)
    y, x = np.nonzero(drawn)

    def meets(down, right):
        return reach[way[y, x], (y - down) % hair.shape[0], (x - right) % hair.shape[1]]

    met = np.zeros(hair.shape, bool)
    met[y, x] = meets(0, 0)
    found, luck = float(met.sum() / len(y)), float(np.mean([meets(0, v).mean() for v in SHIFTS]))
    shaken = [found] + [meets(*v).mean() for v in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    own = model & hair
    stray = own & ~np.take_along_axis(_reach(faint, way), course[None], 0)[0]
    said = {
        "score": round((found - luck) / (1 - luck), 3),
        "found": round(found, 3),
        "luck": round(luck, 3),
        "noise": round(float(np.ptp(shaken) / (1 - luck)), 3),
        "stray": round(float(stray.sum() / max(own.sum(), 1)), 3),
    }
    out = np.zeros((3, *whole), bool)
    out[(slice(None), *part)] = met, drawn & ~near(met, 2), stray
    return said, *out


def _course(run):
    """Five points along a run of pixels, as (column, row)."""
    k = int(np.ptp(run[:, 0]) < np.ptp(run[:, 1]))
    out = []
    for v in np.linspace(run[:, k].min(), run[:, k].max(), 5):
        out.append(
            run[np.abs(run[:, k] - v) <= 2].mean(0)[::-1] if (np.abs(run[:, k] - v) <= 2).any() else None
        )
    return np.array([p for p in out if p is not None])


def _lines(context, values):
    from . import live

    scene = context.scene
    seen, colours = look._calibrated(scene)
    if not colours:
        raise ValueError("先在 groom.views 里用 colours 告诉我头发和皮肤的颜色在哪")
    skip = json.loads(values["skip"]) if values["skip"] else {}
    if odd := [n for n in skip if n not in seen]:
        raise ValueError(f"skip 里没有这张图：{'、'.join(odd)}；有：{'、'.join(seen)}")
    names = look.unheld(scene, list(seen))
    points, triangles, _, _, _, cell = look._things(context, live.frame(scene, []), True)
    sheets = {v.path: look._sheet(v.path) for v in seen.values()}
    table, least = look._samples(colours, seen, sheets)
    half, size = SIDE * store.HEAD, round(2 * SIDE * HEAD)
    box, pictures, out, missing = [-half, -half, half, half], [], {}, []
    for name in names:
        view = seen[name]
        _, depth, normal = views.render(points, triangles, cell, view, box, size)
        paper = views.crop(sheets[view.path], view, box, size, views.between(view, seen.values()))
        hair = near(look._classes(paper, table, least) == 1, 3)
        hair = ~near(~hair, 5)
        fit = size / (2 * half * view.scale)  # pixels here to a pixel of the drawing
        corner = np.array([view.x, view.y]) - half * view.scale
        for spot in skip.get(name, []):
            ends = (np.reshape(np.asarray(spot, float), (2, 2)) - corner) * fit
            left, top, right, low = np.clip(ends, 0, size).astype(int).ravel()
            hair[top:low, left:right] = False
        out[name], met, lost, stray = held(closer.strokes(paper), hair, relief(depth, normal))
        picture = np.repeat(paper.mean(-1, keepdims=True) * 0.45 + 0.5, 3, -1)
        picture[near(stray, 1)], picture[near(met, 1)] = (1, 0.6, 0.1), (0, 0.55, 0.1)
        for run in _runs(lost):
            long = float(np.hypot(*np.ptp(run, axis=0)))
            if long < LONG:
                continue
            picture[run[:, 0], run[:, 1]] = (0.9, 0, 0)
            where = (_course(run) / fit + corner).round().astype(int).tolist()
            missing.append({"view": name, "long": round(long / HEAD, 3), "at": where})
        pictures.append(picture)
    missing.sort(key=lambda q: -q["long"])
    told = {"views": out, "missing": missing[: values["most"]], "picture": look._picture(np.hstack(pictures))}
    worst = min(out, key=lambda n: out[n]["score"])
    text = "；".join(f"{n} {v['score']:.2f}（误差 {v['noise']:.2f}）" for n, v in out.items())
    text += (
        f"。0 是瞎碰，1 是每条都有。先改 {worst}；画里有、模型没有的长线 {len(missing)} 条，看 missing 和图"
    )
    return Result(True, text, told)


REGISTRY.add(
    Operation(
        id="groom.lines",
        label="对画里的线",
        description="Are the locks where the drawing has them? Every hair line of the drawing is looked for in the relief of "
        "the model, steps and creases only: names and colours of locks do not count. `score` has luck taken off, `noise` is how "
        "much it moves when nothing changed, `missing` lists the long drawn lines the model lacks, in pixels of the drawing, "
        "`picture` shows met (green), missing (red) and the model's own lines drawn nowhere (orange). Needs groom.views with "
        "colours. Reads only.",
        params=(
            Param(
                "skip",
                "str",
                'JSON：颜色像头发但不是头发的范围，原图像素 {"front": [[左, 上, 右, 下], ...]}',
                default="",
            ),
            Param("most", "int", "最多列几条缺的线", default=20, min=0, max=200),
        ),
        run=_lines,
        effect="writes_files",
    )
)
