# SPDX-License-Identifier: GPL-3.0-only
"""A second look at how near everything is. One and the same eye, a small depth model, looks at the drawing and at the hair
painted like the drawing, from the same camera. It is wrong about both in nearly the same way, so only the difference
counts; and since the true depth of the hair is known, that difference can be told in shares of a head."""

from __future__ import annotations

import numpy as np

from ...core.ops import REGISTRY, Operation, Param, Result
from ...vision import eye
from . import look, store, views
from .sheet import lock_of

SIDE, PIXELS = 0.95, 640  # half the side of the picture in heads; its size
LEAST = 0.004  # of all pixels: what one sees less of has no depth of its own
TELL = 3.0  # hundredths of a head from which on it is worth a word; below it the eye itself is not sure


def _line(x, y):
    """(a, b) of y = a x + b, with what lies far off hardly counted."""
    weight, both = np.ones(len(x)), np.c_[x, np.ones(len(x))]
    for _ in range(12):
        k = np.linalg.lstsq(both * weight[:, None], y * weight, rcond=None)[0]
        weight = 1 / np.sqrt(np.maximum(np.abs(both @ k - y), 0.02))
    return k


def nearer(drawn, model, true, both):
    """How much nearer the drawing looks than the model, and how far the eye is off about the model itself, both in the
    units of `true`, the depth the model really has. `both`: where drawing and model show something; the scale of either
    guess comes from there."""
    scale, begin = _line(model[both], true[both])
    a, b = _line(drawn[both], model[both])
    return (a * drawn + b - model) * scale, scale * model + begin - np.where(both, true, 0)


def pictures(context, names=()):
    """{view: (drawing, hair painted like it, lock of every pixel by its number, true depth, where the drawing is hair, where
    it is not paper)} and the names of the locks."""
    seen, colours = look._calibrated(context.scene)
    if not colours:
        raise ValueError("先在 groom.views 里用 colours 告诉我头发和皮肤的颜色在哪")
    if wrong := [n for n in names if n not in seen]:
        raise ValueError(f"没有 {'、'.join(wrong)} 这张图；有：{'、'.join(seen)}")
    free = look.unheld(context.scene, list(seen))
    if shut := [n for n in names if n not in free]:
        raise ValueError(f"{'、'.join(shut)} 是留出来验收的，这里不给看")
    names = names or free
    from . import live

    where = live.frame(context.scene, [])
    points, tri, owner, locks, _, cell = look._things(context, where, True)
    sheets = {v.path: look._sheet(v.path) for v in seen.values()}
    table, least = look._samples(colours, seen, sheets)
    hair, skin = (table[k][np.argsort(table[k].sum(1))[len(table[k]) // 2]] for k in (1, 2))
    paint = np.array([skin, 0.35 * skin, hair, (1, 1, 1)])
    owns = np.zeros(cell.max() + 1, int)
    owns[cell] = owner
    half = SIDE * store.HEAD
    box, out = [-half, -half, half, half], {}
    for name in names:
        view = seen[name]
        cells, depth, normal = views.render(points, tri, cell, view, box, PIXELS)
        who = np.where(cells >= 0, owns[cells], -1)
        rgb = paint[np.where(who < 0, 3, np.minimum(who, look.HAIR))]
        lit = normal @ (0.75 * view.eye + [0, 0, 0.66])
        rgb = rgb * np.where(who < 0, 1, np.where(lit < 0.35, 0.8, 1))[..., None]
        rgb[views.edges(who, np.where(np.isfinite(depth), 0, depth))] *= 0.45
        paper = views.crop(sheets[view.path], view, box, PIXELS, views.between(view, seen.values()))
        kind = look._classes(paper, table, least)
        # `render` tells depth in its own pixels; from here on it is shares of a head
        out[name] = paper, rgb, who, depth * 2 * SIDE / PIXELS, kind == 1, kind != 3
    return out, locks


def compare(shown, locks, asked):
    """[{"lock", "view", "nearer", "give_or_take"}] in hundredths of a head, the farthest off first, and the maps of the
    differences. How deep the model is, is known, so for every lock the eye tells itself how far it can be trusted."""
    rows, maps = [], {}
    whole = {}
    for i, n in enumerate(locks[look.HAIR :], look.HAIR):
        whole.setdefault(lock_of(n), []).append(i)
    for name, (_, _, who, depth, hair, ink) in shown.items():
        both = (who >= 0) & ink
        if both.sum() < LEAST * who.size:
            continue
        off, wrong = (100 * q for q in nearer(asked[f"{name}_drawn"], asked[f"{name}_model"], depth, both))
        maps[name] = np.where((who >= look.HAIR) & hair, off, 0)
        for lock, ids in whole.items():
            on = np.isin(who, ids) & hair
            if on.sum() > LEAST * who.size:
                near, blind = float(np.median(off[on])), abs(float(np.median(wrong[on])))
                rows.append(
                    {"lock": lock, "view": name, "nearer": round(near, 1), "give_or_take": round(blind, 1)}
                )
    return sorted(rows, key=lambda r: -abs(r["nearer"])), maps


def _grey(p, on):
    low, high = np.percentile(p[on], [2, 98]) if on.any() else (0, 1)
    return np.repeat(np.where(on, ((p - low) / max(high - low, 1e-9)).clip(0, 1), 1)[..., None], 3, 2)


def _depth(context, values):
    from . import author

    shown, locks = pictures(context, author._names(values.get("views") or ""))
    if len(locks) <= look.HAIR:
        raise ValueError("场景里还没有头发")
    given = {f"{n}_{k}": p for n, q in shown.items() for k, p in zip(("drawn", "model"), q, strict=False)}
    asked = eye.ask(given)
    rows, maps = compare(shown, locks, asked)
    if not maps:
        raise ValueError("原画和模型没有重叠的地方，没法比：先用 groom.views 重新标定")
    board = []
    for name, off in maps.items():
        paper, rgb, who, _, _, ink = shown[name]
        far = (off / 12).clip(-1, 1)[..., None]
        shade = 1 - np.maximum(far, 0) * [0, 1, 1] - np.maximum(-far, 0) * [1, 0.6, 0]
        both = (asked[f"{name}_drawn"], ink), (asked[f"{name}_model"], who >= 0)
        board.append(look._row([q[::2, ::2] for q in (paper, rgb, *(_grey(*b) for b in both), shade)]))
    big = [r for r in rows if abs(r["nearer"]) > max(TELL, r["give_or_take"])]
    said = [
        f"{r['lock']} 在 {r['view']} 图上原画看着比模型{'靠前' if r['nearer'] > 0 else '靠后'} {abs(r['nearer']):.0f}% 头高"
        f"（误差 {r['give_or_take']:.0f}）"
        for r in big[:8]
    ]
    text = "；".join(said) or "前后没有看得准的差别"
    return Result(
        True,
        f"{text}。图上每行是：原画、模型、原画的深度、模型的深度、差别（红是原画更靠前，蓝是更靠后）",
        {"locks": rows, "picture": look._picture(np.concatenate(board))},
    )


REGISTRY.add(
    Operation(
        id="groom.depth",
        label="深度对照",
        description="用 ONNX 深度模型看原画和现在的头发，同一个机位，说出每束该往前还是往后多少。"
        "轮廓对上了、深浅拿不准时用。它每次先拿模型考自己，误差比差别大的不说；小束正对着图前后挪它看不出来，那种看侧面图。后台跑，不开窗口",
        params=(Param("views", "str", "只看哪几张图，逗号隔开；空着就全看"),),
        run=_depth,
        undo=False,
        effect="writes_files",
    )
)
