# SPDX-License-Identifier: GPL-3.0-only
"""What was marked on the drawing, lock by lock, turned into what the steps of `block` ask for.

A mark is a region (the outline of a lock as one sees it) or a stroke (its middle), in one view, in pixels. A person draws
them, or an agent, or a program that cuts the picture up. Out of them come
  - the line of every lock with its widths, for `groom.bend`;
  - the ring of locks round the head, for `groom.cap`: from which angle to which one, and how long;
  - where the gaps between two neighbours begin, for `groom.cut`;
  - the thin ones, which are no locks of their own but come out of a big one, for `groom.open`.
They are kept in the scene; a step takes them when it is given the word "marks".
"""

from __future__ import annotations

import json
from itertools import pairwise

import numpy as np

from ...core.ops import REGISTRY, Operation, Param, Result, project_path
from . import author, look, store, views
from .guide import Guide, unit

KEY = "mrelay_groom_marks"
WORD = "marks"
SMALL = 0.1  # thinner than this share of a head: a lock that comes out of another one
EMPTY = 45  # degrees nobody marked: from there on a lock of its own fills them
FULL = 40  # and that one is no wider than this


def _runs(polygon, level):
    """[(from, to)] where the outline is cut at second coordinate `level`, from left to right."""
    a, b = polygon, np.roll(polygon, -1, 0)
    on = (a[:, 1] <= level) != (b[:, 1] <= level)
    t = (level - a[on, 1]) / (b[on, 1] - a[on, 1])
    x = np.sort(a[on, 0] + (b[on, 0] - a[on, 0]) * t)
    return list(zip(x[::2], x[1::2], strict=False))


def line_of(polygon, thin, many=7):
    """The middle of an outline from its root to its point, [x, y, width], measured across the way it goes."""
    p = np.asarray(polygon, float)
    low, high = p[:, 1].min(), p[:, 1].max()
    root = p[p[:, 1] <= low + 0.03 * (high - low)].mean(0)
    down = np.maximum(p[:, 1] - root[1], 0) + 0.3 * np.abs(
        p[:, 0] - root[0]
    )  # the point hangs, it does not stick out
    way = unit(p[down.argmax()] - root)
    side = np.array([way[1], -way[0]])
    q = np.stack([(p - root) @ side, (p - root) @ way], 1)
    out, last = [], None
    for level in np.linspace(q[:, 1].min(), q[:, 1].max(), many + 2)[1:-1]:
        runs = _runs(q, level)
        if not runs:
            continue
        if last is None:
            a, b = max(runs, key=lambda r: r[1] - r[0])
        else:
            a, b = min(runs, key=lambda r: abs((r[0] + r[1]) / 2 - last))
        last = (a + b) / 2
        out.append([*(root + side * last + way * level), b - a])
    end = q[q[:, 1] >= q[:, 1].max() - 0.01 * np.ptp(q[:, 1])].mean(0)
    out = np.array([*out, [*(root + side * end[0] + way * end[1]), thin]])
    out[:, 2] = np.maximum(out[:, 2], thin)
    return out


def widths(stroke, region):
    """A stroke with the widths of the outline it lies in, by how far along both are."""
    s = views.even(np.asarray(stroke, float)[:, :2], 9)
    t = np.linspace(0, 1, len(s))
    if region is None:
        return s
    r = views.even(region, 40)
    near = np.linalg.norm(r[None, :, :2] - s[[0, -1], None], axis=2).argmin(1) / 39
    return np.c_[s, np.interp(near[0] + t * (near[1] - near[0]), np.linspace(0, 1, 40), r[:, 2])]


def load(data, sides, names, seen):
    """The file as it is -> {lock: {view: outline}}, {lock: {view: line}} in the names used here."""
    regions, strokes = {}, {}
    for kind, least, into in (("regions", 3, regions), ("strokes", 2, strokes)):
        for one in data.get(kind) or []:
            try:
                name, view = str(one["name"]), str(one["view"])
                p = np.array(one["pts"], float)
                if p.ndim != 2 or p.shape[1] < 2 or len(p) < least or not np.isfinite(p).all():
                    raise ValueError
            except (KeyError, TypeError, ValueError):
                raise ValueError(
                    '标注写成 {"regions": [{"name": "刘海中", "view": "front", "pts": [[x, y], ...]}], "strokes": [...]}'
                    "，圈至少三个点，线至少两个点"
                ) from None
            view = sides.get(view, view)
            if view not in seen:
                raise ValueError(
                    f"标注里有 {view} 这张图，但没标定过；有：{'、'.join(seen)}。名字不同就写 views 对上"
                )
            name = names.get(name, name)
            if name:  # an empty name leaves it out
                into.setdefault(name, {})[view] = p[:, :2]
    if not regions and not strokes:
        raise ValueError("标注里一束都没有")
    lines = {}
    for name in dict.fromkeys([*regions, *strokes]):
        for view in dict.fromkeys([*regions.get(name, {}), *strokes.get(name, {})]):
            thin = 0.012 * seen[view].scale * store.HEAD
            outline, stroke = regions.get(name, {}).get(view), strokes.get(name, {}).get(view)
            line = line_of(outline, thin) if outline is not None else None
            lines.setdefault(name, {})[view] = widths(stroke, line) if stroke is not None else line
    return regions, lines


# ---------------------------------------------------------------- how the locks lie round the head
def _spans(regions, seen):
    """{lock: (from, to, how squarely its view looks at it, the view)} in degrees, out of the view that shows it best."""
    chin, out = {k: v.y + 0.5 * store.HEAD * v.scale for k, v in seen.items()}, {}
    for view in {v for q in regions.values() for v in q}:
        eye, inside = seen[view], {n: q[view] for n, q in regions.items() if view in q}
        top = min(p[:, 1].min() for p in inside.values())
        levels = np.linspace(top, chin[view], 26)[1:-1]
        cut = {n: [_runs(p, y) for y in levels] for n, p in inside.items()}
        least = 0.4 * store.HEAD * eye.scale
        for name, rows in cut.items():
            found = []
            for k, runs in enumerate(rows):
                if not runs or levels[k] < top + 0.2 * (chin[view] - top):  # at the crown all of them meet
                    continue
                every = [x - eye.x for q in cut.values() for r in q[k] for x in r]
                right, left = max(max(every), least), max(-min(every), least)
                a, b = runs[0][0] - eye.x, runs[-1][1] - eye.x
                found.append(
                    [np.degrees(np.arcsin(np.clip(x / (right if x > 0 else left), -1, 1))) for x in (a, b)]
                )
            if not found:
                continue
            a, b = np.median(found, 0)
            good = float(np.cos(np.radians((a + b) / 2)) * (b - a) ** 0.5)
            if name not in out or good > out[name][2]:
                out[name] = (a + eye.turn, b + eye.turn, good, view)
    return out


def ring(spans, long, reach=None):
    """Locks one after another round the whole head: borders in the middle of small gaps, new locks in the big ones.
    `reach`: (from, to) in degrees -> how long the drawn hair is there."""
    order = sorted(spans, key=lambda n: (spans[n][0] + spans[n][1]) / 2 % 360)
    rows = []
    for name, after in zip(order, [*order[1:], order[0]], strict=True):
        a, b = spans[name][:2]
        rows.append([name, a, b])
        gap = (spans[after][0] - b + 60) % 360 - 60 if len(order) > 1 else 360 - (b - a)
        if gap > EMPTY:
            many = int(np.ceil(gap / FULL))
            for k in range(many):
                rows.append(["", b + gap * k / many, b + gap * (k + 1) / many])
    begin, last = rows[0][1], 0.0
    for r in rows:  # one turn, from the first lock on
        wide = r[2] - r[1]
        r[1] = last + (r[1] - begin - last + 60) % 360 - 60
        r[2] = last = r[1] + wide
    edges = [(p[2] + q[1]) / 2 for p, q in pairwise(rows)]
    last = (rows[-1][2] + rows[0][1] + 360) / 2
    edges = [last - 360, *edges, last]
    for k in range(1, len(edges) - 1):  # no lock is narrower than a few degrees
        edges[k] = min(max(edges[k], edges[k - 1] + 6), last - 6 * (len(edges) - 1 - k))
    edges = [round(e + begin, 1) for e in edges]
    turn = 360 if edges[0] >= 180 else 0
    out, extra = {}, 0
    for k, (name, *_) in enumerate(rows):
        a, b = round(edges[k] - turn, 1), round(edges[k + 1] - turn, 1)
        size = long.get(name)
        if not name:
            extra += 1
            name = f"补{extra}"
            size = (reach and reach(a, b)) or max(long[n] for n in order)
        out[name] = [a, b, round(size, 2)]
    return out


def flow(seen, hair, top):
    """What the drawing says about hair nobody marked: (from, to) in degrees -> how long it is, in heads, and where its
    middle runs in the view that looks there: every row of the drawn hair is shared out by the angles, so that the locks fan
    out as the outline does. `hair`: {view: where the drawing has the colour of the hair}."""

    def there(a, b):
        middle = (a + b) / 2
        name = min(hair, key=lambda n: abs((seen[n].turn - middle + 180) % 360 - 180))
        view, on = seen[name], hair[name]
        size, crown = store.HEAD * view.scale, view.pixels([0, 0, top])[1]
        x0, x1 = (max(int(view.x - 0.75 * size), 0), min(int(view.x + 0.75 * size), on.shape[1]))
        one, two = (0.5 + 0.5 * np.sin(np.radians(v - view.turn)) for v in (a, b))
        rows = []
        for y in range(max(int(crown), 0), len(on)):
            across = np.nonzero(on[y, x0:x1])[0] + x0
            if len(across) < 0.15 * size:  # laces and trimmings of the same colour
                continue
            left, right = np.percentile(across, [1, 99])
            mine = left + one * (right - left), left + two * (right - left)
            share = on[y, int(mine[0]) : int(mine[1]) + 1].mean()
            rows.append([sum(mine) / 2, y, mine[1] - mine[0], share])
        rows = np.array(rows)
        # down to where most of it is no hair any more: a bow in between does not end it, a skirt far under it is none
        if len(rows) < 20:
            return 0.0, name, None
        good = np.nonzero(np.convolve(rows[:, 3], np.ones(9) / 9, "same") > 0.5)[0]
        if not len(good):
            return 0.0, name, None
        gap = np.nonzero(np.diff(good) > 0.8 * size)[0]
        last = good[gap[0]] if len(gap) else good[-1]
        rows = rows[: max(last, 20) + 1]
        line = rows[np.linspace(0.18 * len(rows), len(rows) - 1, 40).astype(int), :3]
        for k in (0, 2):
            line[:, k] = np.convolve(np.pad(line[:, k], 4, "edge"), np.ones(9) / 9, "valid")
        line = line[np.linspace(0, 39, 7).astype(int)]
        line[:, 2] *= np.clip((1 - np.linspace(0, 1, 7)) / 0.45, 0, 1) ** 0.7  # hair comes to a point
        line[-1, 2] = 0.012 * size
        return float((rows[-1, 1] - crown) / size), name, line

    return there


def gaps(order, regions, seen, top):
    """{"one|next": {view: pixel}}: where the gap between two neighbours begins, seen from below."""
    out = {}
    for one, two in zip(order, [*order[1:], order[0]], strict=True):
        both = [v for v in regions.get(one, {}) if v in regions.get(two, {})]
        if not both:
            out[f"{one}|{two}"] = 0.55
            continue
        view = both[0]
        a, b = regions[one][view], regions[two][view]
        low, high = max(a[:, 1].min(), b[:, 1].min()), min(a[:, 1].max(), b[:, 1].max())
        if high <= low:
            out[f"{one}|{two}"] = 0.4
            continue
        # apart, or one over the other: either way they are two locks there. They part at least in the last third of the
        # shorter one, or neither could come to a point, and the upper third stays one surface.
        crown, near = seen[view].pixels([0, 0, top])[1], 0.015 * store.HEAD * seen[view].scale
        y = high - 0.35 * (high - crown)
        for level in np.linspace(high, crown + 0.35 * (high - crown), 40)[1:]:
            left, right = _runs(a, level), _runs(b, level)
            if left and right and abs(right[0][0] - left[-1][1]) < near:
                break
            y = min(y, level)
        left, right = _runs(a, y), _runs(b, y)
        spot = [q[k][e] for q, k, e in ((left, -1, 1), (right, 0, 0)) if q] or [seen[view].x]
        spot = [round(float(np.mean(spot)), 1), round(float(y), 1)]
        out[f"{one}|{two}"] = {view: spot}
    return out


def like_hair(rgb, table, least):
    """Where the drawing has the colour of the hair, in the shade as well: the same tint, only darker."""

    def tint(p):
        high, low = p.max(-1), p.min(-1)
        wheel = np.exp(2j * np.pi * np.array([0, 1, 2]) / 3)
        return np.angle(p @ wheel), (high - low) / np.maximum(high, 1e-6), high

    same = look._classes(rgb, table, least) == 1
    turn, strong, _ = tint(table[1])
    if strong.min() < 0.25:  # black, grey or white hair has no tint
        return same
    far, full, light = tint(rgb)
    off = np.min([np.abs(np.angle(np.exp(1j * (far - t)))) for t in turn], 0)
    return same | (off < 0.3) & (full > 0.7 * strong.min()) & (light > 0.3)


def _inside(p, spot):
    return any(a <= spot[0] <= b for a, b in _runs(p, spot[1]))


def agree(lines, spans, seen, skin):
    """Leave out views that do not go with the one that shows a lock best: a drawing is not a model, and a lock seen from
    the side is often drawn as if she had turned her head only half way. Gives what was left out and why."""
    said = []
    for name, told in lines.items():
        best = spans[name][3] if name in spans else next(iter(told))
        for view in [v for v in told if v != best]:
            both = {best: told[best], view: told[view]}
            why = ""
            if views.crosses(seen, list(both)):
                line, (_, tip) = views.in_space(None, seen, both)
                off = skin.locate(line)[1][line[:, 2] > skin.head.bottom]
                deep = -float(off.min()) if len(off) else 0.0
                if tip > 0.06 * store.HEAD:
                    why = f"尖的高度差 {tip / store.HEAD:.0%} 头高"
                elif deep > 0.04 * store.HEAD:
                    why = f"照它走会进头里 {deep / store.HEAD:.0%} 头高"
            if why:
                del told[view]
                said.append(f"{name} 只用 {best}，{view} 对不上（{why}）")
    return said


def read(data, sides, names, seen, head, hair=None):
    """Everything the steps can take: {"lines", "locks", "cuts", "open"}, and what was "added" because nobody marked it.
    `hair`: {view: where the drawing has the colour of the hair}."""
    regions, lines = load(data, sides, names, seen)
    top, spans = head.top, _spans(regions, seen)
    said = agree(lines, spans, seen, Guide(head, {"offset": 0, "fit_x": 1, "fit_y": 1, "clear": 0}))
    size = {
        n: max(q[:, 2].max() / (seen[v].scale * store.HEAD) for v, q in w.items() if q.shape[1] > 2)
        if any(q.shape[1] > 2 for q in w.values())
        else 0.0
        for n, w in lines.items()
    }
    small = [n for n, s in size.items() if s < SMALL]
    big = {n: q for n, q in regions.items() if n not in small}
    long = {}
    for n in lines:
        ends = [
            (q[:, 1].max() - seen[v].pixels([0, 0, top])[1]) / (seen[v].scale * store.HEAD)
            for v, q in lines[n].items()
        ]
        long[n] = float(max(np.mean(ends), 0.2))
    out = {
        "lines": {n: {v: q.round(1).tolist() for v, q in w.items()} for n, w in lines.items()},
        "locks": {},
        "cuts": {},
        "open": {},
        "added": [],
    }
    spans = {n: q for n, q in spans.items() if n in big}
    there = flow(seen, hair, top) if hair else None
    if len(spans) >= 2:
        out["locks"] = ring(spans, long, (lambda a, b: there(a, b)[0]) if hair else None)
        out["cuts"] = gaps(list(out["locks"]), big, seen, top)
        out["added"] = [n for n in out["locks"] if n not in lines]
        for n in out["added"] if hair else ():
            _, view, line = there(*out["locks"][n][:2])
            if line is not None:
                out["lines"][n] = {view: line.round(1).tolist()}
    for n in small:
        source = ""
        for v, q in lines[n].items():
            under = [m for m, p in big.items() if v in p and _inside(p[v], q[0, :2])]
            source = source or (under[0] if under else "")
        out["open"][n] = {"from": source, **out["lines"][n]}
    return out, said


def kept(scene, part, what):
    """What was read before, for a step that was given the word instead of numbers."""
    data = json.loads(scene.get(KEY) or "{}")
    if not data.get(part):
        raise ValueError(f"还没有读过标注，{what}没有可用的；先用 groom.read")
    return data[part]


def _read(context, values):
    from ...blender.prefs import project_root

    seen, colours = look._calibrated(context.scene)
    path, text = values.get("path") or "", values.get("marks") or ""
    if bool(path) == bool(text):
        raise ValueError("path（标注文件）和 marks（直接写）给一个")
    if path:
        text = project_path(path, project_root()).read_text("utf-8")
    sides, names = (author._json(values.get(k) or "{}", k, dict) for k in ("views", "names"))
    head, _ = author._place(context)
    hair = None
    if colours:
        sheets = {v.path: look._sheet(v.path) for v in seen.values()}
        table, least = look._samples(colours, seen, sheets)
        kinds = {p: like_hair(rgb, table, least) for p, rgb in sheets.items()}
        hair = {n: kinds[v.path] for n, v in seen.items()}
    out, odd = read(author._json(text, "标注", dict), sides, names, seen, head, hair)
    context.scene[KEY] = json.dumps(out, ensure_ascii=False)
    fill = out["added"]
    said = [
        f"读了 {len(out['lines']) - (len(fill) if hair else 0)} 束：大束 {len(out['locks']) - len(fill)}，从大束上长出来的细束 {len(out['open'])}"
    ]
    said += odd
    if fill:
        said.append(
            f"没标到的地方补了 {'、'.join(fill)}"
            + ("，照头发的轮廓给了长短和走向，看过再用" if hair else "，走向要自己给线")
        )
    if out["locks"]:
        said.append(
            '下一步 groom.cap locks="marks"，再 cut cuts="marks"、bend lines="marks"、open locks="marks"'
        )
    return Result(True, "；".join(said), out)


REGISTRY.add(
    Operation(
        id="groom.read",
        label="读标注",
        description="把图上圈好的发束（或画好的中线）变成各步要的数字：每束的线和宽、绕头一圈怎么分、从哪里剪开、哪些是细束。"
        '读一次就记在场景里，后面几步写 "marks" 就直接用，不用自己从图上抄坐标',
        params=(
            Param(
                "path", "str", "标注文件，JSON，项目里的路径；标注页 /label 存的就是这种", subtype="FILE_PATH"
            ),
            Param(
                "marks",
                "str",
                '不用文件就直接写 JSON：{"regions": [{"name", "view", "pts": [[x, y], ...]}], "strokes": [同样]}，原图像素',
            ),
            Param("views", "str", '标注里的图名和标定的不一样时对上，JSON：{"left": "right"}'),
            Param("names", "str", '给发束换名字，JSON：{"中间刘海": "刘海中"}；写成空字就是不要这一束'),
        ),
        run=_read,
    )
)
