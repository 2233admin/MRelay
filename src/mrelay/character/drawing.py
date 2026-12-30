# SPDX-License-Identifier: GPL-3.0-only
"""A sheet with one stroke per lock and view, read as a whole: which pixels are whose, what is a pair, which lies on top,
and from that the numbers of every sheet of hair, top layer first."""

from itertools import pairwise

import numpy as np

from ..vision import photo, pixels
from . import blade, inklines, likeness, solve, strokes

VIEWS = ("front", "right", "left")
SUNK = 0.03  # units: so deep under the skin lies the whorl


def check(told):
    """The strokes file, or a ValueError that says what is wrong with it."""
    need = {"views", "colours", "strokes", "sheets"}
    if not isinstance(told, dict) or need - set(told):
        raise ValueError(f"笔画文件要有 {sorted(need)}")
    if (
        "front" not in told["views"]
        or set(told["views"]) - set(VIEWS)
        or set(told["strokes"]) != set(told["views"])
    ):
        raise ValueError("views 和 strokes 要写同样几个视图：front，加上 right、left 里有的")
    for view, locks in told["strokes"].items():
        for name, line in locks.items():
            if any(len(s) < 2 or np.shape(s)[1:] != (2,) for s in strokes.many(line)):
                raise ValueError(f"{view} 的 {name} 要写 [[x, y], [x, y], ...]，从发根到发尖")
    known, seen = {n for t in told["strokes"].values() for n in t}, set()
    for name, sheet in told["sheets"].items():
        if not sheet.get("locks") or "front" not in sheet.get("root", told.get("whorl", {})):
            raise ValueError(
                f"发片 {name} 要写 locks（从她的右边到左边）；不从 whorl 长出来的再写 root {{front: [x, y], ...}}"
            )
        if lost := [n for n in sheet["locks"] if n not in known]:
            raise ValueError(f"发片 {name} 的 {lost} 没有笔画")
        if twice := seen & set(sheet["locks"]):
            raise ValueError(f"{sorted(twice)} 写在两张发片里")
        seen |= set(sheet["locks"])
    return told


def once(told):
    """Raise where a lock of a sheet has several strokes in every view: it is solved along one line, from its root to its
    point."""
    lines = told["strokes"].values()
    split = [
        n
        for s in told["sheets"].values()
        for n in s["locks"]
        if all(len(strokes.many(t[n])) > 1 for t in lines if n in t)
    ]
    if split:
        raise ValueError(
            f"{'、'.join(split)} 在每个视图里都分成几笔：要解的束从发根到发尖连成一笔，或者拆成几束各写各的名字"
        )


def empty(told, cuts, least=0.2):
    """[[view, lock]] where next to nothing of a stroke lies on hair: what is cut out there is an outline and no lock."""
    out = []
    for view, got in cuts.items():
        for k, name in enumerate(got["names"]):
            if name.startswith("-"):
                continue
            on = [
                got["label"][strokes.along(s, told["views"][view], got["label"].shape)] == k
                for s in strokes.many(told["strokes"][view][name])
            ]
            on = np.concatenate(on)
            if not len(on) or on.mean() < least:
                out.append([view, name])
    return out


def unseen(told, missing):
    """The locks of the sheets that are `missing` in every view they are drawn in."""
    missing = {tuple(m) for m in missing}
    return [
        n
        for s in told["sheets"].values()
        for n in s["locks"]
        if all((v, n) in missing for v, t in told["strokes"].items() if n in t)
    ]


def pick(rgb, colours):
    """(skin, hair): the flat colour round one place each, told as {"hair": [x, y], "skin": [x, y]}."""
    if not isinstance(colours, dict) or set(colours) != {"hair", "skin"}:
        raise ValueError('colours 写 {"hair": [x, y], "skin": [x, y]}：各点一处平涂的地方')
    height, width = rgb.shape[:2]
    out = []
    for name in ("skin", "hair"):
        x, y = (int(q) for q in colours[name])
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"colours 的 {name} [{x}, {y}] 不在图里，原图宽 {width}、高 {height}")
        spot = rgb[max(y - 2, 0) : y + 3, max(x - 2, 0) : x + 3]
        out.append(np.median(spot.reshape(-1, 3), axis=0))
    return likeness.apart(*out)


def cut(rgb, told, eyes):
    """{view: the drawing taken apart along its strokes}; `eyes` {view: boxes}."""
    two = pick(rgb, told["colours"])
    return {
        v: strokes.part(rgb, two, told["strokes"][v], box, eyes.get(v, ()))
        for v, box in told["views"].items()
    }


def _middle(mask):
    """A pixel well inside a mask, near its middle, as (column, row). Only a name is written there, so of a large mask
    every few pixels do."""
    here = inklines.within(mask, 0)
    step = max(max(mask[here].shape) // 200, 1)
    some = mask[here][::step, ::step]
    if not some.any():  # a thin one can fall between them
        step, some = 1, mask[here]
    # One pixel more all round: a mask that fills its picture ends at the border like any other.
    deep = pixels.distance(np.pad(some, 1), most=200)[1:-1, 1:-1]
    r, c = np.nonzero(deep > max(deep.max() - 1, 0))
    k = ((r - r.mean()) ** 2 + (c - c.mean()) ** 2).argmin()
    return int(c[k] * step + here[1].start), int(r[k] * step + here[0].start)


def board(rgb, told, cuts, twins):
    """The drawing beside its parts: twins in one colour, the tips of a lock shades of it, a white line round every big
    lock, its name on it."""
    panes = []
    for view, (x0, y0, x1, y1) in told["views"].items():
        got, fine = cuts[view], strokes.FINE
        big = np.repeat(np.repeat(rgb[y0:y1, x0:x1], fine, 0), fine, 1)
        out, tint = big * 0.35 + 0.65, strokes.tints(got["names"], twins)
        groups = {}
        for k, name in enumerate(got["names"]):
            mine = got["label"] == k
            if name.startswith("-") or not mine.any():
                continue
            out[mine] = big[mine].mean(-1, keepdims=True) * 0.35 + np.array(tint[name]) * 0.65
            whole = groups.setdefault(strokes.group(name), np.zeros(mine.shape, bool))
            whole |= mine
        for mine in groups.values():
            out[pixels.grown(mine, 1.5) & ~mine] = 1.0
        for name, mine in groups.items():
            if any(c.isdigit() for c in name):
                (x, y), size = _middle(mine), photo.letters(name).shape
                photo.write(out, x - size[1] // 2, y - size[0] // 2, name)
        panes += [big, out]
    tall = max(p.shape[0] for p in panes)
    return np.hstack([np.pad(p, ((0, tall - p.shape[0]), (0, 6), (0, 0)), constant_values=1) for p in panes])


def against(told, cuts, marks):
    """How well the parts agree with outlines drawn by hand [{"name", "points", "view"?}]: overlap over union, and how
    much of the outline the part fills. A name without 左 or 右 means the one that is there."""
    out = []
    for m in marks:
        p = np.asarray(m["points"], float)
        at = p.mean(0)
        view = m.get("view") or next(
            (v for v, b in told["views"].items() if b[0] <= at[0] <= b[2] and b[1] <= at[1] <= b[3]), None
        )
        if view not in cuts:
            continue
        got, box = cuts[view], told["views"][view]
        want = strokes.filled((p - box[:2]) * strokes.FINE, got["label"].shape)
        whose = strokes.group(m["name"]).lstrip("左右")
        mine = np.isin(
            got["label"], [k for k, n in enumerate(got["names"]) if strokes.group(n).lstrip("左右") == whose]
        )
        out.append(
            {"name": m["name"], "view": view, "same": round(strokes.overlap(mine, want), 3),
             "filled": round(float((mine & want).sum() / max(want.sum(), 1)), 3)}
        )  # fmt: skip
    return out


def bunches(sheets, twins):
    """What is solved together, in the order of the file: a sheet, or a left and a right one that mirror each other."""
    out, done = [], set()
    for name, sheet in sheets.items():
        if name in done:
            continue
        other = next(
            (
                o
                for o, s in sheets.items()
                if o != name and {twins.get(n) for n in s["locks"]} == set(sheet["locks"])
            ),
            None,
        )
        out.append([name] if other is None else [name, other])
        done |= {name, other}
    return out


def layers(told):
    """{sheet: its place from the top}: `above` names locks from the top layer down."""
    above = told.get("above", [])
    place = lambda n: next((i for i, a in enumerate(above) if n == a or strokes.group(n) == a), len(above))  # noqa: E731
    return {name: min(place(n) for n in s["locks"]) for name, s in told["sheets"].items()}


def _notches(told, cuts, names):
    out = {}
    for a, b in pairwise(names):
        for v, got in cuts.items():
            if a in got["names"] and b in got["names"]:
                k, m = got["names"].index(a), got["names"].index(b)
                spot = strokes.notch(got, k, m, strokes.many(told["strokes"][v][a])[0], told["views"][v])
                if spot is not None:
                    out.setdefault((a, b), {})[v] = spot
    return out


def make_room(seen, views, skull, two_sided=True, off=0.05):
    """The head gives way where two views together put hair inside it, the same on both sides; bare skin stays."""
    points = solve.drawn_in(views, seen["locks"])
    if not len(points):
        return np.zeros(skull.fine)
    if two_sided:
        points = np.concatenate([points, solve.flip(points)])
    return skull.give(points, off, seen["skin"])


def tuck(skull, sheets, skin, under=0.015, most=0.25, near=0.12):
    """Take the head in once more, now under the hair as it is built: nothing of the scalp may come through between two
    locks. Bare `skin` stays. Returns the shares like `make_room`."""
    p = np.concatenate([blade.build(sheet, skull.center, loops=2)[0] for sheet in sheets])
    size, a, b = skull._cell(p)
    low = np.full(skull.fine, np.inf)
    i, j = np.clip(np.rint(a).astype(int), 0, skull.fine[0] - 1), np.rint(b).astype(int) % skull.fine[1]
    np.minimum.at(low, (i, j), size)
    need = np.clip(skull.far - low + under, 0, most)
    for _ in range(3):  # as deep round about: the head has far fewer points than the hair
        wide = np.pad(np.pad(need, ((0, 0), (1, 1)), mode="wrap"), ((1, 1), (0, 0)), mode="edge")
        need = np.maximum(
            need, 0.9 * np.stack([wide[:-2, 1:-1], wide[2:, 1:-1], wide[1:-1, :-2], wide[1:-1, 2:]]).max(0)
        )
    ways = skull.ways().reshape(-1, 3)
    if len(skin):
        to = (skin - skull.center) / np.linalg.norm(skin - skull.center, axis=1, keepdims=True)
        away = np.concatenate([np.arccos(np.clip(q @ to.T, -1, 1)).min(1) for q in np.array_split(ways, 9)])
        need = need * (1 - np.exp(-(away**2) / (2 * near**2))).reshape(skull.fine)
    share = np.where(skull.far > 0, need / np.maximum(skull.far, 4 * most), 0)
    skull.far = skull.far * (1 - share)
    return share


def _agree(locks, views, most=0.1):
    """Take out what two views cannot both mean. A point has the same height in every view: where one shows it higher,
    something in front hides the end there, unless the front view shows it bare: then the others are wrong. And two views
    from the side seldom show the points of a fringe in the same order. Where they put one lock at two depths, the view from
    its own side can be trusted: from the other side one takes it for what stands out farthest. A lock in the middle is what
    stands out farthest."""
    for shown in locks.values():
        low = {v: views[v].row(t["tip"])[1][1] for v, t in shown.items()}
        least = min(low.values()) + most
        wrong = [v for v in low if low[v] > least]
        if "front" in wrong and shown["front"].get("bare"):
            wrong = [v for v in low if low[v] < low["front"] - most]
        for v in wrong:
            shown[v] = {k: x for k, x in shown[v].items() if k != "tip"} | {"lost": shown[v]["tip"]}
        if not {"front", "right", "left"} <= set(shown) or any(
            "tip" not in shown[v] for v in ("right", "left")
        ):
            continue
        ahead = shown["front"].get("tip", shown["front"].get("lost"))
        at = {v: solve.spot(views, {"front": ahead, v: shown[v]["tip"]}) for v in ("right", "left")}
        if abs(at["right"][1] - at["left"][1]) > most:
            beside = (ahead[0] - views["front"].middle) * views["front"].unit
            if abs(beside) > most:
                del shown["left" if beside > 0 else "right"]
            else:
                del shown[max(at, key=lambda v: at[v][1])]


def observe(told, cuts, views, skull, eyes=()):
    """{"locks": what every view shows of every lock, "skin": points of the head that are bare in the front view}."""
    locks = {}
    for v, box in told["views"].items():
        for n, shown in solve.observe(cuts[v], told["strokes"][v], box, told.get("above", [])).items():
            locks.setdefault(n, {})[v] = shown
    _agree(locks, views)
    for shown in locks.values():
        for v in [v for v in ("right", "left") if v in shown and "front" in shown]:
            middle = (np.mean(shown["front"]["line"][:, 0]) - views["front"].middle) * views["front"].unit
            if middle * (1 if v == "right" else -1) < -0.05:
                # It grows on the other side of the face: from here one looks along it, not at it. Where it runs still
                # counts, how wide it looks does not.
                none = np.zeros((0, 2))
                shown[v] = (
                    shown[v]
                    | dict.fromkeys(("left", "right", "left_under", "right_under"), none)
                    | {"across": True}
                )
    box, got = told["views"]["front"], cuts["front"]
    r, c = np.nonzero(got["kind"] == 2)
    spots = np.stack([c / strokes.FINE + box[0], r / strokes.FINE + box[1]], 1)[::97]
    for a, b, c, d in eyes:
        x, y = np.meshgrid(np.arange(a - 3, c + 4, 6), np.arange(b - 3, d + 4, 6))
        spots = np.concatenate([spots, np.stack([x.ravel(), y.ravel()], 1)])
    skin = [solve.touch(views["front"], p, skull, 0.0) for p in spots]
    on = lambda p: abs(float(skull.clear(p[None])[0])) < 0.05  # noqa: E731
    skin = np.array([p for p in skin if on(p)]).reshape(-1, 3)  # not hands
    for front in (shown.get("front", {}) for shown in locks.values()):
        if front.get("bare") and "tip" in front:  # over the face, not over the shoulders
            front["lies"] = on(solve.touch(views["front"], front["tip"], skull, 0.0))
    paper = {v: (got["beyond"], told["views"][v]) for v, got in cuts.items() if "beyond" in got}
    return {"locks": locks, "skin": skin, "paper": paper}


def parting(locks, twins, view):
    """Where left and right mirror, in units: half way between the points of twins, as the front view shows most of them."""
    tips = {n: t["front"]["tip"] for n, t in locks.items() if "tip" in t.get("front", {})}
    middles = [(tips[a][0] + tips[b][0]) / 2 for a, b in twins.items() if a < b and a in tips and b in tips]
    return float((np.median(middles) - view.middle) * view.unit) if middles else 0.0


def rooted(spot, skull):
    """This place in the skin of the head, a little beneath it so that no end is to be seen."""
    x = spot[0]
    for _ in range(3):
        spot = spot - blade.outward(spot, skull.center) * (float(skull.clear(spot[None])[0]) + SUNK)
        spot = np.array([x, *spot[1:]])
    return spot


def fit(told, cuts, twins, views, skull, seen):
    """Solve every sheet, top layer first in the order of the file. Returns (pieces for a recipe, what they miss)."""
    rank, bare, done, pieces, misses, lines = layers(told), skull.far.copy(), [], {}, [], []
    axis = parting(seen["locks"], twins, views["front"])
    where = lambda seen: solve.spot(views, {v: p for v, p in seen.items() if v in views})  # noqa: E731
    # All hair grows out of one place, on the line where left and right part, unless a sheet says where it does.
    pole = rooted(where(told["whorl"]) * [0, 1, 1] + [axis, 0, 0], skull) if "whorl" in told else None
    for bunch in bunches(told["sheets"], twins):
        skull.far, skull.top = bare.copy(), np.full(skull.fine, solve.OPEN)
        free = [s for s in bunch if told["sheets"][s].get("hidden")]
        roots = {s: where(told["sheets"][s]["root"]) if "root" in told["sheets"][s] else pole for s in bunch}
        roots |= {s: rooted(p, skull) for s, p in roots.items() if s not in free}
        # What is seen in the front view only grows out of whatever lies there, once that is known.
        alone = [s for s in bunch if set(told["sheets"][s].get("root", ())) == {"front"}]
        here = min(rank[s] for s in bunch)
        for place, built, leaves in done:  # what was solved before lies under this one or over it
            if place > here:  # as it is built: the leaves it was cut from reach farther and stand off it
                skull.raise_(built)
            else:
                skull.lower(leaves)
        skull.cover()
        for s in alone:
            on = solve.touch(views["front"], told["sheets"][s]["root"]["front"], skull, 0.0)
            under = [p["blades"] for n, p in pieces.items() if rank[n] > here and "blades" in p["blades"]]
            on = _on(on, under, views["front"], skull.center)
            roots[s] = on - blade.outward(on, skull.center) * SUNK
        for s in free if lines else ():  # what is drawn under another lock grows from beneath that lock
            roots[s] = _beneath(roots[s], lines, told["sheets"][s].get("off", 0.04))
        if len(free) == 2:
            both = (roots[bunch[0]] + solve.flip(roots[bunch[1]], axis)) / 2
            roots = {bunch[0]: both, bunch[1]: solve.flip(both, axis)}
        sheets, notch, rims = [], {}, {}
        for s in bunch:
            own = told["sheets"][s]
            sheets.append(solve.Sheet(s, own["locks"], roots[s], own.get("off", 0.04), s in free))
            notch |= _notches(told, cuts, own["locks"])
            for v in [v for v in own.get("outline", ()) if v in cuts]:
                on_top = [
                    k
                    for k, n in enumerate(cuts[v]["names"])
                    if any(strokes.group(n) == a or n == a for a in told.get("above", []))
                ]
                k = [i for i, n in enumerate(cuts[v]["names"]) if n in own["locks"]]
                line = strokes.outline(cuts[v], k, told["views"][v], -1 if v == "right" else 1, on_top)
                if line is not None:
                    rims.setdefault(s, {})[v] = line
        problem = solve.Problem(
            sheets, seen["locks"], notch, twins, views, skull, rims, axis, seen.get("paper")
        )
        found = problem.solve()
        if (more := problem.differ(found)) is not None:
            found = problem.solve(more)
        blades, placed, far = problem.place(found)
        for s in sheets:
            pieces[s.name] = _written(s, problem, blades, far, pieces, bunch)
            for leaf in (placed[n]["leaf"] for n in s.names if "leaf" in placed[n]):
                across, along = np.meshgrid(
                    np.linspace(-0.6, 0.6, 7), np.linspace(0, 1, blade.STEPS + 1), indexing="ij"
                )
                skin, out = leaf.at(across, along).reshape(-1, 3), np.tile(leaf.out, (7, 1))
                lines += [(skin, out), (solve.flip(skin, problem.axis), out * [-1, 1, 1])]
            u, t = np.meshgrid(np.linspace(-1, 1, 25), np.linspace(0, 1, 120))
            own = [placed[n]["leaf"].at(u, t).reshape(-1, 3) for n in s.names if "leaf" in placed[n]]
            if own:
                both = [_dense(pieces[s.name]["blades"], skull.center), np.concatenate(own)]
                if len(bunch) == 2 or any(problem.own[n][1] for n in s.names):
                    both = [np.concatenate([p, solve.flip(p, problem.axis)]) for p in both]
                done.append((rank[s.name], *both))
            misses += _missed(s, seen["locks"], placed, views)
    skull.far, skull.top, skull.shade = bare, np.full(skull.fine, solve.OPEN), None
    return {n: pieces[n] for n in told["sheets"]}, misses


def backs(sheets, center):
    """{lock: by how many degrees one of its sides turns back below its notch}, measured on what is built: 0 is no S."""
    out = {}
    for sheet in sheets:
        root, blades, cuts, axis = blade.read(sheet)
        lines, middle = blade.build(sheet, center, loops=1)[5], np.array([axis, *center[1:]], float)
        size = [blade.Leaf(root, b, middle).length for b in blades]
        for k, b in enumerate(blades):
            for side, j in ((0, k - 1), (1, k)):
                free = (
                    min(cuts[j], blade.APART * min(size[j], size[j + 1])) / size[k]
                    if 0 <= j < len(cuts)
                    else 0.55
                )
                line = lines[k][side]
                far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
                back = solve.swerve(blade._along_far(line, far, 49), middle, free)
                out[b["name"]] = max(out.get(b["name"], 0.0), round(back, 1))
    return out


def pleated(sheets, center):
    """{"lock|lock": depth in units of the deepest fold between two locks of a sheet}. Where locks run together at the root
    a seam that sinks in shows the inside of the sheet from the side, as a bunch of black splinters."""
    out = {}
    for sheet in sheets:
        if len(sheet["blades"]) > 1:
            out |= {"|".join(pair): deep for pair, deep in blade.pleats(sheet, center).items()}
    return out


def hanging(sheets, seen, views, center, head):
    """{lock: how much daylight there is between its point and the head in a view from the side, in units}, for the points
    that the front view shows on the face: seen from the front one that stands off looks the same. Paper that the drawing
    shows there too is no miss. `head` is its triangles."""

    def light(name, view, tip):
        spot = view.to(tip)
        way = nearest(spot, view.to(head)) - spot
        share = 1.0
        if name in seen.get("paper", {}):
            table, box = seen["paper"][name]
            share = (solve._read(table, spot + np.linspace(0, 1, 60)[:, None] * way - box[:2]) < 0.5).mean()
        return float(np.linalg.norm(way) * share * view.unit)

    out = {}
    for sheet in sheets:
        lines = blade.build(sheet, center, loops=1)[5]
        for k, b in enumerate(sheet["blades"]):
            if seen["locks"].get(b["name"], {}).get("front", {}).get("lies"):
                tip = lines[k][2][-1]
                out[b["name"]] = max(
                    (light(n, v, tip) for n, v in views.items() if n != "front"), default=0.0
                )
    return out


def nearest(spot, corners):
    """The place on any of these triangles (corners by threes) of a picture that is nearest to `spot`."""
    a = corners.reshape(-1, 3, 2)
    b = np.roll(a, -1, 1)
    way, to = b - a, spot - a
    t = np.clip((to * way).sum(2) / np.maximum((way * way).sum(2), 1e-12), 0, 1)
    turn = way[..., 0] * to[..., 1] - way[..., 1] * to[..., 0]
    if ((turn >= 0).all(1) | (turn <= 0).all(1)).any():
        return spot
    short = to - t[..., None] * way
    return spot - short.reshape(-1, 2)[np.linalg.norm(short, axis=2).argmin()]


def _dense(sheet, center, more=5):
    """Points all over a sheet as it is built."""
    verts, faces = blade.build(sheet, center, loops=3)[:2]
    corners = verts[[f if len(f) == 4 else (*f, f[2]) for f in faces]]
    s, t = (q.reshape(-1, 1) for q in np.meshgrid(*[np.linspace(0, 1, more)] * 2))
    share = np.hstack([(1 - s) * (1 - t), s * (1 - t), s * t, (1 - s) * t])
    return (share @ corners).reshape(-1, 3)


def _on(spot, sheets, view, center):
    """The place on the hair that is there already which is drawn where `spot` is, the nearest to the viewer. Between two
    locks the skin sinks in: a strand laid on the ground over them would hang in the air at its root."""
    best = None
    for sheet in sheets:
        verts, faces = blade.build(sheet, center, loops=2)[:2]
        a, b, c = np.array([(f[0], f[k], f[k + 1]) for f in faces for k in range(1, len(f) - 1)]).T
        flat, at = view.to(verts), view.to(spot)
        cross = lambda u, v: u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]  # noqa: E731
        size = cross(flat[b] - flat[a], flat[c] - flat[a])
        size = np.where(np.abs(size) < 1e-9, np.nan, size)
        s, t = cross(at - flat[a], flat[c] - flat[a]) / size, cross(flat[b] - flat[a], at - flat[a]) / size
        hit = (s >= 0) & (t >= 0) & (s + t <= 1)
        s, t = s[hit, None], t[hit, None]
        for p in verts[a[hit]] * (1 - s - t) + verts[b[hit]] * s + verts[c[hit]] * t:
            best = p if best is None or p[1] < best[1] else best
    return spot if best is None else best


def _beneath(spot, lines, off):
    """The place under the nearest lock that is already there."""
    line, out = min(lines, key=lambda x: np.linalg.norm(x[0] - spot, axis=1).min())
    k = np.linalg.norm(line - spot, axis=1).argmin()
    return line[k] - blade._unit(out[k]) * (blade.THICK + off)


def _written(sheet, problem, blades, far, pieces, bunch):
    """One sheet as it stands in a recipe: a twin only says whose twin it is."""
    if sheet.name != bunch[0]:
        a, b = (problem.own[n] for n in (sheet.names[0], sheet.names[-1]))
        if a[1] and b[1]:
            old, new = _renamed(problem.own[sheet.names[0]][0], sheet.names[0])
            but = {
                n: {"tip": np.round(problem.tips[n], 3).tolist()} for n in sheet.names if n in problem.tips
            }
            return {"blades": {"of": bunch[0], "rename": [old, new]} | ({"but": but} if but else {})}
    rounded = lambda v: [round(float(q), 3) for q in v] if isinstance(v, list) else round(float(v), 3)  # noqa: E731
    apart = {n: {"tip": np.round(p, 3).tolist()} for n, p in problem.tips.items()}
    rows = []
    for n in sheet.names:
        own, turned = problem.own[n]
        rows.append(
            {"name": n, "twin": own} | apart.get(n, {})
            if turned
            else {"name": n} | {k: rounded(blades[n][k]) for k in ("tip", *blade.KEYS)}
        )
    return {
        "blades": {
            "axis": round(problem.axis, 3),
            "root": rounded(list(problem.at_root[sheet.name])),
            "blades": rows,
            "notches": [round(float(far[p]), 3) for p in zip(sheet.names, sheet.names[1:], strict=False)],
        }
    }


def _renamed(old, new):
    """The part in which two names differ: ("左", "右")."""
    k = 0
    while k < min(len(old), len(new)) and old[k] == new[k]:
        k += 1
    m = 0
    while m < min(len(old), len(new)) - k and old[-1 - m] == new[-1 - m]:
        m += 1
    return old[k : len(old) - m], new[k : len(new) - m]


def _missed(sheet, seen, placed, views):
    out = []
    for n in sheet.names:
        for v, told in seen.get(n, {}).items():
            to, g = views[v].to, placed[n]
            end = round(float(np.linalg.norm(to(g["left"][-1]) - told["tip"])), 1) if "tip" in told else None
            off = [np.abs(solve._beside(to(g[k]), told[k])) for k in ("left", "right") if len(told[k])]
            out.append(
                {"lock": n, "view": v, "tip": end,
                 "side": round(float(np.mean(np.concatenate(off))), 1) if off else None}
            )  # fmt: skip
    return out


# Shares of the height of the head.
FOLD = 0.02  # a seam that sinks in between two locks deeper than this at the root is a pleat
HOVER = 0.03  # a point over the face with more daylight behind it, seen from the side, hangs in the air
BACK = 10  # degrees: a side that turns back by more is seen as an S


def faults(folds, off, back, tall):
    """What is wrong with the hair although every line of the drawing is met; all in pixels but `back`, which is in
    degrees. `tall` is the height of the head."""
    told = (
        (folds, FOLD * tall, "{} 之间在根部折进去 {:.0f} 像素，侧面会露出一团黑碎片"),
        (off, HOVER * tall, "{} 的尖离脸 {:.0f} 像素，侧面露白"),
        (back, BACK, "{} 的边先弯过去又弯回来 {:.0f}°，看上去是 S 形"),
    )
    return [said.format(n, x) for rows, most, said in told for n, x in rows.items() if x > most]
