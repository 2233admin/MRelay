"""Hair pushed out of a low cage: one joined sheet above, every lock one cubic curve below, down to its point.

A row of hand-set sections wobbles however carefully it is set. So nothing below the cut is set row by row: a lock
is one cubic Bezier that leaves the sheet the way the sheet runs and ends where the drawing has the point. With no
more said, its end mirrors its start, which is the evenly balanced arc; `curl` and `tuck` bend the end from there.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

FACES = 4  # of one lock from side to side, at most, before `loops`
HARD, SMEAR = (
    25,
    35,
)  # degrees between two faces: a seam above the first on average is hard, no soft edge is above the second
ROOF = 0.11  # how high a lock may stand per face across, as a share of its width; more is a roof
SLIM = 4  # a lock this many times as long as wide hooks in full; a short broad one would crush its inner side
POINT = 0.006  # how wide a point ends: a face pressed to nothing breaks subdivision


def _unit(v):
    return v / (np.linalg.norm(v) or 1)


def _cubic(control, t):
    t = np.asarray(t, float)[:, None]
    a, b, c, d = np.asarray(control, float)
    return a * (1 - t) ** 3 + 3 * b * t * (1 - t) ** 2 + 3 * c * t * t * (1 - t) + d * t**3


def _slope(control, t):
    t = np.asarray(t, float)[:, None]
    a, b, c, d = np.asarray(control, float)
    return 3 * ((b - a) * (1 - t) ** 2 + 2 * (c - b) * t * (1 - t) + (d - c) * t * t)


def _even(control, until, measure=lambda p: p):
    """(length, share -> parameter) of a cubic, for rows that lie evenly along it."""
    fine = np.linspace(0, until, 129)
    run = np.concatenate(
        [[0], np.cumsum(np.linalg.norm(np.diff(measure(_cubic(control, fine)), axis=0), axis=1))]
    )
    return run[-1], lambda share: np.interp(np.asarray(share) * run[-1], run, fine)


def fit(points, end=None):
    """The one cubic Bezier through the first and last point that passes closest to the others; `end` is the way it
    has to arrive."""
    p = np.asarray(points, float)
    if len(p) < 4:
        return np.array([p[0], p[0] * 2 / 3 + p[-1] / 3, p[0] / 3 + p[-1] * 2 / 3, p[-1]])
    run = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    t = run / run[-1]
    for _ in range(12):  # the points say where the curve goes, not at which parameter
        grid = np.stack([3 * t * (1 - t) ** 2, 3 * t * t * (1 - t)], 1)
        rest = p - np.outer((1 - t) ** 3, p[0]) - np.outer(t**3, p[-1])
        if end is None:
            inner = np.linalg.lstsq(grid, rest, rcond=None)[0]
        else:  # the last handle lies on the line through the point: its length is all that is left to find
            rest = (rest - np.outer(grid[:, 1], p[-1])).ravel()
            free = np.hstack(
                [np.kron(grid[:, :1], np.eye(3)), -np.kron(grid[:, 1:], np.asarray(end)[:, None])]
            )
            *first, size = np.linalg.lstsq(free, rest, rcond=None)[0]
            inner = [first, p[-1] - max(size, 0.02 * run[-1]) * np.asarray(end)]
        control = np.vstack([p[0], inner, p[-1]])
        fine = np.linspace(0, 1, 201)
        at = _cubic(control, fine)
        t = np.array([0, *(fine[np.linalg.norm(at - q, axis=1).argmin()] for q in p[1:-1]), 1.0])
    return control


# How every lock ends unless it says otherwise. `spread`, `stagger` and `lift` place the points of a lock that splits:
# to the sides by its width, back from the longest by its length, off the head in scene units.
TIP = {"split": 1, "fork": 0.55, "spread": 0.5, "stagger": 0.12, "lift": 0.04, "hook": 0.0, "taper": 2.0}


def finish(locks, seams, tip):
    """The same way to end for every lock: fills in what a lock leaves out, a lock's own values win.

    `seams` are the points of the drawing at the cut. A lock with `split` over 1 gets one point for every face: the
    longest lands on `to`, the others lie beside it, each at a length and depth of its own."""
    if unknown := set(tip) - set(TIP):
        raise ValueError(f"cage 的 tip 不认识 {sorted(unknown)}；可用 {sorted(TIP)}")
    seams, out = np.asarray(seams, float), []
    for k, lock in enumerate(locks):
        own = TIP | tip | {n: x for n, x in lock.items() if n in TIP}
        lock = {n: x for n, x in lock.items() if n not in ("split", "spread", "stagger", "lift")}
        lock |= {n: own[n] for n in ("hook", "taper")}
        count = int(own["split"])
        if "tips" in lock:
            lock["tips"] = [{"hook": own["hook"]} | t for t in lock["tips"]]
        elif count > 1:
            left, right = seams[k], seams[k + 1]
            to, side = np.array(lock["to"], float), right - left
            back = (left + right) / 2 - to
            lead = count // 2 if count % 2 else count // 2 - (side @ (to - (left + right) / 2) < 0)
            tips = []
            for i in range(count):
                far = i - lead
                short = own["stagger"] * (abs(far) + 0.5 * (far > 0)) if far else 0.0
                spot = to + side / count * far * (1 + own["spread"]) + back * short
                deep = lock.get("off", 0.1) + own["lift"] * (0 if not far else 1 if far % 2 else -1)
                tips.append({"to": spot.tolist(), "off": deep, "hook": own["hook"], "taper": own["taper"]})
            lock |= {"tips": tips, "faces": count, "fork": own["fork"]}
            lock["hook"] = 0.0  # the points hook, not the lock above them
        out.append(lock)
    return out


def arc(start, way, end, out, curl=0.0, tuck=0.0, hook=0.0):
    """The cubic from `start`, leaving along `way`, to `end`. Its end mirrors its start about the straight line between
    them; `curl` turns the end that many degrees to the right of the picture, `tuck` leans it to the head, `hook` turns it
    further the way the lock already bends, and close to the point."""
    line = end - start
    size, chord, way = np.linalg.norm(line), _unit(line), _unit(way)
    last = 2 * (way @ chord) * chord - way
    bend = np.cross(way, last) @ out
    curl = curl + (-hook if bend < -0.03 else hook)
    c, s = np.cos(np.radians(curl)), np.sin(np.radians(curl))
    last = last * c + np.cross(out, last) * s + out * (out @ last) * (1 - c)
    last = _unit(last - out * tuck)

    def handle(a):  # the length that makes a circle's arc of a turn this large
        return size / 3 / max((1 + np.clip(a @ chord, 0, 1)) / 2, 0.5)

    near = 1 - min(abs(hook), 60) / 90  # a short handle keeps the turn at the end
    return np.array([start, start + way * handle(way), end - last * handle(last) * near, end])


def build(
    top=None,
    locks=None,
    place=None,
    *,
    parts=None,
    joins=None,
    whorl=None,
    center=None,
    folds=None,
    tip=None,
    step=0.14,
    thickness=0.08,
    loops=1,
    form=False,
    clear=None,
):
    """A closed cage as (verts, faces, creases, lock of every outer face, measured, edge lines).

    `top`: rows from the roots to the cut that all locks share, {"seams": one point more than locks, "off": one or a
    list, "round": how high the middle of a lock stands, as a share of its width}; the points of a seam become one
    cubic in space. `folds`: for every seam between two locks the angle between the normals on its two sides at the
    cut, in degrees, or None to leave it; a valley is positive. The view fixes a seam to the left, right and height,
    the fold then fixes how deep it lies. `locks`: {"name", "faces", "to": the point, "off", "curl"?, "tuck"?,
    "taper"?, "fork"?: share of the way where it splits, "tips"?: {"to", "off", "curl"?, "tuck"?, "taper"?} for every
    face}. `place(point, off)` puts a point of the drawing in front of the head. `step` is the length of a row.
    `loops` puts that many rows and columns where there was one: new edges on the same curves, so more faces never
    change the form, which a subdivision modifier would. `thickness` is how deep the sides are. `form` stops at the
    cut: the volume alone. `tip` is how every lock ends (see TIP and `finish`).

    `parts` makes one mesh out of several such pieces, in order around the head, each {"top", "locks", "place",
    "folds"?, "tip"?} read off the view that shows it best. Neighbours share the seam between them, point by point:
    the one that is cut higher says where it runs, the other goes on from there. `joins` are the folds of those seams.
    `whorl` is the point in space where every seam starts; `weld` makes it one point. `center` of the head: locks rise
    away from it, not toward the viewer, so pieces from different views agree about what is outside. `clear(point)` is
    how far a point is outside the head: the lower half of a lock with "bends": 2 is held off it (see `_read`).
    """
    parts = parts or [{"top": top, "locks": locks, "place": place, "folds": folds, "tip": tip}]
    joins = joins or [None] * (len(parts) - 1)
    if len(joins) != len(parts) - 1:
        raise ValueError(f"cage 的 joins 每两片之间一个角度，要 {len(parts) - 1} 个，不管的写 null")
    if center is None:
        spot, place = parts[0]["top"][-1]["seams"][0], parts[0]["place"]
        way = _unit(place(spot, 1) - place(spot, 0))
        up = lambda p: way  # noqa: E731
    else:
        up = lambda p: _unit(p - np.asarray(center, float))  # noqa: E731
    sheet = [_read(p, whorl, up, clear) for p in parts]
    _count_rows(sheet, step)
    seams, gaps = _seams(sheet)
    locks = [k | {"part": p} for p in sheet for k in p["locks"]]
    names = [k["name"] for k in locks]
    if len(set(names)) < len(names):
        raise ValueError(f"cage 里有同名的束：{sorted({n for n in names if names.count(n) > 1})}")
    wanted = [f for i, p in enumerate(sheet) for f in (*p["folds"], *joins[i : i + 1])]
    wide = [k["faces"] for k in locks]
    middles = _middles(seams, locks)

    def belly(k, r):
        first, full = locks[k]["part"]["round"]
        return first + (full - first) * np.sin(min(1, r / locks[k]["part"]["rows"]) * np.pi / 2)

    def crest(k, r, a, b):
        share, middle = r / locks[k]["part"]["rows"], (a + b) / 2
        return _lift(middles[k](r)[0], a, b, wide[k], up(middle) * belly(k, r), share)

    moved = _settle(seams, wanted, wide, crest, up)
    front, depth, ups, faces, owner, ends, lines = [], [], [], [], [], [], []

    def thin(width):  # deep as `thickness`, less where the lock gets narrow, without a corner between the two
        return 1 / np.hypot(1 / thickness, 1 / (0.8 * width + 1e-9))

    def add(points, up, size):
        front.extend(points)
        ups.extend(up)
        depth.extend(np.broadcast_to(size, len(points)))
        return list(range(len(front) - len(points), len(front)))

    def strip(row, new, k):
        for (a, d), (b, c) in zip(pairwise(row), pairwise(new), strict=True):
            faces.append((a, b, c, d))
            owner.append(k)
        return new

    most = max(k["part"]["rows"] for k in locks) * loops
    edge = [
        _moved(s, far, np.arange(s["rows"] * loops + 1) / loops, up)
        for s, far in zip(seams, moved, strict=True)
    ]
    whole = np.zeros(most + 1)  # how wide the sheet is at every row
    for k, lock in enumerate(locks):
        n = lock["part"]["rows"] * loops + 1
        whole[:n] += np.linalg.norm(edge[k + 1][:n] - edge[k][:n], axis=1)
    grids = []  # of every lock: its rows from the roots to the cut, its first column that of its neighbour
    for k, lock in enumerate(locks):
        n, grid = wide[k] * loops, []
        for r in range(lock["part"]["rows"] * loops + 1):
            a, b = edge[k][r], edge[k + 1][r]
            t = np.linspace(0, 1, n + 1)[:, None]
            flat = a * (1 - t) + b * t
            points = flat + crest(k, r / loops, a, b) * 4 * t * (1 - t)
            out = [up(p) for p in flat]
            old = [grids[k - 1][r][-1]] if k and r < len(grids[k - 1]) else []
            size = thin(whole[r] if whorl is None else max(whole[r], whole[loops]))
            grid.append(old + add(list(points[len(old) :]), out[len(old) :], size))
        for a, b in pairwise(grid):
            strip(a, b, k)
        grids.append(grid)

    def grow(row, control, belly, spec, k, pace, until=1.0, widen=0.0, lift=None):
        """Faces along a middle line from a row to its point; gives the last row, the way there and the middle line. The
        line runs over the crest: `lift` is how far it lies above the straight between the two sides of the row. The shape
        of that row and `widen`, how its two ends were moving apart, run on and fade, so nothing shows at the cut."""
        left, right = front[row[0]], front[row[-1]]
        way, spot, off = _slope(control, [0.0])[0], np.array(spec["to"], float), float(spec.get("off", 0.1))
        place = locks[k]["part"]["place"]
        out = _unit(place(spot, off + 1) - place(spot, off))
        size, at = _even(control, until)
        ts = at(np.linspace(0, 1, max(2, round(size / pace)) * loops + 1))[1:]
        side, broad, taper, n = (
            _unit(right - left),
            np.linalg.norm(right - left),
            float(spec.get("taper", 2)),
            len(row) - 1,
        )
        frame = np.array([side, _unit(np.cross(_unit(way), side)), _unit(way)])
        bent = np.array([front[i] - left - (right - left) * c / n for c, i in enumerate(row)])
        bent = bent @ np.linalg.pinv(frame) / broad
        back, deep = np.array([ups[i] for i in row]), np.array([depth[i] for i in row])
        rise = np.zeros(3) if lift is None else lift @ np.linalg.pinv(frame) / broad
        middle = [_cubic(control, [0.0])[0], *_cubic(control, ts)]
        missed = middle[0] - (left + right) / 2 - (0 if lift is None else lift)
        for t, centre, slope in zip(ts, middle[1:], _slope(control, ts), strict=True):
            slope = _unit(slope)
            across = _unit(np.cross(out, slope))
            fade = (1 - t) ** 2 * (1 + 2 * t)
            across = _unit(side * fade + across * (1 - fade))
            up = _unit(np.cross(slope, across))
            share = 1 - t**taper
            width = POINT + (broad - POINT) * share
            high = min(belly, ROOF * n / loops)
            turned = np.array([across, up, slope])
            centre = centre - missed * fade
            if lift is not None:
                centre = centre - (rise @ turned * fade + up * high * (1 - fade)) * (width - POINT)
            apart = widen * size / until * t * (1 - t) ** 2
            points = [
                centre
                + (across * width + apart) * (c / n - 0.5)
                + bent[c] @ turned * width * fade
                + up * high * 4 * (c / n) * (1 - c / n) * width * (1 - fade)
                for c in range(n + 1)
            ]
            row = strip(
                row,
                add(
                    points,
                    [_unit(b * fade + up * (1 - fade)) for b in back],
                    deep * fade + thin(width) * (1 - fade),
                ),
                k,
            )
        curve = _cubic(control, at(np.linspace(0, 1, 25)))  # the same for any number of faces
        return row, _unit(_slope(control, [until])[0]), belly, (np.array(middle), curve)

    for k, lock in enumerate(locks if not form else []):
        row, above = grids[k][-1], grids[k][-1 - loops]
        full, control = lock["part"]["round"][1], lock["line"]
        way = (front[row[0]] + front[row[-1]] - front[above[0]] - front[above[-1]]) / 2
        _, start = middles[k](lock["part"]["rows"])
        control = _rest(control, start) if "lower" not in lock else lock["lower"]
        lift = crest(k, lock["part"]["rows"], front[row[0]], front[row[-1]])
        pace = np.linalg.norm(way)  # rows go on as far apart as they are at the cut
        begin, tips = len(front), lock.get("tips")
        now, before = (front[r[-1]] - front[r[0]] for r in (row, above))
        widen = (now - before) / np.linalg.norm(way)
        widen *= min(1, 0.5 / (np.linalg.norm(widen) + 1e-9))
        fork = float(lock.get("fork", 0.6)) if tips else 1.0
        row, way, full, middle = grow(row, control, full, lock, k, pace, fork, widen, lift)
        n = wide[k] * loops + 1
        sides = np.array(front[begin:]).reshape(-1, n, 3)
        lines.append(
            (sides[:, 0], sides[:, -1], _cubic(lock.get("lower", lock["line"]), np.linspace(0, 1, 49)))
        )
        if not tips:
            ends.append((names[k], middle))
        for c, tip in enumerate(tips or []):
            part = row[c * loops : (c + 1) * loops + 1]
            line = _path(front[part[0]], front[part[-1]], way, tip, lock["part"]["place"])
            *_, line = grow(part, line, 0.0, tip, k, pace)
            ends.append((f"{names[k]}.{c + 1}", line))
    front = np.array(front)
    if form:
        lines = [(front[[r[0] for r in grids[0]]], front[[r[-1] for r in grids[-1]]])]
    verts, closed, creases = _close(front, faces, ups, np.array(depth))
    joined, turned = {}, {}
    for k in range(1, len(locks)):
        name, r = f"{names[k - 1]}|{names[k]}", seams[k]["cut"] * loops
        one, two = grids[k - 1], grids[k]
        joined[name] = [row[0] for row in two[: r + 1]]
        at = two[r][0]
        turned[name] = {
            "angle": round(
                _fold(
                    *(front[i] for i in (one[r][-1 - loops], at, two[r][loops])),
                    front[at] - front[two[r - loops][0]],
                    ups[at],
                ),
                1,
            ),
            "off": round(float(seams[k]["off"] + moved[k]), 3),
            "wanted": wanted[k - 1],
        }
    measured = {
        "clumps": len(locks),
        "groups": names,
        "faces": len(faces),
        "tips": len(ends),
        "together": together([(n, curve) for n, (_, curve) in ends]),
        "ends": tip_ends([(n, curve) for n, (_, curve) in ends]),
        "wiring": wiring(front, faces)
        | {"bend": round(max((_bend(line) for _, (line, _) in ends), default=0), 1)},
        "folds": turned,
        "edges": shading(verts, closed, creases, joined, owner, names),
        "middles": {k["name"]: {"miss": round(k["miss"], 3), "length": round(k["length"], 3)} for k in locks},
        "gaps": {f"{names[k - 1]}|{names[k]}": round(gap, 3) for k, gap in gaps.items()},
        "roots": round(float(max(np.linalg.norm(e[0] - edge[0][0]) for e in edge)), 4),
        "pole": sorted({i for g in grids for i in g[0]}) if whorl is not None else [],
    }
    return verts, closed, creases, owner, measured, lines


def _path(left, right, way, spec, place):
    """The middle line of a lock from between these two points on along `way` to its point."""
    spot, off = np.array(spec["to"], float), float(spec.get("off", 0.1))
    start, end = (left + right) / 2, place(spot, off)
    slim = np.linalg.norm(end - start) / (SLIM * np.linalg.norm(right - left))
    turns = [float(spec.get(n, 0)) for n in ("curl", "tuck", "hook")]
    return arc(start, way, end, _unit(place(spot, off + 1) - end), *turns[:2], turns[2] * min(1, slim))


def _lift(crest, left, right, faces, round_, share):
    """How far the crest lies above the straight between two sides, from the middle line; no more than their distance and
    the number of `faces` between them can carry without a roof. Right at the roots a lock is narrower than the line is
    exact, so there it is simply round (`round_`, out of the head) and the line takes over by half of the way."""
    size = np.linalg.norm(right - left)
    lead = min(1, 2 * share)
    lead = lead * lead * (3 - 2 * lead)
    lift = (crest - (left + right) / 2) * lead + round_ * size * (1 - lead)
    most = ROOF * faces * size + 1e-12
    return lift / (1 + (np.linalg.norm(lift) / most) ** 4) ** 0.25


def _rest(control, t):
    """What is left of a cubic from the parameter `t` on, as a cubic."""
    a, b, c, d = control
    ab, bc, cd = a + (b - a) * t, b + (c - b) * t, c + (d - c) * t
    abc, bcd = ab + (bc - ab) * t, bc + (cd - bc) * t
    return np.array([abc + (bcd - abc) * t, bcd, cd, d])


def _middles(seams, locks):
    """For every lock the point of its middle line that lies across from any row of its two sides, and where on the line."""

    def of(k, lock):
        fine = np.linspace(0, 1, 801)
        line, found = _cubic(lock["line"], fine), {}

        def at(r):
            if r not in found:
                between = sum(seams[i]["at"](np.array([float(r)]))[0] for i in (k, k + 1)) / 2
                n = np.linalg.norm(line - between, axis=1).argmin() if r else 0
                if "lower" in lock and r == lock["part"]["rows"]:
                    n = len(fine) - 1
                found[r] = line[n], fine[n]
            return found[r]

        return at

    return [of(k, lock) for k, lock in enumerate(locks)]


def _read(part, whorl, up, clear=None):
    """One piece as numbers: its locks finished, every seam as one cubic in space, and of every lock its middle line: one
    cubic from the root to the point. That line leads; the sides only say how wide the lock is around it. A lock that goes
    over the whole head and then turns back along the cheek is more than one cubic can do: "bends": 2 gives it two, one to
    the cut and one from there on in the same direction."""
    top, locks, place, folds = part["top"], part["locks"], part["place"], part.get("folds")
    if len(top) < 2 or not locks or any(len(r["seams"]) != len(locks) + 1 for r in top):
        raise ValueError(f"cage 的 top 至少两排，每排 seams 是束数加一（{len(locks) + 1}）个点")
    locks = finish(locks, top[-1]["seams"], part.get("tip") or {})
    locks = [
        k | {"name": str(k.get("name", i + 1)), "faces": int(k.get("faces", 2))} for i, k in enumerate(locks)
    ]
    wide = [k["faces"] for k in locks]
    if min(wide) < 1 or max(wide) > FACES:
        raise ValueError(f"cage 每束横向 1 到 {FACES} 格；形定了再整圈加线")
    for lock in locks:
        n = lock["faces"]
        if len(lock.get("tips", [None] * n)) != n or not 0 < lock.get("fork", 0.6) < 1:
            raise ValueError(
                f"cage 的束 {lock['name']}：写了 tips 就要和 faces 一样多（{n}），fork 在 0 和 1 之间"
            )
    if folds is not None and len(folds) != len(locks) - 1:
        raise ValueError(f"cage 的 folds 每条接缝一个角度，要 {len(locks) - 1} 个，不管的写 null")
    offs = [np.broadcast_to(np.asarray(r["off"], float), len(r["seams"])) for r in top]
    curves, sides = [], []
    for i in range(len(locks) + 1):
        points = [place(np.array(r["seams"][i], float), off[i]) for r, off in zip(top, offs, strict=True)]
        curves.append(fit(points if whorl is None else [np.asarray(whorl, float), *points]))
        sides.append(points)
    for k, lock in enumerate(locks):
        if "line" in lock:  # read off the drawing, [x, y, off] from the roots down
            crest = [place(np.array(p[:2], float), float(p[2])) for p in lock["line"]]
        else:  # halfway between the sides, as high as `round` says
            crest = []
            for a, b, row in zip(sides[k], sides[k + 1], top, strict=True):
                high = min(float(row.get("round", 0)), ROOF * lock["faces"]) * np.linalg.norm(b - a)
                crest.append((a + b) / 2 + up((a + b) / 2) * high)
        crest = np.array(crest if whorl is None else [np.asarray(whorl, float), *crest])
        upper = fit(crest)
        wide_here = (sides[k + 1][-1] - sides[k][-1]) / 2
        lower = _path(crest[-1] - wide_here, crest[-1] + wide_here, _slope(upper, [1.0])[0], lock, place)
        if lock.get("bends", 1) not in (1, 2):
            raise ValueError(f"cage 的束 {lock['name']}：bends 只能是 1 或 2")
        if lock.get("bends") == 2:
            lock["line"], lock["lower"] = upper, lower if clear is None else _held_off(lower, clear, up)
            line = np.vstack([_cubic(c, np.linspace(0, 1, 101)) for c in (upper, lower)])
            lock["miss"] = float(max(np.linalg.norm(line - p, axis=1).min() for p in crest))
            lock["length"] = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
            continue
        share = np.linspace(0, 1, 25)
        whole = np.vstack([_cubic(upper, share), _cubic(lower, share)[1:]])
        lock["line"] = fit(whole, _unit(lower[3] - lower[2]))
        line = _cubic(lock["line"], np.linspace(0, 1, 201))
        lock["miss"] = float(max(np.linalg.norm(line - p, axis=1).min() for p in crest))
        lock["length"] = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
    return {
        "locks": locks,
        "place": place,
        "folds": folds or [None] * (len(locks) - 1),
        "curves": curves,
        "sizes": [_even(c, 1)[0] for c in curves],
        "offs": offs[-1],
        "last": top[-1]["seams"],
        "round": (float(top[0].get("round", 0)), float(top[-1].get("round", 0))),
    }


def _held_off(control, clear, up, least=0.06):
    """The cubic with its second handle moved until the whole line is outside the head. Its start, its direction there and
    its point stay."""
    control = np.array(control)
    share = np.linspace(0, 1, 17)[1:-1]
    for _ in range(40):
        points = _cubic(control, share)
        deep = least - np.array([clear(p) for p in points])
        worst = deep.argmax()
        if deep[worst] < 0.002:
            break
        control[2] += up(points[worst]) * deep[worst] * 1.5
    return control


def _count_rows(sheet, step):
    """How many rows every piece gets. Pieces cut at the same place get the same; one that hangs lower gets those of
    its neighbour and as many more as it takes to its own cut, so that all rows run on across the shared seams."""
    far = [np.linalg.norm(a["curves"][-1][-1] - b["curves"][0][-1]) for a, b in pairwise(sheet)]
    groups = [[0]]
    for i, gap in enumerate(far, 1):
        if gap < 0.75 * step:
            groups[-1].append(i)
        else:
            groups.append([i])
    size = [float(np.mean([s for i in g for s in sheet[i]["sizes"]])) for g in groups]
    rows = {}
    for g in sorted(range(len(groups)), key=lambda g: size[g]):
        rows[g] = max(2, round(size[g] / step))
        above = [(rows[n], far[max(groups[min(n, g)])]) for n in (g - 1, g + 1) if n in rows and n != g]
        if above:
            rows[g] = max(n + max(1, round(gap / step)) for n, gap in above)
        for i in groups[g]:
            sheet[i]["rows"] = rows[g]


def _seams(sheet):
    """All seams from the first piece to the last: `at` gives the points at any rows, `cut` is the row down to which
    both sides hang together. Also how far apart the two pieces drew the seam they share."""

    def alone(part, i):
        control = part["curves"][i]
        _, share = _even(control, 1)
        return {
            "rows": part["rows"],
            "cut": part["rows"],
            "off": part["offs"][i],
            "at": lambda r: _cubic(control, share(np.asarray(r) / part["rows"])),
        }

    def shared(one, two):
        short, i, long, j = (one, -1, two, 0) if one["rows"] <= two["rows"] else (two, 0, one, -1)
        seam, n = alone(short, i), short["rows"]
        if long["rows"] == n:
            return seam
        start, end = short["curves"][i][-1], long["curves"][j][-1]
        size = np.linalg.norm(end - start) / 3
        ways = [_unit(_slope(c, [1.0])[0]) for c in (short["curves"][i], long["curves"][j])]
        control = np.array([start, start + ways[0] * size, end - ways[1] * size, end])
        _, share = _even(control, 1)
        upper = seam["at"]

        def at(r):
            r = np.asarray(r, float)
            low = _cubic(control, share(np.clip((r - n) / (long["rows"] - n), 0, 1)))
            return np.where((r <= n)[:, None], upper(np.minimum(r, n)), low)

        return seam | {"rows": long["rows"], "at": at}

    out, gaps = [alone(sheet[0], 0)], {}
    for p, part in enumerate(sheet):
        out += [alone(part, i) for i in range(1, len(part["locks"]))]
        if p + 1 == len(sheet):
            out.append(alone(part, -1))
            break
        out.append(shared(part, sheet[p + 1]))
        fine = np.linspace(0, 1, 65)
        one, two = _cubic(part["curves"][-1], fine), _cubic(sheet[p + 1]["curves"][0], fine)
        if len(one) and part["rows"] > sheet[p + 1]["rows"]:
            one, two = two, one
        gaps[len(out) - 1] = float(np.linalg.norm(one[:, None] - two[None], axis=2).min(1).max())
    return out, gaps


def _moved(seam, far, rows, up):
    """The points of a seam at these rows, lifted by `far` at the cut and by less and less toward the roots."""
    points = seam["at"](rows)
    rise = far * np.sin(np.minimum(1, rows / seam["cut"]) * np.pi / 2) ** 2
    return points + np.array([up(p) for p in points]) * rise[:, None]


def weld(verts, faces, creases, pole):
    """Make the roots one point in front and one behind: (verts, faces, which faces are left, creases). The faces of
    the first row become triangles that keep the order of their corners; the walls between the roots are gone."""
    half, first = len(verts) // 2, min(pole)
    to = {i + x: first + x for i in pole for x in (0, half)}
    left = [i for i in range(len(verts)) if to.get(i, i) == i]
    number = {old: new for new, old in enumerate(left)}
    at = lambda i: number[to.get(i, i)]  # noqa: E731
    out, kept = [], []
    for i, f in enumerate(faces):
        face = tuple(dict.fromkeys(at(v) for v in f))
        if len(face) > 2:
            out.append(face)
            kept.append(i)
    held = {tuple(sorted((at(a), at(b)))): c for (a, b), c in creases.items() if at(a) != at(b)}
    return np.asarray(verts)[left], out, kept, held


def _fold(before, at, after, along, up):
    """The angle between the normals of the two faces that meet in a line along `along`; positive in a valley."""
    one, two = _unit(np.cross(along, at - before)), _unit(np.cross(along, after - at))
    one, two = (n if n @ up > 0 else -n for n in (one, two))
    turn = np.degrees(np.arccos(np.clip(one @ two, -1, 1)))
    return float(turn if (after - at) @ one > 0 else -turn)


def _settle(seams, folds, wide, crest, up):
    """How far every seam has to move off the head so that the two faces beside it meet at the wanted fold. The middle
    lines stay where they are: the sides follow them."""
    moved = np.zeros(len(seams))
    at = lambda k, r: _moved(seams[k], moved[k], np.array([float(r)]), up)[0]  # noqa: E731

    def beside(k, side, r):  # the point of the low cage next to seam k at its cut, in lock k - 1 or k
        a, b, lock = (k - 1, k, k - 1) if side < 0 else (k, k + 1, k)
        one, two, n = at(a, r), at(b, r), wide[lock]
        t = 1 - 1 / n if side < 0 else 1 / n
        return one * (1 - t) + two * t + crest(lock, r, one, two) * 4 * t * (1 - t)

    for _ in range(40):
        most = 0.0
        for k, want in enumerate(folds, 1):
            if want is None:
                continue
            r = seams[k]["cut"]
            above, here = at(k, r - 1), at(k, r)
            one, two = beside(k, -1, r), beside(k, 1, r)
            miss = np.radians(want - _fold(one, here, two, here - above, up(here)))
            far = miss / (1 / np.linalg.norm(here - one) + 1 / np.linalg.norm(two - here))
            low = max(moved[k] - np.clip(far, -0.03, 0.03), 0.02 - seams[k]["off"])  # never into the head
            most, moved[k] = max(most, abs(low - moved[k])), low
        if most < 1e-5:
            break
    return moved


def tip_ends(ends):
    """How every point ends: its length, how far it turns in all and in its last third, and whether it bends one way."""
    out = {}
    for name, line in ends:
        ways = np.diff(line, axis=0)
        sizes = np.linalg.norm(ways, axis=1)
        ways /= sizes[:, None]
        turns = np.cross(ways[:-1], ways[1:])
        size = np.degrees(np.arcsin(np.clip(np.linalg.norm(turns, axis=1), 0, 1)))
        main = turns.sum(0)
        against = size[turns @ main < 0].sum()
        last = np.cumsum(sizes)[:-1] > sizes.sum() * 2 / 3
        out[name] = {
            "length": round(float(sizes.sum()), 3),
            "turn": round(float(size.sum()), 1),
            "hook": round(float(size[last].sum()), 1),
            "wavy": bool(against > 3),
        }
    return out


def together(ends, least=0.12):
    """Neighbouring tips that still go the same way over the same length, so they read as one flat edge with nicks.

    `ends` is (name, middle line from the cut to the point). How far the two points drift from each other after the
    cut, in space, is measured against the longer of the two; direction, length and depth all count.
    """
    out = []
    for (one, a), (two, b) in pairwise(ends):
        size = max(np.linalg.norm(np.diff(w, axis=0), axis=1).sum() for w in (a, b))
        if np.linalg.norm((a[-1] - a[0]) - (b[-1] - b[0])) < least * size:
            out.append([one, two])
    return out


def wiring(verts, faces):
    """What subdivision will make worse: long faces, rows that jump in size, faces that are twisted."""
    faces = [f for f in faces if np.linalg.norm(verts[f[0]] - verts[f[3]]) > 1e-9]  # not the fan at the whorl
    p = np.asarray(verts)[np.array(faces)]
    down = (np.linalg.norm(p[:, 1] - p[:, 0], axis=1) + np.linalg.norm(p[:, 2] - p[:, 3], axis=1)) / 2
    wide = (np.linalg.norm(p[:, 3] - p[:, 0], axis=1) + np.linalg.norm(p[:, 2] - p[:, 1], axis=1)) / 2
    upper = {(f[0], f[3]): i for i, f in enumerate(faces)}
    after = [(i, upper[f[1], f[2]]) for i, f in enumerate(faces) if (f[1], f[2]) in upper]
    jump = [max(down[i] / down[j], down[j] / down[i]) for i, j in after]
    one, two = np.cross(p[:, 1] - p[:, 0], p[:, 3] - p[:, 0]), np.cross(p[:, 3] - p[:, 2], p[:, 1] - p[:, 2])
    flat = (one * two).sum(1) / (np.linalg.norm(one, axis=1) * np.linalg.norm(two, axis=1) + 1e-12)
    return {
        "long": round(float(np.median(np.maximum(down / wide, wide / down))), 2),
        "jump": round(float(max(jump, default=1)), 2),
        "twist": round(float(np.degrees(np.arccos(np.clip(flat, -1, 1))).max()), 1),
    }


def _angles(verts, faces):
    """The angle between the two faces at every edge of a closed mesh, in degrees: {(low, high): angle}."""
    p = np.asarray(verts)[np.array(faces)]
    out = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    out /= np.linalg.norm(out, axis=1)[:, None] + 1e-12
    pair = {}
    for i, f in enumerate(faces):
        for e in pairwise((*f, f[0])):
            pair.setdefault(tuple(sorted(e)), []).append(i)
    return {e: float(np.degrees(np.arccos(np.clip(out[a] @ out[b], -1, 1)))) for e, (a, b) in pair.items()}


def shading(verts, faces, creases, seams, owner, names):
    """Which edges are hard, by number: the outline of every lock always, a seam of the joined sheet when the two
    locks meet there at more than HARD degrees on average or SMEAR anywhere, as one whole line and never in dashes. Adds the hard seams to
    `creases`; `smeared` names the locks with soft edges bent so far that their shading smears: they need one more
    face across, or a smaller `round`. `steep` is the same from row to row: a gentler end or a shorter `step`."""
    angles, count, told = _angles(verts, faces), len(verts) // 2, {}
    for name, line in seams.items():
        own = [tuple(sorted(e)) for e in pairwise(line)]
        bent = [angles[e] for e in own]
        hard = bool(np.mean(bent) > HARD or max(bent) > SMEAR)
        told[name] = {"angle": round(float(np.mean(bent)), 1), "most": round(max(bent), 1), "hard": hard}
        if hard:
            creases.update({(a + x, b + x): 1.0 for a, b in own for x in (0, count)})
    soft = {e: a for e, a in angles.items() if e not in creases}
    over, steep = set(), set()
    for f, k in zip(
        faces, owner * 2, strict=False
    ):  # the skin and its back come first; edges 0 and 2 run down
        for i, e in enumerate(pairwise((*f, f[0]))):
            if soft.get(tuple(sorted(e)), 0) > SMEAR:
                (steep if i % 2 else over).add(names[k])
    return {
        "hard": len(creases),
        "soft_most": round(max(soft.values()), 1),
        "smeared": sorted(over),
        "steep": sorted(steep),
        "seams": told,
    }


def shade(verts, faces, hard, skin, rounds=40):
    """Normals for toon shading, one for every corner of every face, and how uneven they were and are.

    A two-tone shadow turns any small jump of the normals into a kink, so along every lock they are evened out, while
    the roots, the points, the round from side to side and the `hard` edges stay. The first `skin` faces run down the
    locks from their first edge to their third, and as many after them are their backs. Uneven is the largest angle
    between a normal and the middle of those above and below it."""
    p = np.asarray(verts)[np.array(faces)]
    flat = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    leader = np.arange(4 * len(faces))

    def find(i):
        while leader[i] != i:
            leader[i] = i = leader[leader[i]]
        return i

    seen = {}
    for i, f in enumerate(faces):
        for c in range(4):
            a, b = f[c], f[(c + 1) % 4]
            here = {a: 4 * i + c, b: 4 * i + (c + 1) % 4}
            other = seen.setdefault((min(a, b), max(a, b)), here)
            if other is not here and (min(a, b), max(a, b)) not in hard:
                for v in (a, b):
                    leader[find(here[v])] = find(other[v])
    _, group = np.unique([find(i) for i in range(len(leader))], return_inverse=True)
    normal = np.zeros((group.max() + 1, 3))
    np.add.at(normal, group, np.repeat(flat, 4, 0))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    g = group.reshape(-1, 4)
    front, back = g[:skin], g[skin : 2 * skin, ::-1]
    pairs = np.vstack([q for s in (front, back) for q in (s[:, [0, 1]], s[:, [3, 2]])])

    def beside():
        total, count = np.zeros((2, *normal.shape)), np.zeros((2, len(normal)))
        for way, (here, there) in enumerate((pairs.T, pairs.T[::-1])):
            np.add.at(total[way], here, normal[there])
            np.add.at(count[way], here, 1)
        inner = (count > 0).all(0)
        middle = (total / np.maximum(count, 1)[..., None]).sum(0)
        return inner, middle / np.maximum(np.linalg.norm(middle, axis=1), 1e-12)[:, None]

    def uneven():
        inner, middle = beside()
        return round(float(np.degrees(np.arccos(np.clip((normal * middle).sum(1), -1, 1)))[inner].max()), 2)

    before = uneven()
    for _ in range(rounds):
        inner, middle = beside()
        normal[inner] += middle[inner]
        normal[inner] /= np.linalg.norm(normal[inner], axis=1)[:, None]
    return normal[group], {"before": before, "after": uneven()}


def unwrap(verts, faces, owner, lines, skin):
    """UVs that follow the locks, one row of (u, v) per corner of every face, all inside 0..1.

    v runs along the middle line from the root (1) down, by length and alike for every lock, so a gradient or a band
    of light painted across the sheet goes round the whole head. Every lock has a strip of its own as wide as it is:
    the outer skins side by side on the left half, the inner skins and the narrow sides on the right."""
    verts, half = np.asarray(verts, float), 0.5
    middles = [np.asarray(q[2], float) for q in lines]
    long = [np.r_[0, np.cumsum(np.linalg.norm(np.diff(m, axis=0), axis=1))] for m in middles]
    most = max(x[-1] for x in long)
    places, reach = [], {}
    for face, k in zip(faces, owner, strict=True):
        p, m = verts[list(face)], middles[k]
        near = np.linalg.norm(p[:, None] - m[None], axis=2).argmin(1)
        sides = [np.asarray(q, float) for q in lines[k][:2]]
        rows = np.minimum(near * len(sides[0]) // len(m), len(sides[0]) - 1)
        across = sides[1][rows] - sides[0][rows]
        size = np.linalg.norm(across, axis=1)
        widest = np.linalg.norm(sides[1] - sides[0], axis=1).argmax()
        across[size < 1e-6], size[size < 1e-6] = sides[1][widest] - sides[0][widest], 1
        across /= np.linalg.norm(across, axis=1)[:, None]
        ahead = np.gradient(m, axis=0)[near]
        ahead /= np.linalg.norm(ahead, axis=1)[:, None] + 1e-12
        off = p - m[near]
        u = (off * across).sum(1)
        v = -(long[k][near] + (off * ahead).sum(1)) / most
        places.append((u, v))
        low, high = reach.get(k, (0, 0))
        reach[k] = min(low, u.min()), max(high, u.max())
    gap = 0.004
    names = sorted(reach)
    wide = sum(reach[k][1] - reach[k][0] for k in names)
    scale, start, at = (half - gap * (len(names) + 1)) / wide, {}, gap
    for k in names:
        start[k] = at - reach[k][0] * scale
        at += (reach[k][1] - reach[k][0]) * scale + gap
    out, top = [], max(v.max() for _, v in places)
    low = min(v.min() for _, v in places)
    for n, ((u, v), k) in enumerate(zip(places, owner, strict=True)):
        up = gap + (v - low) / (top - low) * (1 - 2 * gap)
        out.append(np.stack([u * scale + start[k] + (0 if n < skin else half), up], 1))
    return out


def _bend(line):
    """The largest turn from one row to the next, in degrees."""
    ways = np.diff(line, axis=0)
    ways /= np.linalg.norm(ways, axis=1)[:, None]
    return float(np.degrees(np.arccos(np.clip((ways[1:] * ways[:-1]).sum(1), -1, 1))).max(initial=0))


def _close(front, faces, ups, depth):
    """The skin, the same skin behind it and walls between, so a lock has real sides, as deep as `depth`
    says at every point. A whole row goes back along one way (`ups`); along the normal of every point the back of a
    narrow lock would run through itself. The edges between front, side and back are hard."""
    count, edges = len(front), {}
    for i, f in enumerate(faces):
        a, b, c, d = front[list(f)]
        if np.linalg.norm(np.cross(c - a, d - b)) < 1e-12:
            raise ValueError("cage 里有压成一个点的面；尖上左右两点也要隔开一点")
        for e in zip(f, (*f[1:], f[0]), strict=True):
            edges[e] = i
    rim = [e for e in edges if e[::-1] not in edges]
    verts = np.vstack([front, front - np.array(ups) * depth[:, None]])
    walls = [(b, a, a + count, b + count) for a, b in rim]
    creases = {}
    for a, b in rim:
        for x in (0, count):
            creases[min(a, b) + x, max(a, b) + x] = 1.0
    ways = {}
    for a, b in rim:
        way = _unit(front[b] - front[a])
        ways.setdefault(a, []).append(way)
        ways.setdefault(b, []).append(way)
    # Where the outline turns sharply (a point, the end of a cut, a corner of the roots) the corner itself is held.
    creases |= {(i, i + count): 1.0 for i, w in ways.items() if min(a @ b for a in w for b in w) < 0.7}
    return verts, faces + [tuple(i + count for i in f[::-1]) for f in faces] + walls, creases
