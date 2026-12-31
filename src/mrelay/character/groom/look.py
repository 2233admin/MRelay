# SPDX-License-Identifier: GPL-3.0-only
"""Holding the hair against the drawing: where every view of the picture lies over the model, pictures of both on top of
each other, how far every lock is off in pixels, and a correction that is computed and not guessed."""

from __future__ import annotations

import json
from uuid import uuid4

import numpy as np

from ...core.ops import REGISTRY, Operation, Param, Result, project_path
from ...vision import photo, pixels
from . import author, live, ops, props, sheet, store, strand, style, trace, views

SKIN, REST, HAIR = 0, 1, 2  # who owns a pixel: the skin, other things in the scene, from here on the locks
PALE = ((0.98, 0.88, 0.82), (0.80, 0.82, 0.86))
MOST = 8_000_000  # pixels of one enlarged view


def _picture(rgb):
    from ...blender.prefs import project_root

    name = f".mrelay/renders/hair-{uuid4().hex[:8]}.png"
    target = project_root() / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(photo.encode_png(np.asarray(rgb, float), color=True))
    return name


def _sheet(path):
    from ...blender.prefs import project_root

    return photo.on_paper(photo.load(project_path(path, project_root())))


def _row(pictures):
    tall = max(p.shape[0] for p in pictures)
    pictures = [np.pad(p, ((0, tall - p.shape[0]), (0, 0), (0, 0)), constant_values=1.0) for p in pictures]
    line = np.full((tall, 2, 3), 0.6)
    return np.concatenate([q for p in pictures for q in (p, line)][:-1], 1)


def _calibrated(scene, need=True):
    seen, colours = views.load(scene.get(author.VIEWS, ""))
    if need and not seen:
        raise ValueError("还没有标定设定图，先用 groom.views")
    return seen, colours


def unheld(scene, names):
    """Those of the views that are not held back for `groom.versus`."""
    held = json.loads(scene.mrelay_groom.held or "[]")
    return [n for n in names if n not in held]


# ---------------------------------------------------------------- what is in the scene
def _things(context, where, smooth=False):
    """Everything one sees, in head units: points, triangles, owner of each, the names and colours of the owners, and
    which face every triangle is of. Hair is shown as it is modelled, low; `smooth` shows it with its modifiers.
    What is hidden is left out, but for the head: the drawing is lined up with it, and it covers the hair behind it."""
    scene, state = context.scene, context.scene.mrelay_groom
    graph = context.evaluated_depsgraph_get()
    points, tri, owner, names, colours, n = [], [], [], ["皮肤", "别的"], [*PALE], 0
    cells, many = [], 0
    skin, part = {state.head, state.body}, 0
    for o in sorted(scene.objects, key=lambda o: o.name):
        if o.type != "MESH" or author.SHOWN in o or author.ONE in o:
            continue
        if o != state.head and not o.visible_get():
            continue
        seen = o if store.is_hair(o) and not smooth else o.evaluated_get(graph)
        mesh = seen.to_mesh()
        try:
            if not len(mesh.polygons):
                continue
            p = np.empty(len(mesh.vertices) * 3, np.float32)
            mesh.vertices.foreach_get("co", p)
            m = np.array(seen.matrix_world)
            p = p.reshape(-1, 3).astype(float) @ m[:3, :3].T + m[:3, 3]
            mesh.calc_loop_triangles()
            t, face = (np.empty(len(mesh.loop_triangles) * k, np.int32) for k in (3, 1))
            mesh.loop_triangles.foreach_get("vertices", t)
            mesh.loop_triangles.foreach_get("polygon_index", face)
            who = np.full(len(face), SKIN if o in skin else REST)
            cells.append(face + many)
            many += len(mesh.polygons)
            if store.is_hair(o) and "hair_lock" in mesh.attributes:
                head = json.loads(o[store.KEY])
                who = store._get(mesh, "hair_lock", "value")[face] + len(names)
                plate = author.MINE in o and any(
                    g["id"] == o[author.MINE] and g["kind"] == "base" for g in author.read(scene)["groups"]
                )
                whole = {}  # the points of one end are one lock: the same colour, a little lighter or darker
                for name in head["name"]:
                    names.append(name)
                    own = whole.setdefault(sheet.lock_of(name), [len(whole), 0])
                    own[1] += 1
                    tint = views.colour_of(own[0], part) * (1 - 0.13 * (own[1] - 1))
                    colours.append(np.array([0.59, 0.54, 0.51]) if plate else tint)
                part += 1
        finally:
            seen.to_mesh_clear()
        points.append((p - where.middle) * where.scale + store.MIDDLE)
        tri.append(t.reshape(-1, 3) + n)
        owner.append(who)
        n += len(p)
    return (
        *(np.concatenate(q) for q in (points, tri, owner)),
        names,
        np.array(colours),
        np.concatenate(cells),
    )


def without(things, gone, state):
    """What one sees when some hair is lifted off: locks by name with all their points, or whole groups."""
    points, tri, owner, names, tint, cell = things
    of = {r.name: r.group for r in state.locks}
    hidden = [i for i, n in enumerate(names) if i >= HAIR and {n, sheet.lock_of(n), of.get(n)} & set(gone)]
    known = {
        q for i in range(HAIR, len(names)) for q in (names[i], sheet.lock_of(names[i]), of.get(names[i]))
    }
    if wrong := [n for n in gone if n not in known]:
        raise ValueError(f"没有叫 {'、'.join(wrong)} 的发束或组")
    keep = ~np.isin(owner, hidden)
    return points, tri[keep], owner[keep], names, tint, cell[keep]


def _window(things, only_hair=True):
    """The same window for every view, round the hair and the head."""
    points, tri, owner, *_ = things
    mine = points[np.unique(tri[(owner >= HAIR) | (owner == SKIN)])] - store.MIDDLE
    hair = points[np.unique(tri[owner >= HAIR])] - store.MIDDLE if (owner >= HAIR).any() else mine[:0]
    half = store.HEAD / 2
    if only_hair and len(hair):
        low, high = min(hair[:, 2].min(), -half), max(hair[:, 2].max(), half)
        wide = max(np.hypot(hair[:, 0], hair[:, 1]).max(), half)
    else:
        low, high, wide = -half, half, half
    edge = 0.06 * store.HEAD
    return (-wide - edge, low - edge, wide + edge, high + edge)


def _boxed(text, view, things):
    if not text:
        return _window(things)
    box = author._json(text, "框", list)
    if len(box) != 4 or not all(views._number(v) for v in box) or box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("box 写成 [左, 上, 右, 下]，原图像素")
    q = np.array(box, float)
    return (
        (q[0] - view.x) / view.scale,
        (view.y - q[3]) / view.scale,
        (q[2] - view.x) / view.scale,
        (view.y - q[1]) / view.scale,
    )


# ---------------------------------------------------------------- where the drawing lies
def _views(context, values):
    path = values.get("path") or ""
    told = author._json(values.get("views") or "{}", "views", dict)
    if not told:
        if not path:
            raise ValueError("给出设定图；不写 views 就先出一张带格子的图，从上面读像素")
        rgb = _sheet(path)
        size = min(1600, max(rgb.shape[1], 900))
        flat = views.View(0, 0, 0, 1)
        box = (0, -rgb.shape[0], rgb.shape[1], 0)
        board = views.crop(rgb, flat, box, size)
        step = views.grid(board, flat, box, size)
        return Result(
            True,
            f"原图 {rgb.shape[1]}×{rgb.shape[0]}，格子每 {step} 像素。从上面读出每个视图的列和两个高度的行，再标定",
            {"picture": _picture(board), "size": [rgb.shape[1], rgb.shape[0]]},
        )
    rows = author._json(values.get("rows") or "{}", "rows", dict)
    colours = author._json(values.get("colours") or "null", "colours", (dict, type(None)))
    author._place(context)
    state = context.scene.mrelay_groom
    where = live.frame(context.scene, [])
    head, body = (
        (store.skin(o)[0] - where.middle) * where.scale + store.MIDDLE if o is not None else None
        for o in (state.head, state.body)
    )
    seen, said = views.calibrate(views.marks(head, body), told, rows, where, path)
    sheets = {p: _sheet(p) for p in {v.path for v in seen.values()} if p}
    if len(sheets) < len({v.path for v in seen.values()}):
        raise ValueError("要给出设定图的路径")
    if colours is not None:
        _samples(colours, seen, sheets)
    things = _things(context, where)
    points, tri, owner, *_ = things
    bald = owner == SKIN
    box = _window(things, only_hair=False)
    box = (box[0] * 1.25, box[1] * 1.6, box[2] * 1.25, box[3] * 1.35)
    out = []
    for view in seen.values():
        board = views.crop(sheets[view.path], view, box, 520, views.between(view, seen.values()))
        who, depth, _ = views.render(points, tri[bald], owner[bald], view, box, 520)
        board[views.edges(who, np.where(np.isfinite(depth), 0, depth))] = (0.9, 0, 0)
        views.grid(board, view, box, 520)
        out.append(board)
    picture = _picture(_row(out))
    context.scene[author.VIEWS] = views.dump(seen, colours)  # only now: a call that failed changes nothing
    return Result(
        True,
        "；".join(
            [
                f"标定了 {'、'.join(seen)}。红线是现在这颗光头叠在图上：脸的边、下巴、鼻尖要对得上，对不上就改列和行再来",
                *said,
            ]
        ),
        {
            "picture": picture,
            "views": {k: v.data() for k, v in seen.items()},
            "pixels_per_head": {k: round(v.scale * store.HEAD, 1) for k, v in seen.items()},
        },
    )


def _samples(colours, seen, sheets):
    """{"hair": [[x, y], ..], "skin": [[x, y], ..]} -> the colours there, class by class."""
    rgb = sheets[(seen.get("front") or next(iter(seen.values()))).path]
    out = {}
    for n, key in ((1, "hair"), (2, "skin")):
        spots = colours.get(key)
        spots = [spots] if spots and views._number(spots[0]) else spots
        try:
            p = np.array(spots, float).round().astype(int).reshape(-1, 2)
            if not len(p) or (p < 0).any() or (p >= [rgb.shape[1], rgb.shape[0]]).any():
                raise ValueError
        except (TypeError, ValueError):
            raise ValueError(
                'colours 写成 {"hair": [[x, y], ...], "skin": [[x, y], ...]}：平涂处的像素，亮部暗部各点一处'
            ) from None
        out[n] = np.array(
            [np.median(rgb[max(y - 2, 0) : y + 3, max(x - 2, 0) : x + 3].reshape(-1, 3), 0) for x, y in p]
        )
    edge = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    out[3] = np.median(edge, 0)[None]
    least, i, j, a, b = min(
        (float(d.min()), i, j, *np.unravel_index(d.argmin(), d.shape))
        for i in out
        for j in out
        if i < j
        for d in [np.linalg.norm(out[i][:, None] - out[j][None], axis=2)]
    )
    if least < 0.06:
        named = {1: "hair", 2: "skin", 3: "底色"}
        other = named[j] if j == 3 else f"{named[j]} 第 {b + 1} 个点"
        raise ValueError(
            f"{named[i]} 第 {a + 1} 个点和{other}颜色几乎一样，分不开：看看它是不是点到了底色或衣服上；换个取色的地方，或不写 colours"
        )
    return out, least


def _classes(rgb, table, least):
    """1 hair, 2 skin, 3 paper, 0 none of them (lines, eyes, clothes)."""
    far = np.stack(
        [np.linalg.norm(rgb[:, :, None] - table[n][None, None], axis=3).min(2) for n in sorted(table)], -1
    )
    return np.where(far.min(-1) < max(0.55 * least, 0.05), far.argmin(-1) + 1, 0)


# ---------------------------------------------------------------- how far it is off
def _drawn(data):
    return [
        (g, s)
        for g in data["groups"]
        if g["kind"] == "draw" and g["show"]
        for s in g["strands"]
        if s.get("seen")
    ]


def measure(context, seen):
    """How far every lock that was drawn after the picture is from its lines now, the worst first."""
    data, out = author.read(context.scene), []
    objects, where = author._objects(context.scene), live.frame(context.scene, [])
    read = {}
    for g, s in _drawn(data):
        obj = objects.get(g["id"])
        if obj is None or not s.get("show", True):
            continue
        if g["id"] not in read:
            x = store.read(obj)
            read[g["id"]] = x, where.into(obj, x[0])
        x, points = read[g["id"]]
        if s["name"] not in x[5]["name"]:
            continue
        lock = x[5]["name"].index(s["name"])
        for name, line in s["seen"].items():
            if name not in seen:
                continue
            view = seen[name]
            now = views.lock_in(view, x, points, lock)
            if strand.settings(g["hair"], s.get("hair")).get("tuck"):
                now = trace.to_spot(now, line)
            off = views.apart(line, now)
            tall = view.scale * store.HEAD
            row = {"group": g["name"], "lock": s["name"], "view": name, "share": off["mean"] / tall}
            out.append(row | off | {"now": now, "drawn": line})
    step = traced(context.scene)
    table = trace.load(step.traced) if step else {}
    for obj in live.hair(context.scene) if table else ():
        x = store.read(obj)
        mine = [n for n in x[5]["name"] if n in table]
        points = where.into(obj, x[0]) if mine else None
        for lock in mine:
            for name, line in table[lock]["seen"].items():
                if name not in seen:
                    continue
                at = x[5]["name"].index(lock)
                now = views.lock_in(seen[name], x, points, at, trace.alone(x, at, table))
                now = trace.from_spot(now, line)
                off = views.apart(line, now)
                row = {"group": group_of(context, lock), "lock": lock, "view": name, "traced": True}
                row["share"] = off["mean"] / (seen[name].scale * store.HEAD)
                out.append(row | off | {"now": now, "drawn": line})
    return sorted(out, key=lambda r: -r["share"])


def calibrated(scene):
    """The names of the views a drawing is lined up with."""
    return list(views.load(scene.get(author.VIEWS, ""))[0])


def traced(scene):
    """The step of the stack that holds the drawn lines."""
    steps = [s for s in scene.mrelay_groom.steps if s.tool == "TRACE"]
    return steps[-1] if steps else None


def _way(d):
    x, y = d
    words = [f"偏{'右' if x > 0 else '左'} {abs(x):.0f}"] * (abs(x) >= 1) + [
        f"偏{'下' if y > 0 else '上'} {abs(y):.0f}"
    ] * (abs(y) >= 1)
    return "".join(words) or "对上"


def _told(rows, many=6):
    out = []
    for r in rows[:many]:
        wide = f"，宽是图上的 {r['wide']:.0%}" if "wide" in r else ""
        out.append(
            f"{r['lock']}（{r['view']}）平均差 {r['mean']:.1f} 像素，根{_way(r['root'])}，尖{_way(r['tip'])}{wide}"
        )
    return out


def group_of(context, lock):
    row = context.scene.mrelay_groom.locks.get(lock)
    return row.group if row else ""


def _clean(rows):
    return [
        {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ("now", "drawn")}
        for r in rows
    ]


def _clay(names, seen, things, owns, size, values):
    points, tri, owner, _, _, cell = things
    if values.get("hair_only"):
        keep = owner >= HAIR
        if not keep.any():
            raise ValueError("没有看得见的头发，先画出发束")
        tri, cell = tri[keep], cell[keep]
    pictures, drawings, sheets = [], [], {}
    for name in names:
        view = seen.get(name) or views.View(views.turn_of(name))
        box = _boxed(values.get("box"), view, things)
        if margin := values.get("margin"):
            extra = margin * store.HEAD
            box = (box[0] - extra, box[1] - extra, box[2] + extra, box[3] + extra)
        if size**2 * (box[3] - box[1]) / (box[2] - box[0]) > MOST:
            raise ValueError("灰模图太大，把框画宽一点，或把 size 写小")
        cells, depth, normal = views.render(points, tri, cell, view, box, size, smooth=True)
        hair = (cells >= 0) & (owns[cells] >= HAIR)
        pictures.append(views.clay(cells, depth, normal, view, hair))
        if view.path and len(drawings) < 2:
            if view.path not in sheets:
                sheets[view.path] = _sheet(view.path)
            drawings.append(
                views.crop(sheets[view.path], view, box, size, views.between(view, seen.values()))
            )
    if drawings:
        pictures.insert(0, (drawings[0], drawings[-1]))
    image = np.concatenate([_row(row) for row in zip(*pictures, strict=True)])
    return Result(
        True,
        "上排灰模，下排同角度布线" + ("，左边是原图" if drawings else ""),
        {"picture": _picture(image), "views": names},
    )


def _preview(context, where, smooth):
    if not smooth:
        return _things(context, where)
    added = []
    try:
        for obj in live.hair(context.scene):
            if obj.visible_get() and not any(
                m.type == "SUBSURF" and m.show_viewport and m.levels for m in obj.modifiers
            ):
                mod = obj.modifiers.new("预览细分", "SUBSURF")
                added.append((obj, mod))
                mod.levels = 1
        return _things(context, where, True)
    finally:
        for obj, mod in added:
            obj.modifiers.remove(mod)


def _look(context, values):
    seen, colours = _calibrated(context.scene, need=False)
    asked = author._names(values.get("views") or "")
    names = unheld(context.scene, asked or list(seen) or list(views.TURN))
    kept = "、".join(n for n in asked if n not in names)
    kept = kept and f"{kept} 是留出来验收的，这里不给看，用 groom.versus 比；要解除用 groom.versus held=无"
    if not names:
        raise ValueError(kept or "标定过的视图都留出来验收了；要看就用 groom.versus held=无 解除")
    author._leave_edit(context)
    author._place(context)
    where = live.frame(context.scene, [])
    smooth = values.get("smooth", False)
    things = _preview(context, where, smooth)
    if values.get("hide"):
        things = without(things, author._names(values["hide"]), context.scene.mrelay_groom)
    points, tri, owner, locks, tint, cell = things
    owns = np.zeros(cell.max() + 1, int)
    owns[cell] = owner
    size, what = values.get("size", 420), values.get("what", "ALL")
    if values.get("box") and len(names) != 1:
        raise ValueError("用 box 放大时只看一个视图")
    if values.get("box") and names[0] not in seen:
        raise ValueError("box 是原图像素，这个视图没有标定")
    if len(names) > 8 or len(names) * size > 4000:
        raise ValueError("一次看的太多，减少视图或 size")
    if what == "CLAY":
        return _clay(names, seen, things, owns, size, values)
    if values.get("hair_only"):
        raise ValueError("只看头发要用灰模，写 what=CLAY")
    if group := values.get("group"):
        keep = {r.name for r in context.scene.mrelay_groom.locks if r.group in author._names(group)}
        if not keep:
            raise ValueError(f"没有叫 {group} 的组")
        for i, name in enumerate(locks):
            if i >= HAIR and name not in keep:
                tint[i] = (0.85, 0.85, 0.85)
    rows = [r for r in measure(context, seen) if r["lock"] in locks] if seen else []  # no line of hidden hair
    sheets, table = {}, None
    numbers = {i: i - HAIR + 1 for i in range(HAIR, len(locks))} if values.get("names") else {}
    met = set()
    upper, over, lower, report = [], [], [], {}
    for name in names:
        view = seen.get(name) or views.View(views.turn_of(name))
        box = _boxed(values.get("box"), view, things)
        if values.get("box") and size * size * (box[3] - box[1]) / (box[2] - box[0]) > MOST:
            raise ValueError("这个框又窄又高，出的图太大；把框画宽一点，或把 size 写小")
        cells, depth, normal = views.render(points, tri, cell, view, box, size)
        who = np.where(cells >= 0, owns[cells], -1)
        lower.append(views.shaded(who, depth, normal, tint, view))
        if not smooth:
            views.wires(lower[-1], cells, who >= HAIR)
        met |= _number(lower[-1], who, numbers)
        if name not in seen:
            blank = np.ones((*who.shape, 3))
            upper.append(blank)
            over.append(blank)
            continue
        if view.path not in sheets:
            sheets[view.path] = _sheet(view.path)
        paper = views.crop(sheets[view.path], view, box, size, views.between(view, seen.values()))
        here = size / (box[2] - box[0]) / view.scale
        corner = np.array([view.x + box[0] * view.scale, view.y - box[3] * view.scale])
        on = 0.55 * paper + 0.45
        edge = views.edges(who, depth)
        nearest = np.maximum(who, np.roll(who, 1, 0))
        nearest = np.maximum(nearest, np.roll(who, 1, 1))
        edge &= nearest >= HAIR
        on[edge] = 0.75 * tint[nearest[edge]]
        for r in rows:
            if r["view"] == name:
                views.stroke(on, (np.array(r["drawn"])[:, :2] - corner) * here, (0.05, 0.05, 0.05), 1.2)
                views.stroke(on, (r["now"][:, :2] - corner) * here, (0.9, 0, 0), 1.2)
        if colours:
            table = table or _samples(colours, seen, _front(seen, sheets))
            drawn = _classes(paper, *table)
            share, missing, much = views.compare(drawn, who, HAIR)
            found = {"overlap": round(share, 3)}
            for key, mask in (("missing", missing), ("over", much)):
                patches = []
                for r, c in pixels.parts(pixels.solid(mask), int(0.0012 * mask.size))[:4]:
                    k = np.argmin((r - r.mean()) ** 2 + (c - c.mean()) ** 2)
                    spot = np.array([c[k], r[k]]) / here + corner
                    one = {"at": spot.round().astype(int).tolist(), "pixels": round(len(r) / here**2)}
                    if key == "over":
                        one["lock"] = locks[int(np.bincount(who[r, c]).argmax())]
                    patches.append(one)
                    on[r, c] = 0.55 * on[r, c] + 0.45 * np.array(
                        [0.1, 0.4, 1] if key == "missing" else [1, 0.3, 0.1]
                    )
                found[key] = patches
            report[name] = found
        _number(on, who, numbers)
        if values.get("grid"):
            for board in (paper, on):
                views.grid(board, view, box, size)
        upper.append(paper)
        over.append(on)
    rows_of = {"ALL": (upper, over, lower), "DRAWING": (upper,), "OVER": (over,), "MODEL": (lower,)}[what]
    if not any(n in seen for n in names):
        rows_of = (lower,)
    board = [_row(r) for r in rows_of]
    line = np.full((2, board[0].shape[1], 3), 0.6)
    board = np.concatenate([q for r in board for q in (r, line)][:-1])
    text = [f"从左到右：{'、'.join(names)}"]
    if len(rows_of) == 3:
        text.append("上：原图；中：模型的边叠在图上，黑线是你画的、红线是现在的发束；下：模型，一束一色")
    for name, r in report.items():
        text.append(
            f"{name} 头发重合 {r['overlap']:.0%}"
            + "".join(
                f"，{word} {'、'.join(str(q['at']) + ('（' + q['lock'] + '）' if 'lock' in q else '') for q in r[key][:3])}"
                for key, word in (("missing", "图上有而模型没有（蓝）"), ("over", "模型多出来（橙）"))
                if r[key]
            )
        )
    if numbers:
        text.append("图上的号：" + "、".join(f"{n - HAIR + 1}={locks[n]}" for n in sorted(met)))
    text += _told([r for r in rows if r["view"] in names])
    text += [kept] if kept else []
    return Result(True, "；".join(text), {"picture": _picture(board), "views": report, "locks": _clean(rows)})


def _number(picture, who, numbers):
    """The number of every lock on the widest place it shows; gives the locks that can be seen."""
    met = set()
    for n, text in numbers.items():
        r, c = np.nonzero(who == n)
        if len(r) < 0.0002 * who.size:
            continue
        met.add(n)
        row = np.bincount(r).argmax()
        views.write(picture, np.median(c[r == row]) - 4 * len(str(text)), row - 7, text)
    return met


def _front(seen, sheets):
    path = (seen.get("front") or next(iter(seen.values()))).path
    if path not in sheets:
        sheets[path] = _sheet(path)
    return {path: sheets[path]}


# ---------------------------------------------------------------- the correction
def _fit(context, values):
    seen, _ = _calibrated(context.scene)
    data = author.read(context.scene)
    only = author._names(values.get("group") or "")
    many = [(g["name"], s["id"]) for g, s in _drawn(data) if not only or g["name"] in only]
    step = traced(context.scene)
    lines = trace.load(step.traced) if step else {}
    solve = values.get("solve", True)
    live.leave_edit(context.scene)
    head, _ = author._place(context)

    def asked():
        return [r for r in measure(context, seen) if not only or r["group"] in only]

    def run():
        live.run(context.scene, solve)
        rows = asked()
        return rows, float(np.mean([r["share"] for r in rows]))

    if not asked():  # before the first run, which already moves the hair
        raise ValueError(
            f"{'、'.join(only)}{'里' if only else ''}没有照图画过的发束；"
            "先用 groom.trace 描旧头发，或用 groom.draw 画新的，space 写 VIEW"
        )

    rows, now = run()
    if not many:
        return _closer(context, step, lines, rows, now, run, values.get("rounds", 2))
    first, best, kept = now, now, data
    said = []
    for _ in range(values.get("rounds", 2)):
        data = json.loads(style.dump(kept if now <= best else data))
        by = {}
        for r in rows:
            by.setdefault((r["group"], r["lock"]), {})[r["view"]] = r["now"]
        for g, s in _drawn(data):
            if (g["name"], s["id"]) not in many or (g["name"], s["name"]) not in by:
                continue
            here = by[g["name"], s["name"]]
            told = {k: np.array(v) for k, v in s["seen"].items() if k in here}
            aim = s.get("aim") or s["seen"]
            aim = {k: views.corrected(told[k], aim[k], here[k]) for k in told}
            s["aim"] = {k: v.round(2).tolist() for k, v in aim.items()}
            s["points"] = (
                author.on_net(style.guide_of(g, head), seen, aim, keep=len(s["points"]))["points"]
                .round(5)
                .tolist()
            )
        author._make(context, data, sorted({n for n, _ in many}))
        rows, now = run()
        if now < best - 1e-5:
            best, kept = now, data
        else:
            break
    if kept is not data:
        said = author._make(context, kept, sorted({n for n, _ in many}))
        rows, now = run()
    text = f"{len(many)} 束，离图上的线平均从 {first:.2%} 头高降到 {now:.2%}"
    return Result(
        True,
        "；".join([text, *said, *_told(rows, 4)]),
        {"before": first, "after": now, "locks": _clean(rows)},
    )


def _aimed(told, aim, now):
    """A line that goes past the drawn one by what the lock fell short of it, in place and in width."""
    out = views.corrected(told, aim, now)
    if told.shape[1] == 3:
        far = np.linspace(0, 1, views.FINE)
        at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(told[:, :2], axis=0), axis=1))]
        want, have = (np.interp(at / at[-1], far, views.even(q)[:, 2]) for q in (told, now))
        out[:, 2] *= np.clip(want / np.maximum(have, 1e-3), 0.6, 1.6)
    return out


def _closer(context, step, lines, rows, now, run, rounds):
    """The same for locks that were there before: the drawn lines stay, what is aimed at goes past them."""
    first, best, kept = now, now, step.traced
    for _ in range(rounds):
        for r in rows:
            entry = lines.get(r["lock"]) if r.get("traced") else None
            if entry is None:
                continue
            aim = entry.setdefault("aim", dict(entry["seen"]))
            told = np.array(entry["seen"][r["view"]], float)
            aim[r["view"]] = (
                _aimed(told, np.array(aim.get(r["view"], told), float), np.array(r["now"])).round(2).tolist()
            )
        with props.quiet():
            step.traced = trace.dump(lines)
        rows, now = run()
        if now >= best - 1e-5:
            break
        best, kept = now, step.traced
    if step.traced != kept:
        with props.quiet():
            step.traced = kept
        rows, now = run()
    many = len({r["lock"] for r in rows})
    return Result(
        True,
        "；".join([f"{many} 束，离图上的线平均从 {first:.2%} 头高降到 {now:.2%}", *_told(rows, 4)]),
        {"before": first, "after": now, "locks": _clean(rows)},
    )


# ---------------------------------------------------------------- old hair onto the lines
def _trace(context, values):
    seen, _ = _calibrated(context.scene)
    state = context.scene.mrelay_groom
    author._leave_edit(context)
    ops._guess_skin(context.scene, state)
    if not live.hair(context.scene):
        raise ValueError("场景里还没有识别过的发束，先用 groom.adopt")
    if not len(state.locks):
        ops._refill(context)
    step, lock = traced(context.scene), values.get("lock") or ""
    table = trace.load(step.traced) if step else {}
    told = author._json(values.get("lines") or "{}", "线", dict)
    blocks = {n for o in live.hair(context.scene) if "mrelay_block" in o for n in store.read(o)[5]["name"]}
    if values.get("forget"):
        names = author._names(lock) or list(table)
        if missing := [n for n in names if n not in table]:
            raise ValueError(f"没有给 {'、'.join(missing)} 画过线")
        table = {k: v for k, v in table.items() if k not in names}
        said = f"{'、'.join(names)} 回到没描过的样子"
    else:
        if lock:
            told = {lock: told}
        if not told:
            raise ValueError(
                '给出 lock 和 lines；一次描几束时 lines 写成 {"发束名": {"front": [[x, y], ...]}}'
            )
        for name, lines in told.items():
            if name in blocks:
                raise ValueError(f"{name}是分步做的罩子上的束，用 groom.bend 弯，整束连着邻居一起走")
            if name not in state.locks:
                near = [r.name for r in state.locks if name[:2] in r.name][:8]
                raise ValueError(
                    f"没有叫 {name} 的发束；{'相近的：' + '、'.join(near) if near else '名字用 groom.look names=true 看'}"
                )
            lines = views.told_lines(lines, seen)
            old = {} if values.get("fresh", False) else table.get(name, {}).get("seen", {})
            entry = {"seen": old | {k: v.round(2).tolist() for k, v in lines.items()}}
            entry["hold"] = values.get("hold", -1.0)
            if lead := values.get("lead"):
                if lead not in entry["seen"]:
                    raise ValueError(f"{name}没有在 {lead} 里画线，不能让它说了算")
                entry["lead"] = lead
            table[name] = entry
        said = f"描了 {'、'.join(told)}"
    from . import repair  # it builds on this module's neighbours

    live.runnable(context.scene)
    was, at, fresh = repair.survey(context, True), state.index, step is None
    if fresh:
        step = state.steps.add()
        with props.quiet():
            step.tool = "TRACE"
        state.index = len(state.steps) - 1
    before = step.traced
    with props.quiet():
        step.traced = trace.dump(table)
    try:
        live.run(context.scene, values.get("solve", False))
    except Exception:
        with props.quiet():
            step.traced = before
        if fresh:
            state.steps.remove(len(state.steps) - 1)
            state.index = at
        raise
    rows = [r for r in measure(context, seen) if not told or r["lock"] in told]
    outputs = {"locks": _clean(rows), "traced": list(table)}
    used = [k for k in unheld(context.scene, seen) if any(k in lines for lines in told.values())]
    if values.get("look", True) and used:
        close = {"views": ",".join(used), "what": "OVER", "size": 520}
        if len(used) == 1:  # one view: near enough to judge it, and as a solid
            view, path = seen[used[0]], np.concatenate([np.asarray(q[used[0]])[:, :2] for q in told.values()])
            edge = 0.12 * store.HEAD * view.scale
            box = [*(path.min(0) - edge).round().tolist(), *(path.max(0) + edge).round().tolist()]
            close |= {"what": "ALL", "size": 420, "box": json.dumps(box)}
        outputs["picture"] = _look(context, close).outputs["picture"]
    now = repair.survey(context, True)
    text = [said, *([state.note] if state.note else []), *_told(rows)]
    if told and not used:
        text.append("画了线的视图留出来验收了，这里不出图")
    text.append(f"整头的问题：{repair.counted(was)} → {repair.counted(now)}")
    if repair.cost(now) > repair.cost(was) + 0.5:
        text.append("碰到别的头发了，用 groom.repair 收拾")
    outputs["problems"] = {"before": repair.counted(was), "now": repair.counted(now)}
    return Result(True, "；".join(text), outputs)


# ---------------------------------------------------------------- registered
for operation in (
    Operation(
        id="groom.views",
        label="标定设定图",
        description="告诉工具设定图的每个视图怎么叠在模型上，以后画头发、对照都用原图像素。只给 path 先出一张带格子的图来读数；"
        "再给 views 和 rows。视图：front 正面，right 脸朝画面左边的侧面，back 背面，left 脸朝画面右边的侧面，也可以写转几度，"
        "0 是正前、90 等于 right。返回光头叠在图上的图，先看准再往下做",
        params=(
            Param("path", "path", "设定图；四张分开的图就在 views 里各写 path"),
            Param(
                "views",
                "str",
                '每个视图的一列：正面背面写中线，侧面写鼻尖，如 {"front": 270, "right": 640}；写 [列, 场景里的位置] 可以用别的点；'
                '各有各的图时写 {"front": {"x": 270, "path": "a.png", "rows": {...}}}；'
                '头歪着、低着的图（设定图里的特写）名字随便起，写 {"特写": {"path": "a.png", "points": '
                "[[[x,y,z], [列,行]], ...]}}：场景里瞳孔、鼻尖、下巴、嘴角这些点落在图上哪里，至少四个，倾斜自己算出来",
            ),
            Param(
                "rows",
                "str",
                f'至少两个高度的行，如 {{"chin": 484, "feet": 731}}；{views.MARKS}，或场景里的高度',
            ),
            Param(
                "colours",
                "str",
                '可选，{"hair": [[x, y], ...], "skin": [[x, y], ...]}：正面图上平涂的地方，亮部暗部各点一处；给了就能算头发重合多少',
            ),
        ),
        run=_views,
        effect="writes_files",
    ),
    Operation(
        id="groom.look",
        label="对着图看头发",
        description="把头发和设定图叠在一起出图，并报出每束离画的线差几个像素、哪里多了、哪里少了。一束一色，带明暗和描边。"
        "没有标定的视图和随便几度（如 30）也能看，只是没有原图。每改一次就看一次",
        params=(
            Param("views", "str", "看哪些，逗号隔开：front、right、back、left 或度数；空着是标定过的全部"),
            Param(
                "what",
                "enum",
                "看什么：DRAWING 原图，OVER 叠图，MODEL 模型，ALL 三排都要，CLAY 灰模和布线，左边附前两张原图",
                default="ALL",
                choices=("ALL", "DRAWING", "OVER", "MODEL", "CLAY"),
            ),
            Param("box", "str", "放大看一块 [左, 上, 右, 下]，原图像素，只能配一个视图"),
            Param("size", "int", "每个视图多宽，像素", default=420, min=100, max=1600),
            Param("margin", "float", "灰模四周多留多少个头高", default=0, min=0, max=2),
            Param("grid", "bool", "画上带像素数的格子，读点用", default=False),
            Param("group", "str", "只给这几组上颜色，别的变灰"),
            Param("hide", "str", "先掀开哪几束或哪几组，看它们盖住的头发；逗号隔开"),
            Param("hair_only", "bool", "灰模和布线只画头发，方便看里层和长发的空隙", default=False),
            Param("names", "bool", "在图上给每束写号，并列出号对应的名字", default=False),
            Param("smooth", "bool", "看细分以后的样子。没开细分的头发临时细分一级，原网不变", default=False),
        ),
        run=_look,
        undo=False,
        effect="writes_files",
    ),
    Operation(
        id="groom.trace",
        label="照图改旧发束",
        description="不重做：让已有的一束跟着设定图上的线走。面还是那些面，和旁边共用的边一起动，网不会断。"
        "先 groom.look names=true 找到是哪一束。每束从露出来的地方画到发尖，三到六个点；能在两个方向的视图里都画就都画，"
        "只画一个视图时前后位置由工具顺着头的弧度算。返回这一束叠在图上的样子和差几个像素。重复给同一束就是重画",
        params=(
            Param("lock", "str", "哪一束；forget 时可以写几束"),
            Param(
                "lines",
                "str",
                '{"front": [[x, y], ...], "right": [[x, y, 宽], ...]}，原图像素，从发根往发梢；宽可以不写。'
                '几束一起时不写 lock，写 {"发束名": {"front": [...]}, ...}',
            ),
            Param(
                "hold",
                "float",
                "从发根往下多少不动，0 到 1。-1 是分叉以上都不动；要改头顶的走向再写小，旁边的发束会跟着让",
                default=-1.0,
                min=-1.0,
                max=0.9,
            ),
            Param("lead", "str", "几张图对不上时哪个视图说了算；空着是看得最清的那张"),
            Param("solve", "bool", "改完马上解穿插；几束都描完再解更快", default=False),
            Param("forget", "bool", "去掉画过的线，发束回到原样", default=False),
            Param("fresh", "bool", "丢掉这一束以前在别的视图里画的线", default=False),
            Param("look", "bool", "返回叠图", default=True),
        ),
        run=_trace,
        effect="writes_files",
    ),
    Operation(
        id="groom.fit",
        label="对准画的线",
        description="照图画的发束：解穿插，量每束离画的线差多少，把差的量加回去重画，再解，留最好的一次。算出来的，不用自己猜着挪",
        params=(
            Param("group", "str", "只对这几组；空着是全部"),
            Param("rounds", "int", "最多几轮", default=2, min=1, max=6),
            Param("solve", "bool", "每轮都解穿插；关掉就只对形状，快得多", default=True),
        ),
        run=_fit,
    ),
):
    REGISTRY.add(operation)
