# SPDX-License-Identifier: GPL-3.0-only
"""This version against the last one, by numbers and in one picture, so that nobody has to look at twenty.

An agent that corrects one view easily spoils another, and one that sees only its own renders believes it got better. So:
  - the last version is kept as it looked (`mark`), and both are drawn with the same cameras;
  - every view the drawing has counts, and one that got worse is enough for a no;
  - views can be held back: `groom.look` and the fitting go on without them, and only here do they speak;
  - the places that are furthest off are cut out and enlarged, drawing, last version and this one side by side.
"""

from __future__ import annotations

import json
from pathlib import Path

import bpy
import numpy as np

from ...core.ops import REGISTRY, Operation, Param, Result
from ...vision import pixels
from . import author, live, look, ops, props, repair, views

KEPT = ".mrelay/hair-before.npz"
SHELF = "mrelay_hair_before"  # a collection that is in no scene: the hair itself, to go back to
WORSE = 0.01  # a view that lost more of its overlap than this got worse
SHOWN = 4  # so many views and
SPOTS = 3  # so many places in one picture


def _file():
    from ...blender.prefs import project_root

    target = project_root() / KEPT
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _source(scene):
    return f"{Path(bpy.data.filepath).name or '没存过的文件'} 的 {scene.name}"


def _now(context, found):
    author._leave_edit(context)
    author._place(context)
    return look._things(context, live.frame(context.scene, [])), repair.counted(found), repair.cost(found)


def mark(context, found):
    (points, tri, owner, names, tint, cell), text, cost = _now(context, found)
    kept = {
        "points": points.astype(np.float32),
        "tri": tri,
        "owner": owner,
        "tint": tint,
        "cell": cell,
        "names": json.dumps(names, ensure_ascii=False),
        "text": text,
        "cost": cost,
        "source": _source(context.scene),
    }
    author.whole(_file(), lambda part: np.savez_compressed(part, **kept))


def put_away(scene):
    """The hair, its strokes and its stack as they are, kept in the file."""
    if shelf := bpy.data.collections.get(SHELF):
        for o in list(shelf.objects):
            author._drop(o)
        bpy.data.collections.remove(shelf)
    shelf = bpy.data.collections.new(SHELF)
    shelf.use_fake_user = True
    objects, state = [], scene.mrelay_groom
    for o in live.hair(scene):
        copy = o.copy()
        copy.data = o.data.copy()
        shelf.objects.link(copy)
        objects.append([copy.name, o.name, [c.name for c in o.users_collection], o.hide_get()])
    steps = [{p: getattr(s, p) for p in _fields(s)} for s in state.steps]
    shelf[SHELF] = json.dumps(
        {"objects": objects, "steps": steps, "style": scene.get(author.KEY), "over": state.over},
        ensure_ascii=False,
    )


def _fields(step):
    return [p.identifier for p in step.bl_rna.properties if not p.is_readonly and p.identifier != "name"]


def bring_back(scene):
    shelf = bpy.data.collections.get(SHELF)
    if shelf is None:
        raise ValueError("这个文件里没有记过上一版，退不回去；改之前先 groom.versus mark=true")
    kept, state = json.loads(shelf[SHELF]), scene.mrelay_groom
    for o in live.hair(scene):
        author._drop(o)
    for name, old, places, hidden in kept["objects"]:
        copy = bpy.data.objects[name].copy()
        copy.data = copy.data.copy()
        for place in [c for c in places if c in bpy.data.collections] or [None]:
            (bpy.data.collections[place] if place else scene.collection).objects.link(copy)
        copy.name = old
        bpy.context.view_layer.update()  # or it does not know the copy yet, and what was hidden comes back in sight
        if copy.name in bpy.context.view_layer.objects:
            copy.hide_set(hidden)
    if kept["style"] is None:
        scene.pop(author.KEY, None)
    else:
        scene[author.KEY] = kept["style"]
    state.over = kept["over"]
    with props.quiet():
        state.steps.clear()
        for row in kept["steps"]:
            step = state.steps.add()
            for key, value in row.items():
                setattr(step, key, value)
    ops._refill(bpy.context)


def _before():
    if not _file().is_file():
        raise ValueError("还没有上一版：改之前先用 groom.versus mark=true 记一次")
    with np.load(_file(), allow_pickle=False) as q:
        things = (
            q["points"].astype(float),
            q["tri"],
            q["owner"],
            json.loads(str(q["names"])),
            q["tint"],
            q["cell"],
        )
        return things, str(q["text"]), float(q["cost"]), str(q["source"])


def _seen(things, view, box, size):
    """(picture, whose every pixel is) of one version."""
    points, tri, owner, _, tint, cell = things
    owns = np.zeros(cell.max() + 1, int)
    owns[cell] = owner
    cells, depth, normal = views.render(points, tri, cell, view, box, size)
    who = np.where(cells >= 0, owns[cells], -1)
    picture = views.shaded(who, depth, normal, tint, view)
    views.wires(picture, cells, who >= look.HAIR)
    return picture, who


def _off(drawn, who):
    share, missing, much = views.compare(drawn, who, look.HAIR)
    return share, pixels.solid(missing), pixels.solid(much)


def _heat(paper, missing, much):
    """The drawing pale, blue where hair is missing, orange where there is too much; the thicker the deeper."""
    out = 0.35 * paper + 0.65
    for mask, colour in ((missing, (0.05, 0.3, 1)), (much, (1, 0.3, 0.05))):
        deep, inner = np.zeros(mask.shape), mask.copy()
        for _ in range(8):
            deep += inner
            grown = np.pad(inner, 1)
            inner = inner & grown[2:, 1:-1] & grown[:-2, 1:-1] & grown[1:-1, 2:] & grown[1:-1, :-2]
        share = np.where(mask, 0.35 + 0.65 * deep / 8, 0)[..., None]
        out = (1 - share) * out + share * np.array(colour)
    return out


def _held(scene, text):
    """The views somebody wants to hold back."""
    known = look.calibrated(scene)
    names = [] if text in ("无", "none") else author._names(text)
    if wrong := [n for n in names if n not in known]:
        raise ValueError(f"没有标定过 {'、'.join(wrong)}；有：{'、'.join(known)}")
    if known and len(names) >= len(known):
        raise ValueError("至少留一个视图平时用")
    return names


def _versus(context, values):
    scene, said, out = context.scene, [], {}
    names = _held(scene, values["held"]) if values.get("held") else None
    if values.get("back", False):
        author._leave_edit(context)
        bring_back(scene)
        out["problems"] = repair.counted(repair.survey(context, True))
        said.append(f"退回到记下的那一版了：{out['problems']}")
    elif values.get("mark", False):
        found = repair.survey(context, True)
        mark(context, found)
        put_away(scene)
        out["problems"] = repair.counted(found)
        said.append("记下了现在这一版；改完再用 groom.versus 比")
    if names is not None:  # last, or a call that failed would have set it all the same
        scene.mrelay_groom.held = json.dumps(names, ensure_ascii=False)
        out["held"] = names
        said.append(f"{'、'.join(names)} 留出来，只在 groom.versus 里比" if names else "没有留出来的视图了")
    if said:
        return Result(True, "；".join(said), out)
    found = repair.survey(context, True)
    old, before, cost_then, source = _before()
    new, after, cost_now = _now(context, found)
    same = dict(zip(new[3], new[4], strict=True))  # a lock keeps its colour, or one could not compare
    old = (*old[:4], np.array([same.get(n, c) for n, c in zip(old[3], old[4], strict=True)]), old[5])
    seen, colours = look._calibrated(scene, need=False)
    held = json.loads(scene.mrelay_groom.held) if scene.mrelay_groom.held else []
    sheets = {p: look._sheet(p) for p in {v.path for v in seen.values()}} if colours else {}
    table = look._samples(colours, seen, sheets) if sheets else None
    size, box, rows, spots = 340, look._window(new), {}, []
    tiles: dict = {}
    for name in list(seen) or list(views.TURN):
        view = seen.get(name) or views.View(views.turn_of(name))
        (was, who_then), (now, who_now) = (_seen(t, view, box, size) for t in (old, new))
        tiles[name] = [was, now]
        if name not in seen or table is None:
            continue
        paper = views.crop(sheets[view.path], view, box, size, views.between(view, seen.values()))
        drawn = look._classes(paper, *table)
        then, *_ = _off(drawn, who_then)
        here, missing, much = _off(drawn, who_now)
        rows[name] = (then, here)
        tiles[name] = [paper, was, now, _heat(paper, missing, much)]
        scale = (box[2] - box[0]) / size
        for word, mask in (("少了", missing), ("多了", much)):
            for r, c in pixels.parts(mask, 25)[:2]:
                spots.append((len(r), name, word, box[0] + c.mean() * scale, box[3] - r.mean() * scale))
    bad = [n for n, (a, b) in rows.items() if b < a - WORSE]
    if cost_now > cost_then + 0.5:
        bad.append("检查出的问题")
    good = [n for n, (a, b) in rows.items() if b > a + WORSE] + ["检查出的问题"] * (
        cost_now < cost_then - 0.5
    )
    verdict = (
        f"不过：{'、'.join(bad)}变差了；接着改，或用 groom.versus back=true 退回上一版"
        if bad
        else ("过" if good else "没变化：和上一版一样")
    )
    text = [verdict, f"问题：{before} → {after}"]
    if source != _source(scene):
        text.append(f"注意：上一版是在 {source} 里记的，现在是 {_source(scene)}")
    if rows:
        text.append(
            "头发和原画重合："
            + "，".join(f"{n}{'（留出）' if n in held else ''} {a:.0%}→{b:.0%}" for n, (a, b) in rows.items())
        )
    else:
        text.append("没有原画或没取过色，只比了两版自己；用 groom.views 标定并写 colours 就能对原画打分")
    worst = [q for q in sorted(spots, key=lambda q: -q[0]) if q[1] not in held][:SPOTS]
    shown = sorted(tiles, key=lambda n: (n in held, rows[n][1] if n in rows else 0))[:SHOWN]
    height = min(len(t) for t in tiles.values())
    board = np.concatenate([look._row([tiles[n][k] for n in shown]) for k in range(height)])
    text.append(
        f"图从左到右 {'、'.join(shown)}；从上到下 "
        + (
            "原画、上一版、现在、差在哪（蓝是少了，橙是多了，越深差得越多）"
            if height == 4
            else "上一版、现在"
        )
    )
    if worst:
        close = _close(worst, old, new, seen, sheets, box)
        line = np.full((4, board.shape[1], 3), 0.6)
        wide = min(close.shape[1], board.shape[1])
        close = np.pad(close[:, :wide], ((0, 0), (0, board.shape[1] - wide), (0, 0)), constant_values=1.0)
        board = np.concatenate([board, line, close])
        text.append(
            "最下面一排放大，每处依次是原画、上一版、现在："
            + "、".join(f"{n} {w}头发" for _, n, w, *_ in worst)
        )
    report = {n: {"before": round(a, 3), "now": round(b, 3), "held": n in held} for n, (a, b) in rows.items()}
    return Result(
        True, "\n".join(text), {"picture": look._picture(board), "passed": not bad, "views": report}
    )


def _close(worst, old, new, seen, sheets, box, size=112):
    out, half = [], 0.13 * (box[2] - box[0])
    for _, name, _, x, z in worst:
        view = seen[name]
        near = (x - half, z - half, x + half, z + half)
        out.append(views.crop(sheets[view.path], view, near, size, views.between(view, seen.values())))
        out += [_seen(t, view, near, size)[0] for t in (old, new)]
    return look._row(out)


REGISTRY.add(
    Operation(
        id="groom.versus",
        label="和上一版比",
        description="改之前 mark=true 记一版，改完再调用：同一套相机画两版，逐个角度算和原画的重合，标出差在哪，放大最差的几处，"
        "拼成一张图，并说过还是不过。有一个角度的重合掉了超过 1%、或查出的毛病变重，就不过；back=true 退回",
        params=(
            Param("mark", "bool", "把现在这样记成上一版", default=False),
            Param("back", "bool", "退回记下的那一版：头发、笔画、操作栈、谁压着谁都回去", default=False),
            Param(
                "held",
                "str",
                "哪几个视图平时不看、只在这里验收，防止只对着一张图改；写“无”取消。只写它就只记下，不比",
            ),
        ),
        run=_versus,
        effect="writes_files",
    )
)
