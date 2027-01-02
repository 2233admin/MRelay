# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Keep every state of a figure, go back to any of them as a whole or part by part, and play it all."""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import time

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from ..core.ops import REGISTRY, Operation, Param, Result
from ..vision import parcel, photo
from . import checks, loop, moments, recorder, steps, tries, walk, wires_ops
from .ops import _folder

PANE = 520, 430  # one view of a picture of the playback
FRAMES = {
    "whole": (0.5, 1.04),
    "head": (0.87, 0.2),
}  # middle and height of what is seen, in heights of the figure


def _version(objects):
    """A name for how these objects are now: their own points, what the modifiers make of them, colours."""
    sign = hashlib.sha256()
    objects = sorted(objects, key=lambda o: o.name)  # the scene gives them in any order
    for obj in objects:
        sign.update(f"{obj.name}{walk.COVER in obj}{[(m.type, m.name) for m in obj.modifiers]}".encode())
        sign.update(np.array(obj.matrix_world).round(6).tobytes())
        if obj.type == "MESH":
            spots = np.empty(len(obj.data.vertices) * 3, np.float32)
            obj.data.vertices.foreach_get("co", spots)
            sign.update(spots.tobytes())
            index = np.empty(len(obj.data.loops), np.int32)
            obj.data.loops.foreach_get("vertex_index", index)
            sign.update(index.tobytes())
    shapes, paints = walk._gathered(objects)[:2]
    sign.update(shapes.round(6).tobytes() + paints.round(3).tobytes())
    return sign.hexdigest()[:12]


def _shown(have):
    return {p: [o for o in q if not o.hide_render] for p, q in have.items()}


def _kinds(step, shown):
    """{kind of picture: (only the head of the figure?, the parts on it)}"""
    everything = [p for p, q in shown.items() if q]
    own = moments.own(everything, step) or everything
    return {
        k: (moments.near(k, step, everything), tuple(own if k == "own" else everything))
        for k in moments.KINDS
    }


def _figure(shown, height):
    """Everything that is shown as triangles for walk._seen, and the number of the part of each."""
    objects = [(n, o) for n, q in enumerate(shown.values()) for o in q]
    shapes, _, things, edges = walk._gathered([o for _, o in objects])
    return [shapes / height, np.full((len(shapes), 3), 0.8), things, edges], np.array(
        [n for n, _ in objects]
    )[things]


def _drawn(figure, whose, shown, near, parts):
    """(clay, marks) from a camera that never moves, so that playing them shows only what changed."""
    here = np.isin(whose, [n for n, p in enumerate(shown) if p in parts])
    level, high = FRAMES["head" if near else "whole"]
    seen = walk._seen([q[here] for q in figure], (0.0, 0.0, level, PANE[0] / high, *PANE))
    marks = [moments.marked(whose[here], *q) for q in zip(seen["top"], seen["wires"], strict=True)]
    return np.concatenate(seen["clay"], 1)[..., 0], np.concatenate(marks, 1)


def _pictures(home, number, state, have, draw=True):
    """{kind: file}; without `draw` they are only named, and asset.play with fill draws them later."""
    """Draws a moment; kinds that would show the same share one picture."""
    out, made, shown = {}, {}, _shown(have)
    if not any(shown.values()):
        return out
    figure = _figure(shown, state["height"]) if draw else None
    for kind, what in _kinds(state["step"], shown).items():
        if what not in made:
            made[what] = f"{number:04d}_{kind}.png"
            if draw:
                _write(home, made[what], *_drawn(*figure, shown, *what))
        out[kind] = made[what]
    return out


def _write(home, file, clay, marks):
    folder = home / moments.FOLDER
    (folder / moments.marks_of(file)).write_bytes(photo.encode_png(marks / 255, level=6))
    if clay is not None:
        (folder / file).write_bytes(photo.encode_png(clay, level=6, above=True))


@contextlib.contextmanager
def _as_it_was(row, files):
    """{part: objects} of a moment in a scene of its own, that is gone afterwards; names may have a number behind."""
    before = set(bpy.data.user_map())
    scene = bpy.data.scenes.new("MRelay replay")
    try:
        have = {}
        for part, file in zip(row["parts"], files, strict=True):
            with bpy.data.libraries.load(str(file)) as (source, target):
                target.objects = list(source.objects)
            have[part] = [o for o in target.objects if o.get(walk.PART) == part]
            for obj in have[part]:
                scene.collection.objects.link(obj)
        with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            scene.view_layers[0].update()
            yield have
    finally:
        bpy.data.batch_remove([q for q in bpy.data.user_map() if q not in before])


def _archives(home, row):
    files = [home / moments.FOLDER / f"{p}-{q}.blend" for p, q in row["parts"].items()]
    return files if all(f.is_file() for f in files) else None


def _step_of(row):
    """The step whose parts were measured: later steps still said what was found on the head."""
    parts = [k.partition("/")[2] for k in row["checks"] if k.startswith("MESH_QUADS/")]
    return next((s for p in parts if (s := steps.step_of(p))), row["step"])


def measure_again(home, state, number, seconds=15):
    """Measures the moments on the way to this one that were measured with another set of checks; how many are left
    when the time is up."""
    rows = moments.read(home)
    todo = [r for r in moments.path(rows, number) if r.get("checks") and r.get("set") != checks.version()]
    began, left = time.monotonic(), len(todo)
    folder, told = walk._pack(state["pack"])
    for row in reversed(todo):
        if time.monotonic() - began > seconds:
            break
        left -= 1
        if (files := _archives(home, row)) is None:
            continue
        with _as_it_was(row, files) as have:
            found = walk._found(home, folder, told, {**state, "step": _step_of(row)}, have, [])
        if not found:
            continue
        for q in found or ():
            q["of"] = re.sub(r"\.\d{3}$", "", q["of"])
        moments.measured(home, row["number"], checks.row(found))
    return left


def _marked(home, state, only=()):
    """Draws the marks, and the pictures, that moments lack, out of their archives, in a scene that is gone afterwards."""
    done = 0
    for row in moments.read(home):
        lacking = {k: f for k, f in row.get("pictures", {}).items()
                   if not (home / moments.FOLDER / moments.marks_of(f)).is_file()}  # fmt: skip
        files = _archives(home, row)
        if not lacking or (only and row["number"] not in only) or files is None:
            continue
        with _as_it_was(row, files) as have:
            shown = _shown(have)
            figure, kinds, made = _figure(shown, state["height"]), _kinds(row["step"], shown), {}
            for kind, file in lacking.items():
                what = kinds[kind]
                made[what] = made[what] if what in made else _drawn(*figure, shown, *what)
                clay, marks = made[what]
                there = (home / moments.FOLDER / file).is_file()
                _write(home, file, None if there else clay, marks)
        done += 1
    return done


def drawing(home):
    """Lays the original drawing out like the pictures of the moments, once; nothing if the pack is not there."""
    try:
        state = _state(home)[1]
        folder, told = walk._pack(state["pack"])
    except (ValueError, KeyError):
        return
    source = (folder / "manifest.json").stat().st_mtime_ns
    if moments.drawing(home).get("source") == source:
        return
    frames = {}
    for kind, (level, high) in FRAMES.items():
        frames[kind] = (0.0, 0.0, level, PANE[0] / high, *PANE), None
    if bare := walk._head_at(home, folder, told):
        frames["bare"] = frames["head"][0], bare
    (home / moments.FOLDER).mkdir(parents=True, exist_ok=True)
    pictures, sides = {}, {}
    for kind, (frame, head) in frames.items():
        pictures[kind] = f"drawing_{kind}.png"
        sheet = walk._drawings(home, folder, told, frame, head)[0]
        (home / moments.FOLDER / pictures[kind]).write_bytes(photo.encode_png(sheet, color=True))
        sides[kind] = [view in (head or told["views"]) for view, _ in walk.VIEWS]
    moments.lay(home, {"source": source, "pictures": pictures, "sides": sides})


def _world(obj):
    """Where an object is, without asking the scene: one from an archive is in none."""
    own = obj.matrix_basis.copy()
    return _world(obj.parent) @ obj.matrix_parent_inverse @ own if obj.parent else own


def _spread(objects):
    """{name: (its points in the scene, its faces)}: as it is built, before any modifier."""
    out = {}
    for obj in objects:
        turn = np.array(_world(obj))
        if obj.type == "MESH":
            items, faces = obj.data.vertices, [tuple(p.vertices) for p in obj.data.polygons]
        else:
            items = [
                p for s in obj.data.splines for p in (s.bezier_points if s.type == "BEZIER" else s.points)
            ]
            faces = [len(s.bezier_points) or len(s.points) for s in obj.data.splines]
        points = np.array([tuple(p.co)[:3] for p in items], float).reshape(-1, 3)
        out[re.sub(r"\.\d{3}$", "", obj.name)] = points @ turn[:3, :3].T + turn[:3, 3], faces
    return out


def moved(home, state, was, parts, have):
    """{part: loop.travel} of what is not as in the moment before. Where the points are the same ones they are
    compared one by one, else each with the nearest place of the surface that was there."""
    out = {}
    changed = [p for p, v in parts.items() if was["parts"].get(p, v) != v]
    at, unit = None, state["height"] * 0.13
    if "head" in have:
        try:
            folder, told = walk._pack(state["pack"])
            points = np.concatenate([p for p, _ in _spread(have["head"]).values()])
            at = wires_ops.marks(home, folder, told, state["height"], points)
            unit = float(points[:, 2].max() - at["chin"]) if at else unit
        except (ValueError, KeyError, OSError):
            pass  # no drawing of the head: then it is not told which place of it moved
    for part in changed:
        file = home / moments.FOLDER / f"{part}-{was['parts'][part]}.blend"
        if not file.is_file():
            continue
        row = {"parts": {part: was["parts"][part]}}
        with _as_it_was(row, [file]) as then:
            before = _spread(then[part])
        far, where = [], []
        for name, (points, faces) in _spread(have[part]).items():
            old, built = before.get(name, (np.zeros((0, 3)), []))
            if built == faces and len(old) == len(points):
                far.append(np.linalg.norm(points - old, axis=1))
            else:
                rest = [(p, f) for p, f in before.values() if f and isinstance(f[0], tuple)]
                if not rest or not len(points):
                    continue
                trees = [BVHTree.FromPolygons(p.tolist(), f) for p, f in rest]
                near = [[t.find_nearest(q)[3] for t in trees] for q in points.tolist()]
                far.append(np.min(np.array([[d if d is not None else np.inf for d in q] for q in near]), 1))
            where.append(loop.regions(points, at) if at and part == "head" else np.zeros(len(points), int))
        if far:
            places = np.concatenate(where) if at and part == "head" else None
            out[part] = loop.travel(np.concatenate(far) / unit, places)
    return out


def keep(home, state, note, draw=True, **more):
    """Adds the scene as it is to the history; None if nothing has changed since the moment where the work stands.
    `by`: the steps that led here, if the caller knows; else it is what was recorded."""
    have = walk._tagged()[0]
    if not have:
        raise ValueError("场景里没有零件，先用 asset.cover")
    rows, folder = moments.read(home), home / moments.FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    parts = {p: _version(objects) for p, objects in have.items()}
    at = moments.here(home, rows)["number"]
    was = moments.find(rows, at) if at else None
    if was and was["parts"] == parts:
        return None
    for part, version in parts.items():
        file = folder / f"{part}-{version}.blend"
        if not file.is_file():
            bpy.data.libraries.write(str(file), set(walk._with_needs(have[part])), compress=True)
    only = state.get("only")
    strayed = moments.strayed([*rows, {"parts": parts}], only)
    known = "by" in more
    if not known:
        more["by"] = recorder.did(home, len(rows) + 1, was["parts"] if was else {}, parts)
    strange = recorder.strange(home, was, parts, len(rows) + 1)
    if known:
        strange = []
    elif was:
        more["moved"] = moved(home, state, was, parts, have)
    if more.get("checks"):
        more["set"] = checks.version()
    more |= {k: q for k, q in (("outside", strange), ("strayed", strayed)) if q}
    return moments.add(
        home,
        {
            "at": round(time.time()),
            "step": state["step"],
            "round": state.get("round", 0),
            "note": note,
            "parts": parts,
            "pictures": _pictures(home, len(rows) + 1, state, have, draw),
            **more,
        },
    )


def news(home, state):
    """What the newest moment says of parts that were not to change, or changed without the tool."""
    rows = moments.read(home)
    strayed = moments.strayed(rows, state.get("only"))
    out = {"outside": rows[-1]["outside"]} if rows and "outside" in rows[-1] else {}
    if strayed:
        out |= {"strayed": strayed, "undo": {"number": state["only"]["from"], "parts": ",".join(strayed)}}
    return out


def say(news):
    said = f"。工具之外改过：{'、'.join(news['outside'])}" if "outside" in news else ""
    if "strayed" in news:
        undo = news["undo"]
        said += f"。说好不动的也变了：{'、'.join(news['strayed'])}；不是有意的就 asset.back number={undo['number']} parts={undo['parts']}"
    return said


def _fetch(home, part, version):
    """Puts one version of a part into the scene in place of what is there."""
    file = home / moments.FOLDER / f"{part}-{version}.blend"
    if not file.is_file():
        raise ValueError(f"存档不见了：{file.name}")
    with bpy.data.libraries.load(str(file)) as (source, target):
        names = list(source.objects)
        target.objects = list(names)
    came = dict(zip(names, target.objects, strict=True))
    old = {o.name: o for o in walk._tagged()[0].get(part, ())}
    homes = next((list(o.users_collection) for o in old.values()), [bpy.context.scene.collection])
    spare = []
    for name, obj in came.items():
        if obj.get(walk.PART) != part and (there := bpy.context.scene.objects.get(name)) is not None:
            obj.user_remap(there)  # what it hangs on is in the scene already
            spare.append(obj)
            continue
        for where in homes:
            if obj.name not in where.objects:
                where.objects.link(obj)
        if name in old:
            for other in bpy.context.scene.objects:  # what hangs on the old one hangs on this one now
                if other.parent == old[name]:
                    back = other.matrix_parent_inverse.copy()
                    other.parent = obj
                    other.matrix_parent_inverse = back
                for m in other.modifiers:
                    for q in walk.NEEDS:
                        if getattr(m, q, None) == old[name]:
                            setattr(m, q, obj)
    for obj in [*spare, *old.values()]:
        walk._drop(obj)
    for name, obj in came.items():
        if obj not in spare:
            obj.name = name


def _turn(home, have, now, after):
    """Makes the scene hold these versions; what is the same already stays. Gives the parts that were changed."""
    change = [p for p in {**now, **after} if now.get(p) != after.get(p)]
    if lost := [
        p for p in change if p in after and not (home / moments.FOLDER / f"{p}-{after[p]}.blend").is_file()
    ]:
        raise ValueError(f"存档不见了：{'、'.join(lost)}")
    for part in change:
        if part in after:
            _fetch(home, part, after[part])
        else:
            for obj in have[part]:
                walk._drop(obj)
    return change


def _state(home):
    path = home / "walk.json"
    if not path.is_file():
        raise ValueError("先用 asset.cover 把整个人罩出来")
    return path, json.loads(path.read_text("utf-8"))


def _keep(ctx, v):
    home = _folder(v["name"])
    ctx.view_layer.update()
    state = _state(home)[1]
    loop.reply(home, v["reply"])
    row = keep(home, state, v["note"], **({"aim": v["aim"]} if v["aim"] else {}))
    ctx.scene[walk.ASSET] = v["name"]
    out = news(home, state)
    said = (
        f"存成第 {row['number']} 步"
        if row
        else f"现在的样子已经是第 {moments.here(home, moments.read(home))['number']} 步，不用再存（asset.walk 看图时会自己存）"
    )
    at = moments.here(home, moments.read(home))["number"]
    words, fields = loop.news(home, row and row.get("moved", {}), v["aim"], state.get("budget"), at)
    return Result(True, said + say(out) + words, {"number": at, **out, **fields})


def _only(ctx, v):
    home = _folder(v["name"])
    path, state = _state(home)
    parts = [p.strip() for p in v["parts"].split(",") if p.strip()]
    state.pop("only", None)
    if parts:
        have = walk._tagged()[0]
        if strange := [p for p in parts if p not in have]:
            raise ValueError(f"场景里没有 {'、'.join(strange)}；有 {'、'.join(have)}")
        ctx.view_layer.update()
        keep(home, state, f"从这里起只改 {'、'.join(parts)}")
        state["only"] = {"parts": parts, "from": len(moments.read(home))}
    path.write_text(json.dumps(state, ensure_ascii=False, indent=1), "utf-8")
    if not parts:
        return Result(True, "哪件都可以改了")
    return Result(
        True, f"从第 {state['only']['from']} 步起只改 {'、'.join(parts)}，别的变了会说出来", state["only"]
    )


def _back(ctx, v):
    home = _folder(v["name"])
    path, state = _state(home)
    rows = moments.read(home)
    number = v["number"] or moments.good(rows, tries.read(home))
    if not number:
        raise ValueError(f"还没有人说过好的步。给 number；最新是第 {len(rows)} 步")
    row = moments.find(rows, number)
    parts = [p.strip() for p in v["parts"].split(",") if p.strip()]
    ctx.view_layer.update()
    have = walk._tagged()[0]
    if have and (other := ctx.scene.get(walk.ASSET, v["name"])) != v["name"]:
        raise ValueError(f"这个场景里是 {other}，不是 {v['name']}；换个空场景再来")
    if have:
        keep(home, state, "退回之前自动存的")
    now = {p: _version(q) for p, q in have.items()}
    after = moments.mixed(now, row["parts"], parts)
    change = _turn(home, have, now, after)
    ctx.view_layer.update()
    if not parts:
        state |= {"step": row["step"], "round": row["round"]}
    elif (first := min((steps.step_of(p) for p in parts), key=steps.NAMES.index)) and steps.NAMES.index(
        first
    ) < steps.NAMES.index(state["step"]):
        state |= {"step": first, "round": len(steps.ROUNDS) - 1}
    state.pop("drawn", None)
    what = "、".join(parcel.label(p) for p in parts) if parts else "整个人"
    taken = {"do": "take", "from": row["number"], "parts": sorted(change)}
    more = {"from": row["number"], "by": [taken]}
    if not parts:
        more |= {k: row[k] for k in ("checks", "kind") if k in row}  # the same figure, the same findings
    keep(home, state, f"{what}退回第 {row['number']} 步", **more)
    now = len(moments.read(home))
    if not parts and "only" in state:
        state["only"]["from"] = now
    path.write_text(json.dumps(state, ensure_ascii=False, indent=1), "utf-8")
    ctx.scene[walk.ASSET] = v["name"]
    said = f"{what}回到第 {row['number']} 步，换了 {len(change)} 件" if change else "本来就是那样，没有动"
    spoken = [q for q in tries.read(home) if q["good"] is not None]
    out = {
        "number": now,
        "changed": change,
        "step": state["step"],
        "round": state["round"],
        "parts": list(after),
        "failed": moments.failed(row) if row.get("checks") else None,  # None: it was not checked
        "said": {k: spoken[-1][k] for k in ("try", "good", "words")} if spoken else None,
    }
    said += f"。现在是第 {now} 步，之前的都还在。接着做{steps.told(state).split('：')[0]}"
    said += f"。没过：{'；'.join(out['failed'])}" if out["failed"] else ""
    said += f"。人最后说：{out['said']['words']}" if spoken else ""
    return Result(True, said, out)


def _play(ctx, v):
    home = _folder(v["name"])
    rows = moments.read(home)
    if not rows:
        raise ValueError("时间轴还是空的，用 asset.walk 看一次，或用 asset.keep 存一步")
    drawing(home)
    filled = _marked(home, _state(home)[1]) if v["fill"] else 0
    file = home / "回放.html"
    file.write_text(moments.page(home, v["name"], PANE), "utf-8")
    return Result(
        True,
        f"{len(rows)} 步，用浏览器打开 {file}" + (f"。给 {filled} 步补了图" if filled else ""),
        {
            "page": str(file),
            "moments": [{k: r.get(k) for k in ("number", "step", "round", "note", "from")} for r in rows],
        },
    )


AIM = Param("aim", "str", "这次要改哪里：额头、眼睛、鼻子、嘴、下巴和脸颊、耳朵、脖子，或零件名", default="")
REPLY = Param("reply", "str", "人刚说的话，你怎么做", default="")
_NAME = Param("name", "str", "资产名", required=True)
for operation in (
    Operation(
        id="asset.keep",
        label="在时间轴上存一步",
        description="Keeps the figure as it is as a moment of its history, each part as its own version. asset.walk does it by itself "
        "whenever something has changed; use this before a risky change or at a state worth naming.",
        params=(_NAME, Param("note", "str", "这一步做了什么", required=True), AIM, REPLY),
        run=_keep,
        effect="writes_files",
    ),
    Operation(
        id="asset.back",
        label="回到时间轴上的一步",
        description="Takes the whole figure, or only the named parts, back to how they were at a moment. The state before is kept "
        "first and nothing is lost: it becomes a new moment. So the head of one moment can go with the hair of another. "
        "In an empty scene it brings the figure in, to go on from there: without `number` the last moment that a person liked. "
        "It tells the step, the parts, what fails and what was said last.",
        params=(
            _NAME,
            Param("number", "int", "第几步；0 是人最后说好的那步", default=0, min=0),
            Param("parts", "str", "只退哪几件，用逗号隔开；空着整个退", default=""),
        ),
        run=_back,
        effect="destructive",
        ask=True,
    ),
    Operation(
        id="asset.only",
        label="只许改这几件",
        description="Says which parts may change from here on. asset.walk and asset.keep then name every other part that did "
        "change and the way back; nothing is taken back by itself. Empty `parts` lifts it.",
        params=(_NAME, Param("parts", "str", "可以改的零件，用逗号隔开；空着就不限", default="")),
        run=_only,
        effect="writes_files",
    ),
    Operation(
        id="asset.play",
        label="回放建模过程",
        description="Writes one page that plays the history like a cutting program: a track for every part, a slider, two moments "
        "side by side under a wipe, what changed, wires, the drawing, what a person said of each. It lists the moments too. "
        "asset.watch shows the same page live, and can go back from there.",
        params=(
            _NAME,
            Param("fill", "bool", "给以前没存线框的步补上，每步要几秒", default=False),
        ),
        run=_play,
        effect="writes_files",
    ),
):
    REGISTRY.add(operation)
