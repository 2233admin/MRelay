# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Goes into the middle of the history, changes a number there and does the later steps again on top. The line as it
was stays; what comes out is a line of its own."""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result
from . import loop, moments, moments_ops, recorder, steps, story, tries, walk
from .ops import _folder

_have: dict = {}  # sign of a script -> its functions, only while a call from the gate for scripts is running


def _weights(obj):
    return (
        [[(g.group, round(g.weight, 6)) for g in v.groups] for v in obj.data.vertices]
        if obj.vertex_groups
        else 0
    )


def _order(data):
    corners = np.frombuffer(recorder._points(data.loops, "vertex_index", 1, np.int32), np.int32)
    starts = np.frombuffer(recorder._points(data.polygons, "loop_start", 1, np.int32), np.int32)
    return story.ordered(corners, starts)


def _in_order(layer, corner, face):
    return {"CORNER": corner, "FACE": face}.get(layer.domain, slice(None))


def _facts(obj):
    """All that the history knows of one object, the way story.merged wants it."""
    data, points, build, faces = obj.data, {}, hashlib.sha256(), 0
    look = [[(m.type, *recorder._plain(m)) for m in obj.modifiers]]
    look += [[(k, str(q)) for k, q in m.items()] for m in obj.modifiers if m.type == "NODES"]
    look += [getattr(getattr(m, q, None), "name", "") for m in obj.modifiers for q in walk.NEEDS]
    look += [(s.material.name, *walk._plain(s.material)) if s.material else None for s in obj.material_slots]
    look += [obj.parent and obj.parent.name, walk.COVER in obj, obj.hide_render]

    def put(name, items, field, wide, order=slice(None)):
        raw = recorder._points(items, field, wide)
        points[name] = np.frombuffer(raw, np.float32).reshape(-1, wide)[order]

    if obj.type == "MESH":
        faces = len(data.polygons)
        build.update(f"{len(data.vertices)} {len(data.edges)}".encode())
        whole, (corner, face) = _order(data)
        build.update(whole)
        put("co", data.vertices, "co", 3)
        for key in data.shape_keys.key_blocks if data.shape_keys else ():
            put(f"key/{key.name}", key.data, "co", 3)
        for layer in data.color_attributes:
            put(f"colour/{layer.name}", layer.data, "color", 4, _in_order(layer, corner, face))
        paint = np.frombuffer(recorder._points(data.polygons, "material_index", 1, np.int32), np.int32)
        look += [paint[face].tobytes(), _weights(obj)]
        for u in data.uv_layers:
            spots = np.frombuffer(recorder._points(u.uv, "vector", 2), np.float32).reshape(-1, 2)
            look.append((u.name, spots[corner].tobytes()))
    else:
        look.append([*recorder._plain(data)])
        for n, line in enumerate(data.splines):
            bezier = line.type == "BEZIER"
            items = line.bezier_points if bezier else line.points
            build.update(repr((line.type, len(items), line.use_cyclic_u)).encode())
            faces += len(items)
            put(f"{n}/co", items, "co", 3 if bezier else 4)
            for field in ("radius", "tilt"):
                put(f"{n}/{field}", items, field, 1)
            for field in ("handle_left", "handle_right") if bezier else ():
                put(f"{n}/{field}", items, field, 3)
    return {
        "build": build.hexdigest(),
        "faces": faces,
        "points": points,
        "rest": re.sub(r"\.\d{3}(?=['\"])", "", repr(look)),  # a thing that is there twice has a number
        "place": [list(q) for q in obj.matrix_basis],
    }


def _write(obj, points):
    data = obj.data
    for name, values in points.items():
        kind, _, rest = name.partition("/")
        flat = values.astype(np.float32).ravel()
        if name == "co":
            data.vertices.foreach_set("co", flat)
        elif kind == "key":
            data.shape_keys.key_blocks[rest].data.foreach_set("co", flat)
        elif kind == "colour":
            layer = data.color_attributes[rest]
            out = np.empty_like(values, np.float32)
            out[_in_order(layer, *_order(data)[1])] = np.clip(values, 0, None)
            layer.data.foreach_set("color", out.ravel())
        else:
            line = data.splines[int(kind)]
            items = line.bezier_points if line.type == "BEZIER" else line.points
            items.foreach_set(rest, flat)
    if obj.type == "MESH":
        data.update()
    else:
        data.update_tag()


def _place(base, new, mine, amount):
    """Where a thing goes that was carried from `base` to `new`, if it stands at `mine` now."""
    base, new, mine = Matrix(base), Matrix(new), Matrix(mine)
    if base == new:
        return mine
    if amount == 1:
        return new if mine == base else new @ base.inverted() @ mine
    far, turn, size = (new @ base.inverted()).decompose()
    axis, angle = turn.to_axis_angle()
    size = Vector([1 + (q - 1) * amount for q in size])
    return Matrix.LocRotScale(far * amount, Quaternion(axis, angle * amount), size) @ mine


def _archived(home, part, version):
    """{name: facts} of the objects of a part as they were; nothing of it stays."""
    file = home / moments.FOLDER / f"{part}-{version}.blend"
    if not file.is_file():
        raise story.Misfit(f"存档不见了：{file.name}")
    before = set(bpy.data.user_map())
    try:
        with bpy.data.libraries.load(str(file)) as (source, target):
            names = list(source.objects)
            target.objects = list(names)
        return {n: _facts(o) for n, o in zip(names, target.objects, strict=True) if o.get(walk.PART) == part}
    finally:
        bpy.data.batch_remove([q for q in bpy.data.user_map() if q not in before])


def _by_hand(home, part, was, then, amount):
    """Puts the difference between two versions of a part, either None, on top of what is there; how many points."""
    mine = walk._tagged()[0].get(part, [])
    now = moments_ops._version(mine) if mine else None
    if amount == 0 or now == then:
        return 0
    called = f"{part} "
    if now == was and amount == 1:
        if then is None:
            for obj in mine:
                walk._drop(obj)
        else:
            moments_ops._fetch(home, part, then)
        return 0
    if was is None or then is None:
        if amount != 1:
            raise story.Misfit(f"{called}是整件{'做出来' if was is None else '删掉'}的，不能只做一部分")
        if then is None:
            for obj in mine:
                walk._drop(obj)
            return 0
        raise story.Misfit(f"{called}那时还没有，现在已经有了，不知道要哪一个")
    if now is None:
        raise story.Misfit(f"{called}现在没有了，挪动没处放")
    base, new = _archived(home, part, was), _archived(home, part, then)
    here = {o.name: o for o in mine}
    facts = {n: _facts(o) for n, o in here.items()}
    if base == {} or (
        all(_equal(base[n], new[n]) for n in base.keys() & new.keys()) and base.keys() == new.keys()
    ):
        raise story.Misfit(f"{called}看不出改了什么，多半是它挂着的东西动了")
    if gone := [n for n in base.keys() & new.keys() if n not in here]:
        raise story.Misfit(f"{called}里没有 {'、'.join(gone)} 了")
    added = new.keys() - base.keys()
    if amount != 1 and (added or base.keys() - new.keys()):
        raise story.Misfit(f"{called}这次手改加了或删了物体，不能只用一部分")
    out = {n: story.merged(base[n], new[n], facts[n], amount, n) for n in base.keys() & new.keys()}
    places = {n: _place(base[n]["place"], new[n]["place"], facts[n]["place"], amount) for n in out}
    if added or any(q == "new" for q, _ in out.values()):  # the archive comes in whole, then gets the numbers
        if other := [n for n in here if n not in base] or [
            n for n, (q, _) in out.items() if q == "mine" and facts[n]["rest"] != new[n]["rest"]
        ]:
            raise story.Misfit(f"{called}的 {'、'.join(other)} 两边改得不一样，合不到一起")
        moments_ops._fetch(home, part, then)
        here = {o.name: o for o in walk._tagged()[0][part]}
    else:
        for name in base.keys() - new.keys():
            walk._drop(here[name])
    count = 0
    for name, (_, points) in out.items():
        _write(here[name], points)
        here[name].matrix_basis = places[name]
        far = [
            np.any(points[k] != q, axis=1)
            for k, q in facts[name]["points"].items()
            if k in points and len(q) == len(points[k])
        ]
        count += int(max((q.sum() for q in far), default=0))
    return count


def _equal(a, b):
    return (
        a["build"] == b["build"]
        and a["rest"] == b["rest"]
        and a["place"] == b["place"]
        and story._same(a["points"], b["points"])
    )


def _stand(on):
    """Selects what was selected when the operation was run; gives the names of what is not there any more."""
    here = bpy.context.view_layer.objects
    for obj in here:
        obj.select_set(obj.name in on["selected"])
    here.active = here.get(on["active"])
    return sorted(n for n in {*on["selected"], on["active"]} - {""} if n not in here)


def _once_more(ctx, home, action, row, was):
    """One step on top of what is there; `was`: the versions before it and after it in the old line."""
    if why := story.stuck(action):
        raise story.Misfit(why)
    kind = action["do"]
    if kind in ("op", "script"):
        root = prefs.project_root()
        for file, sign in action.get("files", {}).items():
            path = root / file
            if not path.is_file() or story.sign(path.read_bytes()) != sign:
                raise story.Misfit(f"它读的 {Path(file).name} 后来改过，再跑就不是那一步了")
        gone = _stand(action.get("on") or {"active": "", "selected": []})
        then = recorder.prints() if gone else None
    if kind == "op":
        op = REGISTRY.get(action["op"])
        values = action["params"] | ({"name": home.name} if op.id.startswith("asset.") else {})
        done = REGISTRY.within(op.id, values, ctx)
        ctx.view_layer.update()
        if gone and (not done.ok or (action.get("changed") and recorder.prints() == then)):
            raise story.Misfit(f"当时选着的 {'、'.join(gone)} 没有了。{'' if done.ok else done.message}")
        if not done.ok:
            raise story.Misfit(done.message)
    elif kind == "script":
        have = _have.get(action["text"], {})
        have[action["function"]](**action["params"])
    elif kind == "take":
        then = moments.find(moments.read(home), action["from"])["parts"]
        have = walk._tagged()[0]
        now = {p: moments_ops._version(q) for p, q in have.items()}
        moments_ops._turn(
            home, have, now, moments.mixed(now, then, action["parts"]) if action["parts"] else now
        )
    elif kind == "tag" and all(n in ctx.scene.objects for q in action["made"].values() for n in q):
        walk._taken({p: [ctx.scene.objects[n] for n in q] for p, q in action["made"].items()})
    else:
        ctx.view_layer.update()
        before, after = was
        for part in action["parts"]:
            _by_hand(home, part, before.get(part), after.get(part), action.get("params", {}).get("amount", 1))
    ctx.view_layer.update()


def _aside(todo):
    """What the old steps made and no moment keeps makes room for what they make now; it is hidden, not deleted."""
    for name in {n for _, did in todo for q in did for n in q.get("new", ())}:
        obj = bpy.context.scene.objects.get(name)
        if obj is not None and walk.PART not in obj:
            obj.name = f"{name}.旧"
            obj.hide_render = True
            obj.hide_set(True)


def _versions(ctx):
    ctx.view_layer.update()
    have = walk._tagged()[0]
    return have, {p: moments_ops._version(q) for p, q in have.items()}


def _measured(home, state, row, have):
    """What the checks say now, if they were asked at that moment of the old line, too."""
    if not row.get("checks"):
        return {}
    try:
        folder, told = walk._pack(state["pack"])
    except ValueError:
        return {}
    covers = walk._tagged()[1]
    found = walk._found(home, folder, told, state, have, steps.left(row["step"], covers))
    return {"checks": walk.checks.row(found), "kind": row.get("kind", "anime")} if found is not None else {}


def _on_top(ctx, home, state, todo, notes, draw):
    """Does the steps again, a moment for each. Gives ([(old number, new number or None)], what stopped it or "")."""
    made = []
    rows = moments.read(home)
    for row, did in todo:
        was = moments.came(rows, row)
        kept = _versions(ctx)[1]
        state |= {"step": row["step"], "round": row["round"]}
        said = {}
        try:
            for action in did:
                _once_more(ctx, home, action, row, (was["parts"] if was else {}, row["parts"]))
            have, now = _versions(ctx)
            if not have:
                raise story.Misfit("做完一件都不剩")
            state |= {"step": row["step"], "round": row["round"]}
            if now == row["parts"]:  # the same came out: nothing of it has to be drawn or measured again
                said = {k: row[k] for k in ("checks", "kind") if k in row}
            else:
                said = _measured(home, state, row, have)
        except Exception as error:
            have, now = _versions(ctx)
            moments_ops._turn(home, have, now, kept)
            ctx.view_layer.update()
            plain = isinstance(error, ValueError)
            return (
                made,
                f"第 {row['number']} 步（{story.brief(did[0]) if len(did) == 1 else row.get('note', '')}）"
                + (f"：{error}" if plain else f"：{type(error).__name__}: {error}"),
            )
        new = moments_ops.keep(
            home,
            state,
            notes.get(row["number"], row.get("note", "")),
            draw or row is todo[-1][0],
            by=did,
            again=row["number"],
            **said,
        )
        made.append((row["number"], new["number"] if new else None))
    return made, ""


def _gate(home, todo, last):
    """None if all scripts are at hand, else what has to go through the gate for scripts."""
    did = [q for _, all_ in todo for q in all_]
    if all(q["do"] != "script" or q["function"] in _have.get(q["text"], {}) for q in did):
        return None
    line = f"from {__package__} import story_ops\n\nresult = story_ops.{last}"
    return Result(
        False,
        "后面有脚本的步。脚本只能从 run_python 跑：把 gate 里的整段交给它（或放进自己的 Blender 脚本里跑），"
        "它会改好这一步、把后面的做完",
        {"gate": story.call(home, did, line)},
    )


def _ready(ctx, v):
    """The figure, its state, and its history with the scene as it is kept at the end."""
    home = _folder(v["name"])
    path, state = moments_ops._state(home)
    have = walk._tagged()[0]
    if have and (other := ctx.scene.get(walk.ASSET, v["name"])) != v["name"]:
        raise ValueError(f"这个场景里是 {other}，不是 {v['name']}；换个空场景再来")
    return home, path, state, have


def _save(ctx, v, path, state):
    for key in ("only", "drawn"):
        state.pop(key, None)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=1), "utf-8")
    ctx.scene[walk.ASSET] = v["name"]


def _go(ctx, home, state, number, line):
    """The scene, and where the work stands, as at this moment; 0 is before the first."""
    rows = moments.read(home)
    row = moments.find(rows, number) if number else {"parts": {}, "step": state["step"], "round": 0}
    have, now = _versions(ctx)
    change = moments_ops._turn(home, have, now, row["parts"])
    ctx.view_layer.update()
    state |= {"step": row["step"], "round": row.get("round", 0)}
    moments.go(home, number, line)
    return change


def _fresh(rows, call, usual):
    """A name for a new line."""
    have = moments.lines(rows)
    if call:
        if call in have:
            raise ValueError(f"已经有一条叫 {call} 的线，换个名字")
        return call
    name, n = usual, 2
    while name in have:
        name, n = f"{usual} {n}", n + 1
    return name


def _result(home, old, made, stopped, line, took, of):
    rows = moments.read(home)
    new = [n for _, n in made if n]
    told = {"line": line, "moments": [list(q) for q in made], "seconds": round(took, 1)}
    said = f"新线“{line}”：" if new else ""
    said += (
        f"第 {made[0][0]}–{made[-1][0]} 步重做完，成了第 {new[0]}–{new[-1]} 步，" if new else "一步也没做成，"
    )
    said += f"用 {took:.1f} 秒。原来的线还在"
    if stopped:
        told["stopped"] = stopped
        said += f"。停在{stopped}"
        if new:
            after = int(stopped.split(" ")[1])
            said += f"。前面做好的都留着；照现在的样子把这一步补上，再用 asset.again of={of} after={after} 接着做后面的"
    if new:
        pair = [(o, n) for o, n in made if n][-1]
        found = moments.compared(rows, *pair)
        told |= {"against": pair[0]} | {k: found[k] for k in ("parts", "better", "worse")}
        if None in found["failed"]:
            said += f"。第 {pair[0]} 步那时没查过，没法比"
        else:
            said += f"。和第 {pair[0]} 步比，变好：{'；'.join(found['better']) or '没有'}"
            said += f"。变差：{'；'.join(found['worse']) or '没有'}"
            told["failed"] = found["failed"][1]
    return Result(not stopped or bool(new), said, told)


def _run(ctx, v, home, path, state, todo, line, start, notes, of):
    """Goes to `start`, None for where the work stands, and does the steps again there; all as it was if none fits."""
    began = time.perf_counter()
    rows = moments.read(home)
    back = moments.here(home, rows)
    _aside(todo)
    if start is not None:
        _go(ctx, home, state, start, line)
    walk.replaying = True
    try:
        made, stopped = _on_top(ctx, home, state, todo, notes, v["draw"])
    finally:
        walk.replaying = False
    if stopped and made and made[-1][1]:  # the last one that there is is looked at
        moments_ops._marked(home, state, {made[-1][1]})
    if not any(n for _, n in made):
        _go(ctx, home, state, back["number"], back["line"])
    _save(ctx, v, path, state)
    return _result(home, rows, made, stopped, line, time.perf_counter() - began, of)


def _way(rows, at, row):
    """The moments from this one to the end of its line: the one the work is on, if it is on the way there."""
    way = moments.path(rows, at["number"])
    line = at["line"]
    if row not in way:
        line = moments.line_of(row)
        way = moments.path(rows, moments.lines(rows)[line]["last"])
    return line, [(q, story.steps_of(rows, q)) for q in way[way.index(row) :]]


def _change(ctx, v):
    home, path, state, have = _ready(ctx, v)
    try:
        given = json.loads(v["set"] or "{}")
        assert isinstance(given, dict)
    except (AssertionError, json.JSONDecodeError):
        raise ValueError('set 写成 {"width": 0.8}') from None
    row, place = story.chosen(moments.read(home), v["step"], given)
    if have:
        ctx.view_layer.update()
        moments_ops.keep(home, state, "改之前自动存的")
    rows = moments.read(home)
    of, todo = _way(rows, moments.here(home, rows), row)
    did = list(todo[0][1])
    was = did[place].get("params", {})
    did[place] = story.with_numbers(did[place], given)
    todo[0] = row, did
    if v["now"]:
        todo = [(r, [_as_now(home, q) for q in q_]) for r, q_ in todo]
    elif all(was.get(k) == q for k, q in given.items()):
        raise ValueError(f"数没有变：{story.brief(did[place])}")
    told = "，".join(f"{k} {story._short(was[k])}→{story._short(q)}" for k, q in given.items()) or "换了脚本"
    line = _fresh(rows, v["call"], f"第{row['number']}步 {told}"[:40])
    numbers = f"{given!r}, call={v['call']!r}, now={v['now']}"
    if gate := _gate(home, todo, f"change({v['name']!r}, {v['step']!r}, {numbers}, have=have)"):
        return gate
    start = row.get("came", row["number"] - 1) or 0
    notes = {row["number"]: f"{row.get('note', '')}（{told}）".lstrip()}
    return _run(ctx, v, home, path, state, todo, line, start, notes, of)


def _as_now(home, action):
    """The same step with the script as it is now; numbers that it has no more fall away, new ones get their own."""
    if action["do"] != "script":
        return action
    sign, text = story.keep_text(home, action["file"])
    has = story.signature(text, action["function"])
    params = {k: action["params"].get(k, q) for k, q in has.items()}
    if lacks := [k for k, q in params.items() if q is None and k not in action["params"]]:
        raise ValueError(f"{action['function']} 现在还要 {'、'.join(lacks)}，给它们默认值")
    return action | {"text": sign, "params": params}


def _again(ctx, v):
    home, path, state, have = _ready(ctx, v)
    if not have:
        raise ValueError("场景是空的，先用 asset.line 去到要接着做的那条线")
    rows = moments.read(home)
    lines = moments.lines(rows)
    if v["of"] not in lines:
        raise ValueError(f"没有叫 {v['of']} 的线；有 {'、'.join(lines)}")
    way = moments.path(rows, lines[v["of"]]["last"])
    todo = [(q, story.steps_of(rows, q)) for q in way if q["number"] > v["after"]]
    if not todo:
        raise ValueError(f"{v['of']} 第 {v['after']} 步之后没有了")
    if gate := _gate(home, todo, f"again({v['name']!r}, {v['of']!r}, {v['after']}, have=have)"):
        return gate
    ctx.view_layer.update()
    moments_ops.keep(home, state, "接着做之前自动存的")
    at = moments.here(home, moments.read(home))
    if at["line"] == v["of"]:
        raise ValueError("就在这条线上，接上去会混在一起；先用 asset.line at=第几步 call=名字 另起一条")
    return _run(ctx, v, home, path, state, todo, at["line"], None, {}, v["of"])


def _line(ctx, v):
    home, path, state, have = _ready(ctx, v)
    rows = moments.read(home)
    if not rows:
        raise ValueError("时间轴还是空的，用 asset.walk 看一次，或用 asset.keep 存一步")
    lines = moments.lines(rows)
    if v["at"] or v["to"]:
        if v["to"] and v["to"] not in lines:
            raise ValueError(f"没有叫 {v['to']} 的线；有 {'、'.join(lines)}")
        if have:
            ctx.view_layer.update()
            moments_ops.keep(home, state, "换线之前自动存的")
            rows = moments.read(home)
            lines = moments.lines(rows)
        number = v["at"] or lines[v["to"]]["last"]
        moments.find(rows, number)
        line = _fresh(rows, v["call"], f"从第{number}步") if v["at"] else v["to"]
        change = _go(ctx, home, state, number, line)
        _save(ctx, v, path, state)
        said = f"{'从第' if v['at'] else '现在是'} {number} 步{'起另开一条线' if v['at'] else '，线'}“{line}”，换了 {len(change)} 件"
    else:
        said = story._lines(rows, moments.here(home, rows))
    at = moments.here(home, moments.read(home))
    looks = tries.read(home)
    told = {k: q | {"best": loop.best(rows, looks, q["last"])} for k, q in lines.items()}
    return Result(True, said, {"here": at, "lines": told})


def _compare(ctx, v):
    home = _folder(v["name"])
    rows = moments.read(home)
    lines = moments.lines(rows)
    ends = []
    for key in (v["one"], v["other"]):
        if key in lines:
            ends.append(lines[key]["last"])
        elif key.isdigit():
            ends.append(moments.find(rows, int(key))["number"])
        else:
            raise ValueError(f"写线的名字或第几步；线有 {'、'.join(lines)}")
    found = moments.compared(rows, *ends)
    said = f"第 {ends[0]} 步和第 {ends[1]} 步：不一样的有 {'、'.join(found['parts']) or '没有'}"
    if None in found["failed"]:
        said += "。有一步没查过，检查没法比；在那条线上 asset.walk 看一次就有"
    else:
        for k, name in (("better", "后一个好些"), ("worse", "后一个差些")):
            said += f"。{name}：{'；'.join(found[k]) or '没有'}"
        said += f"。没过的：{len(found['failed'][0])} 项和 {len(found['failed'][1])} 项"
    if found["parts"]:
        said += f"。只要其中一件：asset.back number={ends[1]} parts={found['parts'][0]}"
    return Result(True, said, {"moments": ends, **found})


def _story(ctx, v):
    home = _folder(v["name"])
    rows = moments.read(home)
    if not rows:
        raise ValueError("时间轴还是空的")
    at, lines = moments.here(home, rows), moments.lines(rows)
    if v["of"] and v["of"] not in lines:
        raise ValueError(f"没有叫 {v['of']} 的线；有 {'、'.join(lines)}")
    number = lines[v["of"]]["last"] if v["of"] else at["number"]
    looks = tries.read(home)
    top = loop.best(rows, looks, number)
    words = f"\n最好的：第 {'、'.join(map(str, top))} 步" if top else ""
    text = story.told(rows, looks, number, at, story.usual, v["room"] - len(words))
    return Result(True, text + words, {"here": at, "best": top})


def _step(ctx, v):
    home = _folder(v["name"])
    moments_ops._state(home)
    sign, text = story.keep_text(home, v["file"])
    has = story.signature(text, v["function"])
    try:
        given = json.loads(v["numbers"] or "{}")
        assert isinstance(given, dict)
    except (AssertionError, json.JSONDecodeError):
        raise ValueError('numbers 写成 {"width": 0.8}') from None
    if strange := [k for k in given if k not in has]:
        raise ValueError(f"{v['function']} 没有 {'、'.join(strange)}；有 {'、'.join(has) or '（没有数）'}")
    if lacks := [k for k, q in has.items() if q is None and k not in given]:
        raise ValueError(f"{v['function']} 还要 {'、'.join(lacks)}")
    numbers = has | given
    action = {"do": "script", "file": v["file"], "function": v["function"], "text": sign}
    if v["function"] not in _have.get(sign, {}):
        line = f"from {__package__} import story_ops\n\nresult = story_ops.step({v['name']!r}, {v['file']!r}, {v['function']!r}, {given!r}, have=have)"
        return Result(
            False,
            "脚本只能从 run_python 跑：把 gate 里的整段交给它，或放进自己的 Blender 脚本里跑",
            {"gate": story.call(home, [action], line)},
        )
    _have[sign][v["function"]](**numbers)
    ctx.view_layer.update()
    return Result(
        True,
        f"{story.label(action)}做完",
        {**{k: action[k] for k in ("file", "function", "text")}, "numbers": numbers},
    )


def _through(ident, have, **values):
    """For a script that is already allowed to run: an operation that may use its functions."""
    _have.update(have)
    try:
        done = REGISTRY.invoke(
            ident,
            values,
            bpy.context,
            actor="agent",
            log_path=prefs.log_dir() / "runs.jsonl",
            project_root=prefs.project_root(),
        )
    finally:
        _have.clear()
    return done.message


def step(name, file, function, numbers=None, have=None):
    """Runs a function of steps/`file` as a step of the history. From a script: give the function itself."""
    if callable(function):
        home = _folder(name)
        sign, _ = story.keep_text(home, file)
        at = inspect.getsourcefile(function)
        if at and Path(at).is_file() and story.sign(Path(at).read_bytes()) != sign:
            raise ValueError(f"跑的 {function.__name__} 不是 {story.FOLDER}/{file} 里的那个")
        have, function = {sign: {function.__name__: function}}, function.__name__
    return _through(
        "asset.step", have or {}, name=name, file=file, function=function, numbers=json.dumps(numbers or {})
    )


def change(name, step, numbers, call="", now=False, have=None):
    values = {"name": name, "step": str(step), "set": json.dumps(numbers), "call": call, "now": now}
    return _through("asset.change", have or {}, **values)


def again(name, of, after, have=None):
    return _through("asset.again", have or {}, name=name, of=of, after=after)


_NAME = Param("name", "str", "资产名", required=True)
for operation in (
    Operation(
        id="asset.step",
        label="跑脚本里的一个函数",
        description="Runs one function of a script kept with the figure (assets/<name>/steps/<file>.py) as a step of its "
        "history: the function and its numbers are remembered, so that a number can be changed later with asset.change. "
        "Scripts only run through run_python: called from elsewhere this gives `gate`, the text to hand to run_python. "
        "Write one function for one part, sizes as named parameters with plain numbers as defaults; it tags what it "
        "makes with obj['mrelay_part'] = '<part>'.",
        params=(
            _NAME,
            Param("file", "str", "steps 里的文件名", required=True),
            Param("function", "str", "函数名", required=True),
            Param("numbers", "str", 'JSON：{"width": 0.8}', default="{}"),
        ),
        run=_step,
    ),
    Operation(
        id="asset.change",
        label="改中间一步的数，后面照做",
        description="Changes numbers of a step in the middle of the history and does all later steps again on top, as a new line; "
        "the old one stays. step: 4, or 4.2 for the second thing done in moment 4. A change made by hand has the number "
        "`amount` (1 as it was, 0.5 half, 0 not at all; modifiers and materials come whole). Stops at the first step that does not fit and says why. Answers "
        "which checks became better or worse than in the old line. asset.story shows the steps and their numbers.",
        params=(
            _NAME,
            Param("step", "str", "第几步：4 或 4.2", required=True),
            Param("set", "str", '新的数，JSON：{"width": 0.8}', default="{}"),
            Param("call", "str", "新线的名字", default=""),
            Param(
                "draw", "bool", "中间的步也画图；不画快得多，要看再用 asset.play 带 fill 补", default=False
            ),
            Param("now", "bool", "脚本用现在的内容，不用当时的", default=False),
        ),
        run=_change,
        effect="writes_files",
    ),
    Operation(
        id="asset.again",
        label="把另一条线后面的步接上来",
        description="Does the steps of a line after a moment again on top of what is in the scene: after the shape was changed by "
        "hand in the middle (asset.line at=3 call=..., change it, then this), or to go on behind a step that did not fit.",
        params=(
            _NAME,
            Param("of", "str", "哪条线", default=moments.MAIN),
            Param("after", "int", "第几步之后的", required=True, min=0),
            Param(
                "draw", "bool", "中间的步也画图；不画快得多，要看再用 asset.play 带 fill 补", default=False
            ),
        ),
        run=_again,
        effect="writes_files",
    ),
    Operation(
        id="asset.line",
        label="时间轴的线",
        description="The lines of the history: without more it lists them. `to` goes to the end of a line; `at` starts a new one "
        "from a moment, named `call`. The scene is kept first.",
        params=(
            _NAME,
            Param("to", "str", "去哪条线", default=""),
            Param("at", "int", "从第几步另开一条", default=0, min=0),
            Param("call", "str", "新线的名字", default=""),
        ),
        run=_line,
        effect="writes_files",
    ),
    Operation(
        id="asset.compare",
        label="比两条线",
        description="Two lines, or two moments, next to each other: the parts that differ and the checks that are better or worse. "
        "To take one part over, use asset.back with the number of that moment and the part.",
        params=(
            _NAME,
            Param("one", "str", "线的名字或第几步", required=True),
            Param("other", "str", "线的名字或第几步", required=True),
        ),
        run=_compare,
        effect="readonly",
    ),
    Operation(
        id="asset.story",
        label="时间轴写成字",
        description="The history as short text: for each step the function, its numbers, what it changed, which checks did not pass and "
        "what a person said. Read it first, find the step that went wrong, and change its number with asset.change.",
        params=(
            _NAME,
            Param("of", "str", "哪条线，空着是现在这条", default=""),
            Param("room", "int", "最多多少字", default=story.ROOM, min=500, max=30000),
        ),
        run=_story,
        effect="readonly",
    ),
):
    REGISTRY.add(operation)
