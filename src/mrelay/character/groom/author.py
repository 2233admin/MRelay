# SPDX-License-Identifier: GPL-3.0-only
"""Making hair from nothing on any head, as registered operations: groups with a guide each, rows of locks, single strokes,
presets, and one list of parameters that can be read and changed.

The hairstyle is plain data (style.py), kept as JSON on the scene. Every group is one hair object that is built from it anew
when the group changes; the stack of operators and the solver then work on it like on any other hair.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import bpy
import numpy as np

from ...core.ops import REGISTRY, Operation, Param, Result
from . import fill, guide, live, ops, reduce, sheet, store, strand, style, views, words

KEY, MINE, SHOWN, ONE = "mrelay_hairstyle", "mrelay_hair_group", "mrelay_hair_guide", "mrelay_hair_merged"
VIEWS = live.VIEWS
PRESETS = Path(__file__).parent / "presets"
FAR = 0.6  # a stroke further off the guide than this was hardly meant for it


# ---------------------------------------------------------------- the style and the scene
def read(scene):
    text = scene.get(KEY)
    return json.loads(text) if text else style.new()


def _save(scene, data):
    scene[KEY] = style.dump(data)


def _objects(scene, key=MINE):
    return {o[key]: o for o in scene.objects if key in o and o.type == "MESH"}


def whole(path, write):
    """Give `write` a file beside `path` and put it in its place when it is finished: what was there before survives a
    write that breaks off."""
    part = path.with_name(f"{path.stem}.{os.getpid()}.part{path.suffix}")
    try:
        write(part)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def _place(context):
    """The head as the guide needs it, and how to get from its units to the scene."""
    ops._guess_skin(context.scene, context.scene.mrelay_groom)
    return live.place(context.scene)


def _leave_edit(context):
    """What is being edited, a curve, a cage or the hair itself, is only taken over when its edit mode is left."""
    live.leave_edit(context.scene)
    now = context.view_layer.objects.active
    if now is not None and now.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")


NOTHING = (
    "场景里还没有头发；先用 groom.hood、groom.add_group 或 groom.load_preset，现成的头发网格用 groom.adopt"
)
NOT_DRAWN = "这是认来的网格，没有参数可调：改一束的走向、长短、宽窄用 groom.trace，成组变形用 groom.add，修毛病用 groom.repair"


def _drop(obj):
    mesh = obj.data
    bpy.data.objects.remove(obj)
    if not mesh.users:
        bpy.data.meshes.remove(mesh)


def _object(context, name):
    obj = bpy.data.objects.new(name, bpy.data.meshes.new(name))
    head = context.scene.mrelay_groom.head
    (head.users_collection[0] if head.users_collection else context.scene.collection).objects.link(obj)
    context.view_layer.update()
    return obj


def _fresh(obj, points, faces):
    """New points and faces for an object; its materials, modifiers and place stay."""
    old = obj.data
    mesh = bpy.data.meshes.new(old.name)
    mesh.from_pydata(points.tolist(), [], faces)
    for m in old.materials:
        mesh.materials.append(m)
    obj.data = mesh
    if not old.users:
        bpy.data.meshes.remove(old)
    return mesh


def _round(face):
    """The corners of a face from the lowest number on, the same whichever way round it is wound."""
    i = face.index(min(face))
    a = (*face[i:], *face[:i])
    return min(a, (a[0], *a[:0:-1]))


def _moved(obj, x):
    """What was done to the hair by hand or by applying the stack since it was made; None if that no longer fits."""
    mesh = obj.data
    if "hair_made" not in mesh.attributes:
        return 0.0, False
    now = store.read(obj)[0]
    away = store.rest_points(obj, now) - store._get(mesh, "hair_made", "vector", 3)
    if np.abs(away).max(initial=0) < 1e-4 * max(float(np.ptp(now, axis=0).max()), 1e-9):
        return 0.0, False
    # what was moved belongs to the points: a face turned round, by a repair or by an older version, takes nothing away
    same = len(mesh.vertices) == len(x[0]) and [_round(tuple(p.vertices)) for p in mesh.polygons] == [
        _round(tuple(f)) for f in x[1]
    ]
    return (away, False) if same else (0.0, True)


def _as_made(obj, where):
    """The points and faces of a group as they were built, in head units, for the hair that is laid over it."""
    mesh = obj.data
    return where.into(obj, store._get(mesh, "hair_made", "vector", 3)), [
        list(p.vertices) for p in mesh.polygons
    ]


def _make(context, data, names=None, *, redraw=False):
    """Build the groups in `names` (all if none are given) and run the stack. Gives what has to be said about it."""
    scene, state = context.scene, context.scene.mrelay_groom
    _leave_edit(context)
    head, where = _place(context)
    live.runnable(scene)
    from . import block

    have, said = _objects(scene), []
    ids = {g["id"] for g in data["groups"]}
    for key in [k for k in have if k not in ids]:
        _drop(have.pop(key))
    fresh, inner = {}, []
    for g in sorted(data["groups"], key=lambda g: style.PARTS[g["part"]]):
        obj = have.get(g["id"])
        if names is not None and g["name"] not in names:
            if g["show"] and obj is not None and "hair_made" in obj.data.attributes:
                inner.append(_as_made(obj, where))
            continue
        if obj is not None and block.KEY in obj and not redraw:
            raise ValueError(
                f"{g['name']} 已经分步修改，用 groom.cut、bend、finish 或 open 接着改；整张重画用 groom.hood fresh=true"
            )
        x = style.build_group(g, head, style.below(inner)) if g["show"] else None
        if x is None:
            if obj is not None:
                _drop(obj)
            continue
        inner.append(x)
        new = obj is None
        if new:
            obj = _object(context, f"Hair.{g['name']}")
            obj[MINE] = g["id"]
            smooth = obj.modifiers.new("细分", "SUBSURF")
            smooth.levels, smooth.render_levels = 0, 2  # the form is made on the cage; smoothing comes last
        obj.name = f"Hair.{g['name']}"
        away, lost = (0.0, False) if new else _moved(obj, x)
        if lost:
            said.append(f"{g['name']}的面数变了，手动改过的地方没能带过来")
        made = where.out(obj, x[0])
        mesh = _fresh(obj, made, x[1])
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        store.mark(obj, x)
        sharp = np.zeros(len(made), np.float32)
        sharp[x[4]] = 1
        store._put(mesh, "crease_vert", "FLOAT", "POINT", "value", sharp)
        store.write(obj, made + away, made + away)
        store._put(mesh, "hair_made", "FLOAT_VECTOR", "POINT", "vector", np.asarray(made, np.float32))
        if "form" in g and g["kind"] == "draw":
            obj.pop(block.KEY, None)
            block.remember(obj, g, x)
        fresh[g["name"]] = style.PARTS[g["part"]]
    known = {g.name for g in state.groups}
    ops._refill(context)
    for row in state.groups:
        if row.name in fresh and row.name not in known:
            row.layer = fresh[row.name]
    _save(scene, data)
    for key, obj in _objects(scene, SHOWN).items():
        kind, _, group = key.partition(":")
        g = next((q for q in data["groups"] if q["id"] == group), None)
        if g is None or g["kind"] == "base":
            _drop(obj)
        else:
            _draw_guide(context, g, kind, style.guide_of(g, head), where)
    ops._again(context)
    return said


def _done(text, said, **outputs):
    return Result(True, "；".join([text, *said]), outputs)


def _json(text, what, kind):
    try:
        value = json.loads(text)
    except ValueError as error:
        raise ValueError(f"{what}要写成 JSON：{error}") from None
    if not isinstance(value, kind):
        raise ValueError(f"{what}写错了：{text[:60]}")
    return value


def _names(text):
    return [q.strip() for q in str(text).replace("，", ",").replace("、", ",").split(",") if q.strip()]


def _groups(data, text):
    if not data["groups"]:
        raise ValueError(NOT_DRAWN if live.hair(bpy.context.scene) else NOTHING)
    if not text:
        raise ValueError(f"要说是哪一组；现有：{'、'.join(g['name'] for g in data['groups'])}")
    if text == ops.ALL:
        return list(data["groups"])
    return [style.group_of(data, q) for q in _names(text)]


def _locks(group, text):
    """The locks named in `text`: numbers in the row from 0 for a row, the strokes for drawn hair."""
    out = []
    for name in _names(text):
        if group["kind"] == "base":
            raise ValueError("底发是一整张，没有单独的发束")
        if group["kind"] == "draw":
            out.append(style.strand_of(group, sheet.lock_of(name))["id"])
            continue
        n = sheet.lock_of(name).removeprefix(f"{group['name']}·")
        many = round(fill.settings(group["fill"])["count"])
        if not n.isdigit() or not 1 <= int(n) <= many:
            raise ValueError(f"{group['name']}没有发束 {name}，可写 1 到 {many}")
        out.append(str(int(n) - 1))
    return out


# ---------------------------------------------------------------- groups and parameters
def _change(data, group, locks, values):
    """Set {path: value} on a group or on some locks of it. Gives what has to be said."""
    said = []
    if "name" in values and any(g is not group and g["name"] == values["name"] for g in data["groups"]):
        raise ValueError(f"已经有叫 {values['name']} 的组")
    for path, value in values.items():
        if not locks:
            style.change(group, path, value)
            by_itself = group["kind"] == "fill" and fill.settings(group["fill"])["cover"]
            if path == "hair.width" and value is not None and by_itself:
                group["fill"]["cover"] = 0
                said.append(f"{group['name']}改成用给定的宽，不再按间距自动定宽")
        for lock in locks:
            key = path.removeprefix("hair.")
            style.change(group, f"each.{lock}.{key}" if group["kind"] == "fill" else f"{lock}.{key}", value)
    return said


def _add_group(context, values):
    data = read(context.scene)
    kind = "base" if values["part"] == "底发" else {"ROW": "fill", "DRAW": "draw"}[values["kind"]]
    g = style.add_group(data, values["part"], kind, values.get("name", ""))
    said = _change(data, g, [], _json(values.get("values") or "{}", "参数", dict))
    said += _make(context, data, [g["name"]])
    return _done(f"加了一组{g['name']}", said, group=g["name"], locks=_count(context, g))


def _count(context, group):
    obj = _objects(context.scene).get(group["id"])
    return json.loads(obj[store.KEY])["name"] if obj is not None else []


def _set_params(context, values):
    data = read(context.scene)
    many = _groups(data, values["group"])
    given = _json(values["values"], "参数", dict)
    if values.get("lock") and len(many) > 1:
        raise ValueError("改单独的发束时只能写一个组")
    said = []
    for g in many:
        if len(many) > 1:  # over several groups a slider only some of them have is no mistake
            given_here = {k: v for k, v in given.items() if k.partition(".")[0] in g}
            said += _change(data, g, [], given_here)
        else:
            said += _change(data, g, _locks(g, values.get("lock", "")), given)
    said += _make(context, data, [g["name"] for g in many])
    if "part" in given:
        for row in context.scene.mrelay_groom.groups:
            if row.name in {g["name"] for g in many}:
                row.layer = style.PARTS[given["part"]]
    return _done(f"改了 {'、'.join(g['name'] for g in many)}", said)


def _params(context, values):
    data = read(context.scene)
    (g, *more) = _groups(data, values["group"])
    if more:
        raise ValueError("一次看一个组")
    locks = _locks(g, values.get("lock", ""))
    if len(locks) > 1:
        raise ValueError("一次看一束")
    rows = style.params(g, *locks)
    if locks and g["kind"] == "draw":
        rows.append({"path": f"{locks[0]}.points", "value": style.strand_of(g, locks[0])["points"]})
    own = [f"{r['path']}={r['value']}" for r in rows if r.get("own")]
    return Result(True, "改过的：" + ("、".join(own) or "都是默认"), {"params": rows})


def _list(context, values):
    out = []
    for g in read(context.scene)["groups"]:
        row = {
            "name": g["name"],
            "part": g["part"],
            "kind": g["kind"],
            "show": g["show"],
            "locks": _count(context, g),
        }
        out.append(row)
    text = "；".join(f"{r['name']} {len(r['locks'])} 束" + ("" if r["show"] else "（藏着）") for r in out)
    state = context.scene.mrelay_groom
    mine = {o.name for o in _objects(context.scene).values()}
    for o in live.hair(context.scene):  # hair from elsewhere: a mesh, no strokes
        if o.name not in mine:
            head, whole = json.loads(o[store.KEY]), {}
            groups = head.get("groups") or [head["group"]] * len(head["name"])
            for name, group in zip(head["name"], groups, strict=True):  # sewn together they keep their groups
                whole.setdefault(group, []).append(name)
            out += [
                {"name": g, "part": "", "kind": "mesh", "show": True, "locks": names, "net": o.name}
                for g, names in whole.items()
            ]
    text = text or "；".join(f"{r['name']} {len(r['locks'])} 束" for r in out)
    now = words.brief(state)
    if any(r["kind"] == "mesh" for r in out):
        text += "。" + NOT_DRAWN
    said = [f"要改（{i}）：{w['lock'] or '整头'} {w['text']}" for i, w in enumerate(now["words"])]
    if now["words"]:
        said.append("改完用 groom.tell done=前面的号 勾掉")
    if now["held"]:
        said.append(f"{'、'.join(now['held'])} 留出来验收，groom.look 不给看，只在 groom.versus 里比")
    if now["problems"]:
        said.append("还没解决：" + "、".join(f"{n} 束{k}" for k, n in now["problems"].items()))
    if now["last"]:
        said.append("上次做了：" + now["last"][-1]["op"] + "，" + now["last"][-1]["said"])
    text = "\n".join([text or "还没有做过头发", *said])
    return Result(True, text, {"groups": out, "presets": _presets(), **now})


def _duplicate(context, values):
    data = read(context.scene)
    (g, *more) = _groups(data, values["group"])
    locks = _locks(g, values.get("lock", ""))
    if more or len(locks) > 1:
        raise ValueError("一次复制一组或一束")
    if locks and g["kind"] == "fill":
        raise ValueError("一整排里的发束不能单独复制，先用 groom.convert 转成手画")
    new = style.duplicate(data, g["name"], *locks)
    if values.get("mirror", True):
        style.flip(data, *((g["name"], new["id"]) if locks else (new["name"],)))
    said = _make(context, data, [g["name"] if locks else new["name"]])
    return _done(
        f"复制出{new['name']}" + ("，已翻到另一边" if values.get("mirror", True) else ""),
        said,
        name=new["name"],
    )


def _flip(context, values):
    data = read(context.scene)
    many = _groups(data, values["group"])
    for g in many:
        locks = _locks(g, values.get("lock", ""))
        if locks and g["kind"] == "fill":
            raise ValueError("一整排里的发束不能单独翻，先用 groom.convert 转成手画")
        for one in locks or [""]:
            style.flip(data, g["name"], one)
    return _done("已左右翻", _make(context, data, [g["name"] for g in many]))


def _delete(context, values):
    data = read(context.scene)
    many = _groups(data, values["group"])
    if values.get("lock") and len(many) > 1:
        raise ValueError("删单独的发束时只能写一个组")
    text = f"删了 {'、'.join(g['name'] for g in many)}"
    for g in many:
        locks = _locks(g, values.get("lock", ""))
        if locks and g["kind"] == "fill":
            for n in locks:
                style.change(g, f"each.{n}.show", False)
            text = f"{g['name']}里藏起了 {len(locks)} 束，把它的 show 设回 true 就回来"
        elif locks:
            for one in locks:
                style.delete(data, g["name"], one)
            text = f"{g['name']}里删了 {len(locks)} 束"
        else:
            style.delete(data, g["name"])
    left = [g["name"] for g in many if g in data["groups"]]
    return _done(text, _make(context, data, left))


def _convert(context, values):
    data = read(context.scene)
    many = _groups(data, values["group"])
    head, _ = _place(context)
    for g in many:
        style.convert(data, g["name"], head)
    said = _make(context, data, [g["name"] for g in many])
    return _done(f"{'、'.join(g['name'] for g in many)}转成了手画，可以逐束改", said)


# ---------------------------------------------------------------- strokes
def _lines(objects):
    """The lines of the picked curve objects in world space, each in the direction it was drawn."""
    out = []
    for o in objects:
        m = np.array(o.matrix_world)
        if o.type == "CURVES":
            at = np.empty(len(o.data.points) * 3, np.float32)
            o.data.points.foreach_get("position", at)
            found = [at.reshape(-1, 3)[c.first_point_index :][: c.points_length] for c in o.data.curves]
        else:
            seen = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
            mesh = seen.to_mesh()
            at = np.array([v.co for v in mesh.vertices]).reshape(-1, 3)
            if mesh.polygons:
                raise ValueError(f"{o.name} 有粗细或倒角，先关掉，只留一条线")
            cut = np.ones(len(at), bool)
            for e in mesh.edges:  # points of one line follow each other
                cut[max(e.vertices)] = False
            found = np.split(at, np.nonzero(cut)[0][1:]) if len(at) else []
            seen.to_mesh_clear()
        out += [np.asarray(q, float) @ m[:3, :3].T + m[:3, 3] for q in found if len(q) > 1]
    return out


def _even(line, keep):
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    if far[-1] < 1e-9 or len(line) <= keep:
        return line
    return np.stack([np.interp(np.linspace(0, far[-1], keep), far, line[:, k]) for k in range(3)], 1)


def on_net(net, seen, told, behind=False, keep=6):
    """What the drawing shows of one lock -> a stroke on the net: its points, the hair sliders that follow from it, what
    to say about it."""
    line, (off, tip) = views.in_space(net, seen, told, behind)
    p = _even(line, max(keep, 4))
    q, lift, _ = net.locate(p)
    if not views.crosses(seen, list(told)):
        lift = np.clip(lift, 0, None)  # one view says nothing about the depth: never under the guide
    hair, said = {}, []
    if wide := views.width_of(net, seen, told, line):
        hair = {"width": round(wide[0], 4), "curve": wide[1]}
    if max(off, tip) > 0.06 * store.HEAD:
        said.append(
            f"几张图里这束头发的高度差到 {max(off, tip) / store.HEAD:.0%} 头高，看看是不是同一束、都从发根画到发梢"
        )
    return {"points": np.c_[q, lift], "hair": hair, "said": said}


def _room(context, group, told, head):
    """The guide of a group nobody has drawn on yet gets as long as the first stroke needs."""
    if group.get("strands") or "height" in group["guide"]:
        return
    seen, _ = views.load(context.scene.get(VIEWS, ""))
    told = views.told_lines(told, seen)
    low = min(seen[k].plane(p[:, :2])[:, 2].min() for k, p in told.items())
    group["guide"]["height"] = round(float(np.clip(1.05 * (head.top - low) / store.HEAD, 0.3, 5)), 3)


def _strokes(context, values, net, where):
    """Strokes as [{"points": (x, y, lift) on the net, ..}]: from numbers, from a drawing, or from the picked curves."""
    keep = values.get("keep", 6)
    if values.get("space") == "VIEW":
        seen, _ = views.load(context.scene.get(VIEWS, ""))
        told = views.told_lines(_json(values.get("points") or "{}", "点", dict), seen)
        out = on_net(net, seen, told, values.get("behind", False), keep)
        return [out | {"seen": {k: v.round(2).tolist() for k, v in told.items()}}]
    if values.get("points"):
        p = _json(values["points"], "点", list)
        try:
            p = np.array(p, float)
        except (TypeError, ValueError):
            p = np.zeros(0)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all():
            raise ValueError("点写成 [[数, 数, 数], ...]，从发根到发梢，至少两个")
        if values.get("space", "GUIDE") == "GUIDE":
            return [{"points": np.c_[guide.polar(p[:, 0], p[:, 1]), p[:, 2]]}]
        lines = [p]
    else:
        _leave_edit(context)
        lines = _lines([o for o in context.selected_objects if o.type in ("CURVE", "CURVES")])
        if not lines:
            raise ValueError("先选中画好的曲线，或给出点")
    out = []
    for line in lines:
        q, lift, _ = net.locate((_even(line, keep) - where.middle) * where.scale + store.MIDDLE)
        out.append({"points": np.c_[q, lift]})
    return out


def _draw(context, values):
    data = read(context.scene)
    if values.get("group"):
        g = style.group_of(data, values["group"])
    else:
        g = style.add_group(data, values["part"], "draw")
    head, where = _place(context)
    if values.get("space") == "VIEW":
        _room(context, g, _json(values.get("points") or "{}", "点", dict), head)
    many = _strokes(context, values, style.guide_of(g, head), where)
    hair = _json(values.get("values") or "{}", "参数", dict)
    made, said = [], []
    for p in many:
        name = values.get("name", "") if len(many) == 1 else ""
        s = style.add_strand(g, p["points"], name, **{**p.get("hair", {}), **hair})
        if "seen" in p:
            s["seen"] = p["seen"]
        made.append(s["name"])
        said += p.get("said", [])
    said += _make(context, data, [g["name"]])
    if max(float(np.abs(p["points"][:, 2]).max()) for p in many) > FAR:
        said.append("有的点离这一组的引导面很远，看看是不是画错了组")
    return _done(f"{g['name']}里画了 {'、'.join(made)}", said, group=g["name"], locks=made)


def _edit_strand(context, values):
    data = read(context.scene)
    (g, *more) = _groups(data, values["group"])
    if more or g["kind"] != "draw":
        raise ValueError("只能改一个手画的组；一整排的先用 groom.convert 转成手画")
    locks = _locks(g, values.get("lock", ""))
    if values["how"] == "SIMPLIFY":
        for one in locks or [""]:
            style.simplify(g, one, values.get("keep", 6))
        text = "已理顺"
    else:
        if len(locks) != 1:
            raise ValueError("重画要指明是哪一束")
        head, where = _place(context)
        new = _strokes(context, values, style.guide_of(g, head), where)
        if len(new) != 1:
            raise ValueError("重画一次只能给一条线")
        s = style.strand_of(g, locks[0])
        old = s["points"] if values["how"] == "EXTEND" else []
        if len(old) + len(new[0]["points"]) > 64:
            raise ValueError("一笔最多 64 个点，先用 SIMPLIFY 理顺")
        s["points"] = [*old, *new[0]["points"].round(5).tolist()]
        style.forget(s)
        if not old:
            s["hair"] |= new[0].get("hair", {})
            if "seen" in new[0]:
                s["seen"] = new[0]["seen"]
        text = "已接长" if old else "已重画"
        return _done(text, new[0].get("said", []) + _make(context, data, [g["name"]]))
    return _done(text, _make(context, data, [g["name"]]))


# ---------------------------------------------------------------- the guide in the view
def _draw_guide(context, group, kind, net, where):
    key = f"{kind}:{group['id']}"
    obj = _objects(context.scene, SHOWN).get(key)
    if obj is None:
        obj = _object(context, f"引导面.{group['name']}")
        obj[SHOWN] = key
        obj.display_type, obj.hide_render, obj.show_in_front = "WIRE", True, kind == "CAGE"
    round_, down = (guide.COLUMNS, guide.ROWS - 1) if kind == "CAGE" else (32, 16)
    a, r = np.meshgrid(np.arange(round_) * 360 / round_, np.arange(1, down + 1) / down, indexing="ij")
    q = np.concatenate([np.zeros((1, 2)), guide.polar(a, r).reshape(-1, 2)])
    at = 1 + np.arange(round_)[:, None] * down + np.arange(down)[None]
    nxt = np.roll(at, -1, 0)
    faces = [(0, int(b), int(c)) for b, c in zip(at[:, 0], nxt[:, 0], strict=True)]
    faces += np.stack([at[:, :-1], at[:, 1:], nxt[:, 1:], nxt[:, :-1]], -1).reshape(-1, 4).tolist()
    points = where.out(obj, net.put(q, np.zeros(len(q))))
    mesh = _fresh(obj, points, faces)
    store._put(mesh, "guide_was", "FLOAT_VECTOR", "POINT", "vector", np.asarray(points, np.float32))
    return obj


def _guide(context, values):
    data = read(context.scene)
    (g, *more) = _groups(data, values["group"])
    if more or g["kind"] == "base":
        raise ValueError("一次看一个组的引导面，底发没有")
    _leave_edit(context)
    have = _objects(context.scene, SHOWN)
    if values["how"] == "HIDE":
        for kind in ("CAGE", "SURFACE"):
            if obj := have.get(f"{kind}:{g['id']}"):
                _drop(obj)
        return Result(True, "引导面已收起", {})
    head, where = _place(context)
    net = style.guide_of(g, head)
    if values["how"] != "TAKE":
        obj = _draw_guide(context, g, values["how"], net, where)
        return Result(True, f"{obj.name} 已显示", {"object": obj.name})
    obj = have.get(f"CAGE:{g['id']}")
    if obj is None:
        raise ValueError("先用 CAGE 显示控制点，在编辑模式里拖动，再收回")
    now = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get("co", now)
    was = store._get(obj.data, "guide_was", "vector", 3)
    away = (
        (where.into(obj, now.reshape(-1, 3).astype(float)) - where.into(obj, was.astype(float)))
        @ net.turn
        / net.size
    )
    points = {k: np.array(v, float) for k, v in g["guide"].get("points", {}).items()}
    moved = np.nonzero(np.abs(away).max(1) > 1e-4)[0]
    todo = {}
    for v in moved.tolist():
        c, r = (0, 0) if v == 0 else ((v - 1) // (guide.ROWS - 1), (v - 1) % (guide.ROWS - 1) + 1)
        todo[c, r] = away[v]
    if values.get("mirror", False):  # a point dragged on both sides keeps what was done to it
        todo = {(-c % guide.COLUMNS, r): d * [-1, 1, 1] for (c, r), d in todo.items()} | todo
    for (c, r), d in todo.items():
        points[f"{c},{r}"] = points.get(f"{c},{r}", 0) + d
    g["guide"]["points"] = style.checked(
        "guide", "points", {k: v.round(5).tolist() for k, v in points.items()}
    )
    return _done(f"收回了 {len(moved)} 个拖过的点", _make(context, data, [g["name"]]))


# ---------------------------------------------------------------- presets
def _presets():
    return sorted(p.stem for p in PRESETS.glob("*.json"))


def _file(path):
    from ...blender.prefs import project_root
    from ...core.ops import project_path

    p = project_path(path, project_root())
    return p if p.suffix == ".json" else p.with_suffix(".json")


def _save_preset(context, values):
    data = read(context.scene)
    many = _groups(data, values.get("group") or ops.ALL)
    p = _file(values["path"])
    if p.exists() and not values.get("overwrite", False):
        raise ValueError(f"{p.name} 已经有了；要盖掉就把 overwrite 设为 true")
    p.parent.mkdir(parents=True, exist_ok=True)
    out = {"version": 1, "groups": [g for g in data["groups"] if g in many]}
    for g in out["groups"]:  # the drawing belongs to this scene, not to the hairstyle
        for s in g.get("strands", []):
            style.forget(s)
    text = json.dumps(out, ensure_ascii=False, indent=1)
    whole(p, lambda part: part.write_text(text, "utf-8"))
    return Result(True, f"存了 {len(many)} 组到 {p.name}", {"path": str(p)})


def _load_preset(context, values):
    if values.get("path"):
        p = _file(values["path"])
        if not p.is_file():
            raise ValueError(f"没有文件 {p.name}")
    else:
        p = PRESETS / f"{values.get('name', '')}.json"
        if values.get("name") not in _presets():
            raise ValueError(f"自带的发型只有 {'、'.join(_presets())}；自己存的用 path")
    other = style.load(p.read_text("utf-8"))
    parts = _names(values.get("parts", ""))
    if wrong := set(parts) - set(style.PARTS):
        raise ValueError(f"没有部位 {'、'.join(sorted(wrong))}，可用：{'、'.join(style.PARTS)}")
    data = read(context.scene)
    if values.get("replace", False):  # only the parts that come in make room
        coming = {g["part"] for g in other["groups"] if not parts or g["part"] in parts}
        data["groups"] = [g for g in data["groups"] if g["part"] not in coming]
    taken = style.merge(data, other, parts)
    if not taken:
        raise ValueError("这份发型里没有要的部位，或底发已经有了")
    return _done(f"加了 {'、'.join(taken)}", _make(context, data, taken), groups=taken)


# ---------------------------------------------------------------- handing it on
def _merge(context, values):
    live.leave_edit(context.scene)
    objects = live.hair(context.scene)
    if not objects:
        raise ValueError("场景里还没有头发")
    where = live.frame(context.scene, objects)
    meshes = {}
    for o in objects:
        x = store.read(o)
        meshes[o.name] = (where.into(o, x[0]), *x[1:])
    points, faces, lock, owner, report = reduce.reduce(
        meshes, values.get("faces", 0), values.get("loss", 0.02)
    )
    for old in _objects(context.scene, ONE).values():
        _drop(old)
    first = objects[0]
    one = bpy.data.objects.new("头发合并", bpy.data.meshes.new("头发合并"))
    (first.users_collection[0] if first.users_collection else context.scene.collection).objects.link(one)
    one[ONE] = 1
    mesh = one.data
    mesh.from_pydata(where.place(points).tolist(), [], faces)
    slots, at = {}, {}
    for o in objects:
        for m in o.data.materials:
            if m not in slots:
                slots[m] = len(slots)
                mesh.materials.append(m)
        now = np.zeros(len(o.data.polygons), np.int32)
        o.data.polygons.foreach_get("material_index", now)
        # a lock wears the material of its first face
        locks = store._get(o.data, "hair_lock", "value")
        for n, name in enumerate(meshes[o.name][5]["name"]):
            mine = np.nonzero(locks == n)[0]
            if len(o.data.materials) and len(mine):
                at[o.name, name] = slots[o.data.materials[min(int(now[mine[0]]), len(o.data.materials) - 1)]]
    wears = [at.get((k, report["names"][n]), 0) for k, n in zip(owner, lock, strict=True)]
    mesh.polygons.foreach_set("material_index", wears)
    mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
    store._put(mesh, "lock", "INT", "FACE", "value", np.array(lock, np.int32))
    if values.get("smooth", False):
        sharp = np.zeros(len(points), np.float32)
        sharp[report["tips"]] = 1
        store._put(mesh, "crease_vert", "FLOAT", "POINT", "value", sharp)
        smooth = one.modifiers.new("细分", "SUBSURF")
        smooth.levels, smooth.render_levels = 1, 2
    mesh.update()
    if values.get("hide", False):
        for o in objects:
            o.hide_render = True
            if o.name in context.view_layer.objects:  # in an excluded collection there is no eye to close
                o.hide_set(True)
    text = f"合成一个物体，{report['before']} 面减到 {report['after']} 面，最多差 {report['loss'] / store.HEAD:.1%} 头高"
    if values.get("faces", 0) and report["after"] > values["faces"]:
        text += "；再减就没有形状了，停在这里"
    return Result(True, text, {"object": one.name, **{k: report[k] for k in ("before", "after", "loss")}})


# ---------------------------------------------------------------- registered
_GROUP = Param("group", "str", "组名", required=True)
_GROUPS = Param("group", "str", "组名，几个用逗号隔开，“整头”是全部", required=True)
_LOCK = Param("lock", "str", "发束名，几个用逗号隔开；空着是整组")
_VALUES = "JSON，写成 {参数路径: 数}，null 回到默认"
_KEEP = Param("keep", "int", "一笔留几个控制点", default=6, min=2, max=64)
_POINTS = Param("points", "str", "从发根到发梢的点，JSON；空着就用选中的曲线")
_BEHIND = Param("behind", "bool", "只给一张图时，画在看穿过去的那一面", default=False)
_SPACE = Param(
    "space",
    "enum",
    "点怎么写：VIEW 照图画，{视图: [[x, y, 宽], ...]}，原图像素，宽可以不写，先用 groom.views 标定，给两张图就不用猜深浅；"
    "GUIDE 是 [角度, 往下几成 0..1, 离网高度]，0 度正前、90 度角色左边；WORLD 是场景坐标",
    default="GUIDE",
    choices=("GUIDE", "WORLD", "VIEW"),
)
_TABLE = "；".join(
    f"{name}.: " + "、".join(f"{k} {p['text']}" for k, p in table.items())
    for name, table in (
        ("guide", guide.PARAMS),
        ("hair", strand.PARAMS),
        ("fill", fill.PARAMS),
        ("base", style.BASE),
    )
)

for operation in (
    Operation(
        id="groom.add_group",
        label="加一组头发",
        description=f"在指定的头上新开一组头发，有自己的引导面。ROW 是用滑块铺一整排，DRAW 是空的、一笔一笔画。参数路径：{_TABLE}",
        params=(
            Param("part", "enum", "部位", default="前发", choices=tuple(style.PARTS)),
            Param("kind", "enum", "怎么做", default="ROW", choices=("ROW", "DRAW")),
            Param("name", "str", "名字；空着用部位名"),
            Param("values", "str", _VALUES),
        ),
        run=_add_group,
    ),
    Operation(
        id="groom.draw",
        label="画一束头发",
        description="在一组的引导面上画一笔，直接长成一束四边面。点可以是原图上的像素（VIEW）、引导面上的数字，或先选中画好的曲线",
        params=(
            Param("group", "str", "画在哪一组；空着就按部位新开一组"),
            Param(
                "part",
                "enum",
                "新开的组是哪个部位",
                default="翘毛",
                choices=tuple(p for p in style.PARTS if p != "底发"),
            ),
            _POINTS,
            _SPACE,
            _BEHIND,
            _KEEP,
            Param("name", "str", "这一束的名字"),
            Param("values", "str", '只给这一束的参数，JSON，如 {"width": 0.3, "twist": 0.5}'),
        ),
        run=_draw,
    ),
    Operation(
        id="groom.edit_strand",
        label="重画或理顺",
        description="手画的一束：REDRAW 换一条线，别的参数不变；EXTEND 从发梢接着画；SIMPLIFY 减少控制点，去掉抖动",
        params=(
            _GROUP,
            _LOCK,
            Param("how", "enum", "怎么改", default="REDRAW", choices=("REDRAW", "EXTEND", "SIMPLIFY")),
            _POINTS,
            _SPACE,
            _BEHIND,
            _KEEP,
        ),
        run=_edit_strand,
    ),
    Operation(
        id="groom.set_params",
        label="改头发参数",
        description="改一组、几组或其中几束的参数，改完马上重建。改整组写 hair.width 这样的全名，改单束写 width；"
        "也能改 name、part、show。先用 groom.params 看有哪些",
        params=(_GROUPS, _LOCK, Param("values", "str", _VALUES, required=True)),
        run=_set_params,
    ),
    Operation(
        id="groom.params",
        label="看头发参数",
        description="列出一组或一束的全部参数：现在的值、默认值、范围和意思",
        params=(_GROUP, _LOCK),
        run=_params,
        effect="readonly",
        undo=False,
    ),
    Operation(
        id="groom.list",
        label="看有哪些头发",
        description="接手先看这个：所有组和发束的名字、有人对哪束说了什么、上次做了什么、还有哪些问题没解决、谁压着谁",
        run=_list,
        effect="readonly",
        undo=False,
    ),
    Operation(
        id="groom.duplicate",
        label="复制头发",
        description="复制一组或手画的一束，默认翻到另一边",
        params=(_GROUP, _LOCK, Param("mirror", "bool", "左右翻过去", default=True)),
        run=_duplicate,
    ),
    Operation(
        id="groom.flip",
        label="左右翻",
        description="把整组或手画的几束翻到另一边",
        params=(_GROUPS, _LOCK),
        run=_flip,
    ),
    Operation(
        id="groom.delete",
        label="删除头发",
        description="删掉整组或手画的几束；一整排里的发束只是藏起来",
        params=(_GROUPS, _LOCK),
        run=_delete,
    ),
    Operation(
        id="groom.convert",
        label="转成手画",
        description="把一整排变成一束一束，以后能逐束重画；整排的滑块就没有了",
        params=(_GROUPS,),
        run=_convert,
    ),
    Operation(
        id="groom.guide",
        label="引导面",
        description="SURFACE 显示可以往上画线的面；CAGE 显示 41 个控制点，在编辑模式里拖；TAKE 把拖过的收回来重建头发；HIDE 收起",
        params=(
            _GROUP,
            Param("how", "enum", "做什么", default="SURFACE", choices=("SURFACE", "CAGE", "TAKE", "HIDE")),
            Param("mirror", "bool", "收回时把拖过的照到另一边", default=False),
        ),
        run=_guide,
    ),
    Operation(
        id="groom.save_preset",
        label="存发型",
        description="把整头或几组头发存成文件，换个头也能用",
        params=(
            Param("path", "path", "存到哪里", required=True),
            Param("group", "str", "组名，几个用逗号隔开；空着是整头"),
            Param("overwrite", "bool", "盖掉已有的文件", default=False),
        ),
        run=_save_preset,
        effect="writes_files",
        undo=False,
    ),
    Operation(
        id="groom.load_preset",
        label="用现成发型",
        description="把发型加到现在的头上，可以只要几个部位。自带："
        + "、".join(_presets())
        + "；自己存的用 path",
        params=(
            Param("name", "str", "自带发型的名字"),
            Param("path", "path", "自己存的文件"),
            Param("parts", "str", f"只要这些部位，逗号隔开；空着全要。{'、'.join(style.PARTS)}"),
            Param("replace", "bool", "换掉同部位的旧头发", default=False),
        ),
        run=_load_preset,
    ),
    Operation(
        id="groom.merge",
        label="合并减面",
        description="把整头头发抄成一个物体并减面，原来的不动。减的是整圈和整列，留下的还是顺着头发的四边面，发根和发尖不减。"
        "再做一次会换掉上一次的",
        params=(
            Param("faces", "int", "最多留多少面；0 是只减看不出来的", default=0, min=0),
            Param(
                "loss", "float", "不限面数时，形状最多差多少（头高约 2.5）", default=0.02, min=0.0, max=1.0
            ),
            Param("smooth", "bool", "带上细分，看着和原来一样圆；不带就是减完的面", default=False),
            Param("hide", "bool", "藏起原来的头发", default=False),
        ),
        run=_merge,
    ),
):
    REGISTRY.add(operation)
