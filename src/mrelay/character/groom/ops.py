# SPDX-License-Identifier: GPL-3.0-only
"""The hair stack as registered operations, for the panel and for agents alike."""

from __future__ import annotations

import json
import re

from ...core.ops import REGISTRY, Operation, Param, Result
from . import adopt, live, operators, props, sprout, store

TOOLS = tuple(
    k for k, n in props.TOOL.items() if n in operators.OPS
)  # drawn lines have a command of their own
KEEP, ALL = (
    "KEEP",
    "整头",
)  # a button sends every parameter, so "leave it as it is" has to be a value of its own


def _state(context):
    return context.scene.mrelay_groom


def _step(state, index):
    index = state.index if index < 0 else index
    if not 0 <= index < len(state.steps):
        raise ValueError("操作栈里没有这一步")
    return index


def _again(context):
    """The shape after a change of the stack; without hair there is nothing to run yet."""
    if live.hair(context.scene):
        live.run(context.scene)


def _refill(context):
    state = _state(context)
    layers = {g.name: g.layer for g in state.groups}
    state.locks.clear()
    state.groups.clear()
    for o in live.hair(context.scene):
        head = json.loads(o[store.KEY])
        groups = head.get("groups") or [head["group"]] * len(head["name"])
        for name, group in zip(head["name"], groups, strict=True):
            row = state.locks.add()
            row.name, row.group = name, group
        for group in dict.fromkeys([head["group"], *groups]):
            if group in state.groups:
                continue
            row = state.groups.add()
            row.name = group
            row.layer = layers.get(row.name, live.solver.LAYER.get(row.name, 2))


def _named(obj, words):
    """English words count only whole, in head_geo, HeadGeo or Head.001: a Showerhead is no head."""
    name = obj.name
    split = {q.lower() for q in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", name)}
    return any(w in (split if w.isascii() else name) for w in words)


def _guess_skin(scene, state):
    """The head and the body by their names, when nobody has said which they are."""
    for key, words in (("head", ("head", "头")), ("body", ("body", "身体"))):
        if getattr(state, key) is None:
            fits = [
                o
                for o in scene.objects
                if o.type == "MESH"
                and not store.is_hair(o)
                and _named(o, words)
                and not any(w in o.name.lower() for w in ("hair", "头发", "头皮"))
            ]
            if fits:
                setattr(state, key, max(fits, key=lambda o: len(o.data.vertices)))


def _adopt(context, values):
    state = _state(context)
    for key in ("head", "body"):
        if name := values.get(key):
            obj = context.scene.objects.get(name)
            if obj is None or obj.type != "MESH":
                raise ValueError(f"场景里没有叫 {name} 的网格")
            setattr(state, key, obj)
    _guess_skin(context.scene, state)
    live.leave_edit(context.scene)
    skin = {state.head, state.body}
    picked = [o for o in context.selected_objects if o.type == "MESH" and o not in skin]
    fresh = [o for o in picked if not store.is_hair(o)]
    failed = []
    for o in fresh:
        where = live.frame(context.scene, [o])
        points, faces = store.world(o)
        points = (points - where.middle) * where.scale + store.MIDDLE
        tips, meta, bad = adopt.recognise(points, faces, o.name, store.MIDDLE)
        if bad:  # half a mesh would leave faces nobody looks after
            failed.append(f"{o.name} 有 {len(bad)} 块认不出：{bad[0][1]}")
            continue
        store.mark(o, (points, faces, None, {}, tips, meta))
    _refill(context)
    if failed:
        return Result(False, "；".join(failed), {"locks": len(state.locks)})
    if not state.locks:
        raise ValueError("先选中头发网格")
    groups = [g.name for g in state.groups]
    return Result(
        True,
        f"{len(state.locks)} 束，{len(groups)} 组" + (f"，头是 {state.head.name}" if state.head else ""),
        {"locks": len(state.locks), "groups": groups},
    )


def _numbers(text):
    if not text:
        return {}
    try:
        values = json.loads(text)
    except ValueError as error:
        raise ValueError(f"参数要写成 JSON：{error}") from None
    if not isinstance(values, dict):
        raise ValueError('参数要写成 {"名字": 数值}')
    return values


def _checked(state, tool, values):
    """{slider: value} for a step of that tool. Everything that is asked for is looked at here, before anything is set:
    a step changes as a whole or not at all."""
    name, numbers = props.TOOL[tool], _numbers(values.get("values", ""))
    known = props.SPECS[name]["params"]
    if unknown := set(numbers) - set(known):
        raise ValueError(f"{name}没有参数 {'、'.join(sorted(unknown))}，可用：{'、'.join(known)}")
    if why := operators.wrong({"tool": name, **numbers}, known):
        raise ValueError(why)
    lock, group = values.get("lock", ""), values.get("group", "")
    if lock and lock not in state.locks:
        parts = [
            row.name
            for row in state.locks
            if row.name.startswith(lock + ".") and row.name[len(lock) + 1 :].isdigit()
        ]
        if parts:
            raise ValueError(f"{lock} 已分叉，lock 写其中一束的全名：{'、'.join(parts)}")
        raise ValueError(f"没有叫 {lock} 的发束")
    if group and group not in (ALL, *(g.name for g in state.groups)):
        raise ValueError(f"没有叫 {group} 的组，可用：{'、'.join(g.name for g in state.groups)}")
    out = {}
    for key, value in numbers.items():
        prop = props.MRELAY_PG_groom_step.bl_rna.properties[props.slider(tool, key)]
        out[prop.identifier] = {"INT": int, "ENUM": lambda v: str(int(v))}.get(prop.type, float)(value)
        if prop.type == "ENUM" and out[prop.identifier] not in prop.enum_items:
            raise ValueError(f"{name}的{known[key]['text']}只能写 {'、'.join(prop.enum_items.keys())}")
    return out


def _fill(step, sliders, values):
    for key, value in sliders.items():
        setattr(step, key, value)
    lock, group = values.get("lock", ""), values.get("group", "")
    if lock:
        step.lock, step.group = lock, ""
    elif group:
        step.lock, step.group = "", "" if group == ALL else group
    if values.get("side", KEEP) != KEEP:
        step.side = values["side"]
    if values.get("start", -1) >= 0:
        step.start = values["start"]


def _add(context, values):
    state = _state(context)
    sliders = _checked(state, values["tool"], values)
    live.runnable(context.scene)
    before = state.index
    step = state.steps.add()
    with props.quiet():
        step.tool = values["tool"]
        _fill(step, sliders, values)
    # a new step goes behind the one that is picked
    to = min(before + 1, len(state.steps) - 1)
    state.steps.move(len(state.steps) - 1, to)
    state.index = to
    _again(context)
    return Result(True, state.note or f"已加上{props.TOOL[values['tool']]}", {"index": to})


def _set(context, values):
    state = _state(context)
    index = _step(state, values.get("index", -1))
    step = state.steps[index]
    sliders = _checked(state, step.tool, values)
    live.runnable(context.scene)
    with props.quiet():
        _fill(step, sliders, values)
        if values.get("switch", KEEP) != KEEP:
            step.enabled = values["switch"] == "ON"
    _again(context)
    return Result(True, state.note, {"index": index})


def _move(context, values):
    state = _state(context)
    index = _step(state, values.get("index", -1))
    to = index + (-1 if values["direction"] == "UP" else 1)
    if not 0 <= to < len(state.steps):
        return Result(True, "已经在头上了" if to < 0 else "已经在底下了", {"index": index})
    live.runnable(context.scene)
    state.steps.move(index, to)
    state.index = to
    _again(context)
    return Result(True, state.note, {"index": to})


def _remove(context, values):
    state = _state(context)
    index = _step(state, values.get("index", -1))
    live.runnable(context.scene)
    state.steps.remove(index)
    state.index = max(0, min(index, len(state.steps) - 1))
    _again(context)
    return Result(True, state.note, {"left": len(state.steps)})


def _pick(context, values):
    """The lock under the active face goes into the step."""
    state = _state(context)
    step = state.steps[_step(state, values.get("index", -1))]
    obj = context.active_object
    if not store.is_hair(obj):
        raise ValueError("先选中一个头发物体，在编辑模式里点一个面")
    live.leave_edit(context.scene)  # inside edit mode the attributes read as empty
    face = obj.data.polygons.active
    if not 0 <= face < len(obj.data.polygons):
        raise ValueError("先在编辑模式里点一个面")
    head = json.loads(obj[store.KEY])
    name = head["name"][obj.data.attributes["hair_lock"].data[face].value]
    live.runnable(context.scene)
    with props.quiet():
        step.lock, step.group = name, ""
    _again(context)
    return Result(True, f"只用在{name}", {"lock": name})


def _shape(context, values):
    live.run(context.scene)
    return Result(True, _state(context).note or "已按操作栈变形，还没解穿插", {})


def _solve(context, values):
    state = _state(context)
    report = live.run(context.scene, solve=True)
    found: dict = {}
    for p in state.problems:
        found[p.kind] = found.get(p.kind, 0) + 1
    text = "、".join(f"{k} {n}" for k, n in found.items())
    message = f"最多挪了 {report['most']:.3f}；" + (f"还剩 {text}" if text else "没有互穿、穿身体和拧面")
    if state.head is None and state.body is None:
        message += "；没有指定头和身体，只解了头发之间"
    if pieces := sprout.said({o.name: store.read(o) for o in live.hair(context.scene)}):
        message += "；" + pieces
    problems = [{"kind": p.kind, "lock": p.lock, "text": p.text, "at": list(p.at)} for p in state.problems]
    return Result(True, message, {"problems": problems, "moved": report["moved"], "most": report["most"]})


def _apply(context, values):
    state = _state(context)
    live.leave_edit(context.scene)
    objects = live.hair(context.scene)
    if not objects:
        raise ValueError("场景里还没有识别过的发束")
    for o in objects:
        points = store.read(o)[0]
        store.write(o, points, points)
    n = len(state.steps)
    state.steps.clear()
    state.index = 0
    return Result(True, f"{n} 步已定型，操作栈清空", {"steps": n})


def _show(context, values):
    """Put the cursor on a problem, pick its lock and turn the view to it."""
    state = _state(context)
    index = state.problem if values.get("index", -1) < 0 else values["index"]
    if not 0 <= index < len(state.problems):
        raise ValueError("没有这一条")
    row = state.problems[index]
    live.leave_edit(context.scene)
    for o in context.selected_objects:
        o.select_set(False)
    for o in live.hair(context.scene):
        names = json.loads(o[store.KEY])["name"]
        if row.lock in names:
            lock = [0] * len(o.data.polygons)
            o.data.attributes["hair_lock"].data.foreach_get("value", lock)
            mine = [w == names.index(row.lock) for w in lock]
            for part in (o.data.vertices, o.data.edges):
                part.foreach_set("select", [False] * len(part))
            o.data.polygons.foreach_set("select", mine)
            o.data.polygons.active = mine.index(True)
            o.select_set(True)
            context.view_layer.objects.active = o
    context.scene.cursor.location = row.at
    state.problem = index
    space = context.space_data
    if space is not None and space.type == "VIEW_3D" and space.region_3d is not None:
        size = max((max(o.dimensions) for o in live.hair(context.scene)), default=1.0)
        space.region_3d.view_location = row.at
        space.region_3d.view_distance = size * 0.35
    return Result(True, f"{row.kind}：{row.lock}，{row.text}", {"at": list(row.at)})


_INDEX = Param("index", "int", "第几步，从 0 数；-1 是选中的那一步", default=-1, min=-1)
_WHERE = (
    Param("group", "str", "只用在这一组；“整头”是全部，空着不改"),
    Param("lock", "str", "只用在这一束；空着不改"),
    Param("side", "enum", "左右", default=KEEP, choices=(KEEP, *props.SIDES)),
    Param("start", "float", "从哪里开始，0 是发根，-1 不改", default=-1.0, min=-1.0, max=0.9),
)
_SWITCH = Param("switch", "enum", "开关", default=KEEP, choices=(KEEP, "ON", "OFF"))
_TABLE = "; ".join(
    f"{s['id']} ({s['like']}): " + ", ".join(f"{k} {p['lo']}..{p['hi']}" for k, p in s["params"].items())
    for s in operators.OPS.values()
)

for operation in (
    Operation(
        id="groom.adopt",
        label="识别发束",
        description="把选中的头发网格认成一束一束。每个独立部件要是一圈圈的四边面，发尖是缩小的一整圈",
        params=(Param("head", "str", "头的网格名"), Param("body", "str", "身体的网格名")),
        run=_adopt,
    ),
    Operation(
        id="groom.add",
        label="加一步操作",
        description=f"在操作栈里加一步并马上变形，以后随时能调。values 是 JSON，各操作的参数：{_TABLE}",
        params=(
            Param("tool", "enum", "操作", choices=TOOLS, required=True),
            Param("values", "str", "参数，JSON"),
            *_WHERE,
        ),
        run=_add,
    ),
    Operation(
        id="groom.set",
        label="调一步操作",
        description="改操作栈里一步的参数、范围或开关，只改给出的那几项",
        params=(_INDEX, Param("values", "str", "参数，JSON"), *_WHERE, _SWITCH),
        run=_set,
    ),
    Operation(
        id="groom.move",
        label="调换顺序",
        description="把一步往上或往下挪；从上到下依次计算",
        params=(_INDEX, Param("direction", "enum", "方向", default="UP", choices=("UP", "DOWN"))),
        run=_move,
    ),
    Operation(
        id="groom.remove",
        label="移除一步",
        description="从操作栈里拿掉一步，头发回到没有它的样子",
        params=(_INDEX,),
        run=_remove,
    ),
    Operation(
        id="groom.pick",
        label="取所选面的发束",
        description="让这一步只用在活动面所在的那一束",
        params=(_INDEX,),
        run=_pick,
    ),
    Operation(
        id="groom.shape",
        label="只变形",
        description="按操作栈从头变形一次，不解穿插；手动抓过的地方会保留",
        run=_shape,
    ),
    Operation(
        id="groom.solve",
        label="解穿插并检查",
        description="整头一起把头发推出皮肤、分开发束、压平拧了的面，再列出还剩的问题",
        run=_solve,
    ),
    Operation(
        id="groom.apply",
        label="定型",
        description="把现在的形状当成新的起点，操作栈清空",
        run=_apply,
    ),
    Operation(
        id="groom.show",
        label="看问题位置",
        description="选中有问题的发束，把视图和游标移过去",
        params=(Param("index", "int", "第几条，从 0 数；-1 是列表里选中的", default=-1, min=-1),),
        run=_show,
    ),
):
    REGISTRY.add(operation)

from . import (  # noqa: E402  their operations stand on the ones above
    author,
    block,
    depth,
    edges,
    fall,
    hood,
    locks,
    look,
    marks,
    outline,
    outside,
    plan,
    relief,
    repair,
    sight,
    stages,
    under,
    versus,
    whole,
)
