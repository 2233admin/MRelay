# SPDX-License-Identifier: GPL-3.0-only
"""Look the hair over, put right what a program can put right, and say plainly what is left and how to go about it.

  groom.check   changes nothing.
  groom.repair  the net, then the seams, then the solver. After every stage the hair is looked over again, and a stage
                that left it worse than it was is taken back.
Every problem carries `do`: the call that goes at it. An agent that sees only the answer knows its next step.
"""

from __future__ import annotations

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from ...core.ops import REGISTRY, Operation, Param, Result
from . import author, check, edges, live, mend, ops, over, sew, solver, sprout, store, style, views, words
from .sheet import lock_of

# how bad one of a kind is, for telling whether a stage made things better
WEIGHT = {
    "发束互穿": 3,
    "穿身体": 3,
    "压反了": 3,
    "散着的发束": 3,
    "边长是零": 3,
    "破洞": 3,
    "裂缝": 3,
    "露头皮": 2,
}
BARE = 0.03  # so much of the scalp may show before it is worth a word


def _do(kind, lock, other, drawn):
    again = (
        f"groom.edit_strand REDRAW 重画 {lock}"
        if lock in drawn
        else f"groom.trace 照图给 {lock} 重画一条线，或 groom.add 在 {lock} 上加一步推开"
    )
    return {
        "发束互穿": f"groom.over 写清谁在上（{lock}>{other} 或反过来），再 groom.repair；还穿就 {again}",
        "压反了": f"两束差得太深，推不过来：{again}",
        "穿身体": f"{again}，离身体远一点",
        "四边面拧了": f"这里弯得太急：{again}，弯缓一点或段数加多",
        "四边面折了": f"这里太宽或弯得太急：{again}，收窄一点",
        "三个面共一条边": "在编辑模式里删掉多出来的那个面",
        "三角面": "手动加一条线，或把两个三角面并掉",
        "散着的发束": f"离得太远缝不上：把 {lock} 的根挪到旁边那束上，或重画时写 from",
        "粗细位置不对": f"照那张图重描 {lock} 的两条边，再 groom.edges；或 groom.add 收窄、挪开",
        "露头皮": 'groom.add_group 加一层 part="底发"，或把旁边的发束画宽',
    }.get(kind, "groom.repair")


def _loose(scene, meshes):
    """Locks that hang on nothing. The layers on the head are nets of their own and rightly so."""
    layers = {**solver.LAYER, **{g.name: g.layer for g in scene.mrelay_groom.groups}}
    seen = {
        k: x for k, x in meshes.items() if any(x[5]["lines"]) and layers.get(x[5]["group"], 2) > sew.INNER
    }
    out = []
    for names in sprout.loose(seen)[1:]:
        x, i = next(
            (x, n)
            for x in seen.values()
            for n, q in enumerate(x[5]["name"])
            if lock_of(q) == names[0] and n in x[5]["face"]
        )
        if len(names) > 1 and layers.get(x[5]["group"]) == style.PARTS["扎发"]:
            continue  # a tail is a net of its own, held where it is tied
        at = np.asarray(x[0])[list(x[1][x[5]["face"].index(i)])].mean(0)
        more = f"等 {len(names)} 束" if len(names) > 1 else ""
        text = f"{names[0]}{more}没和别的头发连上，绑骨骼和解算时会散开"
        out.append({"kind": "散着的发束", "lock": names[0], "text": text, "at": at.tolist()})
    return out


def _bare(head, meshes):
    """How much of the scalp one can see from outside."""
    points, faces = style.build_group(style.add_group(style.new(), "底发", "base"), head)[:2]
    points = np.asarray(points, float)
    trees = [BVHTree.FromPolygons(np.asarray(x[0]).tolist(), x[1]) for x in meshes.values() if len(x[1])]
    spots = np.array([points[list(f)].mean(0) for f in faces])
    way = solver.way_out(spots, np.array(solver.Settings.middle))
    spots, way = (
        spots[(way * (spots - points.mean(0))).sum(1) > 0],
        way[(way * (spots - points.mean(0))).sum(1) > 0],
    )
    free = [
        all(t.ray_cast((p - 0.1 * w).tolist(), w.tolist())[0] is None for t in trees)
        for p, w in zip(spots, way, strict=True)
    ]
    share = float(np.mean(free)) if len(free) else 0.0
    if share <= BARE:
        return []
    at = spots[np.nonzero(free)[0]]
    text = f"头皮有 {share:.0%} 没有头发盖住，最高的一处在高度 {at[:, 2].max():.2f}"
    return [{"kind": "露头皮", "lock": "", "text": text, "at": at[at[:, 2].argmax()].tolist()}]


def _together(found):
    """One line for every lock and kind, with how many there are of it."""
    out: dict = {}
    for r in found:
        first = out.setdefault((r["kind"], r["lock"], r.get("other")), r | {"many": 0, "faces": 0})
        first["many"] += 1
        first["faces"] += r.get("faces", 0)
    for r in out.values():
        if r["many"] > 1:
            r["text"] += f"，这一束共 {r['many']} 处"
    return list(out.values())


def survey(context, tried=False):
    """Everything that is wrong with the hair as it stands, the worst first; the list of the panel shows the same.
    `tried`: the program has done what it can, what is left needs somebody who looks."""
    scene = context.scene
    ops._guess_skin(scene, scene.mrelay_groom)
    objects = live.hair(scene)
    if not objects:
        raise ValueError("场景里还没有识别过的发束，先用 groom.adopt 或 groom.hood")
    live.leave_edit(scene)
    where = live.frame(scene, objects)
    bodies, layers, told = live.around(scene, where)
    meshes, found = {}, []
    for o in objects:
        x = store.read(o)
        meshes[o.name] = (where.into(o, x[0]), *x[1:])
        for row in mend.mend(o, _unit(o, where)):
            row["at"] = where.into(o, np.array([row["at"]]))[0].tolist()
            found.append(row)
    seen, _ = views.load(scene.get(live.VIEWS, ""))
    for o in objects:
        found += edges.problems(o, meshes[o.name], meshes[o.name][0], seen)
    broken = {r["kind"] for r in found}
    found += [r for r in check.inspect(meshes, bodies, None, layers, told) if r["kind"] not in broken]
    found += _loose(scene, meshes)
    if scene.mrelay_groom.head is not None:
        found += _bare(live.place(scene)[0], meshes)
    drawn = {s["name"] for g in author.read(scene)["groups"] if g["kind"] == "draw" for s in g["strands"]}
    found = _together(found)
    for row in found:
        own = (tried and not row.pop("mended", False)) or row["kind"] in ("露头皮", "三个面共一条边")
        row["do"] = _do(row["kind"], row["lock"], row.get("other"), drawn) if own else "groom.repair"
    found.sort(key=lambda r: (-WEIGHT.get(r["kind"], 1), -r["many"]))
    live.listed(scene, found, where)
    return found


def _unit(obj, where):
    """The length of one head unit in the object's own space."""
    return 1 / (where.scale * float(np.mean(np.abs(obj.matrix_world.to_scale()))))


UNIT = {"发束互穿": "对", "压反了": "对", "散着的发束": "块"} | dict.fromkeys(
    ("四边面折了", "四边面拧了", "穿身体", "面朝反了", "三角面", "重复的面"), "个面"
)


def cost(found):
    """What is wrong counts first; among the same faults, how many faces are in it, up to half as much again."""
    return sum(
        WEIGHT[r["kind"]] * (1 + min(r.get("faces", 0), 500) / 1000)
        if r["kind"] in WEIGHT
        else 0.2 * r["many"]
        for r in found
    )


def counted(found):
    many = {}
    for r in found:
        many[r["kind"]] = many.get(r["kind"], 0) + r["many"]
    return "、".join(f"{k} {n} {UNIT.get(k, '处')}" for k, n in many.items()) or "没有问题"


def _unseen(scene):
    """What could not be looked at, or "nothing wrong" would say too much."""
    state = scene.mrelay_groom
    if state.head is not None:
        return ""
    return "；没有指定头，没查露头皮" + ("" if state.body is not None else "和穿身体")


def _rows(found):
    """For the answer: short, and with the place only as far as one needs it."""
    return [
        {k: r[k] for k in ("kind", "lock", "text", "do")} | {"at": [round(float(v), 3) for v in r["at"]]}
        for r in found[:40]
    ]


def _said(found, many=5):
    """The first of every kind, then what to do about it."""
    out, seen = [], set()
    for r in found:
        if r["kind"] not in seen:
            seen.add(r["kind"])
            out.append(f"{r['kind']}：{r['lock']}{'，' if r['lock'] else ''}{r['text']} → {r['do']}")
    return "\n".join(out[:many])


class Kept:
    """The hair as it is now, to go back to."""

    def __init__(self, scene):
        self.scene, self.objects = scene, []
        for o in live.hair(scene):
            copy = o.copy()
            copy.data = o.data.copy()
            self.objects.append((o.session_uid, o.name, copy, list(o.users_collection), o.hide_get()))

    def back(self):
        """An object that is still there gets its mesh back and stays: others may hang on it or point at it."""
        there = {o.session_uid: o for o in live.hair(self.scene)}
        for o in [there.pop(uid) for uid in there.keys() - {q[0] for q in self.objects}]:
            author._drop(o)
        for uid, name, copy, places, hidden in self.objects:
            if (o := there.get(uid)) is not None:
                spoilt, o.data = o.data, copy.data
                o[store.KEY] = copy[store.KEY]
                bpy.data.objects.remove(copy)
                if not spoilt.users:
                    bpy.data.meshes.remove(spoilt)
            else:
                o = copy
                for c in places:
                    c.objects.link(o)
            o.name = name
            o.hide_set(hidden)
        self.objects = []

    def forget(self):
        for _, _, copy, *_ in self.objects:
            author._drop(copy)
        self.objects = []


def _nets(context):
    where, many = live.frame(context.scene, live.hair(context.scene)), {}
    for o in live.hair(context.scene):
        for row in mend.mend(o, _unit(o, where), write=True):
            if row["mended"]:
                many[row["kind"]] = many.get(row["kind"], 0) + 1
    return "修了" + "、".join(many) if many else ""


def _flat(context, room):
    """Folded faces laid flat. A lock that runs into another one by it goes back to where it was, that lock alone."""
    objects = live.hair(context.scene)
    where = live.frame(context.scene, objects)
    layers = live.around(context.scene, where)[1]
    old = {o.name: (where.into(o, (x := store.read(o))[0]), *x[1:]) for o in objects}
    new = {k: check.unfold(x, x[0], room) if check.folded(x, x[0]) else x[0] for k, x in old.items()}

    def touching(points):
        whole = solver.Whole({k: (points[k], *x[1:]) for k, x in old.items()}, layers)
        found = check.crossings(whole, whole.up(whole.start)[: whole.fine])
        return {frozenset((whole.names[i], whole.names[j])) for i, j, *_ in found}

    allowed = touching({k: x[0] for k, x in old.items()})
    for _ in range(4):
        if not (worse := {n for q in touching(new) - allowed for n in q}):
            break
        for k, x in old.items():
            names = x[5]["name"]
            back = [v for f, w in zip(x[1], x[5]["face"], strict=True) if names[w] in worse for v in f]
            new[k][back] = x[0][back]
    else:
        return []
    many = {k: len(check.folded(x, x[0])) - len(check.folded(x, new[k])) for k, x in old.items()}
    most = 0.0
    for o in objects:
        if many[o.name] > 0:
            most = max(most, float(np.linalg.norm(new[o.name] - old[o.name][0], axis=1).max()))
            store.put(o.data, where.out(o, new[o.name]))
            o.data.update()
    flat = sum(max(n, 0) for n in many.values())
    return [f"摊平 {flat} 个折了的面，最多挪 {most:.3f}"] if flat else []


def _sewn(context):
    """What was drawn here grows out of its neighbour by saying so; what came from outside is sewn as it is."""
    scene, said = context.scene, []
    data, loose = author.read(scene), []
    for g in data["groups"]:
        obj = author._objects(scene).get(g["id"])
        if g["kind"] != "draw" or not g["show"] or obj is None:
            continue
        alone = {n for q in sprout.loose({g["name"]: store.read(obj)})[1:] for n in q if len(q) == 1}
        for s in g["strands"]:
            if s["name"] in alone and "from" not in s:
                s["from"] = ""
                loose.append((g["name"], s["name"]))
    if loose:
        said += author._make(context, data, list(dict.fromkeys(g for g, _ in loose)))
        said.append(f"{'、'.join(n for _, n in loose[:6])}改成从旁边那束长出来")
    objects = sew.candidates(scene)
    if objects:
        where = live.frame(scene, objects)
        whole = sprout.loose({o.name: store.read(o) for o in objects})
        if len(whole) > 1:
            many = len(objects)
            obj = sew.join(context, objects)
            done, left = sew.sew(obj, _unit(obj, where), lambda p: where.into(obj, p))
            ops._refill(context)
            said.append(
                f"{len(whole)} 张网缝成 {len(whole) - len(done)} 张"
                + (f"，{many} 个物体并成 {obj.name}" if many > 1 else "")
            )
            said += [f"{n}缝不上：{why}" for n, why in left[:3]]
    return "；".join(said)


def _solved(context):
    report = live.run(context.scene, solve=True, keep=lambda o: author.MINE not in o)
    return f"整头解了一遍，最多挪 {report['most']:.3f}" if report["most"] > 0.0005 else ""


def _smooth(context):
    return "；".join(_flat(context, 0.06))


# the seams move nothing one sees, so they come before the solver, which then clears up round them as well; what is folded
# pushes it the wrong way and is laid flat first
STAGES = (
    ("net", "补网格", _nets),
    ("sew", "缝合", _sewn),
    ("solve", "摊平", _smooth),
    ("solve", "推开", _solved),
    ("solve", "摊平", _smooth),
)


def _repair(context, values):
    with store.still():
        return _repaired(context, values)


def _repaired(context, values):
    first = now = survey(context)
    said = []
    for key, label, stage in STAGES:
        if not values.get(key, True):
            continue
        kept = Kept(context.scene)
        text = context.scene.get(author.KEY)
        try:
            done = stage(context)
            then = survey(context, True)
        except Exception as error:
            done, then = f"{label}没做成（{error}）", None
        if then is None or cost(then) > cost(now):
            if then is not None:
                done = f"{label}以后更糟（{counted(then)}），退回了"
            kept.back()
            if text is not None:
                context.scene[author.KEY] = text
            ops._refill(context)
            now = survey(context, True)
        else:
            kept.forget()
            now = then
        if done:
            said.append(done)
    text = f"{counted(first)} → {counted(now)}" + _unseen(context.scene)
    if said:
        text += "\n" + "\n".join(said)
    if not values.get("sew", True):
        for r in now:
            if r["kind"] == "散着的发束":
                r["do"] = "groom.repair sew=true"
    if now:
        text += "\n剩下的要你动手：\n" + _said(now)
    return Result(True, text, {"before": len(first), "after": len(now), "problems": _rows(now)})


def _check(context, values):
    found = survey(context)
    text = counted(found) + _unseen(context.scene)
    if found:
        text += "\n" + _said(found)
    return Result(True, text, {"problems": _rows(found)})


def _over(context, values):
    scene = context.scene
    pairs = over.parse(values["pairs"]) if values.get("pairs") else []
    if values.get("remove", False):
        over.drop(scene, pairs)
    elif pairs and values.get("rows"):
        seen, _ = views.load(scene.get(live.VIEWS, ""))
        rows = author._json(values["rows"], "rows", list)
        if values["view"] not in seen or len(rows) != 2 or not all(map(views._number, rows)):
            raise ValueError("rows 写 [上面那行, 下面那行]，view 写是哪张标定过的图")
        low, high = sorted(seen[values["view"]].plane(np.array([[0.0, r] for r in rows]))[:, 2].tolist())
        over.add_span(scene, pairs, round(low, 4), round(high, 4))
    elif pairs:
        over.add(scene, pairs)
        if values.get("tuck", 0) > 0:
            _tuck(context, {b for _, b in pairs}, values["tuck"])
    now = over.everything(scene.mrelay_groom)
    said = [f"{a}>{b}" + ("（高度 {:.2f} 到 {:.2f}）".format(*span) if span else "") for a, b, *span in now]
    text = "、".join(said) or "还没说过谁压谁"
    return Result(
        True, text + ("；用 groom.repair 按这个分开" if pairs else ""), {"over": [list(q) for q in now]}
    )


def _tuck(context, locks, long):
    data, groups = author.read(context.scene), []
    for g in data["groups"]:
        for s in g.get("strands", ()):
            if s["name"] in locks:
                s["hair"]["tuck"] = style.checked("hair", "tuck", long)
                locks = locks - {s["name"]}
                groups.append(g["name"])
    if locks:
        raise ValueError(f"{'、'.join(sorted(locks))}不是手画的，不能接长；不写 tuck 也能只定谁在上")
    author._make(context, data, list(dict.fromkeys(groups)))


def _tell(context, values):
    state, text = context.scene.mrelay_groom, " ".join(values.get("text", "").split())
    if (done := values.get("done", -1)) >= 0:
        gone = words.done(state, done)
        return Result(True, f"勾掉了：{gone}", {"words": words.load(state)})
    if not text:
        raise ValueError("写一句要怎么改，比如“发尖再细点”")
    lock = values.get("lock", "") or words.picked(context)
    if lock and lock not in over.names(context.scene):
        raise ValueError(f"没有叫 {lock} 的发束")
    words.add(state, lock, text)
    return Result(True, f"{lock or '整头'}：{text}", {"words": words.load(state)})


for operation in (
    Operation(
        id="groom.check",
        label="检查头发",
        description="只查不改：互穿、穿身体、压反了、面拧了折了、裂缝、破洞、面朝反、发尖并成一点、散着没连上的发束、露头皮。"
        "每一条都写着下一步用哪条命令",
        run=_check,
    ),
    Operation(
        id="groom.repair",
        label="自动修头发",
        description="能自动修的一次修完：补网格、把散着的发束缝成一张网、整头推开互穿。每一步修完重查，更糟就退回；"
        "修不了的列出来，写明用哪条命令改",
        params=(
            Param("net", "bool", "修裂缝、破洞、反面、零长边和发尖", default=True),
            Param("sew", "bool", "把散着的发束缝到旁边的头发上，几个物体会并成一个", default=True),
            Param("solve", "bool", "推开互穿和穿身体的地方", default=True),
        ),
        run=_repair,
    ),
    Operation(
        id="groom.over",
        label="谁压着谁",
        description="照图说清哪束在上，解穿插时按这个来，不再猜。pairs 写“脸侧里>刘海左”；tuck 让下面那束的尖接着往里藏多长。"
        "什么都不写就列出现在定的",
        params=(
            Param("pairs", "str", "“上面的>下面的”，几对用逗号隔开"),
            Param(
                "tuck",
                "float",
                "下面那束从画到的地方再往里长多少，一个头高 2.47；0 不改",
                default=0.0,
                min=0.0,
                max=1.0,
            ),
            Param(
                "rows",
                "str",
                "只在这一段高度算数：[上面那行, 下面那行]。上半段压着、下半段钻到下面，就分两次说；空着是从头到尾",
                default="",
            ),
            Param("view", "str", "rows 是哪张图上的行", default="front"),
            Param("remove", "bool", "不要这几对了", default=False),
        ),
        run=_over,
    ),
    Operation(
        id="groom.tell",
        label="对这束说一句",
        description="点中一束头发，写一句要怎么改，存在文件里等 Agent 来做；改完写 done 勾掉",
        params=(
            Param("text", "str", "一句话，如“发尖再细点”"),
            Param("lock", "str", "哪一束；空着是正在点着的那束，没点就是整头"),
            Param("done", "int", "做完了第几句，从 0 数", default=-1, min=-1),
        ),
        run=_tell,
    ),
):
    REGISTRY.add(operation)
