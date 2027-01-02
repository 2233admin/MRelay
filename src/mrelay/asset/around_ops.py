# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""The head of a figure in the making, measured from all round."""

from __future__ import annotations

import json

import bpy
import numpy as np

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result
from ..vision import photo
from . import around, checks, eyes, fill, mend, push, steps, walk, wires_ops
from .eyes_ops import _folder


def _head(name):
    """(folder of the figure, its head objects, name of the face, marks)."""
    home = _folder(name)
    if not (home / "walk.json").is_file():
        raise ValueError("先用 asset.cover 开工，并用 asset.walk 的 made 报上头")
    state = json.loads((home / "walk.json").read_text("utf-8"))
    folder, told = walk._pack(state["pack"])
    have = walk._tagged()[0]
    heads = [o for p in have for o in have[p] if steps.step_of(p) == "head" and walk.COVER not in o]
    made = wires_ops.cages([o for o in heads if eyes.MADE not in o])
    at = made and wires_ops.marks(
        home, folder, told, state["height"], np.concatenate([p for p, _ in made.values()])
    )
    if not at:
        raise ValueError("还没有头，或者素材包里没有标出眼睛和嘴")
    parts = [o for p in have for o in have[p] if wires_ops.eye_part(o) and o not in heads]
    return home, heads + parts, wires_ops.skin(made, at)[0], at


def _around(ctx, v):
    home, _, face, at = _head(v["name"])
    kept = home / "around.json"
    last = json.loads(kept.read_text("utf-8")) if kept.is_file() else {}
    for key in ("views", "family"):  # said once is enough
        v[key] = v[key] or last.get(key, "")
    if not v["views"]:
        raise ValueError("第一次要给 views：先用 asset.views 清洗四视图，再填它放图的文件夹")
    where = prefs.project_file(v["views"])
    files = {n: where / f"{n}.png" for n in around.DRAWN if (where / f"{n}.png").is_file()}
    if "front" not in files or "side" not in files:
        raise ValueError(f"{v['views']} 里要有 front.png 和 side.png：先用 asset.views 清洗四视图")
    masks = {n: photo.load(f)[..., 3] > 0.5 for n, f in files.items()}
    shapes = walk._gathered([bpy.data.objects[face]])[0]
    family = None
    if v["family"]:
        with np.load(prefs.project_file(v["family"])) as data:
            family = data["relief"].astype(float)
        if len(family) < 10 or family.shape[1:] != (len(around.PLACES), around.GRID, around.GRID):
            raise ValueError("成品头的文件不对：要 10 颗以上，由 around.relief 量出来，键名 relief")
    measured, views = around.measures(shapes, at["chin"], at["eye"][2] - at["chin"], masks, family)
    found = [checks.found(*q) for q in measured]
    wrong, tell = checks.judged(found), checks.judged(found, level=checks.TELL)
    image = home / "around.png"
    image.write_bytes(photo.encode_png(around.picture(views).astype(np.float32), color=True))
    look = home / "around_look.png"
    page = around.look(shapes, at["chin"], at["eye"][2] - at["chin"], views)
    look.write_bytes(photo.encode_png(page.astype(np.float32), color=True))
    close = home / "around_cheek.png"
    close.write_bytes(
        photo.encode_png(
            around.cheek(shapes, at["chin"], at["eye"][2] - at["chin"], at["ear"][1]).astype(np.float32),
            color=True,
        )
    )
    told = {"checks": checks.row(found), "wrong": wrong, "tell": tell, "image": str(image)}
    told |= {"look": str(look), "cheek": str(close)}
    bent, high = fill.bent(*_cheek(bpy.data.objects[face], at, masks))
    told["turn"] = views["turn"]["turn"] if "turn" in views else None
    bad = len(wrong) + len(tell)
    said = f"绕头量了 {len(found)} 项，" + (f"{len(wrong)} 项不过：{'；'.join(wrong)}" if wrong else "都过了")
    said += "".join(f"。提醒：{q}" for q in tell)
    told["push"] = []
    if bad:
        gates = {c: q.gate for c, q in checks.BY_CODE.items()}
        foot = float(shapes[..., 2].min())
        ways, after = around.advice(shapes, at, masks, gates, family, foot)
        left = [checks.found(*q) for q in after if q[0] not in around.UNPUSHED]
        left += [checks.found(*q) for q in measured if q[0] in around.UNPUSHED]
        left = checks.judged(left) + checks.judged(left, level=checks.TELL)
        told["push"] = [{"name": v["name"], "stretch": a, "way": b, "amount": c} for a, b, c in ways]
        if ways:
            said += "。试过几档，这样改最稳，依次用 asset.push：" + "，再".join(
                f"{a} {b} {c:+.3f}" for a, b, c in ways
            )
            said += "；改完预计" + (
                f"还剩 {len(left)} 项：{'；'.join(q.split('：')[0] for q in left)}" if left else "全过"
            )
        else:
            said += "。整段推救不了，要照说的角度和位置去改那一块的点"
        said += f"。动手前先看灰模 {look.name} 和脸颊放大图 {close.name}，说出是哪一种：{KINDS}"
    if abs(bent) > CHEEK_BENT:
        told["bent"] = {"much": bent, "high": high}
        said += (
            f"。45 度的脸颊边在高 {high:.2f} 一带比图{'凹' if bent < 0 else '鼓'}了 {abs(bent):.3f}：缓的坑和包看灰模不显眼，"
            "照这个高度再看一遍脸颊放大图"
        )
    now = {k: value for k, (_, value) in around.named(measured).items()}
    if moved := [
        f"{k} {last['values'][k]:.3f}→{x:.3f}"
        for k, x in now.items()
        if k in last.get("values", {}) and abs(x - last["values"][k]) > 0.005
    ]:
        said += f"。和上次比：{'，'.join(moved)}"
    told["before"] = last.get("values", {})
    kept.write_text(
        json.dumps({"views": v["views"], "family": v["family"], "values": now}, ensure_ascii=False, indent=1),
        "utf-8",
    )
    return Result(
        True,
        said
        + ("" if v["family"] else "。没给成品头的文件，所以只查了轮廓和脸颊的凹坑，额头、下巴面上的鼓包没查"),
        told,
    )


# what the numbers cannot tell apart and a look can: a dent on both sides pulls at the outline as a moved face does
KINDS = "整段挪了位用 asset.push；只有一边坏用 asset.mend；两边都有凹坑或鼓包，照脸颊放大图上的格线量出范围，用 asset.fill"


def _measured(home, face, at):
    """What the face measures now against the cleaned views, by name; nothing where there are none yet."""
    masks = wires_ops.views_of(home)[1]
    if not masks:
        return {}
    shapes = walk._gathered([bpy.data.objects[face]])[0]
    return around.named(around.measures(shapes, at["chin"], at["eye"][2] - at["chin"], masks)[0])


def _compared(before, after):
    """(better, worse): what moved by more than a twentieth of its gate."""
    better, worse = [], []
    for key, (code, value) in after.items():
        was = before.get(key, (0, None))[1]
        if was is None or abs(value - was) < 0.05 * (gate := checks.BY_CODE[code].gate):
            continue
        wrong = "，超线了" if abs(value) > gate else ""
        (better if abs(value) < abs(was) else worse).append(f"{key} {was:.3f}→{value:.3f}{wrong}")
    return better, worse


def _told(before, after, told):
    if not after:
        return "。跑一遍 asset.around 看数，好了用 asset.keep 存一步；不好用 asset.back 退回去"
    told["better"], told["worse"] = _compared(before, after)
    return (
        f"。变好：{'，'.join(told['better']) or '没有'}。变差：{'，'.join(told['worse']) or '没有'}"
        "。值得就用 asset.keep 存一步，不值得用 asset.back 退回去"
    )


def _push(ctx, v):
    home, objects, face, at = _head(v["name"])
    if keyed := [o.name for o in objects if getattr(o.data, "shape_keys", None)]:
        raise ValueError(f"{'、'.join(keyed)} 上有形态键，推了表情会散：在做表情之前推")
    foot = float(walk._gathered([bpy.data.objects[face]])[0][..., 2].min())
    far, most, done = at["eye"][2] - at["chin"], 0.0, []
    before = _measured(home, face, at)
    for obj in objects:
        if obj.type != "MESH":
            continue
        turn = np.array(obj.matrix_world)
        own = np.empty(3 * len(obj.data.vertices), np.float32)
        obj.data.vertices.foreach_get("co", own)
        there = own.reshape(-1, 3) @ turn[:3, :3].T + turn[:3, 3]
        new = push.pushed(there, at, v["stretch"], v["way"], v["amount"], foot)
        gap = float(np.abs(new - there).max(initial=0)) / far
        if gap < 1e-5:
            continue
        back = (new - turn[:3, 3]) @ np.linalg.inv(turn[:3, :3]).T
        obj.data.vertices.foreach_set("co", back.astype(np.float32).ravel())
        obj.data.update()
        most = max(most, gap)
        done.append(obj.name)
    if not done:
        raise ValueError("这一段上没有点可推")
    ctx.view_layer.update()
    said = f"{v['stretch']}{v['way']}推了 {v['amount']:+.3f}（下巴到眼为 1），一起动的有 {'、'.join(done)}"
    told = {"objects": done, "most": most, "better": [], "worse": []}
    said += _told(before, _measured(home, face, at), told)
    return Result(True, said, told)


def _mend(ctx, v):
    home, _, face, at = _head(v["name"])
    obj, far = bpy.data.objects[face], at["eye"][2] - at["chin"]
    if obj.data.shape_keys:
        raise ValueError(f"{face} 上有形态键，改了表情会散：在做表情之前补")
    if any(m.type == "MIRROR" and m.show_viewport for m in obj.modifiers):
        raise ValueError(
            f"{face} 挂着镜像修改器，只有半边网格，不会只坏一边：有坑或包就是两边都有，用 asset.fill"
        )
    turn = np.array(obj.matrix_world)
    own = np.empty(3 * len(obj.data.vertices), np.float32)
    obj.data.vertices.foreach_get("co", own)
    points = own.reshape(-1, 3) @ turn[:3, :3].T + turn[:3, 3]
    faces = [tuple(p.vertices) for p in obj.data.polygons]
    like, where = mend.uneven(points, faces, far)
    before, masks = _measured(home, face, at), wires_ops.views_of(home)[1]
    bad = v["bad"]
    if bad == "看数":
        off = None
        if masks:
            place = around.placed(walk._gathered([obj])[0], at["chin"], far, masks)
            corners = np.array([(f[0], f[k], f[k + 1]) for f in faces for k in range(1, len(f) - 1)])

            def off(p):
                views = around.against(p[corners], at["chin"], far, masks, place)
                return float(np.mean([x for q in views.values() for x in q["off"].values()]))

        bad = mend.worse(points, faces, far, like, where, off)
        if bad is None:
            raise ValueError(
                "两边不一样，但量不出哪边是坏的：看 asset.around 的灰模 around_look.png，再把 bad 填成 左 或 右（人物自己的左右）"
            )
    new = mend.mended(points, faces, like, where, bad)
    gap = np.linalg.norm(new - points, axis=1) / far
    obj.data.vertices.foreach_set(
        "co", ((new - turn[:3, 3]) @ np.linalg.inv(turn[:3, :3]).T).astype(np.float32).ravel()
    )
    obj.data.update()
    ctx.view_layer.update()
    said = f"照好的那边补了{bad}边：动了 {int((gap > 1e-5).sum())} 个点，最多 {gap.max():.3f}（下巴到眼为 1）"
    told = {
        "bad": bad,
        "points": int((gap > 1e-5).sum()),
        "most": float(gap.max()),
        "better": [],
        "worse": [],
    }
    said += _told(before, _measured(home, face, at), told)
    return Result(True, said, told)


CHEEK_BENT = 0.015  # good cheeks against an unsteady drawing stay below this


def _cheek(obj, at, masks):
    """(polygons of the face in units, its chart, what the drawing says of the cheek's edge)."""
    chin, far = at["chin"], at["eye"][2] - at["chin"]
    world = walk._gathered([obj])[0]
    shapes = (world - np.array([0, at["ear"][1], chin])) / far
    left, right = fill.chart(shapes), fill.chart(shapes, -1)
    own = np.where(np.isfinite(left) & np.isfinite(right), (left + right) / 2, np.nan)
    if "turn" not in masks:
        return own, ()
    seen = around.against(world, chin, far, masks, around.placed(world, chin, far, masks))["turn"]
    real = around.edges(world, chin, far, seen["turn"])[0]
    drawn = seen["drawn"][0] + np.nanmean(real - seen["own"][0])
    # the ears stand at 0 in the chart and not in the world
    shift = at["ear"][1] / far * np.sin(np.radians(seen["turn"]))

    def read(edge):
        good = np.isfinite(edge)
        return np.interp(fill.HIGH, around.UP[good], shift - edge[good], left=np.nan, right=np.nan)

    return own, fill.line(own, read(real), read(drawn), seen["turn"])


def _fill(ctx, v):
    home, _, face, at = _head(v["name"])
    obj, far = bpy.data.objects[face], at["eye"][2] - at["chin"]
    if obj.data.shape_keys:
        raise ValueError(f"{face} 上有形态键，改了表情会散：在做表情之前补")
    box = v["turn_from"], v["turn_to"], v["high_from"], v["high_to"]
    if box[1] - box[0] < 5 or box[3] - box[2] < 0.05:
        raise ValueError("范围太小或者前后颠倒了：看 around_cheek.png 的格线，从开始凹的地方量到平回来的地方")
    own, seen = _cheek(obj, at, wires_ops.views_of(home)[1])
    much = fill.hurt(own, box, seen) * v["strength"]
    deep = float(much.flat[np.abs(much).argmax()])
    if abs(deep) < fill.LEAST:
        raise ValueError(
            f"这个范围里只量出 {abs(deep):.3f}（好脸颊也会量出 0.01～0.03），没动。再看一遍 around_cheek.png：范围指对了吗，真有坑或包吗"
        )
    turn = np.array(obj.matrix_world)
    old = np.empty(3 * len(obj.data.vertices), np.float32)
    obj.data.vertices.foreach_get("co", old)
    points = old.reshape(-1, 3) @ turn[:3, :3].T + turn[:3, 3]
    middle = np.array([0, at["ear"][1], at["chin"]])
    new = (points - middle) / far
    for side in (1, -1):
        new = fill.filled(new, own, much, side)
    new = new * far + middle
    before = _measured(home, face, at)
    gap = np.linalg.norm(new - points, axis=1) / far
    obj.data.vertices.foreach_set(
        "co", ((new - turn[:3, 3]) @ np.linalg.inv(turn[:3, :3]).T).astype(np.float32).ravel()
    )
    obj.data.update()
    ctx.view_layer.update()
    kind, moved = ("坑" if deep < 0 else "包"), int((gap > 1e-4).sum())
    said = f"两边脸颊的{kind}补平了：动了 {moved} 个点，最多 {gap.max():.3f}（下巴到眼为 1）"
    if not len(seen):
        said += "。没有 45 度的图，深浅只按标准脸估"
    told = {"kind": kind, "points": moved, "most": float(gap.max()), "better": [], "worse": []}
    said += _told(before, _measured(home, face, at), told)
    close = home / "around_cheek.png"
    shapes = walk._gathered([obj])[0]
    close.write_bytes(
        photo.encode_png(around.cheek(shapes, at["chin"], far, at["ear"][1]).astype(np.float32), color=True)
    )
    told["cheek"] = str(close)
    return Result(True, f"{said}。存之前看一眼 {close.name}", told)


REGISTRY.add(
    Operation(
        id="asset.around",
        label="绕头一圈检查",
        description="Measures the head from all round without anyone looking: its polygons against the cleaned front, 45 degree, "
        "side and back views, the neck's lines in each, left against right from eight directions level, from above and from "
        "below, and, given a file of finished heads, every dent and bulge of the face from nine places. Run it after each "
        "change to the head; the picture shows the outlines, blue as drawn, red as made. Where something is off it tries "
        "pushes of several sizes and says which asset.push calls mend it best.",
        params=(
            Param("name", "str", "人物名，和 asset.cover 里一样", required=True),
            Param("views", "str", "asset.views 放清洗好的图的文件夹；第二次起可以空着", default=""),
            Param(
                "family", "str", "成品头的起伏（npz，键 relief），没有就空着；第二次起也可以空着", default=""
            ),
        ),
        run=_around,
        effect="writes_files",
    )
)


REGISTRY.add(
    Operation(
        id="asset.push",
        label="推头的一段",
        description="Moves one stretch of the head by one number, easing out at its ends; eyes, teeth and brows go along. Lengths are in "
        "distances from eye to chin. Forward and wider are above 0. asset.around says which stretch, way and amount; afterwards run "
        "asset.around again, then asset.keep or asset.back. On the timeline the amount can be changed later with asset.change.",
        params=(
            Param("name", "str", "人物名，和 asset.cover 里一样", required=True),
            Param("stretch", "enum", "推哪一段", default="下半张脸", choices=tuple(push.STRETCHES)),
            Param("way", "enum", "前后：正数往前；宽窄：正数变宽", default="前后", choices=push.WAYS),
            Param("amount", "float", "推多少，下巴到眼为 1", required=True, min=-push.MOST, max=push.MOST),
        ),
        run=_push,
        effect="undoable",
    )
)


REGISTRY.add(
    Operation(
        id="asset.mend",
        label="照好的那边补",
        description="Mends a face that is hurt on one side only, a dent, a crease or a bulge, by making that side again from the "
        "other. Points are paired by the wires, so both sides have to be wired alike; only the spot that differs is moved. "
        "It refuses where both sides are the same. Look at around_look.png of asset.around first; where it cannot tell which "
        "side is the hurt one it asks, and `bad` says it. Afterwards asset.keep or asset.back.",
        params=(
            Param("name", "str", "人物名，和 asset.cover 里一样", required=True),
            Param(
                "bad",
                "enum",
                "哪边是坏的，人物自己的左右；看数：让它自己量",
                default="看数",
                choices=("看数", *mend.SIDES),
            ),
        ),
        run=_mend,
        effect="undoable",
    )
)


REGISTRY.add(
    Operation(
        id="asset.fill",
        label="补两边脸颊的坑或包",
        description="Takes a hollow, a crease or a swelling off both cheeks at once. Look at around_cheek.png of asset.around, "
        "read the box it covers off the painted lines, from where it starts to where the cheek is even again: degrees round "
        "the head and heights. In or out, and how deep, is worked out from the 45 degree drawing and from how good cheeks "
        "are formed; it refuses where nothing is found. It gives a cheek without the flaw, not the very one of before: if "
        "an earlier step was good, asset.back is better. For one side only use asset.mend. Afterwards asset.keep or "
        "asset.back.",
        params=(
            Param("name", "str", "人物名，和 asset.cover 里一样", required=True),
            Param(
                "turn_from", "float", "从绕头几度（0 正脸中间，90 耳朵那边）", required=True, min=0, max=90
            ),
            Param("turn_to", "float", "到绕头几度", required=True, min=0, max=90),
            Param("high_from", "float", "从多高（下巴 0，眼睛 1）", required=True, min=0, max=1),
            Param("high_to", "float", "到多高", required=True, min=0, max=1),
            Param("strength", "float", "补多少：1 是算出来的量", default=1.0, min=0.2, max=1.5),
        ),
        run=_fill,
        effect="undoable",
    )
)
