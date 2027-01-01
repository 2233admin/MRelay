# SPDX-License-Identifier: GPL-3.0-only
"""The head of a figure in the making, measured from all round."""

from __future__ import annotations

import json

import bpy
import numpy as np

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result
from ..vision import photo
from . import around, checks, eyes, push, steps, walk, wires_ops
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
    told = {"checks": checks.row(found), "wrong": wrong, "tell": tell, "image": str(image)}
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


def _push(ctx, v):
    home, objects, face, at = _head(v["name"])
    if keyed := [o.name for o in objects if getattr(o.data, "shape_keys", None)]:
        raise ValueError(f"{'、'.join(keyed)} 上有形态键，推了表情会散：在做表情之前推")
    foot = float(walk._gathered([bpy.data.objects[face]])[0][..., 2].min())
    far, most, done = at["eye"][2] - at["chin"], 0.0, []
    masks = wires_ops.views_of(home)[1]
    before = {}
    if masks:
        shapes = walk._gathered([bpy.data.objects[face]])[0]
        before = around.named(around.measures(shapes, at["chin"], far, masks)[0])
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
    if masks:
        shapes = walk._gathered([bpy.data.objects[face]])[0]
        for key, (code, value) in around.named(around.measures(shapes, at["chin"], far, masks)[0]).items():
            was = before.get(key, (0, None))[1]
            if was is None or abs(value - was) < 0.05 * (gate := checks.BY_CODE[code].gate):
                continue
            wrong = "，超线了" if abs(value) > gate else ""
            told["better" if abs(value) < abs(was) else "worse"].append(f"{key} {was:.3f}→{value:.3f}{wrong}")
        said += f"。变好：{'，'.join(told['better']) or '没有'}。变差：{'，'.join(told['worse']) or '没有'}"
        said += "。值得就用 asset.keep 存一步，不值得用 asset.back 退回去"
    else:
        said += "。跑一遍 asset.around 看数，好了用 asset.keep 存一步；不好用 asset.back 退回去"
    return Result(True, said, told)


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
