# SPDX-License-Identifier: GPL-3.0-only
"""Keep every state of a figure, go back to any of them as a whole or part by part, and play it all."""

from __future__ import annotations

import hashlib
import json
import time

import bpy
import numpy as np

from ..core.ops import REGISTRY, Operation, Param, Result
from ..vision import photo
from . import moments, steps, tries, walk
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


def _pictures(home, number, state, have):
    """Small clay pictures from a camera that never moves, so that playing them shows only what changed."""
    out = {}
    shown = {p: [o for o in q if not o.hide_render] for p, q in have.items()}
    own = [o for p, q in shown.items() if steps.step_of(p) == state["step"] for o in q]
    everything = [o for q in shown.values() for o in q]
    for kind, objects in (("own", own or everything), ("whole", everything), ("head", everything)):
        if not objects:
            continue
        shapes, _, *rest = walk._gathered(objects)
        figure = [shapes / state["height"], np.full((len(shapes), 3), 0.8), *rest]
        near = kind == "head" or (kind == "own" and own and state["step"] in ("head", "hair"))
        level, high = FRAMES["head" if near else "whole"]
        seen = walk._seen(figure, (0.0, 0.0, level, PANE[0] / high, *PANE))
        file = f"{number:04d}_{kind}.png"
        grey = np.concatenate(seen["clay"], 1)[..., 0]
        (home / moments.FOLDER / file).write_bytes(photo.encode_png(grey))
        out[kind] = file
    return out


def keep(home, state, note, **more):
    """Adds the scene as it is to the history; None if nothing has changed since the newest moment."""
    have = walk._tagged()[0]
    if not have:
        raise ValueError("场景里没有零件，先用 asset.cover")
    rows, folder = moments.read(home), home / moments.FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    parts = {p: _version(objects) for p, objects in have.items()}
    if rows and rows[-1]["parts"] == parts:
        return None
    for part, version in parts.items():
        file = folder / f"{part}-{version}.blend"
        if not file.is_file():
            bpy.data.libraries.write(str(file), set(walk._with_needs(have[part])), compress=True)
    return moments.add(
        home,
        {
            "at": round(time.time()),
            "step": state["step"],
            "round": state.get("round", 0),
            "note": note,
            "parts": parts,
            "pictures": _pictures(home, len(rows) + 1, state, have),
            **more,
        },
    )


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


def _state(home):
    path = home / "walk.json"
    if not path.is_file():
        raise ValueError("先用 asset.cover 把整个人罩出来")
    return path, json.loads(path.read_text("utf-8"))


def _keep(ctx, v):
    home = _folder(v["name"])
    ctx.view_layer.update()
    row = keep(home, _state(home)[1], v["note"])
    if row is None:
        return Result(True, "和最新一步一样，没有新存", {"number": len(moments.read(home))})
    return Result(True, f"存成第 {row['number']} 步", {"number": row["number"]})


def _back(ctx, v):
    home = _folder(v["name"])
    path, state = _state(home)
    row = moments.find(moments.read(home), v["number"])
    parts = [p.strip() for p in v["parts"].split(",") if p.strip()]
    ctx.view_layer.update()
    have = walk._tagged()[0]
    if have:
        keep(home, state, "退回之前自动存的")
    now = {p: _version(q) for p, q in have.items()}
    after = moments.mixed(now, row["parts"], parts)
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
    ctx.view_layer.update()
    if not parts:
        state |= {"step": row["step"], "round": row["round"]}
    elif (first := min((steps.step_of(p) for p in parts), key=steps.NAMES.index)) and steps.NAMES.index(
        first
    ) < steps.NAMES.index(state["step"]):
        state |= {"step": first, "round": len(steps.ROUNDS) - 1}
    state.pop("drawn", None)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=1), "utf-8")
    what = "、".join(parts) if parts else "整个人"
    new = keep(home, state, f"{what}退回第 {row['number']} 步", **{"from": row["number"]})
    said = f"{what}回到第 {row['number']} 步，换了 {len(change)} 件" if change else "本来就是那样，没有动"
    number = new["number"] if new else len(moments.read(home))
    return Result(True, f"{said}。现在是第 {number} 步，之前的都还在", {"number": number, "changed": change})


def _play(ctx, v):
    home = _folder(v["name"])
    rows = moments.read(home)
    if not rows:
        raise ValueError("时间轴还是空的，用 asset.walk 看一次，或用 asset.keep 存一步")
    said = {
        t["try"]: {"good": t["good"], "words": t["words"]} for t in tries.read(home) if t["good"] is not None
    }
    file = home / "回放.html"
    file.write_text(moments.page(home, v["name"], PANE, said), "utf-8")
    return Result(
        True,
        f"{len(rows)} 步，用浏览器打开 {file}",
        {
            "page": str(file),
            "moments": [{k: r.get(k) for k in ("number", "step", "round", "note", "from")} for r in rows],
        },
    )


_NAME = Param("name", "str", "资产名", required=True)
for operation in (
    Operation(
        id="asset.keep",
        label="在时间轴上存一步",
        description="Keeps the figure as it is as a moment of its history, each part as its own version. asset.walk does it by itself "
        "whenever something has changed; use this before a risky change or at a state worth naming.",
        params=(_NAME, Param("note", "str", "这一步做了什么", required=True)),
        run=_keep,
        effect="writes_files",
    ),
    Operation(
        id="asset.back",
        label="回到时间轴上的一步",
        description="Takes the whole figure, or only the named parts, back to how they were at a moment. The state before is kept "
        "first and nothing is lost: it becomes a new moment. So the head of one moment can go with the hair of another.",
        params=(
            _NAME,
            Param("number", "int", "第几步", required=True, min=1),
            Param("parts", "str", "只退哪几件，用逗号隔开；空着整个退", default=""),
        ),
        run=_back,
        effect="destructive",
    ),
    Operation(
        id="asset.play",
        label="回放建模过程",
        description="Writes one page that plays the history like a cutting program: a track for every part, a slider, two moments "
        "side by side under a wipe, what a person said of each. It lists the moments too.",
        params=(_NAME,),
        run=_play,
        effect="writes_files",
    ),
):
    REGISTRY.add(operation)
