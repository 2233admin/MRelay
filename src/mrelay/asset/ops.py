# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""The asset pipeline: work in steps, pass the checks, publish a version, build the next step on it."""

from __future__ import annotations

import hashlib
import json
import re

import bpy
import numpy as np

from ..blender import prefs
from ..character import ops as character
from ..character import trace
from ..core.ops import REGISTRY, Operation, Param, Result, project_path
from . import logic, parts

QUADS = 0.99
SUNK = 0.02  # share of points that may lie in the skin before it is mentioned


def _folder(name):
    if not re.fullmatch(r"[A-Za-z0-9_\-一-鿿]{1,60}", name):
        raise ValueError("资产名只用文字、数字、下划线和短横线")
    return project_path(f"assets/{name}", prefs.project_root())


def _read(name):
    path = _folder(name) / "asset.json"
    if not path.is_file():
        raise ValueError(f"没有资产 {name}，先用 asset.start")
    return json.loads(path.read_text(encoding="utf-8"))


def _write(sheet):
    folder = _folder(sheet["name"])
    folder.mkdir(parents=True, exist_ok=True)
    fresh = folder / "asset.json.new"
    fresh.write_text(json.dumps(sheet, ensure_ascii=False, indent=1), encoding="utf-8")
    fresh.replace(folder / "asset.json")


def _report(sheet):
    rows, todo = logic.overview(sheet), logic.upcoming(sheet)
    message = f"{sheet['name']}：" + (f"现在做{todo['label']}（{todo['why']}）" if todo else "都做完了")
    return Result(True, message, {"next": todo, "steps": rows})


def _start(ctx, v):
    if (_folder(v["name"]) / "asset.json").is_file():
        raise ValueError(f"已有资产 {v['name']}，用 asset.status 看进度")
    sheet = logic.new(v["name"], v["kind"])
    _write(sheet)
    return _report(sheet)


def _status(ctx, v):
    return _report(_read(v["name"]))


def _objects(ctx, sheet, step, names):
    known = sheet["steps"].get(step.id, {}).get("objects", [])
    here = [o.name for o in ctx.view_layer.objects]
    wanted = names or logic.owned(step, here) or known
    absent = [n for n in wanted if n not in here]
    if not wanted or absent:
        raise ValueError(f"场景里没有{step.label}的物体：{absent or step.owns or '请用 names 列出'}")
    taken = {
        n: k for k, r in sheet["steps"].items() if k not in (step.id, "rig") for n in r.get("objects", [])
    }
    twice = {n: taken[n] for n in wanted if n in taken} if step.id != "rig" else {}
    if twice:
        raise ValueError(f"这些物体属于别的步骤：{twice}")
    return [ctx.view_layer.objects[n] for n in wanted]


def _part(ctx, v):
    sheet = _read(v["name"])
    step = logic.step(sheet["kind"], v["step"])
    if not logic.split(step):
        raise ValueError(f"{step.label}不分部件")
    if "parts" not in sheet:
        sheet["parts"] = {}
    ctx.view_layer.update()
    objects = _objects(ctx, sheet, step, json.loads(v["names"]))
    regions = parts.regions(step, objects)
    now = {ident: parts.prints(region) for ident, region in regions.items()}
    have = logic.progress(sheet, step, now)
    level = min(have.values())
    ident = v["part"] or next((k for k, n in have.items() if n == level), "")
    if ident not in regions:
        raise ValueError(f"没有 {ident} 这个部件，现有 {list(regions)}")
    part = logic.part(step, ident)
    todo = logic.PASSES[min(have[ident], len(logic.PASSES) - 1)]
    numbers, wrong = parts.measure(part, todo, regions[ident], objects)
    if v["seen"].strip():
        if wrong:
            return Result(False, f"{part['label']}的{logic.PASS_LABELS[todo]}还不能过", {"wrong": wrong})
        done = logic.mark(sheet, step, now, ident, v["seen"])
        have = logic.progress(sheet, step, now)
        level = min(have.values())
        message = f"{part['label']}：{logic.PASS_LABELS[done]}过了。"
        extra = {}
    else:
        sheet["parts"].setdefault(step.id, {}).setdefault(ident, {})["shown"] = now[ident]["exact"]
        needed = {n for need in step.needs for n in sheet["steps"].get(need, {}).get("objects", [])}
        around = [o for n in sorted(needed) if (o := ctx.view_layer.objects.get(n)) and o.type == "MESH"]
        around += [o for o in objects if o.type == "MESH" and o not in around]
        wire = todo == "flow"
        if wire:
            around = list(dict.fromkeys(o for o, _ in regions[ident]))
        extra = {
            "part": ident,
            "pass": todo,
            "look_for": part[todo],
            "numbers": numbers,
            "wrong": wrong,
            "picture": character._picture(parts.closeup(part, regions[ident], around, wire)),
        }
        message = f"{part['label']}·{logic.PASS_LABELS[todo]}：{part[todo]}。"
    _write(sheet)
    left = [k for k, n in have.items() if n == level]
    if level == len(logic.PASSES):
        message += "部件全部做完，可以发布"
    else:
        message += f"{logic.PASS_LABELS[logic.PASSES[level]]}这一遍还剩 {len(left)} 件"
    table = {k: {"label": logic.part(step, k)["label"], "passed": logic.PASSES[:n]} for k, n in have.items()}
    return Result(True, message, {**extra, "left": left if level < len(logic.PASSES) else [], "parts": table})


def _prints(objects):
    topology, shape = hashlib.sha256(), hashlib.sha256()
    for obj in sorted(objects, key=lambda o: o.name):
        shape.update(np.round(np.array(obj.matrix_world), 5).tobytes())
        if obj.type != "MESH":
            topology.update(f"{obj.name}:{obj.type}".encode())
            continue
        mesh = obj.data
        index = np.empty(len(mesh.loops), np.int32)
        mesh.loops.foreach_get("vertex_index", index)
        co = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", co)
        topology.update(f"{obj.name}:{len(mesh.vertices)}:{len(mesh.polygons)}".encode() + index.tobytes())
        shape.update(np.round(co, 5).tobytes())
    return topology.hexdigest()[:16], shape.hexdigest()[:16]


def _in_skin(obj, bodies, size):
    """Share of an object's points that lie clearly inside a body."""
    graph = bpy.context.evaluated_depsgraph_get()
    mesh = obj.evaluated_get(graph).to_mesh()
    every = max(1, len(mesh.vertices) // 1500)
    points = [obj.matrix_world @ mesh.vertices[i].co for i in range(0, len(mesh.vertices), every)]
    obj.evaluated_get(graph).to_mesh_clear()
    deep = 0
    for p in points:
        for body in bodies:
            local = body.matrix_world.inverted() @ p
            hit, at, normal, _ = body.evaluated_get(graph).closest_point_on_mesh(local)
            if hit and (local - at).dot(normal) < -0.004 * size:
                deep += 1
                break
    return deep / max(1, len(points))


def check(step, objects, bodies, final=True):
    """(what blocks publishing, what to look at)."""
    from fnmatch import fnmatchcase

    wrong, look = [], []
    size = max((max(b.dimensions) for b in bodies), default=1.0)
    for obj in objects:
        if any(abs(x - 1) > 1e-4 for x in obj.scale) or any(abs(x) > 1e-4 for x in obj.rotation_euler):
            wrong.append(f"{obj.name}：缩放或旋转没有应用")
        if obj.type != "MESH":
            continue
        keys = obj.data.shape_keys
        if keys and any(abs(k.value) > 1e-6 for k in keys.key_blocks[1:]):
            wrong.append(f"{obj.name}：形态键没有归零")
        have = {k.name for k in keys.key_blocks} if keys else set()
        if lost := [k for name, need in step.moves if name == obj.name for k in need if k not in have]:
            wrong.append(f"{obj.name}：缺形态键 {'、'.join(lost)}，做不了动画")
        ends = any(fnmatchcase(obj.name, p) for p in step.open_ends)
        report = character.inspect(obj, 1, not ends)
        for issue in report["issues"]:
            if issue["code"] == "triangle" and report["quads"] >= QUADS:
                look.append(f"{obj.name}：{issue['count']} 个三角面")
            else:
                wrong.append(f"{obj.name}：{issue['code']} {issue['count']} 处，{issue['fix']}")
        if not report["has_modifier"]:
            # The form is judged as a plain cage; subdivision comes with the last pass.
            (wrong if final else look).append(f"{obj.name}：没有细分修改器")
        if step.id == "rig" and not (obj.parent_bone or any(m.type == "ARMATURE" for m in obj.modifiers)):
            wrong.append(f"{obj.name}：没有绑到骨骼")
        if bodies and obj not in bodies and (share := _in_skin(obj, bodies, size)) > SUNK:
            look.append(f"{obj.name}：{share:.0%} 的点在皮肤里面，看图确认不是穿插")
    return wrong, look


def _clay(objects):
    """Front, side and back in clay, without a GPU."""
    meshes = [o for o in objects if o.type == "MESH" and not o.hide_render]
    corners = np.concatenate([character._triangles([o]) for o in meshes]).reshape(-1, 3)
    low, high = corners.min(0), corners.max(0)
    unit = float(max(high - low)) / 420
    panes = []
    for view, axis, sign in (("front", 0, 1), ("right", 1, 1), ("back", 0, -1)):
        middle = 10 - min(low[axis] * sign, high[axis] * sign) / unit
        sheet = {"unit": unit, "ground": high[2] / unit + 10, "views": {view: middle}}
        box = [0, 0, int((high - low)[axis] / unit) + 20, int((high - low)[2] / unit) + 20]
        ids, deep, normal = character._seen(meshes, view, sheet, box)
        panes.append(trace.model_lines(ids, deep / unit, normal)[1])
    return np.concatenate(panes, axis=1)


def _beside_last(picture, path, last):
    """Keep this version's picture next to its file; return one with the last version above it."""
    character._picture(picture, path)
    if not last.is_file():
        return character._picture(picture)
    image = bpy.data.images.load(str(last), check_existing=False)
    old = character._pixels(image)[..., :3]
    bpy.data.images.remove(image)
    wide = max(old.shape[1], picture.shape[1])
    rows = [np.pad(p, ((0, 0), (0, wide - p.shape[1]), (0, 0)), constant_values=1) for p in (old, picture)]
    return character._picture(np.concatenate([rows[0], np.full((4, wide, 3), 0.4), rows[1]]))


def _publish(ctx, v):
    sheet = _read(v["name"])
    step = logic.step(sheet["kind"], v["step"])
    state, why = logic.state(sheet, step)
    if state == "blocked":
        raise ValueError(f"{step.label}还不能发布：{why}")
    folder = _folder(sheet["name"]) / step.id
    version = sheet["steps"].get(step.id, {}).get("version", 0) + 1
    if not step.objects:
        source = project_path(v["file"], prefs.project_root()) if v["file"] else None
        if source is None or not source.is_file():
            raise ValueError(f"{step.label}要用 file 给出项目里的结果文件")
        data = source.read_bytes()
        folder.mkdir(parents=True, exist_ok=True)
        mark = hashlib.sha256(data).hexdigest()[:16]
        file = f"v{version:03d}{source.suffix}"
        logic.publish(sheet, step, {"file": file, "topology": "", "shape": mark, "objects": [], "look": []})
        (folder / file).write_bytes(data)
        _write(sheet)
        return _report(sheet)
    ctx.view_layer.update()
    objects = _objects(ctx, sheet, step, json.loads(v["names"]))
    bodies = []
    if step.clear_of:
        bodies = [o for n in sheet["steps"][step.clear_of]["objects"] if (o := ctx.view_layer.objects.get(n))]
    have = {}
    if "parts" in sheet and logic.split(step):
        now = {k: parts.prints(r) for k, r in parts.regions(step, objects).items()}
        have = logic.progress(sheet, step, now)
    wrong, look = check(step, objects, bodies, final=not have or min(have.values()) == len(logic.PASSES))
    if wrong:
        return Result(False, f"{step.label}没过检查，{len(wrong)} 处要改", {"wrong": wrong, "look": look})
    topology, shape = _prints(objects)
    names = [o.name for o in objects]
    record = {
        "file": f"v{version:03d}.blend",
        "topology": topology,
        "shape": shape,
        "objects": names,
        "look": look,
    }
    if have:
        record["passes"] = min(have.values())
        if not record["passes"]:
            left = [logic.part(step, k)["label"] for k, n in have.items() if not n]
            raise ValueError(f"大形还没有逐个部件看过，用 asset.part：{'、'.join(left)}")
    logic.publish(sheet, step, record)  # refuses before anything is written
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / record["file"]
    if target.exists():
        raise ValueError(f"{target.name} 已存在，清单和文件对不上")
    bpy.data.libraries.write(str(target), set(objects), fake_user=True, compress=True)
    _write(sheet)
    under = [n for need in step.needs for n in sheet["steps"][need]["objects"] if n not in names]
    around = [o for n in under if (o := ctx.view_layer.objects.get(n))]
    last = folder / f"v{version - 1:03d}.png"
    picture = _beside_last(_clay([*around, *objects]), folder / f"v{version:03d}.png", last)
    result = _report(sheet)
    message = f"{step.label} v{version} 已发布，{len(names)} 件。" + result.message
    return Result(
        True, message, {**result.outputs, "look": look, "picture": picture, "compares": version > 1}
    )


def _load(ctx, v):
    sheet = _read(v["name"])
    chosen = json.loads(v["steps"]) or [s.id for s in logic.steps(sheet["kind"]) if s.id != "rig"]
    if v["version"] and len(chosen) != 1:
        raise ValueError("载入旧版本时，steps 只写一步")
    collection = bpy.data.collections.get(sheet["name"]) or bpy.data.collections.new(sheet["name"])
    if collection.name not in ctx.scene.collection.children:
        ctx.scene.collection.children.link(collection)
    loaded = {}
    for ident in chosen:
        step, record = logic.step(sheet["kind"], ident), sheet["steps"].get(ident)
        if not record or not step.objects:
            continue
        version = v["version"] or record["version"]
        path = _folder(sheet["name"]) / ident / f"v{version:03d}.blend"
        if not path.is_file():
            raise ValueError(f"{step.label}没有 v{version}")
        for name in record["objects"]:
            if old := bpy.data.objects.get(name):
                bpy.data.objects.remove(old)
        with bpy.data.libraries.load(str(path)) as (inside, target):
            target.objects = [n for n in inside.objects if n in record["objects"] or v["version"]]
        for obj in target.objects:
            collection.objects.link(obj)
        loaded[ident] = version
    if not loaded:
        raise ValueError("还没有发布过的步骤")
    text = "，".join(f"{logic.step(sheet['kind'], k).label} v{n}" for k, n in loaded.items())
    return Result(True, f"载入 {text}", {"loaded": loaded})


def _note(ctx, v):
    sheet = _read(v["name"])
    logic.note(sheet, logic.step(sheet["kind"], v["step"]), v["text"])
    _write(sheet)
    return _report(sheet)


def _approve(ctx, v):
    sheet = _read(v["name"])
    logic.approve(sheet, logic.step(sheet["kind"], v["step"]), v["words"])
    _write(sheet)
    return _report(sheet)


_NAME = Param("name", "str", "资产名", required=True)
_STEP = Param("step", "str", "哪一步", required=True)
for operation in (
    Operation(
        id="asset.start",
        label="开始一个资产",
        description="Open the pipeline for a character: plan, base, face, hair, clothes, extras, rig, surface. Do this before "
        "modeling. It keeps the order, the versions, the checks and the user's notes in assets/<name>/asset.json.",
        params=(_NAME, Param("kind", "enum", "种类", default="character", choices=tuple(logic.KINDS))),
        run=_start,
        effect="writes_files",
    ),
    Operation(
        id="asset.status",
        label="资产进度",
        description="What to do now. `next` is the only step to work on; states: blocked, todo, notes (the user asked for a "
        "change), redo (a step below changed topology), recheck (a step below moved), review (show the picture and wait for the user's yes), done. Read it first in every session.",
        params=(_NAME,),
        run=_status,
        effect="readonly",
    ),
    Operation(
        id="asset.part",
        label="逐个部件看",
        description="Work through a step part by part, in four passes over the whole: form, build, flow, detail. Call it "
        "with name and step to get the next part: a close-up, what to look for, and numbers. Compare with the reference, "
        "repair, and look again. When it is right, call it with `part` and `seen`: what you checked and saw, not just ok. "
        "A pass opens only when every part has the pass before. Changing a part later reopens only that part.",
        params=(
            _NAME,
            _STEP,
            Param("part", "str", "哪个部件，空着就给下一个", default=""),
            Param("seen", "str", "看图后确认的内容；空着只出图", default=""),
            Param("names", "str", "物体名 JSON；素体、眼睛、头发会自己找", default="[]"),
        ),
        run=_part,
        effect="writes_files",
    ),
    Operation(
        id="asset.publish",
        label="发布一步",
        description="Check a step and save it as a version that never changes. If `wrong` is not empty nothing is saved: repair "
        "and publish again. Modelled steps are published twice for the user: after the form pass, and when all passes are done "
        "(see asset.part). Then look at the clay picture; from version 2 on the last version is above the new one. If the new "
        "one is not clearly better, go back. Send the picture to the user and go on with `next`.",
        params=(
            _NAME,
            _STEP,
            Param("names", "str", "物体名 JSON；素体、眼睛、头发会自己找", default="[]"),
            Param("file", "path", "没有物体的步骤（拆件、上色）给结果文件", default=""),
        ),
        run=_publish,
        effect="writes_files",
    ),
    Operation(
        id="asset.load",
        label="载入已发布版本",
        description="Bring the latest published steps into the scene, replacing objects of the same name. Start every step from "
        "this, not from leftovers in the scene. To go back, load one step with an older `version` and publish it again.",
        params=(
            _NAME,
            Param("steps", "str", "只载入这些步骤，JSON", default="[]"),
            Param("version", "int", "旧版本号，0 是最新", default=0, min=0, max=999),
        ),
        run=_load,
    ),
    Operation(
        id="asset.note",
        label="记下意见",
        description="Write down what the user wants changed on a published step, in their words. It reopens that step; the next "
        "version answers it.",
        params=(_NAME, _STEP, Param("text", "str", "意见", required=True)),
        run=_note,
        effect="writes_files",
    ),
    Operation(
        id="asset.approve",
        label="用户点头",
        description="Record that the user has seen the published picture and said yes, in their words. Until then nothing can be "
        "built on the step. Never approve for them: silence, or your own opinion, is not a yes.",
        params=(_NAME, _STEP, Param("words", "str", "用户的原话", required=True)),
        run=_approve,
        effect="writes_files",
    ),
):
    REGISTRY.add(operation)
