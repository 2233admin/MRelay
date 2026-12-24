# SPDX-License-Identifier: GPL-3.0-only
"""Build procedural assets and their variants from recipes, bundled or saved in the project."""

from __future__ import annotations

import json
import math
from pathlib import Path

import bpy
from mathutils import Vector

from ..blender import prefs
from ..builtin import logic as steps_logic
from ..builtin import ops as builtin
from ..core.ops import REGISTRY, Operation, Param, Result
from . import logic

LIBRARY = Path(__file__).parent / "library"


def _folder() -> Path:
    return prefs.project_root() / ".mrelay" / "recipes"


def _all() -> dict[str, dict]:
    """Project recipes replace bundled ones of the same name."""
    found = {}
    for folder in (LIBRARY, _folder()):
        for path in sorted(folder.glob("*.json")) if folder.is_dir() else ():
            recipe = logic.parse(path.read_text(encoding="utf-8"))
            found[recipe["name"]] = recipe
    return found


def _get(name: str) -> dict:
    recipes = _all()
    if name not in recipes:
        raise ValueError(f"没有配方 {name}，现有 {sorted(recipes)}")
    return recipes[name]


def _object(text: str, label: str) -> dict:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"{label} 不是有效 JSON：{error}") from None
    if not isinstance(value, dict):
        raise ValueError(f"{label} 是一个 JSON 对象")
    return value


def _run_steps(ctx, steps) -> None:
    batch = []

    def flush():
        for i in range(0, len(batch), steps_logic.MAX_STEPS):
            text = json.dumps(batch[i : i + steps_logic.MAX_STEPS])
            result = builtin.execute(ctx, steps_logic.parse_steps(text), quiet=True)
            if not result.ok:
                raise ValueError(result.message)
        batch.clear()

    for step in steps:
        if "call" not in step:
            batch.append(step)
            continue
        flush()
        op = REGISTRY.get(step["call"])
        if op.effect != "undoable" or not op.agent or op.id.startswith("recipe."):
            raise ValueError(f"配方里不能调用 {op.id}")
        # Structures stand for the JSON text an operation takes, so expressions work inside them.
        args = {
            k: json.dumps(x) if isinstance(x, list | dict) else x for k, x in step.get("args", {}).items()
        }
        result = op.run(ctx, op.validate(args))
        if not result.ok:
            raise ValueError(f"{op.id}：{result.message}")
    flush()


def _build(ctx, recipe, values, label, at):
    """Runs the steps with the scene's other names out of the way, then gathers what they made."""
    before, paints = set(bpy.data.objects), set(bpy.data.materials)
    parked = {item: item.name for item in (*before, *paints)}
    for i, item in enumerate(parked):
        item.name = f"~{i}"
    kept = set(bpy.data.collections)
    try:
        _run_steps(ctx, logic.expand(recipe, values))
        made = [o for o in bpy.data.objects if o not in before]
        collection = bpy.data.collections.new(label)
        ctx.scene.collection.children.link(collection)
        for obj in made:
            for old in list(obj.users_collection):
                old.objects.unlink(obj)
            collection.objects.link(obj)
            obj.name = f"{label}.{obj.name}"
        for material in [m for m in bpy.data.materials if m not in paints]:
            if material.users:
                material.name = f"{label}.{material.name}"
            else:
                bpy.data.materials.remove(material)
        for spare in [c for c in bpy.data.collections if c not in kept and c is not collection]:
            if not spare.objects:
                bpy.data.collections.remove(spare)
    except Exception:
        for obj in [o for o in bpy.data.objects if o not in before]:
            bpy.data.objects.remove(obj)
        raise
    finally:
        for item, name in parked.items():
            item.name = name
    ctx.view_layer.update()
    root = bpy.data.objects.new(label, None)
    collection.objects.link(root)
    for obj in made:
        if obj.parent is None:
            obj.parent = root
    root.location = at
    root["mrelay_recipe"] = json.dumps({"recipe": recipe["name"], "params": values}, ensure_ascii=False)
    ctx.view_layer.update()
    return made


def _size(ctx, objects) -> Vector:
    depsgraph = ctx.evaluated_depsgraph_get()
    corners = [
        o.matrix_world @ Vector(c)
        for o in (x.evaluated_get(depsgraph) for x in objects if x.type == "MESH")
        for c in o.bound_box
    ]
    if not corners:
        return Vector((0, 0, 0))
    return Vector(max(c[i] for c in corners) - min(c[i] for c in corners) for i in range(3))


def _list(ctx, v):
    rows = [
        {"name": r["name"], "kind": r["kind"], "about": r.get("about", ""), "params": r["params"]}
        for r in _all().values()
        if v["kind"] in ("any", r["kind"])
    ]
    return Result(True, f"{len(rows)} 个配方", {"recipes": rows})


def _save(ctx, v):
    recipe = logic.parse(v["recipe"])
    path = _folder() / f"{recipe['name']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(recipe, ensure_ascii=False, indent=1), encoding="utf-8")
    return Result(True, f"配方已保存：{recipe['name']}", {"params": sorted(recipe["params"])})


def _one(ctx, v):
    recipe = _get(v["name"])
    values = logic.check(recipe, _object(v["params"], "params"))
    label = v["label"] or recipe["name"]
    if label in bpy.data.objects:
        raise ValueError(f"已有同名物体 {label}，换个 label")
    made = _build(ctx, recipe, values, label, (v["x"], v["y"], v["z"]))
    size = [round(x, 4) for x in _size(ctx, made)]
    return Result(
        True, f"{label}：{len(made)} 件", {"objects": [o.name for o in made], "params": values, "size": size}
    )


def _variants(ctx, v):
    recipe = _get(v["name"])
    sets = logic.sample(recipe, v["count"], v["seed"], _object(v["params"], "params"))
    columns = math.ceil(math.sqrt(len(sets)))
    labels = [f"{recipe['name']}_{v['seed']}_{i + 1:02}" for i in range(len(sets))]
    taken = [label for label in labels if label in bpy.data.objects]
    if taken:
        raise ValueError(f"已有 {taken[0]}，换个 seed")
    built = []
    for label, values in zip(labels, sets, strict=True):
        built.append((label, values, _build(ctx, recipe, values, label, (0, 0, 0))))
    sizes = [_size(ctx, made) for _, _, made in built]
    gap = [max(s[i] for s in sizes) * 1.25 for i in range(2)]
    rows = []
    for i, ((label, values, made), size) in enumerate(zip(built, sizes, strict=True)):
        bpy.data.objects[label].location = (i % columns * gap[0], i // columns * gap[1], 0)
        faces = sum(len(o.data.polygons) for o in made if o.type == "MESH")
        rows.append({"label": label, "params": values, "size": [round(x, 3) for x in size], "faces": faces})
    ctx.view_layer.update()
    return Result(True, f"{recipe['name']}：{len(rows)} 个变体", {"variants": rows})


_NAME = Param("name", "str", "配方名", required=True)
_PARAMS = Param("params", "str", "固定的参数，JSON 对象；其余用默认值或随机", default="{}")
REGISTRY.add(
    Operation(
        id="recipe.list",
        label="资产配方",
        description="Procedural asset recipes (prop, character, scene) and their parameters.",
        params=(Param("kind", "enum", "类别", default="any", choices=("any", *logic.KINDS)),),
        run=_list,
        undo=False,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="recipe.save",
        label="保存资产配方",
        description="Save a model as a recipe, so it can be rebuilt with other parameters. JSON text: "
        '{"name","kind":"prop|character|scene","about","params":{"height":{"min":0.3,"max":0.7,"default":0.5},'
        '"color":{"choices":[[1,0,0],[0,0,1]],"default":[1,0,0]}},"let":{"top":"=height*0.9"},"steps":[...]}. '
        'steps are those of builtin.run, plus {"call":"character.hairstyle","args":{...}} for MRelay operations, '
        '{"repeat":"=n","as":"i","steps":[...]} and "when":"=n>2". Strings starting with "=" are expressions. '
        "Turn every finished model into a recipe.",
        params=(Param("recipe", "str", "配方 JSON", required=True),),
        run=_save,
        undo=False,
        effect="writes_files",
    )
)
REGISTRY.add(
    Operation(
        id="recipe.build",
        label="按配方生成",
        description="Build one asset from a recipe under one parent empty.",
        params=(
            _NAME,
            _PARAMS,
            Param("label", "str", "资产名，默认用配方名", default=""),
            *(Param(axis, "float", f"位置 {axis.upper()}", default=0.0) for axis in "xyz"),
        ),
        run=_one,
    )
)
REGISTRY.add(
    Operation(
        id="recipe.variants",
        label="批量变体",
        description="Build several different versions of a recipe in a grid. Every parameter range is covered evenly; "
        "the same seed gives the same set. Then look at the sheet and run the delivery check.",
        params=(
            _NAME,
            Param("count", "int", "数量", default=9, min=1, max=64),
            Param("seed", "int", "随机种子", default=1, min=0, max=999_999),
            _PARAMS,
        ),
        run=_variants,
    )
)
