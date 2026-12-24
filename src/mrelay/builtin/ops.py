# SPDX-License-Identifier: GPL-3.0-only
"""Find, inspect and run Blender's own operators, modifiers and node assets, and those of enabled add-ons."""

from __future__ import annotations

import json
import math
from difflib import get_close_matches
from pathlib import Path
from typing import Any

import addon_utils
import bmesh
import bpy
from mathutils import Vector

from ..blender import prefs
from ..character import logic as cages
from ..character.ops import add_mesh
from ..core.ops import REGISTRY, Operation, Param, Result, project_path
from . import logic

AXES = {
    "+X": (1, 0, 0),
    "-X": (-1, 0, 0),
    "+Y": (0, 1, 0),
    "-Y": (0, -1, 0),
    "+Z": (0, 0, 1),
    "-Z": (0, 0, -1),
}
_assets: dict[str, tuple[str, str]] = {}


def _operator(ident: str):
    module, _, name = ident.partition(".")
    if not name or not logic.allowed(ident) or name not in dir(getattr(bpy.ops, module, None)):
        known = [
            f"{module}.{n}" for n in dir(getattr(bpy.ops, module, None)) if logic.allowed(f"{module}.{n}")
        ]
        near = get_close_matches(ident, known, 3) or [k for k in known if k.split(".")[1] in ident][:3]
        raise ValueError(
            f"没有可用的操作：{ident}。" + (f"相近的有 {near}" if near else "先用 builtin.find 查找")
        )
    return getattr(getattr(bpy.ops, module), name)


def _source(ident: str) -> str:
    """The add-on an operator comes from, or Blender itself."""
    module, _, name = ident.partition(".")
    cls = bpy.types.Operator.bl_rna_get_subclass_py(f"{module.upper()}_OT_{name}")
    root = (cls.__module__ if cls else "").split(".")
    package = ".".join(root[:3]) if root[0] == "bl_ext" else root[0]
    return package if package in bpy.context.preferences.addons else "Blender"


def _node_assets() -> dict[str, tuple[str, str]]:
    """Geometry node groups in Blender's own library and the user's asset libraries: name -> (file, library)."""
    if _assets:
        return _assets
    bundled = Path(bpy.utils.resource_path("LOCAL")) / "datafiles" / "assets" / "nodes"
    roots = [("Blender", bundled)]
    roots += [(lib.name, Path(lib.path)) for lib in bpy.context.preferences.filepaths.asset_libraries]
    for library, root in roots:
        for path in sorted(root.rglob("*.blend"))[:200] if root.is_dir() else ():
            if library == "Blender" and not path.name.startswith(("geometry", "procedural")):
                continue
            with bpy.data.libraries.load(str(path), assets_only=True) as (source, _target):
                for name in source.node_groups:
                    _assets.setdefault(name, (str(path), library))
    return _assets


def _describe_prop(prop) -> dict[str, Any]:
    out: dict[str, Any] = {"type": prop.type.lower(), "about": prop.description or prop.name}
    if prop.type == "ENUM":
        items = [i.identifier for i in prop.enum_items]
        out["enum"] = items[:40]
        out["default"] = sorted(prop.default_flag) if prop.is_enum_flag else prop.default
    elif prop.type in ("INT", "FLOAT", "BOOLEAN"):
        value = list(prop.default_array) if prop.is_array else prop.default
        out["default"] = [round(v, 6) for v in value] if prop.is_array else value
        if prop.type != "BOOLEAN" and abs(prop.soft_min) < 1e6 and abs(prop.soft_max) < 1e6:
            out["range"] = [round(prop.soft_min, 6), round(prop.soft_max, 6)]
    if getattr(prop, "subtype", "") in ("ANGLE", "EULER"):
        out["unit"] = "radians"
    return out


def _properties(rna, skip=()) -> dict[str, Any]:
    return {
        p.identifier: _describe_prop(p)
        for p in rna.properties
        if p.identifier not in ("rna_type", *skip) and not p.is_hidden and not p.is_readonly
    }


def _find(ctx, v):
    terms = logic.words(v["query"])
    if not terms:
        raise ValueError("query 需要英文关键词或常见中文建模术语")
    found = []
    for module in dir(bpy.ops):
        if module in logic.BLOCKED_MODULES:
            continue
        for name in dir(getattr(bpy.ops, module)):
            ident = f"{module}.{name}"
            if not logic.allowed(ident):
                continue
            rna = getattr(getattr(bpy.ops, module), name).get_rna_type()
            value = logic.score(terms, ident, rna.name, rna.description)
            if value:
                # Modeling comes first when names tie; paint, grease pencil and editors rarely are what was meant.
                value *= 1.3 if module in ("mesh", "object", "uv", "curve", "geometry") else 1
                found.append(
                    (value, {"op": ident, "about": rna.description or rna.name, "from": _source(ident)})
                )
    for item in bpy.types.Modifier.bl_rna.properties["type"].enum_items:
        value = logic.score(terms, item.identifier.replace("_", " "), item.name, item.description)
        if value and not item.identifier.startswith("GREASE"):
            found.append((value * 1.5, {"modifier": item.identifier, "about": item.description or item.name}))
    for name, (_path, library) in _node_assets().items():
        value = logic.score(terms, name, "", "")
        if value:
            found.append((value * 1.4, {"asset": name, "about": "几何节点资产", "from": library}))
    found.sort(key=lambda pair: -pair[0])
    off = [
        {"addon": m.__name__, "about": info["name"]}
        for m in addon_utils.modules()
        if (info := addon_utils.module_bl_info(m))
        and m.__name__ not in bpy.context.preferences.addons
        and logic.score(terms, m.__name__.replace("_", " "), info["name"], info.get("description", ""))
    ]
    rows = [row for _value, row in found[: v["limit"]]]
    message = f"{len(rows)} 项" if rows else "没有匹配的现成能力，可以用 mesh 或 curve 步骤直接给几何数据"
    return Result(True, message, {"results": rows, "disabled_addons": off[:5]})


def _modifier_rna(kind: str):
    names = {i.identifier for i in bpy.types.Modifier.bl_rna.properties["type"].enum_items}
    if kind not in names:
        raise ValueError(f"没有这个修改器：{kind}")
    for cls in bpy.types.Modifier.__subclasses__():
        if cls.__name__.casefold() == kind.replace("_", "").casefold() + "modifier":
            return cls.bl_rna
    # A few class names differ from the identifier (SUBSURF, NODES...); ask a real one.
    mesh = bpy.data.meshes.new("mrelay_probe")
    obj = bpy.data.objects.new("mrelay_probe", mesh)
    try:
        modifier = obj.modifiers.new("probe", kind)
        if modifier is None:
            raise ValueError(f"{kind} 不能用于网格")
        return type(modifier).bl_rna
    finally:
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)


def _describe(ctx, v):
    name = v["name"]
    if name in _node_assets():
        group = _load_asset(name)
        return Result(True, name, {"asset": name, "inputs": _inputs(group)})
    if "." in name:
        rna = _operator(name).get_rna_type()
        edit = name.startswith(("mesh.", "uv.")) and not name.startswith("mesh.primitive")
        info = {
            "op": name,
            "about": rna.description,
            "from": _source(name),
            "mode": "EDIT" if edit else "OBJECT",
        }
        return Result(True, rna.name, {**info, "args": _properties(rna)})
    base = {p.identifier for p in bpy.types.Modifier.bl_rna.properties}
    rna = _modifier_rna(name.upper())
    return Result(True, rna.name, {"modifier": name.upper(), "set": _properties(rna, base)})


def _inputs(group) -> dict[str, Any]:
    out = {}
    for item in group.interface.items_tree:
        if item.item_type == "SOCKET" and item.in_out == "INPUT" and item.socket_type != "NodeSocketGeometry":
            value = getattr(item, "default_value", None)
            if hasattr(value, "__len__") and not isinstance(value, str):
                value = list(value)
            elif isinstance(value, bpy.types.ID):
                value = value.name
            out[item.name] = {"type": item.socket_type.removeprefix("NodeSocket").lower(), "default": value}
    return out


def _load_asset(name: str):
    path, _library = _node_assets().get(name) or (None, None)
    if path is None:
        raise ValueError(f"没有这个节点资产：{name}")
    for group in bpy.data.node_groups:
        if group.name == name and group.get("mrelay_asset") == path:
            return group
    with bpy.data.libraries.load(path, link=False, assets_only=True) as (_source, target):
        target.node_groups = [name]
    group = target.node_groups[0]
    group["mrelay_asset"] = path
    return group


def _objects(ctx, raw: Any, required=True) -> list:
    names = [raw] if isinstance(raw, str) else raw or []
    missing = [n for n in names if n not in ctx.view_layer.objects]
    if missing:
        raise ValueError(f"当前视图层没有这些对象：{missing}")
    if required and not names:
        raise ValueError("需要用 on 指定对象")
    return [ctx.view_layer.objects[n] for n in names]


def _measure(ctx) -> dict[str, dict[str, Any]]:
    graph = ctx.evaluated_depsgraph_get()
    out = {}
    for obj in ctx.view_layer.objects:
        info: dict[str, Any] = {
            "size": [round(x, 5) for x in obj.dimensions],
            "at": [round(x, 5) for x in obj.location],
        }
        if obj.type in ("MESH", "CURVE", "SURFACE", "FONT", "META"):
            evaluated = obj.evaluated_get(graph)
            mesh = evaluated.to_mesh()
            if mesh is not None:
                mesh.calc_loop_triangles()
                info |= {"triangles": len(mesh.loop_triangles), "vertices": len(mesh.vertices)}
                info["uv"] = bool(mesh.uv_layers)
                evaluated.to_mesh_clear()
        out[obj.name] = info
    return out


def _fingerprint(ctx) -> dict[str, int]:
    """Changes counts miss, such as moved vertices, UVs, smoothing or seams."""
    out = {}
    for obj in ctx.view_layer.objects:
        parts: list[Any] = [tuple(map(tuple, obj.matrix_world)), obj.parent, len(obj.modifiers)]
        if obj.type == "MESH":
            mesh = obj.data
            parts += [tuple(mesh.materials), len(mesh.polygons)]
            for attribute in mesh.attributes:
                if attribute.name.startswith(".select") or attribute.name.startswith(".hide"):
                    continue
                field = next(
                    (
                        f
                        for f in ("vector", "value", "color")
                        if attribute.data and hasattr(attribute.data[0], f)
                    ),
                    None,
                )
                if field:
                    size = 1 if field == "value" else len(getattr(attribute.data[0], field))
                    kind = attribute.data_type
                    if kind == "STRING":
                        continue
                    if kind in ("INT16_2D", "INT32_2D"):
                        size = 2
                    values = [0] * (len(attribute.data) * size)
                    attribute.data.foreach_get(field, values)
                    parts.append((attribute.name, hash(tuple(values))))
        out[obj.name] = hash(tuple(map(str, parts)))
    return out


def _select_elements(obj, spec: Any) -> int:
    """Mark the part of an edit-mode mesh the operator works on; returns how many elements that is."""
    mesh = bmesh.from_edit_mesh(obj.data)
    for sequence in (mesh.verts, mesh.edges, mesh.faces):
        sequence.ensure_lookup_table()
    for element in (*mesh.faces, *mesh.edges, *mesh.verts):
        element.select = False
    mode, chosen = "VERT", []
    if spec in (None, "all"):
        mode, chosen = "FACE", list(mesh.faces) or list(mesh.verts)
        if not mesh.faces:
            mode = "VERT"
    elif isinstance(spec, dict) and len(spec) == 1:
        ((key, value),) = spec.items()
        world = obj.matrix_world
        if key in ("verts", "edges", "faces"):
            sequence, mode = getattr(mesh, key), key[:-1].upper()
            if any(type(i) is not int or not 0 <= i < len(sequence) for i in value):
                raise ValueError(f"{obj.name} 没有这些编号，{key} 共 {len(sequence)} 个")
            chosen = [sequence[i] for i in value]
        elif key == "facing":
            axis, mode = Vector(AXES[value]), "FACE"
            turn = world.to_3x3().inverted_safe().transposed()
            chosen = [
                f for f in mesh.faces if (turn @ f.normal).normalized().dot(axis) > math.cos(math.radians(10))
            ]
        elif key == "sharp":
            mode = "EDGE"
            chosen = [
                e for e in mesh.edges if len(e.link_faces) == 2 and e.calc_face_angle() > math.radians(value)
            ]
        elif key == "boundary":
            mode, chosen = "EDGE", [e for e in mesh.edges if e.is_boundary]
        elif key == "box":
            low, high = logic.points(value, "box")
            chosen = [
                x
                for x in mesh.verts
                if all(a - 1e-6 <= c <= b + 1e-6 for a, c, b in zip(low, world @ x.co, high, strict=True))
            ]
        else:
            raise ValueError("select 支持 all、verts、edges、faces、facing、sharp、boundary、box")
    else:
        raise ValueError("select 必须是 all，或只含一个条件的对象")
    bpy.context.tool_settings.mesh_select_mode = [mode == "VERT", mode == "EDGE", mode == "FACE"]
    mesh.select_mode = {mode}
    for element in chosen:
        element.select = True
    mesh.select_flush_mode()
    bmesh.update_edit_mesh(obj.data)
    return len(chosen)


def _viewport(ctx) -> dict[str, Any]:
    for window in ctx.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                region = next(r for r in area.regions if r.type == "WINDOW")
                return {"window": window, "area": area, "region": region}
    return {}


def _confine(operator, args: dict[str, Any]) -> dict[str, Any]:
    args = dict(args)
    for prop in operator.get_rna_type().properties:
        if getattr(prop, "subtype", "") not in ("FILE_PATH", "DIR_PATH", "FILE_NAME"):
            continue
        if args.get(prop.identifier):
            args[prop.identifier] = str(project_path(args[prop.identifier], prefs.project_root()))
        elif prop.identifier == "filepath":
            raise ValueError("这个操作会读写文件，请用 filepath 指定项目目录内的路径")
    if "files" in args:
        raise ValueError("请用 filepath 一次处理一个文件")
    return args


def _run_op(ctx, step):
    operator = _operator(step["op"])
    args = _confine(operator, step.get("args", {}))
    known = {p.identifier for p in operator.get_rna_type().properties} - {"rna_type"}
    if unknown := set(args) - known:
        raise ValueError(f"{step['op']} 没有参数 {sorted(unknown)}，可用：{sorted(known)}")
    objects = _objects(ctx, step.get("on"), required=False)
    creates = step["op"].startswith(("mesh.primitive", "curve.primitive", "surface.primitive"))
    elements = step["op"].startswith(("mesh.", "uv.", "curve.", "armature.")) and not creates
    mode = step.get("mode") or ("EDIT" if elements and objects else "OBJECT")
    if elements and not objects:
        raise ValueError(f"{step['op']} 处理网格内部元素，需要用 on 指定对象")
    if ctx.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    if objects or not creates:
        for obj in list(ctx.selected_objects):
            obj.select_set(False)
    for obj in objects:
        obj.select_set(True)
    if objects:
        ctx.view_layer.objects.active = objects[-1]
    before = set(ctx.view_layer.objects)
    with ctx.temp_override(**_viewport(ctx)):
        try:
            if mode != "OBJECT":
                bpy.ops.object.mode_set(mode=mode)
                if mode == "EDIT":
                    picked = sum(_select_elements(o, step.get("select")) for o in objects if o.type == "MESH")
                    if not picked and any(o.type == "MESH" for o in objects):
                        raise ValueError("select 没有选中任何元素")
            if not operator.poll():
                raise ValueError(
                    f"{step['op']} 在当前对象和模式下不可用（mode={mode}，对象={[o.name for o in objects]}）"
                )
            outcome = operator("EXEC_DEFAULT", not bpy.app.background, **args)
        finally:
            if bpy.context.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
    if "FINISHED" not in outcome:
        raise ValueError(f"{step['op']} 没有执行：{', '.join(outcome)}")
    created = [o for o in ctx.view_layer.objects if o not in before]
    if step.get("name") and created:
        created[-1].name = step["name"]
    return {"from": _source(step["op"])}


def _assign(target, name: str, value: Any, ctx) -> None:
    prop = target.bl_rna.properties.get(name)
    if prop is None or prop.is_readonly:
        writable = sorted(p.identifier for p in target.bl_rna.properties if not p.is_readonly)
        raise ValueError(f"没有可写属性 {name}，可用：{writable}")
    if prop.type == "POINTER" and isinstance(value, str):
        kind = prop.fixed_type.identifier
        pools = {
            "Object": ctx.view_layer.objects,
            "Collection": bpy.data.collections,
            "Texture": bpy.data.textures,
        }
        value = pools[kind][value]
    elif prop.type == "ENUM" and prop.is_enum_flag:
        value = set(value)
    setattr(target, name, value)


def _apply(ctx, obj, modifier):
    for other in list(ctx.selected_objects):
        other.select_set(False)
    obj.select_set(True)
    ctx.view_layer.objects.active = obj
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    bpy.ops.object.modifier_apply(modifier=modifier.name)


def _run_modifier(ctx, step):
    for obj in _objects(ctx, step.get("on")):
        kind = step["modifier"].upper()
        _modifier_rna(kind)
        modifier = obj.modifiers.new(step.get("name", kind.title()), kind)
        if modifier is None:
            raise ValueError(f"{kind} 不能用于 {obj.name}")
        try:
            for name, value in step.get("set", {}).items():
                _assign(modifier, name, value, ctx)
        except Exception:
            obj.modifiers.remove(modifier)
            raise
        if step.get("apply"):
            _apply(ctx, obj, modifier)


def _run_asset(ctx, step):
    group = _load_asset(step["asset"])
    sockets = {
        i.name: i for i in group.interface.items_tree if i.item_type == "SOCKET" and i.in_out == "INPUT"
    }
    if unknown := set(step.get("set", {})) - set(sockets):
        raise ValueError(f"{group.name} 没有输入 {sorted(unknown)}，可用：{sorted(sockets)}")
    for obj in _objects(ctx, step.get("on")):
        modifier = obj.modifiers.new(step.get("name", group.name), "NODES")
        if modifier is None:
            raise ValueError(f"几何节点不能用于 {obj.name}")
        modifier.node_group = group
        try:
            for name, value in step.get("set", {}).items():
                kind = sockets[name].socket_type.removeprefix("NodeSocket")
                pools = {
                    "Object": bpy.data.objects,
                    "Collection": bpy.data.collections,
                    "Material": bpy.data.materials,
                }
                key = sockets[name].identifier
                _set_input(modifier, key, pools[kind][value] if kind in pools else value)
        except Exception:
            obj.modifiers.remove(modifier)
            raise
        obj.data.update_tag()
        if step.get("apply"):
            _apply(ctx, obj, modifier)


def _set_input(modifier, key, value):
    properties = getattr(modifier, "properties", None)
    inputs = getattr(properties, "inputs", None)
    if inputs is not None and hasattr(inputs, key):
        getattr(inputs, key).value = value
    else:
        modifier[key] = value


def _place(ctx, obj, step):
    name = step.get("collection")
    collection = ctx.scene.collection
    if name:
        collection = bpy.data.collections.get(name) or bpy.data.collections.new(name)
        if collection.name not in {c.name for c in ctx.scene.collection.children_recursive}:
            ctx.scene.collection.children.link(collection)
    collection.objects.link(obj)
    if "at" in step:
        obj.location = logic.points([step["at"]], "at")[0]


def _run_mesh(ctx, step):
    raw = step["mesh"]
    verts = logic.points(raw.get("verts"), "verts")
    edges = logic.indices(raw.get("edges", []), "edges", len(verts), range(2, 3))
    faces = logic.indices(raw.get("faces", []), "faces", len(verts), range(3, 1025))
    if not edges and not faces and len(verts) > 1:
        edges = [(i, i + 1) for i in range(len(verts) - 1)]
        if raw.get("closed"):
            edges.append((len(verts) - 1, 0))
    mesh = bpy.data.meshes.new(step.get("name", "Mesh"))
    mesh.from_pydata(verts, edges, faces)
    mesh.update()
    _place(ctx, bpy.data.objects.new(step.get("name", "Mesh"), mesh), step)


def _run_curve(ctx, step):
    raw = step["curve"]
    path = logic.points(raw.get("points"), "points")
    curve = bpy.data.curves.new(step.get("name", "Curve"), "CURVE")
    curve.dimensions = "3D"
    spline = curve.splines.new("BEZIER" if raw.get("smooth") else "POLY")
    if raw.get("smooth"):
        spline.bezier_points.add(len(path) - 1)
        for point, co in zip(spline.bezier_points, path, strict=True):
            point.co, point.handle_left_type, point.handle_right_type = co, "AUTO", "AUTO"
    else:
        spline.points.add(len(path) - 1)
        for point, co in zip(spline.points, path, strict=True):
            point.co = (*co, 1)
    spline.use_cyclic_u = bool(raw.get("closed"))
    curve.bevel_depth = float(raw.get("radius", 0))
    curve.bevel_resolution = int(raw.get("resolution", 4))
    curve.use_fill_caps = True
    _place(ctx, bpy.data.objects.new(step.get("name", "Curve"), curve), step)


def _run_tube(ctx, step):
    raw = dict(step["tube"])
    if unknown := set(raw) - {"points", "radii", "sides", "up", "open", "ring", "exact"}:
        raise ValueError(f"tube 不支持 {sorted(unknown)}")
    path = logic.points(raw.get("points"), "points")
    radii = [[r, r] if isinstance(r, (int, float)) else r for r in raw.get("radii", [])]
    radii = logic.points(radii, "radii", 2)
    up = logic.points([raw["up"]], "up")[0] if "up" in raw else None
    ring = bool(raw.get("ring"))
    verts, faces = cages.tube(
        path,
        radii,
        raw.get("sides", 8),
        up,
        caps=not raw.get("open"),
        closed_loop=ring,
        grow=not raw.get("exact"),
    )
    obj = add_mesh(ctx, step.get("name", "Tube"), verts, faces)
    ctx.scene.collection.objects.unlink(obj)
    _place(ctx, obj, step)


def _run_crease(ctx, step):
    value = step["crease"]
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("crease 取 0 到 1：1 为硬边，0.3 到 0.8 为半软边，0 为清除")
    for obj in _objects(ctx, step.get("on")):
        for other in list(ctx.selected_objects):
            other.select_set(False)
        obj.select_set(True)
        ctx.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            if not _select_elements(obj, step.get("select")):
                raise ValueError("select 没有选中任何元素")
            mesh = bmesh.from_edit_mesh(obj.data)
            layer = mesh.edges.layers.float.get("crease_edge") or mesh.edges.layers.float.new("crease_edge")
            for edge in mesh.edges:
                if edge.select:
                    edge[layer] = value
            bmesh.update_edit_mesh(obj.data)
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")


def _run_material(ctx, step):
    material = bpy.data.materials.get(step["material"]) or bpy.data.materials.new(step["material"])
    shader = next((n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if shader is None:
        raise ValueError(f"{material.name} 不是标准 Principled 材质，请用 nodes.edit")
    sockets = {s.name: s for s in shader.inputs if hasattr(s, "default_value")}
    for name, value in step.get("set", {}).items():
        if name not in sockets:
            raise ValueError(f"没有材质参数 {name}，可用：{sorted(sockets)}")
        if isinstance(value, list) and sockets[name].type == "RGBA" and len(value) == 3:
            value = [*value, 1]
        sockets[name].default_value = value
        if name == "Base Color":
            material.diffuse_color = value
    for obj in _objects(ctx, step.get("on"), required=False):
        if obj.data and hasattr(obj.data, "materials"):
            obj.data.materials.clear()
            obj.data.materials.append(material)


RUNNERS = {
    "op": _run_op, "modifier": _run_modifier, "asset": _run_asset,
    "mesh": _run_mesh, "curve": _run_curve, "tube": _run_tube, "crease": _run_crease, "material": _run_material,
}  # fmt: skip


def execute(ctx, steps, watch=lambda kind, step: None, quiet=False) -> Result:
    """`quiet` skips the report of what each step changed, which walks the whole scene twice per step."""
    if quiet:
        for index, (kind, step) in enumerate(steps):
            try:
                RUNNERS[kind](ctx, step)
            except Exception as error:
                return Result(False, f"第 {index} 步失败：{str(error).strip().removeprefix('Error: ')}")
            ctx.view_layer.update()
        return Result(True, f"{len(steps)} 步完成")
    start, done, used = _measure(ctx), [], {"现成能力": 0, "自写几何": 0}
    for index, (kind, step) in enumerate(steps):
        before = _fingerprint(ctx)
        names = set(before)
        try:
            extra = RUNNERS[kind](ctx, step) or {}
        except Exception as error:
            text = str(error).strip().removeprefix("Error: ")
            outputs = {"failed_step": index, "done": done, "objects": _changes(start, _measure(ctx))}
            return Result(False, f"第 {index} 步失败，前面的步骤已保留。{text}", outputs)
        ctx.view_layer.update()
        after = _fingerprint(ctx)
        row = {
            "step": index,
            kind: step[kind] if isinstance(step[kind], str) else step.get("name", ""),
            **extra,
        }
        if created := sorted(set(after) - names):
            row["created"] = created
        elif after == before and kind != "material" and "filepath" not in step.get("args", {}):
            row["warning"] = "场景没有变化，请检查参数或选择"
        done.append(row)
        used["自写几何" if kind in ("mesh", "curve", "tube") else "现成能力"] += kind != "material"
        watch(kind, step)
    changes = _changes(start, _measure(ctx))
    warnings = sum("warning" in r for r in done)
    message = f"{len(done)} 步完成" + (f"，其中 {warnings} 步没有效果" if warnings else "")
    return Result(True, message, {"done": done, "objects": changes, "used": used})


def _changes(before, after) -> dict[str, Any]:
    out = {name: info for name, info in after.items() if before.get(name) != info}
    out |= {name: "已删除" for name in before if name not in after}
    return out


def _run(ctx, v):
    return execute(ctx, logic.parse_steps(v["steps"]))


def _enable(ctx, v):
    if v["module"] not in {m.__name__ for m in addon_utils.modules()}:
        raise ValueError(f"没有安装这个插件：{v['module']}")
    if addon_utils.enable(v["module"], default_set=True) is None:
        raise ValueError(f"启用失败：{v['module']}")
    return Result(True, f"已启用 {v['module']}")


REGISTRY.add(
    Operation(
        id="builtin.find",
        label="查找现成能力",
        description="Search Blender's own operators, modifiers, geometry node assets and enabled add-ons. Look here "
        "before writing geometry by hand: a built-in is usually cleaner. English keywords work best.",
        params=(
            Param("query", "str", "关键词，如 bevel edges", required=True),
            Param("limit", "int", "最多返回几项", default=10, min=1, max=40),
        ),
        run=_find,
        undo=False,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="builtin.describe",
        label="查看参数",
        description="Parameters, defaults and ranges of one operator (mesh.bevel), modifier (SCREW) or node asset.",
        params=(Param("name", "str", "builtin.find 返回的名称", required=True),),
        run=_describe,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="builtin.run",
        label="执行现成能力",
        description="Run up to 60 steps in order; stops at the first failure and reports what changed. steps is JSON "
        'text, a list of: {"op":"mesh.bevel","on":["Body"],"select":{"sharp":30},"args":{"offset":0.002,'
        '"segments":3}} | {"modifier":"SCREW","on":["Profile"],"set":{"steps":64},"apply":true} | '
        '{"asset":"Smooth by Angle","on":["Body"],"set":{}} | '
        '{"material":"Steel","on":["Body"],"set":{"Base Color":[0.6,0.6,0.6],"Metallic":1,"Roughness":0.3}}. '
        'When nothing built-in fits, give geometry: {"mesh":{"verts":[[x,y,z]],"faces":[[0,1,2]]},"name":"Body",'
        '"at":[0,0,0]} (verts alone make a polyline, a profile for SCREW) | {"curve":{"points":[[x,y,z]],'
        '"radius":0.01,"smooth":true},"name":"Pipe"}. {"tube":{"points":[[x,y,z]],"radii":[[w,d]],"sides":8,"up":[0,1,0]},'
        '"name":"Lock"} is an all-quad closed tube for limbs, hair, sleeves and cloth; radii are the size after subdivision ("exact":true keeps the cage at that size, "open":true skips caps, "ring":true '
        'joins the ends) | {"crease":1,"on":["Boot"],"select":{"sharp":40}} keeps edges hard under subdivision, 0.3-0.8 '
        'semi-soft. op steps may set "name" for the object they create. select: '
        '"all", {"faces":[0]}, {"edges":[0]}, {"verts":[0]}, {"facing":"+Z"}, {"sharp":30}, {"boundary":true}, '
        '{"box":[[min],[max]]} in world space. Angles are radians except sharp. Then check with model.gate.',
        params=(Param("steps", "str", "步骤，JSON 数组文本", required=True),),
        run=_run,
    )
)
REGISTRY.add(
    Operation(
        id="builtin.enable_addon",
        label="启用插件",
        description="Enable an add-on that is already installed. Always waits for the user's approval.",
        params=(Param("module", "str", "插件模块名", required=True),),
        run=_enable,
        undo=False,
        effect="destructive",
    )
)
