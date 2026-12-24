# SPDX-License-Identifier: GPL-3.0-only
"""Character modeling: a subdivision-ready base body, reference sheets, and the OpenSubdiv readiness check."""

from __future__ import annotations

import json
import math
from pathlib import Path
from uuid import uuid4

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result, project_path
from . import hair, logic

ASSETS = Path(__file__).parent / "assets"
DOLL_HEIGHT = 6.84
VIEWS = ("front", "right", "back", "left")


def add_mesh(ctx, name, verts, faces, collection=None):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    work = bmesh.new()
    try:
        work.from_mesh(mesh)
        bmesh.ops.recalc_face_normals(work, faces=work.faces)
        work.to_mesh(mesh)
    finally:
        work.free()
    mesh.shade_smooth()
    obj = bpy.data.objects.new(name, mesh)
    (collection or ctx.scene.collection).objects.link(obj)
    return obj


def add_subdivision(obj, levels=2):
    modifier = obj.modifiers.new("Subdivision", "SUBSURF")
    modifier.levels = modifier.render_levels = levels
    modifier.use_creases = True
    modifier.use_limit_surface = True
    return modifier


def _base(ctx, v):
    """The doll from research/q-face: quad body with joint loops, half head mirrored, eyes and brows as separate cards."""
    if any(o.name.startswith("Doll.") for o in ctx.scene.objects):
        raise ValueError("场景里已有 Doll 素体")
    with bpy.data.libraries.load(str(ASSETS / "doll.blend")) as (source, target):
        target.objects = [n for n in source.objects if v["face"] or n in ("Doll.Body", "Doll.Head")]
    collection = bpy.data.collections.new("Doll")
    ctx.scene.collection.children.link(collection)
    size = Matrix.Scale(v["height"] / DOLL_HEIGHT, 4)
    for obj in target.objects:
        collection.objects.link(obj)
        obj.hide_render = obj.hide_viewport = False
        obj.data.transform(size)
        obj.data.update()
        for modifier in obj.modifiers:
            if modifier.type == "MIRROR":
                modifier.merge_threshold *= v["height"] / DOLL_HEIGHT
    names = sorted(o.name for o in target.objects)
    return Result(True, f"娃娃素体：{len(names)} 件", {"objects": names, "height": v["height"]})


def _put(ctx, collection, name, obj_data):
    old = bpy.data.objects.get(name)
    if old is not None:
        if old.name not in collection.objects:
            raise ValueError(f"已有同名物体 {name}，不在 {collection.name} 里，换个名字")
        bpy.data.objects.remove(old)
    obj = bpy.data.objects.new(name, obj_data)
    collection.objects.link(obj)
    return obj


def _hair(ctx, v):
    try:
        spec = json.loads(v["piece"])
        center = [float(x) for x in json.loads(v["center"])]
        sheets = spec.get("sheets", [spec])
        if len(center) != 3 or not 1 <= len(sheets) <= 4 or sum(len(s["clumps"]) for s in sheets) > 40:
            raise ValueError
    except (ValueError, TypeError, KeyError):
        raise ValueError(
            'piece 是 {"lines", "clumps"} 或 {"sheets": [...]}，最多 40 束；center 是 [x,y,z]'
        ) from None
    allowed = {"rows", "ridge", "carve", "sink", "thickness"}
    shape = {k: x for k, x in spec.items() if k not in ("sheets", "lines", "clumps")}
    if set(shape) - allowed:
        raise ValueError(f"不认识的字段：{sorted(set(shape) - allowed)}；可用 {sorted(allowed)}")
    built = [hair.piece(s["lines"], s["clumps"], center=center, **shape) for s in sheets]
    collection = bpy.data.collections.get(v["collection"]) or bpy.data.collections.new(v["collection"])
    if collection.name not in ctx.scene.collection.children:
        ctx.scene.collection.children.link(collection)
    curve = bpy.data.curves.new(f"{v['name']}.Lines", "CURVE")
    curve.dimensions = "3D"
    for *_, edges in built:
        for path in (side for pair in edges for side in pair):
            line = curve.splines.new("POLY")
            line.points.add(len(path) - 1)
            for point, at in zip(line.points, path, strict=True):
                point.co = (*at, 1)
    lines = _put(ctx, collection, curve.name, curve)
    lines.hide_render = True
    outputs = {"lines": lines.name, "pieces": [m for _, _, _, m, _ in built]}
    if v["stage"] == "lines":
        return Result(True, f"{v['name']}：边线 {len(curve.splines)} 条", outputs)
    verts, faces, creases = [], [], {}
    for sheet_verts, sheet_faces, sheet_creases, *_ in built:
        base = len(verts)
        verts += [tuple(p) for p in sheet_verts]
        faces += [tuple(i + base for i in f) for f in sheet_faces]
        creases |= {(a + base, b + base): c for (a, b), c in sheet_creases.items()}
    mesh = bpy.data.meshes.new(v["name"])
    mesh.from_pydata(verts, [], faces)
    work = bmesh.new()
    try:
        work.from_mesh(mesh)
        layer = work.edges.layers.float.new("crease_edge")
        work.edges.ensure_lookup_table()
        for edge in work.edges:
            edge[layer] = creases.get(tuple(sorted(x.index for x in edge.verts)), 0.0)
        if len(built) > 1:
            _join_roots(work)
        bmesh.ops.recalc_face_normals(work, faces=work.faces)
        work.to_mesh(mesh)
    finally:
        work.free()
    mesh.shade_smooth()
    obj = _put(ctx, collection, v["name"], mesh)
    add_subdivision(obj)
    outputs |= {"object": obj.name, "faces": len(mesh.polygons), "line_error": _line_error(ctx, obj, built)}
    return Result(True, f"{obj.name}：一件，{len(mesh.polygons)} 面", outputs)


def _join_roots(work):
    """Weld sheets whose roots lie on the same line: drop the two walls that face each other there."""
    seen = {}
    for face in work.faces:
        seen.setdefault(tuple(round(x, 4) for x in face.calc_center_median()), []).append(face)
    walls = [f for group in seen.values() if len(group) == 2 for f in group]
    if not walls:
        raise ValueError("两片的发根没有落在同一条线上，焊不成一件")
    verts = list({x for f in walls for x in f.verts})
    bmesh.ops.delete(work, geom=walls, context="FACES")
    bmesh.ops.remove_doubles(work, verts=[x for x in verts if x.is_valid], dist=1e-4)


def _line_error(ctx, obj, built):
    """How far the subdivided surface ends up from the drawn lines, as a share of the piece's height."""
    ctx.view_layer.update()
    evaluated = obj.evaluated_get(ctx.evaluated_depsgraph_get())
    points = np.vstack([side for *_, edges in built for pair in edges for side in pair])
    gaps = [(evaluated.closest_point_on_mesh(p)[1] - Vector(p)).length for p in points]
    tall = float(np.ptp(points[:, 2]))
    return {"mean": round(float(np.mean(gaps)) / tall, 4), "max": round(float(np.max(gaps)) / tall, 4)}


def _cage(obj):
    """The mesh subdivision receives: every modifier before the first SUBSURF, evaluated."""
    hidden = []
    seen = False
    for modifier in obj.modifiers:
        seen = seen or modifier.type in ("SUBSURF", "MULTIRES")
        if seen and modifier.show_viewport:
            modifier.show_viewport = False
            hidden.append(modifier)
    try:
        graph = bpy.context.evaluated_depsgraph_get()
        return bpy.data.meshes.new_from_object(obj.evaluated_get(graph), depsgraph=graph)
    finally:
        for modifier in hidden:
            modifier.show_viewport = True


def _smooth(cage, levels):
    obj = bpy.data.objects.new("mrelay_limit", cage)
    bpy.context.scene.collection.objects.link(obj)
    try:
        add_subdivision(obj, levels)
        graph = bpy.context.evaluated_depsgraph_get()
        return bpy.data.meshes.new_from_object(obj.evaluated_get(graph), depsgraph=graph)
    finally:
        bpy.data.objects.remove(obj)


def inspect(obj, levels=2, closed=True):
    issues = []
    cage = _cage(obj)
    limit = None
    work = bmesh.new()
    try:
        work.from_mesh(cage)
        work.normal_update()

        def report(code, elements, fix):
            if elements:
                issues.append(
                    {
                        "code": code,
                        "count": len(elements),
                        "samples": [e.index for e in elements[:8]],
                        "fix": fix,
                    }
                )

        faces = list(work.faces)
        poles = {n: sum(len(x.link_edges) == n for x in work.verts) for n in (3, 5)}
        report(
            "ngon",
            [f for f in faces if len(f.verts) > 4],
            "改成四边面：端盖用 mesh.fill_grid，平面用 mesh.poke 后重连",
        )
        report(
            "triangle",
            [f for f in faces if len(f.verts) == 3],
            "mesh.tris_convert_to_quads，剩余的手动改布线",
        )
        report(
            "nonmanifold", [e for e in work.edges if len(e.link_faces) > 2], "一条边只能连两个面，删掉内部面"
        )
        report("loose", [x for x in work.verts if not x.link_faces], "mesh.delete_loose")
        if closed:
            report(
                "boundary",
                [e for e in work.edges if len(e.link_faces) == 1],
                "封口，或确认是开放布片后设 closed=false",
            )
        report(
            "pole",
            [x for x in work.verts if len(x.link_edges) > 6],
            "超过 6 条边的点细分后会起皱，移到平坦处或拆开",
        )
        layer = work.edges.layers.float.get("crease_edge")
        creases = [e[layer] for e in work.edges] if layer else [0.0] * len(work.edges)
        report(
            "sharp_without_crease",
            [e for e, c in zip(work.edges, creases, strict=True) if not e.smooth and c == 0],
            "只标了锐边，细分后仍会变圆。用 crease 步骤设折痕，或加保护边",
        )
        volume = abs(work.calc_volume()) if closed else 0.0
        limit = _smooth(cage, levels)
        count = len(limit.polygons)
        areas = np.empty(count, np.float32)
        limit.polygons.foreach_get("area", areas)
        size = max(max(obj.dimensions), 1e-9)
        pinched = np.flatnonzero(areas < (size * 1e-6) ** 2)
        if len(pinched):
            fix = "细分后有面积为零的面，检查重合点和过密的折痕"
            issues.append(
                {"code": "pinch", "count": len(pinched), "samples": pinched[:8].tolist(), "fix": fix}
            )
        smooth = bmesh.new()
        try:
            smooth.from_mesh(limit)
            kept = abs(smooth.calc_volume()) / volume if volume > 1e-12 else 1.0
        finally:
            smooth.free()
        return {
            "object": obj.name, "passed": not issues, "faces": len(faces), "subdivided_faces": count,
            "quads": round(sum(len(f.verts) == 4 for f in faces) / max(1, len(faces)), 4),
            "poles": {"3": poles[3], "5": poles[5]},
            "creased_edges": {"hard": sum(c >= 0.999 for c in creases), "semi": sum(0 < c < 0.999 for c in creases)},
            "volume_kept": round(kept, 3),
            "has_modifier": any(m.type in ("SUBSURF", "MULTIRES") for m in obj.modifiers),
            "note": "" if kept > 0.6 else "细分后明显缩小：需要保持硬朗的边加 crease 或保护边",
            "issues": issues,
        }  # fmt: skip
    finally:
        work.free()
        bpy.data.meshes.remove(cage)
        if limit is not None:
            bpy.data.meshes.remove(limit)


def _check(ctx, v):
    ctx.view_layer.update()
    names = json.loads(v["names"])
    objects = [ctx.view_layer.objects.get(n) for n in names]
    absent = [n for n, o in zip(names, objects, strict=True) if o is None or o.type != "MESH"]
    if absent or not names:
        raise ValueError(f"不是当前视图层里的网格：{absent}")
    reports = [inspect(o, v["levels"], v["closed"]) for o in objects]
    failed = [r["object"] for r in reports if not r["passed"]]
    message = "可以细分" if not failed else f"{len(failed)} 件不能直接细分：{'、'.join(failed[:6])}"
    return Result(True, message, {"passed": not failed, "reports": reports})


def _figures(mask):
    """One mask per connected figure, left to right. Loose bits join the figure whose box is nearest."""
    runs, parent = [], []

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    above: list[int] = []
    for y in range(mask.shape[0]):
        edges = np.flatnonzero(np.diff(np.r_[False, mask[y], False].astype(np.int8)))
        row = []
        for x0, x1 in edges.reshape(-1, 2).tolist():
            parent.append(len(runs))
            runs.append((y, x0, x1))
            row.append(len(runs) - 1)
            for k in above:
                if runs[k][1] <= x1 and runs[k][2] >= x0:
                    parent[root(k)] = root(row[-1])
        above = row
    groups: dict[int, list] = {}
    for index, run in enumerate(runs):
        groups.setdefault(root(index), []).append(run)
    blobs = sorted(groups.values(), key=lambda g: -sum(b - a for _, a, b in g))
    if not blobs:
        raise ValueError("图中没有找到主体，背景需要是纯色或透明")
    total = [sum(b - a for _, a, b in g) for g in blobs]
    main = [list(g) for g, size in zip(blobs, total, strict=True) if size > total[0] * 0.2]
    boxes = [(min(r[1] for r in g), max(r[2] for r in g)) for g in main]
    for blob in blobs[len(main) :]:
        x = (blob[0][1] + blob[0][2]) / 2
        gaps = [max(a - x, x - b, 0) for a, b in boxes]
        if min(gaps) < mask.shape[1] * 0.03:
            main[gaps.index(min(gaps))].extend(blob)
    out = []
    for group in sorted(main, key=lambda g: min(r[1] for r in g)):
        figure = np.zeros_like(mask)
        for y, x0, x1 in group:
            figure[y, x0:x1] = True
        out.append(figure)
    return out


def _reference(ctx, v):
    path = project_path(v["path"], prefs.project_root())
    image = bpy.data.images.load(str(path), check_existing=True)
    width, height = image.size
    mask = _subject(_pixels(image), v["threshold"])
    names = [n.strip() for n in v["views"].split(",")]
    figures = _figures(mask)
    if len(figures) != len(names) or not set(names) <= set(VIEWS):
        raise ValueError(f"图中找到 {len(figures)} 个主体，views 需要按从左到右给出同样数量，可用 {VIEWS}")
    image.pack()
    views, tallest = {}, 0
    for name, figure in zip(names, figures, strict=True):
        columns, rows = np.flatnonzero(figure.any(axis=0)), np.flatnonzero(figure.any(axis=1))
        x0, x1 = int(columns[0]), int(columns[-1]) + 1
        y0, y1 = int(rows[0]), int(rows[-1]) + 1
        views[name] = {"box": [x0, y0, x1, y1]}
        tallest = max(tallest, y1 - y0)
    scale = v["height"] / tallest
    old = bpy.data.collections.get("Reference")
    if old:
        for guide in list(old.objects):
            bpy.data.objects.remove(guide)
        bpy.data.collections.remove(old)
    collection = bpy.data.collections.new("Reference")
    ctx.scene.collection.children.link(collection)
    turn = {"front": 0.0, "right": math.pi / 2, "back": math.pi, "left": -math.pi / 2}
    for (name, view), figure in zip(views.items(), figures, strict=True):
        x0, y0, x1, y1 = view["box"]
        part = figure[y0:y1, x0:x1]
        filled = np.flatnonzero(part[int((y1 - y0) * 0.97) :].any(axis=0))
        center = float(filled.mean()) if len(filled) else (x1 - x0) / 2
        profile = []
        for percent in range(100, -1, -5):
            row = part[min(y1 - y0 - 1, round((y1 - y0 - 1) * (1 - percent / 100)))]
            hits = np.flatnonzero(row)
            if len(hits):
                profile.append(
                    [
                        round(percent / 100 * v["height"], 4),
                        round((hits[0] - center) * scale, 4),
                        round((hits[-1] - center) * scale, 4),
                    ]
                )
        view |= {"center_px": round(x0 + center, 1), "profile": profile}
        guide = bpy.data.objects.new(f"Reference {name}", None)
        collection.objects.link(guide)
        guide.empty_display_type, guide.data = "IMAGE", image
        guide.empty_display_size = max(width, height) * scale
        guide.empty_image_side, guide.empty_image_depth = "FRONT", "BACK"
        guide.show_empty_image_perspective, guide.hide_select, guide.hide_render = False, True, True
        guide.rotation_euler = (math.pi / 2, 0, turn[name])
        shift, rise = (width / 2 - x0 - center) * scale, (y1 - height / 2) * scale
        guide.location = (shift * math.cos(turn[name]), shift * math.sin(turn[name]), rise)
    collection["sheet"] = json.dumps(
        {"image": image.name, "views": views, "scale": scale, "threshold": v["threshold"]}
    )
    return Result(
        True, f"已摆好 {len(views)} 个视图，全高 {v['height']} m",
        {"image": image.name, "size": [width, height], "units_per_pixel": round(scale, 7), "views": views,
         "profile_columns": ["height", "left", "right"]},
    )  # fmt: skip


def _pixels(image):
    width, height = image.size
    data = np.empty(width * height * 4, np.float32)
    image.pixels.foreach_get(data)
    return data.reshape(height, width, 4)[::-1]


def _subject(pixels, threshold):
    edge = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
    return np.abs(pixels - np.median(edge, axis=0)).max(axis=2) > threshold


def _silhouette(triangles, shape):
    """Cover each triangle (in pixels) with samples closer together than a pixel."""
    out = np.zeros(shape, bool)
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    longest = np.max([np.hypot(*(p - q).T) for p, q in ((a, b), (b, c), (c, a))], axis=0)
    counts = np.minimum(np.exp2(np.ceil(np.log2(np.maximum(longest / 0.7, 1)))), 2048).astype(int)
    for n in np.unique(counts):
        u, w = np.meshgrid(np.arange(n + 1) / n, np.arange(n + 1) / n)
        keep = u + w <= 1 + 1e-9
        u, w = u[keep], w[keep]
        chosen = np.flatnonzero(counts == n)
        for part in np.array_split(chosen, max(1, len(chosen) * len(u) // 2_000_000 + 1)):
            spots = (
                a[part, None]
                + (b - a)[part, None] * u[None, :, None]
                + (c - a)[part, None] * w[None, :, None]
            )
            x, y = spots.reshape(-1, 2).astype(int).T
            inside = (x >= 0) & (y >= 0) & (x < shape[1]) & (y < shape[0])
            out[y[inside], x[inside]] = True
    return out


def _triangles(objects):
    graph = bpy.context.evaluated_depsgraph_get()
    parts = []
    for obj in objects:
        evaluated = obj.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        if mesh is None:
            continue
        mesh.calc_loop_triangles()
        verts = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", verts)
        index = np.empty(len(mesh.loop_triangles) * 3, np.int32)
        mesh.loop_triangles.foreach_get("vertices", index)
        matrix = np.array(obj.matrix_world)
        world = verts.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
        parts.append(world[index].reshape(-1, 3, 3))
        evaluated.to_mesh_clear()
    if not parts:
        raise ValueError("没有可以比较的网格")
    return np.concatenate(parts)


def _compare(ctx, v):
    holder = bpy.data.collections.get("Reference")
    if holder is None or "sheet" not in holder:
        raise ValueError("先用 character.reference 载入设定图")
    ctx.view_layer.update()
    names = json.loads(v["names"])
    objects = [
        o
        for o in ctx.view_layer.objects
        if o.type in ("MESH", "CURVE") and (o.name in names or not names) and not o.hide_render
    ]
    sheet = json.loads(holder["sheet"])
    image = bpy.data.images[sheet["image"]]
    pixels = _pixels(image)
    figures = _figures(_subject(pixels, sheet["threshold"]))
    corners = _triangles(objects)
    axes = {"front": (0, 1), "back": (0, -1), "right": (1, 1), "left": (1, -1)}
    report, strips = {}, []
    for (name, view), figure in zip(sheet["views"].items(), figures, strict=True):
        axis, sign = axes[name]
        floor, scale = view["box"][3], sheet["scale"]
        flat = np.stack(
            [corners[..., axis] * sign / scale + view["center_px"], floor - corners[..., 2] / scale], axis=-1
        )
        model = _silhouette(flat, figure.shape)
        both, either = (model & figure).sum(), (model | figure).sum()
        bands = []
        x0, y0, _x1, y1 = view["box"]
        for percent in range(95, 0, -10):
            y = min(y1 - 1, round(y1 - (y1 - y0) * percent / 100))
            wanted, got = np.flatnonzero(figure[y]), np.flatnonzero(model[y])
            if len(wanted):
                edge = [round((q - view["center_px"]) * scale, 3) for q in (wanted[0], wanted[-1])]
                mine = (
                    [round((q - view["center_px"]) * scale, 3) for q in (got[0], got[-1])]
                    if len(got)
                    else None
                )
                bands.append([round((floor - y) * scale, 3), edge, mine])
        report[name] = {"iou": round(float(both / either), 3), "bands": bands}
        paint = np.ones((*figure.shape, 3), np.float32)
        paint[model & figure], paint[figure & ~model], paint[model & ~figure] = (
            (0.55, 0.55, 0.55),
            (0.85, 0.15, 0.1),
            (0.1, 0.5, 0.9),
        )
        cut = slice(max(0, x0 - 15), min(figure.shape[1], view["box"][2] + 15))
        strips.append(paint[max(0, y0 - 15) : y1 + 15, cut])
    tall = max(s.shape[0] for s in strips)
    canvas = np.concatenate(
        [np.pad(s, ((tall - s.shape[0], 0), (0, 0), (0, 0)), constant_values=1) for s in strips], axis=1
    )
    relative = Path(".mrelay") / "renders" / f"compare-{uuid4().hex[:8]}.png"
    target = prefs.project_root() / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    picture = bpy.data.images.new("mrelay_compare", canvas.shape[1], canvas.shape[0])
    try:
        rgba = np.concatenate([canvas, np.ones((*canvas.shape[:2], 1), np.float32)], axis=2)[::-1]
        picture.pixels.foreach_set(rgba.astype(np.float32).ravel())
        picture.filepath_raw, picture.file_format = str(target), "PNG"
        picture.save()
    finally:
        bpy.data.images.remove(picture)
    message = "轮廓重合 " + "，".join(f"{k} {r['iou']:.0%}" for k, r in report.items())
    return Result(
        True,
        message,
        {"views": report, "band_columns": ["height", "sheet", "model"], "path": relative.as_posix()},
    )


REGISTRY.add(
    Operation(
        id="character.base",
        label="娃娃素体",
        description="Load the project's own doll base (chibi, BJD/GSC proportions): quad body with joint loops, head with "
        "eye and mouth loops, separate eyes and brows. Shape it to the sheet; never rebuild a body from primitives. "
        "Write the part breakdown before modeling anything on it (skill character-modeling).",
        params=(
            Param("height", "float", "不含头发的全高（米）", default=1.0, min=0.01, max=100),
            Param("face", "bool", "带上眼睛、眉睫和嘴", default=True),
        ),
        run=_base,
    )
)
REGISTRY.add(
    Operation(
        id="character.reference",
        label="载入设定图",
        description="Load a character sheet from the project folder, split it into its figures, stand each view up at "
        "true scale behind the model, and return its silhouette: [height, left, right] every 5%. Plain or "
        "transparent background. A side view facing left in the picture is right (seen "
        "from +X is the character's left side); facing right is left.",
        params=(
            Param("path", "path", "项目目录内的图片", required=True),
            Param("views", "str", "从左到右的视图，逗号分隔", default="front,right,back"),
            Param("height", "float", "角色全高（米）", default=1.7, min=0.01, max=100),
            Param("threshold", "float", "与背景的最小差异", default=0.06, min=0.01, max=0.9),
        ),
        run=_reference,
    )
)
REGISTRY.add(
    Operation(
        id="model.subdiv_check",
        label="细分验收",
        description="Can these meshes be delivered as OpenSubdiv (Catmull-Clark) cages? Checks quads, manifold edges, "
        "poles, creases and the subdivided result, and returns how to fix each issue. Run before calling a "
        "character part done; model.gate covers triangles, UVs and rig.",
        params=(
            Param("names", "str", "对象名，JSON 数组文本", required=True),
            Param("levels", "int", "检查用的细分级数", default=2, min=1, max=4),
            Param("closed", "bool", "要求封闭；布片设为 false", default=True),
        ),
        run=_check,
        undo=False,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="character.compare",
        label="对照设定图",
        description="Compare the model's silhouette with every view of the loaded sheet. Returns overlap, and left/right "
        "edges by height for sheet and model, plus a picture: grey matches, red is missing, blue sticks out.",
        params=(Param("names", "str", "只比较这些对象，JSON 数组文本；[] 为全部", default="[]"),),
        run=_compare,
        undo=False,
        effect="writes_files",
    )
)
REGISTRY.add(
    Operation(
        id="character.hair",
        label="发片",
        description="One large hair piece (front, middle, back...) as a single closed quad mesh, like a cast figure part. "
        "Draw the edge lines first (stage=lines), look at them against the sheet, then build the mesh from the same "
        "lines (stage=mesh). Never plant strands one by one. Same name replaces the piece.",
        params=(
            Param("name", "str", "发片名，例如 Hair.Front", required=True),
            Param(
                "piece",
                "str",
                '{"lines": N+1 lines root to notch [[x,y,z],...], "clumps": N of {"left": [...], "right": [...], "tip": '
                '[x,y,z]} below the notch, "rows" 16, "ridge" 0.22, "carve" 0.35, "sink" 0.1, "thickness" 0.1}; '
                'or {"sheets": [two of these whose roots share a line], ...} welded into one',
                required=True,
            ),
            Param("center", "str", "头部中心 [x,y,z]，发片朝外的方向从这里算", required=True),
            Param("stage", "enum", "先出边线，再出网格", default="mesh", choices=("lines", "mesh")),
            Param("collection", "str", "放进哪个集合", default="Hair"),
        ),
        run=_hair,
    )
)
