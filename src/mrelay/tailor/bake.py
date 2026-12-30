# SPDX-License-Identifier: GPL-3.0-only
"""Fine folds as textures: a light mesh of the same garment, its UV map the pattern sheet itself.

The flat pieces are the UV map, so nothing has to be unwrapped and nothing is cast by rays: every texel is
a place
on a flat piece, and there both the fine cloth and the light one are known exactly.
"""

from __future__ import annotations

import bpy
import numpy as np

from . import cut as cutting
from . import dress

UV = "Sheet"
NAME = "Light garment"


def packed(boxes, gutter=0.012):
    """Lower left corners of (width, height) boxes in a square, and its side: rows, the tallest first."""
    order = sorted(range(len(boxes)), key=lambda k: -boxes[k][1])

    def rows(side):
        at, x, y, high = {}, gutter, gutter, 0.0
        for k in order:
            w, h = boxes[k]
            if x + w + gutter > side:
                x, y, high = gutter, y + high + gutter, 0.0
            if x + w + gutter > side:
                return None
            at[k] = (x, y)
            x, high = x + w + gutter, max(high, h)
        return at if y + high + gutter <= side else None

    low = max(max(b) for b in boxes)
    high = 2 * (sum(w + gutter for w, _ in boxes) + max(h for _, h in boxes) + gutter)
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (low, middle) if rows(middle) else (middle, high)
    at = rows(high)
    return [at[k] for k in range(len(boxes))], high


def texels(corners, size):
    """For triangles (n, 3, 2) in texels: which texel lies in which one, and its barycentric weights."""
    low = np.floor(corners.min(1) - 0.5).astype(int)
    span = np.ceil(corners.max(1) + 0.5).astype(int) - low
    a = corners[:, 0]
    e, f = corners[:, 1] - a, corners[:, 2] - a
    whole = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
    good = np.abs(whole) > 1e-9
    rows, faces, weights = [], [], []
    reach = span.max(1)
    for wide in np.unique(2 ** np.ceil(np.log2(np.maximum(reach, 1))).astype(int)):
        mine = np.flatnonzero(good & (reach <= wide) & (reach > wide // 2 if wide > 1 else reach <= 1))
        step = np.stack(np.meshgrid(np.arange(wide), np.arange(wide)), -1).reshape(-1, 2)
        for part in np.array_split(mine, max(1, len(mine) * len(step) // 4_000_000 + 1)):
            if not len(part):
                continue
            at = low[part][:, None] + step
            g = at + 0.5 - a[part][:, None]
            s = (g[..., 0] * f[part, 1][:, None] - g[..., 1] * f[part, 0][:, None]) / whole[part][:, None]
            t = (e[part, 0][:, None] * g[..., 1] - e[part, 1][:, None] * g[..., 0]) / whole[part][:, None]
            inside = (s >= -1e-6) & (t >= -1e-6) & (s + t <= 1 + 1e-6)
            inside &= ((at >= 0) & (at < size)).all(2)
            i, j = np.nonzero(inside)
            rows.append(at[i, j, 1] * size + at[i, j, 0])
            faces.append(part[i])
            weights.append(np.c_[1 - s[i, j] - t[i, j], s[i, j], t[i, j]])
    return np.concatenate(rows), np.concatenate(faces), np.vstack(weights)


def _spread(image, known, rounds=8):
    """Colour a few texels beyond every piece, or its edge shows a line of background."""
    for _ in range(rounds):
        total, count = np.zeros_like(image), np.zeros(known.shape)
        for axis, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
            near = np.roll(known, step, axis)
            total += np.roll(image, step, axis) * near[..., None]
            count += near
        new = ~known & (count > 0)
        image[new] = total[new] / count[new][:, None]
        known = known | new
    return image


def _blur(height, known, r):
    """The mean height within `r` texels, over the cloth only."""

    def box(v):
        for axis in (0, 1):
            v = np.moveaxis(v, axis, 0)
            wide = np.vstack([np.zeros((r + 1, v.shape[1])), v, np.zeros((r, v.shape[1]))])
            total = np.cumsum(wide, axis=0)
            v = np.moveaxis(total[2 * r + 1 :] - total[: -2 * r - 1], 0, axis)
        return v

    return box(np.where(known, height, 0.0)) / np.maximum(box(known.astype(float)), 1e-9)


def _image(name, pixels, path, exact=False):
    size = pixels.shape[0]
    if name in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[name])
    image = bpy.data.images.new(name, size, size, alpha=False, float_buffer=exact, is_data=True)
    out = np.ones((size, size, 4), "f4")
    out[..., :3] = pixels if pixels.ndim == 3 else pixels[..., None]
    image.pixels.foreach_set(out.ravel())
    if exact:  # one channel, half precision and packed: a tenth of what save() would write
        scene = bpy.data.scenes.new("Height")
        asked = scene.render.image_settings
        asked.file_format, asked.color_mode, asked.color_depth, asked.exr_codec = (
            "OPEN_EXR",
            "BW",
            "16",
            "ZIP",
        )
        image.save_render(str(path), scene=scene)
        bpy.data.scenes.remove(scene)
        bpy.data.images.remove(image)
        return None
    image.file_format = "PNG"
    image.filepath_raw = str(path)
    image.save()
    return image


def _outside(points, faces, body, off=0.002, rounds=12):
    """Large faces cut the corner of a round body: push them out until the middle of every face and edge is
    `off` from the skin. The fine cloth is outside already, so only this difference is moved."""
    shown = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    skin = shown.to_mesh()
    tree = dress._tree(dress.points_of(skin, body.matrix_world), [tuple(p.vertices) for p in skin.polygons])
    shown.to_mesh_clear()
    edges = np.unique(
        np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0
    )
    points = points.copy()
    for _ in range(rounds):
        push, times = np.zeros_like(points), np.zeros(len(points))
        for group in (faces, edges, np.arange(len(points))[:, None]):
            for on, at in zip(group, points[group].mean(1), strict=True):
                near, normal, _, far = tree.find_nearest(at, 0.03)
                if near is None:
                    continue
                deep = off - (far if (at - np.array(near)) @ np.array(normal) > 0 else -far)
                if deep > 1e-5:
                    push[on] += deep * np.array(normal)
                    times[on] += 1
        if not times.any():
            break
        points += push / np.maximum(times, 1)[:, None]
    return points


def _light_mesh(plan, drape, detail, sheet, side, boxes):
    """One object with all the pieces, coarser, on the fine cloth. Returns it and for every piece its flat
    points."""
    points, faces, flat, slots, cloths = [], [], [], [], list(plan.cloths)
    start = 0
    for k, (name, edges) in enumerate(plan.outline.items()):
        info = plan.info[name]
        uv, tri, _ = cutting.mesh(edges, plan.lines[name], float(info.get("mesh", plan.mesh)) * detail)
        lying, turned = drape.lay(name, uv)
        tri = tri[:, ::-1] if turned else tri
        points.append(lying)
        faces.append(tri + start)
        flat.append((uv - boxes[k][0] + sheet[k]) / side)
        slots += [cloths.index(info["cloth"])] * len(tri)
        start += len(uv)
    points, faces, flat = np.vstack(points), np.vstack(faces), np.vstack(flat)
    body = bpy.context.scene.get(dress.BODY)
    if body is not None:
        points = _outside(points, faces, body)
    mesh = bpy.data.meshes.new(NAME)
    mesh.from_pydata(points.tolist(), [], faces.tolist())
    mesh.uv_layers.new(name=UV).uv.foreach_set("vector", flat[faces.ravel()].astype("f4").ravel())
    mesh.polygons.foreach_set("material_index", slots)
    mesh.shade_smooth()
    return mesh, faces, flat, cloths


def bake(plan, folder, detail, size, colour=None):
    objects = [bpy.data.objects.get(n) for n in plan.outline]
    if any(o is None or "Pattern" not in o.data.uv_layers for o in objects):
        missing = [n for n, o in zip(plan.outline, objects, strict=True) if o is None]
        raise ValueError(f"打开解算好的精细一级再烘焙；场景里没有板片 {missing[:5]}")
    drape = dress.Drape(objects)
    boxes = [
        (ring.min(0), np.ptp(ring, axis=0))
        for ring in (np.vstack([c for _, c in e]) for e in plan.outline.values())
    ]
    sheet, side = packed([tuple(b[1]) for b in boxes])
    mesh, faces, flat, cloths = _light_mesh(plan, drape, detail, sheet, side, boxes)

    # the light mesh: its shading frame at every texel, exactly the one a renderer will use
    mesh.calc_tangents(uvmap=UV)
    n = len(mesh.loops)
    frame = {}
    for key in ("normal", "tangent"):
        frame[key] = np.empty(3 * n, "f4")
        mesh.loops.foreach_get(key, frame[key])
        frame[key] = frame[key].reshape(-1, 3, 3)
    sign = np.empty(n, "f4")
    mesh.loops.foreach_get("bitangent_sign", sign)
    sign = sign.reshape(-1, 3)[:, 0]
    where = np.empty(3 * len(mesh.vertices), "f4")
    mesh.vertices.foreach_get("co", where)
    where = where.reshape(-1, 3)
    at, face, w = texels(flat[faces] * size, size)
    known = np.zeros(size * size, bool)
    base, normal, tangent, hand = (np.zeros((size * size, m), "f4") for m in (3, 3, 3, 1))
    known[at] = True
    base[at] = np.einsum("ij,ijk->ik", w, where[faces[face]])
    normal[at] = np.einsum("ij,ijk->ik", w, frame["normal"][face])
    tangent[at] = np.einsum("ij,ijk->ik", w, frame["tangent"][face])
    hand[at, 0] = sign[face]

    # the fine cloth at the same texels
    fine, bent, seen = np.zeros_like(base), np.zeros_like(base), np.zeros(size * size, bool)
    for k, name in enumerate(plan.outline):
        _, uv, points, tri, _ = drape.hung[name]
        cross = np.cross(points[tri[:, 1]] - points[tri[:, 0]], points[tri[:, 2]] - points[tri[:, 0]])
        turn = np.zeros_like(points)
        for c in range(3):
            np.add.at(turn, tri[:, c], cross)
        turn /= np.maximum(np.linalg.norm(turn, axis=1), 1e-12)[:, None]
        on = (uv - boxes[k][0] + sheet[k]) / side * size
        i, f, w = texels(on[tri], size)
        fine[i] = np.einsum("ij,ijk->ik", w, points[tri[f]])
        bent[i] = np.einsum("ij,ijk->ik", w, turn[tri[f]])
        seen[i] = True
    known &= seen
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1), 1e-12)[:, None]  # noqa: E731
    normal, bent = unit(normal), unit(bent)
    tangent = unit(tangent - (tangent * normal).sum(1)[:, None] * normal)
    cotangent = hand * np.cross(normal, tangent)
    local = np.c_[(bent * tangent).sum(1), (bent * cotangent).sum(1), (bent * normal).sum(1)]
    local[~known] = (0, 0, 1)
    height = np.where(known, ((fine - base) * normal).sum(1), 0.0).reshape(size, size)

    grid = known.reshape(size, size)
    texel = side / size
    # hollows darken: how far the cloth around a place, 8 mm each way, stands above it. Taken from the fine
    # cloth alone, or the facets of the light mesh would show.
    few = slice(None, None, 4)
    small, on = fine.reshape(size, size, 3)[few, few], grid[few, few]
    around = np.dstack([_blur(small[..., c], on, max(1, round(0.008 / texel / 4))) for c in range(3)])
    hollow = ((around - small) * bent.reshape(size, size, 3)[few, few]).sum(2)
    cavity = _blur(1 - 0.5 * np.clip(hollow / 0.004, 0, 1), on, 1)
    cavity = np.where(grid, cavity.repeat(4, 0).repeat(4, 1), 1.0)
    folder.mkdir(parents=True, exist_ok=True)
    maps = {
        "normal": _image(
            "Folds normal", _spread(local.reshape(size, size, 3) / 2 + 0.5, grid), folder / "normal.png"
        ),
        "height": _image(
            "Folds height", _spread(height[..., None], grid)[..., 0], folder / "height.exr", True
        ),
        "cavity": _image("Folds cavity", _spread(cavity[..., None], grid)[..., 0], folder / "cavity.png"),
    }
    (folder / "guide.svg").write_text(_guide(plan, boxes, sheet, side, size), encoding="utf-8")
    for cloth in cloths:
        mesh.materials.append(_material(plan.cloths[cloth], cloth, maps, colour))
    obj = bpy.data.objects.new(NAME, mesh)
    bpy.context.scene.collection.objects.link(obj)
    apart = np.abs(height[grid]) * 1000
    return obj, {
        "object": obj.name, "faces": len(faces), "fine_faces": sum(len(d[3]) for d in drape.hung.values()),
        "folder": str(folder), "texel_mm": round(1000 * texel, 2), "filled": round(float(grid.mean()), 2),
        "folds_mm": [round(float(v), 1) for v in np.percentile(apart, (50, 95, 100))],
    }  # fmt: skip


def _material(cloth, name, maps, colour):
    material = bpy.data.materials.new(f"{name} light")
    material.use_nodes = True
    material.diffuse_color = (*cloth["color"], 1)
    tree = material.node_tree
    shader = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Roughness"].default_value = 0.85
    uv = tree.nodes.new("ShaderNodeUVMap")
    uv.uv_map = UV

    def picture(image):
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        tree.links.new(uv.outputs[0], node.inputs[0])
        return node.outputs[0]

    bump = tree.nodes.new("ShaderNodeNormalMap")
    bump.uv_map = UV
    tree.links.new(picture(maps["normal"]), bump.inputs["Color"])
    tree.links.new(bump.outputs[0], shader.inputs["Normal"])
    mix = tree.nodes.new("ShaderNodeMix")
    mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
    mix.inputs[0].default_value = 1.0
    mix.inputs[6].default_value = (*cloth["color"], 1)
    if colour:
        tree.links.new(picture(colour), mix.inputs[6])
    tree.links.new(picture(maps["cavity"]), mix.inputs[7])
    tree.links.new(mix.outputs[2], shader.inputs["Base Color"])
    return material


def _guide(plan, boxes, sheet, side, size):
    """The sheet to paint on: every piece where its colours will be read."""
    out = []
    for k, (name, edges) in enumerate(plan.outline.items()):
        ring = (np.vstack([c for _, c in edges]) - boxes[k][0] + sheet[k]) / side * size
        text = " ".join(f"{x:.1f},{size - y:.1f}" for x, y in ring)
        rgb = [round(255 * min(1, v) ** (1 / 2.2)) for v in plan.cloths[plan.info[name]["cloth"]]["color"]]
        out.append(
            f'<polygon points="{text}" fill="rgb({rgb[0]},{rgb[1]},{rgb[2]})" stroke="#f0f" '
            f'stroke-width="2"/>'
        )
        x, y = ring.mean(0)
        label = name.replace("&", "&amp;").replace("<", "&lt;")
        out.append(
            f'<text x="{x:.0f}" y="{size - y:.0f}" font-size="{size // 100}" fill="#f0f">{label}</text>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">'
        '<rect width="100%" height="100%" fill="#888"/>' + "".join(out) + "</svg>"
    )


def shown(obj):
    """Only the light mesh and the figure are rendered; the pieces stay in the file."""
    for other in bpy.context.scene.objects:
        if other.type == "MESH" and other != obj and "Pattern" in other.data.uv_layers:
            other.hide_render = True
            other.hide_set(True)
