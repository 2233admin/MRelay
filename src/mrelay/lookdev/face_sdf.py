# SPDX-License-Identifier: GPL-3.0-only
"""A face shadow map made for the face at hand: finds eyes, nose and mouth, draws how the shadow grows while
the light goes round, and hangs the picture on the toon material.

Finding the features and mixing the key frames into one distance field is Anime Face SDF Baker by
Timeless0720 (see afsb). Our own: everything is measured in the space of the object, so it turns with the
head; several meshes of one face share one picture; and the values fit the light of toon_shaders.FACE.

The field is a function of the place on the face alone. So by default the mesh gets a UV layer that says
where on the face a point is, and the picture is the field itself: no seams, no overlaps.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import bpy
import numpy as np

from .afsb import face_detect, sdf_engine

LAYER = "MRelay 脸部阴影"
OWN_UV = "mrelay_face_sdf_uv"  # on a mesh: the UV layer made here
PICTURE = "mrelay_face_sdf"  # on an image made here
NODES = ("MRelay 脸部阴影 UV", "MRelay 脸部阴影图", "MRelay 脸部阴影 通道")
MAPS = ("Face Map", "Face Map Flipped")
FIELD = 512  # how finely the key frames are drawn, times the supersampling
MARGIN = 0.02  # the face keeps this far from the edge of the picture


BRIGHT = 0.0022  # the least grey: a light from straight ahead leaves no half shade on the ears


def _corners(obj, slots):
    """Triangles on these slots: vertices (n, 3), corners (n, 3), slot indices past the last count as 0."""
    mesh = obj.data
    mesh.calc_loop_triangles()
    count = len(mesh.loop_triangles)
    vertex, loop = np.empty(count * 3, np.int32), np.empty(count * 3, np.int32)
    slot = np.empty(count, np.int32)
    mesh.loop_triangles.foreach_get("vertices", vertex)
    mesh.loop_triangles.foreach_get("loops", loop)
    mesh.loop_triangles.foreach_get("material_index", slot)
    mine = np.isin(slot, list(slots)) if len(obj.material_slots) > 1 else slice(None)
    return vertex.reshape(-1, 3)[mine], loop.reshape(-1, 3)[mine]


def vertices(mesh):
    """Where the vertices are, three numbers each.

    Read from a copy: Blender 5.3 takes such a read for a write, and once the mesh itself was read a
    later render of a large character crashes.
    """
    copy = mesh.copy()
    try:
        co = np.empty(len(copy.vertices) * 3, np.float32)
        copy.vertices.foreach_get("co", co)
    finally:
        bpy.data.meshes.remove(copy)
    return co.reshape(-1, 3)


def _points(obj, space=None):
    """The vertices as modelled, before bones and shape keys, in the object's own space or another."""
    co = vertices(obj.data).astype(float)
    if space is None:
        return co
    move = np.array(space.matrix_world.inverted() @ obj.matrix_world)
    return co @ move[:3, :3].T + move[:3, 3]


def _skin(points, triangles):
    """The points of the skin of the face alone: ears, teeth and lids that hang on their own do not count,
    nor does a long neck. They would stretch the box everything else is measured in."""
    used, corner = np.unique(triangles, return_inverse=True)
    # Seams split a surface into points at the same place: joined by place, not by number.
    _, where = np.unique(
        np.round(points[used] / (np.ptp(points[used], axis=0).max() * 1e-5)), axis=0, return_inverse=True
    )
    corner = where.reshape(-1)[corner.reshape(-1)].reshape(-1, 3)
    parent = list(range(int(corner.max()) + 1))

    def root(k):
        while parent[k] != k:
            parent[k] = k = parent[parent[k]]
        return k

    for a, b, c in corner.tolist():
        parent[root(b)] = root(a)
        parent[root(c)] = root(a)
    island = np.array([root(k) for k in corner[:, 0].tolist()])
    a, b, c = (points[triangles[:, k]] for k in range(3))
    size = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    main = np.bincount(island, size).argmax()
    skin = points[np.unique(triangles[island == main])]
    wide, top = np.ptp(skin[:, 0]), skin[:, 2].max()
    return skin[skin[:, 2] >= top - 1.35 * wide]


def _frame(points):
    """The box the face is measured in. The face looks along -Y, as everywhere in the toon pipeline."""
    low, high = points.min(axis=0), points.max(axis=0)
    # As wide as the head is at most heights: ears stick out at a few of them only.
    level = np.clip((points[:, 2] - low[2]) / max(high[2] - low[2], 1e-6) * 12, 0, 11).astype(int)
    sides = [
        (points[level == k, 0].min(), points[level == k, 0].max()) for k in range(2, 11) if (level == k).any()
    ]
    if len(sides) > 4:
        sides = np.array(sides)
        middle, half = np.median(sides.mean(axis=1)), np.median(np.ptp(sides, axis=1)) / 2
        low[0], high[0] = max(low[0], middle - half), min(high[0], middle + half)
    size = np.maximum(high - low, 1e-6)
    # The middle of the head, for telling how far round a point lies: a mask has no back to measure.
    axis = low[1] + max(0.5 * size[1], 0.55 * size[0])
    return SimpleNamespace(low=low, high=high, size=size, middle=(low + high) / 2, axis=axis)


def _placed(points, frame):
    """x and y across the face from 0 to 1, z towards the front."""
    across = (points[:, 0] - frame.middle[0]) / frame.size[0] + 0.5
    up = (points[:, 2] - frame.middle[2]) / frame.size[2] + 0.5
    ahead = (frame.middle[1] - points[:, 1]) / max(frame.size[0], frame.size[2])
    return np.stack([across, up, ahead], axis=1)


def _round(points, frame):
    """The same, but past the temples x keeps growing: the back of a head is narrower than its middle."""
    placed = _placed(points, frame)
    turn = np.arctan2(points[:, 0] - frame.middle[0], frame.axis - points[:, 1])
    past = np.clip((np.abs(turn) - np.radians(65)) / np.radians(40), 0.0, 1.0)
    past = past * past * (3 - 2 * past)
    placed[:, 0] += (np.where(turn < 0, 0.0, 1.0) - placed[:, 0]) * past
    return placed


def fitted(threshold):
    """The grey at which toon_shaders.FACE crosses from light to shade when the light has gone this share of
    the way from front (0) to back (1). Without it the shape drawn for one angle would show at another."""
    round_ = 0.5 - 0.5 * np.cos(np.pi * np.clip(threshold, 0.0, 1.0))
    wanted = np.minimum(round_, 0.5)  # what the smoothstep must give so that the whole gives one half
    inside = 0.5 - np.sin(np.arcsin(1.0 - 2.0 * wanted) / 3.0)
    return np.maximum(np.where(round_ < 0.5, inside * 2.0 * round_, round_), BRIGHT)


def _field(face, eyes, v):
    """When each place of the face falls into shade, light from +X; and what was found."""
    project, found = face_detect.build_sdf_project_auto(
        face,
        resolution=FIELD,
        eyes=eyes,
        tweaks={
            "tri_enabled": v["triangle"] > 0,
            "nose_enabled": v["nose"] > 0,
            "mouth_enabled": v["lip"] > 0,
            "tri_scale": v["triangle"],
            "nose_scale": v["nose"],
            "mouth_scale": v["lip"],
            "tri_dy": v["triangle_move"],
            "nose_dy": v["nose_move"],
            "mouth_dy": v["lip_move"],
            "edge": v["edge"],
        },
    )
    frames = project["sweeps"][sdf_engine.LTR]
    fine = FIELD * v["supersample"]
    field = sdf_engine.compile_sweep_threshold(frames, sdf_engine.LTR, fine)
    field = sdf_engine.gaussian_smooth_2d(field, project["settings"]["smoothing"] * fine / 1024)
    return field, found


def _larger(field, at):
    """The field read at these places across and up, 0 to 1, by a cubic spline: no facets when enlarged."""
    size = len(field)
    x = np.clip(at, 0.0, 1.0) * size - 0.5
    left = np.floor(x).astype(int)
    f = (x - left).astype(np.float32)
    weights = ((1 - f) ** 3, 3 * f**3 - 6 * f**2 + 4, -3 * f**3 + 3 * f**2 + 3 * f + 1, f**3)
    for _ in range(2):  # up, then across
        taps = (w[:, None] * field[np.clip(left + k, 0, size - 1)] for k, w in enumerate(weights, -1))
        field = (sum(taps) / 6).T
    return field


def _texels(size):
    return (np.arange(size) + 0.5) / size


def _own_layer(obj):
    """The UV layer made here, a new one if need be. What is shown and painted on stays the user's."""
    mesh = obj.data
    layer = mesh.uv_layers.get(mesh.get(OWN_UV, ""))
    if layer is None:
        active = mesh.uv_layers.active_index
        shown = next((k for k, u in enumerate(mesh.uv_layers) if u.active_render), 0)
        layer = mesh.uv_layers.new(name=LAYER, do_init=False)
        if layer is None:
            raise ValueError(f"{obj.name} 的 UV 层已经满了，删掉一层再试")
        mesh[OWN_UV] = layer.name
        if len(mesh.uv_layers) > 1:
            mesh.uv_layers.active_index = active
            mesh.uv_layers[shown].active_render = True
    return mesh.uv_layers[mesh[OWN_UV]]


def _lay_out(obj, main, frame):
    layer = _own_layer(obj)
    vertex = np.empty(len(obj.data.loops), np.int32)
    obj.data.loops.foreach_get("vertex_index", vertex)
    place = np.clip(_round(_points(obj, main), frame)[:, :2], 0.0, 1.0)
    layer.uv.foreach_set("vector", (MARGIN + place * (1 - 2 * MARGIN))[vertex].astype(np.float32).ravel())
    return layer.name


def _collides(uv, places, side=256):
    """Whether one spot of the picture is asked for by places on the face that lie apart.

    Looked up at the middles of side x side cells. Triangles that only share an edge pass.
    """
    grid = uv * side - 0.5
    low = np.clip(np.ceil(grid.min(axis=1)), 0, side).astype(int)
    wide, high = (np.clip(np.floor(grid.max(axis=1)) + 1, 0, side).astype(int) - low).clip(0).T
    count = wide * high
    which = np.repeat(np.arange(len(uv)), count)
    step = np.arange(len(which)) - np.repeat(np.cumsum(count) - count, count)
    cell = low[which] + np.stack([step % wide[which], step // wide[which]], axis=1)
    a, b, p = grid[which, 1] - grid[which, 0], grid[which, 2] - grid[which, 0], cell - grid[which, 0]
    area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    area[np.abs(area) < 1e-9] = np.inf
    v = (p[:, 0] * b[:, 1] - p[:, 1] * b[:, 0]) / area
    w = (a[:, 0] * p[:, 1] - a[:, 1] * p[:, 0]) / area
    inside = (v > 1e-4) & (w > 1e-4) & (v + w < 1 - 1e-4)
    weights = np.stack([1 - v - w, v, w], axis=1)[inside]
    place = np.einsum("ij,ijk->ik", weights, places[which[inside]])
    x, y = cell[inside].T
    least, most = np.full((side, side, 2), np.inf), np.full((side, side, 2), -np.inf)
    np.minimum.at(least, (y, x), place)
    np.maximum.at(most, (y, x), place)
    return int(((most - least).max(axis=2) > 0.05).sum()) > 3


def _on_user_uv(pieces, main, frame, field, size, times):
    """The picture laid out on the UVs the face already has, for engines that know only those."""
    corners, places, uvs = [], [], []
    for obj, slots in pieces:
        vertex, loop = _corners(obj, slots)
        shown = next((u for u in obj.data.uv_layers if u.active_render), None)
        if shown is None:
            raise ValueError(f"{obj.name} 没有 UV，uv 请选 own")
        uv = np.empty(len(obj.data.loops) * 2, np.float32)
        shown.uv.foreach_get("vector", uv)
        uvs.append(uv.reshape(-1, 2)[loop].astype(float))
        points = _points(obj, main)
        corners.append(points[vertex])
        places.append(np.clip(_round(points, frame)[:, :2], 0.0, 1.0)[vertex])
    uv = np.concatenate(uvs)
    uv -= np.floor(uv.min(axis=(0, 1)) + 1e-4)
    places = np.concatenate(places)
    if uv.max() > 1.001 or _collides(uv, places):
        raise ValueError("脸原有的 UV 有重叠或超出一格，放不下阴影图：uv 请选 own")
    return _cycles(field, np.concatenate(corners), places, uv, size, times)


@contextmanager
def _graphics_card(scene):
    """Cycles on the graphics card if there is one, whatever the preferences say; they are put back."""
    addon = bpy.context.preferences.addons.get("cycles")
    prefs = addon.preferences if addon else None
    if prefs is None:
        yield
        return
    before = prefs.compute_device_type
    used = {}
    try:
        for kind in dict.fromkeys((before, "OPTIX", "CUDA", "HIP", "METAL", "ONEAPI")):
            try:
                prefs.compute_device_type = kind
            except TypeError:  # not made for this system
                continue
            prefs.get_devices()
            cards = [d for d in prefs.devices if d.type == kind]
            if kind != "NONE" and cards:
                used = {d: d.use for d in cards}
                if not any(used.values()):
                    for d in cards:
                        d.use = True
                scene.cycles.device = "GPU"
                break
        yield
    finally:
        for d, use in used.items():
            d.use = use
        prefs.compute_device_type = before


def _cycles(field, corners, places, uv, size, times):
    """Bakes the field from the places on the face to the UVs, on a mesh and in a scene of its own."""
    count = len(corners)
    scene = bpy.data.scenes.new("face sdf")
    mesh, mat = bpy.data.meshes.new("face sdf"), bpy.data.materials.new("face sdf")
    obj = bpy.data.objects.new("face sdf", mesh)
    side = len(field)
    source = bpy.data.images.new("face sdf source", side, side, float_buffer=True, is_data=True)
    target = bpy.data.images.new("face sdf target", size, size, float_buffer=True, is_data=True)
    try:
        one = np.ones_like(field)
        source.pixels.foreach_set(np.dstack([field, field[:, ::-1], one, one]).astype(np.float32).ravel())
        mesh.from_pydata(corners.reshape(-1, 3), [], np.arange(count * 3).reshape(-1, 3))
        for name, values in (("to", uv), ("from", places)):
            mesh.uv_layers.new(name=name).uv.foreach_set("vector", values.astype(np.float32).ravel())
        mesh.materials.append(mat)
        tree = mat.node_tree
        tree.nodes.clear()
        kinds = ("UVMap", "TexImage", "Emission", "OutputMaterial", "TexImage")
        where, picture, glow, out, into = (tree.nodes.new(f"ShaderNode{kind}") for kind in kinds)
        where.uv_map, into.image, tree.nodes.active = "from", target, into
        picture.image, picture.extension, picture.interpolation = source, "EXTEND", "Cubic"
        for a, b in ((where, picture), (picture, glow), (glow, out)):
            tree.links.new(a.outputs[0], b.inputs[0])
        scene.collection.objects.link(obj)
        scene.render.engine = "CYCLES"
        scene.cycles.samples, scene.cycles.use_denoising = times * times, False
        layer = scene.view_layers[0]
        layer.objects.active = obj
        obj.select_set(True, view_layer=layer)
        given = {"scene": scene, "view_layer": layer, "object": obj, "active_object": obj}
        with _graphics_card(scene), bpy.context.temp_override(**given, selected_objects=[obj]):
            bpy.ops.object.bake(type="EMIT", uv_layer="to", margin=size // 128 + 2, margin_type="EXTEND")
        pixels = np.empty(size * size * 4, np.float32)
        target.pixels.foreach_get(pixels)
    finally:
        bpy.data.scenes.remove(scene)
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
        bpy.data.materials.remove(mat)
        for image in (source, target):
            bpy.data.images.remove(image)
    pixels = pixels.reshape(size, size, 4)[..., :3].copy()
    pixels[pixels[..., 2] < 0.5] = (1.0, 1.0, 0.0)  # nothing of the face there
    return pixels


def _save(pixels, folder, name, kind):
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    stem = f"face-sdf-{safe}-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
    path = Path(folder) / f"{stem}.{kind}"
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "exr":  # 32-bit floats
        size = len(pixels)
        made = bpy.data.images.new(stem, size, size, alpha=False, float_buffer=True, is_data=True)
        made.pixels.foreach_set(np.dstack([pixels, np.ones((size, size), np.float32)]).ravel())
        made.file_format = "OPEN_EXR"
        made.save(filepath=str(path))
        bpy.data.images.remove(made)
    else:
        sdf_engine.save_png_16bit_rgb(str(path), pixels)
    image = bpy.data.images.load(str(path))
    image.colorspace_settings.name = "Non-Color"
    image.alpha_mode = "CHANNEL_PACKED"
    image[PICTURE] = True
    return image


def hook(tree, core, image, layer=""):
    """Feeds the face maps of a material: red for light from +X, green for light from the other side."""
    core.inputs["Face Map Mirrored"].default_value = 0.0  # a map of the user's before may have been
    if is_hooked(tree):  # baked anew: only the picture and the layer change
        picture = tree.nodes[NODES[1]]
        old, picture.image = picture.image, image
        tree.nodes[NODES[0]].uv_map = layer
        core.inputs["Face Map Use"].default_value = 1.0
        _forget(old)
        return
    where, picture, parts = (
        tree.nodes.new(kind) for kind in ("ShaderNodeUVMap", "ShaderNodeTexImage", "ShaderNodeSeparateColor")
    )
    for k, (node, name) in enumerate(zip((where, picture, parts), NODES, strict=True)):
        node.name = node.label = name
        node.location = (core.location.x - 900 + 240 * k, core.location.y - 900)
    where.uv_map, picture.image, picture.extension = layer, image, "EXTEND"
    tree.links.new(where.outputs["UV"], picture.inputs["Vector"])
    tree.links.new(picture.outputs["Color"], parts.inputs[0])
    for channel, socket in zip(("Red", "Green"), MAPS, strict=True):
        for link in list(core.inputs[socket].links):
            tree.links.remove(link)
        tree.links.new(parts.outputs[channel], core.inputs[socket])
    core.inputs["Face Map Use"].default_value = 1.0


def is_hooked(tree):
    return all(tree.nodes.get(name) for name in NODES)


def _forget(image):
    if image and image.get(PICTURE) and not image.users:
        bpy.data.images.remove(image)


def unhook(tree):
    """Takes the nodes of hook() away again, and the picture once nobody shows it."""
    node = tree.nodes.get(NODES[1])
    image = node.image if node else None
    for name in NODES:
        if name in tree.nodes:
            tree.nodes.remove(tree.nodes[name])
    _forget(image)


def drop_layer(obj):
    """Removes the UV layer made here; which layers are shown and active stays the same."""
    mesh = obj.data
    if obj.type != "MESH" or OWN_UV not in mesh:
        return
    layer = mesh.uv_layers.get(mesh[OWN_UV])
    if layer is not None:
        kept = mesh.uv_layers.active.name if mesh.uv_layers.active else ""
        shown = next((u.name for u in mesh.uv_layers if u.active_render), "")
        mesh.uv_layers.remove(layer)
        if kept in mesh.uv_layers:
            mesh.uv_layers.active = mesh.uv_layers[kept]
        if shown in mesh.uv_layers:
            mesh.uv_layers[shown].active_render = True
    del mesh[OWN_UV]


def _check(obj):
    if obj.type != "MESH" or not obj.data.polygons:
        raise ValueError(f"{obj.name} 不是网格，烘焙不了脸部阴影图")
    if obj.data.library:
        raise ValueError(f"{obj.name} 的网格来自外部文件，先本地化")
    if obj.mode == "EDIT":
        raise ValueError(f"{obj.name} 正在编辑，先回到物体模式")
    if any(m.type == "MIRROR" and m.use_axis[0] and m.show_render for m in obj.modifiers):
        raise ValueError(f"{obj.name} 是半边脸加镜像修改器，先应用镜像修改器")


def _groups(faces):
    """Which meshes make up one face: the largest leads, what lies inside its box belongs to it."""
    left = []
    for obj, slots in faces:
        triangles = _corners(obj, slots)[0]
        if len(triangles):
            left.append((obj, slots, _skin(_points(obj), triangles)))
    left.sort(
        key=lambda f: -float(np.prod(np.ptp(f[2], axis=0) + 1e-3) * abs(f[0].matrix_world.determinant()))
    )
    while left:
        main, slots, points = left.pop(0)
        frame = _frame(points)
        mine, others = [(main, slots)], []
        for other in left:
            move = np.array(main.matrix_world.inverted() @ other[0].matrix_world)
            middle = move[:3, :3] @ ((other[2].min(axis=0) + other[2].max(axis=0)) / 2) + move[:3, 3]
            inside = np.abs(middle - frame.middle) < frame.size * 0.6
            (mine.append(other[:2]) if inside.all() else others.append(other))
        left = others
        yield main, slots, frame, mine


def faces(slots):
    """The meshes of each face among (object, slots) pairs."""
    for obj, _slots in slots:
        _check(obj)
    return [[obj for obj, _ in pieces] for *_rest, pieces in _groups(slots)]


def bake(faces, eyes, v, folder):
    """Bakes every face among (object, slots) pairs. Yields its image, the UV layer and what was found."""
    for obj, _slots in faces:
        _check(obj)
    for main, slots, frame, pieces in list(_groups(faces)):
        vertex, _loop = _corners(main, slots)
        placed = _placed(_points(main), frame)
        used, inverse = np.unique(vertex, return_inverse=True)
        face = sdf_engine.FaceData(
            reference={},
            alignment={"width": float(frame.size[0]), "height": float(frame.size[2])},
            triangles=inverse.reshape(-1, 3).astype(np.int32),
            projected=placed[used][inverse.reshape(-1, 3)],
            uvs=np.zeros((len(vertex), 3, 2)),
        )
        seen = [_placed(_points(o, main), frame)[np.unique(_corners(o, s)[0])] for o, s in eyes]
        field, found = _field(face, np.concatenate(seen) if seen else None, v)
        field, size = fitted(field).astype(np.float32), v["resolution"]
        if v["uv"] == "own":
            # The inside of the margin holds the face from 0 to 1.
            large = _larger(field, (_texels(size) - MARGIN) / (1 - 2 * MARGIN))
            pixels = np.stack([large, large[:, ::-1], np.ones_like(large)], axis=2)
            layers = {obj.name: _lay_out(obj, main, frame) for obj, _ in pieces}
        else:
            pixels = _on_user_uv(pieces, main, frame, field, size, v["supersample"])
            layers = {obj.name: "" for obj, _ in pieces}
        yield _save(pixels, folder, main.name, v["format"]), layers, found
