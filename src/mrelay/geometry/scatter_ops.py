# Ported from InfHeartOS src/scatter_tool/op.py
# SPDX-License-Identifier: GPL-3.0-only
"""Scatter brush stamps, erase, replace, apply, clear and source weights as registry operations.

Copies go into the scatter collection (marked ``mrelay_scatter``), so Clear removes them and Apply
makes them permanent. The brush (``scatter_brush.py``) stamps through the same ``Stamper``.
"""

from __future__ import annotations

import random

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.interpolate import poly_3d_calc

from ..core.ops import REGISTRY, Operation, Param, Result
from . import brush

COLLECTION_NAME = "MRelay 散布"
COLLECTION_ID = "mrelay_scatter"
# Objects a brush can scatter: copies of these work, INSTANCE shares their data.
SOURCE_TYPES = {
    "MESH",
    "CURVE",
    "SURFACE",
    "FONT",
    "META",
    "EMPTY",
    "LIGHT",
    "LIGHT_PROBE",
    "VOLUME",
    "GREASEPENCIL",
    "CURVES",
}


def find_scatter_collection():
    for coll in bpy.data.collections:
        if coll.get(COLLECTION_ID):
            return coll
    return None


def scatter_collection(context):
    """The scatter collection, made and linked into the scene when missing."""
    coll = find_scatter_collection()
    if coll is None:
        coll = bpy.data.collections.new(COLLECTION_NAME)
        coll[COLLECTION_ID] = True
    if coll not in context.scene.collection.children_recursive:
        context.scene.collection.children.link(coll)
    return coll


def sources_of(context) -> list[bpy.types.Object]:
    return [o for o in context.selected_objects if o.type in SOURCE_TYPES]


class Stamper:
    """One stroke's state: sources, the surface, the spacing grid and what it created."""

    def __init__(self, context, settings: brush.BrushSettings, sources, rng: random.Random, *, mask=None):
        self.context = context
        self.s = settings
        self.sources = list(sources)
        self.weights = [max(0.0, getattr(o, "mrelay_scatter_weight", 1.0)) for o in self.sources]
        self.rng = rng
        self.skip = {o.name for o in self.sources}
        self.collection = scatter_collection(context)
        if not settings.use_stacking:
            self.skip |= {o.name for o in self.collection.objects}
        dims = [tuple(o.dimensions) for o in self.sources]
        self.grid = brush.SpacingGrid(brush.grid_cell(settings, dims))
        self.created: list[bpy.types.Object] = []
        self.bvh = None
        self.mask = mask
        self.target = None
        self.eval_target = None
        self.eval_mesh = None
        self.matrix = None
        self.inverse = None

    def setup_target(self, target) -> None:
        """Ray cast the stroke's own surface: a BVH of its evaluated mesh, or the mesh itself for UV masks."""
        graph = self.context.evaluated_depsgraph_get()
        self.release()
        self.target = target
        evaluated = target.evaluated_get(graph)
        if self.mask is not None:
            self.eval_target = evaluated
            self.eval_mesh = evaluated.to_mesh()
            self.matrix = evaluated.matrix_world.copy()
            self.inverse = self.matrix.inverted_safe()
            return
        mesh = evaluated.to_mesh()
        try:
            matrix = evaluated.matrix_world
            verts = [matrix @ v.co for v in mesh.vertices]
            polys = [tuple(p.vertices) for p in mesh.polygons]
            self.bvh = BVHTree.FromPolygons(verts, polys) if polys else None
        finally:
            evaluated.to_mesh_clear()

    def release(self) -> None:
        if self.eval_target is not None and self.eval_mesh is not None:
            self.eval_target.to_mesh_clear()
        self.eval_target = self.eval_mesh = self.bvh = None

    def cast(self, origin: Vector, direction: Vector):
        """(location, normal, local location or None, face index or None) on the stroke's surface."""
        if self.s.use_stacking:
            return self.cast_scene(origin, direction)
        if self.eval_mesh is not None:
            local_origin = self.inverse @ origin
            local_dir = (self.inverse.to_3x3() @ direction).normalized()
            ok, loc, nor, idx = self.eval_target.ray_cast(local_origin, local_dir)
            if not ok:
                return None
            normal = (self.matrix.to_3x3().inverted_safe().transposed() @ nor).normalized()
            return self.matrix @ loc, normal, loc, idx
        if self.bvh is not None:
            loc, nor, idx, _dist = self.bvh.ray_cast(origin, direction)
            if loc is None:
                return None
            return loc, nor.normalized(), None, idx
        return None

    def cast_scene(self, origin: Vector, direction: Vector):
        """Stacking: the whole scene, scattered copies included, skipping the sources."""
        graph = self.context.evaluated_depsgraph_get()
        direction = direction.normalized()
        start = origin.copy()
        for _ in range(8):
            hit, location, normal, _i, obj, _m = self.context.scene.ray_cast(graph, start, direction)
            if not hit:
                return None
            if obj is None or obj.name not in {o.name for o in self.sources}:
                return location, normal.normalized(), None, None
            start = location + direction * 1e-4
        return None

    def sample_mask(self, face: int, local: Vector) -> float:
        pixels, width, height, invert = self.mask
        mesh = self.eval_mesh
        uv_layer = mesh.uv_layers.active
        if uv_layer is None:
            return 1.0
        poly = mesh.polygons[face]
        coords = [mesh.vertices[mesh.loops[li].vertex_index].co for li in poly.loop_indices]
        uvs = [uv_layer.data[li].uv for li in poly.loop_indices]
        weights = poly_3d_calc(coords, local)
        u = sum(w * uv.x for w, uv in zip(weights, uvs, strict=True))
        v = sum(w * uv.y for w, uv in zip(weights, uvs, strict=True))
        return brush.mask_value(pixels, width, height, u, v, invert=invert)

    def stamp(self, center: Vector, normal: Vector, pressure: float = 1.0) -> int:
        """Scatter around ``center`` on the surface facing ``normal``; returns how many copies it placed."""
        s, rng = self.s, self.rng
        radius = brush.effective_radius(s, pressure, rng)
        density = brush.stamp_density(s, pressure, rng)
        target = brush.stamp_target(density, radius, pressure_density=s.use_pressure_density)
        if target == 0:
            return 0
        placed = 0
        center_t, normal_t = tuple(center), tuple(normal)
        for _ in range(brush.stamp_attempts(target, s)):
            if placed >= target:
                break
            candidate = Vector(brush.disk_sample(center_t, normal_t, radius, rng))
            found = self.cast(candidate + normal * (radius + 0.001), -normal)
            if found is None:
                if s.limit_to_surface:
                    continue
                loc, nor, local, face = candidate, normal, None, None
            else:
                loc, nor, local, face = found
            if not brush.passes_filters(s, tuple(loc), tuple(nor)):
                continue
            if (
                self.mask is not None
                and face is not None
                and local is not None
                and rng.random() > self.sample_mask(face, local)
            ):
                continue
            src = self.sources[brush.pick_weighted(self.weights, rng)]
            scale = brush.random_scale(s, pressure, rng)
            if not self.grid.accept(tuple(loc), brush.instance_radius(tuple(src.dimensions), scale), s, rng):
                continue
            self.create(src, scale, loc, nor)
            placed += 1
        return placed

    def create(self, src, scale, loc: Vector, normal: Vector):
        copy = src.copy()
        if self.s.duplicate == "COPY" and src.data is not None:
            copy.data = src.data.copy()
        self.collection.objects.link(copy)
        rotation = Matrix(brush.instance_rotation(self.s, tuple(normal), self.rng)).to_4x4()
        base = src.matrix_world.to_scale()
        final = Vector((base.x * scale[0], base.y * scale[1], base.z * scale[2]))
        offset = normal * brush.height(self.s, self.rng)
        copy.matrix_world = Matrix.Translation(loc + offset) @ rotation @ Matrix.Diagonal(final.to_4d())
        copy.select_set(False)
        self.created.append(copy)
        return copy


def erase(center: Vector, radius: float) -> int:
    coll = find_scatter_collection()
    if coll is None:
        return 0
    count = 0
    for obj in list(coll.objects):
        if (obj.matrix_world.translation - center).length <= radius:
            bpy.data.objects.remove(obj, do_unlink=True)
            count += 1
    return count


def replace(context, center: Vector, radius: float, settings, sources, rng, done: set) -> int:
    """Swap each scattered copy under the brush once for a weighted random source, in place."""
    coll = find_scatter_collection()
    if coll is None or not sources:
        return 0
    weights = [max(0.0, getattr(o, "mrelay_scatter_weight", 1.0)) for o in sources]
    count = 0
    for obj in list(coll.objects):
        if obj.name in done or obj in sources or (obj.matrix_world.translation - center).length > radius:
            continue
        src = sources[brush.pick_weighted(weights, rng)]
        location, rotation, _scale = obj.matrix_world.decompose()
        copy = src.copy()
        if settings.duplicate == "COPY" and src.data is not None:
            copy.data = src.data.copy()
        coll.objects.link(copy)
        factor = brush.random_scale(settings, 1.0, rng)
        base = src.matrix_world.to_scale()
        copy.matrix_world = Matrix.LocRotScale(
            location, rotation, Vector((base.x * factor[0], base.y * factor[1], base.z * factor[2]))
        )
        copy.select_set(False)
        done.add(copy.name)
        bpy.data.objects.remove(obj, do_unlink=True)
        count += 1
    return count


def read_mask(settings_rna):
    """The density mask's pixels, or None when off or unreadable."""
    image = settings_rna.mask_image if settings_rna.use_mask else None
    if image is None:
        return None
    width, height = image.size[0], image.size[1]
    if width <= 0 or height <= 0:
        return None
    pixels = [0.0] * (width * height * 4)
    image.pixels.foreach_get(pixels)
    return pixels, width, height, settings_rna.mask_invert


def first_surface(context, center: Vector, skip: set):
    """The surface under ``center`` (cast down from above it), skipping sources and scattered copies."""
    graph = context.evaluated_depsgraph_get()
    direction = Vector((0.0, 0.0, -1.0))
    start = center + Vector((0.0, 0.0, 1.0))
    for _ in range(16):
        hit, location, normal, _i, obj, _m = context.scene.ray_cast(graph, start, direction)
        if not hit:
            return None
        if obj is not None and obj.name not in skip:
            return location, normal.normalized(), obj
        start = location + direction * 1e-4
    return None


def _settings(context, values) -> brush.BrushSettings:
    settings = brush.BrushSettings.from_object(context.scene.mrelay_scatter)
    settings.radius = values["radius"]
    settings.density = values["density"]
    settings.use_random_radius = settings.use_pressure_radius = False
    settings.use_random_density = settings.use_pressure_density = settings.use_pressure_scale = False
    return settings


def _stamp(context, values):
    if context.mode != "OBJECT":
        raise ValueError("请在物体模式下使用")
    sources = sources_of(context)
    if not sources:
        raise ValueError("没有散布源：先选中要散布的物体")
    settings = _settings(context, values)
    rng = random.Random(values["seed"])
    stamper = Stamper(context, settings, sources, rng, mask=read_mask(context.scene.mrelay_scatter))
    center = Vector((values["x"], values["y"], values["z"]))
    found = first_surface(context, center, stamper.skip)
    if found is None:
        raise ValueError("该位置下方没有表面")
    location, normal, target = found
    stamper.setup_target(target)
    try:
        count = stamper.stamp(location, normal)
    finally:
        stamper.release()
    return Result(True, f"已散布 {count} 个到「{target.name}」", {"count": count, "surface": target.name})


def _erase(context, values):
    count = erase(Vector((values["x"], values["y"], values["z"])), values["radius"])
    return Result(True, f"已擦除 {count} 个散布物体", {"count": count})


def _replace(context, values):
    sources = sources_of(context)
    if not sources:
        raise ValueError("没有散布源：先选中要替换成的物体")
    settings = brush.BrushSettings.from_object(context.scene.mrelay_scatter)
    center = Vector((values["x"], values["y"], values["z"]))
    count = replace(
        context, center, values["radius"], settings, sources, random.Random(values["seed"]), set()
    )
    return Result(True, f"已替换 {count} 个散布物体", {"count": count})


def _clear(context, values):
    coll = find_scatter_collection()
    if coll is None or not coll.objects:
        raise ValueError("散布集合是空的")
    count = 0
    for obj in list(coll.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
        count += 1
    return Result(True, f"已移除 {count} 个散布物体", {"count": count})


def _apply(context, values):
    coll = find_scatter_collection()
    if coll is None or not coll.objects:
        raise ValueError("散布集合是空的")
    target = context.scene.collection
    count = 0
    for obj in list(coll.objects):
        if obj.name not in target.objects:
            target.objects.link(obj)
        coll.objects.unlink(obj)
        count += 1
    return Result(True, f"已应用 {count} 个散布物体", {"count": count})


def _weights(context, values):
    rng = random.Random(values["seed"])
    count = 0
    for obj in sources_of(context):
        obj.mrelay_scatter_weight = round(rng.uniform(0.1, 2.0), 2)
        count += 1
    if not count:
        raise ValueError("请先选中散布源")
    return Result(True, f"已随机 {count} 个散布源的权重", {"count": count})


_POINT = dict(min=-1e6, max=1e6, subtype="DISTANCE")
_CENTER = (
    Param("x", "float", "中心 X", default=0.0, **_POINT),
    Param("y", "float", "中心 Y", default=0.0, **_POINT),
    Param("z", "float", "中心 Z", default=0.0, **_POINT),
)
_RADIUS = Param("radius", "float", "半径", default=1.0, min=0.001, max=1e3, subtype="DISTANCE")
_SEED = Param("seed", "int", "随机种子", default=1, min=0, max=2**31 - 1)

for op in (
    Operation(
        id="geometry.scatter_stamp",
        label="散布笔刷落笔",
        description="以选中物体为散布源，在中心点下方的表面按半径与密度落一笔；其余设置取散布工具当前设置",
        params=(
            *_CENTER,
            _RADIUS,
            Param("density", "float", "密度（每平方单位）", default=5.0, min=0.01, max=1e3),
            _SEED,
        ),
        run=_stamp,
    ),
    Operation(
        id="geometry.scatter_erase",
        label="擦除散布",
        description="删除散布集合中位于中心点半径内的副本",
        params=(*_CENTER, _RADIUS),
        run=_erase,
    ),
    Operation(
        id="geometry.scatter_replace",
        label="替换已散布的物体",
        description="把半径内的散布副本按权重随机替换为选中的散布源，保留位置和朝向",
        params=(*_CENTER, _RADIUS, _SEED),
        run=_replace,
    ),
    Operation(
        id="geometry.scatter_apply",
        label="应用散布",
        description="把散布集合中的副本移出集合，成为永久物体",
        run=_apply,
    ),
    Operation(
        id="geometry.scatter_clear",
        label="清除散布",
        description="删除散布集合中的全部副本",
        run=_clear,
        effect="destructive",
    ),
    Operation(
        id="geometry.scatter_weights",
        label="随机权重",
        description="为选中的散布源随机设置散布权重（0.1–2.0）",
        params=(_SEED,),
        run=_weights,
    ),
):
    REGISTRY.add(op)
