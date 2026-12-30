# SPDX-License-Identifier: GPL-3.0-only
"""How big things really are. A raindrop is 5 mm on a doll of 17 units as on a figure of 1.7.

Every effect that has a size of its own (drops, pores, threads, how far light gets into skin) asks here, in
millimetres. The scene says how many of its units a metre has: told by lookdev.real_size, else its own units.
"""

from mathutils import Vector

from ..core.ops import REGISTRY, Operation, Param, Result
from . import toon_ops

METRE = "mrelay_units_per_metre"


def metre(ctx):
    """One metre in units of this scene."""
    return ctx.scene.get(METRE) or 1.0 / max(ctx.scene.unit_settings.scale_length, 1e-9)


def mm(ctx, value):
    return value * 0.001 * metre(ctx)


def per_uv(obj, slots=None):
    """How long one side of the picture is on the object, in units of the scene; 1 without a UV."""
    mesh, uv = obj.data, obj.data.uv_layers.active
    if not uv:
        return 1.0
    mesh.calc_loop_triangles()
    real = flat = 0.0
    for tri in mesh.loop_triangles:
        if slots is not None and tri.material_index not in slots:
            continue
        a, b, c = (uv.uv[k].vector for k in tri.loops)
        flat += abs((b - a).cross(c - a)) / 2
        a, b, c = (obj.matrix_world @ mesh.vertices[k].co for k in tri.vertices)
        real += (b - a).cross(c - a).length / 2
    return (real / flat) ** 0.5 if flat > 1e-9 else 1.0


def _span(objects):
    points = [o.matrix_world @ Vector(c) for o in objects for c in o.bound_box]
    return [max(p[k] for p in points) - min(p[k] for p in points) for k in range(3)]


def note(ctx, objects):
    """A word on the size that was taken, where nobody has told it and it is an odd one for a figure."""
    if METRE in ctx.scene:
        return ""
    tall = max(_span(objects)) / metre(ctx)
    if 0.05 < tall < 2.6:
        return ""
    return f"；没设过真实比例，照场景单位它有 {tall:.3g} 米。不对的话先用 lookdev.real_size 告诉我多高"


def _run(ctx, v):
    if v["remove"]:
        ctx.scene.pop(METRE, None)
        return Result(True, "照场景自己的单位", {"units_per_metre": metre(ctx)})
    objects = toon_ops._targets(ctx, v["objects"], toon_ops.SHAPES)
    tall = _span(objects)[2]
    if tall <= 0:
        raise ValueError("选中的东西没有高度，量不出比例")
    ctx.scene[METRE] = tall / v["height"]
    said = f"{tall:.4g} 格算 {v['height']:g} 米；已经加上的效果要重做一次才会跟着变"
    return Result(True, said, {"units_per_metre": metre(ctx)})


REGISTRY.add(
    Operation(
        id="lookdev.real_size",
        label="真实比例",
        description="告诉场景选中的东西真实多高。水珠、汗珠、皮肤散射、网眼、薄膜花纹都按这个比例用真实的毫米。"
        "角色要把整个人都选上，从头到脚",
        params=(
            Param("objects", "str", "物体名，逗号分隔；留空为选中的", default=""),
            Param("height", "float", "真实多高，米", default=1.6, min=0.0001, max=100000.0),
            Param("remove", "bool", "不要了，照场景自己的单位", default=False),
        ),
        run=_run,
    )
)
