# SPDX-License-Identifier: GPL-3.0-only
"""Snow that lies on things: where the sky is over them, thick on top, thin on slopes, none where steep."""

import random

import bpy
import numpy as np
from mathutils import Vector, noise

from ..core.ops import REGISTRY, Operation, Param, Result
from . import real_size, thick, toon_nodes

KINDS = {"薄雪": 5.0, "积雪": 16.0, "厚雪": 40.0}  # mm, where it lies deepest
UP = Vector((0, 0, 1))


def material(mm, drawn, packed=""):
    """White with blue in its depth, a rough top, and here and there a crystal that catches the light.

    packed names an attribute: where snow is pressed together it is smoother, bluer and has fewer crystals.
    """
    mat = bpy.data.materials.new("雪")
    tree = mat.node_tree
    tree.nodes.clear()
    t = toon_nodes._Tree(tree)
    m, place = t.math, t.node("ShaderNodeNewGeometry").outputs
    if drawn:
        shade = t.node("ShaderNodeSeparateXYZ", {0: place["Normal"]}).outputs[2]
        tone = t.mix(m("GREATER_THAN", shade, 0.35), (0.55, 0.68, 0.9, 1), (0.95, 0.98, 1.0, 1))
        t.node("ShaderNodeOutputMaterial", {0: t.node("ShaderNodeEmission", {0: tone, 1: 1.0}).outputs[0]})
        return mat
    at = t.vec("SCALE", place["Position"], 1 / mm)
    rough = t.node("ShaderNodeTexNoise", {"Vector": at, "Scale": 0.45, "Detail": 6.0}).outputs["Factor"]
    bump = t.node("ShaderNodeBump", {"Height": rough, "Distance": 0.9 * mm}).outputs[0]
    given = {"Base Color": (0.9, 0.94, 0.98, 1), "Roughness": 0.65, "Normal": bump, "IOR": 1.31}
    given |= {"Subsurface Weight": 1.0, "Subsurface Radius": (0.7, 0.9, 1.3), "Subsurface Scale": 5 * mm}
    body = t.node("ShaderNodeBsdfPrincipled", given).outputs[0]
    cells = t.node("ShaderNodeTexVoronoi", {"Vector": at, "Scale": 1.1}).outputs
    dot = m("LESS_THAN", cells["Distance"], 0.22)
    facet = t.vec("NORMALIZE", t.vec("SUBTRACT", cells["Color"], (0.5, 0.5, 0.5)))
    glint = t.node("ShaderNodeBsdfAnisotropic", {"Roughness": 0.12, "Normal": facet}).outputs[0]
    look = t.node("ShaderNodeMixShader", {0: m("MULTIPLY", dot, 0.5), 1: body, 2: glint}).outputs[0]
    if packed:
        hard = t.node("ShaderNodeAttribute", attribute_name=packed).outputs["Factor"]
        principled = body.node
        t.put(principled.inputs["Base Color"], t.mix(hard, (0.9, 0.94, 0.98, 1), (0.74, 0.84, 0.95, 1)))
        t.put(principled.inputs["Roughness"], m("MULTIPLY_ADD", hard, -0.2, 0.65))
        mixed = next(n for n in tree.nodes if n.type == "MIX_SHADER")
        t.put(mixed.inputs[0], m("MULTIPLY", dot, m("MULTIPLY_ADD", hard, -0.35, 0.5)))
    t.node("ShaderNodeOutputMaterial", {0: look})
    return mat


def loose(mm):
    """For lumps and flakes smaller than light goes into snow: as white, and lit through from behind."""
    mat = bpy.data.materials.new("碎雪")
    tree = mat.node_tree
    tree.nodes.clear()
    t = toon_nodes._Tree(tree)
    white = (0.93, 0.96, 1.0, 1)
    at = t.vec("SCALE", t.node("ShaderNodeNewGeometry").outputs["Position"], 1 / mm)
    grain = t.node("ShaderNodeTexNoise", {"Vector": at, "Scale": 1.7, "Detail": 4.0}).outputs["Factor"]
    bump = t.node("ShaderNodeBump", {"Height": grain, "Distance": 1.1 * mm}).outputs[0]
    front = t.node("ShaderNodeBsdfDiffuse", {"Color": white, "Normal": bump}).outputs[0]
    back = t.node("ShaderNodeBsdfTranslucent", {"Color": white}).outputs[0]
    body = t.node("ShaderNodeMixShader", {0: 0.5, 1: front, 2: back}).outputs[0]
    shine = t.node("ShaderNodeBsdfAnisotropic", {"Roughness": 0.3, "Normal": bump}).outputs[0]
    facing = t.node("ShaderNodeFresnel", {"IOR": 1.31}).outputs[0]
    look = t.node("ShaderNodeMixShader", {0: t.math("MULTIPLY", facing, 0.35), 1: body, 2: shine}).outputs[0]
    # Eevee has to be told that light gets through, or a lump stands in its own shadow and looks like gravel.
    t.node("ShaderNodeOutputMaterial", {0: look, "Thickness": 3.0 * mm})
    return mat


def settle(ground, grains, high, dice):
    corners = [[ground.points[v] for v in t] for t in ground.tris]
    whole = [(b - a).cross(c - a) for a, b, c in corners]
    # Falling straight down a steep face catches little.
    areas = np.cumsum([max(n.z, 0.0) / 2 for n in whole])
    if areas[-1] <= 0:
        return
    grain = 0.3 * high
    shift = Vector([dice.uniform(-50, 50) for _ in range(3)])
    for tri in np.searchsorted(
        areas, [dice.random() * areas[-1] for _ in range(int(min(7 * areas[-1] / grain**2, 45000)))]
    ):
        u, v = dice.random(), dice.random()
        u, v = (1 - u, 1 - v) if u + v > 1 else (u, v)
        a, b, c = corners[tri]
        hit = ground.at(a * (1 - u - v) + b * u + c * v, high)
        if hit is None:
            continue
        place, out, _ = hit
        if out.z < 0.35 or ground.tree.ray_cast(place + UP * 0.4 * high, UP)[0] is not None:
            continue
        lies = min((out.z - 0.35) / 0.4, 1.0)
        top = high * lies**0.6 * (0.8 + 0.7 * noise.noise(place / (7 * high) + shift))
        if top < 0.4 * grain and dice.random() < 0.7:
            continue
        size = grain * dice.uniform(0.75, 1.25) * min(1.0, 0.35 + top / high)
        # The deeper it lies the later the grain comes: it builds up from the ground.
        lift = max(top - size, 0.0) * dice.random() ** 0.5
        late = 0.55 * lift / (1.5 * high) + 0.15 * dice.random()
        grains.add((place, out, hit[2]), size, 0.3 * lift, late, 1.0, 0.0, False, tuple(UP * 0.7 * lift))


def _run(ctx, v):
    objects, over = thick._start(ctx, v)
    if over:
        return over
    mm, dice, made = real_size.mm(ctx, 1.0), random.Random(v["seed"]), []
    high = (v["high"] or KINDS[v["preset"]]) * mm
    stuff = material(mm, v["drawn"])
    for obj in objects:
        grains = thick._Grains(thick._Ground(ctx, obj))
        settle(grains.ground, grains, high, dice)
        if not grains.rows:
            raise ValueError(f"{obj.name} 没有朝天的面，雪放不住")
        made.append(
            thick._finish(ctx, obj, grains, f"雪·{obj.name}", 0.12 * high, 0.3, stuff, None, v["amount"]).name
        )
    return Result(True, f"{'、'.join(made)}{real_size.note(ctx, objects)}", {"objects": made})


REGISTRY.add(
    Operation(
        id="lookdev.snow",
        label="积雪",
        description="雪堆在朝天、没被挡住的地方，上面厚、斜坡薄。是真的实体，跟着物体动；多少能打关键帧，从没有堆到厚",
        params=(
            Param("objects", "str", "放在哪些物体上，逗号分隔；留空为选中的", default=""),
            Param("preset", "enum", "哪种", default="积雪", choices=tuple(KINDS)),
            Param("amount", "float", "下了多少，0 没有，1 全有", default=1.0, min=0.0, max=1.0),
            Param("high", "float", "最厚多少毫米；0 为跟着 preset", default=0.0, min=0.0, max=100000.0),
            Param("drawn", "bool", "赛璐璐画法：平涂两阶", default=False),
            *thick._REST,
        ),
        run=_run,
    )
)
