# SPDX-License-Identifier: GPL-3.0-only
"""One ball for each toon material there is, under one light and one camera, labelled with how to call it.

python evals/lookdev/balls.py --out D:/tmp/look
"""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import bpy  # noqa: E402
import addon_utils  # noqa: E402

addon_utils.enable("mrelay", default_set=True)
from mrelay.core.ops import REGISTRY  # noqa: E402
from mrelay.lookdev import toon, toon_balls, toon_nodes  # noqa: E402

PART_NAMES = dict(zip(toon.PARTS, ("皮肤", "脸", "头发", "布料", "金属", "眼睛", "眉睫"), strict=True))
METAL_NAMES = dict(
    zip(toon.METALS, ("金", "银", "铜", "镀铬", "拉丝钢", "黑铁", "旧青铜", "烧蓝钛", "金属漆"), strict=True)
)
CELL_W, CELL_H = 3.4, 4.5


def run(op, **values):
    result = REGISTRY.invoke("lookdev." + op, values, bpy.context, actor="human")
    if not result.ok:
        raise SystemExit(f"{op}: {result.message}")


def rows():
    """Row title and, for each ball, its name, the line that calls it, the part to colour it and the calls."""
    for style, title in (("cel", "赛璐璐"), ("pbr", "NPR+PBR")):
        yield (
            f"{title}  toon_apply style={style}",
            [
                (
                    PART_NAMES[p],
                    f"part={p}",
                    p,
                    [("toon_apply", {"part": p, "style": style, "outline": 6.0})],
                )
                for p in toon.PARTS
            ],
        )
    yield (
        "金属  toon_metal_kind",
        [(METAL_NAMES[k], f"kind={k}", "metal", [("toon_metal_kind", {"kind": k})]) for k in toon.METALS],
    )
    yield (
        "另外两种材质",
        [
            ("赛璐璐上色", "cel_paint", "cloth", [("cel_paint", {})]),
            ("色阶材质", "pencil_material", "cloth", [("pencil_material", {})]),
        ],
    )


def text(scene, ink, body, at, size, align="CENTER"):
    curve = bpy.data.curves.new("label", "FONT")
    curve.body, curve.size, curve.align_x = body, size, align
    curve.materials.append(ink)
    obj = bpy.data.objects.new("label", curve)
    obj.location, obj.rotation_euler = (at[0], 0, at[1]), (math.pi / 2, 0, 0)
    scene.collection.objects.link(obj)


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    addon_utils.enable("mrelay", default_set=True)
    scene = bpy.context.scene
    ink = bpy.data.materials.new("ink")
    ink.node_tree.nodes.clear()
    glow = ink.node_tree.nodes.new("ShaderNodeEmission")
    glow.inputs["Color"].default_value = (0.02, 0.02, 0.02, 1)
    out = ink.node_tree.nodes.new("ShaderNodeOutputMaterial")
    ink.node_tree.links.new(glow.outputs[0], out.inputs["Surface"])
    run("toon_light", azimuth=0.6, elevation=0.6, background="#C9CEDA")
    table = list(rows())
    columns = max(len(balls) for _, balls in table)
    for y, (title, balls) in enumerate(table):
        top = -y * CELL_H
        text(scene, ink, title, (-CELL_W / 2 + 0.3, top + 1.55), 0.45, "LEFT")
        for x, (name, call, part, calls) in enumerate(balls):
            obj_name = f"ball.{y}.{x}"
            source = toon_balls.presets()[part]
            toon_balls._ball(scene, obj_name, source, (x * CELL_W, 0, top))
            for op, values in calls:
                run(op, objects=obj_name, **values)
            text(scene, ink, name, (x * CELL_W, top - 1.55), 0.46)
            text(scene, ink, call, (x * CELL_W, top - 2.05), 0.3)
    above, below = 2.2, 2.4  # room over the first row and under the last
    wide, tall = columns * CELL_W, (len(table) - 1) * CELL_H + above + below
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    camera.data.type, camera.data.ortho_scale = "ORTHO", max(wide, tall)
    camera.location = ((columns - 1) * CELL_W / 2, -50, above - tall / 2)
    camera.rotation_euler = (math.pi / 2, 0, 0)
    scene.collection.objects.link(camera)
    scene.camera = camera
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = toon_nodes.scene_color(
        toon.linear("#C9CEDA")
    )
    scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform, scene.view_settings.look = "Standard", "None"
    scene.eevee.use_raytracing, scene.eevee.taa_render_samples = True, 64
    scene.render.resolution_x, scene.render.resolution_y = round(wide * 80), round(tall * 80)
    return scene


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out", type=Path, default=Path("D:/tmp/look"))
    out = args.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    scene = build()
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(out / "材质球总览.png")
    bpy.ops.render.render(write_still=True)
    print(scene.render.filepath)


if __name__ == "__main__":
    main()
