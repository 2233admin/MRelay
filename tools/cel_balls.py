"""Draws the cel test scenes again: python tools/cel_balls.py --out D:/tmp/cel

The balls and boxes of the line test, plain and in cels, with one part of the look left out at a time, and a
street at night. `--moving` renders a second of film on ones and on twos.
"""

import argparse
import sys
import tempfile
import time
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import addon_utils

NO_FILM = {"halation": 0.0, "soft": 0.0, "print": 0.0, "grain": 0.0, "weave": 0.0, "carbon": 0.0}
BARE = NO_FILM | {"round": 0.0, "trace": 0.0, "drop": 0.0}
LINES = {"pressure": "平", "outline": 2.0, "inner": 1.3, "hard": 1.3, "intersection": 1.5}
# (cel_paint, cel_stand, material_post if any); None for the toon material that was there before.
PLAIN = {"trace_width": 0.0}
CASES = {
    "原来的卡通材质": None,
    "只平涂": (PLAIN | {"simplify": 0.0}, BARE),
    "影子概括": (PLAIN | {"simplify": 0.18}, BARE),
    "加色线和投影": (PLAIN | {"simplify": 0.18}, NO_FILM),
    "后处理 80 年代电影": ({"simplify": 0.18}, None, "80 年代电影"),
    "后处理 90 年代电视": ({"simplify": 0.18}, None, "90 年代电视"),
    "后处理 吉卜力": ({"simplify": 0.18, "tones": 1}, None, "吉卜力"),
    "上胶片": ({"simplify": 0.18}, {}),
    "夕": ({"simplify": 0.18, "hour": "夕"}, {}),
    "夜": ({"simplify": 0.18, "hour": "夜"}, {}),
}
NIGHT = ("夜街", "夜街不过摄影台")
SURFACE = "材质细调"
EVERY = [*CASES, *NIGHT, SURFACE]
# What lookdev.cel_surface does, a ball each; names in <> are pictures made on the spot.
FINE = {
    "平常": {},
    "软边": {"shade_soft": 0.35, "light_soft": 0.1},
    "四级影": {"shades": "0.2=#401830,0.13=#100818"},
    "影子贴图": {"shade_map": "<格子>"},
    "明暗偏移图": {"shift_map": "<条>", "shift_amount": 0.4},
    "毛边": {"edge": 0.35, "edge_size": 0.12},
    "窗格高光": {"light_square": 1.0, "light_split_x": 0.03, "light_split_y": 0.03, "light_turn": 0.2},
    "高光挪和拉长": {"light_ratio": 3.0, "light_turn": 0.7, "light_y": 0.15, "light_x": -0.2},
    "手绘金属": {"metal": True},
    "反射图": {"mirror": 0.5, "mirror_map": "<球面>"},
    "法线图": {"bump_map": "<波>", "bump": 0.6},
    "只给高光法线图": {"light_bump_map": "<波>", "light_bump": 0.6},
}


def pictures(folder):
    y, x = np.mgrid[0:128, 0:128] / 127
    wave, one = 0.5 + 0.3 * np.sin(x * 80), np.ones_like(x)
    made = {
        "格子": np.stack([(np.floor(x * 16) + np.floor(y * 8)) % 2 * 0.5 + 0.3] * 3, -1) * (0.6, 0.3, 0.5),
        "条": np.stack([0.5 + 0.5 * np.sign(np.sin(x * 50)) * (np.abs(y - 0.5) < 0.25)] * 3, -1),
        "球面": np.stack([y, y * 0.8 + 0.1, 1 - y * 0.4], -1),
        "波": np.stack([wave, one * 0.5, one * 0.9], -1),
    }
    files = {}
    for name, colors in made.items():
        image = bpy.data.images.new(name, 128, 128)
        image.pixels.foreach_set(np.concatenate([colors, one[..., None]], -1).astype(np.float32).ravel())
        files[f"<{name}>"] = image.filepath_raw = str(folder / f"{name}.png")
        image.file_format = "PNG"
        image.save()
    return files


def surface(run, scene, out, width):
    from mrelay.lookdev import pencil_scene, toon, toon_nodes

    pencil_scene.build(scene, width)
    for obj in [o for o in scene.objects if o.type == "MESH"]:
        bpy.data.objects.remove(obj)
    run("lookdev.toon_light", azimuth=0.95, elevation=0.5)
    with tempfile.TemporaryDirectory() as folder:
        files = pictures(Path(folder).resolve())
        for k, (name, how) in enumerate(FINE.items()):
            at = ((k % 4 - 1.5) * 3.3, 0, (1 - k // 4) * 2.3)
            bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=1.0, location=at)
            bpy.ops.object.shade_smooth()
            ball, mat = bpy.context.object, bpy.data.materials.new(name)
            ball.name = name
            color = toon.linear("#9AA6B4" if name == "手绘金属" else "#D8703C")
            mat.node_tree.nodes["Principled BSDF"].inputs[
                "Base Color"
            ].default_value = toon_nodes.scene_color(color)
            ball.data.materials.append(mat)
            run("lookdev.cel_paint", objects=name, deep_start=0.25)
            run("lookdev.cel_surface", objects=name, **{k: files.get(v, v) for k, v in how.items()})
        run("lookdev.pencil_lines", **LINES)
        shoot(scene, out, SURFACE)


def balls(run, scene, out, width, wanted):
    from mrelay.lookdev import pencil_scene

    names = ",".join(o.name for o in pencil_scene.build(scene, width))
    run("lookdev.toon_light")
    run("lookdev.toon_apply", objects=names, style="cel", outline=0.0)
    run("lookdev.pencil_lines", **LINES)
    for name in wanted:
        if CASES[name] is None:
            shoot(scene, out, name)
            continue
        paint, stand, *finish = CASES[name]
        run("lookdev.cel_paint", objects=names, **paint)
        for preset in finish:
            run("lookdev.material_post", objects=names, preset=preset)
        if stand is not None:
            run("lookdev.cel_stand", **stand)
        shoot(scene, out, name)
        run("lookdev.cel_stand", remove=True)
        run("lookdev.cel_paint", objects=names, remove=True)


def night(run, scene, out, width, wanted, moving):
    from mrelay.lookdev import cel_scene

    drawn = cel_scene.dress(run, *cel_scene.build(scene, width))
    if "夜街不过摄影台" in wanted:
        shoot(scene, out, "夜街不过摄影台")
    run("lookdev.cel_stand", ground_paint=1.0)
    if "夜街" in wanted:
        shoot(scene, out, "夜街")
    if moving:
        cel_scene.animate(scene, drawn)
        for step, name in ((1, "每帧"), (2, "一拍二")):
            run("lookdev.cel_timing", step=step)
            for frame in range(scene.frame_start, scene.frame_end + 1):
                scene.frame_set(frame)
                shoot(scene, out, f"{name}_{frame:03d}")


def shoot(scene, out, name):
    start = time.time()
    scene.render.filepath = str((out / f"{name}.png").resolve())
    bpy.ops.render.render(write_still=True)
    print(f"{name}: {time.time() - start:.1f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", nargs="*", choices=EVERY, default=EVERY)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--moving", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    def fresh():
        bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
        return bpy.context.scene

    fresh()
    if addon_utils.enable("mrelay", default_set=True) is None:
        raise SystemExit("mrelay 没有启用，看上面的报错")
    bpy.context.preferences.addons["mrelay"].preferences.project_root = str(args.out.resolve())
    from mrelay.core.ops import REGISTRY

    def run(op, **params):
        result = REGISTRY.invoke(op, params, bpy.context, actor="human")
        if not result.ok:
            raise SystemExit(f"{op}: {result.message}")
        return result.outputs

    if wanted := [name for name in args.case if name in CASES]:
        balls(run, bpy.context.scene, args.out, args.width, wanted)
    if SURFACE in args.case:
        surface(run, fresh(), args.out, args.width)
    if args.moving or set(args.case) & set(NIGHT):
        night(run, fresh(), args.out, args.width, args.case, args.moving)


if __name__ == "__main__":
    main()
