"""Pictures in depth on a flat sheet: python tools/eye_shots.py --out D:/tmp/eyes [--only 对照|动画]

`对照`: five plain shapes at five depths, a painted eye, and the same eye without depth, each seen from
the left, the front, the right, above and below. `动画`: both turn to and fro while the lights swim.
"""

import argparse
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import addon_utils

FPS = 24
SIDES = ((-0.6, 0), (-0.3, 0), (0, 0), (0.3, 0), (0.6, 0), (0, 0.45), (0, -0.45))


def shapes():
    """Triangle, square, ring, cross and disc, each on a clear picture, on an orange plate."""
    y, x = np.mgrid[0:256, 0:256] / 255 - 0.5
    square = np.maximum(np.abs(x), np.abs(y))
    made = {
        "盘": (("#FF9040"), ((np.abs(x) / 0.36) ** 2.6 + (np.abs(y) / 0.46) ** 2.6) < 1),
        "三角": ("#5A2A10", (y > -0.12) & (y < 0.16 - 2 * np.abs(x))),
        "方": ("#8A7A68", (square < 0.12) & (square > 0.06)),
        "环": ("#B0A088", np.abs(np.hypot(x, y) - 0.1) < 0.03),
        "十字": ("#D8C8A8", (np.minimum(np.abs(x), np.abs(y)) < 0.03) & (square < 0.13)),
        "圆": ("#FFF4DC", np.hypot(x, y) < 0.07),
    }
    for name, (color, there) in made.items():
        rgb = [int(color[k : k + 2], 16) / 255 for k in (1, 3, 5)]
        pixels = np.dstack([np.broadcast_to(c, x.shape) for c in rgb] + [there]).astype(np.float32)
        image = bpy.data.images.new(name, 256, 256, alpha=True)
        image.alpha_mode = "CHANNEL_PACKED"
        image.pixels.foreach_set(pixels.ravel())
        image.pack()
    return "盘=0; 三角=0.4; 方=0.25; 环=0.12; 十字=-0.1; 圆=-0.22"


def sheet(name, at, size=2.0):
    bpy.ops.mesh.primitive_plane_add(size=size, location=at, rotation=(math.pi / 2, 0, 0))
    obj = bpy.context.object
    obj.name = name
    return obj


def stage(high, wide, scale):
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    scene = bpy.context.scene
    scene.world = bpy.data.worlds.new("世界")
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.12, 0.12, 0.13, 1)
    scene.render.engine, scene.view_settings.view_transform = "BLENDER_EEVEE", "Standard"
    scene.render.resolution_x, scene.render.resolution_y = wide, high
    scene.render.fps, scene.eevee.taa_render_samples = FPS, 16
    camera = bpy.data.objects.new("相机", bpy.data.cameras.new("相机"))
    camera.data.type, camera.data.ortho_scale = "ORTHO", scale
    camera.location, camera.rotation_euler = (0, -20, 0), (math.pi / 2, 0, 0)
    scene.collection.objects.link(camera)
    scene.camera = camera
    sun = bpy.data.objects.new("太阳", bpy.data.lights.new("太阳", "SUN"))
    sun.rotation_euler, sun.data.energy = (math.pi / 2, 0, 0), 4.0
    scene.collection.objects.link(sun)
    return scene


def shot(scene, file):
    scene.render.filepath = str(file)
    bpy.ops.render.render(write_still=True)


def compare(run, out):
    scene = stage(660, 1540, 15.4)
    plan = shapes()
    for k, (side, up) in enumerate(SIDES):
        for row, name in enumerate(("图形", "眼睛", "平的")):
            obj = sheet(f"{name}{k + 1}", ((k - 3) * 2.2, 0, (1 - row) * 2.2))
            obj.rotation_euler = (math.pi / 2 + up, 0, side)
    every = {n: ",".join(f"{n}{k + 1}" for k in range(len(SIDES))) for n in ("图形", "眼睛", "平的")}
    run("lookdev.eye_parallax", objects=every["图形"], layers=plan)
    run("lookdev.eye_parallax", objects=every["眼睛"])
    run("lookdev.eye_parallax", objects=every["平的"], depth=0.0)
    shot(scene, out / "对照.png")


def move(run, out):
    scene = stage(540, 960, 7.0)
    scene.frame_end = 96
    plan = shapes()
    left, right = sheet("图形", (-1.75, 0, 0), 3.0), sheet("眼睛", (1.75, 0, 0), 3.0)
    run("lookdev.eye_parallax", objects="图形", layers=plan)
    run("lookdev.eye_parallax", objects="眼睛", color="#3D7FD6", sway=0.012)
    folder = out / "动画"
    folder.mkdir(parents=True, exist_ok=True)
    for frame in range(1, 97):
        scene.frame_set(frame)
        turn = 2 * math.pi * (frame - 1) / 96
        for obj in (left, right):
            obj.rotation_euler = (math.pi / 2 + 0.3 * math.sin(2 * turn), 0, 0.65 * math.sin(turn))
        shot(scene, folder / f"{frame:04d}.png")
    if shutil.which("ffmpeg"):
        frames = ["-framerate", str(FPS), "-i", str(folder / "%04d.png")]
        code = ["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p"]
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", *frames, *code, str(out / "眼睛.mp4")], check=True
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", choices=("对照", "动画"))
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    addon_utils.enable("mrelay", default_set=True)
    from mrelay.core.ops import REGISTRY

    def run(op, **how):
        result = REGISTRY.invoke(op, how, bpy.context, actor="human")
        if not result.ok:
            raise SystemExit(f"{op}: {result.message}")

    for name, make in (("对照", compare), ("动画", move)):
        if args.only in (None, name):
            start = time.time()
            make(run, out)
            print(f"{name}: {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
