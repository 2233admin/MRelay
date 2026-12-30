"""Photography on simple shapes: python tools/photo_shots.py --out D:/tmp/photo [--only 对照|移焦|冲击|水下]

`对照`: one frame, sixteen ways, from left to right and down: as it is, 亮暗渐变, 柔光, 透过光 / 十字星芒,
波浪玻璃, 前面虚, 后面虚 / 色散, 胶片, 夕阳, 夜 / 回忆, 水下, 冲击, 画纸加夕阳.
The others are cuts of three seconds. Everything is made of balls, boxes and cards.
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

FPS = 12
CARDS = (
    {},
    {"para_light": 0.7, "para_dark": 0.7},
    {"diffusion": 0.8},
    {"glow": 1.0},
    {"cross": 0.8, "glow": 0.3},
    {"wave": 10.0, "wave_from": 13.0},
    {"defocus": 14.0, "focus": "塔2"},
    {"defocus": 14.0, "focus": "球"},
    {"split": 7.0},
    {"preset": "胶片"},
    {"preset": "夕阳"},
    {"preset": "夜"},
    {"preset": "回忆"},
    {"preset": "水下"},
    {"preset": "冲击"},
    {"preset": "夕阳", "paper": "水彩"},
)


def shape(name, make, color, at, **how):
    from mrelay.lookdev import toon, toon_nodes

    getattr(bpy.ops.mesh, f"primitive_{make}_add")(location=at, **how)
    obj, mat = bpy.context.object, bpy.data.materials.new(name)
    if make == "uv_sphere":
        bpy.ops.object.shade_smooth()
    obj.name = name
    paint = mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"]
    paint.default_value = toon_nodes.scene_color(toon.linear(color))
    obj.data.materials.append(mat)
    return obj


def lamp(name, at, color, strong=5.0, radius=0.22):
    obj = shape(name, "uv_sphere", color, at, radius=radius, segments=32, ring_count=16)
    mat = obj.active_material
    glow = mat.node_tree.nodes["Principled BSDF"].inputs
    glow["Emission Color"].default_value = glow["Base Color"].default_value
    glow["Emission Strength"].default_value = strong
    return obj


def key(obj, frame, **values):
    for path, value in values.items():
        setattr(obj, path, value)
        obj.keyframe_insert(path, frame=frame)


def street(run):
    """A ball and a box in front, towers with lamps behind, a wall of sky."""
    scene = bpy.context.scene
    data = bpy.data.cameras.new("相机")
    data.lens = 50
    camera = bpy.data.objects.new("相机", data)
    camera.location, camera.rotation_euler = (0, -10, 1.9), (math.radians(88), 0, 0)
    scene.collection.objects.link(camera)
    scene.camera = camera
    shape("地", "plane", "#8C8577", (0, 10, 0), size=60)
    sky = shape("天", "plane", "#8FB4CF", (0, 34, 10), size=70, rotation=(math.pi / 2, 0, 0))
    shape("球", "uv_sphere", "#D8703C", (-1.3, -1.2, 0.9), radius=0.9, segments=96, ring_count=48)
    shape("箱", "cube", "#4E7F8C", (1.1, 0.4, 0.55), size=1.1, rotation=(0, 0, 0.5))
    towers = ((-6.5, 12, 6.0), (-3.0, 15, 8.0), (1.0, 13, 5.0), (4.0, 16, 9.0), (7.0, 12, 5.5))
    for k, (x, y, high) in enumerate(towers):
        tower = shape(f"塔{k + 1}", "cube", ("#B7A58C", "#94A0A6")[k % 2], (x, y, high / 2), size=1.0)
        tower.scale = (2.2, 2.2, high)
        lamp(f"灯{k + 1}", (x, y - 1.3, high * 0.62), ("#FFC46A", "#7FE0FF")[k % 2])
    run("lookdev.toon_light", azimuth=0.8, elevation=0.7)
    drawn = [o.name for o in scene.objects if o.type == "MESH" and o not in (sky,) and "灯" not in o.name]
    names = ",".join(drawn)
    run("lookdev.cel_paint", objects=names)
    ink(run)


def ink(run):
    names = ",".join(o.name for o in bpy.context.scene.objects if o.name[0] in "地球箱塔")
    run("lookdev.pencil_lines", name="线", objects=names, outline=2.2, inner=1.6, hard=1.4, color="#2A2230")


def compare(run, out):
    scene = bpy.context.scene
    street(run)
    scene.frame_set(5)
    wide, high = scene.render.resolution_x, scene.render.resolution_y
    sheet = np.ones((4 * high, 4 * wide, 4), np.float32)
    for k, how in enumerate(CARDS):
        paper = how.get("paper")
        run("lookdev.photography", remove=True)
        if paper:
            run("lookdev.pencil_paint", style=paper)
        if how := {a: b for a, b in how.items() if a != "paper"}:
            run("lookdev.photography", **how)
        scene.render.filepath = str(out / f"对照-{k + 1:02d}.png")
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(scene.render.filepath)
        pixels = np.empty(wide * high * 4, np.float32)
        image.pixels.foreach_get(pixels)
        row, column = 3 - k // 4, k % 4
        spot = np.s_[row * high : (row + 1) * high, column * wide : (column + 1) * wide]
        sheet[spot] = pixels.reshape(high, wide, 4)
    whole = bpy.data.images.new("对照", 4 * wide, 4 * high)
    whole.pixels.foreach_set(sheet.ravel())
    whole.filepath_raw, whole.file_format = str(out / "对照.png"), "PNG"
    whole.save()


def pull(run):
    """The focus goes from the ball to the lamps, which open into soft discs and close again."""
    street(run)
    how = {"focus": "球", "focus_to": "塔2", "focus_start": 10, "focus_end": 24}
    run("lookdev.photography", preset="夕阳", defocus=24.0, glow=0.6, **how, fade_in=6)


def hit(run):
    """The ball drops, and the camera jumps when it lands."""
    street(run)
    ball = bpy.data.objects["球"]
    for frame in range(1, 37):
        fall = max(0.0, 1 - max(0, frame - 4) / 6)
        high = 0.9 + 5.5 * (fall if frame <= 4 else 1 - (1 - fall) ** 2)
        flat = {10: 0.72, 11: 0.84, 12: 1.08}.get(frame, 1.0)
        key(ball, frame, location=(-1.3, -1.2, high * flat), scale=(flat**-0.5, flat**-0.5, flat))
    how = {"shake_start": 10, "shake_frames": 14, "shake_way": "上下", "flicker": 0.0}
    run("lookdev.photography", preset="冲击", shake=14.0, **how, fade_out=6, fade_color="#FFFFFF")


def eye(name):
    """A round jewel with painted lights, as in the eye of a drawn face."""
    y, x = np.mgrid[0:256, 0:256] / 255 * 2 - 1
    out, tone = np.hypot(x, y), np.clip((y + 1) / 2, 0, 1)[..., None]
    color = (1 - tone) * (0.35, 0.85, 0.9) + tone * (0.03, 0.1, 0.35)
    color[np.hypot(x, y * 0.9) < 0.3] = (0.01, 0.02, 0.1)
    for a, b, r in ((-0.35, 0.42, 0.24), (0.38, -0.4, 0.12), (0.15, -0.6, 0.06)):
        color[np.hypot(x - a, y - b) < r] = (1, 1, 1)
    color[out > 0.86] = (0.01, 0.01, 0.04)
    image = bpy.data.images.new(name, 256, 256)
    image.pixels.foreach_set(np.dstack([color, np.ones_like(x)]).astype(np.float32).ravel())
    image.pack()
    return image


def under(run):
    """Under water: the far things ripple, and the painted lights of a jewel swim."""
    street(run)
    shape("珠", "circle", "#FFFFFF", (0.2, -2.4, 2.2), radius=0.8, vertices=96, fill_type="NGON")
    jewel = bpy.context.object
    jewel.rotation_euler, jewel.visible_shadow = (math.pi / 2, 0, 0), False
    ink(run)  # again, for the jewel hides some of the lines
    spots = jewel.data.uv_layers.active or jewel.data.uv_layers.new()
    for loop in jewel.data.loops:
        x, y, _ = jewel.data.vertices[loop.vertex_index].co
        spots.data[loop.index].uv = (x / 1.6 + 0.5, y / 1.6 + 0.5)
    tree = jewel.active_material.node_tree
    tree.nodes.clear()
    picture, glow = tree.nodes.new("ShaderNodeTexImage"), tree.nodes.new("ShaderNodeEmission")
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    picture.image = eye("珠光")
    tree.links.new(picture.outputs[0], glow.inputs[0])
    tree.links.new(glow.outputs[0], out.inputs[0])
    run("lookdev.shimmer", objects="珠", amount=0.05, ripples=3.0, speed=6.0)
    run("lookdev.photography", preset="水下", wave_from=9.0, wave_speed=3.0, wave=7.0)


CUTS = {"移焦": pull, "冲击": hit, "水下": under}


def film(run, name, out):
    scene = bpy.context.scene
    CUTS[name](run)
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for frame in range(1, scene.frame_end + 1):
        scene.frame_set(frame)
        scene.render.filepath = str(folder / f"{frame:04d}.png")
        bpy.ops.render.render(write_still=True)
    if shutil.which("ffmpeg"):
        frames = ["-framerate", str(FPS), "-i", str(folder / "%04d.png")]
        code = ["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p"]
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", *frames, *code, str(out / f"{name}.mp4")], check=True
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", choices=("对照", *CUTS))
    parser.add_argument("--high", type=int, default=0, help="height of a picture in pixels")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    addon_utils.enable("mrelay", default_set=True)
    from mrelay.core.ops import REGISTRY

    def run(op, **how):
        result = REGISTRY.invoke(op, how, bpy.context, actor="human")
        if not result.ok:
            raise SystemExit(f"{op}: {result.message}")

    for name in [args.only] if args.only else ("对照", *CUTS):
        start = time.time()
        bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
        scene = bpy.context.scene
        scene.world = bpy.data.worlds.new("世界")
        scene.render.engine, scene.view_settings.view_transform = "BLENDER_EEVEE", "Standard"
        scene.render.resolution_y = args.high or (360 if name == "对照" else 540)
        scene.render.resolution_x = scene.render.resolution_y * 4 // 3
        scene.render.fps, scene.eevee.taa_render_samples, scene.frame_end = FPS, 8, 36
        if name == "对照":
            compare(run, out)
        else:
            film(run, name, out)
        print(f"{name}: {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
