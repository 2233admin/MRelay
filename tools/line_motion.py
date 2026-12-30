"""Two short films of simple shapes: python tools/line_motion.py --out D:/tmp/line-motion [--only 跳台阶]

`跳台阶`: marker lines that are drawn stroke by stroke and then never hold still, one flat colour
that does not quite sit in its line, and a dashed line for what is inside the cup.
`叠印`: paper cut-outs ruled with ink that darken where they lie over each other.
After the line drawings on claude.com and the cut-outs on anthropic.com; the pictures are our own.
Writes the frames, and an mp4 if ffmpeg is there.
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
INK, CREAM, CLAY = "#1A1918", "#F3EFE6", "#D97757"


def linear(color):
    from mrelay.lookdev import toon, toon_nodes

    return toon_nodes.scene_color(toon.linear(color))


def flat(name, color, grain=0.0, over=False):
    """One even colour, with the grain of paper; `over` darkens what lies behind it, as ink printed on ink."""
    mat = bpy.data.materials.new(name)
    tree = mat.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    ink = tree.nodes.new("ShaderNodeBsdfTransparent" if over else "ShaderNodeEmission")
    ink.inputs["Color"].default_value = linear(color)
    if grain:
        noise, mix = tree.nodes.new("ShaderNodeTexNoise"), tree.nodes.new("ShaderNodeMix")
        place = tree.nodes.new("ShaderNodeTexCoord")
        noise.inputs["Scale"].default_value, noise.inputs["Detail"].default_value = 260.0, 3.0
        tree.links.new(place.outputs["Window"], noise.inputs["Vector"])
        mix.data_type, mix.blend_type = "RGBA", "OVERLAY"
        mix.inputs["Factor"].default_value = grain
        sockets = {s.identifier: s for s in mix.inputs}
        sockets["A_Color"].default_value = linear(color)
        tree.links.new(noise.outputs["Factor"], sockets["B_Color"])
        tree.links.new(next(s for s in mix.outputs if s.enabled), ink.inputs["Color"])
    if over:
        mat.surface_render_method = "BLENDED"
    tree.links.new(ink.outputs[0], out.inputs["Surface"])
    return mat


def add(name, mesh, mat, at=(0, 0, 0)):
    obj = bpy.data.objects.new(name, mesh)
    obj.location = at
    if mat:
        mesh.materials.append(mat)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def shape(name, make, mat, at=(0, 0, 0), **how):
    getattr(bpy.ops.mesh, f"primitive_{make}_add")(location=at, **how)
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.append(mat)
    return obj


def key(obj, frame, **values):
    for path, value in values.items():
        setattr(obj, path, value)
        obj.keyframe_insert(path, frame=frame)


def camera(tilt, scale, high=0.0):
    data = bpy.data.cameras.new("相机")
    data.type, data.ortho_scale = "ORTHO", scale
    cam = bpy.data.objects.new("相机", data)
    cam.location = (0, -20 * math.cos(tilt), 20 * math.sin(tilt) + high)
    cam.rotation_euler = (math.pi / 2 - tilt, 0, 0)
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam


def cup(mat, at, radius=0.85, high=1.5):
    """A cup without a lid: walls with an inside, and a floor."""
    turn = np.linspace(0, math.tau, 96, endpoint=False)
    ring = np.stack([np.cos(turn), np.sin(turn), np.zeros(96)], 1)
    rows = [ring * (0.8 * radius, 0.8 * radius, 1), ring * radius + (0, 0, high)]
    rows += [ring * (0.92 * radius) + (0, 0, high), ring * (0.72 * radius) + (0, 0, 0.08)]
    faces = [(r * 96 + k, r * 96 + (k + 1) % 96, r * 96 + 96 + (k + 1) % 96, r * 96 + 96 + k)
             for r in range(3) for k in range(96)]  # fmt: skip
    faces += [tuple(range(95, -1, -1)), tuple(range(288, 384))]
    mesh = bpy.data.meshes.new("杯")
    mesh.from_pydata(np.concatenate(rows).tolist(), [], faces)
    mesh.shade_smooth()
    obj = add("杯", mesh, mat, at)
    mesh.set_sharp_from_angle(angle=0.9)
    return obj


def steps(run):
    """A ball hops down three steps into a cup."""
    scene = bpy.context.scene
    scene.frame_end = 60
    camera(0.32, 8.2, 2.1)
    scene.render.resolution_y = scene.render.resolution_x * 3 // 4
    ground = flat("底", CREAM)
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = linear(CREAM)
    tops = [2.7, 1.8, 0.9]
    for k, top in enumerate(tops):
        box = shape(f"台阶{k + 1}", "cube", ground, (-2.75 + 1.5 * k, 0, top / 2), size=1.0)
        box.scale = (1.5, 1.8, top)
    cup(ground, (2.55, 0, 0))
    ball = shape("球", "uv_sphere", flat("陶土", CLAY), segments=64, ring_count=32, radius=0.45)
    bpy.ops.object.shade_smooth()
    first, hop = 22, 8
    stops = [(-2.75 + 1.5 * k, top + 0.45) for k, top in enumerate(tops)] + [(2.55, 0.53)]
    for frame in range(1, 61):
        t = max(0.0, (frame - first) / hop)
        k = min(int(t), 2)
        t = min(t - k, 1.0)
        (x0, z0), (x1, z1) = stops[k], stops[k + 1]
        x, z = x0 + (x1 - x0) * t, z0 + (z1 - z0) * t + 4 * (1.15 if k < 2 else 2.0) * t * (1 - t)
        if frame < first - 1:  # it falls in once the steps are there
            z += max(0.0, (first - 4 - frame)) ** 2 * 0.35
        up = 0.0 if frame < first else min(1.0, min(t, 1 - t) * 4)  # flat where it lands, long on its way
        rest = first - 1 > frame or frame >= first + 3 * hop + 2
        tall = 1.0 if rest else 0.8 + 0.32 * up
        wide = 1 / math.sqrt(tall)
        key(ball, frame, location=(x, 0, z - 0.45 * (1 - min(tall, 1.0))), scale=(wide, wide, tall))
    marker = {"color": INK, "pressure_curve": "0=0.8,0.3=1,0.8=0.9,1=0.75", "taper": 1.0, "uneven": 0.25}
    marker |= {"wobble": 2.2, "wobble_length": 110.0, "extend": 3.0, "extend_vary": 1.0, "redraw": 2}
    marker |= {"split_angle": 0.6, "intersection": 0.0, "material": 0.0}
    drawn = {"grow_start": 1, "grow_end": 18, "grow_apart": 0.85}
    names = ",".join(o.name for o in scene.objects if o.name.startswith("台阶"))
    lines = {"outline": 6.0, "inner": 6.0, "hard": 5.0}
    run("lookdev.pencil_lines", name="台阶", objects=names, **lines, **marker, **drawn)
    run("lookdev.pencil_lines", name="杯", objects="杯", **lines, **marker, **drawn | {"grow_start": 8})
    # The line sits a little beside the colour, and goes on in dashes where the cup hides the ball.
    beside = {"shift_x": 5.0, "shift_y": -4.0, "hidden_lines": "外轮廓=4", "hidden_dash": 10.0}
    alone = {"outline": 6.0, "inner": 6.0, "hard": 0.0}
    run("lookdev.pencil_lines", name="球", objects="球", layer=1, **alone, **marker | beside)


def ruled(radius, cell, corners):
    """The straight lines of a grid inside a shape, none joined to another."""
    points, edges = [], []
    turn = math.pi / corners
    for way in (0, 1):
        for n in range(-int(radius / cell) - 1, int(radius / cell) + 2):
            along = np.linspace(-radius, radius, 121)
            across = np.full_like(along, (n + 0.5) * cell)
            x, y = (along, across) if way else (across, along)
            angle = (np.arctan2(y, x) + turn) % (2 * turn) - turn
            inside = np.hypot(x, y) <= radius * math.cos(turn) / np.cos(angle)
            for k in np.nonzero(inside[1:] & inside[:-1])[0]:
                if not (points and points[-1] == (x[k], 0.0, y[k])):
                    points.append((x[k], 0.0, y[k]))
                points.append((x[k + 1], 0.0, y[k + 1]))
                edges.append((len(points) - 2, len(points) - 1))
    mesh = bpy.data.meshes.new("方格")
    mesh.from_pydata(points, edges, [])
    return mesh


def prints(run):
    """Ruled paper cut-outs slide over each other."""
    scene = bpy.context.scene
    scene.frame_end = 60
    camera(0.0, 8.0)
    shape("纸", "plane", flat("纸", "#D9D1C2", 0.35), (0, 4, 0), size=30, rotation=(math.pi / 2, 0, 0))
    cuts = (  # colour, corners, size, where from, where to, how far it turns
        ("#3FBF63", 128, 1.9, (-7.0, 1.1), (-1.15, 1.0), 0.0),
        ("#E0A046", 128, 1.9, (7.0, 1.2), (1.15, 1.0), 0.0),
        ("#2C86D6", 128, 1.9, (0.0, -7.0), (0.0, -0.95), 0.0),
        ("#D9604F", 4, 1.0, (-6.0, -6.0), (-2.6, -2.5), math.pi / 2),
    )
    for k, (color, corners, radius, start, stop, spin) in enumerate(cuts):
        turn = np.linspace(0, math.tau, corners, endpoint=False) + math.pi / corners * (corners == 4)
        mesh = bpy.data.meshes.new("片")
        mesh.from_pydata(
            [(radius * math.cos(t), 0.0, radius * math.sin(t)) for t in turn], [], [tuple(range(corners))]
        )
        piece = add(f"片{k + 1}", mesh, flat(f"片{k + 1}", color, 0.3, over=True))
        grid = add(f"格{k + 1}", ruled(radius, 0.3, corners), None)
        grid.parent, grid.location = piece, (0, -0.02, 0)
        for frame in range(1, 61):
            t = min(1.0, max(0.0, (frame - 4 - 9 * k) / 20))
            t = 1 - (1 - t) ** 3
            at = [a + (b - a) * t for a, b in zip(start, stop, strict=True)]
            late = max(0.0, frame - 44) / 16  # they never quite come to rest
            sway = 0.25 * math.sin(math.pi * late) * (-1) ** k
            key(piece, frame, location=(at[0] + sway, -0.1 * k, at[1]), rotation_euler=(0, spin * t, 0))
    bare = dict.fromkeys(("outline", "inner", "intersection", "hard", "material", "marked"), 0.0)
    pen = {"wire": 1.9, "color": INK, "opacity": 1.0, "pressure": "平", "uneven": 0.6, "brush": "铅笔"}
    pen |= {"wobble": 0.7, "wobble_length": 60.0, "extend": 0.0, "redraw": 3, "brush_amount": 0.5}
    seen = ",".join(f"片{k + 1}" for k in range(len(cuts)))
    names = ",".join(f"格{k + 1}" for k in range(len(cuts)))
    run("lookdev.pencil_lines", name="方格", objects=names, see_through=seen, **bare, **pen)


FILMS = {"跳台阶": steps, "叠印": prints}


def film(name, out, size, frames):
    from mrelay.core.ops import REGISTRY

    def run(op, **how):
        result = REGISTRY.invoke(op, how, bpy.context, actor="human")
        if not result.ok:
            raise SystemExit(f"{op}: {result.message}")

    start = time.time()
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    scene = bpy.context.scene
    scene.world = bpy.data.worlds.new("世界")
    scene.render.engine, scene.view_settings.view_transform = "BLENDER_EEVEE", "Standard"
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.fps, scene.eevee.taa_render_samples = FPS, 8
    FILMS[name](run)
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for frame in frames or range(1, scene.frame_end + 1):
        scene.frame_set(frame)
        scene.render.filepath = str(folder / f"{frame:04d}.png")
        bpy.ops.render.render(write_still=True)
    if not frames and shutil.which("ffmpeg"):
        frames_in = ["-framerate", str(FPS), "-i", str(folder / "%04d.png")]
        held = ["-vf", "tpad=stop_mode=clone:stop_duration=1"]
        code = ["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p"]
        file = str(out / f"{name}.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *frames_in, *held, *code, file], check=True)
    print(f"{name}: {time.time() - start:.1f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", choices=tuple(FILMS))
    parser.add_argument("--size", type=int, default=960)
    parser.add_argument("--frames", type=lambda s: [int(x) for x in s.split(",")], help="only these, no film")
    args = parser.parse_args()
    addon_utils.enable("mrelay", default_set=True)
    for name in [args.only] if args.only else FILMS:
        film(name, args.out.resolve(), args.size, args.frames)


if __name__ == "__main__":
    main()
