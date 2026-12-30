# SPDX-License-Identifier: GPL-3.0-only
"""How long every general tool takes here, on things this script makes itself. No window, no files needed.

python tools/vision_times.py [--size 1024] [--detail 64]

`--size` is the longer side of the pictures, `--detail` how finely the bodies are cut. One line of JSON per
step. The second line of a step is the same call again: what is remembered or already loaded shows there.
The depth model only runs when vision.tools says it is there."""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import bpy  # isort: skip  the module brings addon_utils along
import numpy as np
import steps


def body(name, colour, kind, at=(0, 0, 0), scale=(1, 1, 1), detail=32):
    if kind == "ball":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=2 * detail, ring_count=detail, location=at)
    elif kind == "ring":
        bpy.ops.mesh.primitive_torus_add(
            location=at, major_segments=2 * detail, minor_segments=detail, minor_radius=0.18
        )
    else:
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=2 * detail, depth=2, location=at, end_fill_type="NOTHING" if kind == "sleeve" else "NGON"
        )
    obj = bpy.context.object
    obj.name = name
    obj.scale = scale
    bpy.context.view_layer.update()
    mesh = obj.data
    mesh.calc_loop_triangles()
    p = np.array([obj.matrix_world @ v.co for v in mesh.vertices])
    return p[np.array([t.vertices[:] for t in mesh.loop_triangles])], colour


def main(argv):
    parser = argparse.ArgumentParser(prog="vision_times.py", description=__doc__.split("\n")[0])
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--detail", type=int, default=64)
    args = parser.parse_args(argv)
    name = steps.load()
    registry = sys.modules[name + ".core.ops"].REGISTRY
    photo, view = (sys.modules[f"{name}.vision.{m}"] for m in ("photo", "view"))
    with tempfile.TemporaryDirectory() as folder:
        bpy.context.preferences.addons[name].preferences.project_root = folder
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj)
        made = {
            "Pot": body("Pot", (0.8, 0.35, 0.25), "can", detail=args.detail),
            "Lid": body("Lid", (0.95, 0.8, 0.35), "ball", (0, 0, 1.1), (0.9, 0.9, 0.35), args.detail),
            "Ring": body("Ring", (0.3, 0.45, 0.8), "ring", (1.3, 0, 0), (0.6, 0.6, 0.6), args.detail),
        }
        corners = np.concatenate([c for c, _ in made.values()])
        colour = np.concatenate([[k] * len(c) for c, k in made.values()])
        at, (tall, wide) = view.framed(corners, 30, size=args.size)
        front, _ = view.shown(at, corners, tall, wide)
        picture = str(Path(folder) / "pot.png")
        Path(picture).write_bytes(
            photo.encode_png(np.where((front >= 0)[..., None], colour[front], 1.0), color=True)
        )
        body("Sleeve", (0, 0, 0), "sleeve", (0, 0, 0), (1.03, 0.98, 0.8), args.detail)
        names = json.dumps(list(made))
        todo = [
            ("vision.parts", {"picture": picture}),
            ("vision.measure", {"picture": picture, "height": 2.4}),
            ("vision.match", {"picture": picture, "objects": names, "turn": "30"}),
            ("vision.match", {"picture": picture, "objects": names}),
            ("vision.cross", {"objects": json.dumps([*made, "Sleeve"])}),
            ("vision.push", {"name": "Sleeve", "out_of": "Pot", "gap": 0.01}),
        ]
        there = registry.invoke("vision.tools", {}, bpy.context, actor="human").outputs["tools"]
        for ident, model in (("vision.depth", "深度"), ("vision.cut", "抠图")):
            if there["ONNX"]["ready"] and there[model]["ready"]:
                todo.append((ident, {"picture": picture}))
        print(json.dumps({"size": [int(wide), int(tall)], "triangles": len(corners)}), flush=True)
        for ident, values in todo:
            for again in (1, 2):
                begin = time.perf_counter()
                got = registry.invoke(ident, values, bpy.context, actor="human")
                row = {"op": ident, "run": again, "seconds": round(time.perf_counter() - begin, 2)}
                row |= {"ok": got.ok, "said": got.message[:90]}
                print(json.dumps(row, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
