"""How fast layered eyes play in the viewport.

    python tools/eye_speed.py --make D:/tmp/eyes        writes a scene for each way of building them
    python tools/eye_speed.py --play D:/tmp/eyes        draws their viewport frame after frame

`共用`: ours, one view, one wave, the Scene Time node. `驱动`: the same with a driver on the frame.
`每层一套`: every layer works out the view and the wave for itself, with a driver, as is commonly done.
`不动`: ours without anything that moves.

Play twice after making: the first time the shaders are still being compiled, and the numbers are far too low.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy

WAYS, COUNTS = ("不动", "共用", "驱动", "每层一套"), (1, 8, 32)
WIDE, HIGH = 1440, 1080


def drive(tree):
    """A driver in place of the Scene Time node."""
    for node in [n for n in tree.nodes if n.bl_idname == "GeometryNodeInputSceneTime"]:
        value = tree.nodes.new("ShaderNodeValue")
        value.outputs[0].driver_add("default_value").driver.expression = "frame"
        for link in list(node.outputs["Frame"].links):
            tree.links.new(value.outputs[0], link.to_socket)
        tree.nodes.remove(node)


def apart(eye_layers, layers, shape):
    """The eye out of one whole parallax group for each layer."""
    from mrelay.lookdev import toon_nodes

    tree = bpy.data.node_groups.new("每层一套", "ShaderNodeTree")
    toon_nodes._socket(tree, "Color", "NodeSocketColor", "OUTPUT")
    tree.interface.new_socket("Alpha", in_out="OUTPUT", socket_type="NodeSocketFloat")
    t, color, cover = toon_nodes._Tree(tree), (0.0, 0.0, 0.0, 1.0), 0.0
    for layer in layers:
        layer.sways = True
        inner = eye_layers.group([layer], shape)
        drive(inner)
        out = t.node("ShaderNodeGroup", {"晃动": 0.012}, node_tree=inner).outputs
        color = t.mix(out["Alpha"], color, out["Color"], eye_layers.BLENDS[layer.blend])
        cover = t.math("MAXIMUM", cover, out["Alpha"])
    t.node("NodeGroupOutput", {"Color": color, "Alpha": cover})
    return tree


def make(folder):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from mrelay.lookdev import eye_layers, toon_nodes

    for way in WAYS:
        for count in COUNTS:
            bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
            scene = bpy.context.scene
            scene.render.engine, scene.frame_end = "BLENDER_EEVEE", 250
            layers, shape = eye_layers.paint_eye((0.24, 0.5, 0.84))
            if way == "每层一套":
                group = apart(eye_layers, layers, shape)
            else:
                group = eye_layers.group(layers, shape)
                if way == "驱动":
                    drive(group)
            across = math.ceil(math.sqrt(count))
            for k in range(count):
                at = ((k % across - (across - 1) / 2) * 2.1, 0, (k // across - (across - 1) / 2) * 2.1)
                bpy.ops.mesh.primitive_plane_add(size=2, location=at, rotation=(math.pi / 2, 0, 0))
                mat = bpy.data.materials.new(f"眼{k}")  # its own, as each character has
                mat.node_tree.nodes.clear()
                bpy.context.object.data.materials.append(mat)
                t = toon_nodes._Tree(mat.node_tree)
                eye = t.node("ShaderNodeGroup", node_tree=group)
                if "晃动" in eye.inputs:
                    eye.inputs["晃动"].default_value = 0.0 if way == "不动" else 0.012
                light = t.node("ShaderNodeEmission", {"Color": eye.outputs["Color"]}).outputs[0]
                clear = t.node("ShaderNodeBsdfTransparent").outputs[0]
                mixed = t.node("ShaderNodeMixShader", {0: eye.outputs["Alpha"], 1: clear, 2: light})
                t.node("ShaderNodeOutputMaterial", {0: mixed.outputs[0]})
            scene["across"] = across
            bpy.ops.wm.save_as_mainfile(filepath=str(folder / f"{way}-{count}.blend"))


def play(folder):
    """Draws the viewport off the screen, rendered, frame after frame."""
    import gpu
    from mathutils import Matrix

    gpu.init()
    found = {}
    for way in WAYS:
        for count in COUNTS:
            bpy.ops.wm.open_mainfile(filepath=str(folder / f"{way}-{count}.blend"))
            scene, window = bpy.context.scene, bpy.context.window_manager.windows[0]
            area = max(window.screen.areas, key=lambda a: a.width * a.height)
            area.type = "VIEW_3D"
            space = area.spaces.active
            space.shading.type, space.overlay.show_overlays = "RENDERED", False
            region = next(r for r in area.regions if r.type == "WINDOW")
            half = 1.1 * scene["across"]
            view = Matrix.Rotation(-math.pi / 2, 4, "X") @ Matrix.Translation((0, 10, 0))
            lens = Matrix.Diagonal((HIGH / WIDE / half, 1 / half, -0.02, 1)) @ Matrix.Translation((0, 0, 1))
            screen = gpu.types.GPUOffScreen(WIDE, HIGH)

            def step(frame, screen=screen, scene=scene, view=view, lens=lens, space=space, region=region):
                scene.frame_set(frame)
                layer = bpy.context.view_layer
                screen.draw_view3d(scene, layer, space, region, view, lens, do_color_management=True)
                with screen.bind():  # waits until it is drawn
                    return gpu.state.active_framebuffer_get().read_color(0, 0, 1, 1, 4, 0, "FLOAT")

            start = time.perf_counter()
            while time.perf_counter() - start < 2.5:  # until the shaders are there
                step(1)
            takes = []
            for _ in range(3):
                start, steps = time.perf_counter(), 0
                while time.perf_counter() - start < 0.8:
                    steps += 1
                    step(steps % 250 + 1)
                takes.append(steps / (time.perf_counter() - start))
            found[f"{way}-{count}"] = round(sorted(takes)[1], 1)
            with screen.bind():
                shown = gpu.state.active_framebuffer_get().read_color(0, 0, WIDE, HIGH, 4, 0, "FLOAT")
            shown.dimensions = WIDE * HIGH * 4
            image = bpy.data.images.new("view", WIDE, HIGH)
            image.pixels.foreach_set(shown)
            image.filepath_raw, image.file_format = str(folder / f"{way}-{count}.png"), "PNG"
            image.save()
            screen.free()
            print(f"{way} {count:3d}: {found[f'{way}-{count}']}", flush=True)
    (folder / "speed.json").write_text(json.dumps(found, ensure_ascii=False, indent=1), "utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make", type=Path)
    parser.add_argument("--play", type=Path)
    args = parser.parse_args()
    if args.make:
        args.make.mkdir(parents=True, exist_ok=True)
        make(args.make.resolve())
    if args.play:
        play(args.play.resolve())


main()
