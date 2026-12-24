"""Blender --background --factory-startup --python-exit-code 1 --python tests/test_passes.py."""
import json
from pathlib import Path
import shutil
import struct
import sys
from tempfile import TemporaryDirectory

import bpy

base = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'tools'))
import MRelay
from MRelay import passes

MRelay.register()
manual = not hasattr(bpy.types.WindowManager, "mrelay_pass_dir")
if manual:
    passes.register()


def material(obj, name, rgb):
    obj.name = name
    mat = bpy.data.materials.new(name)
    if not mat.node_tree:
        mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.3
    obj.data.materials.append(mat)
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


def state():
    s = bpy.context.scene
    r, v = s.render, bpy.context.view_layer
    f = r.image_settings
    return (s.name, len(bpy.data.scenes), r.filepath, r.film_transparent, r.use_stamp,
            r.use_border, r.use_compositing, r.use_sequencer, f.file_format, f.color_depth,
            f.media_type, v.name, v.use_pass_z, v.use_pass_diffuse_color, v.use_pass_normal,
            tuple((o.name, o.hide_render, o.select_get()) for o in s.objects))


def check_psd(path):
    data = path.read_bytes()
    assert data.startswith(b"8BPS")
    assert struct.unpack_from(">h", data, 42)[0] == -2
    layers = json.loads((path.parent / "layers.json").read_text(encoding="utf8"))["layers_bottom_first"]
    assert [x["name"] for x in layers] == ["01_青环", "02_橙球"]
    pos = 44
    for layer in layers:
        y0, x0, y1, x1, count = struct.unpack_from(">iiiiH", data, pos)
        assert [y0, x0, y1, x1] == layer["bounds"] and count == 4
        pos += 18 + 6 * count
        size = struct.unpack_from(">I", data, pos + 12)[0]
        assert layer["name"].encode("utf-16-be") in data[pos+16:pos+16+size]
        pos += 16 + size
        assert (path.parent / layer["file"]).is_file()
    img = bpy.data.images.load(str(path), check_existing=False)
    assert tuple(img.size) == (384, 320)
    bpy.data.images.remove(img)
    print("PSD layers OK", [x["name"] for x in layers])


try:
    with TemporaryDirectory(dir=base / "tests") as temp:
        root = Path(temp)
        wm = bpy.context.window_manager
        wm.mrelay.root = temp
        scene = bpy.context.scene
        bpy.data.objects.remove(bpy.data.objects["Cube"], do_unlink=True)
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 12
        scene.cycles.use_denoising = False
        scene.render.resolution_x = 384
        scene.render.resolution_y = 320
        scene.render.resolution_percentage = 100
        scene.camera.location = (0, -7, 4)
        scene.camera.rotation_euler = (-scene.camera.location).to_track_quat("-Z", "Y").to_euler()
        scene.camera.data.type = "ORTHO"
        scene.camera.data.ortho_scale = 4.6
        scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.13, 0.17, 0.25, 1)
        key = bpy.data.objects["Light"]
        key.location = (-3, -4, 5)
        key.data.energy = 1900
        key.data.shadow_soft_size = 2.0
        bpy.ops.object.light_add(type="AREA", location=(3, 1, 3))
        rim = bpy.context.object
        rim.rotation_euler = (-rim.location).to_track_quat("-Z", "Y").to_euler()
        rim.data.energy = 400
        rim.data.size = 4
        bpy.ops.mesh.primitive_torus_add(major_radius=1.21, minor_radius=0.39,
                                        major_segments=96, minor_segments=40,
                                        rotation=(0.35, 0.35, 0))
        ring = material(bpy.context.object, "01_青环", (0.025, 0.50, 0.54))
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.60, location=(0, -0.04, 0.36),
                                            segments=64, ring_count=40)
        material(bpy.context.object, "02_橙球", (1.0, 0.19, 0.035))
        ring.select_set(True)
        scene.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
        original = state()
        assert bpy.ops.mrelay.passes(kind="PSD") == {"FINISHED"}
        psd = Path(wm.mrelay_pass_dir) / "Artwork.psd"
        check_psd(psd)
        assert state() == original
        for depth in ("16", "32"):
            wm.mrelay_pass_depth = depth
            assert bpy.ops.mrelay.passes(kind="EXR") == {"FINISHED"}
            exr = Path(wm.mrelay_pass_dir) / "Render.exr"
            channels = passes.exr_channels(exr)
            print("EXR", depth, channels)
            for key in ["Combined.R", "Combined.G", "Combined.B", "Combined.A", "Depth.Z",
                        "Normal.X", "Normal.Y", "Normal.Z", "Diffuse Color.R", "Diffuse Color.G", "Diffuse Color.B"]:
                assert "ViewLayer." + key in channels, key
            assert channels["ViewLayer.Combined.R"] == ("HALF" if depth == "16" else "FLOAT")
            assert state() == original
            assert channels["ViewLayer.Depth.Z"] == channels["ViewLayer.Normal.X"] == "FLOAT"
            data = exr.read_bytes()
            assert b"dataWindow\0box2i\0" + struct.pack("<Iiiii", 16, 0, 0, 383, 319) in data
            assert len(data) > 10000
            img = bpy.data.images.load(str(exr), check_existing=False)
            _ = tuple(img.size)  # Trigger Blender's lazy multilayer probe.
            assert img.type == "MULTILAYER", img.type
            bpy.data.images.remove(img)
        examples = base / "examples"
        examples.mkdir(exist_ok=True)
        shutil.copyfile(psd, examples / "MRelay-Layers.psd")
        shutil.copyfile(exr, examples / "MRelay-Passes.exr")
        print("MRELAY_PASSES_OK")
finally:
    if manual:
        passes.unregister()
    MRelay.unregister()
