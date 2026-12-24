"""Run with Blender --background --factory-startup --python-exit-code 1 --python tests/test_exchange.py."""
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
from MRelay import exchange

MRelay.register()
manual = not hasattr(bpy.types.WindowManager, "mrelay_exchange_dir")
if manual:
    exchange.register()


def check_psd(path, layers):
    data = path.read_bytes()
    assert struct.unpack_from(">4sH6xHIIHH", data) == (b"8BPS", 1, 4, 64, 64, 8, 3)
    length, sublength, n = struct.unpack_from(">IIh", data, 34)
    assert length == sublength + 8 and n == -2
    pos = 44
    sizes = []
    for layer in layers:
        *bounds, count = struct.unpack_from(">iiiiH", data, pos)
        assert bounds == layer["bounds"] and count == 4
        pos += 18
        for channel in (-1, 0, 1, 2):
            ch, size = struct.unpack_from(">hI", data, pos)
            assert ch == channel
            sizes.append(size)
            pos += 6
        assert data[pos:pos+8] == b"8BIMnorm"
        meta = struct.unpack_from(">I", data, pos + 12)[0]
        assert layer["name"].encode("utf-16-be") in data[pos+16:pos+16+meta]
        pos += meta + 16
    for size in sizes:
        assert data[pos:pos+2] == bytes(2)
        pos += size
    assert pos == 42 + sublength
    assert len(data) == pos + 6 + 64 * 64 * 4
    assert max(data[-64 * 64:]) > 0


try:
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as root:
        wm = bpy.context.window_manager
        wm.mrelay.root = root
        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 1
        scene.cycles.use_denoising = False
        scene.render.resolution_x = scene.render.resolution_y = 64
        scene.render.resolution_percentage = 100
        cube = bpy.data.objects["Cube"]
        cube.name = "01_背面"
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, location=(0, 0, 1.25))
        ball = bpy.context.object
        ball.name = "02_手"
        cube.select_set(True)
        backup = (scene.render.filepath, scene.render.film_transparent, len(bpy.data.scenes))
        hidden = {o.name: o.hide_render for o in scene.objects}
        models = []
        for target in ("Houdini", "Maya", "UE", "Live2D"):
            assert bpy.ops.mrelay.exchange(target=target) == {"FINISHED"}
            folder = Path(wm.mrelay_exchange_dir)
            assert folder.parent == Path(root) / "exchange" / target
            info = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
            assert info["objects"] == [cube.name, ball.name]
            path = folder / info["file"]
            if target == "Live2D":
                layers = info["layers_bottom_first"]
                check_psd(path, layers)
                preview = bpy.data.images.load(str(path), check_existing=False)
                assert tuple(preview.size) == (64, 64)
                bpy.data.images.remove(preview)
                for layer in layers:
                    alpha = exchange._plane(folder / layer["file"])[..., 3]
                    assert np.min(alpha) == 0 and np.max(alpha) > 0
            elif target == "Houdini":
                assert path.read_text(encoding="utf8").count("\no ") == 2
                models.append(path)
            else:
                assert path.read_bytes().startswith(b"Kaydara FBX Binary")
                models.append(path)
            print("PASS", target, path.stat().st_size)
        assert backup == (scene.render.filepath, scene.render.film_transparent, len(bpy.data.scenes))
        assert hidden == {o.name: o.hide_render for o in scene.objects}
        assert bpy.context.scene == scene
        for path in models:
            before = set(scene.objects)
            importer = bpy.ops.wm.obj_import if path.suffix == ".obj" else bpy.ops.wm.fbx_import
            assert importer(filepath=str(path)) == {"FINISHED"}
            imported = [o for o in scene.objects if o not in before and o.type == "MESH"]
            assert len(imported) == 2
            assert np.allclose(sorted(o.dimensions.x for o in imported), [1, 2], atol=0.01)
            print("READBACK", path.parents[1].name)
        print("MRELAY_EXCHANGE_OK")
finally:
    if manual:
        exchange.unregister()
    MRelay.unregister()
