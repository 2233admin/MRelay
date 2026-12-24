"""Blender -b --factory-startup --python-exit-code 1 --python tests/test_generation.py [-- DEMO_FOLDER]"""
from pathlib import Path
import json
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import bpy
import numpy as np

base = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'tools'))
import MRelay
from MRelay import generation, relay
from MRelay.generation import comfy, local

MRelay.register()
manual = not hasattr(bpy.types.WindowManager, "mrelay_generation")
if manual:
    generation.register()


def run(mode):
    cfg.mode = mode
    assert bpy.ops.mrelay.generation(action="RUN") == {"FINISHED"}
    file = Path(cfg.result)
    assert file.is_file() and file.stat().st_size
    print("GENERATED", mode, file.name, file.stat().st_size)
    return file


try:
    with TemporaryDirectory(dir=base / "tests") as temp:
        wm = bpy.context.window_manager
        wm.mrelay.root = temp
        cfg = wm.mrelay_generation
        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 4
        scene.cycles.use_denoising = False
        scene.render.resolution_x, scene.render.resolution_y = 256, 192
        scene.render.resolution_percentage = 100
        scene.render.fps = 12
        scene.frame_start, scene.frame_end = 1, 30
        cube = bpy.data.objects["Cube"]
        cube.rotation_euler.z = 0
        cube.keyframe_insert(data_path="rotation_euler", frame=1)
        cube.rotation_euler.z = 1.52
        cube.keyframe_insert(data_path="rotation_euler", frame=13)
        scene.frame_set(1)
        old = (len(bpy.data.scenes), scene.frame_current, scene.render.filepath, scene.frame_end)
        png = run("STILL")
        assert bpy.ops.mrelay.generation(action="REUSE") == {"FINISHED"}
        assert cfg.source == str(png)
        cfg.color = (1, 0, 0)
        brush = run("PAINT")
        a, b = local.read(png), local.read(brush)
        assert np.allclose(b[96, 128, :3], (1, 0, 0))
        assert np.array_equal(a[:20], b[:20])
        mask = Path(temp) / "mask.png"
        blank = np.ones_like(a)
        blank[:, 128:, :3] = 0
        local.save_png(mask, blank)
        cfg.mask = str(mask)
        cfg.replace = str(brush)
        output = run("PAINT")
        c = local.read(output)
        assert np.array_equal(c[:, :128], b[:, :128])
        assert np.array_equal(c[:, 128:], a[:, 128:])
        cfg.frames = 12
        movie = run("CLIP")
        assert b"ftyp" in movie.read_bytes()[:32]
        if shutil.which("ffprobe"):
            stats = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams",
                "-of", "json", str(movie)]))["streams"][0]
            assert stats["codec_name"] == "h264" and int(stats["nb_frames"]) == 12
        assert (len(bpy.data.scenes), scene.frame_current, scene.render.filepath, scene.frame_end) == old
        assert len(relay.jobs(temp)) == 4
        for mode in ("TEXT", "IMAGE", "MASK", "VIDEO"):
            graph = comfy.graph(mode, "test.safetensors", image="base.png", mask="mask.png")
            assert graph["10"]["class_type"] == ("SaveVideo" if mode == "VIDEO" else "SaveImage")
            for node in graph.values():
                for val in node["inputs"].values():
                    if isinstance(val, list):
                        assert val[0] in graph
        with patch.object(comfy, "_request", side_effect=[
              {"name": "base.png"}, {"name": "mask.png"}, {"prompt_id": "job"},
              {"job": {"outputs": {"10": {"images": [{"filename": "out.png"}]}}}},
              png.read_bytes()]):
            job, graph = comfy.submit(mode="MASK", model="test.safetensors", image=png, mask=mask)
            assert graph["9"]["class_type"] == "ImageCompositeMasked"
            assert comfy.result(job) == (".png", png.read_bytes())
        if "--" in sys.argv:
            target = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
            target.mkdir(parents=True, exist_ok=False)
            for file in (png, brush, movie):
                shutil.copyfile(file, target / file.name)
        print("MRELAY_GENERATION_OK")
finally:
    if manual:
        generation.unregister()
    MRelay.unregister()
