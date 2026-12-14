import bpy
import sys
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import MRelay

def run(op):
    assert bpy.ops.mrelay.action(action=op) == {'FINISHED'}, op

def default_state():
    root = MRelay.relay.DEFAULT
    return (root.exists(), {str(p): p.stat().st_mtime_ns for p in root.rglob("*")})

before = default_state()
MRelay.register()
try:
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
        wm = bpy.context.window_manager.mrelay
        wm.root = str(Path(folder) / "中文项目")
        scene = bpy.context.scene
        wm.target = bpy.data.scenes.new("Target")
        run("link")
        run("link")
        assert wm.target.objects["Cube"] == scene.objects["Cube"]
        assert wm.target["mrelay_last_source"].startswith(scene.name)
        run("export")
        assert Path(wm.history[wm.index].result).read_bytes()[:4] == b'glTF'
        mock = SimpleNamespace(window_manager=SimpleNamespace(mrelay=wm, clipboard=""))
        copier = SimpleNamespace(action="copy_path", report=lambda *args: None)
        assert MRelay.MR_OT_action.execute(copier, mock) == {'FINISHED'}
        assert mock.window_manager.clipboard == Path(wm.history[wm.index].result).as_posix()
        run("separate")
        assert bpy.context.scene != scene
        assert len(bpy.context.scene.objects) == 1
        assert bpy.context.scene["mrelay_last_source"].endswith(".glb")
        bpy.context.window.scene = scene
        scene.render.engine = 'CYCLES'
        scene.cycles.samples = 1
        scene.cycles.use_denoising = False
        scene.render.resolution_x = scene.render.resolution_y = 32
        scene.render.image_settings.file_format = 'JPEG'
        run("render")
        assert scene.render.image_settings.file_format == 'JPEG'
        wm.source = wm.history[wm.index].result
        assert Path(wm.source).read_bytes()[:4] == b'\x89PNG'
        run("import")
        assert any(o.type == "EMPTY" and o.data for o in scene.objects)
        wm.mode = 'image3d'
        run("queue")
        wm.mode = 'text3d'
        wm.prompt = "陶瓷茶壶"
        run("queue")
        run("refresh")
        assert len(wm.history) == 4
        assert sum(r.status == 'queued' for r in wm.history) == 2
        assert bpy.ops.scene.new(type='FULL_COPY') == {'FINISHED'}
        assert bpy.context.scene != scene
        assert bpy.ops.scene.new(type='NEW') == {'FINISHED'}
        assert len(bpy.context.scene.objects) == 0
        obj = Path(wm.root) / "inbox" / "houdini-triangle.obj"
        obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="ascii")
        run("refresh")
        run("refresh")
        assert len(wm.history) == 5
        assert Path(wm.history[wm.index].result).suffix == ".obj"
        run("import")
        assert len(bpy.context.scene.objects) == 1
        assert len(bpy.context.scene.objects[0].data.polygons) == 1
        assert all(Path(j.result).is_relative_to(wm.root) for j in wm.history if j.result)
        assert before == default_state()
        print("OBJ_INBOX_DEFAULT_UNCHANGED")
        print("MRELAY_BLENDER_PASS")
finally:
    MRelay.unregister()
