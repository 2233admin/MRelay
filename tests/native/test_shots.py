"""blender -b --factory-startup --python-exit-code 1 --python tests/test_shots.py"""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
from MRelay import shots


def test_shots():
    ctx = bpy.context
    scene = ctx.scene
    cube = scene.objects['Cube']
    cube.location = (3, 2, -1)
    cube.scale = (1.5, 0.7, 0.3)
    cube.rotation_euler.z = 0.5
    ctx.view_layer.update()
    scene.mrelay_shots.frames = 25
    cameras = {}
    for mode in ('static', 'dolly', 'truck', 'orbit'):
        scene.frame_set(1)
        camera = shots.create_shot(ctx, mode)
        cameras[mode] = camera
        assert camera.data.dof.focus_object == camera.parent
        assert (camera.parent.location - cube.location).length < 1e-4
        poses = []
        for f in (1, 13, 25):
            scene.frame_set(f)
            poses.append(camera.matrix_world.translation.copy())
            for point in cube.bound_box:
                pos = world_to_camera_view(scene, camera, cube.matrix_world @ Vector(point))
                assert 0 <= pos.x <= 1 and 0 <= pos.y <= 1 and pos.z > 0, (mode, f, pos)
        distances = [(pos - cube.location).length for pos in poses]
        if mode == 'static':
            assert poses[0] == poses[-1]
        elif mode == 'dolly':
            assert distances[0] > distances[1] > distances[2]
        elif mode == 'truck':
            assert distances[0] > distances[1] < distances[2]
        else:
            assert max(distances) - min(distances) < 1e-4
            assert (poses[0] - poses[2]).length > 1
    scene.frame_set(1)
    shots.cut(scene, cameras['static'])
    shots.cut(scene, cameras['static'])
    try:
        shots.cut(scene, cameras['orbit'])
        raise AssertionError('conflicting cut accepted')
    except ValueError:
        pass
    scene.frame_set(12)
    shots.cut(scene, cameras['dolly'])
    scene.frame_set(2)
    assert scene.camera == cameras['static']
    scene.frame_set(15)
    assert scene.camera == cameras['dolly']
    assert len(scene.timeline_markers) == 2
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.render.resolution_x = scene.render.resolution_y = 32
    scene.render.image_settings.file_format = 'JPEG'
    with TemporaryDirectory() as tmp:
        ctx.window_manager.mrelay.root = tmp
        first = shots.preview(ctx)
        before = first.read_bytes()
        second = shots.preview(ctx)
        assert first != second and before.startswith(b'\x89PNG') and first.read_bytes() == before
        assert second.is_file() and second.is_relative_to(Path(tmp).resolve())
        assert scene.render.image_settings.file_format == 'JPEG'
        assert len(scene.timeline_markers) == 2 and len(bpy.data.scenes) == 1
    bpy.ops.object.select_all(action='DESELECT')
    try:
        shots.create_shot(ctx, 'orbit')
        raise AssertionError('empty selection accepted')
    except ValueError:
        pass
    print('MRELAY_SHOTS_PASS')


if __name__ == "__main__":
    MRelay.register()
    manual = not hasattr(bpy.types.Scene, "mrelay_shots")
    if manual:
        shots.register()
    try:
        test_shots()
    finally:
        if manual:
            shots.unregister()
        MRelay.unregister()
