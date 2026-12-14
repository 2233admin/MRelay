"""Shot operations in Blender's background build. Ported from the old tests/test_shots.py."""

from pathlib import Path

import bpy
import pytest
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

from mrelay.core.ops import REGISTRY
from mrelay.shots import logic


def _run(op, **params):
    return REGISTRY.invoke(op, params, bpy.context, actor="human")


@pytest.fixture
def subject(enabled):
    scene = bpy.context.scene
    cube = scene.objects["Cube"]
    cube.location = (3, 2, -1)
    cube.scale = (1.5, 0.7, 0.3)
    cube.rotation_euler.z = 0.5
    bpy.ops.object.select_all(action="DESELECT")
    cube.select_set(True)
    bpy.context.view_layer.objects.active = cube
    bpy.context.view_layer.update()
    return cube


def test_framing_and_moves(subject):
    scene = bpy.context.scene
    cameras = {}
    for mode in ("static", "dolly", "truck", "orbit"):
        scene.frame_set(1)
        result = _run("shots.create_shot", mode=mode, frames=25)
        assert result.ok, result.message
        camera = scene.camera
        cameras[mode] = camera
        assert camera.data.dof.focus_object == camera.parent
        poses = []
        for frame in (1, 13, 25):
            scene.frame_set(frame)
            poses.append(camera.matrix_world.translation.copy())
            for point in subject.bound_box:
                pos = world_to_camera_view(scene, camera, subject.matrix_world @ Vector(point))
                assert 0 <= pos.x <= 1 and 0 <= pos.y <= 1 and pos.z > 0, (mode, frame, pos)
        distances = [(pos - subject.location).length for pos in poses]
        if mode == "static":
            assert poses[0] == poses[-1]
        elif mode == "dolly":
            assert distances[0] > distances[1] > distances[2]
        elif mode == "truck":
            assert distances[0] > distances[1] < distances[2]
        else:
            assert (poses[0] - poses[2]).length > 1


def test_lens_dof_cut_and_range(subject):
    scene = bpy.context.scene
    assert _run("shots.create_shot", mode="static", frames=25).ok
    static = scene.camera
    assert _run("shots.set_lens", camera=static.name, lens=85).ok
    assert static.data.lens == pytest.approx(85)
    assert _run("shots.set_dof", camera=static.name, enabled=False, fstop=2.8).ok
    assert not static.data.dof.use_dof and static.data.dof.aperture_fstop == pytest.approx(2.8)
    scene.frame_set(1)
    assert _run("shots.cut", camera=static.name).ok
    assert _run("shots.cut", camera=static.name).ok
    assert _run("shots.create_shot", mode="orbit", frames=25).ok
    orbit = scene.camera
    assert not _run("shots.cut", camera=orbit.name).ok
    scene.frame_set(12)
    assert _run("shots.create_shot", mode="dolly", frames=25).ok
    dolly = scene.camera
    assert _run("shots.cut", camera=dolly.name).ok
    scene.frame_set(2)
    assert _run("shots.activate_camera", camera=static.name).ok
    assert scene.camera == static
    assert _run("shots.preview_range", camera=static.name).ok
    assert scene.use_preview_range and scene.frame_preview_end == static["mrelay_end"]
    assert _run("shots.jump_to_frame", frame=15).ok and scene.frame_current == 15


def test_empty_selection_is_refused(subject):
    bpy.ops.object.select_all(action="DESELECT")
    assert not _run("shots.create_shot", mode="orbit", frames=25).ok


def test_still_and_mp4_write_into_project(enabled):
    scene = bpy.context.scene
    scene.render.resolution_x = scene.render.resolution_y = 32
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.render.image_settings.file_format = "JPEG"
    assert _run("shots.activate_camera", camera=scene.camera.name).ok
    first = _run("shots.still", samples=1)
    assert first.ok, first.message
    path = Path(first.outputs["path"])
    assert path.read_bytes().startswith(b"\x89PNG")
    assert path.is_relative_to(Path(enabled.project_root))
    assert scene.render.image_settings.file_format == "JPEG"
    assert len(bpy.data.scenes) == 1

    assert not _run("shots.render_mp4", width=31, height=32, fps=24, samples=1).ok
    try:
        scene.render.image_settings.file_format = "FFMPEG"
    except TypeError:
        pytest.skip("this bpy build has no FFMPEG encoder")
    scene.render.image_settings.file_format = "JPEG"
    movie = _run("shots.render_mp4", width=32, height=32, fps=12, samples=1)
    assert movie.ok, movie.message
    assert Path(movie.outputs["path"]).is_file()
    assert logic.even_size(32, 32)
