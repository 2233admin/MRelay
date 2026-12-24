"""一键成片 encoder: runs inside a background Blender (``--background --factory-startup``), never in the Studio.

Usage: ``blender -b --factory-startup --python director_film_encode.py -- job.json``. The job names a folder of frame
files and one file name per film frame (a held frame repeats its name). The sequencer plays them as one image strip
and Blender's own FFmpeg writes an H.264 MP4 into ``output_dir``; ``progress`` gets the frame number as it goes.
The frames are display-referred already (the Studio's capture applied the view transform), so the scene's view
transform is Standard. Imports nothing from the add-on.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import bpy


def _job() -> dict:
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if not args:
        raise SystemExit("director_film_encode: no job file")
    return json.loads(Path(args[0]).read_text())


def _strips(editor: bpy.types.SequenceEditor) -> bpy.types.bpy_prop_collection:
    # Blender 5.0 renamed ``sequences`` to ``strips``.
    return editor.strips if hasattr(editor, "strips") else editor.sequences


def main() -> None:
    job = _job()
    frames = list(job["frames"])
    if not frames:
        raise SystemExit("director_film_encode: no frames")
    folder = Path(job["frames_dir"])
    progress = Path(job["progress"])
    width, height = (int(v) for v in job["size"])
    scene = bpy.context.scene
    render = scene.render
    render.resolution_x, render.resolution_y, render.resolution_percentage = width, height, 100
    render.pixel_aspect_x = render.pixel_aspect_y = 1.
    render.fps, render.fps_base = int(job["fps"]), 1.
    render.use_sequencer, render.use_compositing = True, False
    render.use_file_extension = True
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure, scene.view_settings.gamma = 0., 1.
    scene.sequencer_colorspace_settings.name = "sRGB"
    image = render.image_settings
    if hasattr(image, "media_type"):
        image.media_type = "VIDEO"
    image.file_format = "FFMPEG"
    image.color_mode = "RGB"
    ffmpeg = render.ffmpeg
    ffmpeg.format, ffmpeg.codec = "MPEG4", "H264"
    ffmpeg.constant_rate_factor, ffmpeg.ffmpeg_preset = "HIGH", "GOOD"
    ffmpeg.gopsize = int(job["fps"]) * 2
    ffmpeg.audio_codec = "NONE"
    editor = scene.sequence_editor_create()
    strip = _strips(editor).new_image(name="film", filepath=str(folder / frames[0]), channel=1, frame_start=1)
    for name in frames[1:]:
        strip.elements.append(name)
    strip.colorspace_settings.name = "sRGB"
    scene.frame_start, scene.frame_end = 1, len(frames)
    output = Path(job["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    render.filepath = str(output / "film_")

    def written(scene: bpy.types.Scene, *_args) -> None:
        try:
            progress.write_text(str(scene.frame_current - scene.frame_start + 1))
        except OSError:
            pass

    bpy.app.handlers.render_write.append(written)
    bpy.ops.render.render(animation=True, scene=scene.name)


main()
