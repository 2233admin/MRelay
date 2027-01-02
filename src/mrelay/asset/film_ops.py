# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""The history of a figure as a film: the pictures of its moments one after the other, what changed lit up, with the
step and the note written below. Blender's own video editor writes it, in a scene that is gone afterwards."""

from __future__ import annotations

import tempfile
from pathlib import Path

import bpy
import numpy as np

from ..core.ops import REGISTRY, Operation, Param, Result
from ..vision import photo
from . import moments, moments_ops, steps, tries
from .ops import _folder

HIGH, WIDE, FPS = 720, 1280, 24
LINE = 46  # Chinese signs in a line of the small text
FADE = 6  # frames from one moment to the next
PAPER, INK, GREY, GOOD, BAD = 0.96, (0.13, 0.13, 0.13), (0.4, 0.4, 0.4), (0.1, 0.45, 0.2), (0.75, 0.2, 0.12)


class _Pictures:
    """Reads the pictures of a history, three panes side by side: the front, the side, and the drawing."""

    def __init__(self, home, rows):
        self.folder, self.rows = home / moments.FOLDER, rows
        self.drawing = moments.drawing(home)
        self.high, self.pane = moments_ops.PANE
        self.wide = WIDE // 3

    def read(self, file):
        return photo.load(self.folder / file)[..., :3]

    def sheet(self, row, kind):
        """The drawing that is seen the same way as the moment: (is it near, its name, its file)."""
        files, near = self.drawing.get("pictures", {}), moments.near(kind, row.get("step"), row["parts"])
        bare = kind == "own" and row.get("step") == "head" and "bare" in files
        name = ("bare" if bare else "head") if near else "whole"
        return near, name, files.get(name)

    def cut(self, sheet, side):
        left = side * self.pane + (self.pane - self.wide) // 2
        return sheet[:, left : left + self.wide]

    def frame(self, body, row, kind):
        """One picture of the film."""
        _, name, file = self.sheet(row, kind)
        drawn = file and self.drawing["sides"][name][0]
        panes = [
            self.cut(body, 0),
            self.cut(body, 1),
            self.cut(self.read(file) if drawn else body, 0 if drawn else 3),
        ]
        out = np.full((HIGH, WIDE, 3), PAPER)
        row = np.concatenate(panes, 1)
        out[: self.high, : row.shape[1]] = row
        return out

    def moment(self, n):
        """(the moment as it is, with what changed lit up)."""
        row = self.rows[n]
        kind = moments.show(row, self.rows[n - 1] if n else None)
        file = row["pictures"][kind]
        clay = self.read(file)
        plain = self.frame(clay, row, kind)
        if not n or kind not in self.rows[n - 1]["pictures"]:
            return plain, plain
        was = self.rows[n - 1]
        if self.sheet(row, kind)[0] != self.sheet(was, kind)[0]:  # the camera went somewhere else
            return plain, plain
        before = was["pictures"][kind]
        where = np.ones(clay.shape[:2], bool)
        if all((self.folder / moments.marks_of(f)).is_file() for f in (file, before)):
            marks = [
                np.rint(self.read(moments.marks_of(f))[..., 0] * 255).astype(int) for f in (file, before)
            ]
            where = moments.moved(row, was, *marks)
        return plain, self.frame(moments.lit(clay[..., 0], self.read(before)[..., 0], where), row, kind)


def _written(strips, text, at, size, colour, start, length, channel):
    strip = strips.new_effect(name="Text", type="TEXT", channel=channel, frame_start=start, length=length)
    strip.text, strip.font_size, strip.color = text, size, (*colour, 1)
    strip.location = 0.02, at
    strip.alignment_x, strip.anchor_x, strip.anchor_y = "LEFT", "LEFT", "TOP"


def _drawn(home, row):
    """Steps that were done again may have been kept without pictures."""
    files = row.get("pictures", {}).values()
    return files and all((home / moments.FOLDER / f).is_file() for f in files)


def _words(row, rows, said):
    """[(text, colour)]: the note, then what a person said or what failed."""
    out = [(row.get("note", ""), INK)]
    if said:
        out.append(
            (("人说好：" if said["good"] else "人说不对：") + said["words"], GOOD if said["good"] else BAD)
        )
    elif failed := moments.failed(row):
        out.append(("没过：" + "；".join(failed), BAD))
    return [(moments.wrapped(t, LINE), c) for t, c in out if t]


def _film(ctx, v):
    home = _folder(v["name"])
    rows = moments.read(home)
    rows = [r for r in moments.path(rows, moments.here(home, rows)["number"]) if _drawn(home, r)]
    if not rows:
        raise ValueError("时间轴还是空的，用 asset.walk 看一次，或用 asset.keep 存一步")
    moments_ops.drawing(home)
    said = moments.spoken(rows, tries.read(home))
    called = {name: label for name, label, _ in steps.STEPS}
    pictures, each = _Pictures(home, rows), max(round(v["seconds"] * FPS), 2 * FADE + 2)
    path, scene = home / "回放.mp4", bpy.data.scenes.new("MRelay film")
    before = set(bpy.data.user_map())
    try:
        with tempfile.TemporaryDirectory(prefix="mrelay-film-") as temp:
            strips, start, last = scene.sequence_editor_create().strips, 1, None

            def show(picture, length):
                nonlocal start
                file = Path(temp) / f"{start:06d}.png"
                file.write_bytes(photo.encode_png(picture, color=True))
                strip = strips.new_image(
                    name="Picture", filepath=str(file), channel=1, frame_start=start, fit_method="ORIGINAL"
                )
                strip.duration = length
                start += length

            for n, row in enumerate(rows):
                plain, bright = pictures.moment(n)
                begun, hold = start, each - 2 * FADE
                lit = hold * 2 // 3 if bright is not plain else 0
                for a, b, still in ((last, bright, lit), (bright, plain, hold - lit)):
                    for f in range(FADE):
                        share = (f + 1) / FADE
                        show(b if a is None else a * (1 - share) + b * share, 1)
                    if still:
                        show(b, still)
                title = f"第 {row['number']} 步 / {rows[-1]['number']}　{called.get(row.get('step'), '')}"
                _written(strips, title, 0.265, 30, INK, begun, start - begun, 2)
                for line, (text, colour) in enumerate(_words(row, rows, said.get(row["number"]))):
                    _written(strips, text, 0.2 - 0.09 * line, 22, colour, begun, start - begun, 3 + line)
                last = plain
            _render(scene, path, start - 1)
    finally:
        bpy.data.scenes.remove(scene)
        bpy.data.batch_remove([q for q in bpy.data.user_map() if q not in before])
    return Result(
        True,
        f"{len(rows)} 步，{(start - 1) / FPS:.0f} 秒：{path}",
        {"film": str(path), "seconds": round((start - 1) / FPS, 1), "moments": len(rows)},
    )


def _render(scene, path, frames):
    scene.frame_start, scene.frame_end = 1, frames
    scene.view_settings.view_transform = "Standard"  # the pictures are shown as they are
    render = scene.render
    render.use_compositing, render.use_sequencer = False, True
    render.resolution_x, render.resolution_y, render.resolution_percentage = WIDE, HIGH, 100
    render.fps, render.fps_base = FPS, 1
    render.image_settings.media_type = "VIDEO"
    render.image_settings.file_format = "FFMPEG"
    render.ffmpeg.format, render.ffmpeg.codec, render.ffmpeg.audio_codec = "MPEG4", "H264", "NONE"
    render.ffmpeg.constant_rate_factor = "HIGH"
    render.ffmpeg.use_autosplit = False
    render.filepath = str(path)
    if "FINISHED" not in bpy.ops.render.render(animation=True, scene=scene.name):
        raise RuntimeError("没有录完")


REGISTRY.add(
    Operation(
        id="asset.film",
        label="把建模过程存成录像",
        description="Writes the history of a figure as an mp4: the picture of every moment from the front and the side beside "
        "the drawing, what changed lit up, the step, the note and what a person said written below. For showing it to "
        "others; to look at it here, asset.watch is better.",
        params=(
            Param("name", "str", "资产名", required=True),
            Param("seconds", "float", "每步几秒", default=2.0, min=0.6, max=20.0),
        ),
        run=_film,
        undo=False,
        effect="writes_files",
    )
)
