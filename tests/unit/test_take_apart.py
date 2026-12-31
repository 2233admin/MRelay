# SPDX-License-Identifier: GPL-3.0-only
"""Whether a layer is really transparent is read from the file; no picture is asked for here."""

import importlib.util
import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pytest

from mrelay.vision import photo

spec = importlib.util.spec_from_file_location("take_apart", Path(__file__).parents[2] / "tools/take_apart.py")
take_apart = importlib.util.module_from_spec(spec)
spec.loader.exec_module(take_apart)


def layer(alpha):
    y, x = np.mgrid[:30, :40]
    return np.dstack([x / 40, y / 30, 0 * x + 0.5, np.broadcast_to(alpha, x.shape)]).astype(float)


@pytest.mark.parametrize(
    ("picture", "good"),
    [
        (layer((np.mgrid[:30, :40][1] > 15) * 0.99), True),
        (layer(1.0), False),
        (layer(0.0), False),
        (layer(1.0)[..., :3], False),
    ],
    ids=["layer", "opaque", "empty", "no alpha"],
)
def test_real_transparency_is_told_from_a_painted_one(tmp_path, picture, good):
    path = tmp_path / "a.png"
    path.write_bytes(photo.encode_png(picture))
    assert take_apart.see_through(path) is good


@pytest.mark.parametrize("how", [1, 2, 3, 4])
def test_every_way_png_rows_are_written_is_read(tmp_path, how):
    rgba = (layer((np.mgrid[:30, :40][1] > 15) * 1.0) * 255).astype(int)
    rows, tall, wide = b"", *rgba.shape[:2]
    for y in range(tall):
        rows += bytes([how])
        for x in range(wide):
            for c in range(4):
                a = rgba[y, x - 1, c] if x else 0
                b = rgba[y - 1, x, c] if y else 0
                d = rgba[y - 1, x - 1, c] if x and y else 0
                near = min((abs(b - d), 0, a), (abs(a - d), 1, b), (abs(a + b - 2 * d), 2, d))[2]
                rows += bytes([(rgba[y, x, c] - [a, b, (a + b) // 2, near][how - 1]) % 256])
    raw = b"\x89PNG\r\n\x1a\n"
    head = struct.pack(">IIBBBBB", wide, tall, 8, 6, 0, 0, 0)
    for tag, data in ((b"IHDR", head), (b"IDAT", zlib.compress(rows)), (b"IEND", b"")):
        raw += struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    path = tmp_path / "a.png"
    path.write_bytes(raw)
    assert np.array_equal(np.array(list(take_apart.alphas(path))), rgba[..., 3])


def test_an_opaque_answer_is_asked_for_again_and_kept_aside(tmp_path, monkeypatch):
    source = tmp_path / "src.png"
    source.write_bytes(photo.encode_png(layer(1.0)[..., :3]))
    asked = []

    def answer(command, **more):
        asked.append(more["input"])
        out = Path(command[command.index("-C") + 1]) / "out.png"
        good = len(asked) == 2
        out.write_bytes(photo.encode_png(layer((np.mgrid[:30, :40][1] > 15) * 1.0 if good else 1.0)))
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(take_apart.shutil, "which", lambda _: "codex")
    monkeypatch.setattr(take_apart.subprocess, "run", answer)
    part = {"keep": "the fringe", "hidden": "", "drop": "the face"}
    assert take_apart.make("前发", part, source, tmp_path / "out") == ("前发", "done, attempt 2")
    assert (tmp_path / "out/前发/opaque-1.png").exists()
    assert "Keep only the fringe." in asked[0] and "Remove the face." in asked[0]
    assert "paint in  " not in asked[0] and asked[1] != asked[0]
    assert take_apart.make("前发", part, source, tmp_path / "out")[1] == "already there"
    assert len(asked) == 2
