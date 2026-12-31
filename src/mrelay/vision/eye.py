# SPDX-License-Identifier: GPL-3.0-only
"""What a small model sees in a picture: how near everything looks, and which is the thing and which only what
is behind it. It runs in a process of its own; what it has seen before it does not have to look at again."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from contextlib import suppress
from pathlib import Path

import numpy as np

from . import kit

WORKER = Path(__file__).with_name("depth_worker.py")
CUTTER = Path(__file__).with_name("cut_worker.py")
FACER = Path(__file__).with_name("normal_worker.py")
KEEP = 40  # pictures it remembers
SECONDS = 110  # whoever asks over MCP gives up after 120


def ask(pictures):
    """{name: picture} -> {name: how near}; larger is nearer, every picture in a scale of its own."""
    return _look(pictures, "深度", WORKER, "depth")


def cut(picture):
    """How much every pixel belongs to the main thing of the picture, 0 to 1."""
    return np.clip(_look({"picture": picture}, "抠图", CUTTER, "cut")["picture"], 0, 1)


def face(picture):
    """Which way every pixel faces: right, up, towards the viewer."""
    return _look({"picture": picture}, "法线", FACER, "normal")["picture"]


def _look(pictures, tool, worker, kind):
    from ..blender import prefs

    model = kit.model(tool)
    runner, more = kit.runner()
    folder = prefs.log_dir() / "vision" / kind
    folder.mkdir(parents=True, exist_ok=True)
    given = {k: np.asarray(p, np.float32) for k, p in pictures.items()}
    # another model says something else about the same picture
    which = f"{model}{model.stat().st_size}{model.stat().st_mtime_ns}"
    marks = {
        k: hashlib.sha256(p.tobytes() + f"{p.shape}{which}".encode()).hexdigest()[:24]
        for k, p in given.items()
    }
    out = {}
    for name, mark in marks.items():
        with suppress(OSError, ValueError, EOFError):  # not seen yet, or another Blender just cleared it away
            out[name] = np.load(folder / f"seen-{mark}.npy").astype(float)
    new = {marks[k]: p for k, p in given.items() if k not in out}
    if new:
        seen = _run(folder, new, tool, worker, model, runner, more)
        for mark, near in seen.items():
            _keep(folder, f"seen-{mark}.npy", near)
        out |= {k: seen[marks[k]].astype(float) for k in given if k not in out}
        old = sorted(folder.glob("seen-*.npy"), key=lambda p: -p.stat().st_mtime)[KEEP:]
        for path in old:
            with suppress(OSError):  # somebody is reading it; the next one clears it away
                path.unlink(missing_ok=True)
    return {k: out[k] for k in given}


def _keep(folder, name, values):
    """Written beside it and moved into place, so half a file never looks like a whole one. It only saves
    time later: when another one has the file open right now, it stays as it is."""
    handle, part = tempfile.mkstemp(prefix="part-", dir=folder)
    with os.fdopen(handle, "wb") as f:
        np.save(f, values)
    try:
        os.replace(part, folder / name)
    except OSError:
        os.unlink(part)


def _run(folder, pictures, tool, worker, model, runner, more):
    work = Path(tempfile.mkdtemp(prefix="run-", dir=folder))  # two Blenders may be at it at once
    try:
        given, made = work / "in.npz", work / "out.npz"
        np.savez(given, **pictures)
        code, text = kit.run(
            runner,
            [worker, model, given, made],
            feature=f"vision.{folder.name}",
            folder=work,
            env=more,
            seconds=SECONDS,
        )
        if code or not made.is_file():
            raise ValueError(f"模型“{tool}”没跑起来（退出码 {code}）：{text.strip()[-300:]}")
        with np.load(made) as out:
            return {k: out[k] for k in out.files}
    finally:
        shutil.rmtree(work, ignore_errors=True)
