# SPDX-License-Identifier: GPL-3.0-only
"""How near everything in a picture looks, by a small depth model in a process of its own. What it has seen
before it does not have to look at again."""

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
KEEP = 40  # pictures it remembers
SECONDS = 110  # whoever asks over MCP gives up after 120


def ask(pictures):
    """{name: picture} -> {name: how near}; larger is nearer, every picture in a scale of its own."""
    from ..blender import prefs

    model = kit.model("深度")
    runner, more = kit.runner()
    folder = prefs.log_dir() / "vision" / "depth"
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
        seen = _run(folder, new, model, runner, more)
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


def _run(folder, pictures, model, runner, more):
    work = Path(tempfile.mkdtemp(prefix="run-", dir=folder))  # two Blenders may be at it at once
    try:
        given, made = work / "in.npz", work / "out.npz"
        np.savez(given, **pictures)
        code, text = kit.run(
            runner,
            [WORKER, model, given, made],
            feature="vision.depth",
            folder=work,
            env=more,
            seconds=SECONDS,
        )
        if code or not made.is_file():
            raise ValueError(f"深度模型没跑起来（退出码 {code}）：{text.strip()[-300:]}")
        with np.load(made) as out:
            return {k: out[k] for k in out.files}
    finally:
        shutil.rmtree(work, ignore_errors=True)
