# SPDX-License-Identifier: GPL-3.0-only
"""A second opinion from somebody else's check. It runs in a process of its own without a window; its files stay as their
author wrote them, under their own licence, in `qinglong/`."""

from __future__ import annotations

import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from ...core import procenv
from ...core.ops import REGISTRY, Operation, Result
from ...vision import kit, photo
from . import live, look, store, views

CHECK = Path(__file__).with_name("qinglong") / "check_face_likeness.py"
SIDE = 0.95  # half the side of the picture, in heads
PIXELS = 900
THEIRS = {
    "front": "front",
    "right": "left",
    "left": "right",
}  # they go by the side of the picture her face looks to


def _pictures(context, folder):
    """Drawing and model from the same camera, the model in the flat colours of the drawing: the check reads colours."""
    seen, colours = look._calibrated(context.scene)
    if not colours:
        raise ValueError("先在 groom.views 里用 colours 告诉我头发和皮肤的颜色在哪")
    names = look.unheld(context.scene, [n for n in ("front", "left", "right") if n in seen])
    if "front" not in names:
        why = "正面留出来验收了" if "front" in seen else "还没有标定正面图"
        raise ValueError(f"青龙的检查离不开正面图，{why}")
    where = live.frame(context.scene, [])
    points, tri, owner, _, _, cell = look._things(context, where, True)
    sheets = {seen[n].path: look._sheet(seen[n].path) for n in names}
    table, _ = look._samples(colours, seen, sheets)
    hair, skin = (table[k][np.argsort(table[k].sum(1))[len(table[k]) // 2]] for k in (1, 2))
    paint = np.array([skin, 0.35 * skin, hair, (1, 1, 1)])
    owns = np.zeros(cell.max() + 1, int)
    owns[cell] = np.minimum(owner, look.HAIR)
    half = SIDE * store.HEAD
    box = [-half, -half, half, half]
    for name in names:
        view = seen[name]
        cells, _, normal = views.render(points, tri, cell, view, box, PIXELS)
        who = np.where(cells >= 0, owns[cells], 3)
        light = np.where(who == 3, 1, 0.88 + 0.12 * np.abs(normal[..., 2]))
        paper = views.crop(sheets[view.path], view, box, PIXELS, views.between(view, seen.values()))
        for kind, rgb in (("views", paper), ("renders", paint[who] * light[..., None])):
            (folder / kind).mkdir(parents=True, exist_ok=True)
            (folder / kind / f"head_{name}.png").write_bytes(photo.encode_png(rgb.clip(0, 1), color=True))
    return names


def _second(context, values):
    from ...blender import prefs

    own, more = kit.python("PIL", "scipy")
    home = prefs.log_dir() / "groom"
    home.mkdir(parents=True, exist_ok=True)
    # Made in a folder of its own and put in place when it is whole: two Blenders may be at it at once.
    folder, jobs, out = Path(tempfile.mkdtemp(prefix="second-", dir=home)), {}, {}
    try:
        names = _pictures(context, folder)
        pair = [folder / kind / "head_front.png" for kind in ("views", "renders")]
        for name in names:
            told = {
                "--view": THEIRS[name],
                "--ref": folder / "views" / f"head_{name}.png",
                "--render": folder / "renders" / f"head_{name}.png",
                "--front-ref": pair[0],
                "--front-render": pair[1],
                "--head-height-m": "0.26",
                "--out": folder / f"{name}.png",
                "--json": folder / f"{name}.json",
            }
            args = [CHECK, "--allow-clay", *(x for both in told.items() for x in both)]
            jobs[name] = kit.start(own, args, feature="groom.second", folder=folder, env=more)
        until = time.monotonic() + 110  # for all of them: whoever asks over MCP gives up after 120
        for name in names:
            try:
                code, text = kit.end(jobs.pop(name), max(until - time.monotonic(), 1))
            except ValueError as error:
                raise ValueError(f"青龙的检查在 {name} 上没做完：{error}") from None
            if not (folder / f"{name}.json").is_file():  # it broke, which is not the same as a no
                raise ValueError(f"青龙的检查在 {name} 上没跑起来（退出码 {code}），没有结论")
            lines = [s.strip()[:240] for s in text.splitlines() if any(w in s for w in WORDS)]
            out[name] = {"passed": code == 0, "said": lines[:12], "picture": f"{name}.png"}
        kept = home / "second"
        shutil.rmtree(kept, ignore_errors=True)
        folder.rename(kept)
        for row in out.values():
            row["picture"] = str(kept / row["picture"])
    finally:
        for job in jobs.values():  # one broke: the others have nothing to tell any more
            procenv.stop(job, 0)
        shutil.rmtree(folder, ignore_errors=True)
    text = "；".join(f"{n} {'过' if q['passed'] else '没过'}" for n, q in out.items())
    return Result(True, f"青龙的检查：{text}。它只是第二份意见，以原画和 groom.versus 为准", {"views": out})


# Eyes and jaw belong to the face; here only the hair is asked about.
WORDS = ("IoU=", "[Face_Aperture]", "[Bangs", "Suspect", "[Profile_Face", "[Side_Hair")

REGISTRY.add(
    Operation(
        id="groom.second",
        label="青龙的第二份检查",
        description="同一个机位出原画和模型两张图，交给青龙的脸部检查，后台跑，不开窗口。头发做完时用一次，不拿它来回调",
        run=_second,
        undo=False,
        effect="writes_files",
    )
)
