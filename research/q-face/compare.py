"""Q.png over the current hair in clay, at the same scale.

Usage: python compare.py out.png [hairstyle.json | -] [zoom]. Builds the doll and every hair piece, then runs `character.side_by_side` and prints what `character.hair_check` measures.
Needs bpy 5.3.
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

import bpy  # isort: skip
import addon_utils

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import hair as guides  # noqa: E402

MIDDLE = json.dumps({"back": guides.BACK})


def start():
    """An empty scene with the add-on, and a function that runs one operation and stops on an error."""
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    path = sys.path[:]  # profile.py beside this file would hide Python's own from the add-on
    sys.path[:] = [p for p in path if Path(p or ".").resolve() != HERE]
    addon_utils.enable("mrelay", default_set=True)
    sys.path[:] = path
    from mrelay.core.ops import REGISTRY

    root = Path(tempfile.mkdtemp())
    bpy.context.preferences.addons["mrelay"].preferences.project_root = str(root)
    for name in ("Q.png", "lines.json"):
        shutil.copy(HERE / name, root / name)

    def run(op, **args):
        result = REGISTRY.invoke(op, args, bpy.context, actor="human", log_path=root / "log")
        if not result.ok:
            raise SystemExit(f"{op}: {result.message}")
        return result

    run.root = root
    return run


def build(run, pieces, center, stage="mesh"):
    run("character.base", height=6.84)
    for name, piece in pieces.items():
        if stage == "form" and not set(piece) & {"panels", "shell", "cage"}:
            continue
        print(
            run(
                "character.hair", name=name, piece=json.dumps(piece), center=json.dumps(center), stage=stage
            ).message
        )


def look(run, out, zoom=1, frame=(-250, 5, 250, 585), views="front,right,back,oblique,behind"):
    frame = json.dumps(frame)
    made = run("character.side_by_side", sheet="Q.png", frame=frame, middle=MIDDLE, zoom=zoom, views=views)
    shutil.copy(run.root / made.outputs["picture"], out)
    box = json.dumps([640, 100, 700, 160])
    check = run("character.hair_check", sheet="Q.png", view="right", box=box, zoom=1)
    for name in ("wrong", "bare", "inside", "off", "triangles"):
        print(name, check.outputs[name])


if __name__ == "__main__":
    args = sys.argv[1:]
    pieces, center = guides.pieces(), guides.CENTER
    if len(args) > 1 and args[1] != "-":
        style = json.loads(Path(args[1]).read_text("utf-8"))
        pieces, center = style["pieces"], style["center"]
    run = start()
    build(run, pieces, center)
    look(run, args[0], int(args[2]) if len(args) > 2 else 1)
