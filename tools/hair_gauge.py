"""Measures the hair of any number of characters:

    python tools/hair_gauge.py a.blend b.blend [--hair NAME] [--to FOLDER]

With --against FILE.npz every one of them is marked against that one. About a second for each.
"""

import argparse
import sys
import time
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--hair", default="")
    p.add_argument("--face", default="")
    p.add_argument("--to", default="", help="a folder to keep the measured hair in")
    p.add_argument("--against", default="")
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else None)
    from mrelay.character.groom import versus

    failed = 0
    against = a.against and str(Path(a.against).resolve())
    for file in a.files:
        bpy.ops.wm.open_mainfile(filepath=str(Path(file).resolve()), use_scripts=False, load_ui=False)
        if not any(
            o.type == "MESH" for o in bpy.context.view_layer.objects
        ):  # a library: its parts are in no scene
            for o in bpy.data.objects:
                bpy.context.scene.collection.objects.link(o)
            bpy.context.view_layer.update()
        begin, name = time.perf_counter(), Path(file).stem
        keep = str(Path(a.to).resolve() / f"{name}.npz") if a.to else ""
        try:
            given = {
                "hair": a.hair,
                "face": a.face,
                "save": keep,
                "against": against,
            }
            done = versus._gauge(bpy.context, given)
            print(f"== {name}（{time.perf_counter() - begin:.1f} 秒）\n{done.message}")
            print(done.outputs["numbers"])
        except ValueError as e:
            failed += 1
            print(f"== {name}：{e}")
    return min(failed, 1)


if __name__ == "__main__":
    sys.exit(main())
