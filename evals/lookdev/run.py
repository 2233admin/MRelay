# SPDX-License-Identifier: GPL-3.0-only
"""Builds a standard scene, gives it the film look, renders it and measures it. See README.md.

python evals/lookdev/run.py phone --out D:/tmp/look
python evals/lookdev/run.py manhole --out D:/tmp/look --ablate
"""
import argparse, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import bpy  # noqa: E402
import addon_utils  # noqa: E402

addon_utils.enable("mrelay", default_set=True)
import numpy as np  # noqa: E402
from mrelay.core.ops import REGISTRY  # noqa: E402
from mrelay.lookdev import picture, picture_ops  # noqa: E402

PARTS = {
    "shade": "暗部的颜色", "fringe": "投影边的过渡色", "rough": "投影边的手绘感", "brush": "水彩斑驳",
    "edges": "凸边亮线和接缝压线", "gleam": "光斑和竖向反光", "wear": "磕痕", "wet": "积水", "sink": "近处沉进冷色",
}  # fmt: skip


def run(op, **values):
    result = REGISTRY.invoke("lookdev." + op, values, bpy.context, actor="human")
    if not result.ok:
        raise SystemExit(f"{op}: {result.message}")
    return result


def picture_of(scene, out, off=(), film=True):
    """Builds and renders it from nothing, so that no run leans on the one before."""
    scene.build()
    view = bpy.context.scene
    view.render.engine = "BLENDER_EEVEE"
    view.render.resolution_x, view.render.resolution_y, view.render.resolution_percentage = 1280, 717, 100
    view.eevee.taa_render_samples = 32
    bpy.context.view_layer.update()
    if film:
        run("toon_film", **scene.MOOD | {name: 0.0 for name in off})
        scene.look(run)
    else:
        names = ",".join(o.name for o in view.objects if o.type == "MESH")
        run("toon_apply", objects=names, style="pbr", outline=0.0)
        run("toon_light")
        view.view_settings.view_transform = "Standard"
    view.render.image_settings.file_format = "PNG"
    view.render.filepath = str(out)
    bpy.ops.render.render(write_still=True)
    return picture_ops._read(str(out))


def measure(rgb, targets, reference, ignore):
    """How far each measured place is from its colour, of 255; and, with the picture at hand, the whole report."""
    off = {}
    for name, (x, y, *want) in targets.items():
        off[name] = float(np.abs(rgb[y - 6 : y + 6, x - 6 : x + 6].mean(axis=(0, 1)) * 255 - want).mean())
    out = {"places": {k: round(v, 1) for k, v in off.items()}, "places_off": round(float(np.mean(list(off.values()))), 1)}
    if reference is not None:
        out["report"] = picture.compare(reference, rgb, None, ignore)
    return out


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("scene", choices=("phone", "manhole"))
    ask.add_argument("--out", required=True)
    ask.add_argument("--off", default="", help="parts to leave out, with commas: " + ",".join(PARTS))
    ask.add_argument("--ablate", action="store_true", help="once whole, then once without each part")
    ask.add_argument("--reference", help="the reference picture, if you have it; it is not in the repository")
    ask.add_argument("--save", action="store_true", help="keep a .blend of the whole look")
    given = ask.parse_args()
    unknown = [n for n in given.off.split(",") if n and n not in PARTS]
    if unknown:
        ask.error(f"unknown parts: {unknown}")
    scene = __import__(given.scene)
    folder = Path(given.out)
    folder.mkdir(parents=True, exist_ok=True)
    targets = json.loads((HERE / "data/targets.json").read_text(encoding="utf-8"))[given.scene]
    reference = picture_ops._read(given.reference) if given.reference else None
    ignore = [(0.0, 0.42, 0.40, 0.52)] if given.scene == "phone" else []  # the credits
    off = [n for n in given.off.split(",") if n]
    jobs = [("whole", off, True)]
    if given.ablate:
        jobs += [("no film look", [], False)] + [(f"no {n}", [n], True) for n in PARTS]
    rows, whole = [], None
    for name, without, film in jobs:
        start = time.time()
        path = folder / f"{given.scene}_{name.replace(' ', '_')}.png"
        rgb = picture_of(scene, path, without, film)
        row = {"name": name, "file": path.name, **measure(rgb, targets, reference, ignore)}
        if whole is None:
            whole = rgb
            if given.save:
                bpy.ops.wm.save_as_mainfile(filepath=str(folder / f"{given.scene}.blend"), copy=True)
        change = np.abs(rgb - whole).max(axis=2)
        # How much of the picture this part touches, and by how much there.
        row["touches"], row["changes"] = (round(float(v), 3) for v in ((change > 0.02).mean(), change.mean()))
        row["seconds"] = round(time.time() - start, 1)
        rows.append(row)
        extra = f" color {row['report']['color_off']} spots {row['report']['spots']['matched']}" if reference is not None else ""
        print(f"LOOK {given.scene:8} {name:14} places {row['places_off']:5} touches {row['touches']:.3f}"
              f" changes {row['changes']:.3f}{extra} {row['seconds']}s", flush=True)  # fmt: skip
    (folder / f"{given.scene}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
