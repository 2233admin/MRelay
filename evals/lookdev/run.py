# SPDX-License-Identifier: GPL-3.0-only
"""Builds a standard scene, gives it the film look, renders it and measures it. See README.md.

python evals/lookdev/run.py phone --out D:/tmp/look
python evals/lookdev/run.py manhole --out D:/tmp/look --ablate
python evals/lookdev/run.py all --out D:/tmp/look --check
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import bpy  # noqa: E402
import addon_utils  # noqa: E402

addon_utils.enable("mrelay", default_set=True)
import numpy as np  # noqa: E402
from mrelay.core.ops import REGISTRY  # noqa: E402
from mrelay.lookdev import picture, picture_ops  # noqa: E402

SCENES = ("phone", "manhole")
WORSE = 1.0  # how much further from the measured colours still passes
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
    ask.add_argument("scene", choices=(*SCENES, "all"))
    ask.add_argument("--out", required=True)
    ask.add_argument("--off", default="", help="parts to leave out, with commas: " + ",".join(PARTS))
    ask.add_argument("--ablate", action="store_true", help="once whole, then once without each part")
    ask.add_argument("--reference", help="the reference picture, if you have it; it is not in the repository")
    ask.add_argument("--check", action="store_true", help="fail if the render differs from the one kept here")
    ask.add_argument("--accept", action="store_true", help="keep this render as the one to check against")
    ask.add_argument("--save", action="store_true", help="keep a .blend of the whole look")
    given = ask.parse_args()
    unknown = [n for n in given.off.split(",") if n and n not in PARTS]
    if unknown:
        ask.error(f"unknown parts: {unknown}")
    if given.check and given.accept:
        ask.error("--check and --accept do not go together")
    if given.accept and given.off:
        ask.error("--accept keeps the whole look: leave --off out")
    if given.reference and given.scene == "all":
        ask.error("--reference belongs to one scene")
    if given.scene == "all":
        sys.exit(each_alone(given.check))
    good = one_scene(given.scene, given)
    sys.exit(0 if good else 1)


def each_alone(checking):
    """Every scene in a Blender of its own, so that one that dies takes nothing with it and is told apart."""
    rest = list(sys.argv[1:])
    rest.remove("all")
    ended = {n: subprocess.run([sys.executable, __file__, n, *rest], check=False).returncode for n in SCENES}
    worse = [n for n, code in ended.items() if code == 1]
    dead = [f"{n}（退出码 {code}）" for n, code in ended.items() if code not in (0, 1)]
    if dead:
        print("CHECK 没跑完，不算结果：" + "、".join(dead) + "。多半是内存不够，关掉别的程序再跑", flush=True)
    if checking:
        print("CHECK", "没过：" + "、".join(worse) if worse else "没跑完" if dead else "全部通过", flush=True)
    return 2 if dead else bool(worse)


def check(name, rgb, row):
    """Says what is worse than the render kept here. A change that was meant is taken with --accept."""
    kept = json.loads((HERE / "data/baseline.json").read_text(encoding="utf-8"))[name]
    said = [c["text"] for c in picture.changed(picture_ops._read(str(HERE / f"{name}.webp")), rgb)]
    if row["places_off"] > kept["places_off"] + WORSE:
        worst = max(row["places"], key=lambda k: row["places"][k] - kept["places"].get(k, 0.0))
        said.append(f"离参考颜色更远：{kept['places_off']} -> {row['places_off']}，最差的是 {worst}")
    for text in said:
        print(f"CHECK {name} {text}", flush=True)
    print(f"CHECK {name}", "没过" if said else "通过", flush=True)
    return not said


def accept(name, path, row):
    """Keeps this render and its numbers."""
    image = bpy.data.images.load(str(path), check_existing=False)
    image.filepath_raw, image.file_format = str(HERE / f"{name}.webp"), "WEBP"
    image.save(quality=95)
    bpy.data.images.remove(image)
    file = HERE / "data/baseline.json"
    kept = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}
    kept[name] = {k: row[k] for k in ("places_off", "places")}
    file.write_text(json.dumps(kept, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"CHECK {name} 已存成新的基准", flush=True)


def one_scene(name, given):
    scene = __import__(name)
    folder = Path(given.out)
    folder.mkdir(parents=True, exist_ok=True)
    targets = json.loads((HERE / "data/targets.json").read_text(encoding="utf-8"))[name]
    reference = picture_ops._read(given.reference) if given.reference else None
    ignore = [(0.0, 0.42, 0.40, 0.52)] if name == "phone" else []  # the credits
    off = [n for n in given.off.split(",") if n]
    jobs = [("whole", off, True)]
    if given.ablate:
        jobs += [("no film look", [], False)] + [(f"no {n}", [n], True) for n in PARTS]
    rows, whole = [], None
    for title, without, film in jobs:
        start = time.time()
        path = folder / f"{name}_{title.replace(' ', '_')}.png"
        rgb = picture_of(scene, path, without, film)
        row = {"name": title, "file": path.name, **measure(rgb, targets, reference, ignore)}
        if whole is None:
            whole = rgb
            if given.save:
                bpy.ops.wm.save_as_mainfile(filepath=str(folder / f"{name}.blend"), copy=True)
        change = np.abs(rgb - whole).max(axis=2)
        # How much of the picture this part touches, and by how much there.
        row["touches"], row["changes"] = (round(float(v), 3) for v in ((change > 0.02).mean(), change.mean()))
        row["seconds"] = round(time.time() - start, 1)
        rows.append(row)
        extra = f" color {row['report']['color_off']} spots {row['report']['spots']['matched']}" if reference is not None else ""
        print(f"LOOK {name:8} {title:14} places {row['places_off']:5} touches {row['touches']:.3f}"
              f" changes {row['changes']:.3f}{extra} {row['seconds']}s", flush=True)  # fmt: skip
    (folder / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    if given.accept:
        accept(name, folder / rows[0]["file"], rows[0])
    return check(name, whole, rows[0]) if given.check else True


if __name__ == "__main__":
    main()
