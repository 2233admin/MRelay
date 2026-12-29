"""Draws the line test scene again: python tools/pencil_balls.py --out D:/tmp/lines

One picture per case, all from the same camera under the same light.
"""

import argparse
import sys
import time
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import addon_utils

CASES = {
    "改前": None,
    "线集": [{}],
    "远近": [{"near": 16.0, "far": 62.0, "far_width": 0.3}],
    "随色": [{"tint": 1.0, "outline": 3.0}],
    "铅笔": [{"brush": "铅笔", "copies": 2, "spread": 1.6, "wobble": 1.6, "extend": 7.0, "uneven": 0.5}],
    "毛笔": [
        {"brush": "毛笔", "outline": 7.0, "inner": 4.5, "hard": 4.0, "intersection": 4.0, "pressure": "收笔"}
    ],
    "隐藏线": [{"hidden": 0.6, "color": "#24406E"}],
    "分线集": [
        {"material": 0.0},
        {"name": "方体红线", "objects": "方体", "color": "#C2203A", "outline": 5.0, "hard": 3.0},
        {"name": "下色蓝线", "materials": "下色", "color": "#1F5FC2", "outline": 4.0, "material": 3.0},
    ],
}
# Cases that also change the surfaces: settings of pencil_zones.
ZONES = {
    "色阶": {"zones": 3},
    "色阶毛边": {"zones": 4, "edge": 0.16},
    "色阶排线": {"zones": 3, "stroke_size": 2.2, "shade": "#C9BEDC"},
}
# Cases that end as a painted picture: settings of pencil_paint.
PAINT = {"水彩": {"style": "水彩", "border": 12.0}, "水粉": {"style": "水粉"}}
ZONES |= {
    "水彩": {
        "zones": 3,
        "softness": 0.02,
        "edge": 0.12,
        "edge_stretch": 1.0,
        "edge_size": 14.0,
        "highlight": 0.2,
    },
    "水粉": {"zones": 4, "dabs": 0.8, "highlight": 0.0},
}
CASES |= {name: [{"tint": 0.6}] for name in ZONES}
CASES["水彩"] = [{"brush": "铅笔", "tint": 0.7, "outline": 1.8, "wobble": 1.0, "opacity": 0.8}]
CASES["水粉"] = [{"tint": 1.0, "outline": 1.5, "inner": 1.0, "opacity": 0.7}]


# Cases that end in the lines alone: settings of pencil_render.
ALONE = {"只出线": {"format": "PNG"}, "矢量": {"format": "SVG"}}
CASES |= {name: [{"hidden": 0.6}] for name in ALONE}


LANDSCAPE = ("风景", "风景水彩")  # painted scenery, made of balls and boxes like the rest


def landscape(run, scene, out, width, wanted):
    """The gouache of film backgrounds: all laid in with a brush, lines only on what stands in front."""
    from mrelay.lookdev import pencil_scene

    objects = pencil_scene.landscape(scene, width)
    run("lookdev.toon_light", azimuth=0.9, elevation=0.8)
    for kind, look in pencil_scene.PAINTED.items():
        names = ",".join(o.name for o in objects if o.name.split(".")[0] == kind)
        run("lookdev.pencil_zones", objects=names, **pencil_scene.GOUACHE, **look)
    names = ",".join(o.name for o in objects if o.name.split(".")[0] in pencil_scene.LINED)
    run("lookdev.pencil_lines", objects=names, color="#4A2F33", outline=1.3, inner=0.9, hard=0.9, opacity=0.8)
    for name in wanted:
        run("lookdev.pencil_paint", style="水彩" if name.endswith("水彩") else "水粉")
        scene.render.filepath = str((out / f"{name}.png").resolve())
        bpy.ops.render.render(write_still=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", nargs="*", choices=[*CASES, *LANDSCAPE], default=[*CASES, *LANDSCAPE])
    parser.add_argument("--width", type=int, default=1600)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    if addon_utils.enable("mrelay", default_set=True) is None:
        raise SystemExit("mrelay 没有启用，看上面的报错")
    bpy.context.preferences.addons["mrelay"].preferences.project_root = str(args.out.resolve())
    from mrelay.core.ops import REGISTRY
    from mrelay.lookdev import pencil_scene

    def run(op, **params):
        result = REGISTRY.invoke(op, params, bpy.context, actor="human")
        if not result.ok:
            raise SystemExit(f"{op}: {result.message}")
        return result.outputs

    scene = bpy.context.scene
    balls = [name for name in args.case if name in CASES]
    if len(balls) < len(args.case):
        landscape(run, scene, args.out, args.width, [name for name in args.case if name in LANDSCAPE])
        bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
        scene = bpy.context.scene
    if not balls:
        return
    names = ",".join(o.name for o in pencil_scene.build(scene, args.width))
    run("lookdev.toon_light")
    run("lookdev.toon_apply", objects=names, style="cel", outline=0.0)
    for name in balls:
        start = time.time()
        if name in ZONES:
            run("lookdev.pencil_zones", objects=names, **ZONES[name])
        if CASES[name] is None:
            run("lookdev.toon_lines")
        for step in CASES[name] or ():
            run("lookdev.pencil_lines", **step)
        if name in PAINT:
            run("lookdev.pencil_paint", **PAINT[name])
        if name in ALONE:
            file = Path(run("lookdev.pencil_render", **ALONE[name])["file"])
            file.replace(args.out / f"{name}{file.suffix}")
        else:
            scene.render.filepath = str((args.out / f"{name}.png").resolve())
            bpy.ops.render.render(write_still=True)
        if CASES[name]:
            run("lookdev.pencil_remove")
        if name in ZONES:
            run("lookdev.pencil_zones", objects=names, remove=True)
        if name in PAINT:
            run("lookdev.pencil_paint", style="去掉")
        print(f"{name}: {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
