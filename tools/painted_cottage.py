"""画手绘背景的测试场景（花田里的小屋），再逐项关掉，看每一项起多大作用。

python tools/painted_cottage.py --out D:/tmp/painted [--case 全部 无草叶] [--width 1600]
"""

import argparse
import sys
import time
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import addon_utils

# 每种情况改哪些设置：surface 给所有手绘材质，meadow 给草花，paint 给整张画面
CASES = {
    "全部": {},
    "无草叶": {"meadow": {"grass": 0.0}},
    "无花": {"meadow": {"flowers": 0.0}, "bloom": False},
    "草叶用自己的法线": {"meadow": {"follow": False}},
    "草地一种颜色": {"surface": {"wash": 0.0}},
    "无云影": {"surface": {"clouds": 0.0}},
    "无结构线": {"surface": {"edges": 0.0}},
    "无污渍苔藓": {"surface": {"age": 0.0}},
    "无笔痕": {"surface": {"brush": 0.0}, "paint": None},
    "平涂色阶": None,
}


def swap_sun(flat):
    """Zones bring a key light of their own; the sun of the scene would be a second lamp on top of it."""
    from mrelay.lookdev import toon_ops

    sun, key = bpy.data.objects["sun"], bpy.data.objects.get(toon_ops.SUN)
    sun.hide_render = flat
    if key is not None:
        key.hide_render = not flat
        key.rotation_euler = sun.rotation_euler
    bpy.context.view_layer.update()


def bloom(ground, shown):
    """The flowers painted on the ground far away. Their thickness is kept aside while they are hidden."""
    from mrelay.lookdev import painted

    colors = ground.data.attributes.get(painted.BLOOM)
    if colors is None:
        return
    rows = np.empty(len(colors.data) * 4, np.float32)
    colors.data.foreach_get("color", rows)
    kept = ground.data.attributes.get("花的疏密")
    if kept is None:
        kept = ground.data.attributes.new("花的疏密", "FLOAT", "POINT")
        kept.data.foreach_set("value", rows[3::4])
        colors = ground.data.attributes[painted.BLOOM]
    thick = np.zeros(len(rows) // 4, np.float32)
    if shown:
        kept.data.foreach_get("value", thick)
    rows[3::4] = thick
    colors.data.foreach_set("color", rows)
    ground.data.update()


def paint(run, parts, change):
    from mrelay.lookdev import painted_scene

    swap_sun(flat=False)
    bloom(bpy.data.objects[parts["地"][0]], change.get("bloom", True))

    surface = {"clouds": 1.0, "far": 55.0, "shades": painted_scene.shades(painted_scene.view())} | change.get(
        "surface", {}
    )
    looks = {
        "山": {"haze": 0.25, "haze_color": "#76787A", "snow": 0.0},
        "雪": {"haze": 0.25, "haze_color": "#8FA0AC", "snow": 0.5},
        "框": {"colors": "#7A6C58,#574A3C,#352C24,#A6AC98"},
        "角": {"colors": "#C4B188,#A08C66,#756548,#8C9880", "age": 0.4},
        "窗": {"colors": "#D3DCC4,#B4C2B0,#8FA39A,#B4B2B8", "age": 0.0},
    }

    for part, names in parts.items():
        run(
            "lookdev.painted_surface",
            objects=",".join(names),
            kind=painted_scene.KINDS[part],
            **looks.get(part, {}) | surface,
        )
    run("lookdev.painted_surface", objects=",".join(parts["地"]), kind="草地", **surface)
    run(
        "lookdev.painted_meadow",
        objects=",".join(parts["地"]),
        **{"near": 55.0, "height": 1.5, "grass": 0.6, "flowers": 0.35} | change.get("meadow", {}),
    )
    settings = change.get(
        "paint", {"paper": 0.15, "tremor": 0.12, "dilute": 0.0, "dry": 0.3, "smear": 0.22, "edge": 0.5}
    )
    if settings is None:
        run("lookdev.pencil_paint", style="去掉")
    else:
        run("lookdev.pencil_paint", style="水粉", **settings)


def flat(run, parts):
    """The same scene with the zones of flat colour that were there before."""
    from mrelay.lookdev import painted, painted_scene

    run("lookdev.pencil_paint", style="去掉")
    run("lookdev.painted_meadow", objects=",".join(parts["地"]), remove=True)
    run("lookdev.toon_light", background="")  # made by the zones, it would bring a sky of its own
    for part, names in parts.items():
        light, middle, dark, _ = painted.KINDS[painted_scene.KINDS[part]]
        run("lookdev.painted_surface", objects=",".join(names), remove=True)
        run("lookdev.pencil_zones", objects=",".join(names), colors=f"{dark},{middle},{light}", highlight=0.0)
    swap_sun(flat=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", nargs="*", choices=list(CASES), default=list(CASES))
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--reference", type=Path, help="量机位用的那张图，照着它种花；不给就随机种")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    if addon_utils.enable("mrelay", default_set=True) is None:
        raise SystemExit("mrelay 没有启用，看上面的报错")
    from mrelay.core.ops import REGISTRY
    from mrelay.lookdev import painted_scene

    def run(op, **params):
        result = REGISTRY.invoke(op, params, bpy.context, actor="human")
        if not result.ok:
            raise SystemExit(f"{op}: {result.message}")
        return result.outputs

    scene = bpy.context.scene
    parts = painted_scene.build(scene, args.width)
    if args.reference:
        image = bpy.data.images.load(str(args.reference.resolve()))
        rows = np.empty(len(image.pixels), np.float32)
        image.pixels.foreach_get(rows)
        rows = rows.reshape(image.size[1], image.size[0], -1)[::-1]
        painted_scene.plant(scene.objects[parts["地"][0]], rows)
    for name in args.case:
        start = time.time()
        if CASES[name] is None:
            flat(run, parts)
        else:
            paint(run, parts, CASES[name])
        scene.render.filepath = str((args.out / f"{name}.png").resolve())
        bpy.ops.render.render(write_still=True)
        print(f"{name}: {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
