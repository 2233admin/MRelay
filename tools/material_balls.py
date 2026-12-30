"""Balls, one for each setting: python tools/material_balls.py --out D:/tmp/material-balls

`材质`: the material of zones. `后处理`: one finishing node behind four kinds of material. `笔` and `笔头`:
the pens.
"""

import argparse
import sys
import time
from pathlib import Path

import bpy

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]
import addon_utils  # noqa: E402
from cel_balls import pictures  # noqa: E402

ACROSS = 6
ZONES = {
    "三级": {},
    "级间留过渡": {"positions": "0-0.2,0.45-0.55,0.8-1"},
    "全程过渡": {"zones": 2, "positions": "0-0,1-1"},
    "七级": {"zones": 7},
    "颜色强度": {"amounts": "0.3"},
    "每级贴图": {"maps": "1=<格子>,2=<格子>*0.4"},
    "明暗偏移图": {"offset_map": "<条>", "offset_amount": 0.6},
    "光泽高": {"glossiness": 0.9},
    "光泽低": {"glossiness": 0.2},
    "高光软边": {"sharpness": 0.0, "glossiness": 0.4},
    "高光相加": {"highlight_color": "#FF8040", "highlight_blend": "相加", "highlight_amount": 0.7},
    "反射": {"mirror_map": "<球面>", "mirror": 0.5},
    "色阶法线图": {"zone_normal": "<波>", "normal_strength": 0.5},
    "高光法线图": {"highlight_normal": "<波>", "normal_strength": 0.5},
    "换灯光色，只对两级": {
        "lamp_amount": 1.0,
        "lamp_replace": 1.0,
        "lamp_color": "#80FF80",
        "lamp_ids": "2,3",
    },
}
ONE, MANY = {"stamp": "一个点"}, {"stamp": "一簇点"}
PENS = {
    "盖点": ONE | {"stamp_space": 1.6},
    "拉长转角": ONE | {"stamp_space": 0.8, "stamp_stretch": 6.0, "stamp_angle": 0.9, "stamp_size": 0.4},
    "平头笔": ONE
    | {
        "stamp_stretch": 5.0,
        "stamp_follow": False,
        "stamp_angle": 0.8,
        "stamp_size": 0.5,
        "stamp_space": 0.2,
    },
    "簇点": MANY | {"stamp_space": 0.6, "stamp_size": 2.5, "stamp_points": 10, "stamp_point_size": 0.12},
    "开槽": ONE | {"stamp_size": 2.0, "stamp_groove": 0.6, "stamp_stretch": 2.0},
    "散开": ONE
    | {"stamp_scatter": 1.5, "stamp_size": 0.5, "stamp_size_vary": 0.9, "stamp_opacity_vary": 0.8},
    "自己的笔头图": ONE | {"stamp_space": 2.2, "stamp_size": 2.5, "stamp_map": "<格子>"},
    "虚边": {"soft": 0.8, "outline": 9.0},
    "透明度曲线": {"fade_curve": "0=1,0.3=0.1,0.6=1,1=0"},
    "耙子": {"copies": 5, "copies_even": True, "spread": 9.0, "outline": 1.5},
    "少画几笔": {"copies": 8, "copies_vary": 0.6, "spread": 9.0, "outline": 1.5},
    "手抖不一": {"wobble": 6.0, "wobble_vary": 1.0, "copies": 3, "outline": 1.5, "spread": 0.0},
    "图推线": {"wobble_map": "<条>", "wobble_map_amount": 8.0, "tile_x": 3.0},
    "间隔不一": {"dash": 16.0, "dash_gap": 12.0, "dash_gap_vary": 1.0},
    "每笔颜色": {"copies": 6, "copies_even": True, "outline": 2.5, "spread": 10.0}
    | {"color": "#C04030", "color_range": "0.3,0.3,0.3"},
    "按画面贴图": {
        "color_image": "<格子>",
        "uv": "画面",
        "tile_x": 10.0,
        "tile_y": 10.0,
        "tile_filter": "不平滑",
    },
    "粗细图": {"width_image": "<条>", "outline": 9.0, "width_map_amount": 0.8},
    "乱挪": {"copies": 4, "shift_x_vary": 12.0, "shift_y_vary": 12.0, "outline": 1.5, "spread": 0.0},
}
TIPS = {
    "笔头边上淡": ONE | {"stamp_space": 1.4, "stamp_size": 2.5, "stamp_fade_start": 0.0},
    "笔头中间淡": ONE | {"stamp_space": 1.4, "stamp_size": 2.5, "stamp_fade_end": 0.0},
    "点排成格": MANY
    | {"stamp_space": 1.6, "stamp_size": 3.0, "stamp_point_size": 0.12, "stamp_point_vary": 0.0}
    | {"stamp_gap_x": 0.2, "stamp_gap_y": 0.3},
    "点排成格又边上淡": MANY
    | {"stamp_space": 1.6, "stamp_size": 3.0, "stamp_point_size": 0.12, "stamp_fade_start": 0.2}
    | {"stamp_gap_x": 0.15, "stamp_gap_x_vary": 1.0, "stamp_gap_y_vary": 1.0},
    "槽不均匀": ONE
    | {
        "stamp_size": 3.0,
        "stamp_groove": 0.5,
        "stamp_grooves": 7,
        "stamp_groove_vary": 1.0,
        "stamp_space": 0.3,
    },
    "笔头图拉长转角": ONE
    | {"stamp_space": 2.2, "stamp_map": "<格子>", "stamp_stretch": 3.0, "stamp_angle": 0.8},
    "笔头图减弱": ONE
    | {"stamp_space": 2.2, "stamp_size": 2.5, "stamp_map": "<格子>", "stamp_map_amount": 0.5},
    "毛笔": {"brush": "毛笔", "outline": 12.0},
    "毛笔减弱": {"brush": "毛笔", "outline": 12.0, "brush_amount": 0.4},
    "随机多画几笔": {"copies": 1, "copies_more": 6, "spread": 9.0, "outline": 1.5},
    "每笔抖得一样": {"copies": 4, "copies_even": True, "spread": 9.0, "outline": 1.5}
    | {"wobble": 6.0, "wobble_phase_vary": 0.0},
}
KINDS = {
    "普通": None,
    "卡通": ("lookdev.toon_apply", {"style": "cel", "outline": 0.0}),
    "色阶": ("lookdev.pencil_material", {}),
    "赛璐璐": ("lookdev.cel_paint", {}),
}
FINISHES = (None, "80 年代电影", "吉卜力")
COLORS = ("#D8703C", "#5B8FD0", "#E8C8B0")


def ball(name, at, radius, color="#D8703C"):
    from mrelay.lookdev import toon, toon_nodes

    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=radius, location=at)
    bpy.ops.object.shade_smooth()
    obj, mat = bpy.context.object, bpy.data.materials.new(name)
    obj.name = name
    paint = mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"]
    paint.default_value = toon_nodes.scene_color(toon.linear(color))
    obj.data.materials.append(mat)
    return obj


def grid(names, radius):
    for k, name in enumerate(names):
        ball(name, ((k % ACROSS - (ACROSS - 1) / 2) * 2.2, 0, (1 - k // ACROSS) * 2.2), radius)


def filled(how, files):
    for name, file in files.items():
        how = {k: v.replace(name, file) if isinstance(v, str) else v for k, v in how.items()}
    return how


def zones(run, files):
    grid(ZONES, 0.8)
    for name, how in ZONES.items():
        run("lookdev.pencil_material", objects=name, **filled(how, files))


def finishes(run, files):
    for row, finish in enumerate(FINISHES):
        for k, (kind, dress) in enumerate(KINDS.items()):
            names = []
            for c, color in enumerate(COLORS):
                at = ((k - 1.5) * 3.4 + (c - 1) * 1.05, 0, (1 - row) * 2.2)
                names.append(ball(f"{kind}{row}{c}", at, 0.5, color).name)
            if dress:
                run(dress[0], objects=",".join(names), **dress[1])
            if finish:
                run("lookdev.material_post", objects=",".join(names), preset=finish)


def pens(run, files, wanted=PENS):
    from mrelay.lookdev import pencil, pencil_ops, toon

    grid(wanted, 0.75)
    run("lookdev.pencil_material", objects=",".join(wanted), shade="#C8C8D0", highlight_level=0.0)
    bare = {key: 0.0 for key, *_ in pencil.KINDS} | {"pressure": "平", "split_angle": 0.0, "outline": 5.0}
    sets = {}
    for k, (name, how) in enumerate(wanted.items()):
        v = {p.name: p.default for p in pencil_ops._LINES} | bare | filled(how, files)
        sets[name] = v | {"name": name, "objects": name, "order": k + 1, "rgb": toon.linear(v["color"])}
    pencil_ops._redraw(bpy.context, sets)  # all at once: each call of the operation draws every set again


def tips(run, files):
    pens(run, files, TIPS)


SHEETS = {"材质": zones, "后处理": finishes, "笔": pens, "笔头": tips}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", choices=tuple(SHEETS))
    parser.add_argument("--width", type=int, default=1600)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    addon_utils.enable("mrelay", default_set=True)
    from mrelay.core.ops import REGISTRY
    from mrelay.lookdev import pencil_scene

    def run(op, **how):
        result = REGISTRY.invoke(op, how, bpy.context, actor="human")
        if not result.ok:
            raise SystemExit(f"{op}: {result.message}")

    for name in [args.only] if args.only else SHEETS:
        start = time.time()
        bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
        scene = bpy.context.scene
        pencil_scene.build(scene, args.width)
        for obj in [o for o in scene.objects if o.type == "MESH"]:
            bpy.data.objects.remove(obj)
        scene.camera.data.type, scene.camera.data.ortho_scale = "ORTHO", 14.5
        run("lookdev.toon_light", azimuth=0.95, elevation=0.5)
        SHEETS[name](run, pictures(args.out))
        scene.render.filepath = str(args.out / f"{name}.png")
        bpy.ops.render.render(write_still=True)
        print(f"{name}: {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
