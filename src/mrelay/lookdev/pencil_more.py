# SPDX-License-Identifier: GPL-3.0-only
"""The finer settings of a pen: how much each thing differs from stroke to stroke, own curves, own maps."""

from __future__ import annotations

from ..core.ops import Param
from . import pencil_stamp

WRAPS = {"重复": "REPEAT", "只画一次": "CLIP", "边缘拉长": "EXTEND", "镜像": "MIRROR"}
FILTERS = {"平滑": "Linear", "不平滑": "Closest", "更平滑": "Cubic"}
SCREEN = "画面"  # in place of the name of a UV layer: the picture itself


def _share(name, text, default=0.0, high=1.0):
    return Param(name, "float", text, default=default, min=0.0, max=high)


def _curve(name, text):
    return Param(name, "str", f"{text}，如 0=1,0.5=0.8,1=0", default="")


PARAMS = (
    _share("soft", "线边发虚的程度"),
    _share("brush_amount", "笔触图的强弱，自带的笔刷也算；0 为没有纹理", 1.0),
    Param("start_open", "bool", "没闭合的线也从 start_angle 指的那边起笔", default=False),
    _curve("fade_curve", "透明度从起笔到收笔的曲线"),
    _curve("far_points", "粗细随距离变的曲线，横为远近，竖为从 far_width 到原样"),
    _share("alpha_near", "透明度从这个距离开始变", high=1e6),
    _share("alpha_far", "透明度到这个距离变到头；0 为和粗细共用 near、far", high=1e6),
    Param("alpha_measure", "str", "透明度的距离从这个物体量起；留空和粗细一样", default=""),
    _curve("alpha_points", "透明度随距离变的曲线"),
    Param("grow_start", "int", "从这一帧开始把线一笔一笔画出来", default=0, min=-100000, max=100000),
    Param(
        "grow_end",
        "int",
        "到这一帧画完；不大于 grow_start 就一直是画好的",
        default=0,
        min=-100000,
        max=100000,
    ),
    _share("grow_apart", "各笔先后错开多少；0 为一起画，1 为一笔接一笔"),
    _share("copies_vary", "重复的笔有多少没画"),
    Param("copies_more", "int", "每条线随机再多画几笔，最多这么多", default=0, min=0, max=12),
    Param("copies_even", "bool", "重复的笔排得一样宽，像梳子；关掉是乱的", default=False),
    _share("shift_vary", "每一笔往里往外多挪的像素", high=200.0),
    _share("shift_x_vary", "每一笔左右多挪的像素", high=1000.0),
    _share("shift_y_vary", "每一笔上下多挪的像素", high=1000.0),
    _share("wobble_vary", "手抖大小每笔不一的程度"),
    _share("wobble_length_vary", "手抖来回长短每笔不一的程度"),
    Param("wobble_phase", "float", "手抖从哪里开始，几个来回", default=0.0, min=-1000.0, max=1000.0),
    _share("wobble_phase_vary", "每一笔手抖从不同地方开始的程度；0 为每笔抖得一样", 1.0),
    Param("wobble_map", "path", "用这张图推线，中灰不动，白的往外黑的往里", default=""),
    _share("wobble_map_amount", "图最多推多少像素", 5.0, 200.0),
    _share("dash_gap_vary", "虚线间隔不一的程度，和长短分开算"),
    Param("color_range", "str", "每一笔颜色差多少，三个数，如 0.05,0.2,0.2", default=""),
    Param("color_range_mode", "enum", "三个数是什么", default="HSV", choices=("HSV", "RGB")),
    _share("width_map_amount", "粗细图的强度", 1.0),
    _share("color_map_amount", "线色图的强度", 1.0),
    Param("tile_x", "float", "图横着重复几次", default=1.0, min=0.001, max=1000.0),
    Param("tile_y", "float", "图竖着重复几次", default=1.0, min=0.001, max=1000.0),
    Param("tile_move_x", "float", "图横着挪多少", default=0.0, min=-1000.0, max=1000.0),
    Param("tile_move_y", "float", "图竖着挪多少", default=0.0, min=-1000.0, max=1000.0),
    Param("tile_wrap", "enum", "图用完了怎么办", default="重复", choices=tuple(WRAPS)),
    Param("tile_filter", "enum", "图放大时怎么取色", default="平滑", choices=tuple(FILTERS)),
    *pencil_stamp.PARAMS,
)
PICTURES = ("wobble_map", "stamp_map")
CURVES = ("fade_curve", "far_points", "alpha_points")


def ranges(text):
    if not text.strip():
        return None
    try:
        found = [float(x) for x in text.replace("，", ",").split(",")]
    except ValueError:
        found = []
    if len(found) != 3 or not all(0 <= x <= 1 for x in found):
        raise ValueError(f"color_range 要写成三个 0 到 1 的数，如 0.05,0.2,0.2；看不懂：{text}")
    return found


def spread_color(g, v, color, dice):
    """Another colour for every stroke, within a range for each of three parts."""
    much = ranges(v["color_range"])
    if not much:
        return color
    mode = v["color_range_mode"]
    parts = g.node("FunctionNodeSeparateColor", {0: color}, None, mode=mode).outputs
    out = {}
    for k in range(3):
        value = g.add(parts[k], dice(-much[k], much[k], 51 + k))
        turns = mode == "HSV" and k == 0
        out[k] = g.math("FRACT", g.add(value, 1.0)) if turns else g.between(value, 0.0, 1.0)
    return g.node("FunctionNodeCombineColor", out, mode=mode)
