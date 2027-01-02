# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""The table of everything that is measured on a model. A check has a code that never changes, a gate, and the
values the gate was set from: finished models on one side of it, models somebody turned down on the other.
A gate nobody has measured does not get in (tests/unit/test_asset_checks.py).

Written out for people in docs/检查规范.md by: python src/mrelay/asset/checks.py"""

from __future__ import annotations

import ast
import functools
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

STOP, TELL = "stop", "tell"  # the step does not end before it is mended; only said


@dataclass(frozen=True)
class Check:
    code: str
    step: str  # of asset.walk; "" is every step that makes parts
    what: str
    gate: float
    fix: str
    good: dict = field(default_factory=dict)  # {whose: measured}
    bad: dict = field(default_factory=dict)
    low: bool = False  # bad when below the gate, else when above it
    both: bool = False  # the sign says which way it is off; bad when further from 0 than the gate
    level: str = STOP
    kind: str = ""  # only for this kind of figure
    show: str = ".2f"
    crowd: tuple = ()  # (how many finished models it was tried on, the value 95 in 100 of them stay within)

    def fails(self, value):
        if self.both:
            return abs(value) > self.gate
        return value < self.gate if self.low else value > self.gate


TABLE = (
    Check(
        "MESH_QUADS",
        "",
        "四边面占比",
        0.95,
        "三角面和多边面改成四边面",
        {"CC0 人头": 1, "鲸鱼娘第 6 版": 1},
        {"故意做坏的样例": 0.5},
        low=True,
        show=".0%",
    ),
    Check(
        "MESH_FOLD",
        "head",
        "对折的面边数",
        0,
        "把翻过去的面摊平",
        {"CC0 人头": 0, "鲸鱼娘第 6 版": 0},
        {"故意做坏的样例": 1},
        show=".0f",
    ),
    Check(
        "MESH_EDGE3",
        "head",
        "接三个以上面的边数",
        0,
        "删掉里面多出来的面",
        {"CC0 人头": 0, "鲸鱼娘第 6 版": 0},
        {"故意做坏的样例": 1},
        show=".0f",
    ),
    Check(
        "MESH_POLE6",
        "head",
        "接六条以上边的点数",
        0,
        "把线分开走，一个点最多接五条",
        {"CC0 人头": 0, "鲸鱼娘第 6 版": 0},
        {"故意做坏的样例": 1},
        show=".0f",
    ),
    Check(
        "MESH_ZERO",
        "head",
        "缩成线或点的面数",
        0,
        "合并重叠的点",
        {"CC0 人头": 0, "鲸鱼娘第 6 版": 0},
        {"故意做坏的样例": 1},
        show=".0f",
    ),
    Check(
        "RING_EYE",
        "head",
        "眼睛外闭合环线圈数",
        3,
        "先绕眼睛搭环，再往外接",
        {"CC0 人头": 21, "素体 lady": 5, "鲸鱼娘第 6 版": 7},
        {"鲸鱼娘第 1 版": 0},
        low=True,
        show=".0f",
    ),
    Check(
        "RING_MOUTH",
        "head",
        "嘴外闭合环线圈数",
        3,
        "先绕嘴搭环，再往外接",
        {"CC0 人头": 11, "素体 lady": 4, "素体 maid": 3, "鲸鱼娘第 6 版": 6},
        {"鲸鱼娘第 1 版": 0},
        low=True,
        show=".0f",
    ),
    Check(
        "EAR_CREASE",
        "head",
        "耳根硬折线长",
        0.3,
        "耳朵前缘和耳屏顺着脸颊长出来，耳后留一道圆的沟",
        {"CC0 人头": 0.07, "素体 lady": 0.16, "素体 maid": 0.09, "鲸鱼娘第 6 版": 0.13},
        {"鲸鱼娘第 4 版": 0.72},
    ),
    Check(
        "EYE_HOLLOW",
        "head",
        "眼睛上方凹陷",
        0.08,
        "眉弓和眼眶留着，位置照解剖，做浅做圆，不要眼袋",
        {"素体 lady": -0.008, "素体 maid": 0.031, "鲸鱼娘第 6 版": 0.019},
        {"鲸鱼娘第 3 版": 0.152},
        kind="anime",
        show=".1%",
        crowd=(34, 0.08),
    ),
    Check(
        "BROW_BOW",
        "head",
        "眉高处额头从正中到眼睛上方后退",
        0.15,
        "额头像船头：正中照侧面的线不动，把眉毛上方两侧往前带成平缓的弧，用 asset.section 看截面",
        {"素体 lady": 0.118, "素体 maid": 0.103},
        {"鲸鱼娘第 3 版": 0.244},
        kind="anime",
        show=".1%",
        crowd=(34, 0.15),
    ),
    Check(
        "EYE_FORWARD",
        "head",
        "眼睛在鼻尖后面",
        0.35,
        "眼睛太靠前：眼睛、睫毛、眉毛和这一片脸一起往后，对着侧面的线",
        {"素体 lady": 0.431, "素体 maid": 0.393, "鲸鱼娘第 6 版": 0.401},
        {"鲸鱼娘第 4 版": 0.313},
        low=True,
        kind="anime",
        show=".1%",
    ),
    Check(
        "HEAD_WIDTH",
        "head",
        "正面轮廓比原画宽（负的是窄）",
        0.05,
        "正面轮廓按原画收放：只动点名的这一段，点往两侧推，正中和五官不动",
        {"鲸鱼娘第 6 版额头": 0.003, "鲸鱼娘第 6 版头顶": 0.004, "鲸鱼娘第 6 版下颌": -0.028},
        {"鲸鱼娘第 1 版额头": 0.14, "鲸鱼娘第 1 版头顶": 0.6},
        both=True,
        show="+.1%",
    ),
    Check(
        "HEAD_HIGH",
        "head",
        "头顶比原画高（负的是矮）",
        0.08,
        "只把额头以上往上或往下匀着推，脸不动",
        {"鲸鱼娘第 6 版": 0.0, "Gemini 娘的图画两遍": 0.08},
        {"Claude 娘套了鲸鱼娘的头": -0.4},
        both=True,
        show="+.2f",
    ),
    Check(
        "FOREHEAD",
        "head",
        "额头比鼻尖还靠前",
        0.0,
        "把额头和鼻根整片往后放，鼻子、眼睛不动；只退正中会拉出一道沟",
        {"38 颗成品头里最鼓的": -0.013, "鲸鱼娘第 8 版": -0.04},
        {"鲸鱼娘第 7 版": 0.098},
        show="+.3f",
    ),
    Check(
        "DRAWN_FOREHEAD",
        "head",
        "参考图自己的额头比鼻尖靠前，额头这段不再照图量",
        0.0,
        "看原画里额头是不是被头发挡着；挡着就是补画猜的，以做好的模型为准，没挡着就问用户",
        {"38 颗成品头里最鼓的": -0.013, "鲸鱼娘第 8 版": -0.04},
        {"鲸鱼娘的光头图": 0.09},
        level=TELL,
        show="+.3f",
    ),
    Check(
        "NECK_WIDTH",
        "head",
        "脖子比原画宽（负的是窄）",
        0.08,
        "脖子按原画收放，下颌线不动",
        {"Gemini 娘的图画两遍": -0.035, "同一角色的图再画两遍": 0.049},
        {"鲸鱼娘第 6 版": 0.128},
        both=True,
        show="+.1%",
    ),
    Check(
        "HEAD_PROFILE",
        "head",
        "侧面轮廓比原画靠外（负的是靠里）",
        0.03,
        "侧面轮廓对着原画的线推，鼻尖不动",
        {"鲸鱼娘第 6 版下巴": 0.021, "鲸鱼娘第 6 版额头": 0.008, "鲸鱼娘第 6 版后脑": -0.02},
        {"鲸鱼娘第 1 版额头": -0.164, "鲸鱼娘第 5 版鼻根": -0.039},
        both=True,
        show="+.1%",
    ),
    Check(
        "EYE_PLACE",
        "head",
        "眼睛开口的中心离原画",
        0.06,
        "把这只眼睛连同睫毛、眼窝整个挪到原画的位置",
        {"鲸鱼娘第 6 版": 0.017, "Claude 娘的图画两遍": 0.01},
        {"Claude 娘套了鲸鱼娘的脸": 0.08},
        show=".1%",
    ),
    Check(
        "FACE_SAME",
        "head",
        "这张脸的图和别的角色差多少",
        0.12,
        "两个角色几乎是同一张脸：先核对素材是不是照了别人的脸画的；原画本来就像，就不用管",
        {"Claude 娘和鲸鱼娘": 0.364, "Claude 娘和 Gemini 娘": 0.345},
        {"Claude 娘套了鲸鱼娘的脸": 0.089, "Gemini 娘和鲸鱼娘": 0.106},
        low=True,
        level=TELL,
        kind="anime",
    ),
    Check(
        "MOUTH_SLIT",
        "head",
        "口腔深度",
        0.25,
        "从唇缝往里接口腔，再放牙和舌头",
        {"CC0 人头": 0.56, "素体 lady": 0.63, "素体 maid": 0.64, "鲸鱼娘第 6 版": 0.85},
        {"鲸鱼娘第 4 版": 0.2},
        low=True,
        level=TELL,
    ),
    Check(
        "CAGE_HEAVY",
        "head",
        "低面头的面数",
        3000,
        "先用低面调形状，顺滑交给细分",
        {"素体 lady": 2017, "素体 maid": 2033, "鲸鱼娘第 6 版": 1888},
        {"鲸鱼娘第 1 版": 10866},
        level=TELL,
        show=".0f",
    ),
    Check(
        "IRIS_CARVED",
        "head",
        "虹膜偏离平面多少（占虹膜高）",
        0.2,
        "游戏的虹膜是一张浅碟，瞳孔画在贴图上，别雕：用 asset.eyes 照分层图重做",
        {"37 颗成品头的中位数": 0.077, "鲸鱼娘第 11 版": 0.055},
        {"鲸鱼娘第 10 版": 0.501},
        kind="anime",
        crowd=(37, 0.128),
    ),
    Check(
        "EYE_HEAVY",
        "head",
        "一只眼的三角面数",
        1500,
        "眼睛不用细分，面数留给轮廓：用 asset.eyes 照分层图重做",
        {"36 颗成品头的中位数": 550, "鲸鱼娘第 11 版": 410},
        {"鲸鱼娘第 10 版": 12992},
        level=TELL,
        kind="anime",
        show=".0f",
        crowd=(36, 828),
    ),
    Check(
        "AROUND_FACE",
        "head",
        "绕头一圈，脸的轮廓离四视图多远（下巴到眼为 1）",
        0.08,
        "看是哪个角度哪一段，只把那一段的面推到线上；别的角度要一起重量",
        {"鲸鱼娘第 11 版正面额头": 0.025, "鲸鱼娘下脸前移的试验版侧面": 0.034},
        {"鲸鱼娘第 11 版侧面下巴": 0.104, "鲸鱼娘第 7 版侧面下巴": 0.153},
        show=".1%",
    ),
    Check(
        "AROUND_NECK",
        "head",
        "绕头一圈，脖子前后两条线离四视图多远（下巴到眼为 1）",
        0.14,
        "脖子整段前后挪，别单推一面；45 度图和侧面图自己对不上时，以侧面图为准",
        {"鲸鱼娘第 11 版侧面": 0.116, "鲸鱼娘下脸前移的试验版 45 度": 0.133},
        {"鲸鱼娘第 7 版侧面": 0.153, "第 11 版，脖子故意后移": 0.228},
        level=TELL,
        show=".1%",
    ),
    Check(
        "LOWER_FACE",
        "head",
        "侧面看，嘴比额头靠后多少（下巴到眼为 1）",
        0.2,
        "下半张脸缩进去了：从鼻子到下巴整段往前带，脖子跟着走",
        {"35 颗成品头的中位数": 0.089, "35 颗成品头里最大的": 0.194, "鲸鱼娘第 11 版": 0.137},
        {"鲸鱼娘第 7 版": 0.273},
        show=".2f",
    ),
    Check(
        "AROUND_EVEN",
        "head",
        "左右两边的轮廓差多少（下巴到眼为 1）",
        0.03,
        "一边被单独推过：用 asset.mend 照好的那边补；故意不对称的角色可以不改",
        {"鲸鱼娘第 11 版": 0.0, "鲸鱼娘第 7 版": 0.0},
        {"第 11 版，故意只鼓一边": 0.116},
        level=TELL,
        show=".3f",
    ),
    Check(
        "CHEEK_DENT",
        "head",
        "脸颊上有一小段往里弯（下巴到眼为 1）",
        0.008,
        "脸颊处处往外鼓。只有一边这样用 asset.mend；两边都有用 asset.fill，再看灰模",
        {"35 颗成品头里最大的": 0.001, "鲸鱼娘第 11 版": 0.0},
        {"第 11 版，故意凹 0.06": 0.013, "第 11 版，故意凹 0.13": 0.04},
        show=".3f",
    ),
    Check(
        "AROUND_ODD",
        "head",
        "九个机位扫整张面，比成品头平常的差别大几倍",
        7,
        "照说的机位和高度去看那块面：凹了、鼓了，或者整段前后错了",
        {"35 颗成品头里最怪的": 5.0, "鲸鱼娘第 11 版": 3.9},
        {
            "鲸鱼娘第 7 版": 13.9,
            "第 11 版，脸颊故意凹进去": 12.0,
            "第 11 版，下巴两边故意坠下来（只有仰拍看得出）": 8.5,
        },
        show=".1f",
    ),
    Check(
        "VIEW_ROLL",
        "",
        "正面图的头歪了几度",
        8,
        "这是一张有姿势的图，不是视图：另画一张站正的 T 姿或 A 姿正面图",
        {"鲸鱼娘四视图": 0.25, "Claude 娘四视图": 0.25, "Gemini 娘四视图": 0.25},
        {"自己的头转歪 10 度": 10.0},
    ),
    Check(
        "VIEW_TURN",
        "",
        "正面图的脸转了几度",
        6,
        "脸朝着旁边，深度没法从这张图里读：另画一张朝正前方的",
        {"鲸鱼娘四视图": 0.19, "Claude 娘四视图": 0.21, "Gemini 娘四视图": 0.59},
        {"自己的头转开 15 度": 13.4},
    ),
    Check(
        "VIEW_LEVEL",
        "",
        "各视图眼睛高低差（占头顶到脖子）",
        0.025,
        "几张图不是同一个头，或者有一张在抬头低头：重画高低对不上的那张",
        {"鲸鱼娘四视图": 0.010, "Claude 娘四视图": 0.007, "Gemini 娘四视图": 0.007},
        {"自己的头，一张平视一张抬头 10 度": 0.037},
        show=".3f",
    ),
    Check(
        "VIEW_BACK",
        "",
        "背面和正面的头宽差",
        0.12,
        "背面的头宽和正面对不上：照正面的轮廓重画背面。拿 45 度图当背面只差 6% 到 8%，这项查不出，要自己看一眼",
        {"鲸鱼娘四视图": 0.027, "Claude 娘四视图": 0.045, "Gemini 娘四视图": 0.052},
        {"画的椭圆头，背面宽两成": 0.21},
        level=TELL,
        show=".1%",
    ),
    Check(
        "PART_MISSING",
        "",
        "零件表上有、场景里没有的件",
        0,
        "把这一件做出来。确实不要，要先改零件表，并写明原画上的依据",
        {"成品角色一": 0, "成品角色二": 0, "成品角色三": 0},
        {"Claude 娘 2027-01-01：白飘带": 1},
        show=".0f",
    ),
    Check(
        "LAYER_SHARED",
        "",
        "和别的件共用一张网",
        0,
        "表上是两件，场景里是同一个对象：拆开，每一层单独做",
        {"成品角色一": 0, "成品角色二": 0, "成品角色三": 0},
        {"Claude 娘 2027-01-01：白裙和底边荷叶": 1},
        show=".0f",
    ),
    Check(
        "PART_BALL",
        "",
        "拿圆球、方块顶替的面积",
        0.5,
        "照原画把真的形状做出来：结有布的折面，花瓣有尖有折，流苏是一根根的穗。原画里本来就是圆珠的，在零件表上写 round",
        {"成品角色一的衣服": 0.0, "成品角色二的衣服": 0.0, "成品角色三的配饰": 0.0008},
        {
            "Claude 娘 2027-01-01：蝴蝶结": 1.0,
            "Claude 娘 2027-01-01：花瓣": 1.0,
            "Claude 娘 2027-01-01：耳环": 1.0,
        },
        show=".0%",
    ),
    Check(
        "LAYER_OUT",
        "",
        "里层从外层戳出来的面积",
        0.06,
        "把外层推出来或把里层收进去（vision.push），再查一遍；大片戳出来是版型错，回去改版型",
        {"成品角色一，衣服和丝袜": 0.008, "成品角色二，衣服": 0.022, "成品角色三，裙子和丝袜": 0.026},
        {"Claude 娘 2027-01-01：黑裙穿外罩裙": 0.163, "Claude 娘 2027-01-01：白裙穿黑裙": 0.155},
        show=".1%",
    ),
    Check(
        "PART_AIR",
        "",
        "离最近的东西多远（占身高）",
        0.01,
        "悬在半空：移到它该挂的地方，挂钩、细绳也要做出来",
        {"成品角色一": 0.0033, "成品角色二": 0.0045, "成品角色三": 0.0},
        {"Claude 娘 2027-01-01：左耳环": 0.0175, "Claude 娘 2027-01-01：右耳环": 0.0216},
        show=".1%",
    ),
    Check(
        "HAND_FINGERS",
        "",
        "手指少了或多了几根",
        0,
        "把手单独拆出来看：拇指不能是一截木桩，手指不能连成一片。照标准素体的手捏，手腕接回原来的前臂",
        {"标准素体八具，16 只手": 0, "没参与定门槛的素体三具，6 只手": 0},
        {"Claude 娘 2027-01-02：左手": 1, "Claude 娘 2027-01-02：右手": 1},
        show=".0f",
    ),
    Check(
        "HAND_EVEN",
        "",
        "第二长的手指比最长的短多少",
        0.2,
        "食指、中指、无名指差不多长，小指短一点。某一根特别长，多半是别的手指没分开",
        {"标准素体八具，最差的一只手": 0.1, "没参与定门槛的素体三具，最差": 0.07},
        {"Claude 娘 2027-01-02：左手": 0.38, "Claude 娘 2027-01-02：右手": 0.39},
        show=".0%",
    ),
)
BY_CODE = {c.code: c for c in TABLE}


def found(code, value, of="", where=None):
    """One measurement, kept whether it is good or not."""
    return {"code": BY_CODE[code].code, "value": round(float(value), 4), "of": of, "where": where}


def judged(measures, kind="anime", level=STOP):
    """What fails, in words an agent can act on."""
    out = []
    for m in measures:
        c = BY_CODE[m["code"]]
        if c.level != level or (c.kind and c.kind != kind) or not c.fails(m["value"]):
            continue
        said = f"[{c.code}] {m['of'] + '：' if m['of'] else ''}{c.what} {m['value']:{c.show}}，"
        said += f"{'至少' if c.low else '上下最多差' if c.both else '最多'} {c.gate:{c.show}}"
        said += f"（做得好的 {_range(c)}）" if len(set(c.good.values())) > 1 else ""
        said += f"，在 {m['where']}" if m["where"] else ""
        out.append(f"{said}。{c.fix}")
    return out


def row(measures):
    """{code, or code and part: value}, for the record of a try: the same columns every time."""
    return {m["code"] + (f"/{m['of']}" if m["of"] else ""): m["value"] for m in measures}


def worse(before, now):
    """What moved to the bad side since the last look by more than a fifth of its gate, even if it still passes:
    mending one place often spoils another."""
    return _moved(before, now, 1)


def better(before, now):
    """The same for what moved to the good side."""
    return _moved(before, now, -1)


def _moved(before, now, way):
    out = []
    for key in now.keys() & before.keys():
        c = BY_CODE[key.split("/")[0]]
        old, new = (abs(q[key]) if c.both else q[key] for q in (before, now))
        step = way * ((old - new) if c.low else (new - old))
        if step > max(abs(c.gate) * 0.2, 1e-9):
            out.append(f"[{key}] {c.what} {before[key]:{c.show}} → {now[key]:{c.show}}")
    return sorted(out)


@functools.cache
def version():
    """The sign of the set of checks: another one when a check is added, or when something is measured in another way
    (read from the code that measures, without its words). A gate that moves changes no measurement."""
    sign = hashlib.sha256(repr(sorted(c.code for c in TABLE)).encode())
    for name in ("wires.py", "wires_ops.py", "whole.py"):
        tree = ast.parse(Path(__file__).with_name(name).read_text("utf-8"))
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            first = body[0] if isinstance(body, list) and body else None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                first.value = ast.Constant(None)
        sign.update(ast.dump(tree).encode())
    return sign.hexdigest()[:8]


def _range(c):
    low, high = min(c.good.values()), max(c.good.values())
    return f"{low:{c.show}}～{high:{c.show}}" if low != high else f"{low:{c.show}}"


def document():
    lines = [
        "| 编号 | 哪一步 | 量什么 | 门槛 | 做得好的 | 被退回的 | 轻重 |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in TABLE:
        good, bad = ("、".join(f"{k} {v:{c.show}}" for k, v in q.items()) for q in (c.good, c.bad))
        crowd = f"{c.crowd[0]} 个里 95% 在 {c.crowd[1]:{c.show}} 以内" if c.crowd else "还没试"
        lines.append(
            f"| `{c.code}` | {c.step or '每一步'} | {c.what}{'（只查二次元）' if c.kind == 'anime' else ''} "
            f"| {'≥' if c.low else '±' if c.both else '≤'} {c.gate:{c.show}} | {good} | {bad} | {crowd} | {'拦下' if c.level == STOP else '提醒'} |"
        )
    return "\n".join(lines)


START, END = "<!-- 检查表开始，由 checks.py 写出 -->", "<!-- 检查表结束 -->"


def written(text):
    """The page with the table as it is now."""
    before, rest = text.split(START)
    return f"{before}{START}\n\n{document()}\n\n{END}{rest.split(END)[1]}"


if __name__ == "__main__":
    page = Path(__file__).parents[3] / "docs" / "检查规范.md"
    page.write_text(written(page.read_text("utf-8")), "utf-8", newline="\n")
