# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""The way through a whole figure. The first step covers everything; each later one replaces some covers by the
real thing, and the whole figure is looked at after every step. Until `surface` it is looked at in clay only:
colour hides a shape that is wrong. No step locks another part away: what looks
worst may be taken up again at any time."""

from __future__ import annotations

from ..vision import parcel, pixels

STEPS = (  # name, what it is called, what to look at when it is done
    ("cover", "大形", "头身比例、每件的位置和大小；远看认不认得出是她"),
    ("head", "头和脸", "脸型、五官的位置和神情；正面、侧面、斜侧都要像"),
    ("hair", "头发", "整团的外形先对，再看宽窄不同的发束；不留缝，不像管子"),
    ("clothes", "衣服和手", "腰身、裙摆的弧、袖子和肩的接口；褶边有起伏，布有厚度"),
    ("extras", "鞋袜和配饰", "鞋型、袜口、头饰、耳朵、尾巴；都贴着身上，没有悬空"),
    ("surface", "配色和描边", "颜色照色表，阴影干净，轮廓线连贯"),
    ("last", "回头修", "站远看哪里最难看，就回去改哪一件"),
)
NAMES = [name for name, *_ in STEPS]
ROUNDS = (  # each of the steps that make parts goes over them three times, from far to near
    ("整块", "只看外轮廓和体积，先不分细件；正面、侧面、背面的边都落在原画的线上"),
    ("分层", "谁在上谁在下、在哪里断开、压着哪里；每一层的边对原画的线"),
    ("细节", "转折、褶、厚度、尖怎么收；只看灰模也读得出来，再看布线顺不顺"),
)
MADE = ("head", "hair", "clothes", "extras")
COLOURED = ("surface", "last")
HAIR, CLOTHES, WORN = "头发", "衣服", "鞋袜"
OFF = 0.008  # of the figure's height: an edge this near the drawn one counts as on it
SHARE = 0.15  # of what is drawn of a part: more than this lacking or too much is named
SIDES = {"front": "正面", "left": "侧面", "back": "背面", "front45": "斜侧"}


def step_of(part):
    """In which step a part stops being a cover."""
    group = parcel.group(part)
    kind = part[:-2] if part[-2:] in ("_L", "_R") else part
    if kind in ("head", "face") or group == "五官":
        return "head"
    if group == HAIR:
        return "hair"
    if group == CLOTHES or kind == "hand":
        return "clothes"
    return "extras"


def new():
    return {"step": NAMES[0], "round": 0, "seen": []}


def left(step, covers):
    """The covers that have to go before this step is done; those of earlier steps too."""
    if step == "cover":
        return []
    upto = NAMES[: NAMES.index(step) + 1]
    return [p for p in covers if step_of(p) in upto]


def missing(wanted, have):
    return [p for p in wanted if p not in have]


def near(step, wanted, away=()):
    """The parts to look at closely after this step; in the last one those that are furthest off the drawings."""
    if step == "head":
        return [p for p in wanted if p in ("head", "face")]
    if step in ("cover", "surface"):
        return [p for p in wanted if step_of(p) == "head" or p == "headwear"]
    if step == "last":
        return list(dict.fromkeys(q[0] for q in away))[:1]
    if step == "clothes":
        return [p for p in wanted if step_of(p) == step and p[:-2] not in ("hand", "sleeve")]
    return [p for p in wanted if step_of(p) == step]


def off(ids, drawn, made, scale):
    """[(part, side, share lacking, share too much)], the worst first: where the drawings show a part against
    where the figure shows it. `drawn`, `made` {side: number of the part at each pixel}, `ids` {part: number},
    `scale` pixels to the height of the figure. Edges may be a little off; where the drawing shows something
    that belongs to no part (-1) nothing is said."""
    slack, out = max(1, round(OFF * scale)), []
    for side in drawn:
        for part, number in ids.items():
            should, is_ = drawn[side] == number, made[side] == number
            if should.sum() < (4 * slack) ** 2:
                continue
            lack = should & ~pixels.grown(is_, slack)
            much = is_ & (drawn[side] >= 0) & ~pixels.grown(should, slack)
            lack, much = (round(float(q.sum() / should.sum()), 2) for q in (lack, much))
            if max(lack, much) > SHARE:
                out.append((part, SIDES[side], lack, much))
    return sorted(out, key=lambda q: -max(q[2:]))


def on(state, seen, print_, drawn):
    """The state after a step has been looked at. `print_` marks the figure as it is, `drawn` the figure in the
    last picture: whoever changed something since then has not seen it."""
    if not seen.strip() or len(seen.strip()) < 6:
        raise ValueError("seen 要写看到了什么，不要只写“可以”")
    if print_ != drawn:
        raise ValueError("出图以后又改过，先不带 seen 再跑一次，看新图")
    step, turn = state["step"], state.get("round", 0)
    done = [*state["seen"], {"step": step, "round": turn, "seen": seen.strip()}]
    if step in MADE and turn + 1 < len(ROUNDS):
        return state | {"round": turn + 1, "seen": done}
    return state | {"step": NAMES[min(NAMES.index(step) + 1, len(NAMES) - 1)], "round": 0, "seen": done}


def told(state):
    """What the step is called and what to look at now."""
    _, name, look = STEPS[NAMES.index(state["step"])]
    if state["step"] not in MADE:
        return f"{name}：{look}"
    turn, what = ROUNDS[state.get("round", 0)]
    first = ""
    if state["step"] == "head" and not state.get("round"):
        first = "动手前先用 asset.wires 看参考怎么布线。先用少量四边面把环线搭对：两只眼睛和嘴各绕几圈，再顺着鼻梁、脸颊、下巴接起来；布线对了再挪点调形状。分级细分：低面调准大形，细分一级看平顺，再细分一级只修局部，每一级看准了才到下一级。"
    return f"{name}，第 {state.get('round', 0) + 1} 遍{turn}：{first}{what}。{look}"
