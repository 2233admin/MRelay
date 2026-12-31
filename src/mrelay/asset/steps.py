# SPDX-License-Identifier: GPL-3.0-only
"""The way through a whole figure. The first step covers everything; each later one replaces some covers by the
real thing, and the whole figure is looked at after every step. No step locks another part away: what looks
worst may be taken up again at any time."""

from __future__ import annotations

from ..vision import parcel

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
HAIR, CLOTHES, WORN = "头发", "衣服", "鞋袜"
OFF = 0.02  # of the figure's height: a part further off or that much larger or smaller is named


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
    return {"step": NAMES[0], "seen": []}


def left(step, covers):
    """The covers that have to go before this step is done; those of earlier steps too."""
    if step == "cover":
        return []
    upto = NAMES[: NAMES.index(step) + 1]
    return [p for p in covers if step_of(p) in upto]


def missing(wanted, have):
    return [p for p in wanted if p not in have]


def off(cards, boxes):
    """[(part, what is off, by how much)], the worst first. `boxes` {part: (low corner, high corner)} in
    heights of the figure."""
    out = []
    for part, (low, high) in boxes.items():
        card = cards.get(part)
        if not card or card.get("unit") != "身高":
            continue
        for i, axis in enumerate("xyz"):
            if axis not in card["size"] or axis not in card["at"]:
                continue
            for what, is_, should in (
                ("大小", high[i] - low[i], card["size"][axis]),
                ("位置", (high[i] + low[i]) / 2, card["at"][axis]),
            ):
                if abs(is_ - should) > OFF:
                    out.append((part, f"{axis} 方向的{what}", round(float(is_ - should), 3)))
    return sorted(out, key=lambda q: -abs(q[2]))


def on(state, seen, print_, drawn):
    """The state after a step has been looked at. `print_` marks the figure as it is, `drawn` the figure in the
    last picture: whoever changed something since then has not seen it."""
    if not seen.strip() or len(seen.strip()) < 6:
        raise ValueError("seen 要写看到了什么，不要只写“可以”")
    if print_ != drawn:
        raise ValueError("出图以后又改过，先不带 seen 再跑一次，看新图")
    i = NAMES.index(state["step"])
    done = [*state["seen"], {"step": state["step"], "seen": seen.strip()}]
    return state | {"step": NAMES[min(i + 1, len(NAMES) - 1)], "seen": done}
