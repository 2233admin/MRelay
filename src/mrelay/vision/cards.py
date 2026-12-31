# SPDX-License-Identifier: GPL-3.0-only
"""What a modeller has to know of every part: how large it is in all three directions, where it sits, what to
make it of, and its views side by side at one scale. Numbers are in Blender's axes for a figure that faces -Y
with its feet on the ground: X to its left, Y to its back, Z up."""

from __future__ import annotations

import numpy as np

from . import palette, parcel, stack

# from which side a view shows the figure: (axis its width runs along, which way)
ACROSS = {
    "front": ("x", 1),
    "face": ("x", 1),
    "back": ("x", -1),
    "left": ("y", 1),
    "faceleft": ("y", 1),
    "right": ("y", -1),
}
MAKE = {
    "face": "头部网格的外形，正面和侧面两张一起推",
    "brow": "贴着额头的细长面片，或画进脸贴图",
    "lid": "眼皮网格上的一道折线，或画进脸贴图",
    "lashup": "沿上眼皮走的一条弯片，有厚度；一根根尖另做",
    "lashlow": "沿下眼皮的细片，或画进脸贴图",
    "highlight": "虹膜贴图上单独一层，或虹膜前的小面片",
    "pupil": "虹膜贴图的一部分",
    "iris": "贴在凹进去的眼球面上的贴图；图是完整的，眼皮的网格自然会挡住它",
    "eyewhite": "眼窝里的弯面，形状就是眼皮开口",
    "nose": "高低照侧脸轮廓做进头部网格，颜色进脸贴图",
    "mouth": "头部网格上的口缝，颜色进脸贴图",
    "blush": "脸贴图",
    "emblem": "衣服贴图",
    "hair": "一束一个有体积的实体，照 locks 里的编号、边界和前后做",
    "shoe": "实心网格：鞋面、鞋底、跟、带子分开",
    "sock": "贴着腿的一层，口上的褶边另做",
    "head": "头部网格；五官看“五官”格",
    "hand": "素体的手，对大小和姿势",
    "leg": "素体的腿，对大小",
    "body": "素体，对大小",
}
# the operations that build it here; where there is none the part is modelled by hand in Blender
WITH = {
    "face": "character.figure_make, character.face_fit",
    "hair": "groom.views, groom.edges, groom.over, groom.check",
    "hair_back": "groom.views, groom.fall, groom.layer, groom.check",
    "head": "character.figure_make, character.face_fit",
    "body": "character.body_fit",
    "hand": "character.body_fit",
    "leg": "character.body_fit",
    "sock": "character.fitted",
    "glove": "character.fitted",
    "headwear": "character.trim",
    "bow": "character.trim",
    "emblem": "character.bake",
}
WITH_GROUP = {
    "五官": "character.face_fit, lookdev.toon_face_sdf",
    "衣服": "tailor.dress, tailor.layer, tailor.solve",
}
BY_GROUP = {
    "五官": "头部网格或脸贴图",
    "头发": MAKE["hair"],
    "身体": "实心网格，根部接进身体",
    "衣服": "有厚度的布面；荷叶边、带子另做网格",
    "鞋袜": MAKE["shoe"],
    "道具": "单独的实心小网格",
}


def make(name):
    kind = name.split("_")[0]
    return MAKE.get(kind) or BY_GROUP[parcel.group(name)]


def using(name):
    """The operations for a part, or nothing where it has to be modelled by hand."""
    kind = name.split("_")[0]
    return WITH.get(name) or WITH.get(kind) or WITH_GROUP.get(parcel.group(name), "")


def gathered(views):
    """{part: card} out of `views`: {view: {part: its row in the list}}. A face from close by is measured by
    the head, so its cards stand for themselves; a small thing cut out of a drawing has a shape and no
    place."""
    cards = {}
    for seen, parts in views.items():
        for name, row in parts.items():
            card = cards.setdefault(
                name, {"label": row["label"], "group": row["group"], "make": make(name), "with": using(name)}
            )
            card.setdefault("seen", {})[seen] = row
    for name, card in cards.items():
        seen = card["seen"]
        scale = "头高" if set(seen) & set(parcel.FACES) else "身高"
        if set(seen) <= {parcel.DETAIL}:
            card["size"] = card["at"] = card["unit"] = None
            continue
        card["unit"] = scale
        reach = {}
        for view, row in seen.items():
            if view not in ACROSS:
                continue
            left, low, right, top = row["box_in_figure"]
            axis, way = ACROSS[view]
            reach.setdefault(axis, sorted((left * way, right * way)))  # the first view given has the say
            reach.setdefault("z", [low, top])
        other = name[:-2] + {"_L": "_R", "_R": "_L"}.get(name[-2:], "")
        twin = cards.get(other) if other != name else None
        side = next((v for v in ("faceleft", "left", "right") if twin and v in twin["seen"]), None)
        if "y" not in reach and "x" in reach and side:  # as deep as the other one of the pair
            left, _, right, _ = twin["seen"][side]["box_in_figure"]
            way = ACROSS[side][1]
            reach["y"] = sorted((left * way, right * way))
            card["depth_from"] = other
        card["size"] = {q: round(b - a, 4) for q, (a, b) in sorted(reach.items())}
        card["at"] = {q: round((a + b) / 2, 4) for q, (a, b) in sorted(reach.items())}
        lacks = [axis for axis in "xyz" if axis not in reach]
        if lacks:
            card["lacks"] = {"x": "没有正面或背面，宽度不知道", "y": "没有侧面，厚度不知道"}[lacks[0]]
        if twin:
            card["mirror"] = other
    return cards


def drawn(shots, high=560, gap=40):
    """The views of one part side by side at one scale, every height level with the others: `shots` is
    [(close-up, its box in the frame of the figure, pixels of the close-up for one height of the figure)]."""
    low, top = min(q[1][1] for q in shots), max(q[1][3] for q in shots)
    wide = max(q[1][2] - q[1][0] for q in shots)
    k = high / max(top - low, wide)  # pixels for one height of the figure
    cell = round(wide * k) + gap, round((top - low) * k) + gap
    out = np.full((cell[1], cell[0] * len(shots), 3), 0.62)
    for i, (picture, box, own) in enumerate(shots):
        q = stack.moved(
            picture, k / own, round((top - (box[1] + box[3]) / 2) * k + gap / 2 - cell[1] / 2), 0, cell[::-1]
        )
        part = out[:, i * cell[0] : (i + 1) * cell[0]]
        part[:] = q[..., :3] * q[..., 3:] + part * (1 - q[..., 3:])
        part[:, 0] = 0.45
    return out


def written(cards):
    """The cards as a table to be read before building."""
    out = [
        "# 建模清单",
        "",
        "坐标按 Blender：角色面朝 -Y，脚踩 Z=0，X 朝角色的左手，Y 朝背后。"
        "单位是身高（乘上模型的身高就是米数）；五官的单位是头顶到下巴，Z 从下巴量。",
        "宽、深、高是这件占的外框。“三视”里有同名的图：各视图同一比例、同一高度并排。"
        "“盒子”里是每个视图放到最大的单件图。",
        "",
        "## 照这个顺序做",
        "",
        "1. 素体和头：先让身高、手脚、头的大小对上“身体”格的数。",
        "2. 五官：脸底、眼白的开口、睫毛，再贴虹膜。左右照 mirror 镜像，颜色各用各的。",
        "3. 头发：后发、鬓发、前发，由里到外；每束的编号、边界和谁压谁在各视图 locks 文件夹的 locks.json。",
        "4. 衣服、鞋袜，由里到外；最后是道具，大小看它所在那件的图。",
        "5. 每做完一格，从正面、侧面、背面渲灰模，和“三视”里的图同比例比，对不上就改，再做下一格。",
        "",
        "",
    ]
    for group in parcel.GROUPS:
        own = [(n, c) for n, c in cards.items() if c["group"] == group]
        if not own:
            continue
        out += [
            f"## {group}",
            "",
            "| 件 | 名字 | 视图 | 宽 X | 深 Y | 高 Z | 中心 X, Y, Z | 做成什么 | 用哪条命令 |",
            "|" + "---|" * 9,
        ]
        for name, card in own:
            size, at = card["size"] or {}, card["at"] or {}
            views = "、".join(parcel.VIEWS[v] for v in card["seen"])
            numbers = [f"{size[q]:.3f}" if q in size else "—" for q in "xyz"]
            made = f"{card['make']} | {card['with'] or '没有现成的，直接建网格'}"
            centre = ", ".join(f"{at[q]:.3f}" if q in at else "—" for q in "xyz")
            out.append(f"| {card['label']} | {name} | {views} | {' | '.join(numbers)} | {centre} | {made} |")
        out.append("")
    painted = [(c, c["colours"]) for c in cards.values() if c.get("colours", {}).get("paints")]
    if painted:
        out += [
            "## 色表",
            "",
            "从图上量的 sRGB。上色以这里为准：底色、一号影、二号影、高光直接填进 lookdev.cel_paint 的 "
            "base、shade、deep、light。带“从上到下”的是渐变。",
            "",
            "| 件 | 颜色 |",
            "|---|---|",
        ]
        out += [f"| {card['label']} | {palette.said(told)} |" for card, told in painted]
        out.append("")
    return "\n".join(out)
