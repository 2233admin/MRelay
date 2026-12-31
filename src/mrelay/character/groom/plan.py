# SPDX-License-Identifier: GPL-3.0-only
"""`groom.plan`: what every lock is for, written down before it is made, and held against the hair afterwards.

Somebody who makes hair by hand decides first which lock leads, what lies over what and what shows through the gaps.
Without that step one starts mending pixels on a finished head. A thought that nobody checks changes nothing either, so
the plan is not prose: every line of it is something `groom.steps` can measure.
"""

from __future__ import annotations

import json

import numpy as np

from ...core.ops import REGISTRY, Operation, Param, Result

KEY = "mrelay_hair_plan"  # on the scene
ROLES = {  # in the order they are made
    "定势": "最大的一束，定旋和走向：先只看它的弧和它盖住多少",
    "轮廓": "撑外形：转到侧面和背面看剪影",
    "过渡": "压在大束下面填空：看它的边有没有收进去",
    "托底": "里层，缝里露出来的那层：看缝后面还有没有皮肤",
    "特征": "认得出是谁的那几样：和画并排看",
    "打散": "细的小的，破掉整齐：最后做，看是不是太多太匀",
}
SAME = 0.12  # neighbours closer than this in width look the same
RUN = 4  # so many the same side by side read as a fence


def _named(told, name):
    """The entry a lock belongs to: its own, that of the lock it was cut from, or that of its mirror image."""
    base = name.partition(".")[0]
    for key in (name, base, name.removesuffix("镜"), base.removesuffix("镜")):
        if key in told:
            return key
    return None


def read(scene):
    return json.loads(scene[KEY]) if KEY in scene else None


def order(told):
    """`told` as a question: does the first of two locks lie over the second? None where the plan does not say."""

    def over(a, b):
        a, b = _named(told or {}, a), _named(told or {}, b)
        if a is None or b is None or a == b:
            return None
        return True if b in told[a].get("over", []) else False if a in told[b].get("over", []) else None

    return over


def _checked(told):
    if not isinstance(told, dict) or not told:
        raise ValueError('locks 写 {"束名": {"role": "定势", "why": "画里看到什么", "over": ["压着的束"]}}')
    for name, one in told.items():
        if not isinstance(one, dict) or one.get("role") not in ROLES:
            raise ValueError(f"{name} 的 role 从这里选：{'、'.join(ROLES)}")
        if not str(one.get("why") or "").strip():
            raise ValueError(f"{name} 没写 why：在画里看到什么，才说它是{one['role']}")
        if not isinstance(one.get("over", []), list):
            raise ValueError(f"{name} 的 over 写成列表")
        for other in one.get("over", []):
            if other not in told:
                raise ValueError(f"{name} 说压着 {other}，但是没写 {other} 是什么")
            if name in told[other].get("over", []):
                raise ValueError(f"{name} 和 {other} 互相说压着对方")
    if not any(one["role"] == "定势" for one in told.values()):
        raise ValueError("没有一束是定势：先找出最大、定走向的那束，别的跟着它")
    return told


def against(told, locks, front, loose=()):
    """Where the hair is not what was planned. `locks`: (name, width, piece) in order round the head; `front`: how often one
    was seen before another, by names; `loose`: the names of the loose strands. Gives what is wrong and which locks."""
    wrong, who = [], []

    def say(text, names):
        names = list(names)
        if names:
            wrong.append(text.format(len(names)))
            who.extend(names)

    have = {name: _named(told, name) for name in [n for n, *_ in locks] + list(loose)}
    lining = [k for k, one in told.items() if one["role"] == "托底"]
    say("写了还没做的 {} 束", [k for k in told if k not in have.values() and k not in lining])
    say("做了却没写是干什么的 {} 束", [n for n, k in have.items() if k is None])

    seen = {}
    for (a, b), n in front.items():
        pair = have.get(a), have.get(b)
        if None not in pair:
            seen[pair] = seen.get(pair, 0) + n
    turned = [
        f"{a}/{b}"
        for a, one in told.items()
        for b in one.get("over", [])
        if seen.get((b, a), 0) > seen.get((a, b), 0)
    ]
    say("压反了 {} 对", turned)

    usual, widest = float(np.median([w for _, w, _ in locks])) if locks else 0, {}
    for name, wide, _ in locks:  # a lock split into ends counts by the widest of them
        if have[name]:
            widest[have[name]] = max(wide, widest.get(have[name], 0))
    say(
        "定势却不比别的宽 {} 束",
        [k for k, w in widest.items() if told[k]["role"] == "定势" and w < 0.9 * usual],
    )
    say("打散的太宽 {} 束", [k for k, w in widest.items() if told[k]["role"] == "打散" and w > 0.6 * usual])

    fence, run = [], []
    for n, (name, wide, piece) in enumerate(locks):
        last = locks[n - 1] if n else None
        if last and last[2] == piece and abs(wide - last[1]) < SAME * max(wide, last[1]):
            run.append(name)
        else:
            run = [name]
        if len(run) == RUN:
            fence += run
        elif len(run) > RUN:
            fence.append(name)
    say(f"连着 {RUN} 束以上一样宽，像栅栏，共 {{}} 束", fence)
    return wrong, list(dict.fromkeys(who))


def _plan(context, values):
    scene = context.scene
    if values.get("locks"):
        told = _checked(json.loads(values["locks"]))
        scene[KEY] = json.dumps(told, ensure_ascii=False)
    else:
        told = read(scene)
        if told is None:
            raise ValueError("还没写过。先放大看画，再用 locks 写下每一束是干什么的")
    order = sorted(told, key=lambda k: list(ROLES).index(told[k]["role"]))
    guess = [k for k in told if told[k].get("guess")]
    steps = [{"lock": k, "role": told[k]["role"], "look": ROLES[told[k]["role"]]} for k in order]
    text = f"记下了 {len(told)} 束。照这个顺序一块一块做，每块自己走完大形、加密、调形再做下一块：{'、'.join(order)}"
    if guess:
        text += f"。{'、'.join(guess)} 是猜的：先看用户给的别的视图和特写里有没有，都没有就照旁边的束推，做简单，并告诉用户"
    if not any(one["role"] == "托底" for one in told.values()):
        text += "。没有托底的：想清楚缝后面露出来的是头发还是皮肤"
    return Result(
        True,
        text + "。做完一块就跑 groom.steps，它拿模型来对这张单子",
        {"plan": told, "order": steps, "guess": guess},
    )


REGISTRY.add(
    Operation(
        id="groom.plan",
        label="动手前先想清楚",
        description="动手前写下每一束是干什么的、在画里看到什么、压着谁，给出先做哪束。groom.steps 会拿模型来对："
        "压反了、主次不分、像栅栏一样整齐、写了没做都会报。看画改主意了就重写。不写 locks 就读出上次写的",
        params=(
            Param(
                "locks",
                "str",
                'JSON：{"束名": {"role": 定势/轮廓/过渡/托底/特征/打散, "why": 画里看到什么, "over": [压着哪几束], '
                '"guess": 画里看不清、是猜的就写 true}}。分叉的写母束名，镜像的写一边就行',
                default="",
            ),
        ),
        run=_plan,
    )
)
