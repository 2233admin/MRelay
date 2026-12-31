# SPDX-License-Identifier: GPL-3.0-only
"""`groom.steps`: which steps of making hair have been done, measured on the hair and not remembered.

The steps and their numbers are kept once, in the hair skill (`kensyouen-steps.json`, seen in public recordings of
kensyouen_Y at work). A step that is only written down gets left out and nobody notices; here every one is measured,
with the locks that miss it and the operation to go on with. The ranges are what was seen there, not a law: where the
drawing says something else, the drawing is right.
"""

from __future__ import annotations

import itertools
import json
from functools import cache
from pathlib import Path

import numpy as np

from ...agent import runtime
from ...core.ops import REGISTRY, Operation, Result
from . import block, even, live, plan, store, strata, under, volume

_FILE = Path(__file__).parents[2] / "agent/skills/bundled/hair-modeling/references/kensyouen-steps.json"
_CHIN = store.MIDDLE[2] - store.HEAD / 2

BLUNT = 0.55  # a lock still this share of its full width a tenth before its end ends like a finger


@cache
def _numbers():
    return {s["n"]: s.get("numbers", {}) for s in json.loads(_FILE.read_text(encoding="utf8"))["stages"]}


class _Lock:
    """What the steps ask about one lock of a net."""

    def __init__(self, net, shaped, i, piece):
        q = net.lines[i]
        self.name, self.piece, self.columns = net.names[i], piece, len(q) - 1
        p = shaped[q]
        self.line = p.mean(0)
        self.wide = np.linalg.norm(np.diff(p, axis=0), axis=2).sum(0)
        far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.line, axis=0), axis=1))]
        self.long, self.down = far[-1], far / max(far[-1], 1e-9)
        left, right = net.joined(i)
        self.fork = max(left, right, 0)
        self.whole = min(left, right) >= q.shape[1] - 1  # never cut
        self.hung = max(left, right) > 0
        self.free = 1 - self.down[self.fork]
        self.tip = self.line[-1]
        half = self.line[len(self.line) // 2] - store.MIDDLE
        self.round = float(np.degrees(np.arctan2(half[0], -half[1])))
        self.fringe = abs(self.round) < 60 and self.tip[2] > _CHIN + 0.1 * store.HEAD
        self.thick = net.thick

    def end(self):
        """A place near the tip and the way out from the head there, as lists of one."""
        p = self.line[int(np.searchsorted(self.down, 0.92).clip(0, len(self.line) - 1))]
        out = np.array([*(p - store.MIDDLE)[:2], 0.0])
        return [p], [out / max(np.linalg.norm(out), 1e-9)]

    def sharper(self, now):
        """What to write for `sharp` so that the lock comes to a point; `now` as it is written."""
        now = 0.0 if now is None else float(now)
        v = max((0.9 - self.down[self.fork]) / max(self.free, 1e-9), 0) ** 2.2
        ratio = float(np.interp(0.9, self.down, self.wide) / self.wide.max())
        return round(float(np.clip((1 - (1 - now * v) * 0.42 / ratio) / max(v, 1e-6), now, 0.95)), 2)

    def bends(self):
        """How many arcs the middle line has: a turn the other way begins a new one."""
        step = np.diff(self.line[max(self.fork - 1, 0) :], axis=0)
        if len(step) < 3:
            return 1
        turn = np.cross(step[:-1], step[1:])
        size = np.linalg.norm(turn, axis=1)
        turn = turn[size > 0.15 * size.max()] if size.max() > 0 else turn[:0]
        return 1 + sum(a @ b < 0 for a, b in itertools.pairwise(turn))


def _bald(hair, skin):
    """Where hair has to be, crown and back of the head: how much of it is skin, and the directions it shows from."""
    seen, bare = 0, []
    for high in np.radians(np.arange(-20, 90, 10)):
        for side in np.radians(np.arange(0, 360, 10)):
            back = np.cos(side) < -0.35
            if not (back or high > np.radians(50)):
                continue
            way = np.array([np.sin(side) * np.cos(high), -np.cos(side) * np.cos(high), np.sin(high)])
            start = (store.MIDDLE + way * 3 * store.HEAD).tolist()
            on = skin.ray_cast(start, (-way).tolist())
            if on[0] is None:
                continue
            seen += 1
            over = hair.ray_cast(start, (-way).tolist())
            if over[0] is None or over[3] > on[3]:
                bare.append((round(float(np.degrees(side))), round(float(np.degrees(high)))))
    return len(bare) / max(seen, 1), bare


def _within(value, span, slack=0.0):
    return span[0] - slack <= value <= span[1] + slack


def _some(names, most=6):
    names = list(names)
    return "、".join(names[:most]) + (f" 等 {len(names)} 束" if len(names) > most else "")


def _steps(context, values):
    head, where = live.place(context.scene)
    pieces = [o for o in live.hair(context.scene) if block.KEY in o and o.visible_get()]
    if not pieces:
        raise ValueError("没有分步做的头发；从 groom.cap 或 groom.hood 开始")
    want, locks, inner, seams, opens = _numbers(), [], [], [], {}
    every, skin = strata.Locks(), block._skin(head)
    shown = [(o, store.read(o)) for o in live.hair(context.scene) if o.visible_get()]
    first, loose, nets = {}, [], {}
    laid = {o.name for o in pieces if block.LAID in o}
    for obj, x in shown:
        at = where.into(obj, x[0])
        first[obj.name] = every.add(obj.name, x[5]["name"], at, x[1], x[5]["face"], under.MARK in obj)
    every.done()
    points, faces = np.concatenate(every.points), every.faces
    square = np.array([(*f, f[-1])[:4] for f in faces])
    owner, pairs = np.array(every.owner), np.asarray(even.crossing(points, square)).reshape(-1, 2)
    crossed = len(pairs)
    for obj, x in shown:
        if obj not in pieces:
            continue
        net = nets[obj.name] = block._read(obj, where)
        shaped = where.into(obj, x[0])[: len(net.points)]  # as it is now, with everything stacked on it
        mine = [_Lock(net, shaped, i, obj.name) for i in range(len(net.lines))]
        for i, k in enumerate(mine):
            k.at = first[obj.name] + i
        if under.MARK in obj:
            inner += mine
            continue
        locks += mine
        for i, k in enumerate(mine):
            after, row = net.beside(i)[1], net.joined(i)[1]
            if row > 0 and after != i and row < len(k.down) - 1:
                other = net.names[after]
                small = "." in k.name and k.name.rpartition(".")[0] == other.rpartition(".")[0]
                seams.append((obj.name, f"{k.name}|{other}", 1 - k.down[row], k.line[row][2], small))
        opens |= {n: s.get("from") for n, s in net.open.items()}
        at, wide = where.into(obj, x[0]), {k.name: float(k.wide.max()) for k in mine}
        for n, name in enumerate(x[5]["name"]):
            q = np.asarray(x[5]["lines"][n])
            if name in net.open and "weave" not in net.open[name] and q.ndim == 2 and len(q) == 3:
                q = q[:, (q >= 0).all(0)]  # rows are padded to the longest lock of the piece
                source = net.open[name].get("from") or ""
                wrong = strata.strand(every, first[obj.name] + n, at[q.T], wide.get(source), skin)
                own = owner == first[obj.name] + n
                through = int((own[pairs[:, 0]] & own[pairs[:, 1]]).sum())
                if through > 4:
                    wrong.append(f"自己穿过自己 {through} 处")
                loose.append((name, wrong))
    over = strata.layers(every, skin)
    fringe = [k for k in locks if k.fringe]
    front = {(k.piece, k.name) for k in fringe}
    seams = [m for m in seams if (m[0], m[1].split("|")[0]) in front]
    seams = [m[1:] for m in seams]
    hanging = [k for k in locks if k.free > 0.25 and not k.whole]
    rows = []

    def step(n, name, ok, found, go, who=(), bad=None):
        rows.append(
            {
                "n": n,
                "step": name,
                "ok": bool(ok),
                "found": found,
                "locks": list(who),
                "next": "" if ok else go,
                "bad": 0 if ok else len(who) if bad is None else bad,  # how far off, to see if it gets better
            }
        )

    front, told = over.pop("front"), plan.read(context.scene)
    if told is None:
        step(0, "想清楚", False, "还没写每一束是干什么的", "先放大看画，再用 groom.plan 写下主次、谁压着谁")
    else:
        listed = [(k.name, float(k.wide.max()), k.piece) for k in locks]
        wrong, who = plan.against(told, listed, front, [n for n, _ in loose])
        step(
            0,
            "想清楚",
            not wrong,
            "；".join(wrong) or "和计划对得上",
            "回到那一束的粗网改；看画改主意了就重写 groom.plan",
            who,
        )

    bare, spots = _bald(every.tree, head.tree)
    step(
        1,
        "头皮罩",
        bare <= 0.01,
        f"头顶和后脑露皮肤 {bare:.0%}",
        f"groom.cap 或 groom.hood 补一层里层；露在 {spots[:3]}（绕头度数，高度）",
    )

    # Locks laid one by one over a lining (groom.locks) are apart by design: there is no net to join and nothing to cut.
    netted = [k for k in fringe if k.piece not in laid]
    apart = [k.name for k in netted if not k.hung]
    step(
        2,
        "刘海大形",
        fringe and not apart,
        f"前面 {len(fringe)} 束，{len(fringe) - len(netted)} 束是单独叠上去的，其余 {len(apart)} 束没和旁边连成一张",
        "重做成一张网：groom.hood 的 join，或 groom.cap",
        apart,
    )

    shape = volume.of(head, every)
    good, found, blame = volume.told(shape, every.names)
    short = max(volume.numbers()["least"] - volume.score(shape), 0)
    step(10, "一束压一束", good, found, volume.GO, blame, round(short, 1))

    low, high = want[3]["cut_height"][0], want[3]["cut_height_centre"]
    cuts = [(n, share, z) for n, share, z, small in seams if not small]
    odd = [n for n, share, _ in cuts if not _within(share, (low, high), 0.05)]
    level = len(cuts) > 2 and np.ptp([z for *_, z in cuts]) < 0.05 * store.HEAD
    shares = [share for _, share, _ in cuts] or [0]
    step(
        3,
        "剪开",
        (cuts and len(odd) <= 0.25 * len(cuts) and not level) or (fringe and not netted),
        f"前面 {len(cuts)} 条缝，高占束长 {min(shares):.2f}–{max(shares):.2f}，见过的是 {low}–{high}"
        + ("；缝都在一条线上" if level else ""),
        "groom.cut 的 cuts 改缝高，互相错开",
        odd,
    )

    span = want[4]["widest_at"]
    fat = [k.name for k in hanging if not _within(k.down[int(np.argmax(k.wide))], span, 0.1)]
    wavy = [k.name for k in hanging if k.bends() > want[4]["bends"][1]]
    blunt = [
        k.name
        for k in hanging
        if np.interp(0.9, k.down, k.wide) > BLUNT * k.wide.max() and not strata.covered(every, k.at, *k.end())
    ]
    sharper, wide_end = {}, []
    for k in hanging:
        if k.name in blunt:
            now = nets[k.piece].sharp.get(k.name)
            better = k.sharper(now)
            if better > (now or 0) + 0.02:
                sharper[k.name] = better
            else:
                wide_end.append(k.name)
    ends = sorted(fringe, key=lambda k: k.round)
    even_ends = [
        f"{a.name}/{b.name}"
        for a, b in itertools.pairwise(ends)
        if abs(a.tip[2] - b.tip[2]) < 0.012 * store.HEAD
    ]
    many = max(len(hanging), 1)
    step(
        4,
        "收尖和弯",
        len(fat) <= 0.3 * many and len(wavy) <= 0.2 * many and len(even_ends) <= 1 and not blunt,
        f"最宽处不在 {span[0]}–{span[1]} 的 {len(fat)} 束；弯超过两次的 {len(wavy)} 束；相邻尖一样高的 {len(even_ends)} 对；尖是钝的 {len(blunt)} 束",
        (f"钝的用 groom.cut 收尖，sharp 写 {json.dumps(sharper, ensure_ascii=False)}；" if sharper else "")
        + (
            f"{'、'.join(wide_end)} 的 sharp 已经到头，是末端本身画宽了：groom.bend 把末三分之一画窄；"
            if wide_end
            else ""
        )
        + "弯得太碎用 groom.add SMOOTH，groom.bend 改弯和宽窄，groom.cut 的 long 错开长短，整组胖瘦用 groom.add WIDTH",
        [*dict.fromkeys(blunt + fat + wavy), *even_ends],
    )

    tips, span, branch = len(fringe), want[5]["tips_fringe"], want[5]["fork_length"]
    long = [n for n, share, _, small in seams if small and not _within(share, branch, 0.1)]
    step(
        5,
        "分叉",
        tips >= span[0] and not long,
        f"前面一共 {tips} 个尖，见过的是 {span[0]}–{span[1]}；分叉长不在束长 {branch[0]}–{branch[1]} 的 {len(long)} 处",
        "groom.cut 的 into 把宽束末端拆成两三个尖，浅浅剪",
        long,
    )

    span = (want[6]["columns_per_lock"][0], want[6]["columns_per_lock"][-1])
    thin = [k.name for k in locks if k.columns < want[6]["columns_per_lock"][1]]
    step(
        6,
        "加密",
        not thin,
        f"每束 {min(k.columns for k in locks)}–{max(k.columns for k in locks)} 列",
        "形状定了以后 groom.finish denser=1",
        thin,
    )

    span = want[7]["thick_over_wide"]
    ratio = np.array([k.thick / max(np.median(k.wide), 1e-6) for k in locks])
    flat = [k.name for k, r in zip(locks, ratio, strict=True) if r < 0.5 * span[0]]
    share = crossed / max(len(faces), 1)
    step(
        7,
        "压边和厚度",
        not flat and share < 0.08 and not over["both"],
        f"厚是宽的 {np.median(ratio):.2f}（见过 {span[0]}–{span[1]}）；互相穿过的面 {crossed} 对；"
        f"前后片有时你压我、有时我压你的 {len(over['both'])} 对",
        "groom.finish thick= 加厚，再 groom.apart 把束分开"
        if flat
        else "两件之间用 groom.layer 定好谁在上，再 groom.apart 把束分开；用 groom.sight 看是哪两束",
        flat + over["both"],
    )

    deep, span = over["layers_behind"], want[8]["layers"]
    back = [k for k in locks if abs(k.round) > 100]
    whole = [k.name for k in back if k.whole or k.free < 0.15]
    holes, poke = over["holes"], over["poke"]
    lined = "" if inner else "groom.under 垫里层；"
    step(
        8,
        "后脑和长发",
        deep >= span[0] and len(back) - len(whole) >= 3 and len(holes) <= 2 and not poke,
        f"后脑叠了 {deep:.0f} 层（见过 {span[0]}–{span[1]}），{over['single_behind']:.0%} 的地方只有一层；"
        f"后面 {len(back)} 束，{len(whole)} 束没剪开；侧面和后面夹在头发中间露空 {len(holes)} 处；里层戳出来 {len(poke)} 对",
        f"{lined}外层 groom.cut 剪开，画里不分开的走向用 groom.groove 压沟"
        + (f"；露空在 {holes[:4]}（绕头度数，离头中心几个头高）" if holes else "")
        + ("；里层戳出来就把 groom.under 的 gap 加大" if poke else ""),
        whole + poke,
    )

    span = want[9]["loose_strands"]
    lost = [n for n, k in opens.items() if not k]
    bad = {n: w for n, w in loose if w}
    step(
        9,
        "碎发",
        len(opens) >= want[9]["openings"][0] and not lost and not bad,
        f"从发面开口长出 {len(opens)} 缕（见过 {span[0]}–{span[1]}），没接上的 {len(lost)} 缕，有毛病的 {len(bad)} 缕",
        "groom.open 从大束下沿长出，最后才做"
        + ("；" + "；".join(f"{n} {'、'.join(w)}" for n, w in bad.items())),
        lost + list(bad),
    )

    if told is not None:  # the big shape first, then how it goes with the plan
        rows.insert(next(i for i, r in enumerate(rows) if r["n"] == 10), rows.pop(0))
    left = [r for r in rows if not r["ok"]]
    said = f"{len(rows) - len(left)}/{len(rows)} 步做到了。"
    if left:
        r = left[0]
        said += f"先只修这一步：{r['n']} {r['step']}：{r['found']}" + (
            f"（{_some(r['locks'])}）" if r["locks"] else ""
        )
        said += f" → {r['next']}"
        if left[1:]:
            said += f"。它好了再看 {'、'.join(q['step'] for q in left[1:])}，都写在 steps 里"
    else:
        said += "接着看灰模，正、侧、后和四分之三"
    same = volume.stuck(runtime.current().project_root, rows) if told is not None else 0
    if same:
        said += f"。这一步已经 {same} 轮没好转：别再微调，退回粗网换一种做法，或者拿图去问用户"
    if anyway := json.loads(context.scene.get(volume.ANYWAY, "[]")):
        said += f"。没过关就往下做过：{'；'.join(anyway)}，交活时要告诉用户"
    return Result(
        True,
        said + "。范围是录像里见过的，画里不一样就照画",
        {
            "steps": rows,
            "done": not left,
            "stuck": same,
            "anyway": anyway,
            "layers": over,
            "strands": dict(loose),
            "volume": shape,
        },
    )


REGISTRY.add(
    Operation(
        id="groom.steps",
        label="做到哪一步了",
        description="照腱鞘炎的步骤（头皮罩、大形、剪开、收尖和弯、分叉、加密、压边和厚度、后脑、碎发）逐步量这头头发："
        "只报最先没做到的那步、是哪几束、接着叫哪个操作；几轮没好转会叫你换做法。每轮开始和交活以前各跑一次；读图和看灰模还是要自己来。只读",
        params=(),
        run=_steps,
        undo=False,
        effect="readonly",
    )
)
