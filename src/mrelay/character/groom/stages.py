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
from mathutils.bvhtree import BVHTree

from ...core.ops import REGISTRY, Operation, Result
from . import block, even, live, store

_FILE = Path(__file__).parents[2] / "agent/skills/bundled/hair-modeling/references/kensyouen-steps.json"
_CHIN = store.MIDDLE[2] - store.HEAD / 2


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


def _layers(pieces):
    """How many locks lie over one another at the back of the head: the middle of many places."""
    found = []
    for high in np.radians((-10, 0, 10, 20)):
        for side in np.radians(np.arange(130, 235, 10)):
            way = np.array([np.sin(side) * np.cos(high), -np.cos(side) * np.cos(high), np.sin(high)])
            start = (store.MIDDLE + way * 3 * store.HEAD).tolist()
            found.append(
                sum(t.ray_cast(start, (-way).tolist(), 2.8 * store.HEAD)[0] is not None for t in pieces)
            )
    return float(np.median(found)) if found else 0.0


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
    want, locks, opens, shells, seams = _numbers(), [], {}, [], []
    points, faces = [], []
    for obj in pieces:
        net = block._read(obj, where)
        shaped = net._shaped()[0]
        locks += [_Lock(net, shaped, i, obj.name) for i in range(len(net.lines))]
        mine = locks[-len(net.lines) :]
        for i, k in enumerate(mine):
            after, row = net.beside(i)[1], net.joined(i)[1]
            if row > 0 and after != i and row < len(k.down) - 1:
                other = net.names[after]
                small = "." in k.name and k.name.rpartition(".")[0] == other.rpartition(".")[0]
                seams.append((obj.name, f"{k.name}|{other}", 1 - k.down[row], k.line[row][2], small))
        opens |= {n: s.get("from") for n, s in net.open.items()}
        x = store.read(obj)
        at, owner = where.into(obj, x[0]), np.asarray(x[5]["face"])
        for i in np.unique(owner):
            shells.append(
                BVHTree.FromPolygons(at.tolist(), [f for f, k in zip(x[1], owner, strict=True) if k == i])
            )
        start = sum(map(len, points))
        points.append(at)
        faces += [[v + start for v in f] for f in x[1]]
    square = np.array([(*f, f[-1])[:4] for f in faces])
    crossed = len(even.crossing(np.concatenate(points), square))
    hair = BVHTree.FromPolygons(np.concatenate(points).tolist(), faces)
    fringe = [k for k in locks if k.fringe]
    front = {(k.piece, k.name) for k in fringe}
    seams = [m for m in seams if (m[0], m[1].split("|")[0]) in front]
    seams = [m[1:] for m in seams]
    hanging = [k for k in locks if k.free > 0.25 and not k.whole]
    rows = []

    def step(n, name, ok, found, go, who=()):
        rows.append(
            {
                "n": n,
                "step": name,
                "ok": bool(ok),
                "found": found,
                "locks": list(who),
                "next": "" if ok else go,
            }
        )

    bare, spots = _bald(hair, head.tree)
    step(
        1,
        "头皮罩",
        bare <= 0.01,
        f"头顶和后脑露皮肤 {bare:.0%}",
        f"groom.cap 或 groom.hood 补一层里层；露在 {spots[:3]}（绕头度数，高度）",
    )

    loose = [k.name for k in fringe if not k.hung]
    step(
        2,
        "刘海大形",
        fringe and not loose,
        f"前面 {len(fringe)} 束，{len(loose)} 束没和旁边连成一张",
        "重做成一张网：groom.hood 的 join，或 groom.cap",
        loose,
    )

    low, high = want[3]["cut_height"][0], want[3]["cut_height_centre"]
    cuts = [(n, share, z) for n, share, z, small in seams if not small]
    odd = [n for n, share, _ in cuts if not _within(share, (low, high), 0.05)]
    level = len(cuts) > 2 and np.ptp([z for *_, z in cuts]) < 0.05 * store.HEAD
    shares = [share for _, share, _ in cuts] or [0]
    step(
        3,
        "剪开",
        cuts and len(odd) <= 0.25 * len(cuts) and not level,
        f"前面 {len(cuts)} 条缝，高占束长 {min(shares):.2f}–{max(shares):.2f}，见过的是 {low}–{high}"
        + ("；缝都在一条线上" if level else ""),
        "groom.cut 的 cuts 改缝高，互相错开",
        odd,
    )

    span = want[4]["widest_at"]
    fat = [k.name for k in hanging if not _within(k.down[int(np.argmax(k.wide))], span, 0.1)]
    wavy = [k.name for k in hanging if k.bends() > want[4]["bends"][1]]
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
        len(fat) <= 0.3 * many and len(wavy) <= 0.2 * many and len(even_ends) <= 1,
        f"最宽处不在 {span[0]}–{span[1]} 的 {len(fat)} 束；弯超过两次的 {len(wavy)} 束；相邻尖一样高的 {len(even_ends)} 对",
        "groom.bend 改弯和宽窄，groom.cut 的 long 错开长短，整组胖瘦用 groom.add WIDTH",
        [*dict.fromkeys(fat + wavy), *even_ends],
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
        not flat and share < 0.08,
        f"厚是宽的 {np.median(ratio):.2f}（见过 {span[0]}–{span[1]}）；互相穿过的面 {crossed} 对",
        "groom.finish thick= 加厚，再 groom.apart 把束分开"
        if flat
        else "groom.apart 把束分开；还多就用 groom.sight 看是哪两束",
        flat,
    )

    deep, span = _layers(shells), want[8]["layers"]
    back = [k for k in locks if abs(k.round) > 100]
    whole = [k.name for k in back if k.whole or k.free < 0.15]
    step(
        8,
        "后脑和长发",
        deep >= span[0] and len(back) - len(whole) >= 3,
        f"后脑叠了 {deep:.0f} 层（见过 {span[0]}–{span[1]}）；后面 {len(back)} 束，{len(whole)} 束没剪开",
        "里层一整团先补上，外层 groom.cut 剪开；画里不分开的走向用 groom.groove 压沟",
        whole,
    )

    span = want[9]["loose_strands"]
    lost = [n for n, k in opens.items() if not k]
    step(
        9,
        "碎发",
        len(opens) >= want[9]["openings"][0] and not lost,
        f"从发面开口长出 {len(opens)} 缕（见过 {span[0]}–{span[1]}）",
        "groom.open 从大束下沿长出；最后才做",
        lost,
    )

    left = [r for r in rows if not r["ok"]]
    told = "；".join(
        f"{r['n']} {r['step']}：{r['found']}"
        + (f"（{_some(r['locks'])}）" if r["locks"] else "")
        + f" → {r['next']}"
        for r in left
    )
    said = f"{len(rows) - len(left)}/{len(rows)} 步做到了。" + (
        f"还差：{told}" if left else "接着看灰模，正、侧、后和四分之三"
    )
    return Result(True, said + "。范围是录像里见过的，画里不一样就照画", {"steps": rows, "done": not left})


REGISTRY.add(
    Operation(
        id="groom.steps",
        label="做到哪一步了",
        description="照腱鞘炎的步骤（头皮罩、大形、剪开、收尖和弯、分叉、加密、压边和厚度、后脑、碎发）逐步量这头头发："
        "哪步没做到、是哪几束、接着叫哪个操作。每轮开始和交活以前各跑一次；读图和看灰模还是要自己来。只读",
        params=(),
        run=_steps,
        undo=False,
        effect="readonly",
    )
)
