# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""模型和原画对不上的地方，先分清是谁的错，再决定改不改。

同一个点在几张视图里各画在哪，先只用画自己解出三维位置：解不平的那部分是画自己矛盾，谁也对不上，取中间；
再把衣服和人体加进来一起解：袖口的正中是手腕，小臂比上臂是多少。每样都带着自己有多准，准的多听，
不准的少听；画里没有的，就由衣服和人体补上。这样得到这个点该在哪；
模型离这里还差的，才是我们做错的。

只有 numpy，不碰 Blender。长度用米，图上用像素。"""

from dataclasses import dataclass

import numpy as np

from mrelay.fitting import levenberg_marquardt

READ = 2.0  # 在图上点一个点，能点多准（像素）
GIVE = 0.10  # 人体的尺寸因人而异，允许差一成
LOOSE = 0.05  # 画里没有、又没有尺寸管着的点，留在模型现在的地方附近（米）
MIRROR = np.array([-1.0, 1.0, 1.0])

DRAWING, OURS, ABSENT, FINE = "画自己对不上", "我们做错了", "画里没有", "过"


@dataclass
class Verdict:
    name: str
    kind: str
    target: np.ndarray  # 该在哪（米）
    move: np.ndarray  # 模型要挪多少（米）
    drawing: float  # 画自己差多少像素
    ours: float  # 我们差多少像素


def camera(plan, turn):
    """(A, b)：世界里的点 p 画在图上的 A @ p + b。和出对比图的相机是同一台。"""
    size, back, level = plan["scale"], plan.get("back", 0), plan["level"]
    middle = next(v["x"] for v in plan["views"] if v["turn"] == turn)
    a, t = np.radians(turn), np.radians(plan.get("tilt", 0))
    across = np.array([np.cos(a), np.sin(a), 0.0])
    down = np.array([-np.sin(a) * np.sin(t), np.cos(a) * np.sin(t), np.cos(t)])
    start = np.array([0.0, back, plan["floor"] - level])
    lay = np.stack([across, down])
    return lay * [size, size, -size], lay @ start + [middle, level]


def rows(plan, seen):
    """[(视图, 像素, 是不是镜子里那一边)] 变成 (A, b - 像素)。"""
    lhs, rhs = [], []
    for turn, at, other in seen:
        a, b = camera(plan, turn)
        lhs.append(a * MIRROR if other else a)
        rhs.append(np.asarray(at, float) - b)
    return np.concatenate(lhs), np.concatenate(rhs)


def alone(plan, seen):
    """只听画的：(三维位置, 每张图上还差多少像素)。少于两个方向定不出前后，返回 None。"""
    if not seen:
        return None
    a, b = rows(plan, seen)
    if np.linalg.matrix_rank(a, tol=0.1 * plan["scale"]) < 3:
        return None
    p = np.linalg.lstsq(a, b, rcond=None)[0]
    return p, np.linalg.norm((a @ p - b).reshape(-1, 2), axis=1)


def fine(read, name):
    """`read` 是一个数，或者 {名字: 数}：有的点画得清楚，有的（比如一截袖子的正中）只能估。"""
    return read.get(name, READ) if isinstance(read, dict) else read


def aside(spot, a, b):
    """一个点偏离甲乙这条线多少，带方向。"""
    way = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    return (spot - a) - way * ((spot - a) @ way)


def together(plan, points, model, hints=(), ratios=(), through=(), read=READ, give=GIVE, loose=LOOSE):
    """画、衣服、人体一起解。`points` {名字: seen}，`model` {名字: 现在在哪}，`hints` [(名字, 位置, 准到几米)]，
    `ratios` [(甲, 乙, 几倍, 丙, 丁)]：甲到乙是丙到丁的几倍。
    `through` [(位置, 甲, 乙, 准到几米)]：甲乙连线要穿过这里，比如大臂要从泡泡袖正中穿过去。"""
    names = list(model)
    at = {n: k for k, n in enumerate(names)}
    here = np.array([model[n] for n in names], float)
    seen = [(at[n], *rows(plan, s), fine(read, n)) for n, s in points.items() if s]
    near = [(at[n], np.asarray(p, float), sure) for n, p, sure in hints]
    tied = [(at[a], at[b], much, at[c], at[d]) for a, b, much, c, d in ratios]
    lines = [(np.asarray(p, float), at[a], at[b], sure) for p, a, b, sure in through]

    def off(x):
        p = x.reshape(-1, 3) * loose + here
        out = [(a @ p[k] - b) / sure for k, a, b, sure in seen]
        out += [(p[k] - spot) / sure for k, spot, sure in near]
        out += [aside(spot, p[i], p[j]) / sure for spot, i, j, sure in lines]
        for i, j, much, k, m in tied:
            far = much * np.linalg.norm(p[k] - p[m])
            out.append([(np.linalg.norm(p[i] - p[j]) / max(far, 1e-9) - 1) / give])
        return np.concatenate([*out, x * 0.05])  # a weak pull towards where the model is now

    x, _ = levenberg_marquardt(off, np.zeros(here.size), rounds=40, max_step=2.0)
    return dict(zip(names, x.reshape(-1, 3) * loose + here, strict=True))


def judge(plan, points, model, hints=(), ratios=(), through=(), read=READ, give=GIVE):
    """每个点是哪一种，该往哪挪。"""
    where = together(plan, points, model, hints, ratios, through, read, give)
    out = []
    for name, now in model.items():
        now, seen = np.asarray(now, float), points.get(name, [])
        move = where[name] - now
        ours = float(np.linalg.norm(move)) * plan["scale"]
        own = alone(plan, seen)
        drawing = float(own[1].max()) if own else 0.0
        if not seen:
            kind = ABSENT
        elif ours > max(2 * fine(read, name), drawing):
            kind = OURS
        elif drawing > 2 * fine(read, name):
            kind = DRAWING
        else:
            kind = FINE
        out.append(Verdict(name, kind, where[name], move, drawing, ours))
    return out


def told(v, size):
    """一句话，带方向：往哪挪几毫米（她的左是正 X，前面是负 Y）。"""
    if v.kind == FINE:
        return f"{v.name}：过（差 {v.ours:.1f} 像素）"
    if v.kind == DRAWING:
        return f"{v.name}：画自己差 {v.drawing:.1f} 像素，取中间；我们离中间 {v.ours:.1f} 像素，不用追"
    ways = (("左", "右"), ("后", "前"), ("上", "下"))
    go = "、".join(
        f"往{w[0] if d > 0 else w[1]} {abs(d) * 1000:.0f} 毫米"
        for d, w in zip(v.move, ways, strict=True)
        if abs(d) * size > 1
    )
    if v.kind == ABSENT:
        return f"{v.name}：画里没有，按衣服和人体补" + (f"，{go}" if go else "")
    return f"{v.name}：我们差 {v.ours:.1f} 像素（画自己只差 {v.drawing:.1f}），{go}"
