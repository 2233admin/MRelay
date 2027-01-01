# SPDX-License-Identifier: GPL-3.0-only
"""proof.py VAULT [whole|repair]: does the scorer put things in the right order? On the exam heads themselves, whose
answers lie in VAULT/answers after any run. Prints the tables of the README. No Blender, a few minutes."""

import sys
from pathlib import Path

import cases
import numpy as np
import run
import shape
import standin


def whole(vault):
    heads = {n: cases.answer(n, vault / "answers", []) for n in cases.TOLD["heads"]}
    print("| 交上来的 | F 0.5% | F 2% | 眼睛 F 0.5% | 法线差 | 轮廓重合 | 环线 | 不规则点 | 比别的头像多少 |")
    print("|---|---|---|---|---|---|---|---|---|")
    points, faces, marks = heads["a"]
    corners, long, luck = points[shape.flat(faces)[0]], shape.diagonal(points), np.random.default_rng(1)
    others = [p[shape.flat(f)[0]] for n, (p, f, _) in heads.items() if n != "a"]
    middle = (points.min(0) + points.max(0)) / 2
    made = {"答案自己": (points, faces)}
    made["答案自己，换一组采样"] = made["答案自己"]
    for name in ("b", "c"):
        p, f, _ = heads[name]
        made[f"另一颗头 {name}，摆到同一处"] = p + middle - (p.min(0) + p.max(0)) / 2, f
    for share in (0.005, 0.01, 0.03):
        made[f"挪开 {share:.1%}"] = points + [share * long, 0, 0], faces
    for share in (0.02, 0.05, 0.1):
        made[f"放大 {share:.0%}"] = (points - middle) * (1 + share) + middle, faces
    for share in (0.003, 0.01, 0.03):
        made[f"每个点乱动 {share:.1%}"] = points + luck.normal(0, share * long, points.shape), faces
    for rounds in (1, 6, 30):
        made[f"磨平 {rounds} 遍"] = standin.rebuilt(points, faces, rounds), faces
    made["左边挖掉一块"] = points, [f for f in faces if points[f].mean(0)[0] < 0.4 * points[:, 0].max()]
    made["全切成三角面"] = points, [[f[0], *q] for f in faces for q in zip(f[1:], f[2:])]
    for name, (p, f) in made.items():
        own = p[shape.flat(f)[0]]
        got = shape.compared(own, corners, marks, seed=7 if "采样" in name else 0)
        wires, which = shape.wiring(p, f, long), shape.itself(own, corners, others)
        print(
            f"| {name} | {got['head']['0.5%']['f']:.3f} | {got['head']['2%']['f']:.3f} | {got['eyes']['0.5%']['f']:.3f} "
            f"| {got['head']['normal']:.1f}° | {got['silhouette']:.3f} | {wires['on_loops']:.3f} | {wires['irregular']:.3f} "
            f"| {which['margin']:+.3f} |",
            flush=True,
        )
    moved = points[shape.flat(faces)[0]] + [0.01 * long, 0, 0]
    seeds = [shape.compared(moved, corners, marks, seed=s)["head"]["0.5%"]["f"] for s in range(6)]
    print(f"\n挪开 1% 的那颗，换 6 组采样：F 0.5% 从 {min(seeds):.4f} 到 {max(seeds):.4f}")


def repair(vault):
    print("| 毛病 | 修好 | 修一半 | 没动 | 修好又碰坏别处 | 整颗重做 |\n|---|---|---|---|---|---|")
    for head in cases.TOLD["heads"]:
        answer = cases.answer(head, vault / "answers", [])
        for fault in cases.TOLD["faults"]:
            *start, amount = cases.faulty(*answer, fault, 1)
            row = []
            for how in ("perfect", "half", "nothing", "damage", "rebuilt"):
                points, faces = standin.made(how, *answer, fault, 1)
                got = run.judge(head, answer, {"points": points, "faces": faces}, start, amount, many=12000)
                row.append(f"{got['repair']['net']:+.2f}")
            print(f"| {head}.{fault}.1 | {' | '.join(row)} |", flush=True)


if __name__ == "__main__":
    for part in sys.argv[2:] or ("whole", "repair"):
        {"whole": whole, "repair": repair}[part](Path(sys.argv[1]).resolve())
