"""marks.py SHEET.npz [PICTURE.png]: borders, locks, and who lies in front, on drawings whose answer is
known."""

import sys

import numpy as np
from exam import best
from locks import cover, join
from rivals import ink, tone
from scipy import ndimage

z = np.load(sys.argv[1])
many = max(int(k.split(".")[0]) for k in z.files) + 1
rows, shown = {}, []
for s in range(many):
    said = {k: z[f"{s}.{k}"].astype(np.float32) for k in ("hair", "border", "over", "flow", "near", "own")}
    true = {k: z[f"{s}.true.{k}"] for k in ("rgb", "lock", "near", "flow")}
    lock, hair = true["lock"].astype(int), true["lock"] >= 0
    if hair.sum() < 4000:
        continue
    border = ndimage.maximum_filter(lock, 3) != ndimage.minimum_filter(lock, 3)
    region = ndimage.binary_dilation(hair, iterations=2)
    lines = {"墨线": ink(true["rgb"]), "颜色边": tone(true["rgb"]), "小模型": said["border"][..., 0]}
    for way, p in lines.items():
        rows.setdefault(f"边线 {way}", []).append(best(p, border, region)[2])
    mine = join(said)
    told = {**said, "border": lines["墨线"][..., None], "hair": hair[..., None]}
    rows.setdefault("分束 小模型", []).append(cover(mine, lock))
    rows.setdefault("分束 小模型不用同束编号", []).append(cover(join(said, by_own=False), lock))
    rows.setdefault("分束 墨线围出来", []).append(
        max(cover(join(told, low=t, by_own=False), lock) for t in (0.15, 0.3))
    )
    rng = np.random.default_rng(s)  # two pixels on either side of a border: which lies in front?
    y, x = np.nonzero(border & hair)
    k = rng.integers(len(y), size=3000)
    a = np.stack([y[k], x[k]], 1) + rng.integers(-4, 5, (3000, 2))
    b = np.stack([y[k], x[k]], 1) + rng.integers(-4, 5, (3000, 2))
    a, b = a.clip(0, 383), b.clip(0, 383)
    at = lambda m, q: m[q[:, 0], q[:, 1]]  # noqa: E731
    gap = at(true["near"], a) - at(true["near"], b)
    use = at(hair, a) & at(hair, b) & (at(lock, a) != at(lock, b)) & (np.abs(gap) > 0.03)
    guess = at(said["over"][..., 0] - said["over"][..., 1], a) - at(
        said["over"][..., 0] - said["over"][..., 1], b
    )
    rows.setdefault("谁在前 边上判断", []).append((np.sign(guess) == np.sign(gap))[use].mean())
    guess = at(said["near"][..., 0], a) - at(said["near"][..., 0], b)
    rows.setdefault("谁在前 只看深度", []).append((np.sign(guess) == np.sign(gap))[use].mean())
    turn = np.degrees(np.arccos(np.clip((said["flow"] * true["flow"]).sum(-1), -1, 1)))[hair]
    rows.setdefault("流向差几度", []).append(np.median(turn))
    if len(shown) < 5:
        tint = np.random.default_rng(3).uniform(0.2, 1, (999, 3))
        paint = lambda m, tint=tint: np.where((m >= 0)[..., None], tint[m % 999], 1)  # noqa: E731
        shown.append(np.concatenate([true["rgb"], paint(lock), paint(mine)], 0))
for k, v in rows.items():
    print(
        f"{k:14} {np.nanmean(v):.3f}  最差一成 {np.nanpercentile(v, 90 if '度' in k and '深' not in k else 10):.3f}"
    )
if len(sys.argv) > 2:
    from PIL import Image

    Image.fromarray((np.concatenate(shown, 1) * 255).clip(0, 255).astype(np.uint8)).save(sys.argv[2])
