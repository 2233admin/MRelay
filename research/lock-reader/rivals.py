"""rivals.py READ.npz NORMALS.npz GOLD_FOLDER NAMES.. : borders of locks on real drawings, the reader
against other ways.

Every way is given the threshold that suits it best on each picture. The answer holds the borders a
person traced in the fringe; lines nobody traced count against all alike."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from exam import best, painted, thin
from PIL import Image
from scipy import ndimage

spec = importlib.util.spec_from_file_location(
    "strokes", Path(__file__).resolve().parents[2] / "src/mrelay/vision/strokes.py"
)
strokes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(strokes)


def ink(rgb):
    v = strokes.ridges(255 * rgb @ [0.35, 0.5, 0.15], (1.0, 1.6, 2.4))[0]
    return np.clip(v / np.percentile(v, 99), 0, 1)


def tone(rgb):
    q = ndimage.gaussian_filter(rgb, (1, 1, 0))
    v = np.sqrt(sum(ndimage.sobel(q[..., k], a) ** 2 for k in range(3) for a in (0, 1)))
    return np.clip(v / np.percentile(v, 99), 0, 1)


def folds(n):
    q = ndimage.gaussian_filter(n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-6), (0.7, 0.7, 0))
    v = np.sqrt(sum(ndimage.sobel(q[..., k], a) ** 2 for k in range(3) for a in (0, 1)))
    return np.clip(v / np.percentile(v, 99), 0, 1)


if __name__ == "__main__":
    said, normals = np.load(sys.argv[1]), np.load(sys.argv[2])
    gold, rows, out = Path(sys.argv[3]), {}, []
    for i, name in enumerate(sys.argv[4:]):
        rgb = np.load(gold / f"{name}.npy")
        g = json.loads((gold / f"{name}.json").read_text("utf8"))
        true = painted(g["borders"].values(), rgb.shape[:2], g["k"], g["at"])
        a, b, c, d = ((np.array(g["box"]) - [*g["at"], *g["at"]]) * g["k"]).round().astype(int)
        region = np.zeros(true.shape, bool)
        region[b:d, a:c] = True
        hair = said[f"{i}.hair"][..., 0]
        ways = {
            "墨线": ink(rgb),
            "颜色边": tone(rgb),
            "青龙法线": folds(normals[name]),
            "小模型": said[f"{i}.border"][..., 0],
        }
        for way, p in ways.items():
            right, found, f, at = best(p, true, region)
            rows.setdefault(way, []).append(f)
            print(f"{name:7} {way:6} 准 {right:.2f} 全 {found:.2f} F {f:.3f} 门槛 {at:.1f}")
        p = said[f"{i}.border"][..., 0]
        at = best(p, true, region)[3]
        over = rgb.copy()
        over[ndimage.binary_dilation(true)] = [0, 0.9, 0.2]
        mine = rgb * 0.45 + 0.55
        mine[thin(p, at) & (hair > 0.3)] = [0.85, 0, 0]
        theirs = rgb * 0.45 + 0.55
        theirs[thin(ways["墨线"], best(ways["墨线"], true, region)[3])] = [0, 0, 0.8]
        run = said[f"{i}.near"][..., 0]
        lo, hi = np.percentile(run[hair > 0.5], [2, 98]) if (hair > 0.5).any() else (0, 1)
        out.append(
            np.concatenate(
                [
                    rgb,
                    over,
                    theirs,
                    mine,
                    np.repeat((np.clip((run - lo) / (hi - lo), 0, 1) * (hair > 0.5))[..., None], 3, 2),
                ],
                1,
            )
        )
    print(" ".join(f"{k} {np.mean(v):.3f}" for k, v in rows.items()))
    Image.fromarray((np.concatenate(out, 0) * 255).clip(0, 255).astype(np.uint8)).save("rivals.png")
