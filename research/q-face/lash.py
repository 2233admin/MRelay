"""睫毛、双眼皮、眉的二维外形，交给 `character.plate` 贴到头上。左右取平均，照正视图描线。

blender -b --python research/q-face/lash.py    头、眼、耳、嘴用原来那版，一个点都不动，只换这三件，写回 doll.blend

`shapes(size)` 返回 {名称: 操作参数}；size 是场景里一个原画单位多长（娃娃高 / 6.84）。
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hair  # noqa: E402

MID = 269.8  # between both irises


def resample(p, n):
    p = np.asarray(p, float)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    return np.stack([np.interp(np.linspace(0, s[-1], n), s, p[:, c]) for c in (0, 1)], 1)


def part(name, a, b):
    """The stretch of a closed line that runs from the point nearest a to the one nearest b."""
    p = np.asarray(hair.LINES[name])
    i, j = (int(np.argmin(((p - q) ** 2).sum(1))) for q in (a, b))
    return p[i : j + 1] if i <= j else np.vstack([p[i:], p[: j + 1]])


def both(left, right, n):
    """Mean of her left eye and the mirrored right one, as x, z."""
    right = np.asarray(right, float) * [-1, 1] + [2 * MID, 0]
    p = (resample(left, n) + resample(right, n)) / 2
    return np.stack([(p[:, 0] - MID) * 0.01, (hair.GROUND - p[:, 1]) * 0.01], 1)


def level(name, n):
    """A short line on both sides; hair hides a different stretch on each, so fit one curve through both."""
    l = np.asarray(hair.LINES[f"{name}.L"], float)
    r = (np.asarray(hair.LINES[f"{name}.R"], float) * [-1, 1] + [2 * MID, 0])[::-1]
    l, r = l[np.argsort(l[:, 0])], r[np.argsort(r[:, 0])]
    x = np.linspace(max(l[0, 0], r[0, 0]), min(l[-1, 0], r[-1, 0]), 20)
    half = float(np.mean(np.interp(x, r[:, 0], r[:, 1]) - np.interp(x, l[:, 0], l[:, 1]))) / 2
    p = np.vstack([l + [0, half], r - [0, half]])
    turn = np.polyfit(p[:, 0], p[:, 1], 3)
    x = np.linspace(p[:, 0].min(), p[:, 0].max(), n)
    return np.stack([(x + 0.5 - 270) * 0.01, (hair.GROUND - np.polyval(turn, x)) * 0.01], 1)


def stroke(line, width):
    t = np.linspace(0, 1, len(line))[:, None]
    half = np.array([[0, 1]]) * width * (0.12 + 0.88 * np.sin(np.pi * t) ** 0.7) / 2
    return {"top": line + half, "low": line - half}


def lash():
    top = both(part("lash.L", (360, 205), (292, 219)), part("lash.R", (180, 214), (245, 221)), 21)[::-1]
    low = both(
        [*part("lash.L", (292, 219), (342, 212)), (351, 211.5), (360, 205)],
        [*part("lash.R", (245, 221), (198, 218)), (189, 218.5), (180, 214)], 21,
    )  # fmt: skip
    smooth = lambda p: np.stack([p[:, 0], np.polyval(np.polyfit(p[:, 0], p[:, 1], 5), p[:, 0])], 1)  # noqa: E731
    top, low = smooth(top), smooth(low)
    low[0], low[-1] = top[0] - [0, 0.008], top[-1] - [0, 0.006]
    inner = both(part("lash.L", (342, 212), (339, 226)), part("lash.R", (198, 218), (203, 233)), 7)
    outer = both(part("lash.L", (339, 226), (350, 212))[::-1], part("lash.R", (203, 233), (189, 219))[::-1], 7)
    wing = {"side": "low", "left": inner[:-1], "right": [outer[0] + [0.035, 0.0], *outer[1:-1]], "tip": inner[-1], "cuts": 4}
    spurs = [wing]
    for x, lean, tall in ((0.52, 0.075, 0.055), (0.64, 0.065, 0.05)):
        z = float(np.interp(x, top[:, 0], top[:, 1]))
        tip = np.array([x + lean, z + tall])
        spurs.append({"side": "top", "left": [[x - 0.022, z], [x + lean * 0.35, z + tall * 0.55]],
                      "right": [[x + 0.022, z], [x + lean * 0.35 + 0.018, z + tall * 0.42]], "tip": tip, "cuts": 3})  # fmt: skip
    return {"top": top, "low": low, "spurs": spurs, "columns": 16}


def shapes(size=1.0):
    fold = level("crease", 15)
    fold = fold[fold[:, 0] < 0.5]  # ends before the first flick
    edge = lash()["top"]
    fold[:, 1] = np.maximum(fold[:, 1], np.interp(fold[:, 0], edge[:, 0], edge[:, 1]) + 0.045)

    def grow(q):
        if isinstance(q, dict):
            return {k: grow(v) for k, v in q.items()}
        if isinstance(q, (str, int)):
            return q
        return round(float(q) * size, 5) if np.ndim(q) == 0 else [grow(v) for v in q]

    on = json.dumps(["Doll.Head", "Doll.Sclera.L"])
    out = {}
    for name, shape, thick, color in (
        ("Doll.Lash", lash(), 0.02, [0.04, 0.01, 0.02]),
        ("Doll.Crease", {**stroke(fold, 0.013), "columns": 8, "rows": 2}, 0.006, [0.5, 0.22, 0.12]),
        ("Doll.Brow", {**stroke(level("brow", 13), 0.032), "columns": 10, "rows": 2}, 0.008, [0.31, 0.05, 0.02]),
    ):
        out[name] = {"name": name, "shape": json.dumps(grow(shape)), "on": on, "color": json.dumps(color),
                     "thickness": round(thick * size, 5), "gap": round(0.003 * size, 5)}  # fmt: skip
    return out


def main():
    import bpy
    from mathutils import Matrix

    sys.path.insert(0, str(HERE.parents[1] / "src"))
    from mrelay.character import ops

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    ops._base(bpy.context, {"height": ops.DOLL_HEIGHT, "face": True})
    for side in "LR":
        old = bpy.data.objects.get(f"Doll.BrowLash.{side}")
        if old:
            bpy.data.objects.remove(old)
    for args in shapes().values():
        for side in "LR":
            old = bpy.data.objects.get(f"{args['name']}.{side}")
            if old:
                bpy.data.objects.remove(old)
        print(ops._plate(bpy.context, {**args, "mirror": True}).message)
    for obj in [o for o in bpy.data.objects if o.name.startswith("Doll.") and o.type == "MESH"]:
        if obj.matrix_world != Matrix.Identity(4):  # the right eye was a negative scale of the left one
            flip = obj.matrix_world.determinant() < 0
            obj.data = obj.data.copy()
            obj.data.transform(obj.matrix_world)
            if flip:
                obj.data.flip_normals()
            obj.matrix_world = Matrix.Identity(4)
    dolls = {o for o in bpy.data.objects if o.name.startswith("Doll.")}
    bpy.data.libraries.write(str(ops.ASSETS / "doll.blend"), dolls, fake_user=True, compress=True)


if __name__ == "__main__":
    main()
