"""The dress of the Q character as a recipe: python outfit.py writes src/mrelay/recipe/library/doll_dress.json."""

import json
import math
from pathlib import Path

WHITE, CREAM = [0.86, 0.79, 0.72], [0.8, 0.7, 0.62]
BLACK, ORANGE, GOLD = [0.022, 0.018, 0.02], [0.8, 0.16, 0.03], [0.78, 0.42, 0.08]
S = 1 / 6.84


def r(v):
    return [r(x) for x in v] if isinstance(v, (list, tuple)) else round(v * S, 5)


def cloth(name, points, radii, color, bones="torso", wave=None, thickness=0.03, mirror=False, trim=0, lining=None, **shape):
    if wave:
        shape["wave"] = r(wave)
    shape |= {"points": r(points), "radii": r(radii), "thickness": r(thickness)}
    args = {"name": name, "shape": shape, "color": color, "bones": bones, "mirror": mirror, "trim": trim}
    return {"call": "character.garment", "args": args | ({"lining": lining} if lining else {})}


def tube(name, points, radii, up=(0, 0, 1), sides=8):
    return {"tube": {"points": r(points), "radii": r(radii), "sides": sides, "up": list(up)}, "name": name}


def paint(material, on, color, rough=0.5, metal=0):
    return {"material": material, "on": on, "set": {"Base Color": color, "Roughness": rough, "Metallic": metal}}


class Frame:
    """A spot on the figure: across, up and out, turned to `turn` degrees (0 front, 90 her left)."""

    def __init__(self, at, turn, size=1.0):
        t = math.radians(turn)
        self.at, self.size = at, size
        self.out, self.side = (math.sin(t), -math.cos(t), 0), (math.cos(t), math.sin(t), 0)

    def __call__(self, across, up, out):
        k = self.size
        return [self.at[i] + k * (across * self.side[i] + out * self.out[i]) + (k * up if i == 2 else 0) for i in range(3)]


def merge(name, names):
    """One object per material group, smoothed like every other part."""
    first = names[0]
    joined = [{"op": "object.join", "on": [*names[1:], first]}] if len(names) > 1 else []
    return [*joined, {"modifier": "SUBSURF", "on": first, "set": {"levels": 1, "render_levels": 2}, "name": "Subdivision"}]


def flower(name, f, color):
    steps, names = [], []
    for layer, (count, long, lift, half) in enumerate(((12, 1.0, 0.0, 0), (10, 0.72, 0.13, 0.5))):
        for i in range(count):
            a = math.tau * (i + half) / count
            p = lambda q, o: f(q * math.cos(a), q * math.sin(a), o + lift)  # noqa: B023, E731
            w = 0.155 if layer == 0 else 0.14
            radii = [[w * 0.35, 0.03], [w, 0.05], [w * 0.95, 0.045], [w * 0.25, 0.02]]
            n = f"{name}.Petal{layer}{i:02}"
            steps.append(tube(n, [p(0.12, 0.05), p(long * 0.45, 0.09), p(long * 0.8, 0.07), p(long, 0.02)],
                              [[x * f.size for x in q] for q in radii], up=f.out))  # fmt: skip
            names.append(n)
    n = f"{name}.Heart"
    k = f.size
    steps.append(tube(n, [f(0, 0, 0.06), f(0, 0, 0.2), f(0, 0, 0.3), f(0, 0, 0.36)], [[0.2 * k] * 2, [0.24 * k] * 2, [0.18 * k] * 2, [0.06 * k] * 2]))
    return [*steps, paint(f"{name}.Petal", names, color), paint(f"{name}.Heart", [n], [0.85, 0.6, 0.28], 0.4), *merge(name, [*names, n])]


def bow(name, f, color, tails=1.0, spread=0.35, loops=True, flare=0.0):
    k, steps, names = f.size, [], []
    scale = lambda radii: [[x * k for x in q] for q in radii]  # noqa: E731
    for s, side in ((1, "L"), (-1, "R")):
        if loops:
            n = f"{name}.Loop{side}"
            steps.append(tube(n, [f(s * 0.06, 0, 0.06), f(s * 0.3, 0.05, 0.1), f(s * 0.68, 0.1, 0.1), f(s * 0.95, 0.08, 0.05)],
                              scale([[0.10, 0.08], [0.2, 0.12], [0.3, 0.12], [0.24, 0.05]]), up=f.out))  # fmt: skip
            names.append(n)
        n = f"{name}.Tail{side}"
        steps.append(tube(n, [f(s * 0.05, -0.05, 0.03), f(s * spread * 0.55, -0.45 * tails, 0.05 + 0.45 * tails * flare), f(s * spread, -tails, 0.03 + tails * flare)],
                          scale([[0.07, 0.03], [0.16, 0.035], [0.24, 0.03]]), up=f.out))  # fmt: skip
        names.append(n)
    n = f"{name}.Knot"
    if loops:
        steps.append(tube(n, [f(0, 0.14, 0.08), f(0, 0.05, 0.13), f(0, -0.05, 0.13), f(0, -0.14, 0.08)], scale([[0.09, 0.07], [0.13, 0.1], [0.13, 0.1], [0.09, 0.07]]), up=f.out))
        names.append(n)
    creases = {"crease": 0.7, "on": [x for x in names if ".Tail" in x], "select": {"sharp": 50}}
    return [*steps, creases, paint(f"{name}.Cloth", names, color, 0.55), *merge(name, names)]


def tassel(name, f, long=0.6):
    k = f.size
    a = tube(f"{name}.Bead", [f(0, 0.12, 0), f(0, 0.05, 0), f(0, -0.05, 0), f(0, -0.1, 0)], [[0.03 * k] * 2, [0.09 * k] * 2, [0.09 * k] * 2, [0.04 * k] * 2], up=f.out)
    b = tube(f"{name}.Fringe", [f(0, -0.1, 0), f(0, -0.2, 0), f(0, -0.1 - long, 0)], [[0.05 * k] * 2, [0.09 * k] * 2, [0.14 * k] * 2], up=f.out)
    return [a, b, paint(f"{name}.Gold", [f"{name}.Bead", f"{name}.Fringe"], GOLD, 0.3, 0.6), *merge(name, [f"{name}.Bead", f"{name}.Fringe"])]


def steps():
    waist, y = 3.2, 0.06
    # The skirt outline, read off the sheet: height, half width, half depth.
    line = [(3.2, 0.45, 0.39), (2.9, 0.74, 0.66), (2.45, 1.08, 0.97), (1.95, 1.38, 1.22), (1.45, 1.64, 1.44), (1.02, 1.82, 1.6)]
    skirt = lambda grow, end=None: ([[0, y, z] for z, *_ in line if end is None or z >= end], [[a + grow, b + grow] for z, a, b in line if end is None or z >= end])  # noqa: E731
    white, orange, black = "=cloth", "=accent", "=dark"
    out = [
        # inner to outer
        cloth("Skirt.Ruffle", [[0, y, 1.5], [0, y, 1.15], [0, y, 0.98], [0, y, 0.76]], [[1.5, 1.32], [1.68, 1.48], [1.76, 1.55], [1.88, 1.66]], white, "hips", [0, 0.04, 0.08, 0.11], folds=30, rows=6),
        cloth("Skirt.Under", *skirt(-0.03), white, "hips", [0, 0.02, 0.04, 0.05, 0.06, 0.07], folds=26, rows=12, trim=0.07),
        cloth("Skirt.Panel", *skirt(0.075), black, "hips", [0, 0.015, 0.03, 0.04, 0.05, 0.06], folds=22, rows=12, start=21, end=159, mirror=True, trim=0.06),
        cloth("Skirt.Over", [[0, y, z] for z in (3.2, 2.9, 2.45, 1.95, 1.5, 1.25)], [[0.5, 0.44], [0.86, 0.78], [1.25, 1.14], [1.6, 1.44], [1.89, 1.69], [2.08, 1.86]], white, "hips",
              [0, 0.015, 0.03, 0.04, 0.045, 0.05], folds=18, rows=14, start=9, end=171, mirror=True, trim=0.05, lining=orange, thickness=0.035,
              hem=[[9, 0.2], [26, 0.42], [42, 0.66], [58, 0.86], [74, 0.98], [90, 1.0], [106, 0.98], [122, 0.86], [140, 0.64], [157, 0.4], [171, 0.2]]),
        cloth("Sash", *skirt(0.15), orange, "hips", [0, 0.004, 0.006, 0.01, 0.014, 0.018], folds=40, rows=12, start=6, end=24, trim=0.05, lining=orange),
        {"call": "character.fitted", "args": {"name": "Bodice", "box": r([[-0.47, -0.6, 3.15], [0.47, 0.6, 4.33]]), "gap": r(0.035), "thickness": r(0.025), "color": white, "bones": "torso"}},
        cloth("Corset", [[0, 0, 3.5], [0, 0, 3.4], [0, 0, 3.26], [0, 0, 3.14]], [[0.53, 0.46], [0.5, 0.44], [0.5, 0.44], [0.54, 0.48]], black, "torso", rows=4, sides=20, thickness=0.05, edge=0.9),
        cloth("Sleeve.Puff", [[0.42, 0, 4.0], [0.6, 0, 4.0], [0.85, 0, 3.99], [1.08, 0, 3.99], [1.2, 0, 3.99]], [[0.26, 0.26], [0.32, 0.33], [0.35, 0.36], [0.29, 0.3], [0.19, 0.2]], white, "arm", [0, 0.012, 0.014, 0.012, 0.01], folds=14, rows=9, mirror=True),
        cloth("Sleeve.Lower", [[1.16, 0, 3.99], [1.24, 0, 3.99], [1.42, 0, 3.99], [1.58, 0, 3.99]], [[0.24, 0.25], [0.2, 0.21], [0.31, 0.32], [0.36, 0.37]], white, "arm", [0.02, 0.01, 0.018, 0.035], folds=16, rows=7, mirror=True),
        cloth("Sleeve.Cuff", [[1.5, 0, 3.99], [1.62, 0, 3.99], [1.76, 0, 3.99]], [[0.17, 0.18], [0.2, 0.21], [0.27, 0.28]], white, "arm", [0.0, 0.015, 0.035], folds=14, rows=5, mirror=True),
        cloth("Sleeve.Cap", [[0.34, 0, 4.0], [0.5, 0, 4.0], [0.72, 0, 3.99], [0.94, 0, 3.98]], [[0.27, 0.28], [0.35, 0.37], [0.41, 0.43], [0.45, 0.47]], white, "arm", [0, 0.01, 0.02, 0.045], folds=16, rows=7, mirror=True, trim=0.08),
        cloth("Collar.Cape", [[0, 0.01, 4.42], [0, 0, 4.36], [0, 0, 4.26], [0, -0.01, 4.06]], [[0.24, 0.23], [0.4, 0.35], [0.62, 0.5], [0.82, 0.62]], white, "chest", [0, 0.004, 0.01, 0.03], folds=26, rows=7, start=15, end=345, hem=[[15, 1.0], [40, 0.86], [90, 0.92], [180, 1.0], [270, 0.92], [320, 0.86], [345, 1.0]], thickness=0.035),
        cloth("Collar.Stand", [[0, 0.01, 4.27], [0, 0.01, 4.38], [0, 0.01, 4.5]], [[0.24, 0.22], [0.25, 0.23], [0.31, 0.29]], white, "chest", [0, 0.01, 0.03], folds=18, rows=4),
        cloth("Jabot", [[0, -0.41, 4.02], [0, -0.45, 3.86], [0, -0.47, 3.68]], [[0.07, 0.04], [0.17, 0.05], [0.25, 0.06]], white, "chest", [0, 0.012, 0.03], folds=10, rows=6),
        {"call": "character.fitted", "args": {"name": "Boots", "box": r([[-0.6, -0.7, -0.01], [0.6, 0.6, 1.0]]), "gap": r(0.05), "thickness": r(0.03), "heel": r(0.27), "color": "=boots", "bones": "leg"}},
        cloth("Heel", [[0.3, 0.07, 0.3], [0.3, 0.08, 0.16], [0.3, 0.1, -0.05]], [[0.15, 0.14], [0.115, 0.105], [0.1, 0.09]], [0.16, 0.05, 0.03], "leg", rows=4, sides=12, thickness=0.085, edge=0.8, mirror=True),
    ]
    # Laces climb the front of the boot in a zigzag.
    front = [(0.36, -0.275), (0.48, -0.205), (0.6, -0.17), (0.72, -0.17), (0.84, -0.19)]
    for i, (z, depth) in enumerate(front):
        for s, k in ((1, "L"), (-1, "R")):
            lean = 0.03 if i % 2 else -0.03
            out.append(tube(f"Lace{i}{k}", [[s * 0.3 - 0.1, depth + 0.045, z - lean], [s * 0.3, depth, z], [s * 0.3 + 0.1, depth + 0.045, z + lean]], [[0.018, 0.018]] * 3))
    out.append(paint("Lace", [f"Lace{i}{k}" for i in range(5) for k in "LR"], orange, 0.6))
    for k in "LR":
        out += merge("Lace", [f"Lace{i}{k}" for i in range(5)])
    # Straps from the waist over the skirt, and the charm on her left.
    for s, k in ((1, "L"), (-1, "R")):
        line = [(8, 3.13, 0.56, 0.5), (30, 2.98, 0.78, 0.7), (55, 2.78, 0.98, 0.88), (80, 2.62, 1.13, 1.02), (105, 2.6, 1.15, 1.04)]
        path = [[s * a * math.sin(math.radians(t)), y - b * math.cos(math.radians(t)), z] for t, z, a, b in line]
        out += [tube(f"Strap{k}", path, [[0.02, 0.055]] * 5), paint("Strap", [f"Strap{k}"], black), *merge("Strap", [f"Strap{k}"])]
    charm = Frame((0.27, -0.66, 3.05), 18, 0.42)
    for i, (drop, long) in enumerate(((0.0, 0.35), (-0.75, 0.8))):
        out += tassel(f"Charm{i}", Frame(charm(0.12 * i, drop, 0.05 + 0.2 * i), 18, 0.4), long)
    out += flower("Brooch", Frame((0.0, -0.62, 4.08), 0, 0.19), orange) + bow("Tie", Frame((0.0, -0.57, 4.02), 0, 0.36), black, tails=0.95, spread=0.3, loops=False)
    for s, k in ((1, "L"), (-1, "R")):
        side = Frame((s * 0.8, -0.99, 2.42), s * 38, 0.42)
        out += bow(f"Hip{k}.Bow", side, black, tails=1.25, spread=0.42, flare=0.62)
        out += flower(f"Hip{k}.Flower", Frame(side(0, 0.1, 0.22), s * 38, 0.18), orange)
        out += tassel(f"Hip{k}.TasselA", Frame(side(-0.12, -0.3, 0.32), s * 38, 0.32)) + tassel(f"Hip{k}.TasselB", Frame(side(0.14, -0.36, 0.36), s * 38, 0.32))
        ear = Frame((s * 1.0, 0.36, 4.62), s * 90, 0.12)
        out += flower(f"Ear{k}.Flower", ear, GOLD) + tassel(f"Ear{k}.Tassel", Frame((s * 1.02, 0.36, 4.44), s * 90, 0.3), 0.7)
    out += bow("BackBow", Frame((0, 0.95, 2.84), 180, 0.66), black, tails=1.2, spread=0.45, flare=0.6)
    tie = Frame((1.3, 0.42, 6.12), 66, 0.42)
    out += flower("HairFlower", tie, orange) + bow("HairBow", Frame(tie(0.3, -1.25, 0.3), 72, 0.56), black, tails=1.0, spread=0.32)
    out += bow("HairRibbon", Frame(tie(0.42, -1.65, 0.12), 72, 0.78), white, tails=1.35, spread=0.3, loops=False) + tassel("HairTassel", Frame(tie(0.55, -3.0, 0.42), 72, 0.44), 0.8)
    return out


if __name__ == "__main__":
    base = {"call": "character.base", "args": {"height": 1.0}}
    style = {"height": 1.0, "length": "=length", "volume": "=volume", "curl": "=curl", "red": "=hair[0]", "green": "=hair[1]", "blue": "=hair[2]"}
    recipe = {
        "name": "doll_dress", "kind": "character", "about": "Q 版娃娃：素体、发型、礼服和饰品",
        "params": {
            "length": {"min": 0.55, "max": 1.15, "default": 1.0},
            "volume": {"min": 0.99, "max": 1.1, "default": 1.0},
            "curl": {"min": -0.25, "max": 0.25, "default": 0.0},
            "hair": {"choices": [[0.89, 0.22, 0.04], [0.05, 0.035, 0.03], [0.78, 0.58, 0.3], [0.62, 0.66, 0.75], [0.72, 0.22, 0.3], [0.07, 0.13, 0.3]], "default": [0.89, 0.22, 0.04]},
            "cloth": {"choices": [WHITE, [0.75, 0.8, 0.88], [0.88, 0.72, 0.72]], "default": WHITE},
            "accent": {"choices": [ORANGE, [0.05, 0.2, 0.5], [0.5, 0.03, 0.12], [0.06, 0.3, 0.2]], "default": ORANGE},
            "dark": {"choices": [BLACK, [0.03, 0.03, 0.09], [0.09, 0.02, 0.03]], "default": BLACK},
            "boots": {"choices": [CREAM, BLACK], "default": CREAM},
        },
        "steps": [base, {"call": "character.hairstyle", "args": style}, *steps()],
    }  # fmt: skip
    out = Path(__file__).parents[2] / "src/mrelay/recipe/library/doll_dress.json"
    out.write_text(json.dumps(recipe, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(len(recipe["steps"]), out.stat().st_size)
