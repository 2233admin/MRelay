"""A character nobody has seen: drawn from numbers, so that a test can hand over a new picture and know what is on it."""

import numpy as np

WIDE, TALL = 700, 1000
MID, CROWN, CHIN, GROUND, HALF = 340, 60, 380, 960, 150  # pixels; three heads tall
EYE = {"x": 70, "z": 235, "wide": 36, "top": 34, "low": 30}  # round, wide open, further apart than on the doll


def _loop(cx, cy, a, b, n=12, start=0.0):
    t = start + np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + a * np.cos(t), cy + b * np.sin(t)], 1)


def _side(points, sign):
    return (np.asarray(points, float) * [sign, 1] + [MID, 0]).round(1).tolist()


def sheet():
    """What an agent would read off the picture: the `lines` argument of character.trace."""
    x, y, a, up, down = (EYE[k] for k in ("x", "z", "wide", "top", "low"))
    t, u = np.linspace(np.pi, 0, 9), np.linspace(0.84 * np.pi, 0.16 * np.pi, 9)
    lines = {
        "lid.top": (np.stack([x + a * np.cos(t), y - up * np.sin(t) ** 0.8], 1), False),
        "lid.low": (np.stack([x + a * np.cos(t), y + down * np.sin(t) ** 0.8], 1), False),
        "iris": (_loop(x, y + 2, 23, 27)[[*range(11, 12), *range(0, 8)]], False),
        "pupil": (_loop(x, y + 4, 9, 12), True),
        "light": (_loop(x - 7, y - 9, 5, 6), True),
        "lash.top": (np.stack([x + (a + 3) * np.cos(u), y - (up + 8) * np.sin(u) ** 0.8], 1), False),
        "lash.low": (np.stack([x + (a + 1) * np.cos(u), y - (up - 1) * np.sin(u) ** 0.8], 1), False),
        "brow": ([(x - 30, y - 62), (x, y - 70), (x + 32, y - 62)], False),
    }
    out = {}
    for name, (points, closed) in lines.items():
        for side, sign in (("L", 1), ("R", -1)):
            out[f"{name}.{side}"] = {"view": "front", "map": "keep", "at": _side(points, sign), "closed": closed}
    out["mouth"] = {"view": "front", "map": "keep", "at": [[MID - 9, 342], [MID, 344], [MID + 9, 342]]}
    out["face.jaw"] = {"view": "front", "map": "keep", "at": jaw()[4:-4]}
    marks = {"crown": [MID, CROWN], "chin": [MID, CHIN], "cheek.L": [MID + HALF, 215], "cheek.R": [MID - HALF, 215], "ground": [MID, GROUND]}  # fmt: skip
    return {"unit": 0.01, "ground": GROUND, "views": {"front": MID}, "marks": marks, "lines": out}


def jaw():
    t = np.linspace(0, np.pi, 21)
    p = np.stack([MID - HALF * 0.93 * np.abs(np.cos(t)) ** 0.85 * np.sign(np.cos(t)), 255 + (CHIN - 255) * np.sin(t) ** 0.9], 1)
    return p.round(1).tolist()


def picture():
    """Rows of rgb, top first."""
    y, x = np.mgrid[:TALL, :WIDE] + 0.5
    rgb = np.ones((TALL, WIDE, 3)) * 0.98

    def fill(inside, color, edge=None):
        rgb[inside] = color
        if edge is not None:
            rim = inside & ~(np.roll(inside, 2, 0) & np.roll(inside, -2, 0) & np.roll(inside, 2, 1) & np.roll(inside, -2, 1))
            rgb[rim] = edge

    skin, ink = (0.98, 0.88, 0.8), (0.2, 0.12, 0.1)
    fill((np.abs(x - MID) < 60) & (y > 400) & (y < 940), (0.35, 0.5, 0.75), ink)
    top = ((x - MID) / HALF) ** 2 + ((y - 215) / (215 - CROWN)) ** 2 < 1
    low = np.array(jaw())
    under = (y >= 215) & (y < np.interp(x, low[:, 0], low[:, 1], left=0, right=0))
    fill(top | under, skin, ink)
    for sign in (1, -1):
        for name, color in (("iris", (0.3, 0.55, 0.4)), ("pupil", (0.08, 0.15, 0.1))):
            a, b, down = (23, 27, 2) if name == "iris" else (9, 12, 4)
            fill(((x - MID - sign * EYE["x"]) / a) ** 2 + ((y - EYE["z"] - down) / b) ** 2 < 1, color, ink)
    return rgb
