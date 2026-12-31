# SPDX-License-Identifier: GPL-3.0-only
"""One eye out of two. A drawn character is the same left and right, so the right eye mirrored is a second
measurement of the left one: what hair hides on one side is seen on the other, and a point of the lashes that
only one side has is most likely hair. Colour and where the eyes look are not touched: these may differ.

A head that is turned a little makes one eye narrower and tilts it, so the two are laid over each other by a
stretch along and across, a slant and a shift, found from the lashes and the crease. numpy only."""

from __future__ import annotations

import numpy as np

from . import iris, lids

PLACES = 16
# how the two are made one: as they are, as a single even stroke, corner to corner
SMOOTH = {"lash": False, "crease": True, "brow": True, "upper": None, "lower": None}


def _side(one, turn, way):
    """The shapes of an eye seen from its iris: outwards and downwards, in pixels, whichever side it is on."""
    c, s = np.cos(turn), np.sin(turn)
    axes = np.array([[way * c, way * s], [-s, c]])
    centre = np.array(one["iris"]["centre"])

    def there(p):
        return (np.asarray(p, float) - centre) @ axes.T

    out = {"back": lambda p: np.asarray(p) @ axes + centre, "wide": one["iris"]["wide"]}
    for part in SMOOTH:
        if one.get(part):
            out[part] = {
                "line": there(one[part]["line"]),
                "thick": np.array(one[part]["thick"]),
                "clear": np.array(one[part].get("clear", [True] * len(one[part]["thick"])), float),
            }
    out["tufts"] = [{**t, "root": there(t["root"]), "tip": there(t["tip"])} for t in one["lash"]["tufts"]]
    return out


def _lay(q, p):
    """Points under a stretch, a slant and a shift (all relative: nought is no change)."""
    p = np.asarray(p, float)
    x, y = p[..., 0], p[..., 1]
    return np.stack([x * (1 + q[0]) + q[1], y * (1 + q[2]) + x * q[3] + q[4]], -1)


def _unlay(q, p):
    p = np.asarray(p, float)
    x = (p[..., 0] - q[1]) / (1 + q[0])
    return np.stack([x, (p[..., 1] - x * q[3] - q[4]) / (1 + q[2])], -1)


def _gaps(q, a, b, unit):
    """What is left between the two when `a` is laid over `b`, in shares of an iris."""
    out = []
    for part, weight in (("lash", 1.0), ("crease", 0.6)):
        if part not in a or part not in b:
            continue
        line, other = _lay(q, a[part]["line"]), b[part]["line"]
        inside = (line[:, 0] > other[0, 0]) & (line[:, 0] < other[-1, 0])
        off = (line[:, 1] - np.interp(line[:, 0], other[:, 0], other[:, 1])) / unit
        out.append(weight * off * inside * a[part]["clear"])
        if part == "lash":
            out.append(0.8 * (line[[0, -1], 0] - other[[0, -1], 0]) / unit)
    far = np.concatenate(out)
    far = far * np.minimum(1, np.sqrt(0.08 / np.maximum(np.abs(far), 1e-9)))  # one bad place does not pull
    # what an eye this size may do at all; the irises say how much narrower one of them is drawn
    held = (q - [b["wide"] / a["wide"] - 1, 0, 0, 0, 0]) * [1.0, 0.15 / unit, 1.0, 0.5, 0.15 / unit]
    return np.concatenate([far, held])


def _over(a, b, unit):
    q = np.array([b["wide"] / a["wide"] - 1, 0, 0, 0, 0.0])
    step = np.array([1e-4, 1e-3, 1e-4, 1e-4, 1e-3])
    for _ in range(25):
        now = _gaps(q, a, b, unit)
        slope = np.stack(
            [(_gaps(q + d, a, b, unit) - now) / s for d, s in zip(np.diag(step), step, strict=True)], 1
        )
        move = np.linalg.solve(slope.T @ slope + 1e-9 * np.eye(5), -slope.T @ now)
        q = q + move
        if np.abs(move / step).max() < 1:
            break
    return q


def _merged(p, q, unit, lift=0.0, smooth=True):
    """One band from two that lie over each other; every place is taken from whoever sees it."""
    if smooth is None:  # the edge of the open eye goes from corner to corner on both sides
        at, own = np.linspace(0, 1, PLACES), np.linspace(0, 1, len(p["line"]))
        both = [np.stack([np.interp(at, own, c) for c in one["line"].T], 1) for one in (p, q)]
        yes = np.ones(PLACES, bool)
        return {"line": sum(both) / 2, "thick": np.zeros(PLACES), "both": yes, "any": yes}
    x = np.linspace(min(p["line"][0, 0], q["line"][0, 0]), max(p["line"][-1, 0], q["line"][-1, 0]), PLACES)
    total, line, thick, sides = 0, 0, 0, []
    for one, up in ((p, lift / 2), (q, -lift / 2)):
        at = one["line"][:, 0]
        clear = np.interp(x, at, one["clear"]) * ((x >= at[0]) & (x <= at[-1]))
        sides.append(clear > 0.5)
        w = clear + 1e-3 / (1 + np.maximum(np.maximum(at[0] - x, x - at[-1]), 0)) ** 2
        # beyond its end a band goes on the way it was going
        y = np.interp(x, at, one["line"][:, 1])
        for end, inner, beyond in ((0, 2, x < at[0]), (-1, -3, x > at[-1])):
            rise = (one["line"][end, 1] - one["line"][inner, 1]) / (at[end] - at[inner])
            y = np.where(beyond, one["line"][end, 1] + rise * (x - at[end]), y)
        total, line = total + w, line + w * (y + up)
        thick = thick + w * np.interp(x, at, one["thick"])
    y = line / total
    if smooth:  # a single stroke of the pen: one even curve through what both sides show
        u = 2 * (np.r_[p["line"][:, 0], q["line"][:, 0]] - x[0]) / (x[-1] - x[0]) - 1
        v = np.r_[p["line"][:, 1] + lift / 2, q["line"][:, 1] - lift / 2]
        clear = np.r_[p["clear"], q["clear"]] + 0.03
        w = clear
        held = np.diag([0, 0, 0, 0.05, 0.1])
        for _ in range(12):
            m = np.vander(u, 5, increasing=True)
            c = np.linalg.solve(m.T * w @ m + held, m.T * w @ v)
            w = clear / (1 + ((v - m @ c) / (0.03 * unit)) ** 2)
        y = np.vander(np.linspace(-1, 1, PLACES), 5, increasing=True) @ c
    both = np.logical_and(*sides)
    return {
        "line": np.stack([x, y], 1),
        "thick": thick / total,
        "both": both,
        "any": sides[0] | sides[1],
    }


def one_of(eyes, turn):
    """The shape both eyes share, or None when they are not the same (a wink, a head turned far). `eyes`: left
    and right in the picture, as iris.read tells them. In shares of the iris' width, from the middle of the
    iris outwards and downwards; and laid back over both eyes, in pixels of the picture."""
    if len(eyes) != 2 or not all(one["lash"] for one in eyes):
        return None
    a, b = (_side(one, turn, way) for one, way in zip(eyes, (-1, 1), strict=True))
    unit = (a["wide"] + b["wide"]) / 2
    q = _over(a, b, unit)
    off = {}
    laid = {}
    for part in SMOOTH:
        if part in a and part in b:
            one, two = {**a[part], "line": _lay(q, a[part]["line"])}, b[part]
            x = np.linspace(
                max(one["line"][0, 0], two["line"][0, 0]), min(one["line"][-1, 0], two["line"][-1, 0]), 24
            )
            gap = np.interp(x, *two["line"].T) - np.interp(x, *one["line"].T)
            # only where both were really seen; what was bridged under hair is a guess
            sure = [np.interp(x, side["line"][:, 0], side["clear"]) > 0.6 for side in (one, two)]
            gap = gap[np.logical_and(*sure)]
            # a raised brow is an expression, not a shape
            lift = float(np.median(gap)) if part == "brow" and len(gap) else 0.0
            if len(gap):
                off[part] = float(np.median(np.abs(gap - lift))) / unit
            laid[part] = _merged(one, two, unit, lift, SMOOTH[part]) | {"lift": lift / unit}
        elif part in a or part in b:
            one = {**a[part], "line": _lay(q, a[part]["line"])} if part in a else b[part]
            laid[part] = _merged(one, one, unit, 0.0, SMOOTH[part]) | {
                "lift": 0.0,
                "only": "左" if part in a else "右",
            }
            laid[part]["both"][:] = False
    if off.get("lash", 1) > 0.12 or not 0.6 < 1 + q[0] < 1.65 or not 0.6 < 1 + q[2] < 1.65:
        return None
    tufts, lone = [], []
    right = list(b["tufts"])
    for t in a["tufts"]:
        root, tip = _lay(q, t["root"]), _lay(q, t["tip"])
        near = [
            (np.hypot(*(tip - o["tip"])) + 0.5 * np.hypot(*(root - o["root"])), i)
            for i, o in enumerate(right)
        ]
        if near and min(near)[0] < 0.4 * unit:
            o = right.pop(min(near)[1])
            tufts.append(((root + o["root"]) / 2, (tip + o["tip"]) / 2, (t["wide"] + o["wide"]) / 2))
        else:
            lone.append({"eye": "左", "tip": t["tip"]})
    lone += [{"eye": "右", "tip": o["tip"]} for o in right]

    # both were laid over the right eye; half way between them neither is preferred
    half = q / 2
    middle = {k: v | {"line": _unlay(q, v["line"])} for k, v in laid.items()}

    def shares(p):
        return (_lay(half, _unlay(q, p)) / unit).round(4).tolist()

    out = {
        "unit": round(unit, 2),
        "narrower": round(float(1 + q[0]), 3),
        "off": {k: round(v, 3) for k, v in off.items()},
        "iris": {
            "tall": round(
                float(np.mean([o["iris"]["ellipse"]["tall"] / o["iris"]["ellipse"]["wide"] for o in eyes])), 3
            )
        },
        "tufts": [
            {"root": shares(r), "tip": shares(t), "wide": round(float(w / unit), 4)}
            for r, t, w in sorted(tufts, key=lambda z: z[0][0])
        ],
        "lone": [
            {"eye": one["eye"], "tip": side["back"](one["tip"]).round(2).tolist()}
            for one in lone
            for side in (a if one["eye"] == "左" else b,)
        ],
    }
    drawn = [{}, {}]
    for part, v in laid.items():
        out[part] = {
            "line": shares(v["line"]),
            "thick": (v["thick"] / unit).round(4).tolist(),
            "both": v["both"].tolist(),
            "seen": round(float(v["any"].mean()), 2),
            "lift": round(v["lift"], 3),
        }
        if "only" in v:
            out[part]["only"] = v["only"]
        drawn[0][part] = a["back"](middle[part]["line"] - [0, v["lift"] * unit / 2])
        drawn[1][part] = b["back"](v["line"] + [0, v["lift"] * unit / 2])
    drawn[0]["tufts"] = [a["back"](_unlay(q, np.array([r, t]))) for r, t, _ in tufts]
    drawn[1]["tufts"] = [b["back"](np.array([r, t])) for r, t, _ in tufts]
    return out, drawn


TINTS = {"lash": (1, 0, 0), "crease": (1, 0.6, 0), "brow": (1, 0, 1), "tufts": (0, 0.85, 0)}
TINTS |= {"upper": (0, 0.9, 1), "lower": (0, 0.9, 1)}


def shown(rgb, at, turn, apart, drawn):
    """The shape both share, over each eye."""
    out = []
    for spot, shapes in zip(at, drawn, strict=True):
        far = iris.Upright(rgb, spot, turn, apart, iris.FAR, iris.RAISED)
        p = far.rgb.copy()
        for part, lines in shapes.items():
            for line in lines if part == "tufts" else [lines]:
                lids.stroke(p, far.ahead(line), TINTS[part])
        out.append(p)
    return np.concatenate(out, 1)
