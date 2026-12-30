"""Blouse of Q.png, read from the picture into flat pieces (metres, on the 169 cm mannequin of the ZOZO examples).

PIECES: name -> outline of named edges, counter-clockwise, and where the flat piece is laid at first.
SEAMS:  (piece, edge, piece, edge). A longer edge is gathered into the shorter one.
"""
import json
import math
import sys

import numpy as np

H = 0.013
FINE = {"Collar": 0.009}


def bez(p, q, r=None, s=None, n=40):
    p, q = np.asarray(p, float), np.asarray(q, float)
    t = np.linspace(0, 1, n)[:, None]
    if r is None:
        return p + (q - p) * t
    r, s = np.asarray(r, float), np.asarray(s, float)
    return (1 - t) ** 3 * p + 3 * (1 - t) ** 2 * t * q + 3 * (1 - t) * t * t * r + t ** 3 * s


def length(c):
    return float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum())


def mirror(c):
    return (np.asarray(c) * (-1, 1))[::-1]


def join(*cs):
    return np.vstack([cs[0]] + [c[1:] for c in cs[1:]])


def bodice(neck, tip, pit, across, under, hem, drop):
    """Front or back, whole: gathered at the waist, so the hem is much wider than the waist."""
    neck, tip = np.array(neck), np.array(tip)
    side = bez((hem, -drop), (under, 0))
    hole = join(bez((under, 0), (under - 0.045, 0), (across, 0.03), (across, 0.075)),
                bez((across, 0.075), (across, 0.12), (tip[0] - 0.004, tip[1] - 0.03), tip))
    shoulder = bez(tip, neck)
    half = bez(neck, (neck[0] - 0.004, pit + 0.35 * (neck[1] - pit)), (0.045, pit), (0, pit))
    return [("hem", bez((-hem, -drop), (hem, -drop))), ("side L", side), ("arm L", hole), ("shoulder L", shoulder),
            ("neck", join(half, mirror(half))), ("shoulder R", mirror(shoulder)), ("arm R", mirror(hole)), ("side R", mirror(side))]


def strip(long, high, long_top=None):
    a, b = long / 2, (long_top or long) / 2
    return [("bottom", bez((-a, 0), (a, 0))), ("end 1", bez((a, 0), (b, high))), ("top", bez((b, high), (-b, high))), ("end 2", bez((-b, high), (-a, 0)))]


def puff(wide, cap, long, foot):
    """Puff sleeve: a high, wide cap, and a foot that is gathered into the band at the elbow."""
    a = wide / 2
    half = bez((a, 0), (0.62 * a, 0.004), (0.42 * a, cap), (0, cap))
    return [("foot", bez((-foot / 2, -long), (foot / 2, -long))), ("seam 1", bez((foot / 2, -long), (a, 0))),
            ("cap 1", half), ("cap 2", mirror(half)), ("seam 2", bez((-a, 0), (-foot / 2, -long)))]


def cape(inner, outer, gap):
    """A flat ring, open at the centre front, seen from above: the big turned-down collar."""
    a, b = math.radians(-90 + gap), math.radians(270 - gap)
    arc = lambda r, p, q, n=160: np.c_[r * np.cos(np.linspace(p, q, n)), r * np.sin(np.linspace(p, q, n))]
    o, i = arc(outer, a, b), arc(inner, b, a)
    o[:, 1] *= 0.92                                          # a little less deep in front and behind than over the shoulders
    return [("rim", o), ("front R", bez(o[-1], i[0])), ("neck", i), ("front L", bez(i[-1], o[0]))]


def flutter(top, foot, high):
    """An oversleeve that only covers the shoulder: part of a ring, sewn to the upper armhole, open under the arm."""
    r = high * top / (foot - top)
    a = top / r / 2
    arc = lambda q, x, y: np.c_[q * np.sin(np.linspace(x, y, 120)), -q * np.cos(np.linspace(x, y, 120))]
    o, i = arc(r + high, -a, a), arc(r, a, -a)
    return [("foot", o), ("open 1", bez(o[-1], i[0])), ("cap", i), ("open 2", bez(i[-1], o[0]))]


P = {}
P["Front"] = bodice((0.088, 0.200), (0.172, 0.166), 0.138, 0.158, 0.258, 0.275, 0.200)
P["Back"] = bodice((0.088, 0.206), (0.172, 0.172), 0.186, 0.168, 0.248, 0.265, 0.195)
P["Belt front"] = strip(0.366, 0.085, 0.385)
P["Belt back"] = strip(0.366, 0.085, 0.385)
P["Collar"] = strip(0.58, 0.046, 0.60)
for t in "LR":
    P[f"Sleeve {t}"] = puff(0.36, 0.118, 0.225, 0.48)
    P[f"Band {t}"] = strip(0.305, 0.022)

P["Cape"] = cape(0.0725, 0.205, 7)
for t in "LR":
    P[f"Bell {t}"] = flutter(0.27, 0.52, 0.150)
    P[f"Cuff {t}"] = strip(0.48, 0.080, 0.40)

SEAMS = [("Front", "hem", "Belt front", "top"), ("Back", "hem", "Belt back", "top"),
         ("Belt front", "end 1", "Belt back", "end 1"), ("Belt front", "end 2", "Belt back", "end 2"), ("Collar", "end 1", "Collar", "end 2")]
for t in "LR":
    SEAMS += [("Front", f"side {t}", "Back", f"side {t}"), ("Front", f"shoulder {t}", "Back", f"shoulder {t}"),
              (f"Sleeve {t}", "seam 1", f"Sleeve {t}", "seam 2"), (f"Sleeve {t}", "foot", f"Band {t}", "top"), (f"Band {t}", "end 1", f"Band {t}", "end 2"),
              (f"Sleeve {t}", "cap 1", "Front", f"arm {t}"), (f"Sleeve {t}", "cap 2", "Back", f"arm {t}")]

    SEAMS += [(f"Cuff {t}", "end 1", f"Cuff {t}", "end 2"), (f"Cuff {t}", "top", f"Band {t}", "bottom")]
STAGES = [["Front", "Back", "Belt front", "Belt back", "Sleeve L", "Sleeve R", "Band L", "Band R"], ["Bell L", "Bell R"], ["Cuff L", "Cuff R"], ["Cape"], ["Collar"]]


CLOTH = dict(density=1.0, young=2500.0, bend=0.25, friction=0.25, strain=6.0)
BANDS = dict(density=1.0, young=6000.0, bend=30.0, friction=0.35, strain=6.0)
FIRM = ("Belt", "Band")
FRAMES = 70
NECK = 0.45


def collar(sew, run, back, front, h):
    """The strip opens at the centre back, so its two outer parts go to the back and the middle to the front."""
    n, m = len(run), len(back) // 2
    k = round(h * (n - 1))
    sew(run[: k + 1], back[: m + 1], "Back")
    sew(run[n - 1 - k:], back[m:], "Back")
    sew(run[k: n - k], front, "Front")


def inset(curve, away, share=(0.0, 1.0)):
    """A sewing line inside a piece, *away* from its edge (to the left of the way the edge runs)."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    n = max(3, round(d[-1] * (share[1] - share[0]) / H))
    t = np.linspace(share[0], share[1], n + 1) * d[-1]
    at = lambda q: np.c_[np.interp(q, d, curve[:, 0]), np.interp(q, d, curve[:, 1])]
    w = at(np.minimum(t + 1e-4, d[-1])) - at(np.maximum(t - 1e-4, 0))
    return at(t) + away * np.c_[-w[:, 1], w[:, 0]] / np.linalg.norm(w, axis=1)[:, None]


def lines(name):
    """Where the oversleeve is stitched on: 1.2 cm inside the upper armhole."""
    if name not in ("Front", "Back"):
        return []
    o = dict(P[name])
    left = inset(o["arm L"], 0.012, (0.45, 0.93))
    return [("bell L", left), ("bell R", left * (-1, 1))]


def bell_seams(sew, bell, front, back):
    m = len(bell) // 2
    sew(bell[: m + 1], front, "Front")
    sew(bell[m:], back, "Back")


def cape_seams(sew, run, back, front):
    """The ring's inner edge: right front, back, left front."""
    n, m = len(run), len(front) // 2
    f = length(dict(P["Front"])["neck"]) / 2
    k = round((n - 1) * f / (2 * f + length(dict(P["Back"])["neck"])))
    sew(run[: k + 1], front[m:], "Front")
    sew(run[k: n - k], back, "Back")
    sew(run[n - 1 - k:], front[: m + 1], "Front")


def report():
    edge = lambda p, e: length(dict(P[p])[e])
    for a, ea, b, eb in SEAMS:
        x, y = edge(a, ea), edge(b, eb)
        print(f"## {a}.{ea} {100*x:.1f} cm -> {b}.{eb} {100*y:.1f} cm  x{max(x, y)/min(x, y):.2f}")
    print(f"## neck {100*(edge('Front', 'neck')+edge('Back', 'neck')):.1f} cm, collar {100*edge('Collar', 'bottom'):.1f} cm")


def sheet(path):
    """The pattern sheet as SVG: pieces at true scale, seam pairs in the same colour."""
    import colorsys
    colour = {}
    for k, (a, ea, b, eb) in enumerate(SEAMS):
        c = "#%02x%02x%02x" % tuple(int(255 * v) for v in colorsys.hsv_to_rgb(k * 0.618 % 1, 0.85, 0.75))
        colour[a, ea] = colour[b, eb] = c
    S, x, y, row, out = 1400, 30, 60, 0, []
    for name, outline in P.items():
        ring = np.vstack([c for _, c in outline])
        lo, hi = ring.min(0), ring.max(0)
        w, h = (hi - lo) * S
        if x + w > 1900:
            x, y, row = 30, y + row + 60, 0
        put = lambda c: [(x + (p[0] - lo[0]) * S, y + (hi[1] - p[1]) * S) for p in c]
        out.append('<polygon fill="#fbf6ec" points="%s"/>' % " ".join("%.1f,%.1f" % p for p in put(ring)))
        for e, c in outline:
            out.append('<polyline fill="none" stroke="%s" stroke-width="%s" points="%s"/>' % (colour.get((name, e), "#222"), 4 if (name, e) in colour else 2, " ".join("%.1f,%.1f" % p for p in put(c))))
        out.append(f'<text x="{x + w/2:.0f}" y="{y - 10:.0f}" text-anchor="middle" font-family="sans-serif" font-size="20">{name}  {100*(hi-lo)[0]:.1f}×{100*(hi-lo)[1]:.1f} cm</text>')
        x, row = x + w + 50, max(row, h)
    open(path, "w", encoding="utf8").write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1950 {y+row+30:.0f}" width="1950"><rect width="100%" height="100%" fill="white"/>' + "".join(out) + "</svg>")


if __name__ == "__main__" and "bpy" not in sys.modules:
    report()
    sheet(sys.argv[1])
