"""Hair of the Q character as large one-piece parts, each given by its edge lines. Units of Q-Face-Contours.blend.

`pieces()` maps a name to the `piece` argument of the `character.hair` operation. Points are read off Q.png: 1 px = 0.01.
"""

import json
import math
from pathlib import Path

CENTER = (0.0, 0.22, 5.5)
MID, GROUND = 270, 731  # px of the center line and the soles in the front view

# Hair outline taken from the traced sheet: height, half width, depth in front of and behind the center.
SHELL = [
    (7.0, 0.02, 0.02, 0.02), (6.9, 0.62, 0.36, 0.62), (6.7, 0.90, 0.64, 0.97), (6.4, 1.13, 0.98, 1.24), (6.0, 1.28, 1.27, 1.43),
    (5.5, 1.34, 1.38, 1.48), (5.2, 1.36, 1.26, 1.48), (5.0, 1.38, 1.18, 1.48), (4.5, 1.40, 1.15, 1.5), (4.0, 1.48, 1.2, 1.56), (3.5, 1.64, 1.2, 1.7),
    (3.0, 1.87, 1.2, 1.86), (2.5, 2.08, 1.2, 1.93), (2.0, 2.14, 1.2, 1.75),
]  # fmt: skip


def shell(z):
    rows = SHELL
    z = min(max(z, rows[-1][0]), rows[0][0])
    for (z1, *a), (z0, *b) in zip(rows, rows[1:]):
        if z >= z0:
            t = (z - z0) / (z1 - z0)
            return [q + (p - q) * t for p, q in zip(a, b)]


def a(turn, z, off=0.0):
    """On the outline at `turn` degrees: 0 front, 90 her left, 180 back, 270 her right."""
    w, front, back = shell(z)
    t = math.radians(turn)
    d = front if math.cos(t) > 0 else back
    return [(w + off) * math.sin(t), CENTER[1] - (d + off) * math.cos(t), z]


def f(px, py, off=0.0):
    """A point of the front view (sheet pixels) laid on the outline. The sides hug the head closer than an ellipse."""
    x, z = (px + 0.5 - MID) * 0.01, (GROUND - py) * 0.01
    w, d, _ = shell(z)
    r = min(abs(x) / w, 0.985)
    ease = lambda lo, hi: (lambda t: t * t * (3 - 2 * t))(min(max((r - lo) / (hi - lo), 0), 1))  # noqa: E731
    return [x, CENTER[1] - (d + off) * (math.sqrt(1 - r * r) - 0.2 * ease(0.15, 0.6) * (1 - ease(0.75, 1))), z]


LINES = {k: v["points"] for k, v in json.loads((Path(__file__).parent / "lines.json").read_text("utf-8"))["lines"].items()}


def cut(name, count, lo=0.0, hi=1.0):
    """`count` even points of a traced line between two shares of its length."""
    p = LINES[name]
    s = [0.0]
    for q, r in zip(p, p[1:]):
        s.append(s[-1] + math.dist(q, r))
    out = []
    for i in range(count):
        want = s[-1] * (lo + (hi - lo) * i / max(count - 1, 1))
        j = max(1, next((k for k, v in enumerate(s) if v >= want - 1e-9), len(s) - 1))
        t = (want - s[j - 1]) / max(s[j] - s[j - 1], 1e-9)
        out.append([a + (b - a) * t for a, b in zip(p[j - 1], p[j])])
    return out


def on(points, off=0.0, fade=None):
    """Traced points laid on the hair; `fade` is the offset at the last one."""
    n = max(len(points) - 1, 1)
    return [f(x, y, off if fade is None else off + (fade - off) * i / n) for i, (x, y) in enumerate(points)]


HEAD = json.loads((Path(__file__).parent / "head.json").read_text("utf-8"))["front"]


def clear(p, gap=0.07):
    """Move a point forward until it is `gap` in front of the face."""
    x, y, z = p
    u, v = abs(x) / 0.05, (z - 4.3) / 0.05
    i, j = int(v), int(u)
    if not (0 <= i < len(HEAD) - 1 and j < len(HEAD[0]) - 1):
        return p
    near = [HEAD[i + a][j + b] for a in (0, 1) for b in (0, 1)]
    if None in near or max(near) > 0.6:
        return p
    u, v = u - j, v - i
    face = (near[0] * (1 - u) + near[1] * u) * (1 - v) + (near[2] * (1 - u) + near[3] * u) * v
    return [x, min(y, face - gap), z]


# Where the frame sheet lies in depth, read off the side view: sheet row, y of its front edge, y of its back edge.
DEPTH = [(60, -.56, -.40), (75, -.60, -.24), (90, -.62, -.04), (110, -.62, .10), (140, -.58, .22), (180, -.52, .30), (210, -.52, .30), (235, -.58, .20), (255, -.64, .04), (275, -.60, -.14)]  # fmt: skip


def wrap(points, t, off=0.0):
    """Front view points with the depth of the side view; t: 0 front edge of the frame sheet, 1 its back edge."""
    out = []
    for x, y in points:
        rows = [(DEPTH[0], DEPTH[0])] + list(zip(DEPTH, DEPTH[1:]))
        a, b = next(((p, q) for p, q in rows if y <= q[0]), rows[-1])
        k = min(max((y - a[0]) / max(b[0] - a[0], 1e-6), 0), 1)
        front, back = a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k
        side = 1 if x > MID else -1
        deep = front + (back - front) * t**1.6
        out.append(clear([(x + 0.5 - MID) * 0.01 + side * off, deep - off * (1 - t), (GROUND - y) * 0.01]))
    return out


def mix(p, q, t):
    return [[a + (b - a) * t for a, b in zip(u, v)] for u, v in zip(p, q, strict=True)]


def clump(tip, left=(), right=(), **shape):
    return {"left": list(left), "right": list(right), "tip": tip, **shape}


def fringe():
    """前片: two wings and two center clumps, one mesh, roots hidden under the arches; one strand crosses on top."""
    o = -0.05
    tuck = -0.13
    under = lambda name, dx: [[x + dx * min(i / 2, 1), y + 1] for i, (x, y) in enumerate(cut(name, 6, 0.06, 0.62))]  # noqa: E731
    lines = [
        on(under("arch.R", -5), tuck),
        on([(261, 68), *cut("fringe.a", 5)], -.07, o),
        on([(266, 68), (264, 90), (262, 120), (265, 155), (270, 188)], .0, .02),
        on([(270, 68), *cut("fringe.d", 5), (301, 139)], -.07, o),
        on(under("arch.L", 5), tuck),
    ]  # fmt: skip
    clumps = [
        clump(f(203, 204.5, -.12), on([(183, 180), (189, 196)], tuck), on(cut("fringe.a.left", 4, .2, .85), o, -.1)),
        clump(f(265, 226, -.03), on(cut("fringe.a.right", 5, .15, .9), o, -.03), on([(271, 203), (270, 215)], o)),
        clump(f(286, 225, -.0), on(cut("fringe.c", 3, .15, .85), o + .03, .0), on(cut("fringe.d.left", 5, .15, .92), o, -.01)),
        clump(f(348, 201, -.12), on(cut("fringe.d.right", 4, .2, .88), o, -.1), on([(350, 178), (351, 190)], tuck)),
    ]  # fmt: skip
    b = cut("fringe.b", 7)
    strand = {
        "lines": [on([(258, 72), *b[:5]], -.12, .10), on([(261, 71), *[(x + 7 - i * .5, y - 2) for i, (x, y) in enumerate(b[:5])]], -.12, .10)],
        "clumps": [clump(f(279, 195, .06), on(b[5:6], .09), on([(b[5][0] + 4, b[5][1] - 3)], .09))],
    }  # fmt: skip
    return {"sheets": [{"lines": lines, "clumps": clumps}, strand], "ridge": .09, "carve": .08, "sink": .04, "weld": False}


def middle():
    """中片: the two broad sheets that frame the face, welded at the parting; their ends curl in to the cheeks."""
    root = lambda y, z: [0.0, y, z]  # noqa: E731
    roots = [root(-.50, 6.59), root(-.46, 6.64), root(-.41, 6.69), root(-.36, 6.74)]
    o = .02
    ra, rb = cut("arch.R", 9, .05, .72), cut("sheet.R", 9, .04, .76)
    right = {
        "lines": [[r, *wrap(mix(ra, rb, t), t, o)] for r, t in zip(roots, (0, .36, .7, 1))],
        "clumps": [
            clump(wrap([(206, 249)], 0.18)[0], wrap(cut("arch.R", 4, .78, .96), 0), wrap([(180, 222), (191, 241)], 0.36)),
            clump(wrap([(213, 260)], 0.53)[0], wrap([(174, 222), (185, 245), (198, 257)], 0.36), wrap([(163, 226), (176, 252), (193, 262)], 0.7)),
            clump(wrap([(203, 277)], 0.85)[0], wrap([(158, 226), (170, 252), (188, 268)], 0.7), wrap([(146, 226), *cut("lock.R.low", 4, 0, .8)], 1)),
        ],
    }  # fmt: skip
    la = cut("arch.L", 9, .05, .92)
    back = [*cut("sheet.L", 5, .04, 1), (360, 116), (368, 138), (374, 162), (377, 186)]
    left = {
        "lines": [[r, *wrap(mix(la, back, t), t, o)] for r, t in zip((roots[0], roots[1], roots[2], roots[3]), (0, .36, .7, 1))],
        "clumps": [
            clump(wrap([(328, 251)], 0.18)[0], wrap([(349, 210), *cut("lock.L.tip1", 3, .1, .8)], 0), wrap([(354, 212), (350, 232), (340, 247)], 0.36)),
            clump(wrap([(330, 259)], 0.53)[0], wrap([(358, 212), (352, 236), (342, 251)], 0.36), wrap([(364, 214), (357, 240), (345, 257)], 0.7)),
            clump(wrap([(331, 268)], 0.85)[0], wrap([(367, 214), (360, 242), (347, 260)], 0.7), wrap(cut("lock.L.back", 4, .3, .9), 1)),
        ],
    }  # fmt: skip
    return {"sheets": [right, left], "rows": 22, "ridge": .05, "carve": 0, "sink": .02}


def side():
    """侧片: the layer behind the face frame, from the parting down to the long locks; her left ear stays free."""
    sheets = []
    for s in (-1, 1):
        ear = s > 0
        t = lambda d: s * d  # noqa: E731
        root = lambda y, z: [0.0, y, z]  # noqa: E731
        part = [root(-.36, 6.74), root(-.10, 6.88), root(.20, 6.96), root(.42, 6.97)]
        edge = [(x if s < 0 else 2 * MID - x, y) for x, y in mix(cut("arch.R", 7, .05, .72), cut("sheet.R", 7, .04, .76), .72)]
        top = [(x if s < 0 else 2 * MID - x, y) for x, y in cut("outline.R", 8, .08, .78)]
        high = lambda y, d=0: [[(x + .5 - MID) * .01, y, (GROUND - py) * .01 - d] for x, py in top]  # noqa: E731
        lines = [
            [part[0], *wrap(edge, .72, -.06)],
            [part[1], *[[p[0] * .97, p[1], p[2]] for p in high(.06, .10)[:6]], a(t(96), 6.0, -.08), a(t(99 if ear else 96), 5.7, -.10), a(t(101 if ear else 95), 5.5 if ear else 5.0, -.10)],
            [part[2], *high(.25, .015), a(t(104 if ear else 98), 5.6, -.01), a(t(119 if ear else 106), 5.0, -.01), a(t(118 if ear else 104), 4.1, .0), a(t(108 if ear else 99), 3.3, .04)],
            [part[3], *[[p[0] * .86, p[1] + .33 * k / 7, p[2]] for k, p in enumerate(high(.52, .02))][:6], a(t(128), 6.1, -.01), a(t(137 if ear else 130), 5.0, -.01), a(t(133 if ear else 127), 4.1, .0), a(t(126 if ear else 121), 3.3, .04)],
        ]  # fmt: skip
        sweep = [a(t(106), 5.36, -.02), a(t(114), 5.12, .0), a(t(117), 4.6, .02), a(t(110), 3.9, .04), a(t(98), 3.1, .05), a(t(91), 2.4, .05)] if ear else [
            a(t(84), 4.5, .0), a(t(85), 3.8, .03), a(t(85), 3.1, .05), a(t(83), 2.4, .05)]  # fmt: skip
        clumps = [
            clump(a(t(50), 2.35, -.1), [a(t(80), 4.7, -.10), a(t(72), 3.7, .0), a(t(61), 2.9, .0)], [a(t(94), 5.0, -.08), a(t(83), 4.2, .0), a(t(76), 3.4, .05), a(t(65), 2.7, .0)]),
            clump(a(t(76), 1.82, -.35), sweep + [a(t(84), 1.95, -.05)], [a(t(101 if ear else 95), 2.5, .10), a(t(93 if ear else 90), 1.98, .06), a(t(84), 1.78, -.12)]),
            clump(a(t(98), 1.80, -.32), [a(t(103 if ear else 100), 2.6, .10), a(t(104), 2.05, .02)], [a(t(119), 2.5, .10), a(t(114), 1.98, .06), a(t(106), 1.78, -.1)]),
        ]  # fmt: skip
        sheets.append({"lines": lines, "clumps": clumps})
    return {"sheets": sheets, "rows": 24, "ridge": .07, "carve": .1, "sink": .05}


def fan(turns, z, off, drift, notches, tips, root, carve=None):
    lines = []
    for turn, notch in zip(turns, notches, strict=True):
        pull = lambda k: 180 + (turn - 180) * (1 - drift * k)  # noqa: B023, E731
        path = [root(turn)] + [a(turn, h, off) for h in z if h > notch + .3]
        lines.append(path + [a(pull(1), notch, off + .03)])
    clumps = []
    for i, (turn, end, out) in enumerate(tips):
        l, r = lines[i][-1], lines[i + 1][-1]
        side = []
        for p in (l, r):
            at = math.degrees(math.atan2(p[0], CENTER[1] - p[1])) % 360
            side.append([a(at + (turn - at) * k, p[2] + (end - p[2]) * h, off + .03 + (out + .06 - off) * g) for k, h, g in ((.1, .3, .4), (.3, .58, .8), (.66, .85, 1))])
        clumps.append(clump(a(turn, end, out), *side, **({"carve": carve[i]} if carve else {})))
    return lines, clumps


def back():
    """后片: the crown to the crossing ends, one mesh."""
    turns = [114, 124, 145, 155, 180, 190, 214, 225, 246]
    root = lambda t: [.24 * math.sin(math.radians(t)), .36 - .2 * math.cos(math.radians(t)), 6.95]  # noqa: E731
    tips = [(118, 2.42, .18), (133, 2.62, .24), (150, 3.0, .16), (186, 3.12, .24), (174, 3.3, .14), (212, 3.0, .18), (229, 2.6, .24), (243, 2.38, .18)]
    lines, clumps = fan(turns, (6.72, 6.2, 5.5, 4.8), .0, .16, [3.9, 4.0, 3.9, 4.5, 4.4, 4.6, 4.0, 4.1, 3.9], tips, root, [0, .4, 0, .3, 0, .4, 0, .3])
    return {"lines": lines, "clumps": clumps, "rows": 22, "ridge": .08, "carve": .14}


def back_top():
    """后片上层: a second short sheet over the middle whose ends cross into the V."""
    root = lambda t: [.26 * math.sin(math.radians(t)), .40 - .2 * math.cos(math.radians(t)), 6.96]  # noqa: E731
    tips = [(193, 2.72, .2), (199, 3.35, .3), (164, 3.2, .34), (166, 2.62, .24)]
    lines, clumps = fan([133, 152, 178, 205, 229], (6.72, 6.2, 5.5, 4.9), .02, .3, [4.2, 4.3, 4.75, 4.2, 4.1], tips, root, [.3, 0, 0, .35])
    return {"lines": lines, "clumps": clumps, "rows": 22, "ridge": .07, "carve": .12, "thickness": .07}


def under():
    """后片下层: the long curled ends below the back piece."""
    turns = [118, 125, 141, 149, 166, 176, 194, 202, 219, 227, 243, 251, 264]
    tips = [(102, 1.72, .1), (116, 1.9, .2), (124, 2.12, .06), (138, 2.42, .16), (150, 2.85, .0), (166, 3.15, .1), (194, 3.12, .0), (208, 2.8, .1), (222, 2.4, .06), (235, 2.1, .18), (246, 1.86, .04), (268, 1.72, .1)]
    lines, clumps = fan(turns, (5.0, 4.3, 3.7), -.1, .0, [3.2, 3.4, 3.1, 3.7, 3.6, 4.0, 4.1, 4.0, 3.6, 3.6, 3.1, 3.3, 3.2], tips, lambda t: a(t, 5.5, -.16), [.3, 0] * 6)
    return {"lines": lines, "clumps": clumps, "rows": 18, "ridge": .2, "carve": .25}


def inner():
    """内片: closes the nape."""
    turns = [122, 142, 161, 180, 208, 236, 264]
    tips = [(128, 2.8, -.4), (150, 3.1, -.4), (166, 3.25, -.4), (194, 3.25, -.4), (222, 3.1, -.4), (252, 2.8, -.4)]
    lines, clumps = fan(turns, (5.0, 4.3, 3.7), -.4, .0, [3.5] * 7, tips, lambda t: a(t, 5.6, -.4))
    return {"lines": lines, "clumps": clumps, "rows": 12, "ridge": .06, "carve": 0}


def loose():
    """飘丝: a few rings at the sides, two sheets of slim clumps rooted under the middle piece."""
    sheets = []
    for s in (-1, 1):
        t = lambda d, s=s: s * (d + 18 * (s > 0))  # noqa: E731
        base = [a(t(101), 5.0, -.12), a(t(105), 5.05, -.12), a(t(110), 5.0, -.12)]
        lines = [[base[0], a(t(96), 4.4, .06), a(t(90), 3.9, .22)], [base[1], a(t(101), 4.45, .05), a(t(98), 4.15, .1)], [base[2], a(t(108), 4.4, .06), a(t(107), 3.8, .2)]]
        clumps = [
            clump(a(t(76), 2.5, -.2), [a(t(82), 3.4, .32), a(t(80), 2.9, .28)], [a(t(86), 3.45, .36), a(t(85), 2.85, .34), a(t(81), 2.55, .1)]),
            clump(a(t(90), 2.2, .0), [a(t(97), 3.5, .3), a(t(98), 2.8, .36), a(t(95), 2.4, .24)], [a(t(102), 3.4, .34), a(t(103), 2.8, .4), a(t(99), 2.3, .26)]),
        ]
        sheets.append({"lines": lines, "clumps": clumps})
    return {"sheets": sheets, "rows": 18, "ridge": .3, "carve": 0, "thickness": .05, "weld": False}


def pieces():
    return {"Hair.Front": fringe(), "Hair.Middle": middle(), "Hair.Side": side(), "Hair.Back": back(), "Hair.BackTop": back_top(), "Hair.BackUnder": under(), "Hair.Inner": inner(), "Hair.Loose": loose()}
