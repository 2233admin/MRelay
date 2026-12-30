"""Hair of the Q character: a few large pieces, whole at the root and broken up at the end. Units of Q-Face-Contours.blend.

`pieces()` maps a name to the `piece` argument of the `character.hair` operation. Every piece is given by its flow lines,
read off Q.png (1 px = 0.01), and by how its end parts. Shape them with stage=form first, then cut, and subdivide last.
Run this file to write the shipped hairstyle from it.
"""

import json
import math
from pathlib import Path

CENTER = (0.0, 0.22, 5.5)
MID, GROUND = 270, 731  # px of the center line and the soles in the front view

# Hair outline read off the three views: height, half width, depth in front of and behind the center.
SHELL = [
    (7.02, 0.26, -0.04, 0.40), (6.97, 0.50, 0.12, 0.58), (6.86, 0.76, 0.40, 0.84), (6.63, 0.99, 0.72, 1.07), (6.43, 1.13, 0.95, 1.23), (6.2, 1.25, 1.12, 1.35),
    (5.9, 1.35, 1.25, 1.45), (5.5, 1.39, 1.32, 1.50), (5.0, 1.41, 1.26, 1.50), (4.6, 1.43, 1.20, 1.50), (4.2, 1.50, 1.20, 1.56), (3.8, 1.64, 1.2, 1.70),
    (3.4, 1.84, 1.2, 1.86), (3.0, 2.04, 1.2, 1.97), (2.6, 2.18, 1.2, 2.02), (2.2, 2.20, 1.2, 1.97), (1.8, 2.10, 1.2, 1.84),
]  # fmt: skip


def shell(z):
    """Half width, front and back depth at a height, on a smooth curve through the rows."""
    rows = SHELL
    z = min(max(z, rows[-1][0]), rows[0][0])
    i = next(i for i in range(len(rows) - 1) if z >= rows[i + 1][0])
    r = [rows[max(i - 1, 0)], rows[i], rows[i + 1], rows[min(i + 2, len(rows) - 1)]]
    h = r[2][0] - r[1][0]
    t = (z - r[1][0]) / h
    out = []
    for c in (1, 2, 3):
        m = [(r[j + 1][c] - r[j - 1][c]) / (r[j + 1][0] - r[j - 1][0]) * h for j in (1, 2)]
        p, q = r[1][c], r[2][c]
        out.append(
            p * (1 + 2 * t) * (1 - t) ** 2
            + m[0] * t * (1 - t) ** 2
            + q * t * t * (3 - 2 * t)
            + m[1] * t * t * (t - 1)
        )
    return out


def a(turn, z, off=0.0):
    """On the outline at `turn` degrees: 0 front, 90 her left, 180 back, 270 her right."""
    w, front, back = shell(z)
    t = math.radians(turn)
    d = front if math.cos(t) > 0 else back
    return [(w + off) * math.sin(t), CENTER[1] - (d + off) * math.cos(t), z]


SKULL = json.loads((Path(__file__).parent / "skull.json").read_text("utf-8"))


def beyond(x, y, z):
    """How far a point stands off the head (eye sockets and ears closed), along the ray from the head's center."""
    cx, cy, cz = SKULL["center"]
    dx, dy, dz = abs(x - cx), y - cy, z - cz
    r = math.sqrt(dx * dx + dy * dy + dz * dz) or 1e-6
    g, step = SKULL["radius"], SKULL["step"]
    p, q = math.degrees(math.acos(min(max(dz / r, -1), 1))) / step, math.degrees(math.atan2(dx, -dy)) / step
    i, j = min(int(p), len(g) - 2), min(int(q), len(g[0]) - 2)
    u, v = p - i, q - j
    return r - (
        (g[i][j] * (1 - v) + g[i][j + 1] * v) * (1 - u) + (g[i + 1][j] * (1 - v) + g[i + 1][j + 1] * v) * u
    )


def reach(place, gap):
    """The far point of a ray, `place(0)` outside to `place(1)` inside, that stands `gap` off the head."""
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if beyond(*place(mid)) > gap else (lo, mid)
    return place(hi)


def near(p, most):
    """The point itself, or drawn in along its ray until it stands `most` off the head."""
    c, off = SKULL["center"], beyond(*p)
    if off <= most:
        return list(p)
    far = math.dist(p, c)
    return [b + (a - b) * (far - off + most) / far for a, b in zip(p, c)]


def gap(x):
    """Hair stands off the forehead in the middle and lies close at the temples."""
    return 0.05 + 0.09 * max(0.0, 1 - (abs(x) / 0.85) ** 2)


def f(px, py, off=0.0):
    """A point of the front view (sheet pixels) laid over the face, `off` farther out than `gap`."""
    x, z = (px + 0.5 - MID) * 0.01, (GROUND - py) * 0.01
    return reach(lambda t: (x, -2.5 + t * (2.5 + SKULL["center"][1]), z), gap(x) + off)


def skin(turn, z, off=0.0):
    """A point of the scalp: 0 front, 90 her left, 180 back."""
    t, (cx, cy, _) = math.radians(turn), SKULL["center"]
    return reach(lambda k: (cx + 2.5 * (1 - k) * math.sin(t), cy - 2.5 * (1 - k) * math.cos(t), z), off)


LINES = {
    k: v["points"]
    for k, v in json.loads((Path(__file__).parent / "lines.json").read_text("utf-8"))["lines"].items()
}


LOCKS = {k["id"]: k for k in json.loads((Path(__file__).parent / "locks.json").read_text("utf-8"))["locks"]}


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


def around(p, q, t):
    """Between two points on a round path about the head's axis, not straight through the head."""
    (r0, t0), (r1, t1) = ((math.hypot(x, y - CENTER[1]), math.atan2(x, CENTER[1] - y)) for x, y, _ in (p, q))
    r, w = r0 + (r1 - r0) * t, t0 + (t1 - t0) * t
    return [r * math.sin(w), CENTER[1] - r * math.cos(w), p[2] + (q[2] - p[2]) * t]


def mix(p, q, t):
    return [[a + (b - a) * t for a, b in zip(u, v)] for u, v in zip(p, q, strict=True)]


def along(points, count=7, lo=0.0, hi=1.0):
    """Even points on a smooth curve between two shares of its length; a share above 1 runs on past the tip."""
    p = [points[0], *points, points[-1]]
    dense = []
    for i in range(1, len(p) - 2):
        for k in range(12):
            t = k / 12
            dense.append(
                [
                    0.5
                    * (
                        2 * b
                        + (c - a) * t
                        + (2 * a - 5 * b + 4 * c - d) * t * t
                        + (3 * b - a - 3 * c + d) * t**3
                    )
                    for a, b, c, d in zip(*p[i - 1 : i + 3])
                ]
            )
    dense.append(list(points[-1]))
    s = [0.0]
    for q, r in zip(dense, dense[1:]):
        s.append(s[-1] + math.dist(q, r))
    out = []
    for i in range(count):
        want = s[-1] * (lo + (hi - lo) * i / (count - 1))
        j = min(max(1, next((k for k, v in enumerate(s) if v >= want), len(s) - 1)), len(s) - 1)
        t = (want - s[j - 1]) / max(s[j] - s[j - 1], 1e-9)
        out.append([u + (v - u) * t for u, v in zip(dense[j - 1], dense[j])])
    return out


def lay(points, off=0.0, sink=0.10):
    """A flow line drawn in the front view, laid over the forehead; the root starts `sink` lower, under the arches."""
    p = along(points, 9)
    return [list(f(x, y, off - sink * max(0, 1 - i / 2))) for i, (x, y) in enumerate(p)]


BACK, RIGHT = 1262, 1782  # px of the center line in the back view and of y = 0 in her right side view


def bk(px, py, off=0.0):
    """A point of the back view laid on the outline; one that lies wider than the outline pushes it out."""
    x, z = (BACK - px) * 0.01, (GROUND - py) * 0.01
    w, _, d = shell(z)
    w = max(w + off, abs(x) / 0.97)
    return [x, CENTER[1] + (d + off) * math.sqrt(1 - (x / w) ** 2), z]


def sd(px, py, side, off=0.0):
    """A point of her right side view laid on the outline of one side: 1 her left, -1 her right."""
    y, z = (RIGHT - px) * 0.01, (GROUND - py) * 0.01
    w, front, back = shell(z)
    d = (back if y > CENTER[1] else front) + off
    return [side * (w + off) * math.sqrt(max(0.0, 1 - min(1, abs(y - CENTER[1]) / d) ** 2)), y, z]


def fringe():
    """刘海: three pieces and a tuft. The wings sweep back to the outer corners of the eyes; the middle one lies on top and forks."""
    tip = lambda width, length, flick=0, lift=0: {
        "width": width,
        "length": length,
        "flick": flick,
        "lift": lift,
    }  # noqa: E731
    wing_r = [
        [(250, 71), (228, 80), (206, 101), (187, 132), (178, 165), (184, 196), (197, 207)],
        [(256, 71), (236, 88), (217, 118), (206, 152), (202, 182), (200, 207)],
        [(262, 73), (249, 93), (237, 127), (228, 158), (217, 184), (203, 207)],
    ]  # fmt: skip
    middle = [
        [(256, 72), (242, 94), (231, 126), (228, 158), (233, 190), (248, 217)],
        [(262, 71), (256, 96), (250, 128), (249, 160), (253, 194), (262, 225)],
        [(269, 71), (274, 96), (277, 128), (278, 160), (279, 194), (280, 226)],
        [(275, 72), (288, 95), (298, 126), (302, 156), (301, 188), (291, 218)],
    ]  # fmt: skip
    wing_l = [
        [(270, 73), (283, 94), (295, 120), (303, 143), (322, 176), (349, 203)],
        [(277, 71), (300, 90), (320, 120), (332, 152), (342, 180), (352, 203)],
        [(284, 71), (306, 80), (328, 101), (347, 132), (357, 165), (360, 190), (355, 203)],
    ]  # fmt: skip
    # In the side view this tuft springs up from the parting before it lies down.
    spring = lambda p: [
        list(f(x, y, o))
        for (x, y), o in zip(along(p, 9), (-0.10, 0.05, 0.09, 0.09, 0.07, 0.05, 0.04, 0.03, 0.03))
    ]  # noqa: E731
    tuft = [
        [(254, 76), (244, 104), (243, 138), (253, 170), (274, 195)],
        [(261, 76), (252, 104), (251, 138), (262, 170), (284, 200)],
    ]
    return {"panels": [
        {"guides": [lay(p) for p in wing_r], "tips": [tip(1, 1, -.35)], "splits": [], "taper": 2.4},
        {"guides": [lay(p) for p in wing_l], "tips": [tip(1, 1, .35)], "splits": [], "taper": 2.4},
        {"guides": [lay(p, .04) for p in middle], "splits": [.82, .74, .84], "lift": .03, "curl": .06, "ridge": .07, "fade": .25, "depth": .025, "taper": 1.9,
         "tips": [tip(.8, .93, -.2), tip(1.2, 1.0, .35, .5), tip(1.3, 1.0, .1, .3), tip(.75, .91, -.15)]},
        {"guides": [spring(p) for p in tuft], "tips": [tip(.8, .9, -.3), tip(1.0, 1.0, .2, .6)], "splits": [.62], "thickness": .035, "ridge": .2},
    ], "rows": 26, "ridge": .10, "crest": .5, "thickness": .045}  # fmt: skip


# Back edge of the side fringe on her right: x and z off the front view (sheet.R), y off the side view (side.lock.back).
TEMPLE = [(.012, -.30, 6.84), (-.24, -.20, 6.92), (-.55, -.05, 6.78), (-.91, .10, 6.39), (-1.10, .22, 6.05), (-1.22, .30, 5.70), (-1.27, .33, 5.35), (-1.26, .30, 5.06), (-1.19, .22, 4.84), (-1.08, .05, 4.65), (-.98, -.10, 4.54), (-.86, -.25, 4.50)]  # fmt: skip


# How far that edge may stand off the head: over the parting's arch at the top, then down onto the temple.
CLOSE = (0.16, 0.22, 0.14, 0.08, 0.09, 0.10, 0.10, 0.10, 0.09, 0.08, 0.07, 0.06)


def middle():
    """侧刘海: one small group on each side. Its front edge stops at the corner of the eye, its back edge before the ear; three points curl forward."""
    panels = []
    for s, arch in ((-1, "arch.R"), (1, "arch.L")):
        edge = [
            (x + (8 if s > 0 else -8) * min(1, max(0, (y - 90) / 60)), y)
            for x, y in cut(arch, 9, 0.03, 0.80 if s < 0 else 0.97)
        ]
        ends = [(176, 214), (181, 234), (194, 254)] if s < 0 else [(362, 214), (357, 234), (344, 254)]
        inner = [
            [-0.012 * s, -0.46, 6.62],
            *[list(f(x, y, 0.065)) for x, y in edge[1:]],
            *[list(f(x, y, 0.04)) for x, y in ends],
        ]
        outer = [near((-s * x, y, z), most) for (x, y, z), most in zip(TEMPLE, CLOSE)]
        p, q = along(inner, 11), along(outer, 11)
        half = [around(u, v, 0.5) for u, v in zip(p, q)]
        half[-3:] = [
            near(p, 0.09) for p in ([s * 1.10, -0.12, 4.99], [s * 0.99, -0.27, 4.74], [s * 0.78, -0.42, 4.57])
        ]
        guides = [p, half, q]
        tips = [
            {"width": 0.75, "length": 0.96, "flick": -0.5 * s},
            {"width": 1.35, "length": 1.0, "flick": -0.45 * s, "lift": 0.5},
            {"width": 0.5, "length": 0.97, "flick": -0.6 * s},
        ]
        splits = [0.80, 0.85]
        panels.append(
            {
                "guides": guides[::s],
                "tips": tips[::s],
                "splits": splits[::s],
                "taper": 1.9,
                "thickness": 0.06,
                "fade": 0.2,
                "depth": 0.03,
            }
        )
    return {"panels": panels, "rows": 28, "ridge": 0.08, "crest": 0.4}


def scalp():
    """贴头皮的一层: a plain cap up to the hairline, so no skin shows in any gap, and hair combed back over each ear."""
    hem = [
        (0, 6.40),
        (25, 6.32),
        (48, 6.05),
        (66, 5.62),
        (80, 5.40),
        (95, 5.36),
        (110, 5.30),
        (120, 5.0),
        (132, 4.72),
        (156, 4.62),
        (180, 4.60),
    ]
    panels = []
    for s in (-1, 1):
        cap = [
            [
                skin(s * t, 6.78, 0.015),
                *[skin(s * t, 6.74 + (z - 6.74) * k, 0.02) for k in (0.25, 0.5, 0.75, 1)],
            ]
            for t, z in hem
        ]
        panels.append({"guides": cap[::s], "whole": True, "thickness": 0.03})
        rows = [
            [(74, 5.50), (84, 5.44), (94, 5.40), (104, 5.34), (113, 5.18), (120, 4.94), (126, 4.66)],
            [(74, 5.78), (85, 5.71), (96, 5.62), (108, 5.48), (119, 5.24), (127, 4.96), (133, 4.66)],
            [(74, 6.08), (87, 5.99), (100, 5.86), (113, 5.64), (125, 5.34), (134, 5.0), (140, 4.66)],
        ]  # fmt: skip
        comb = [
            [skin(s * t, z, (0.02, 0.07, 0.10, 0.11, 0.10, 0.08, 0.05)[i]) for i, (t, z) in enumerate(row)]
            for row in rows
        ]
        panels.append(
            {
                "guides": comb[::-s],
                "tips": [{"width": w} for w in (1, 0.8, 1.1, 0.8)],
                "splits": [0.8, 0.8, 0.8],
                "seams": {"1": [0.05, 1], "2": [0.05, 1], "3": [0.05, 1]},
                "ridge": 0.14,
                "thickness": 0.04,
            }
        )
    return {"panels": panels, "rows": 16, "crest": 0.5}


def side():
    """鬓发: one slim piece on each side, rooted under the face frame, falling in front of the ear and the shoulder."""
    panels = []
    for s in (-1, 1):
        flow = [
            [(.98, .06, 5.4), (1.03, .06, 5.0), (1.05, .04, 4.7), (1.02, -.06, 4.35), (.97, -.18, 3.9), (.97, -.24, 3.5), (.92, -.20, 3.1), (.80, -.12, 2.84)],
            [(1.03, .22, 5.4), (1.10, .24, 5.0), (1.13, .22, 4.7), (1.13, .12, 4.35), (1.12, -.02, 3.9), (1.15, -.10, 3.5), (1.10, -.08, 3.05), (.98, -.02, 2.72)],
        ]  # fmt: skip
        panels.append(
            {
                "guides": [[[s * x, y, z] for x, y, z in p] for p in flow][::s],
                "groups": [2, 1],
                "deep": 0.45,
                "shallow": 0.7,
                "uneven": 0.8,
                "flick": 0.3,
                "seed": 2,
                "thickness": 0.05,
                "ridge": 0.2,
            }
        )
    return {"panels": panels, "rows": 28, "crest": 0.5}


def ends(branches, deep=0.52, shallow=0.62):
    """Every end of the back follows the line traced for it in the back view (locks.json), left to right."""
    tips, splits = [], []
    for n, branch in enumerate(branches):
        for k, id in enumerate(branch):
            line = along(LOCKS[id]["line"], 10)
            out = [0.10 if k % 2 else 0.03] * 7 + [0.02, -0.06, -0.16]  # the point turns in to the back
            tips.append({"width": LOCKS[id]["width"], "wide": LOCKS[id]["width"] * .0175, "lift": .4 * (k % 2),
                         "path": [bk(x, y, o) for (x, y), o in zip(line, out)]})  # fmt: skip
            splits.append(shallow if k + 1 < len(branch) else deep)
    return {"tips": tips, "splits": splits[:-1]}


def back():
    """后发: two pieces from the parting to the hem; at the waist her right one crosses over the left one."""

    def flow(root, up, down, off=0.0, end=-0.30, tuck=0.04):
        """Root, then up to the waist, then the ends; `off` from the outline is reached at the waist, `end` at the tip."""
        n, m = len(up), len(down) - 1
        out = [root]
        for i, q in enumerate(up):
            o = off * (i + 1) / n
            out.append(bk(*q, o) if len(q) == 2 else sd(*q, o - tuck * max(0, 1 - i / n)))
        for i, q in enumerate(down):
            o = off + (end - off) * max(0, (i - m + 2) / 2)
            out.append(bk(*q, o) if len(q) == 2 else [(BACK - q[0]) * 0.01, q[2], (GROUND - q[1]) * 0.01])
        return out

    ear = [(1792, 62), (1782, 98), (1762, 140), (1743, 176), (1730, 212), (1724, 256)]
    s1 = [(1778, 34), (1760, 60), (1738, 92), (1718, 140), (1703, 200), (1694, 270)]
    near = lambda s, p: [(x, y, s) for x, y in p]  # noqa: E731
    left = [
        flow([-.012, -.16, 6.80], near(1, ear), [(1126, 330, 0.7), (1106, 385, 0.8), (1094, 433, 0.9), (1100, 471, 0.96), (1118, 492, 0.80)], tuck=.24),
        flow([-.012, .05, 6.88], near(1, s1), [(1117, 335, 1.06), (1071, 405, 1.24), (1040, 469, 1.38), (1055, 519, 1.42), (1082, 540, 1.18)]),
        flow([-.012, .30, 6.92], [(1240, 30), (1218, 47), (1200, 74), (1168, 125), (1158, 187), (1156, 250)], [(1151, 325), (1118, 392), (1106, 453), (1122, 501), (1152, 518)]),
        flow([-.012, .44, 6.93], [(1251, 34), (1242, 62), (1227, 97), (1213, 145), (1207, 200), (1205, 270)], [(1198, 325), (1186, 390), (1188, 441), (1210, 477), (1242, 488)]),
        flow([-.012, .49, 6.98], [(1262, 64), (1252, 95), (1247, 145), (1244, 200), (1242, 260)], [(1240, 315), (1250, 371), (1274, 415), (1306, 438)], -.02),
        flow([-.012, .50, 6.98], [(1275, 62), (1282, 90), (1284, 130), (1284, 180), (1282, 240)], [(1286, 300), (1308, 353), (1334, 395), (1360, 414)], -.06),
    ]  # fmt: skip
    right = [
        flow([.012, .50, 6.98], [(1267, 62), (1274, 90), (1276, 130), (1275, 180), (1272, 240)], [(1266, 300), (1252, 353), (1236, 399), (1214, 428)], .03, .07),
        flow([.012, .49, 6.98], [(1282, 64), (1294, 95), (1304, 145), (1308, 200), (1308, 260)], [(1306, 315), (1296, 378), (1278, 427), (1250, 452)], .02, .04),
        flow([.012, .44, 6.93], [(1273, 34), (1290, 62), (1318, 92), (1335, 140), (1341, 200), (1343, 270)], [(1348, 325), (1356, 390), (1350, 443), (1330, 481), (1302, 494)]),
        flow([.012, .30, 6.92], [(1284, 30), (1308, 47), (1341, 78), (1368, 135), (1377, 207), (1378, 265)], [(1384, 325), (1414, 392), (1420, 453), (1404, 499), (1374, 514)]),
        flow([.012, .05, 6.88], near(-1, s1), [(1407, 335, 1.06), (1450, 405, 1.24), (1480, 471, 1.38), (1470, 521, 1.42), (1441, 542, 1.18)]),
        flow([.012, -.16, 6.80], near(-1, ear), [(1398, 330, 0.7), (1418, 385, 0.8), (1430, 433, 0.9), (1424, 471, 0.96), (1406, 492, 0.80)], tuck=.24),
    ]  # fmt: skip
    how = {"thickness": 0.08, "lift": 0.10, "taper": 2.4, "depth": 0.05}
    return {"panels": [
        {"guides": left, **ends([("B1b", "B1a"), ("B2b", "B2a"), ("B3c", "B3b", "B3a")]), "seams": {"2": [.05, 1], "4": [.05, 1]}, **how},
        {"guides": right, **ends([("B4a", "B4b"), ("B5a", "B5b"), ("B6a", "B6b")]), "seams": {"2": [.05, -1], "4": [.05, -1]}, **how},
    ], "rows": 40, "ridge": .13, "crest": .5}  # fmt: skip


def under():
    """里层: a wide piece inside the long hair that fills the gaps between the ends, and one that closes the nape."""
    hem = lambda t: 2.0 + 0.85 * max(0, 1 - abs(t - 180) / 58) ** 1.2  # noqa: E731
    guides = []
    for t in (103, 126, 152, 180, 208, 234, 257):
        z, turn = hem(t), (180 - t) * 0.10
        top = 5.2 if abs(t - 180) < 60 else 4.72  # the ear stays free
        guides.append(
            [
                a(t, top, -0.22),
                a(t, 4.45, -0.20),
                a(t, 3.7, -0.17),
                *[
                    a(t + turn * k, 3.7 + (z - 3.7) * h, o)
                    for k, h, o in ((0, 0.45, -0.12), (0.3, 0.8, -0.10), (1, 1, -0.30))
                ],
            ]
        )
    nape = [
        [a(t, 5.2 if abs(t - 180) < 60 else 4.68, -0.24), a(t, 4.5, -0.36), a(t, 3.8, -0.44), a(t, 3.0, -0.5)]
        for t in (100, 138, 180, 222, 260)
    ]
    return {"panels": [
        {"guides": guides[::1], "groups": [2, 2, 1, 2, 2], "deep": .6, "shallow": .8, "uneven": .9, "seed": 2, "flick": -.35, "thickness": .06},
        {"guides": nape, "groups": [2, 2, 2], "deep": .85, "shallow": .9, "thickness": .05},
    ], "rows": 26, "ridge": .13, "crest": .5}  # fmt: skip


def loose():
    """飘丝: a few thin strands, last. Beside the outline their depth cannot be read off the back view, so it is given: y at the root, y at the tip."""
    out = []
    for name, y0, y1 in (("W1", 0.95, 1.10), ("W2", 1.10, 1.20), ("W3", 1.15, 1.45), ("W4", 1.15, 1.45)):
        k = LOCKS[name]
        p = along(k["line"], 9)
        path = [
            [
                (BACK - x) * 0.01 * (1 - 0.10 * max(0, 1 - i / 1.2)),
                y0 + (y1 - y0) * i / 8,
                (GROUND - y) * 0.01,
            ]
            for i, (x, y) in enumerate(p)
        ]
        out.append(
            {
                "id": name,
                "path": path,
                "width": k["width"] * 0.0065,
                "ridge": 0.22,
                "thickness": 0.03,
                "root": 0.15,
                "rows": 14,
            }
        )
    return {"locks": out}


def pieces():
    return {
        "Hair.Front": fringe(),
        "Hair.Middle": middle(),
        "Hair.Scalp": scalp(),
        "Hair.Side": side(),
        "Hair.Back": back(),
        "Hair.Under": under(),
        "Hair.Loose": loose(),
    }


if __name__ == "__main__":
    out = Path(__file__).parents[2] / "src/mrelay/character/assets/hair/long_parted.json"
    old = json.loads(out.read_text("utf-8"))
    tidy = lambda x: (
        round(x, 4)
        if isinstance(x, float)
        else [tidy(i) for i in x]
        if isinstance(x, (list, tuple))
        else {k: tidy(v) for k, v in x.items()}
        if isinstance(x, dict)
        else x
    )  # noqa: E731
    style = {**old, "colors": {"Hair.Under": 0.6}, "pieces": tidy(pieces())}
    out.write_text(json.dumps(style, ensure_ascii=False) + "\n", "utf-8")
