"""Hair of the Q character as large one-piece parts, each given by its edge lines. Units of Q-Face-Contours.blend.

`pieces()` maps a name to the `piece` argument of the `character.hair` operation. Points are read off Q.png: 1 px = 0.01.
"""

import math

CENTER = (0.0, 0.22, 5.5)
MID, GROUND = 270, 731  # px of the center line and the soles in the front view

# Hair outline taken from the sheet: height, half width, depth in front of and behind the center.
SHELL = [
    (7.03, 0.02, 0.02, 0.02), (6.9, 0.56, 0.62, 0.62), (6.7, 0.84, 0.95, 0.95), (6.4, 1.05, 1.22, 1.2), (6.0, 1.2, 1.4, 1.4),
    (5.5, 1.27, 1.45, 1.48), (5.0, 1.27, 1.42, 1.5), (4.5, 1.3, 1.3, 1.5), (4.0, 1.42, 1.2, 1.56), (3.5, 1.62, 1.2, 1.7),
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
    """A point of the front view laid on the outline; px, py in the 2.2x crop of the sheet."""
    x, z = (px / 2.2 - MID) * 0.01, (GROUND - py / 2.2) * 0.01
    w, d, _ = shell(z)
    r = min(abs(x) / w, 0.97)
    return [x, CENTER[1] - (d + off) * math.sqrt(1 - r * r), z]


def clump(tip, left=(), right=()):
    return {"left": list(left), "right": list(right), "tip": tip}


def fringe():
    """前片: five clumps, one mesh, roots hidden under the arches of the middle piece."""
    o = -0.06
    lines = [
        [f(505, 150, -.2), f(452, 215, -.12), f(412, 300, -.08), f(398, 385, o)],
        [f(540, 145, -.2), f(512, 225, -.09), f(494, 285, o), f(488, 325, o)],
        [f(568, 142, -.2), f(546, 235, -.07), f(540, 320, -.03), f(550, 385, -.02)],
        [f(602, 142, -.2), f(614, 235, -.07), f(626, 320, -.03), f(629, 395, -.02)],
        [f(630, 145, -.2), f(655, 225, -.09), f(672, 285, o), f(678, 325, o)],
        [f(665, 150, -.2), f(716, 215, -.12), f(756, 300, -.08), f(772, 380, o)],
    ]  # fmt: skip
    clumps = [
        clump(f(414, 472, -.08), [f(396, 430, o)], [f(458, 390, o), f(432, 438, o)]),
        clump(f(577, 498, -.03), [f(502, 392, o), f(532, 450, -.04)], [f(566, 440, -.02), f(574, 472, -.02)]),
        clump(f(632, 503, .0), [f(570, 430, .0), f(600, 472, .0)], [f(636, 440, .0), f(638, 474, .0)]),
        clump(f(652, 482, -.03), [f(634, 430, -.02), f(643, 460, -.02)], [f(676, 385, o), f(668, 438, -.04)]),
        clump(f(760, 466, -.08), [f(706, 385, o), f(738, 432, o)], [f(776, 425, o)]),
    ]  # fmt: skip
    return {"lines": lines, "clumps": clumps, "ridge": .2, "carve": .3}


def middle():
    """中片: both halves grow from the parting and are welded there; the left half leaves her ear free."""
    sheets = []
    for s in (-1, 1):
        ear = s > 0
        t = lambda d: s * d  # noqa: E731
        m = lambda px: 585 + s * px  # noqa: E731
        root = lambda y, z: [0.0, y, z]  # noqa: E731
        part = [root(-.84, 6.50), root(-.64, 6.69), root(-.40, 6.83), root(-.12, 6.92), root(.14, 6.95), root(.40, 6.94)]
        lines = [
            [part[0], f(m(24), 128, .04), f(m(62), 132, .05), f(m(112), 176, .05), f(m(160), 270, .05), f(m(180), 380, .05), f(m(180), 455, .04)],
            [part[1], f(m(36), 74, .04), f(m(98), 92, .06), f(m(170), 165, .07), f(m(218), 290, .07), f(m(228), 410, .06), f(m(222), 500, .04)],
            [part[2], a(t(50), 6.72, .05), a(t(62), 6.25, .05), a(t(67), 5.7, .05), a(t(68), 5.2, .04)],
            [part[3], a(t(76), 6.72, .05), a(t(80), 6.2, .05), a(t(81), 5.8, .05), a(t(81), 5.55 if ear else 5.1, .04)],
            [part[4], a(t(104), 6.7, .05), a(t(110), 6.0, .05), a(t(122 if ear else 108), 5.0, .05), a(t(118 if ear else 104), 4.1, .05), a(t(108 if ear else 99), 3.3, .06)],
            [part[5], a(t(128), 6.72, .05), a(t(132), 6.0, .05), a(t(137 if ear else 130), 5.0, .05), a(t(133 if ear else 127), 4.1, .05), a(t(126 if ear else 121), 3.3, .06)],
        ]  # fmt: skip
        sweep = [a(t(97), 5.42, .02), a(t(114), 5.12, .04), a(t(117), 4.6, .05), a(t(110), 3.9, .05), a(t(98), 3.1, .05), a(t(91), 2.4, .05)] if ear else [
            a(t(84), 4.5, .04), a(t(85), 3.8, .04), a(t(85), 3.1, .05), a(t(83), 2.4, .05)]  # fmt: skip
        clumps = [
            clump(f(m(120), 602, .0), [f(m(166), 530, .02)], [f(m(196), 560, .02)]),
            clump(a(t(57), 4.42, -.02), [f(m(212), 560, .02)], [a(t(67), 4.75, .02)]),
            clump(a(t(50), 2.35, -.1), [a(t(67), 4.6, .0), a(t(62), 3.7, .05), a(t(58), 2.9, .0)], [a(t(77), 4.9, .02), a(t(73), 4.2, .05), a(t(70), 3.4, .05), a(t(63), 2.7, .0)]),
            clump(a(t(76), 1.82, -.35), sweep + [a(t(84), 1.95, -.05)], [a(t(101 if ear else 95), 2.5, .10), a(t(93 if ear else 90), 1.98, .06), a(t(84), 1.78, -.12)]),
            clump(a(t(98), 1.80, -.32), [a(t(103 if ear else 100), 2.6, .10), a(t(104), 2.05, .02)], [a(t(119), 2.5, .10), a(t(114), 1.98, .06), a(t(106), 1.78, -.1)]),
        ]  # fmt: skip
        sheets.append({"lines": lines, "clumps": clumps})
    return {"sheets": sheets, "rows": 22, "ridge": .16, "carve": .25}


def fan(turns, z, off, drift, notches, tips, root):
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
        clumps.append(clump(a(turn, end, out), *side))
    return lines, clumps


def back():
    """后片: the crown to the crossing ends, one mesh."""
    turns = [114, 131, 147, 163, 180, 197, 213, 229, 246]
    root = lambda t: [.16 * math.sin(math.radians(t)), .30 - .16 * math.cos(math.radians(t)), 6.9]  # noqa: E731
    tips = [(118, 2.5, .18), (152, 2.3, .24), (138, 2.72, .16), (190, 2.5, .26), (172, 2.72, .14), (226, 2.66, .18), (206, 2.3, .24), (243, 2.45, .18)]
    lines, clumps = fan(turns, (6.72, 6.2, 5.5, 4.8), .0, .16, [3.9, 3.8, 4.1, 4.0, 4.35, 4.05, 4.15, 3.75, 3.9], tips, root)
    return {"lines": lines, "clumps": clumps, "rows": 22, "ridge": .16, "carve": .25}


def under():
    """后片下层: the long curled ends below the back piece."""
    turns = [118, 129, 141, 153, 166, 180, 194, 207, 219, 231, 243, 254, 264]
    tips = [(104, 1.72, .1), (134, 1.95, .2), (126, 2.0, .06), (160, 1.98, .16), (150, 2.12, .0), (186, 2.05, .16), (176, 2.14, .0), (212, 1.94, .18), (204, 2.12, .02), (236, 1.98, .18), (232, 1.86, .04), (266, 1.72, .1)]
    lines, clumps = fan(turns, (5.0, 4.3, 3.7), -.1, .0, [3.2, 3.1, 3.3, 3.1, 3.35, 3.2, 3.4, 3.2, 3.3, 3.1, 3.25, 3.1, 3.2], tips, lambda t: a(t, 5.5, -.16))
    return {"lines": lines, "clumps": clumps, "rows": 18, "ridge": .2, "carve": .25}


def inner():
    """内片: closes the nape."""
    turns = [122, 142, 161, 180, 208, 236, 264]
    tips = [(128, 2.6, -.4), (150, 2.7, -.4), (166, 2.8, -.4), (194, 2.8, -.4), (222, 2.7, -.4), (252, 2.6, -.4)]
    lines, clumps = fan(turns, (5.0, 4.3, 3.7), -.4, .0, [3.1] * 7, tips, lambda t: a(t, 5.6, -.4))
    return {"lines": lines, "clumps": clumps, "rows": 12, "ridge": .06, "carve": 0}


def pieces():
    return {"Hair.Front": fringe(), "Hair.Middle": middle(), "Hair.Back": back(), "Hair.BackUnder": under(), "Hair.Inner": inner()}
