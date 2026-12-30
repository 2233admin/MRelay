# ruff: noqa: E501
"""The fringe pushed out of low cages: one joined sheet above, every tip pulled apart by hand below.

Usage: python bangs.py out.png [zoom] [x0,y0,x1,y1] [views | groups] [+whole] [+form] [+low] [+normal]
[+toon]. `front` is one mesh from side to side with all roots in the whorl. A cage is `top`, the rows its locks
share down to the cut, and `locks`: where every point lands, how far off the face, and how it curls.
"""

import json
import sys

MIDDLE, GROUND, UNIT = 270, 731, 0.01
SIDE_MIDDLE = 723  # of the right view
STEP = 0.13  # between rows, once the form is right
# The middle: 2, 3, 4 and 5 are one sheet down to the last row of `top`.
MID = {
    "faces": [1, 3, 3, 1],
    "folds": [20, 30, 20],  # between 2|3, 3|4, 4|5: how far the two normals turn at the cut; it sets how deep the seam lies
    "top": [  # the five seams at every row, the stand-off there, how high a lock stands in its middle, by its width
        ([(256, 72), (259, 71), (264, 70), (269, 71), (272, 72)], [0.05, 0.07, 0.07, 0.07, 0.05], 0.05),
        ([(245, 84), (251, 86), (263, 88), (276, 86), (282, 84)], [0.09, 0.135, 0.15, 0.135, 0.09], 0.12),
        ([(236, 103), (243, 107), (260, 110), (285, 107), (292, 104)], [0.10, 0.17, 0.205, 0.17, 0.10], 0.16),
        ([(230, 128), (237, 131), (257, 134), (293, 131), (300, 128)], [0.10, 0.18, 0.23, 0.18, 0.10], 0.18),
        ([(228, 153), (237, 156), (261, 159), (296, 156), (303, 153)], [0.09, 0.17, 0.225, 0.17, 0.09], 0.18),
    ],
    "locks": {  # where the point lands and how far off the face; the curve does the rest
        "2": {"to": (256, 223), "off": 0.10, "taper": 1.6, "curl": 12},
        "3": {"to": (275, 230), "off": 0.19, "taper": 1.6, "split": 3, "fork": 0.45},
        "4": {"to": (280, 221), "off": 0.10, "taper": 2.2},
        "5": {"to": (284, 222), "off": 0.16, "taper": 1.6},
    },
}  # fmt: skip
RIGHT = {
    "faces": [3, 2],
    "folds": [30],
    "top": [
        ([(244, 68), (252, 71), (260, 72)], [0.04, 0.055, 0.03], 0.05),
        ([(222, 80), (237, 85), (249, 85)], [0.09, 0.09, 0.05], 0.12),
        ([(203, 100), (224, 106), (240, 104)], [0.12, 0.11, 0.06], 0.16),
        ([(191, 124), (214, 129), (232, 127)], [0.135, 0.118, 0.06], 0.18),
        ([(185, 150), (210, 153), (228, 151)], [0.135, 0.118, 0.06], 0.16),
    ],
    "locks": {"1": {"to": (187, 214), "off": 0.12, "taper": 1.8, "hook": 26}, "1b": {"to": (201, 208), "off": 0.12, "taper": 1.2}},
}  # fmt: skip
LEFT = {
    "faces": [2, 3],
    "folds": [30],
    "top": [
        ([(268, 72), (275, 71), (284, 68)], [0.03, 0.055, 0.04], 0.05),
        ([(279, 85), (288, 86), (306, 80)], [0.05, 0.09, 0.09], 0.12),
        ([(288, 104), (299, 107), (325, 99)], [0.06, 0.11, 0.12], 0.16),
        ([(297, 127), (307, 131), (337, 123)], [0.06, 0.118, 0.135], 0.18),
        ([(303, 148), (316, 154), (345, 148)], [0.06, 0.118, 0.135], 0.16),
    ],
    "locks": {"6b": {"to": (346, 204), "off": 0.10, "taper": 1.2}, "6": {"to": (351, 207), "off": 0.13, "taper": 1.7, "hook": 26}},
}  # fmt: skip
# The side on her left (+x), read off the right view: a narrow lock at the front, the broad one, a narrow one before the ear.
SIDE = {
    "faces": [2, 3, 1],
    "folds": [12, 25],
    "view": "right",
    "top": [
        ([(694, 72), (699, 71), (712, 69), (720, 73)], [0.05, 0.07, 0.07, 0.05], 0.05),
        ([(676, 95), (697, 95), (724, 93), (736, 98)], [0.10, 0.13, 0.13, 0.08], 0.12),
        ([(670, 125), (696, 126), (733, 126), (746, 128)], [0.13, 0.17, 0.17, 0.10], 0.16),
        ([(670, 160), (697, 162), (740, 162), (752, 162)], [0.13, 0.18, 0.18, 0.10], 0.16),
        ([(678, 198), (699, 202), (741, 202), (753, 200)], [0.11, 0.17, 0.18, 0.10], 0.16),
    ],
    "locks": {"1": {"to": (690, 252), "off": 0.12, "taper": 1.6}, "2": {"to": (684, 271), "off": 0.05, "tuck": 0.3}, "3": {"to": (730, 262), "off": 0.03, "tuck": 0.2}},
}  # fmt: skip


def mirrored(spec):
    """The same locks on her other side: seen from the left, everything runs the other way."""
    flip = lambda p: (2 * SIDE_MIDDLE - p[0], p[1])  # noqa: E731
    top = [([flip(p) for p in seams[::-1]], off[::-1], belly) for seams, off, belly in spec["top"]]
    locks = {n: k | {"to": flip(k["to"])} for n, k in reversed(spec["locks"].items())}
    return spec | {"view": "left", "top": top, "locks": locks, "faces": spec["faces"][::-1], "folds": spec["folds"][::-1]}  # fmt: skip


# Where the hair parts, just behind the edge of the forehead, and how deep the valleys between the pieces are.
WHORL = {"view": "front", "pixels": [MIDDLE, GROUND, UNIT], "at": [266, 68], "off": 0.06}
JOINS = [None, None, None, None]
# How every lock ends, the fringe and later the side and the back; a lock changes only what differs.
TIP = {"hook": 14, "spread": 0.35, "stagger": 0.12, "lift": 0.04}
# 7 lies over the seam of 3 and 4 and lifts at its end.
OVER = {
    "faces": [1],
    "top": [([(257, 73), (262, 72)], 0.09, 0.05), ([(248, 86), (255, 87)], 0.12, 0.12), ([(244, 107), (251, 107)], 0.20, 0.14), ([(244, 130), (251, 129)], 0.26, 0.14), ([(249, 151), (256, 149)], 0.305, 0.14)],
    "locks": {"7": {"to": (280, 197), "off": 0.35}},
}  # fmt: skip


def piece(spec, group="刘海"):
    """One cage as the `piece` of `character.hair`."""
    top = [{"seams": seams, "off": off, "round": belly} for seams, off, belly in spec["top"]]
    locks = [
        {"name": f"{group}.{name}", "faces": n, **lock}
        for (name, lock), n in zip(spec["locks"].items(), spec["faces"], strict=True)
    ]
    return {
        "cage": {
            "view": spec.get("view", "front"),
            "step": STEP,
            "pixels": [SIDE_MIDDLE if "view" in spec else MIDDLE, GROUND, UNIT],
            "top": top,
            "locks": locks,
            "folds": spec.get("folds"),
            "tip": TIP,
        }
    }


def front():
    """Side, fringe, side in one mesh: every seam starts at the whorl, neighbours share the seam between them."""
    parts = [
        piece(spec, group)["cage"]
        for spec, group in (
            (mirrored(SIDE), "右侧"), (RIGHT, "刘海"), (MID, "刘海"), (LEFT, "刘海"), (SIDE, "左侧"),
        )
    ]  # fmt: skip
    for part in parts:
        del part["step"]
        part["top"] = part["top"][1:]  # the first row was where the pieces used to begin
    return {"cage": {"whorl": WHORL, "step": STEP, "parts": parts, "joins": JOINS}}


def pieces():
    over = piece(OVER)
    over["cage"] |= {"whorl": WHORL, "top": over["cage"]["top"][1:]}
    return {"Hair.Front": front(), "Hair.Bangs.Over": over}


if __name__ == "__main__":
    import shutil

    import compare
    import whole

    out, zoom = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4
    frame = (
        json.dumps([int(x) for x in sys.argv[3].split(",")]) if len(sys.argv) > 3 else "[-100, 45, 100, 240]"
    )
    views = sys.argv[4] if len(sys.argv) > 4 else "front,right,oblique"
    run, old = compare.start(), whole.pieces()
    keep = {"Hair.Scalp": old["Hair.Scalp"]} | (
        {"Hair.Whole": old["Hair.Whole"]} if "+whole" in sys.argv else {}
    )
    compare.build(
        run,
        keep | pieces(),
        whole.CENTER,
        "form" if "+form" in sys.argv else "cut" if views == "groups" or "+low" in sys.argv else "mesh",
    )
    op = "character.hair_groups" if views == "groups" else "character.side_by_side"
    made = run(
        op,
        sheet="Q.png",
        frame=frame,
        middle=compare.MIDDLE,
        zoom=zoom,
        views="front" if views == "groups" else views,
        **{"look": x for x in ("normal", "toon") if f"+{x}" in sys.argv and views != "groups"},
    )
    shutil.copy(run.root / made.outputs["picture"], out)
