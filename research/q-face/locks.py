"""Hair of the Q character split into locks, read off Q.png one by one (sheet pixels). Writes locks.json and locks.png.

Level 1: main locks, they give the volume and the long seams. Level 2: branches a main lock splits into. Level 3: loose
strands, added last. `over` names what a lock lies on. Widths are the widest place, about a third of the way down.
"""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
L = []


def lock(id, region, level, view, width, line, over="", parent="", tips=1, note=""):
    L.append({"id": id, "region": region, "level": level, "view": view, "width": width, "line": line, "over": over.split(), "parent": parent, "tips": tips, "note": note})


# fringe: four main locks and one thin strand, not eight equal ones
lock("F1", "刘海", 1, "front", 34, [(250, 72), (226, 100), (212, 140), (207, 172), (202, 205)], tips=2, note="外侧压在脸侧片下面")
lock("F2", "刘海", 1, "front", 34, [(260, 72), (246, 100), (240, 140), (241, 180), (253, 221)], over="F1", tips=3)
lock("F3", "刘海", 1, "front", 42, [(268, 72), (272, 105), (276, 145), (278, 188), (285, 226)], over="F2", tips=3, note="正中最宽，压着两边")
lock("F4", "刘海", 1, "front", 38, [(276, 72), (301, 100), (319, 140), (333, 173), (351, 203)], tips=2, note="和 F3 之间露出眉")
lock("F5", "刘海", 3, "front", 9, [(252, 80), (244, 110), (246, 150), (258, 178), (279, 196)], over="F2 F3")
# face frame
for s, m in (("R", lambda x: x), ("L", lambda x: 540 - x)):
    f = lambda p, m=m: [(m(x), y) for x, y in p]  # noqa: E731
    lock("M1" + s, "脸侧", 1, "front", 26, f([(258, 64), (222, 82), (195, 125), (178, 180), (184, 222), (214, 250)]), over="F1" if s == "R" else "F4", note="M 形的内沿")
    lock("M2" + s, "脸侧", 1, "front", 34, f([(256, 54), (208, 72), (172, 125), (158, 190), (170, 245), (204, 276)]), over="M3" + s, tips=2)
    lock("M3" + s, "脸侧", 1, "front", 26, f([(258, 46), (196, 62), (152, 125), (143, 190), (152, 240), (186, 274)]), tips=2, note="盖住太阳穴，后沿停在耳前")
    lock("K1" + s, "鬓发", 2, "front", 18, f([(152, 215), (160, 270), (168, 330), (166, 385), (172, 440), (186, 452)]), over="袖", note="从脸侧片下面出来，落在耳前、手臂前")
    lock("K2" + s, "鬓发", 3, "front", 8, f([(150, 215), (150, 280), (156, 350), (150, 400), (160, 425)]))
# back: main locks from the crown
lock("B1", "后发", 1, "back", 50, [(1250, 44), (1190, 75), (1148, 130), (1140, 220), (1128, 330)], note="左耳后")
lock("B2", "后发", 1, "back", 52, [(1254, 50), (1210, 90), (1186, 150), (1178, 230), (1172, 330)], over="B1")
lock("B3", "后发", 1, "back", 66, [(1262, 55), (1248, 95), (1245, 160), (1240, 240), (1236, 310)], over="B2", note="往右下收，压在 B4 下面")
lock("B4", "后发", 1, "back", 60, [(1272, 55), (1298, 95), (1312, 160), (1318, 240), (1320, 310)], over="B3 B5", note="往左下收，交叉处在上面")
lock("B5", "后发", 1, "back", 50, [(1278, 50), (1330, 90), (1360, 150), (1366, 230), (1372, 330)], over="B6")
lock("B6", "后发", 1, "back", 44, [(1282, 44), (1345, 75), (1384, 135), (1392, 220), (1398, 330)], note="右耳后")
# branches of the back locks
lock("B3a", "发尾", 2, "back", 24, [(1236, 300), (1250, 332), (1276, 370), (1306, 402), (1330, 412)], parent="B3")
lock("B3b", "发尾", 2, "back", 13, [(1222, 320), (1230, 380), (1252, 412), (1276, 426)], parent="B3")
lock("B3c", "发尾", 2, "back", 22, [(1200, 310), (1190, 375), (1204, 420), (1244, 444)], parent="B3")
lock("B4a", "发尾", 2, "back", 26, [(1332, 288), (1310, 345), (1278, 400), (1236, 436)], over="B3a B3b", parent="B4")
lock("B4b", "发尾", 2, "back", 20, [(1342, 330), (1326, 398), (1298, 436), (1258, 448)], over="B3a", parent="B4")
lock("B2a", "发尾", 2, "back", 24, [(1174, 310), (1150, 380), (1154, 430), (1180, 460), (1202, 476)], parent="B2")
lock("B2b", "发尾", 2, "back", 24, [(1154, 330), (1128, 392), (1136, 450), (1168, 488), (1206, 496)], over="B2a", parent="B2")
lock("B1a", "发尾", 2, "back", 24, [(1138, 320), (1094, 396), (1074, 452), (1088, 498), (1126, 512)], parent="B1")
lock("B1b", "发尾", 2, "back", 22, [(1122, 340), (1070, 412), (1048, 468), (1056, 514), (1082, 530)], over="B1a", parent="B1")
lock("B5a", "发尾", 2, "back", 22, [(1362, 310), (1374, 390), (1358, 442), (1322, 470)], parent="B5")
lock("B5b", "发尾", 2, "back", 24, [(1382, 330), (1396, 410), (1378, 466), (1336, 496)], over="B5a", parent="B5")
lock("B6a", "发尾", 2, "back", 24, [(1396, 340), (1436, 410), (1452, 466), (1444, 506), (1414, 517)], parent="B6")
lock("B6b", "发尾", 2, "back", 22, [(1404, 330), (1454, 408), (1480, 474), (1468, 518), (1438, 531)], over="B6a", parent="B6")
# loose strands, last
lock("W1", "飘丝", 3, "back", 8, [(1390, 130), (1412, 178), (1421, 215), (1406, 248)])
lock("W2", "飘丝", 3, "back", 8, [(1396, 240), (1420, 280), (1423, 300), (1408, 318)])
lock("W3", "飘丝", 3, "back", 9, [(1400, 318), (1440, 362), (1474, 410), (1484, 452), (1468, 472)])
lock("W4", "飘丝", 3, "back", 9, [(1118, 366), (1060, 410), (1027, 452), (1044, 476)])
lock("W5", "飘丝", 3, "front", 6, [(262, 48), (290, 66), (300, 90), (302, 112)], note="头顶翘起的一根，侧面看最明显")

DARK = {"刘海": (220, 40, 40), "脸侧": (20, 110, 220), "鬓发": (150, 40, 190), "后发": (0, 130, 90), "发尾": (205, 95, 0), "飘丝": (60, 60, 60)}


def smooth(points, n=60):
    """Even samples of a Catmull-Rom curve through the points."""
    p = [points[0], *points, points[-1]]
    out = []
    for i in range(1, len(p) - 2):
        for k in range(n // (len(points) - 1)):
            t = k * (len(points) - 1) / n
            out.append(tuple(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t**3) for a, b, c, d in zip(*p[i - 1 : i + 3])))  # noqa: E501
    return [*out, tuple(map(float, points[-1]))]


def leaf(points, width, root=.45, top=.35):
    """Outline of a lock: thin root, widest at a third, pointed tip."""
    c = smooth(points)
    left, right = [], []
    for i, (x, y) in enumerate(c):
        s = i / (len(c) - 1)
        (x0, y0), (x1, y1) = c[max(i - 1, 0)], c[min(i + 1, len(c) - 1)]
        n = max(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** .5, 1e-6)
        k = min(s / top, 1)
        w = width / 2 * (root + (1 - root) * k * k * (3 - 2 * k)) * (1 - max(0, (s - top) / (1 - top)) ** 1.9)
        left.append((x - (y1 - y0) / n * w, y + (x1 - x0) / n * w))
        right.append((x + (y1 - y0) / n * w, y - (x1 - x0) / n * w))
    return left + right[::-1]


def draw(path):
    s = 4
    font = lambda z: ImageFont.truetype(str(HERE.parents[1] / "src/mrelay/infheart/src/studio/gui/app/fonts/InfHeartSansSC-Medium.ttf"), z)  # noqa: E731
    src = Image.open(HERE / "Q.png").convert("L").convert("RGB")
    boxes = [("刘海、脸侧、鬓发", ("刘海", "脸侧", "鬓发"), (95, 20, 445, 470)), ("后发六大束", ("后发",), (1010, 20, 1510, 470)), ("发尾分支和飘丝", ("发尾", "飘丝"), (1010, 110, 1510, 560))]
    panes = []
    for title, regions, (x0, y0, x1, y1) in boxes:
        im = src.crop((x0, y0, x1, y1)).resize(((x1 - x0) * s // 2, (y1 - y0) * s // 2), Image.LANCZOS)
        im = Image.blend(im, Image.new("RGB", im.size, "white"), .45)
        over = im.copy()
        d, view = ImageDraw.Draw(over), "front" if x0 < 600 else "back"
        mine = [k for k in L if k["region"] in regions and k["view"] == view]
        at = lambda p, x0=x0, y0=y0: [((x - x0) * s / 2, (y - y0) * s / 2) for x, y in p]  # noqa: E731
        for k in sorted(mine, key=lambda k: (k["level"], len(k["over"]))):
            shape = at(leaf(k["line"], k["width"]))
            d.polygon(shape, fill=tuple(int(c * .35 + 165) for c in DARK[k["region"]]))
            d.line([*shape, shape[0]], fill=DARK[k["region"]], width=3)
        im = Image.blend(im, over, .72)
        d = ImageDraw.Draw(im)
        for k in mine:
            c = at(smooth(k["line"]))
            x, y = c[int(len(c) * (.45 if k["level"] == 1 else .62))]
            d.text((x, y), k["id"], font=font(20 if k["level"] < 3 else 17), fill=DARK[k["region"]], anchor="mm", stroke_width=4, stroke_fill="white")
        pane = Image.new("RGB", (im.width, im.height + 50), "white")
        pane.paste(im, (0, 50))
        ImageDraw.Draw(pane).text((14, 8), title, font=font(28), fill=(30, 30, 35))
        panes.append(pane)
    sheet = Image.new("RGB", (sum(p.width for p in panes) + 40, panes[0].height), "white")
    x = 0
    for p in panes:
        sheet.paste(p, (x, 0))
        x += p.width + 20
    sheet.save(path)


if __name__ == "__main__":
    (HERE / "locks.json").write_text(json.dumps({"sheet": "Q.png", "locks": L}, ensure_ascii=False, indent=1) + "\n", "utf-8")
    draw(HERE / "locks.png")
    print(len(L), {n: sum(k["level"] == n for k in L) for n in (1, 2, 3)})
