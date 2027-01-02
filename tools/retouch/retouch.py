# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""放一遍时间线，和原画并排出图，再把最不像的几处单独拍清楚。用法见 README.md。"""

import hashlib
import json
import os
import subprocess
import sys
import types

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "showcase")]
for name, folder in (
    ("mrelay", "src/mrelay"),
    ("mrelay.asset", "src/mrelay/asset"),
):  # without the whole add-on
    module = types.ModuleType(name)
    module.__path__ = [os.path.join(HERE, "..", "..", folder)]
    sys.modules.setdefault(name, module)

import grow  # noqa: E402

from mrelay.asset import aims, closer, worlds  # noqa: E402

CLOSE, CELL = 60, 620  # a close look: this many pixels of the drawing across, shown this large


def read(path, otherwise=None):
    if otherwise is not None and not os.path.exists(path):
        return otherwise
    with open(path, encoding="utf8") as file:
        return json.load(file)


def figure():
    parts, placed = {}, {}
    for o in bpy.context.scene.objects:
        if o.type == "MESH" and not o.hide_render:
            w = placed[o.name] = np.array(o.matrix_world)
            points = np.array([v.co[:] for v in o.data.vertices]) @ w[:3, :3].T + w[:3, 3]
            parts[o.name] = (points, [tuple(f.vertices) for f in o.data.polygons])
    return parts, placed


def above(points, faces):
    tree = BVHTree.FromPolygons([Vector(p) for p in points], faces)

    def high(at):
        out = []
        for p in np.atleast_2d(at):
            near, normal, _, far = tree.find_nearest(Vector(p))
            out.append(far if (Vector(p) - near).dot(normal) >= 0 else -far)
        return np.array(out)

    return high


def ruled(image, box, scale, every):
    """The picture under a ruler in pixels of the drawing."""
    image = image.convert("RGB")
    g, font = ImageDraw.Draw(image, "RGBA"), ImageFont.load_default(17)
    for axis in (0, 1):
        for v in range(int(box[axis] // every + 1) * every, int(box[axis + 2]), every):
            at, strong = (v - box[axis]) * scale, v % (every * 5) == 0
            line = (at, 0, at, image.height) if axis == 0 else (0, at, image.width, at)
            g.line(line, fill=(0, 90, 255, 190 if strong else 70))
            if v % (every * 2) == 0:
                spot = (at + 2, 2) if axis == 0 else (2, at + 1)
                g.text(spot, str(v), font=font, fill=(0, 50, 220), stroke_width=2, stroke_fill="white")
    return image


def camera_program():
    """Where the built camera lies, named by its source and by what writes its data, so that neither
    ever meets a stranger's. It is built before the agent starts: inside its sandbox there is no compiler."""
    folder = os.path.abspath(os.path.join(HERE, "..", "showcase"))
    mark = hashlib.sha256()
    for part in ("cine.go", "grow.py"):
        with open(os.path.join(folder, part), "rb") as file:
            mark.update(file.read())
    source, mark = os.path.join(folder, "cine.go"), mark.hexdigest()[:12]
    end = ".exe" if os.name == "nt" else ""
    return os.path.abspath(f".camera/{mark}{end}"), source


class Camera:
    def __init__(self, plan, folder):
        self.plan, self.folder = plan, folder
        self.exe, source = camera_program()
        if not os.path.exists(self.exe):
            sys.exit(f"@ 还没有相机，先编译一次：go build -o {self.exe} {source}")
        self.middle = {float(v["turn"]): v["x"] for v in plan["views"]}
        self.drawing = Image.open(plan["drawing"]).convert("RGB")

    def shoot(self, shots):
        """[(turn, box, scale)], a box from the middle of the figure across and from the top of the drawing
        down.
                Returns [(coloured, clay)]."""
        jobs = [
            {
                "Out": f"v{n}",
                "Ang": turn % 360,
                "Tilt": self.plan["tilt"],
                "Az": -20,
                "El": 30,
                "Cx": (box[0] + box[2]) / 2,
                "Cy": (box[1] + box[3]) / 2 - self.plan["level"],
                "Scale": scale,
                "W": round((box[2] - box[0]) * scale),
                "H": round((box[3] - box[1]) * scale),
            }
            for n, (turn, box, scale) in enumerate(shots)
        ]
        subprocess.run(
            [self.exe],
            input=json.dumps(jobs).encode(),
            cwd=self.folder,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        return [
            tuple(Image.open(os.path.join(self.folder, f"v{n}_{k}.png")).convert("RGB") for k in "ab")
            for n in range(len(shots))
        ]

    def drawn(self, turn, box, size):
        x = self.middle[turn]
        return self.drawing.crop((box[0] + x, box[1], box[2] + x, box[3])).resize(
            size, Image.Resampling.LANCZOS
        )

    def row(self, turn, box, scale, shot, every):
        """The drawing, the model, the clay and the two upon each other. What is not drawn has no first and
        last."""
        colour, clay = shot
        if turn not in self.middle:
            white = Image.new("RGB", colour.size, "white")
            return [white, colour, clay, white]
        x = self.middle[turn]
        on = (box[0] + x, box[1], box[2] + x, box[3])
        drawn = self.drawn(turn, box, colour.size)
        return [
            ruled(drawn, on, scale, every),
            ruled(colour, on, scale, every),
            clay,
            Image.blend(drawn, clay, 0.5),
        ]


def sheet(rows, path):
    wide, high = rows[0][0].size
    out = Image.new("RGB", (wide * len(rows[0]), high * len(rows)), "white")
    for y, row in enumerate(rows):
        for x, image in enumerate(row):
            out.paste(image, (x * wide, y * high))
    out.save(path)


def worst(camera, turns, box, scale, shots, count):
    """The places of this look most unlike the drawing: [(turn, box)], worst first, a fair share for
    every turn."""
    found = []
    for turn, (colour, _) in zip(turns, shots, strict=True):
        if turn not in camera.middle:
            continue
        size = (box[2] - box[0], box[3] - box[1])
        model = np.array(colour.resize(size, Image.Resampling.BOX)).astype(float)
        model[np.abs(model - model[0, 0]).max(2) < 4] = 255  # paper, as in the drawing
        off = closer.unlike(np.array(camera.drawn(turn, box, size)), model, 7)
        for x0, y0, x1, y1 in closer.spots(off, count, CLOSE, least=12):
            place = [x0 + box[0], y0 + box[1], x1 + box[0], y1 + box[1]]
            found.append((float(off[y0:y1, x0:x1].mean()), turn, place))
    return [(turn, place) for _, turn, place in sorted(found, key=lambda f: -f[0])[:count]]


def drawn_from(plan):
    """The views of the drawing, with the point that the edits call the ground under the middle of her."""
    views = []
    for v in plan["views"]:
        a, b = np.radians(v["turn"]), np.radians(plan["tilt"])
        x = v["x"] + plan["back"] * np.sin(a)
        y = plan["level"] + plan["back"] * np.cos(a) * np.sin(b) + (plan["floor"] - plan["level"]) * np.cos(b)
        views.append(aims.View(v["turn"], x, y, plan["scale"], plan["tilt"]))
    return views


def put(plan, placed, edits, points, name):
    """Saves the figure as these edits leave it, and gives the camera that stands before it."""
    for part in {e["part"] for e in edits} | {w for e in edits for w in e.get("with", [])}:
        w, mesh = placed[part], bpy.data.objects[part].data
        local = (points[part] - w[:3, 3]) @ np.linalg.inv(w[:3, :3]).T
        mesh.vertices.foreach_set("co", local.astype("f").ravel())
        mesh.update()
    os.makedirs("图", exist_ok=True)
    saved = os.path.abspath(f"图/{name}.blend")
    bpy.ops.wm.save_as_mainfile(filepath=saved, compress=True)
    grow.main(saved, "拍", plan["scale"], plan["back"], plan["floor"])
    return Camera(plan, os.path.abspath("拍"))


def beside(path, frame, turns, names):
    """Several worlds next to each other, and where they part: there the drawing leaves a choice."""
    plan, tree = read("稿.json"), read(path)
    turns, names = [float(t) for t in turns.split(",")], names.split(",")
    views, ends, columns = drawn_from(plan), [], []
    box, scale = plan["frames"][frame]["box"], plan["frames"][frame]["scale"]
    for name in names:
        bpy.ops.wm.open_mainfile(filepath=os.path.abspath(plan["start"]), load_ui=False)
        parts, placed = figure()
        try:
            edits = worlds.line(tree, name)
            surfaces = {n: above(*parts[n]) for n in {e["on"] for e in edits if e.get("on")}}
            ticks, notes, kept = aims.play(parts, edits, views, surfaces)
        except (ValueError, KeyError) as wrong:
            sys.exit(f"@ {name} 写错了：{wrong}")
        print(f"@ —— {name}，{len(edits)} 步")
        for told in aims.told(edits, notes, kept):
            print("@", told)
        camera = put(plan, placed, edits, ticks[-1], name)
        ends.append(ticks[-1])
        columns.append([colour for colour, _ in camera.shoot([(t, box, scale) for t in turns])])
    rows = []
    for y, turn in enumerate(turns):
        size = columns[0][y].size
        first = camera.drawn(turn, box, size) if turn in camera.middle else Image.new("RGB", size, "white")
        rows.append([first, *(column[y] for column in columns)])
    sheet(rows, "图/并排.png")
    print(f"@ 图/并排.png 从左到右：原画、{'、'.join(names)}")
    for part, off in sorted(worlds.apart(ends).items(), key=lambda p: -p[1].max()):
        if off.max() > 0.001:
            share = (off > 0.001).mean()
            print(f"@ 分歧：{part} 离中间最远 {off.max() * 1000:.0f} 毫米，{share:.0%} 的点各说各的")


def main(line, name, frame, turns, tries=None):
    plan = read("稿.json")
    turns = [float(t) for t in turns.split(",")]
    views = drawn_from(plan)
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(plan["start"]), load_ui=False)
    parts, placed = figure()
    edits = read(line, [])
    asked = read(tries) if tries else []
    try:
        surfaces = {n: above(*parts[n]) for n in {e["on"] for e in [*edits, *asked] if e.get("on")}}
        if tries:
            for one, r in zip(asked, aims.ahead(parts, edits, asked, views, surfaces), strict=True):
                print(
                    f"@ 推演 {one['part']} {one.get('why', '')}：会丢 {r['lost']:.1f} 像素，"
                    f"翻面 {r['folded']}，"
                    f"拉坏的边 {r['pulled']}，最远挪 {r['farthest'] * 1000:.1f} 毫米"
                )
            return
        ticks, notes, kept = aims.play(parts, edits, views, surfaces)
    except (ValueError, KeyError) as wrong:
        sys.exit(f"@ 写错了：{wrong}")
    for told in aims.told(edits, notes, kept):
        print("@", told)
    if edits:
        with open(line, "w", encoding="utf8") as file:
            json.dump(edits, file, ensure_ascii=False, indent=1)
    camera = put(plan, placed, edits, ticks[-1], name)
    box, scale = plan["frames"][frame]["box"], plan["frames"][frame]["scale"]
    shots = camera.shoot([(t, box, scale) for t in turns])
    sheet([camera.row(t, box, scale, s, 20) for t, s in zip(turns, shots, strict=True)], f"图/{name}.png")
    print(f"@ 图/{name}.png 从左到右：原画、上色（两张的尺子是同一把）、灰模、两张叠在一起")
    places = [
        ("一直要看的 " + m["name"], float(m["turn"]), m["box"])
        for m in plan.get("mind", [])
        if m["turn"] in turns
    ]
    places += [(f"第 {n} 不像", *p) for n, p in enumerate(worst(camera, turns, box, scale, shots, 3), 1)]
    if places:
        looks = []
        for _, turn, (x0, y0, x1, y1) in places:  # every close look is a square of the same size
            half, cx, cy = max(x1 - x0, y1 - y0) / 2, (x0 + x1) / 2, (y0 + y1) / 2
            looks.append((turn, (cx - half, cy - half, cx + half, cy + half), CELL / (2 * half)))
        rows = [camera.row(*look, shot, 5) for look, shot in zip(looks, camera.shoot(looks), strict=True)]
        sheet(rows, f"图/{name}_细看.png")
        print(f"@ 图/{name}_细看.png 这几处重新拍清楚了，一行一处，从上到下：")
        for (why, turn, _), (_, b, s) in zip(places, looks, strict=True):
            x = camera.middle[turn]
            print(
                f"@   {why}：{turn:g} 度，画里 x {b[0] + x:.0f} 到 {b[2] + x:.0f}，"
                f"y {b[1]:.0f} 到 {b[3]:.0f}，放大 {s:.0f} 倍"
            )


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        program, code = camera_program()
        subprocess.run(["go", "build", "-o", program, code], check=True)
        sys.exit()
    if sys.argv[1:2] == ["worlds"]:
        beside(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
