# SPDX-License-Identifier: GPL-3.0-only
"""The exam: heads whose answer is known, drawn as line drawings in flat colours, and the same heads with one fault.

A case is `a` (make the whole head) or `a.brow.1` (mend one fault; 1 is the seed). What lies in the folder of a run
names neither the head nor the fault."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import shape
from mrelay.vision import cards, ink, palette, parcel, photo, raster, sheaf

HERE = Path(__file__).resolve().parent
FIGURES = shape.REPO / "src" / "mrelay" / "character" / "assets" / "figures"
TOLD = json.loads((HERE / "cases.json").read_text("utf-8"))
SIZE, FILL = 1600, 0.84  # pixels of a drawing, square; share of it the head is high
VIEWS = {"front": 0, "left": -90, "back": 180, "front45": -40}
PACK = {"front": "front", "left": "left", "back": "back", "face": "front", "faceleft": "left"}
PAINT = {  # colour in the light, in the shade
    "face": ("#F6E4DC", "#DDBFB8"),
    "iris": ("#5B76B8", "#3F5590"),
    "brow": ("#6B5148", "#54403A"),
    "lashlow": ("#6B5148", "#54403A"),
}
PLACES = {"mouth": (0.3, -0.09, 0.07), "nose": (0.13, -0.1, 0.1)}  # of the skin: half as wide, from, to
LIGHT = np.array([-0.35, -0.75, 0.55]) / np.linalg.norm([-0.35, -0.75, 0.55])


def blend(blender, *words):
    """Runs blend.py with the command that starts Blender's Python, a list."""
    done = subprocess.run(
        [*blender, str(HERE / "blend.py"), *map(str, words)], capture_output=True, text=True, errors="replace", timeout=600
    )
    if done.returncode:
        raise RuntimeError(f"Blender ended with {done.returncode}: {(done.stderr or done.stdout)[-600:]}")


def split(name):
    """(marks of the head, fault or None, seed) of `a` or `a.nose.3`."""
    head, *more = name.split(".")
    fault = more[0] if more else None
    good = head in TOLD["heads"] and len(more) in (0, 2) and (not more or (fault in TOLD["faults"] and more[1].isdigit()))
    if not good:
        raise ValueError(
            f"no case {name}; whole heads are {', '.join(TOLD['heads'])}, repairs HEAD.FAULT.SEED with the faults "
            + ", ".join(TOLD["faults"])
        )
    return TOLD["heads"][head], fault, int(more[1]) if more else 0


def is_held(name):
    """Kept back from the work on the tool: the head or the fault."""
    fault = split(name)[1]
    return name.split(".")[0] in TOLD["held"]["heads"] or fault in TOLD["held"]["faults"]


def mesh(path):
    """(points, faces) of a file of blend.py."""
    with np.load(path) as q:
        return q["points"].astype(float), [f.tolist() for f in np.split(q["corners"], np.cumsum(q["sizes"])[:-1])]


def saved(path, points, faces):
    corners, sizes = np.array([v for f in faces for v in f], int), np.array([len(f) for f in faces], int)
    np.savez_compressed(path, points=points, corners=corners, sizes=sizes)


def answer(name, folder, blender):
    """(points, faces, marks) of the head of a case; read out of the .blend once, into `folder`."""
    marks = split(name)[0]
    if marks["of"] in TOLD["never"]:
        raise ValueError(f"{marks['of']} must not be an exam head")
    path = Path(folder) / f"{name[0]}.npz"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        blend(blender, "read", FIGURES / f"{marks['of']}.blend", path, marks["object"])
    return *mesh(path), marks


def faulty(points, faces, marks, fault, seed=1, size=1.0):
    """(points, faces, how much of the fault every point of the answer has, 0 to 1) of the head with one fault."""
    told, luck = TOLD["faults"][fault], np.random.default_rng([seed, *fault.encode()])
    unit = marks["eye"][2] - marks["chin"]
    at = np.array(marks[told["from"]], float)
    if told.get("ring"):
        return _ring_broken(points, faces, at, unit, luck)
    at[0] = told.get("x", at[0])
    at += (np.array(told["shift"]) + luck.uniform(-0.04, 0.04, 3) * [told.get("x", 1) != 0, 1, 1]) * unit
    apart = np.column_stack([np.abs(points[:, 0]), points[:, 1:]])
    at = apart[np.linalg.norm(apart - at, axis=1).argmin()]  # a coarse mesh has points only here and there
    near = np.clip(1 - np.linalg.norm((apart - at) / (np.array(told["reach"]) * unit * luck.uniform(0.95, 1.1)), axis=1), 0, 1)
    if not told.get("sharp"):
        near = near**2 * (3 - 2 * near)
    if told.get("sides"):  # one of the two, as it happens by hand
        near = near * (points[:, 0] * luck.choice([-1, 1]) > 0)
    near /= max(near.max(), 1e-9)
    move = np.array(told["move"]) * unit * size * luck.uniform(0.85, 1.2)
    side = np.column_stack([np.sign(points[:, 0]), np.ones((len(points), 2))])
    return points + near[:, None] * move * side, faces, near


def _ring_broken(points, faces, at, unit, luck):
    """One edge inside a closed loop of quads turned: every point stays, the line that went round does not."""
    on, beside = shape.loops(faces), {}
    for n, face in enumerate(faces):
        for a, b in zip(face, (*face[1:], face[0])):
            beside.setdefault((min(a, b), max(a, b)), []).append(n)
    able = []
    for (a, b), two in beside.items():
        if len(two) == 2 and on[two].all() and two[0] != two[1]:
            able.append((np.linalg.norm((points[a] + points[b]) / 2 - at) / unit, a, b, *two))
    for _, a, b, one, two in [sorted(able)[i] for i in luck.permutation(min(len(able), 12))]:
        # one: a b c d, two: b a e f; the edge a b becomes d e or c f turned on by one corner
        ring = [v for v in _from(faces[one], b) if v != a] + [a] + [v for v in _from(faces[two], a) if v not in (a, b)]
        new = [ring[1:5], [*ring[4:], *ring[:2]]]
        if len(set(ring)) == 6 and all(len(set(q)) == 4 for q in new):
            out = [new[0] if n == one else new[1] if n == two else f for n, f in enumerate(faces)]
            near = np.zeros(len(points))
            near[ring] = 1
            return points, out, near
    raise ValueError("this head has no closed loop of quads there to break")


def _from(face, first):
    """The corners of a face, beginning with one of them."""
    i = face.index(first)
    return [*face[i:], *face[:i]]


def pieces(points, faces, marks):
    """The part of the drawing every face belongs to: eyes, brows and lashes are pieces of their own."""
    parent = np.arange(len(points))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for face in faces:
        for v in face[1:]:
            parent[root(v)] = root(face[0])
    whose = np.array([root(f[0]) for f in faces])
    unit, out = marks["eye"][2] - marks["chin"], np.full(len(faces), "face", object)
    skin = np.bincount(whose).argmax()
    middle = np.array([points[f].mean(0) for f in faces])
    for side, way in (("L", 1), ("R", -1)):
        near = []
        for piece in np.unique(whose[middle[:, 0] * way > 0.1 * unit]):
            own = whose == piece
            x, _, z = (middle[own].min(0) + middle[own].max(0)) / 2
            if piece == skin or x * way < 0:
                continue
            if z - marks["eye"][2] > 0.12 * unit:
                out[own] = f"brow_{side}"
            elif abs(z - marks["eye"][2]) < 0.2 * unit:
                out[own] = f"lashlow_{side}"
                near.append((own.sum(), piece))
        if near:
            iris = whose == max(near)[1]
            low, high = middle[iris].min(0), middle[iris].max(0)
            for _, piece in near:  # pupil and highlight lie within it
                own = whose == piece
                if ((middle[own].mean(0) >= low) & (middle[own].mean(0) <= high))[[0, 2]].all():
                    out[own] = f"iris_{side}"
    return out


def drawn(points, faces, parts, marks, yaw, frame, only=None):
    """(the flat colours, where something is, the lines, names of the parts) from one side. `frame`: (z of the middle, pixels a metre, x and y
    of the middle). Two flat tones and lines: outline, folds, steps in depth, borders of the parts."""
    tris, whose = shape.flat(faces)
    smooth = np.zeros_like(points)
    turn = np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]])
    for i in range(3):
        np.add.at(smooth, tris[:, i], turn)
    smooth /= np.linalg.norm(smooth, axis=1)[:, None] + 1e-30
    names = list(dict.fromkeys(parts))
    number = np.array([names.index(q) for q in parts])[whose]
    if only is not None and only not in PLACES:
        keep = number == names.index(only)
        tris, number, turn = tris[keep], number[keep], turn[keep]
    level, scale = frame
    p = shape.turned(points - [0, 0, level], yaw, 0)
    p = np.stack([p[:, 0] * scale + SIZE / 2, SIZE / 2 - p[:, 2] * scale, p[:, 1]], 1)
    top, deep = raster.frontmost(p[tris], SIZE, SIZE)
    there, t = top >= 0, p[tris][top]
    own = np.where(there, number[top], -1)
    y, x = np.mgrid[:SIZE, :SIZE]
    a, b, c = t[..., 0, :2], t[..., 1, :2], t[..., 2, :2]

    def half(u, v):
        return (v[..., 0] - u[..., 0]) * (y - u[..., 1]) - (v[..., 1] - u[..., 1]) * (x - u[..., 0])

    share = np.stack([half(b, c), half(c, a), half(a, b)], -1)
    share = (share / (share.sum(-1, keepdims=True) + 1e-12)).clip(0, 1)
    facing = (smooth[tris[top]] * share[..., None]).sum(2)
    place, unit = (points[tris[top]] * share[..., None]).sum(2), marks["eye"][2] - marks["chin"]
    for name, (wide, low_, high_) in PLACES.items():
        off = (place - marks[name]) / unit
        oval = (off[..., 0] / wide) ** 2 + ((off[..., 2] - (low_ + high_) / 2) / ((high_ - low_) / 2)) ** 2 < 1
        own[(own == names.index("face")) & oval & (off[..., 1] < 0.12)] = len(names)
        names.append(name)
    # the side of a shell that faces the viewer, whichever way it is wound
    back = (shape.turned(turn, yaw, 0)[:, 1] > 0)[top]
    lit = np.where(back, -1, 1) * (facing @ shape.turned(LIGHT, -yaw, 0)) > 0.25
    tone = np.array([[_rgb(q) for q in PAINT.get(n[:-2] if n[-2:] in ("_L", "_R") else n, PAINT["face"])] for n in names])
    picture = np.where(there[..., None], tone[own, np.where(lit, 0, 1)], 1.0)
    flat_ = shape.turned(turn / (np.linalg.norm(turn, axis=1)[:, None] + 1e-30), yaw, 0)
    line, deep = np.zeros_like(there), np.where(there, deep, 9.0)
    for axis in (0, 1):
        one = tuple(slice(None, -1) if i == axis else slice(None) for i in (0, 1))
        two = tuple(slice(1, None) if i == axis else slice(None) for i in (0, 1))
        bent = np.abs((flat_[top[one]] * flat_[top[two]]).sum(-1)) < 0.55
        line[one] |= (there[one] != there[two]) | (abs(deep[one] - deep[two]) > 0.0035)
        line[one] |= there[one] & there[two] & bent
    if only in PLACES:
        there = own == names.index(only)
    return picture, there, line, names


def _rgb(colour):
    return [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]


def inked(picture, line):
    """The lines over the picture, three pixels wide with soft rims."""
    ink = line.astype(float)
    for _ in range(2):
        q = np.pad(ink, 1)
        ink = np.maximum(ink, (q[:-2, 1:-1] + q[2:, 1:-1] + q[1:-1, :-2] + q[1:-1, 2:] + 4 * ink) / 5.0).clip(0, 1)
    return picture * (1 - ink[..., None]) + np.array([0.22, 0.15, 0.17]) * ink[..., None]


def framed(points):
    """(z of the middle, pixels a metre) of the drawings of a head."""
    low, high = points[:, 2].min(), points[:, 2].max()
    return (low + high) / 2, FILL * SIZE / (high - low)


def draw(points, faces, marks, folder):
    """The drawings and their camera numbers; {view: (picture, lines)}."""
    folder.mkdir(parents=True, exist_ok=True)
    low, high = points.min(0), points.max(0)
    frame, parts = framed(points), pieces(points, faces, marks)
    for name, yaw in VIEWS.items():
        picture, _, line, _ = drawn(points, faces, parts, marks, yaw, frame)
        (folder / f"{name}.png").write_bytes(photo.encode_png(inked(picture, line), color=True))
    told = {
        "about": "Parallel projection, no perspective. Metres; z is up, the face looks to -y, x > 0 is the character's left. "
        "A point (x, y, z) lies at column size/2 + (x cos yaw - y sin yaw) * pixels_per_metre, "
        "row size/2 + (middle_z - z) * pixels_per_metre.",
        "size": SIZE, "pixels_per_metre": round(frame[1], 3), "middle_z": round(float(frame[0]), 5),
        "views": {f"{n}.png": {"yaw": yaw} for n, yaw in VIEWS.items()},
        "crown_z": round(float(high[2]), 5), "chin_z": round(float(low[2]), 5),
    }  # fmt: skip
    (folder / "camera.json").write_text(json.dumps(told, ensure_ascii=False, indent=1), "utf-8")
    return frame, parts


def pack(points, faces, marks, frame, parts, folder):
    """The package asset.walk reads. vision.pack cannot be asked for it: it takes the lowest drawn pixel for the ground
    the figure stands on, and here only the head is drawn. The camera is known, so the frame is written down."""
    level, scale = frame
    crown, chin = float(points[:, 2].max()), float(points[:, 2].min())
    views, whole, ids = {}, {}, {}
    for side, seen in PACK.items():
        near = side in parcel.FACES
        foot, tall = (chin, crown - chin) if near else (0.0, crown)
        at = {"ground": SIZE / 2 + (level - foot) * scale, "top": SIZE / 2 - (crown - level) * scale}
        at |= {"middle": SIZE / 2 + (_side_middle(points) * scale if side == "faceleft" else 0), "high": tall * scale}
        picture, there, line, names = drawn(points, faces, parts, marks, VIEWS[seen], frame)
        sheet, layers = inked(picture, line), {}
        for name in names if near else ("head",):
            if near and seen == "left" and name.endswith("_R"):
                continue
            if name in ("head", "face"):
                own, body = sheet, there
            else:
                own, body = drawn(points, faces, parts, marks, VIEWS[seen], frame, name)[:2]
            if body.any():
                layers[name] = np.dstack([own, body.astype(float)])
        order = [n for n in layers if n != "face"] + [n for n in layers if n == "face"]
        place, rows, lines = folder / side, {}, {}
        place.mkdir(parents=True, exist_ok=True)
        for name in order:
            shot, square, _ = parcel.close(layers[name])
            lines[name] = ink.read(shot, square, at)
            box = parcel.placed(parcel.box(layers[name][..., 3] > 0.5), at)
            rows[name] = {"label": parcel.label(name), "group": parcel.group(name), "box_in_figure": box}
            ids.setdefault(name, len(ids) + 1)
            whole.setdefault(name, palette.read(shot))
        (place / "picture.png").write_bytes(photo.encode_png(sheet, color=True))
        (place / "lines.json").write_text(json.dumps(lines), "utf-8")
        (place / f"{side}.exr").write_bytes(sheaf.bound(sheet, there, layers, order, ids, at, side, lines=lines))
        views[side] = {"label": parcel.VIEWS[side], "by": "原画", "parts": rows, "locks": {}, "frame": at}
        views[side] |= {"picture": f"{side}/picture.png", "exr": f"{side}/{side}.exr"}
    built = cards.gathered({v: q["parts"] for v, q in views.items()})
    for name, card in built.items():
        card |= {"colours": whole[name], "seen": list(card["seen"]), "make": "", "with": ""}
    told = {"id": "head", "name": "head", "source": "", "ready": True, "redo": [], "look": [], "ids": ids}
    told |= {"views": views, "cards": built}
    (folder / "manifest.json").write_text(json.dumps(told, ensure_ascii=False, indent=1), "utf-8")
    return crown


def _side_middle(points):
    return float(points[:, 1].min() + points[:, 1].max()) / 2
