"""睫毛、双眼皮、眉、耳和口腔：按 lines.json 的描线重做，写回 doll.blend（只对旧版 doll.blend 跑一次）。

blender -b src/mrelay/character/assets/doll.blend --python research/q-face/base.py
左右两只眼取平均再镜像，因为原画左右眼高度差 4 像素，模型保持对称。
"""

import json
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import hair  # noqa: E402

MID = 269.8  # between both irises


def resample(p, n):
    p = np.asarray(p, float)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    return np.stack([np.interp(np.linspace(0, s[-1], n), s, p[:, c]) for c in (0, 1)], 1)


def part(name, a, b):
    """The stretch of a closed line that runs from the point nearest a to the one nearest b."""
    p = np.asarray(hair.LINES[name])
    i, j = (int(np.argmin(((p - q) ** 2).sum(1))) for q in (a, b))
    return p[i : j + 1] if i <= j else np.vstack([p[i:], p[: j + 1]])


def both(left, right, n):
    """Mean of her left eye and the mirrored right one, as x, z in model units."""
    right = np.asarray(right, float) * [-1, 1] + [2 * MID, 0]
    p = (resample(left, n) + resample(right, n)) / 2
    return np.stack([(p[:, 0] - MID) * 0.01, (hair.GROUND - p[:, 1]) * 0.01], 1)


old = bpy.data.objects.get("Doll.BrowLash.L")
if old is None:
    sys.exit("already rebuilt: start from the previous doll.blend")
co = np.array([v.co for v in old.data.vertices])
co = co[(co[:, 2] > 5.0)]
basis = lambda x, z: np.stack([np.ones_like(x), x, x * x, z, z * z, x * z, x**3], -1)  # noqa: E731
fit = np.linalg.lstsq(basis(co[:, 0], co[:, 2]), co[:, 1], rcond=None)[0]


def lay(p, lift):
    return np.stack([p[:, 0], basis(p[:, 0], p[:, 1]) @ fit - lift, p[:, 1]], 1)


def ribbon(top, bottom, lift, thick, rows=3):
    """Closed quad slab between two lines of equal length."""
    n = len(top)
    outer, inner = [], []
    for r in range(rows + 1):
        t = r / rows
        flat = np.asarray(top) * (1 - t) + np.asarray(bottom) * t
        puff = 0.35 * thick * np.sin(np.pi * t)
        outer.append(lay(flat, lift + puff))
        inner.append(lay(flat, lift - thick))
    verts = np.vstack(outer + inner)
    faces = [(r * n + i, (r + 1) * n + i, (r + 1) * n + i + 1, r * n + i + 1) for r in range(rows) for i in range(n - 1)]
    creases = {}
    faces = hair_close(faces, n * (rows + 1), creases)
    return verts, faces, creases


sys.path.insert(0, str(HERE.parents[1] / "src/mrelay/character"))
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("hair_mesh", HERE.parents[1] / "src/mrelay/character/hair.py")
mesh_tools = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mesh_tools)
hair_close = lambda faces, count, creases: mesh_tools.close(faces, count, creases, 0.7)  # noqa: E731


def put(name, slabs, material):
    verts, faces, creases = [], [], {}
    for v, f, c in slabs:
        base = len(verts)
        verts += [tuple(p) for p in v]
        faces += [tuple(i + base for i in q) for q in f]
        creases |= {(a + base, b + base): w for (a, b), w in c.items()}
    for side, sign in (("L", 1), ("R", -1)):
        mesh = bpy.data.meshes.new(f"{name}.{side}")
        mesh.from_pydata([(sign * x, y, z) for x, y, z in verts], [], [f if sign > 0 else f[::-1] for f in faces])
        layer = mesh.attributes.new("crease_edge", "FLOAT", "EDGE")
        for edge in mesh.edges:
            layer.data[edge.index].value = creases.get(tuple(sorted(edge.vertices)), 0.0)
        mesh.shade_smooth()
        mesh.materials.append(bpy.data.materials[material])
        obj = bpy.data.objects.new(f"{name}.{side}", mesh)
        obj.modifiers.new("Subdivision", "SUBSURF").levels = 2
        bpy.context.scene.collection.objects.link(obj)


# Lash: one slab from the inner to the outer tip, and the spike that hangs from its outer end.
top = both(part("lash.L", (360, 205), (292, 219)), part("lash.R", (180, 214), (245, 221)), 21)
low = both([*part("lash.L", (292, 219), (342, 212)), (351, 211.5), (360, 205)], [*part("lash.R", (245, 221), (198, 218)), (189, 218.5), (180, 214)], 21)[::-1]  # fmt: skip
low[0], low[-1] = top[0] - [0, 0.004], top[-1] - [0, 0.004]
spike_in = both([(342.5, 208), *part("lash.L", (342, 212), (339, 226))], [(198, 213), *part("lash.R", (198, 218), (203, 233))], 7)
spike_out = both([(353, 208), *part("lash.L", (339, 226), (350, 212))[::-1]], [(187, 214), *part("lash.R", (203, 233), (189, 219))[::-1]], 7)
spike_out[-1] = spike_in[-1] + [0.004, 0]
flicks = []
for x, z, dx in ((316, 204, 9), (328, 203, 8), (339, 204, 6)):
    a = np.array([[(x - MID) * 0.01, (hair.GROUND - z - 2) * 0.01 - 0.02]])
    way = np.array([[dx * 0.01, 0.055]])
    t = np.linspace(0, 1, 5)[:, None]
    flicks.append(ribbon(a + way * t + [0.0, 0.0], a + way * t + [[0.045, 0.0]] * (1 - t) + [0.002, 0], 0.05, 0.03, 2))
put("Doll.Lash", [ribbon(top, low, 0.045, 0.045), ribbon(spike_in, spike_out, 0.04, 0.035), *flicks], "Apricot.Umber")


def stroke(line, width):
    t = np.linspace(0, 1, len(line))[:, None]
    half = np.array([[0, 1]]) * width * (np.sin(np.pi * np.clip(t * 0.94 + 0.03, 0, 1)) ** 0.6) / 2
    return line + half, line - half


def level(name, n):
    """Mean height of a short line on both sides where both are drawn; hair hides a different stretch on each side."""
    l = np.asarray(hair.LINES[f"{name}.L"], float)
    r = (np.asarray(hair.LINES[f"{name}.R"], float) * [-1, 1] + [2 * MID, 0])[::-1]
    l, r = l[np.argsort(l[:, 0])], r[np.argsort(r[:, 0])]
    x = np.linspace(max(l[0, 0], r[0, 0]), min(l[-1, 0], r[-1, 0]), 20)
    half = float(np.mean(np.interp(x, r[:, 0], r[:, 1]) - np.interp(x, l[:, 0], l[:, 1]))) / 2
    p = np.vstack([l + [0, half], r - [0, half]])
    turn = np.polyfit(p[:, 0], p[:, 1], 3)
    x = np.linspace(p[:, 0].min(), p[:, 0].max(), n)
    return np.stack([(x + 0.5 - 270) * 0.01, (hair.GROUND - np.polyval(turn, x)) * 0.01], 1)


brow = level("brow", 13)
put("Doll.Brow", [ribbon(*stroke(brow, 0.032), 0.03, 0.03, 2)], "Apricot.Brow")
fold = level("crease", 11)
fold[:, 1] = np.maximum(fold[:, 1], np.interp(fold[:, 0], top[::-1, 0], top[::-1, 1]) + 0.035)
put("Doll.Crease", [ribbon(*stroke(fold, 0.014), 0.02, 0.025, 2)], "Apricot.Crease")
for side in "LR":
    bpy.data.objects.remove(bpy.data.objects[f"Doll.BrowLash.{side}"])

# Ears: 14 px further out in the front view, 6 px back and 4 px up in the side view.
for v in bpy.data.objects["Doll.Head"].data.vertices[384:462]:
    x, y, z = v.co
    if x > 0.86 and 4.68 < z < 5.36 and y > 0.08:
        out = min(1, (x - 0.86) / 0.08) * min(1, (y - 0.08) / 0.2)
        v.co = (x + (x - 0.86) * 1.05 * min(1, (y - 0.08) / 0.2), y + 0.06 * out, z + 0.04 * out)
# Mouth: lift it to the drawn height, cut the slit open, hang a cavity behind it and add the open shape.
RINGS = [range(611, 620), range(620, 629), range(629, 638), range(638, 647), range(647, 656)]  # outer to inner, top to bottom
head = bpy.data.objects["Doll.Head"]
work = bmesh.new()
work.from_mesh(head.data)
work.verts.ensure_lookup_table()
for ring, share in zip(RINGS, (0.35, 0.7, 1, 1, 1), strict=True):
    for i in ring:
        work.verts[i].co.z += 0.028 * share
rim = [work.verts[i] for i in RINGS[-1]]
bmesh.ops.delete(work, geom=[work.verts[i] for i in (656, 657, 658)], context="VERTS")
middle = np.array([v.co for v in rim]).mean(0)
last, bag = rim, []
skin = len(head.data.materials)
for deep, wide, tall in ((0.02, 1.0, 1.0), (0.05, 1.5, 3.0), (0.14, 2.6, 7.0), (0.24, 2.4, 6.0), (0.31, 1.2, 2.5)):
    ring = [
        work.verts.new((v.co.x * wide, v.co.y * 0.3 + middle[1] * 0.7 + deep, middle[2] + (v.co.z - middle[2]) * tall)) for v in rim
    ]
    for i in range(len(rim) - 1):
        face = work.faces.new((last[i], last[i + 1], ring[i + 1], ring[i]))
        face.smooth, face.material_index = True, skin
    last = ring
    bag.append(ring)
for i in range(4):  # close the back with quads across
    a, b, c, d = last[i], last[i + 1], last[7 - i], last[8 - i]
    if len({a, b, c, d}) == 4:
        face = work.faces.new((a, b, c, d))
    else:
        face = work.faces.new((a, b, d))
    face.smooth, face.material_index = True, skin
bmesh.ops.recalc_face_normals(work, faces=work.faces)
if sum(f.normal.y for f in work.faces if f.calc_center_median().y < -0.7) > 0:
    bmesh.ops.reverse_faces(work, faces=work.faces)
work.verts.index_update()
bag = [[v.index for v in ring] for ring in bag]
work.to_mesh(head.data)
work.free()
head.data.materials.append(bpy.data.materials["Apricot.Mouth"])

head.shape_key_add(name="Basis")
DROP = (0.012, 0.010, 0.006, -0.004, -0.030, -0.075, -0.108, -0.122, -0.126)  # rim, top center to bottom center
wide_open = head.shape_key_add(name="MouthOpen")
wide_open.value = 0
WIDE = (1.5, 1.5, 1.5, 1.5, 1.5, 1.45, 1.35, 1.25, 1.2)
moved = [*zip(RINGS, (0.10, 0.35, 0.7, 0.93, 1.0), strict=True), *zip(bag, (1.0, 0.75, 0.45, 0.2, 0.0), strict=True)]
for ring, share in moved:
    for k, i in enumerate(ring):
        v = wide_open.data[i].co  # the chin falls back below the mouth, so the lower lip follows it
        v.z += DROP[k] * share
        v.x *= 1 + (WIDE[k] - 1) * share
        v.y += 0.4 * share * max(0, -DROP[k])


def inside(name, rows, columns, shape, material):
    """A closed quad blob from a grid of points; `shape(u, w)` gives x, y, z with u around and w along."""
    verts = [shape(2 * np.pi * i / columns, r / (rows - 1)) for r in range(rows) for i in range(columns)]
    faces = [(r * columns + i, r * columns + (i + 1) % columns, (r + 1) * columns + (i + 1) % columns, (r + 1) * columns + i) for r in range(rows - 1) for i in range(columns)]  # fmt: skip
    for base, flip in ((0, True), ((rows - 1) * columns, False)):
        for i in range(columns // 2 - 1):
            q = (base + i, base + i + 1, base + columns - 2 - i, base + columns - 1 - i)
            faces.append(q[::-1] if flip else q)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.shade_smooth()
    mesh.materials.append(bpy.data.materials[material])
    obj = bpy.data.objects.new(name, mesh)
    obj.modifiers.new("Subdivision", "SUBSURF").levels = 2
    bpy.context.scene.collection.objects.link(obj)


my, mz = float(middle[1]), float(middle[2])
inside("Doll.Tongue", 6, 8, lambda u, w: (0.042 * (1 - 0.35 * w) * np.cos(u), my + 0.235 - 0.17 * w, mz - 0.045 + 0.011 * np.sin(u) - 0.008 * w), "Apricot.Mouth")
inside("Doll.Teeth", 7, 8, lambda u, w: (0.05 * np.sin((w - 0.5) * 2.4) / 0.932 + 0.004 * np.cos(u) * np.sin((w - 0.5) * 2.4), my + 0.115 - 0.045 * np.cos((w - 0.5) * 2.4) + 0.004 * np.cos(u) * -np.cos((w - 0.5) * 2.4), mz + 0.012 + 0.011 * np.sin(u)), "Apricot.Porcelain")
bpy.data.objects.remove(bpy.data.objects["Doll.Lip"])
dolls = {o for o in bpy.data.objects if o.name.startswith("Doll.")}
for o in dolls:
    o.use_fake_user = True
bpy.data.libraries.write(bpy.data.filepath, dolls, fake_user=True, compress=True)
