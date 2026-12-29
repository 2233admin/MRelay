# SPDX-License-Identifier: GPL-3.0-only
"""Bring a finished .pmx character into Blender and dress it in MRelay's toon materials.

blender -b --python tools/pmx_build.py -- character.pmx --save character.blend --shot front 0 --shot side 90

One object per material (the toon steps want eyes, brows and hair apart), on one armature: weights, the
normals the author drew, and expressions as shape keys with one set of sliders for the whole figure. The
rotations bones hand on to each other work; inverse kinematics, physics and bone or material morphs do not
come along, and the tool says how many there were.

A .pmx has colour pictures only, so cloth, leather and gold are told apart by colour. --pack takes a folder
with your own maps instead (its pack.json is that of lookdev.toon_pack). --flat leaves the figure as the toon
steps make it: no guess, and none of the light and tones of tools/figure_look.py.

--look plain keeps the bare pictures without light: what the author painted, to set the toon version beside.
--asset packs the pictures inside and marks the figure as an asset, for a library folder that
tools/unity_build.py --library may share.

Also runs in a Python that has the bpy module. Pictures go to a folder "shots" beside the .blend.

The file layout is PMX 2.0 by Kyokuhoku-P; the reader is our own.
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_look

SCALE = 0.08  # one MMD unit in metres
SLIDERS = "表情"
TWO_SIDED, NO_TAIL_BONE = 1, 1
# The toon steps tell a part by its name, in English or simplified Chinese. PMX files are named in Japanese or
# traditional Chinese: a word they know goes in front. The first line that fits wins.
WORDS = (
    ("金属", ("金屬", "メタル")),
    ("饰品", ("飾", "冠", "リボン", "アクセ")),
    ("眉", ("目影", "まつげ", "まゆ", "biaoq", "表情", "照れ")),
    ("眼白", ("白目", "眼白")),
    ("眼高光", ("目光", "ハイライト", "ﾊｲﾗｲﾄ")),
    ("眼角膜", ("cornea",)),
    ("眼珠", ("目", "irisring")),
    ("头发", ("髪", "髮", "後腦")),
    ("嘴", ("口", "舌", "齒", "歯")),
    ("脸", ("顏", "顔", "颜")),
    ("皮肤", ("肌", "體", "体")),
    ("衣服", ("服", "スカート", "靴下")),
)
PARTS = {
    "face": "脸",
    "skin": "皮肤",
    "hair": "头发",
    "eye": "眼珠",
    "brow": "眉",
    "cloth": "衣服",
    "metal": "金属",
}


# ---- the file


class Reader:
    def __init__(self, data):
        self.data, self.at = data, 0
        self.sizes, self.utf8 = {}, False

    def take(self, code):
        code = "<" + code
        out = struct.unpack_from(code, self.data, self.at)
        self.at += struct.calcsize(code)
        return out

    def skip(self, size):
        self.at += size

    def one(self, code):
        return self.take(code)[0]

    def text(self):
        size = self.one("i")
        if size < 0 or self.at + size > len(self.data):
            raise ValueError("PMX 文件不完整")
        raw = self.data[self.at : self.at + size]
        self.at += size
        return raw.decode("utf-8" if self.utf8 else "utf-16-le", "replace")

    def index(self, kind):
        return self.one({1: "b", 2: "h", 4: "i"}[self.sizes[kind]])


def _turned(v):
    """MMD looks along -z with y up; Blender's figures look along -y with z up."""
    return (v[0], v[2], v[1])


def read(path):
    """Points, normals, UVs, weights, triangles, materials, bones and vertex morphs, in Blender's axes."""
    r = Reader(Path(path).read_bytes())
    if r.data[:4] != b"PMX " or len(r.data) < 17:
        raise ValueError("不是 PMX 文件")
    r.at = 8
    r.skip(1)
    utf8, extra, *sizes = r.take("8B")
    r.utf8 = bool(utf8)
    r.sizes = dict(zip(("vertex", "texture", "material", "bone", "morph", "rigid"), sizes, strict=True))
    title, _, note, _ = (r.text() for _ in range(4))
    points, normals, uvs, weights = [], [], [], []
    bone = {1: "b", 2: "h", 4: "i"}[r.sizes["bone"]]
    for _ in range(r.one("i")):
        x, y, z, nx, ny, nz, u, v = r.take("8f")
        points.append((x, z, y))
        normals.append((nx, nz, ny))
        uvs.append((u, 1 - v))
        r.skip(16 * extra)
        kind = r.one("B")
        if kind == 0:
            weights.append(((r.one(bone), 1.0),))
        elif kind in (1, 3):
            a, b, w = r.take(f"2{bone}f")
            weights.append(((a, w), (b, 1 - w)))
            r.skip(36 if kind == 3 else 0)
        else:
            both = r.take(f"4{bone}4f")
            weights.append(tuple(zip(both[:4], both[4:], strict=True)))
        r.skip(4)
    count = r.one("i")
    faces = np.frombuffer(r.data, {1: "<u1", 2: "<u2", 4: "<i4"}[r.sizes["vertex"]], count, r.at)
    r.skip(count * r.sizes["vertex"])
    faces = faces.reshape(-1, 3)[:, [0, 2, 1]].astype(np.int32)  # the axes are a mirror
    pictures = [r.text() for _ in range(r.one("i"))]
    materials, start = [], 0
    for _ in range(r.one("i")):
        name, english = r.text(), r.text()
        color = r.take("4f")
        r.skip(28)
        flags = r.one("B")
        r.skip(20)
        picture = r.index("texture")
        r.index("texture")
        r.skip(1)
        r.skip(1 if r.one("B") else r.sizes["texture"])
        r.text()
        size = r.one("i") // 3
        materials.append(
            {
                "name": name or english or f"材质{len(materials)}",
                "color": color,
                "two_sided": bool(flags & TWO_SIDED),
                "picture": pictures[picture] if 0 <= picture < len(pictures) else "",
                "faces": (start, start + size),
            }
        )
        start += size
    bones, solvers = [], 0
    for _ in range(r.one("i")):
        name, english = r.text(), r.text()
        place, parent = _turned(r.take("3f")), r.index("bone")
        r.skip(4)
        flags = r.one("H")
        tail = r.index("bone") if flags & NO_TAIL_BONE else _turned(r.take("3f"))
        gives = (r.index("bone"), r.one("f")) if flags & 0x300 else None
        r.skip((12 if flags & 0x400 else 0) + (24 if flags & 0x800 else 0) + (4 if flags & 0x2000 else 0))
        if flags & 0x20:
            solvers += 1
            r.index("bone")
            r.skip(8)
            for _ in range(r.one("i")):
                r.index("bone")
                r.skip(24 if r.one("B") else 0)
        bones.append(
            {
                "name": name or english or f"骨{len(bones)}",
                "place": place,
                "parent": parent,
                "tail": tail,
                "turn": gives if flags & 0x100 else None,
            }
        )
    morphs, groups, other = {}, {}, 0
    vertex = {1: "B", 2: "H", 4: "i"}[r.sizes["vertex"]]
    for k in range(r.one("i")):
        name, english = r.text(), r.text()
        name = name or english or f"表情{k}"
        r.skip(1)
        kind, size = r.one("B"), r.one("i")
        if kind == 1:
            moved = [r.take(vertex + "3f") for _ in range(size)]
            morphs[k] = (name, {m[0]: _turned(m[1:]) for m in moved})
        elif kind in (0, 9):
            groups[k] = (name, [(r.index("morph"), r.one("f")) for _ in range(size)])
        else:
            other += 1
            each = {
                2: r.sizes["bone"] + 28,
                8: r.sizes["material"] + 113,
                10: r.sizes["rigid"] + 25,
            }.get(kind, r.sizes["vertex"] + 16)
            r.skip(each * size)
    for name, parts in groups.values():  # "smile" may be made of an eye and a mouth
        total = {}
        for part, share in parts:
            for v, move in morphs[part][1].items() if part in morphs else ():
                total[v] = tuple(a + b * share for a, b in zip(total.get(v, (0, 0, 0)), move, strict=True))
        if total:
            morphs[len(morphs) + len(groups) + 10**6] = (name, total)
    left_out = {"反向动力学": solvers, "骨骼和材质表情": other}
    if r.at + 4 <= len(r.data):  # frames, then rigid bodies
        for _ in range(r.one("i")):
            r.text(), r.text()
            r.skip(1)
            for _ in range(r.one("i")):
                r.index("morph" if r.one("B") else "bone")
        left_out["物理刚体"] = r.one("i")
    return {
        "title": title or Path(path).stem,
        "note": note,
        "points": np.array(points, np.float32).reshape(-1, 3) * SCALE,
        "normals": np.array(normals, np.float32).reshape(-1, 3),
        "uvs": np.array(uvs, np.float32).reshape(-1, 2),
        "weights": weights,
        "faces": faces,
        "materials": materials,
        "bones": bones,
        "morphs": [(n, {v: np.array(m) * SCALE for v, m in moves.items()}) for n, moves in morphs.values()],
        "left_out": {k: v for k, v in left_out.items() if v},
    }


# ---- the figure


def telling(names, asked=None):
    """What to call each material's object, so that its part can be told from the name."""
    from mrelay.lookdev import toon

    asked = asked or {}
    if unknown := set(asked) - set(names):
        raise ValueError(f"--part 写的材质不存在：{'、'.join(sorted(unknown))}。现有：{'、'.join(names)}")
    # Game files that keep the skin apart call the clothes "body".
    dressed = any(toon.detect_part(n) == "skin" and "skin" in n.lower() for n in names)
    out = []
    for name in names:
        low = name.lower()
        word = next((w for w, signs in WORDS if any(x in low for x in signs)), None)
        if name in asked:
            word = PARTS[asked[name]]
        elif dressed and "body" in low and "skin" not in low:
            word = "衣服"
        elif toon.detect_part(name) and word != "眼角膜":
            word = None
        out.append(f"{word}·{name}" if word else name)
    return out


def _open_lines(objects):
    """The line is a hull round the whole mesh. Where lace is cut out by its picture, so must the hull be."""
    from mrelay.lookdev import toon_ops

    for obj in objects:
        line = toon_ops._modifier_values(obj, toon_ops.OUTLINE)
        if "pmx_cutout" not in obj or not line:
            continue
        tree = line["Material"].node_tree
        clear = next(n for n in tree.nodes if n.type == "MIX_SHADER").inputs[0]
        picture = tree.nodes.new("ShaderNodeTexImage")
        picture.image = obj["pmx_cutout"]
        hole, both = tree.nodes.new("ShaderNodeMath"), tree.nodes.new("ShaderNodeMath")
        hole.operation, hole.inputs[1].default_value = "LESS_THAN", 0.5
        both.operation = "MAXIMUM"
        tree.links.new(picture.outputs[1], hole.inputs[0])
        tree.links.new(clear.links[0].from_socket, both.inputs[0])
        tree.links.new(hole.outputs[0], both.inputs[1])
        tree.links.new(both.outputs[0], clear)


def welded(points, normals, used):
    """For each used vertex the one that stands for it: PMX splits along UV seams, and an outline tears there.

    Only what faces the same way is joined: cloth with an inside stays two layers.
    """
    first, stands = {}, {}
    for v in used.tolist():
        place = tuple(np.round(points[v] / 1e-5).astype(np.int64).tolist())
        for other in first.setdefault(place, []):
            if normals[v] @ normals[other] > 0.3:
                stands[v] = other
                break
        else:
            first[place].append(v)
            stands[v] = v
    return stands


def _skeleton(model):
    data = bpy.data.armatures.new(model["title"])
    rig = bpy.data.objects.new(model["title"], data)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    bones, made = model["bones"], []
    for info in bones:
        bone = data.edit_bones.new(info["name"])
        bone.head = Vector(info["place"]) * SCALE
        tail = info["tail"]
        if isinstance(tail, int):
            tail = Vector(bones[tail]["place"]) * SCALE if 0 <= tail < len(bones) else bone.head
        else:
            tail = bone.head + Vector(tail) * SCALE
        bone.tail = tail if (tail - bone.head).length > 1e-3 else bone.head + Vector((0, 0, 0.02))
        made.append(bone)
    for bone, info in zip(made, bones, strict=True):
        if 0 <= info["parent"] < len(made) and made[info["parent"]] != bone:
            bone.parent = made[info["parent"]]
    names = [b.name for b in made]
    bpy.ops.object.mode_set(mode="OBJECT")
    for name, info in zip(names, bones, strict=True):
        if info["turn"] and 0 <= info["turn"][0] < len(names) and info["turn"][1]:
            source, share = info["turn"]
            rule = rig.pose.bones[name].constraints.new("COPY_ROTATION")
            rule.target, rule.subtarget = rig, names[source]
            rule.mix_mode, rule.influence = "AFTER", min(abs(share), 1.0)
            rule.target_space, rule.owner_space = "LOCAL_OWNER_ORIENT", "LOCAL"
            rule.invert_x = rule.invert_y = rule.invert_z = share < 0
    data.display_type = "STICK"
    rig.show_in_front = True
    return rig, names


def _soft(image):
    """Whether a picture has see-through places."""
    if image.channels < 4 or image.depth not in (32, 64, 128):
        return False
    pixels = np.empty(len(image.pixels), np.float32)
    image.pixels.foreach_get(pixels)
    return bool((pixels[3::4] < 0.98).mean() > 1e-4)


def _material(info, folder, name, look, images, notes, sort=False):
    mat = bpy.data.materials.new(name)
    mat.use_backface_culling = not info["two_sided"]
    tree = mat.node_tree
    shader = tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (*info["color"][:3], 1)
    shader.inputs["Alpha"].default_value = info["color"][3]
    shader.inputs["Roughness"].default_value = 0.8
    paint, clear = None, None
    file = folder / info["picture"].replace("\\", "/")
    if info["picture"]:
        if file.resolve().is_relative_to(folder.resolve()) and file.is_file():
            if file not in images:
                image = bpy.data.images.load(str(file), check_existing=True)
                images[file] = image, _soft(image)
            image, soft = images[file]
            node = tree.nodes.new("ShaderNodeTexImage")
            node.image, paint = image, node.outputs[0]
            clear = node.outputs[1] if soft else None
            tree.links.new(paint, shader.inputs["Base Color"])
            if sort:
                figure_look.feed_guess(mat, image)
            if clear:
                tree.links.new(clear, shader.inputs["Alpha"])
        else:
            notes.append(f"{info['name']} 的贴图不在文件夹里：{info['picture']}")
    if look == "plain":  # what the author painted: no light at all
        glow = tree.nodes.new("ShaderNodeEmission")
        blank = tree.nodes.new("ShaderNodeBsdfTransparent")
        mix = tree.nodes.new("ShaderNodeMixShader")
        glow.inputs[0].default_value = shader.inputs["Base Color"].default_value
        mix.inputs[0].default_value = info["color"][3]
        if paint:
            tree.links.new(paint, glow.inputs[0])
        if clear:
            tree.links.new(clear, mix.inputs[0])
        tree.links.new(blank.outputs[0], mix.inputs[1])
        tree.links.new(glow.outputs[0], mix.inputs[2])
        tree.links.new(mix.outputs[0], tree.nodes["Material Output"].inputs["Surface"])
    return mat


def _piece(model, info, mat, rig, names, shelf):
    faces = model["faces"][slice(*info["faces"])]
    used = np.unique(faces)
    stands = welded(model["points"], model["normals"], used)
    kept = sorted(set(stands.values()))
    place = {v: k for k, v in enumerate(kept)}
    at = np.full(len(model["points"]), -1, np.int32)
    at[list(stands)] = [place[v] for v in stands.values()]
    corners = at[faces]
    whole = (
        (corners[:, 0] != corners[:, 1]) & (corners[:, 1] != corners[:, 2]) & (corners[:, 0] != corners[:, 2])
    )
    corners, faces = corners[whole], faces[whole]
    if not len(corners):
        return None
    mesh = bpy.data.meshes.new(mat.name)
    mesh.from_pydata(model["points"][kept].tolist(), [], corners.tolist())
    mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", model["uvs"][faces.ravel()].ravel())
    mesh.normals_split_custom_set(model["normals"][faces.ravel()].tolist())
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(mat.name, mesh)
    shelf.objects.link(obj)
    groups = {}
    for k, v in enumerate(kept):
        total = {}
        for bone, weight in model["weights"][v]:
            if 0 <= bone < len(names) and weight > 0:
                total[bone] = total.get(bone, 0.0) + weight
        for bone, weight in total.items():
            groups.setdefault(bone, {}).setdefault(round(weight, 4), []).append(k)
    for bone, by_weight in groups.items():
        group = obj.vertex_groups.new(name=names[bone])
        for weight, points in by_weight.items():
            group.add(points, weight, "REPLACE")
    obj.parent = rig
    obj.modifiers.new("骨架", "ARMATURE").object = rig
    rest = model["points"][kept]
    for name, moves in model["morphs"]:
        here = [(place[v], m) for v, m in moves.items() if v in place]
        if not here:
            continue
        if not mesh.shape_keys:
            obj.shape_key_add(name="Basis", from_mix=False)
        shape = rest.copy()
        for k, move in here:
            shape[k] += move
        key = obj.shape_key_add(name=name, from_mix=False)
        key.points.foreach_set("co", shape.ravel())
        slider = f'["{bpy.utils.escape_identifier(name)}"]'
        if name not in rig:
            rig[name] = 0.0
            rig.id_properties_ui(name).update(min=0.0, max=1.0, description=SLIDERS)
        driver = key.driver_add("value").driver
        driver.type = "AVERAGE"
        variable = driver.variables.new()
        variable.targets[0].id, variable.targets[0].data_path = rig, slider
    return obj


def build(path, look="toon", style="pbr", outline=1.5, parts=None, pack=None, flat=False):
    """The figure in the open scene. Gives its armature, its objects and what is worth telling."""
    path = Path(path).resolve()
    try:
        model = read(path)
    except (struct.error, KeyError, IndexError) as error:
        raise ValueError(f"{path.name} 读不下去，文件可能坏了") from error
    rig, names = _skeleton(model)
    shelf = bpy.data.collections.new(model["title"])
    bpy.context.scene.collection.children.link(shelf)
    bpy.context.scene.collection.objects.unlink(rig)
    shelf.objects.link(rig)
    notes, images, objects = [], {}, []
    names_shown = [m["name"] for m in model["materials"]]
    if look == "toon":
        from mrelay.lookdev.toon import detect_part

        names_shown = telling(names_shown, parts)
    for info, shown in zip(model["materials"], names_shown, strict=True):
        if info["color"][3] <= 0:
            notes.append(f"{info['name']} 原本就是隐藏的，没有转")
            continue
        sort = look == "toon" and not flat and detect_part(shown) in (None, "cloth", "metal")
        mat = _material(info, path.parent, shown.replace(",", "_"), look, images, notes, sort)
        obj = _piece(model, info, mat, rig, names, shelf)
        if obj:
            objects.append(obj)
            image, soft = images.get(path.parent / info["picture"].replace("\\", "/"), (None, False))
            if soft:
                obj["pmx_cutout"] = image
    notes += [f"没有转：{name} {count} 个" for name, count in model["left_out"].items()]
    bpy.context.view_layer.update()
    if look == "toon":
        from mrelay.core.ops import REGISTRY

        given = {"objects": ",".join(o.name for o in objects), "style": style, "outline": outline}
        result = REGISTRY.invoke("lookdev.toon_character", given, bpy.context, actor="human")
        if not result.ok:
            raise SystemExit(f"lookdev.toon_character：{result.message}")
        _open_lines(objects)
        notes.append(result.message)
        if not flat:
            notes.append(figure_look.dress(objects, style))
        if pack:
            given = {"folder": str(Path(pack).resolve()), "objects": given["objects"]}
            packed = REGISTRY.invoke("lookdev.toon_pack", given, bpy.context, actor="human")
            if not packed.ok:
                raise SystemExit(f"lookdev.toon_pack：{packed.message}")
            notes.append(packed.message)
        notes.append("部位：" + "，".join(f"{n}={'/'.join(p)}" for n, p in result.outputs["parts"].items()))
    return rig, objects, notes


# ---- pictures


def shoot(objects, file, turn=0.0, part="body", size=(900, 1200)):
    """The figure from `turn` degrees to its left; "head" comes close to the top fifth."""
    scene = bpy.context.scene
    corners = np.array([o.matrix_world @ Vector(c) for o in objects for c in o.bound_box])
    low, high = corners.min(0), corners.max(0)
    tall = high[2] - low[2]
    middle = Vector(
        (0, float((low[1] + high[1]) / 2), float(low[2] + tall * (0.5 if part == "body" else 0.87)))
    )
    camera = scene.camera or bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    if not camera.users_scene:
        scene.collection.objects.link(camera)
    scene.camera = camera
    camera.data.lens = 85
    angle = math.radians(turn)
    way = Vector((math.sin(angle), -math.cos(angle), 0.03)).normalized()
    far = tall * (1.12 if part == "body" else 0.34) * 85 / 36
    camera.data.clip_start, camera.data.clip_end = 0.01, 100
    camera.matrix_world = (
        Matrix.Translation(middle + way * far) @ way.to_track_quat("Z", "Y").to_matrix().to_4x4()
    )
    render = scene.render
    render.engine = "BLENDER_EEVEE"
    render.resolution_x, render.resolution_y, render.resolution_percentage = *size, 100
    scene.eevee.taa_render_samples = 48
    render.image_settings.file_format = "PNG"
    render.filepath = str(file)
    bpy.ops.render.render(write_still=True)
    return file


def shelve(rig, picture, folder):
    """The whole figure as one asset, with a picture of it."""
    from unity_build import _catalog

    whole = rig.users_collection[0]
    whole.asset_mark()
    whole.asset_data.catalog_id = _catalog(folder, "角色")
    whole.asset_data.description = "只供学习；条款看原模型的说明"
    image = bpy.data.images.load(str(picture))
    image.scale(192, 256)
    pixels = np.empty(192 * 256 * 4, np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    preview = whole.preview_ensure()
    preview.image_size = (192, 256)
    preview.image_pixels_float.foreach_set(pixels)
    bpy.ops.file.pack_all()


def main():
    given = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser(prog="pmx_build.py", description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--look", choices=("toon", "plain"), default="toon")
    parser.add_argument("--style", choices=("pbr", "cel"), default="pbr")
    parser.add_argument("--outline", type=float, default=1.5, help="width in thousandths of the height")
    parser.add_argument("--pack", type=Path, help="a folder with your own maps and a pack.json")
    parser.add_argument(
        "--flat", action="store_true", help="no guessed maps, no light or tones for the style"
    )
    parser.add_argument("--save", type=Path, required=True, help="where to write the .blend")
    parser.add_argument("--shot", action="append", nargs=2, default=[], metavar=("NAME", "DEGREES"),
                        help='a picture from that side; a NAME starting with "head" comes close')  # fmt: skip
    parser.add_argument("--part", action="append", default=[], metavar="MATERIAL=PART",
                        help=f"when a name does not tell; PART is one of {', '.join(PARTS)}")  # fmt: skip
    parser.add_argument(
        "--asset", action="store_true", help="pack the pictures and mark the figure as an asset"
    )
    args = parser.parse_args(given)
    parts = dict(p.rsplit("=", 1) for p in args.part if "=" in p)
    if len(parts) != len(args.part) or set(parts.values()) - set(PARTS):
        parser.error(f"--part 写成 材质名=部位，部位是 {'、'.join(PARTS)} 之一")
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)  # leaves add-ons on
    if args.look == "toon":
        import addon_utils

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        if addon_utils.enable("mrelay", default_set=True) is None:
            raise SystemExit("MRelay 插件没有启用成功")
    else:
        bpy.context.scene.world = bpy.data.worlds.new("Plain")
        bpy.context.scene.view_settings.view_transform = "Standard"
    try:
        rig, objects, notes = build(
            args.file, args.look, args.style, args.outline, parts, args.pack, args.flat
        )
    except ValueError as error:
        raise SystemExit(str(error)) from None
    print(f"{len(objects)} 个物体，{len(rig.data.bones)} 根骨骼，{len(rig.keys())} 个表情")
    print("\n".join(notes))
    save = args.save.resolve()
    (save.parent / "shots").mkdir(parents=True, exist_ok=True)
    for name, turn in args.shot:
        part = "head" if name.startswith("head") else "body"
        print(shoot(objects, save.parent / "shots" / f"{name}_{args.look}.png", float(turn), part))
    if args.asset:
        front = save.parent / "shots" / f"{save.stem}.png"
        shelve(rig, shoot(objects, front, 25.0, "head"), save.parent)
    bpy.ops.wm.save_as_mainfile(filepath=str(save), compress=True)


if __name__ == "__main__":
    main()
