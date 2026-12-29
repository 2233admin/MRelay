# SPDX-License-Identifier: GPL-3.0-only
"""Stand characters from tools/pmx_build.py in a scene from tools/unity_build.py, in that scene's light.

blender -b --python tools/scene_cast.py -- scene_toon.blend --cast figure.blend 1.5,2 30 --save cast.blend \
    --shot near 4,-3,1.5 1.5,2,1.2

--cast takes a file, x,y[,z] and degrees (0 looks along -Y, 90 along +X) and may come several times. Without z
the floor is found by looking down from the height of a room. The figure then
- takes its shade from the scene's baked light, where it stands and the way each part faces;
- has a key light of its own: the colour and strength of the light at that spot, on nobody else, and not
  stopped by the roof. Shines and eyes go by its strength;
- is lit by the lamps whose range it stands in, as the furniture is;
- darkens the floor under its feet.

Move a figure and its shade follows; the key light and the choice of lamps are made once, so cast it again.
A shot is graded with the scene's own colour table and goes to the scene's folder "shots".
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unity_build

SHADE = "场景的光"
UNDER = "脚下阴影"
CALM = {"skin": 0.5, "face": 0.5}  # how much of the light's colour skin loses: all of it looks ill
ASIDE = (-62, -49, -36, -23, 23, 36, 49, 62)  # never straight ahead: that leaves no shade to draw
LIFT = 0.4  # the eye gets used to a dim room: a tenth of the light shows as 0.4
DIMMEST = 0.35  # in the darkest corner a figure can still be read
BOUNCE = 0.2  # what floor and walls throw back into the shade, of the key light
# Drawn on at full strength whatever the key light is, or mixed towards the bare paint.
SHINES = ("Rim", "Hair Ring", "Edge Light", "Strand Shine", "Edge Glow", "Scatter")


# ---- the light of a place


class Baked:
    """The scene's baked light, read as its nodes do."""

    def __init__(self, file):
        data = np.load(file)
        self.light, self.start, self.inverse = data["light"], data["start"], data["inverse"]
        self.gain = float(data["gain"])

    def at(self, place, facing):
        """Red, green and blue at a place of Blender's world, for a surface facing that way."""
        unity = np.array((-place[0], place[2], -place[1]))
        n = np.array((-facing[0], facing[2], -facing[1]))
        size = np.array(self.light.shape[3:0:-1])
        spot = np.clip((unity - self.start) * self.inverse, 0, 1) * size - 0.5
        low = np.floor(spot).astype(int)
        part = spot - low
        cell = np.zeros((3, 4))
        for corner in np.ndindex(2, 2, 2):
            x, y, z = np.clip(low + corner, 0, size - 1)
            share = np.prod(np.where(corner, part, 1 - part))
            cell += self.light[:, z, y, x].astype(float) * share
        return np.maximum(cell[:, :3] @ n + cell[:, 3], 0) * self.gain


def lamp_light(lamps, place, facing):
    """What the scene's lamps put on a surface there, walls in between not asked. 1 shows paint as it is."""
    total = np.zeros(3)
    for lamp in lamps:
        toward = np.asarray(lamp["place"], float) - place
        far = max(float(np.linalg.norm(toward)), 0.3)
        toward /= far
        if lamp["reach"] and far > lamp["reach"]:
            continue
        if lamp["type"] == "spot":
            aim = np.asarray(lamp["aim"], float)
            if -toward @ aim / np.linalg.norm(aim) < math.cos(min(lamp["angle"], math.pi) / 2):
                continue
        falls = max(float(toward @ np.asarray(facing)), 0.0) * lamp["watts"] / (4 * math.pi**2 * far**2)
        total += np.asarray(lamp["color"][:3], float) * falls
    return total


def _open(place, lamp):
    """Whether nothing solid stands between a place and a lamp. The lamp's own shade does not count."""
    scene, graph = bpy.context.scene, bpy.context.evaluated_depsgraph_get()
    start, end = Vector(place), Vector(lamp["place"])
    for _ in range(12):
        way = end - start
        if way.length < 0.4:
            return True
        hit, spot, _, _, obj, _ = scene.ray_cast(graph, start, way.normalized(), distance=way.length - 0.4)
        if not hit:
            return True
        if obj.get("unity_kind") == "surface" and obj.visible_shadow:
            return False
        start = spot + way.normalized() * 1e-3
    return True


def key_light(light, front):
    """Direction and colour of the key light, its strength in the colour: toon paint asks for nothing else.

    It takes the colour of the strongest light from any side or above, but it never stands behind the figure.
    """
    front = Vector((front[0], front[1], 0)).normalized()
    weight = np.array((0.2126, 0.7152, 0.0722))
    ways = [Quaternion((0, 0, 1), math.radians(a)) @ front for a in ASIDE]
    ways = [(way + Vector((0, 0, 0.6))).normalized() for way in ways]
    # In even light the classic place, 49 degrees aside, wins.
    liking = [1 - 0.15 * abs(abs(a) - 49) / 39 for a in ASIDE]
    best = int(np.argmax([(light(w) @ weight + 1e-6) * k for w, k in zip(ways, liking, strict=True)]))
    round_ = [Quaternion((0, 0, 1), math.radians(a)) @ front for a in range(0, 360, 30)]
    round_ = [(w + Vector((0, 0, z))).normalized() for w in round_ for z in (0.0, 0.6, 1.7)]
    seen = max((light(w) for w in [*ways, *round_, Vector((0, 0, 1))]), key=lambda c: c @ weight)
    level = float(seen @ weight)
    hue = seen / seen.max() if level > 1e-6 else np.ones(3)
    return ways[best], (0.2 + 0.8 * hue) * min(max(level**LIFT, DIMMEST), 1.0)


# ---- one figure


def _floor(x, y, top=2.5):
    """The highest floor below head height."""
    scene, graph = bpy.context.scene, bpy.context.evaluated_depsgraph_get()
    start = Vector((x, y, top))
    for _ in range(12):
        hit, place, normal, _, obj, _ = scene.ray_cast(graph, start, (0, 0, -1))
        if not hit:
            break
        if obj.get("unity_kind") == "surface" and abs(normal.z) > 0.5:
            return place.z
        start = place - Vector((0, 0, 1e-3))
    raise SystemExit(f"{x},{y} 下面没有地面，请写成 x,y,z")


def _shade(mat, baked, front, key):
    """Everything in a toon material that does not ask the lamps is put in the light of the place.

    The shade asks the scene's baked light and what the key light throws back; drawn shines and paint that
    is never shaded, as eyes are, go by the strength of the key light.
    """
    core = unity_build._core(mat)
    if core is None:
        return
    tree, socket = mat.node_tree, core.inputs["World Color"]
    n = unity_build.Nodes(tree)
    node = tree.nodes.new("ShaderNodeGroup")
    node.node_tree, node.name, node.label = baked, SHADE, SHADE
    part = mat.get(_part_key(), "")
    if part == "face":  # one light for the whole face, or it draws every bump
        node.inputs[0].default_value = front
    else:
        n.feed(n.new("ShaderNodeNewGeometry", out=1), node.inputs[0])
    light = node.outputs[0]
    if part in CALM:
        hue = tree.nodes.new("ShaderNodeHueSaturation")
        hue.inputs["Saturation"].default_value = 1 - CALM[part]
        tree.links.new(light, hue.inputs["Color"])
        light = hue.outputs[0]
    tree.links.new(n.vector("ADD", light, tuple(BOUNCE * key)), socket)
    core.inputs["World Tint"].default_value = 1.0
    strength = float(key.max())
    for name in SHINES:
        if name in core.inputs and not core.inputs[name].is_linked:
            core.inputs[name].default_value *= strength
    share = np.ones(3)
    if core.inputs["Flat"].default_value > 0.5:
        share = 0.3 * strength + 0.7 * key
    elif part in CALM:  # firelight suits skin; under green or blue light it keeps its red
        share[0] = strength / key[0]
    if (share != 1).any():
        paint = core.inputs["Base Color"]
        given = paint.links[0].from_socket if paint.is_linked else tuple(paint.default_value)[:3]
        tree.links.new(n.vector("MULTIPLY", given, tuple(share)), paint)


def _part_key():
    from mrelay.lookdev import toon_ops

    return toon_ops.PART


def _read_lamps(folder):
    file = folder / "scene.json"
    return json.loads(file.read_text(encoding="utf-8"))["lights"] if file.exists() else []


def _inside(lamp, place):
    return "box" not in lamp or unity_build.reached(
        np.asarray(lamp["box"]), np.array([place]) - np.asarray(lamp["place"])
    )


def _lamps(objects, lamps):
    """The lamps that reach the figure light it: their lists know only the furniture."""
    corners = np.array([o.matrix_world @ Vector(c) for o in objects for c in o.bound_box])
    count = 0
    for number, lamp in enumerate(lamps):
        shelf = bpy.data.collections.get(f"Lit by {number}")
        if shelf and unity_build.reached(np.asarray(lamp["box"]), corners - np.asarray(lamp["place"])):
            count += 1
            for obj in objects:
                shelf.objects.link(obj)
    return count


def _under(rig, objects, floor, shelf):
    """Soft dark on the floor: baked light knows nothing of who stands in it."""
    corners = np.array([o.matrix_world @ Vector(c) for o in objects for c in o.bound_box])
    tall = corners[:, 2].max() - corners[:, 2].min()
    mat = bpy.data.materials.get(UNDER)
    if mat is None:
        mat = bpy.data.materials.new(UNDER)
        mat.surface_render_method = "BLENDED"
        tree = mat.node_tree
        tree.nodes.clear()
        n = unity_build.Nodes(tree)
        far = n.new("ShaderNodeTexCoord", out=0)
        far = n.vector("MULTIPLY_ADD", far, (2, 2, 0), (-1, -1, 0))
        x, y, _ = n.split(far)
        far = n.math("SQRT", n.math("ADD", n.math("MULTIPLY", x, x), n.math("MULTIPLY", y, y)))
        near = n.math("MAXIMUM", n.math("SUBTRACT", 1.0, far), 0.0)
        left = n.math("SUBTRACT", 1.0, n.math("MULTIPLY", n.math("POWER", near, 1.5), 0.75))
        clear = tree.nodes.new("ShaderNodeBsdfTransparent")
        color = tree.nodes.new("ShaderNodeCombineColor")
        for k in range(3):
            n.feed(left, color.inputs[k])
        tree.links.new(color.outputs[0], clear.inputs[0])
        out = tree.nodes.new("ShaderNodeOutputMaterial")
        tree.links.new(clear.outputs[0], out.inputs["Surface"])
    points = [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)]
    mesh = bpy.data.meshes.new(UNDER)
    mesh.from_pydata(points, [], [(0, 1, 2, 3)])
    mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", [0, 0, 1, 0, 1, 1, 0, 1])
    mesh.materials.append(mat)
    disc = bpy.data.objects.new(UNDER, mesh)
    disc.visible_shadow = False
    shelf.objects.link(disc)
    place = rig.matrix_world.translation
    disc.matrix_world = Matrix.LocRotScale(
        (place.x, place.y, floor + 0.006), None, (tall * 0.25, tall * 0.25, 1)
    )


def cast(file, spot, turn, folder):
    """The figure of a .blend, standing in the open scene. Gives its collection and what was found."""
    with bpy.data.libraries.load(str(file)) as (there, here):
        here.collections = [c for c in there.collections if not c.startswith(("RigidBody", "MRelay"))][:1]
    if not here.collections:
        raise SystemExit(f"{file} 里没有角色")
    shelf = here.collections[0]
    rig = next((o for o in shelf.objects if o.type == "ARMATURE"), None)
    if rig is None:
        raise SystemExit(f"{file} 不是 pmx_build.py 出的角色")
    scene = bpy.context.scene
    scene.collection.children.link(shelf)
    objects = [o for o in shelf.objects if o.type == "MESH"]
    floor = spot[2] if len(spot) > 2 else _floor(*spot[:2])
    rig.matrix_world = Matrix.LocRotScale(
        (spot[0], spot[1], floor), Quaternion((0, 0, 1), math.radians(turn)), None
    )
    bpy.context.view_layer.update()
    front = rig.matrix_world.to_3x3() @ Vector((0, -1, 0))
    chest = rig.matrix_world @ Vector((0, 0, 1.2))

    baked = bpy.data.node_groups.get(unity_build.BAKED)
    grid = folder / "baked.npz"
    grid = Baked(grid) if grid.exists() else None
    lamps = _read_lamps(folder)
    spots = [rig.matrix_world @ Vector((0, 0, z)) for z in (0.7, 1.2, 1.5)]
    reach = [[lamp for lamp in lamps if _inside(lamp, spot_) and _open(spot_, lamp)] for spot_ in spots]

    def light(facing):
        still = grid.at(chest, facing) if grid else np.full(3, 0.5)
        fresh = [lamp_light(r, np.array(p), np.array(facing)) for r, p in zip(reach, spots, strict=True)]
        return still + np.mean(fresh, axis=0)

    way, color = key_light(light, front)
    if baked:
        for mat in {s.material for o in objects for s in o.material_slots if s.material}:
            _shade(mat, baked, front, color)

    # The key light came along with the materials that ask for it, but stands in no scene yet.
    suns = _suns(objects)
    for sun in suns:
        if not sun.users_scene:
            shelf.objects.link(sun)
        sun.hide_render = sun.hide_viewport = False
        sun.matrix_world = way.to_track_quat("Z", "Y").to_matrix().to_4x4()
        sun.location = chest + way * 3
        sun.data.color, sun.data.energy = color, math.pi
        own = bpy.data.collections.new(f"{shelf.name} 的光")
        for obj in objects:
            own.objects.link(obj)
        sun.light_linking.receiver_collection = own
        sun.light_linking.blocker_collection = own
    count = _lamps(objects, lamps)
    _under(rig, objects, floor, shelf)
    bpy.context.view_layer.update()
    return shelf, {"floor": floor, "color": color, "lamps": count, "suns": len(suns)}


def _suns(objects):
    """The lights the materials' node trees are driven by."""
    out, seen = set(), set()

    def walk(tree):
        if tree is None or tree in seen:
            return
        seen.add(tree)
        for curve in tree.animation_data.drivers if tree.animation_data else ():
            for variable in curve.driver.variables:
                for target in variable.targets:
                    if isinstance(target.id, bpy.types.Object) and target.id.type == "LIGHT":
                        out.add(target.id)
        for node in tree.nodes:
            if node.type == "GROUP":
                walk(node.node_tree)

    for obj in objects:
        for slot in obj.material_slots:
            if slot.material:
                walk(slot.material.node_tree)
    return out


def main():
    given = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    place = lambda text: tuple(float(v) for v in text.split(","))  # noqa: E731
    parser = argparse.ArgumentParser(prog="scene_cast.py", description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument(
        "--cast", action="append", nargs=3, required=True, metavar=("FILE", "PLACE", "DEGREES")
    )
    parser.add_argument(
        "--save", type=Path, required=True, help="where to write the .blend; not over the scene"
    )
    parser.add_argument("--shot", action="append", nargs=3, default=[], metavar=("NAME", "EYE", "TARGET"))
    parser.add_argument("--lens", type=float, default=35.0)
    args = parser.parse_args(given)
    if args.save.resolve() == args.scene.resolve():
        parser.error("--save 不能盖掉原来的场景")
    import addon_utils

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    if addon_utils.enable("mrelay", default_set=True) is None:
        raise SystemExit("MRelay 插件没有启用成功")
    folder = args.scene.resolve().parent
    bpy.ops.wm.open_mainfile(filepath=str(args.scene.resolve()), use_scripts=False)
    for file, spot, turn in args.cast:
        shelf, found = cast(Path(file).resolve(), place(spot), float(turn), folder)
        tint = "/".join(f"{c:.2f}" for c in found["color"])
        key = f"主光 {tint}"
        print(f"{shelf.name}：地面 {found['floor']:.2f}，{key}，{found['lamps']} 盏场景灯照到")
    bpy.ops.wm.save_as_mainfile(filepath=str(args.save.resolve()), compress=True)
    for name, eye, target in args.shot:
        print(unity_build.shoot(folder, name, place(eye), place(target), args.lens, fine=True))


if __name__ == "__main__":
    main()
