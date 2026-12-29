"""The baked face shadow map: it moves one way with the light, mirrors, spares the UVs and can be undone."""

import itertools
import math
import re
from pathlib import Path

import bpy
import numpy as np
import pytest

from mrelay.core.ops import REGISTRY
from mrelay.lookdev import face_sdf, toon_ops

# Bakes and renders take over a minute on a busy computer, and a timeout that goes off inside Blender crashes.
pytestmark = pytest.mark.timeout(400)


def _run(op, **params):
    result = REGISTRY.invoke(op, params, bpy.context, actor="human")
    assert result.ok, result.message
    return result


@pytest.fixture(autouse=True)
def head(enabled):
    """A round face with a small nose, ears far wider than the cheeks, and two eyes."""
    bpy.ops.wm.read_homefile(use_factory_startup=True)
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj)
    face = _ball("Face", (0, 0, 0), (0.9, 1.0, 1.0))
    for v in face.data.vertices:
        nose = math.hypot(v.co.x, v.co.z + 0.35)
        if v.co.y < 0:
            v.co.y -= 0.12 * math.exp(-((nose / 0.09) ** 2))
    for side in (-1, 1):
        eye = _ball("Eye.L" if side > 0 else "Eye.R", (side * 0.36, -0.84, 0.0), (0.16, 0.08, 0.14))
        eye.data.materials[0].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (
            0,
            0,
            1,
            1,
        )
    _run("lookdev.toon_apply", objects="Face,Eye.L,Eye.R", outline=0.0)
    _run("lookdev.toon_shadows", objects="Face", self_shadow=0.0)
    return face


def _ball(name, location, scale):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=48, location=location, rotation=(0, 0, 0))
    obj = bpy.context.object
    obj.name, obj.scale = name, scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    mat = bpy.data.materials.new(name + ".mat")
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.9, 0.6, 0.5, 1)
    obj.data.materials.append(mat)
    return obj


def _core(obj):
    return toon_ops.npr_node(obj.material_slots[0].material)


def _map(obj):
    image = _core(obj).id_data.nodes[face_sdf.NODES[1]].image
    pixels = np.array(image.pixels[:], np.float32).reshape(image.size[1], image.size[0], -1)
    return pixels[..., 0], pixels[..., 1]


def _view(degrees, tmp_path, turn=0.0):
    """The face from the front, light from this azimuth; True where it is lit. The camera follows turn."""
    scene = bpy.context.scene
    for name in ("Eye.L", "Eye.R"):  # only to be found by: the skin goes on below them
        scene.objects[name].hide_render = True
    _run("lookdev.toon_light", azimuth=math.radians(degrees), elevation=0.4)
    if scene.camera is None:
        data = bpy.data.cameras.new("cam")
        data.type, data.ortho_scale = "ORTHO", 2.2
        scene.camera = bpy.data.objects.new("cam", data)
        scene.collection.objects.link(scene.camera)
    scene.camera.location = (6 * math.sin(turn), -6 * math.cos(turn), 0)
    scene.camera.rotation_euler = (math.pi / 2, 0, turn)
    scene.render.resolution_x = scene.render.resolution_y = 128
    scene.eevee.taa_render_samples = 8
    scene.render.image_settings.file_format = "OPEN_EXR"
    path = tmp_path / f"{degrees}.exr"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(str(path))
    pixels = np.array(image.pixels[:]).reshape(128, 128, 4)
    bpy.data.images.remove(image)
    return pixels[..., 1]


def test_the_grey_is_where_the_material_turns_dark():
    assert face_sdf.fitted(np.array(0.0)) > 0.002  # lit all over by a light in front
    for share in (0.1, 0.2, 0.35, 0.5, 0.7, 0.95):
        ahead = math.cos(math.pi * share)
        round_ = 0.5 - 0.5 * ahead
        low, high = max(2 * round_ - 1, 0), min(2 * round_, 1)
        t = np.clip((face_sdf.fitted(np.array(share)) - low) / (high - low), 0, 1)
        assert t * t * (3 - 2 * t) + 0.5 * max(ahead, 0) == pytest.approx(0.5, abs=1e-6)


def test_shadow_grows_steadily_and_mirrors(head, tmp_path):
    found = _run("lookdev.toon_face_sdf", objects="Face").outputs["faces"][0]["found"]
    assert found["ny"] == pytest.approx(0.33, abs=0.03) and found["eye_src"] == "eyes"
    right, left = _map(head)
    assert np.abs(right - left[:, ::-1]).max() < 1e-3
    disc = np.hypot(*np.meshgrid(np.linspace(-1.1, 1.1, 128) / 0.8, np.linspace(-1.1, 1.1, 128))) < 0.95
    seen = {a: _view(a, tmp_path) for a in (0, 20, 45, 70, 95, 125, 160, -45)}
    bright = seen[0][disc].mean()
    lit = {a: s > bright * 0.75 for a, s in seen.items()}
    shares = [lit[a][disc].mean() for a in (0, 20, 45, 70, 95, 125, 160)]
    assert shares[0] > 0.99 and shares[-1] < 0.15
    assert all(a > b for a, b in itertools.pairwise(shares)), shares
    for a, b in ((20, 45), (45, 70), (70, 95), (95, 125)):  # what went dark stays dark
        assert (lit[b] & ~lit[a] & disc).mean() < 0.004
    assert (lit[45] != lit[-45][:, ::-1])[disc].mean() < 0.02


def test_the_shade_turns_with_the_head(head, tmp_path):
    _run("lookdev.toon_face_sdf", objects="Face")
    before = _view(50, tmp_path)
    head.rotation_euler.z = math.radians(40)
    after = _view(90, tmp_path, turn=math.radians(40))
    skin = np.s_[20:108, 30:98]
    assert np.abs(before - after)[skin].mean() < 0.02


def test_parts_can_be_left_out(head):
    plain = {}
    off = {"triangle": 0.0, "nose": 0.0, "lip": 0.0}
    for name in ("none", *off):
        given = off | ({name: 1.0} if name in off else {})
        _run("lookdev.toon_face_sdf", objects="Face", resolution="512", supersample="1", **given)
        plain[name] = _map(head)[0].copy()
    rows = {}
    for name in off:
        change = plain[name] - plain["none"]
        assert np.abs(change).max() > 0.02, name
        rows[name] = np.average(np.arange(512), weights=np.abs(change).sum(axis=1))
    assert (plain["triangle"] >= plain["none"] - 1e-3).all() and (plain["lip"] <= plain["none"] + 1e-3).all()
    assert rows["lip"] < rows["nose"] < rows["triangle"]


def test_uvs_stay_and_everything_goes_away_again(head, tmp_path):
    mesh, core = head.data, _core(head)

    def state():
        layers = [
            (u.name, u.active, u.active_render, [round(x, 6) for p in u.uv for x in p.vector])
            for u in mesh.uv_layers
        ]
        nodes = sorted(n.name for n in core.id_data.nodes)
        return layers, nodes, len(core.id_data.links), len(bpy.data.images)

    before = state()
    _run("lookdev.toon_face_sdf", objects="Face", format="exr")
    _run("lookdev.toon_face_sdf", objects="Face")  # again: refreshed, not stacked
    layers = state()[0]
    assert len(layers) == 2 and layers[0] == before[0][0] and len(bpy.data.images) == before[3] + 1
    _view(30, tmp_path)
    _run("lookdev.toon_face_sdf", objects="Face", remove=True)
    assert state()[:3] == before[:3] and core.inputs["Face Map Use"].default_value == 0
    _run("lookdev.toon_face_sdf", objects="Face")
    _run("lookdev.toon_remove")
    assert [u.name for u in mesh.uv_layers] == ["UVMap"] and face_sdf.OWN_UV not in mesh


def test_on_the_uvs_the_face_has(head):
    stores = ("scenes", "objects", "meshes", "materials", "images")
    cards = bpy.context.preferences.addons["cycles"].preferences
    before = [len(getattr(bpy.data, s)) for s in stores], cards.compute_device_type
    _run("lookdev.toon_face_sdf", objects="Face", uv="original", format="exr", resolution="512")
    counts = [len(getattr(bpy.data, s)) for s in stores]
    counts[-1] -= 1  # the picture itself
    assert (counts, cards.compute_device_type) == before
    assert len(head.data.uv_layers) == 1
    image = _core(head).id_data.nodes[face_sdf.NODES[1]].image
    assert image.is_float and image.filepath.endswith(".exr")
    # Read back through the UVs it says the same as the picture on a layer of its own.
    uv = np.array([p.vector[:] for p in head.data.uv_layers[0].uv])
    at = np.clip((uv * 512).astype(int), 0, 511)
    loops = np.array([lp.vertex_index for lp in head.data.loops])
    points = np.array([v.co[:] for v in head.data.vertices])[loops]
    ahead = (points[:, 1] < -0.6) & (np.abs(points[:, 2]) < 0.8)
    there = _map(head)[0][at[:, 1], at[:, 0]][ahead]
    _run("lookdev.toon_face_sdf", objects="Face", resolution="512")
    uv = np.array([p.vector[:] for p in head.data.uv_layers[face_sdf.LAYER].uv])
    at = np.clip((uv * 512).astype(int), 0, 511)
    assert np.abs(there - _map(head)[0][at[:, 1], at[:, 0]][ahead]).mean() < 0.02


def test_the_one_step_look_bakes_a_face_that_has_no_map(head, tmp_path):
    done = _run("lookdev.toon_character").outputs
    assert face_sdf.is_hooked(_core(head).id_data) and any("阴影图" in d for d in done["done"])
    own = bpy.data.images.new("own", 8, 8)
    own.filepath_raw, own.file_format = str(tmp_path / "own.png"), "PNG"
    own.save()
    _run("lookdev.toon_maps", objects="Face", face_map=str(tmp_path / "own.png"))
    assert not face_sdf.is_hooked(_core(head).id_data) and len(head.data.uv_layers) == 1
    _run("lookdev.toon_character")
    assert not face_sdf.is_hooked(_core(head).id_data)
    _core(head).inputs["Face Map Mirrored"].default_value = 1.0  # that map was drawn for the other side
    _run("lookdev.toon_face_sdf", objects="Face")
    assert _core(head).inputs["Face Map Mirrored"].default_value == 0.0


def test_half_a_face_is_refused_before_anything_changes(head):
    head.modifiers.new("half", "MIRROR")
    result = REGISTRY.invoke("lookdev.toon_face_sdf", {"objects": "Face"}, bpy.context, actor="human")
    assert not result.ok and "镜像" in result.message and len(head.data.uv_layers) == 1


def test_a_small_part_named_like_a_face_is_not_taken_for_it(head, tmp_path):
    """Teeth and lashes often carry the word, and may come first in the scene."""
    teeth = _ball("Face.Aaa", (0, -0.5, -0.5), (0.2, 0.1, 0.1))
    assert toon_ops._face(bpy.context.scene, [teeth, head]) == head
    home = head.users_collection[0]
    home.objects.unlink(head)
    home.objects.link(head)  # now the last one
    _run("lookdev.toon_apply", objects="Face.Aaa", part="face", outline=0.0)
    assert _run("lookdev.toon_through", objects="Eye.L,Eye.R").outputs["face"] == "Face"
    own = bpy.data.images.new("own", 8, 8)
    own.filepath_raw, own.file_format = str(tmp_path / "own.png"), "PNG"
    own.save()
    _run("lookdev.toon_maps", objects="Face", face_map=str(tmp_path / "own.png"))
    _run("lookdev.toon_character")
    assert not face_sdf.is_hooked(_core(head).id_data)


def test_ambient_leaves_no_change_waiting(head):
    """Reading a mesh while changes wait crashed the next render of a large character."""
    _run("lookdev.toon_ambient")
    late = []

    def note(scene, graph):
        late.extend(u.id.name for u in graph.updates)

    bpy.app.handlers.depsgraph_update_post.append(note)
    try:
        bpy.context.view_layer.update()
    finally:
        bpy.app.handlers.depsgraph_update_post.remove(note)
    assert not late


@pytest.mark.parametrize("mapped", ["Face", "Face.Two"])
def test_each_face_is_asked_for_its_own_map(head, tmp_path, mapped):
    """One face with a map of the user's keeps it, and the other still gets one."""
    two = head.copy()
    two.name, two.data, two.location.x = "Face.Two", head.data.copy(), 4.0
    two.data.materials[0] = head.data.materials[0].copy()
    head.users_collection[0].objects.link(two)
    bpy.context.view_layer.update()
    own = bpy.data.images.new("own", 8, 8)
    own.filepath_raw, own.file_format = str(tmp_path / "own.png"), "PNG"
    own.save()
    _run("lookdev.toon_maps", objects=mapped, face_map=str(tmp_path / "own.png"))
    _run("lookdev.toon_character")
    hooked = {o.name for o in (head, two) if face_sdf.is_hooked(_core(o).id_data)}
    assert hooked == {"Face", "Face.Two"} - {mapped}


def test_a_second_piece_on_the_same_uvs_is_refused(head):
    chin = _ball("Face.Chin", (0, -0.5, -0.6), (0.2, 0.1, 0.1))
    _run("lookdev.toon_apply", objects="Face.Chin", part="face", outline=0.0)
    given = {"objects": "Face,Face.Chin", "uv": "original", "resolution": "512", "supersample": "1"}
    result = REGISTRY.invoke("lookdev.toon_face_sdf", given, bpy.context, actor="human")
    assert not result.ok and "重叠" in result.message
    for obj, low in ((head, 0.0), (chin, 0.5)):  # side by side, touching
        for spot in obj.data.uv_layers[0].uv:
            spot.vector.x = low + spot.vector.x / 2
    result = REGISTRY.invoke("lookdev.toon_face_sdf", given, bpy.context, actor="human")
    assert result.ok and len(result.outputs["faces"][0]["objects"]) == 2, result.message


def test_vertices_are_read_from_a_copy_alone(head):
    """Read from the mesh itself, a later render of a large character crashes; no small scene shows it."""
    before = len(bpy.data.meshes)
    want = np.array([v.co[:] for v in head.data.vertices])
    assert np.abs(face_sdf.vertices(head.data) - want).max() < 1e-6 and len(bpy.data.meshes) == before
    for module in (toon_ops, face_sdf):
        source = Path(module.__file__).read_text(encoding="utf-8")
        reads = re.findall(r'(\w+)\.vertices(?:\[[^\]]*\]\.co|\.foreach_get\("co")', source)
        assert set(reads) <= {"copy"}, f"{module.__name__}: use face_sdf.vertices(mesh)"
