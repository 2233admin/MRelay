"""Toon looks in the asset library: stored whole, taken out in another file, never written over unasked."""

import json
import math
import shutil

import bpy
import numpy as np
import pytest

from mrelay.core.ops import REGISTRY
from mrelay.lookdev import face_sdf, film_ops, shelf, shelf_ops, toon_nodes, toon_ops
from mrelay.project import catalogs


def _run(op, **params):
    result = REGISTRY.invoke(op, params, bpy.context, actor="human")
    assert result.ok, result.message
    return result


def _refused(op, **params):
    result = REGISTRY.invoke(op, params, bpy.context, actor="human")
    assert not result.ok
    return result.message


def _empty():
    bpy.ops.wm.read_homefile(use_factory_startup=True)
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj)


@pytest.fixture(scope="module")
def begun(enabled, tmp_path_factory):
    """A lit file that has the toon node groups already: building them takes seconds."""
    _empty()
    toon_ops._ensure_light(bpy.context)
    toon_nodes.core_group().use_fake_user = True
    path = tmp_path_factory.mktemp("begun") / "begun.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(path), copy=True)
    return path


@pytest.fixture(autouse=True)
def base(begun, tmp_path):
    """Looks are made in the begun file; the tests take them out in an empty one."""
    bpy.ops.wm.open_mainfile(filepath=str(begun))
    known = bpy.context.preferences.filepaths.asset_libraries
    others = [lib for lib in known if lib.enabled]
    for lib in others:
        lib.enabled = False
    folder = tmp_path / "库"
    mine = known.new(name="测试库", directory=str(folder))
    yield folder
    known.remove(mine)
    for lib in others:
        lib.enabled = True


@pytest.fixture
def no_preview(monkeypatch):
    """For tests that do not look at the preview: its shaders take seconds to build."""
    monkeypatch.setattr(shelf_ops, "_shoot", lambda *_: np.zeros((8, 8, 4), np.float32))


def _picture(path, seed=0):
    """Coarse squares, so a lost or wrong picture shows in the render."""
    colors = np.random.default_rng(seed).uniform(0.1, 0.9, (8, 8, 3)).repeat(8, 0).repeat(8, 1)
    image = bpy.data.images.new(path.stem, 64, 64)
    image.pixels.foreach_set(np.dstack([colors, np.ones((64, 64))]).astype(np.float32).ravel())
    image.filepath_raw, image.file_format = str(path), "PNG"
    image.save()
    bpy.data.images.remove(image)
    return path


def _ball(name, picture=None, x=0.0):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, location=(x, 0, 0))
    obj = bpy.context.object
    obj.name = name
    bpy.ops.object.shade_smooth()
    mat = bpy.data.materials.new(name + ".mat")
    obj.data.materials.append(mat)
    if picture:
        node = mat.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(picture))
        surface = mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"]
        mat.node_tree.links.new(node.outputs["Color"], surface)
    return obj


def _render(path, size=96):
    scene = bpy.context.scene
    data = bpy.data.cameras.new("cam")
    data.type, data.ortho_scale = "ORTHO", 2.4
    cam = bpy.data.objects.new("cam", data)
    cam.location, cam.rotation_euler = (0, -6, 0), (math.pi / 2, 0, 0)
    scene.collection.objects.link(cam)
    scene.camera = cam
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(cam)
    return shelf.read_picture(path)[..., :3]


def _core(name, slot=0):
    return toon_ops.npr_node(bpy.data.objects[name].material_slots[slot].material).inputs


def _same(a, b):
    assert a.std() > 0.02, "nothing to compare"
    assert np.abs(a - b).mean() < 0.004


def test_a_material_looks_the_same_in_an_empty_file_without_its_picture_on_disk(base, tmp_path):
    picture = _picture(tmp_path / "coat.png")
    _ball("Coat", picture)
    _run("lookdev.toon_apply", objects="Coat", outline=20.0)
    _run("lookdev.toon_light", azimuth=-0.6, elevation=0.4, color="#FFD8B0")
    _core("Coat")["Threshold"].default_value = 0.35
    before = _render(tmp_path / "before.png")
    image = next(i for i in bpy.data.images if i.filepath == str(picture))
    mats, sun = set(bpy.data.materials.keys()), bpy.data.objects[toon_ops.SUN]
    count = {k: len(getattr(bpy.data, k)) for k in ("objects", "meshes", "images", "node_groups", "scenes")}
    stored = _run("lookdev.toon_store", name="大衣", objects="Coat").outputs["assets"][0]

    # The scene it was tuned in is as it was.
    assert stored["pictures"] == 1 and stored["part"] == "cloth"
    assert image.packed_file is None
    assert set(bpy.data.materials.keys()) == mats
    assert {k: len(getattr(bpy.data, k)) for k in count} == count
    assert shelf.sun_of(bpy.data.node_groups[toon_nodes.LIGHT]) == sun
    _same(before, _render(tmp_path / "still.png"))

    picture.unlink()
    _empty()
    _ball("Jacket")
    _run("lookdev.toon_take", asset="大衣", objects="Jacket")
    mat = bpy.data.objects["Jacket"].material_slots[0].material
    assert mat.asset_data is None and mat[toon_ops.SOURCE].name == "Jacket.mat"
    assert _core("Jacket")["Base Color"].links[0].from_node.image.packed_file
    _same(before, _render(tmp_path / "after.png"))
    _run("lookdev.toon_remove")
    assert bpy.data.objects["Jacket"].material_slots[0].material.name == "Jacket.mat"


def test_the_file_is_an_asset_blender_shows_by_itself(base):
    _ball("Hair")
    _run("lookdev.toon_apply", objects="Hair")
    path = _run("lookdev.toon_store", name="粉发").outputs["assets"][0]["file"]
    with bpy.data.libraries.load(path, assets_only=True) as (inside, here):
        assert inside.materials == ["粉发"]
        assert not inside.objects
        here.materials = inside.materials
    mat = here.materials[0]
    assert mat.asset_data.catalog_id == catalogs.read(base)["MRelay/材质/头发"]
    assert {"MRelay", "hair", "cel"} <= set(mat.asset_data.tags.keys())
    assert min(mat.preview.image_size) == 256
    pixels = np.array(mat.preview.image_pixels_float[:])
    assert pixels.std() > 0.05


def test_a_taken_name_stops_and_nothing_is_written(no_preview, base):
    _ball("Coat")
    _ball("Gold metal", x=3)
    _run("lookdev.toon_apply", objects="Coat,Gold metal")
    path = _run("lookdev.toon_store", name="金", objects="Gold metal").outputs["assets"][0]["file"]
    with open(path, "rb") as file:
        before = file.read()
    # Even for another part, and for a batch where only one name is taken.
    assert "已有" in _refused("lookdev.toon_store", name="金", objects="Coat")
    _run("lookdev.toon_store", objects="Coat")
    assert "Coat.mat" in _refused("lookdev.toon_store", objects="Gold metal,Coat")
    with open(path, "rb") as file:
        assert file.read() == before
    assert sorted(shelf.files(base, "material")) == ["Coat.mat", "金"]

    again = _run("lookdev.toon_store", name="金", objects="Gold metal", conflict="rename").outputs["assets"][
        0
    ]
    assert again["name"] == "金 2"
    _run("lookdev.toon_store", name="金", objects="Gold metal", conflict="replace")
    with open(path + "1", "rb") as file:
        assert file.read() == before
    assert not list(base.rglob("*.new")) and not (base / ".library.lock").exists()


def test_a_missing_picture_is_said_before_anything_is_stored(no_preview, base, tmp_path):
    picture = _picture(tmp_path / "lost.png")
    _ball("Coat", picture)
    _run("lookdev.toon_apply", objects="Coat")
    picture.unlink()
    assert "找不到贴图" in _refused("lookdev.toon_store", objects="Coat")
    assert not list(base.rglob("*.blend"))


def test_an_unsaved_painting_is_stored_and_not_lost(no_preview, base, tmp_path):
    _ball("Coat", _picture(tmp_path / "paint.png"))
    _run("lookdev.toon_apply", objects="Coat")
    image = _core("Coat")["Base Color"].links[0].from_node.image
    image.pixels.foreach_set(np.tile(np.float32([1, 0, 0, 1]), 64 * 64))
    assert image.is_dirty
    _run("lookdev.toon_store", name="红", objects="Coat")
    assert image.pixels[0] > 0.99
    _empty()
    _ball("Coat")
    _run("lookdev.toon_take", asset="红", objects="Coat")
    assert tuple(_core("Coat")["Base Color"].links[0].from_node.image.pixels[:2]) == pytest.approx(
        (1, 0), abs=0.01
    )


def test_materials_go_to_their_parts_and_a_model_keeps_its_pictures(no_preview, base, tmp_path):
    for x, name in enumerate(("Hair", "Coat")):
        _ball(name, x=x * 3)
    _run("lookdev.toon_apply", objects="Hair,Coat", style="pbr")
    _core("Hair")["Specular"].default_value = 1.7
    _core("Coat")["Threshold"].default_value = 0.31
    ramp = toon_nodes.ramp_source(_core("Hair")["Shine Ramp"])
    _run("lookdev.toon_store", objects="Hair,Coat")

    _empty()
    own = _picture(tmp_path / "own.png", seed=3)
    _ball("Hair", own)
    _ball("Skirt", x=3)
    _ball("Body", x=6)
    result = _run("lookdev.toon_take", asset="Hair.mat, Coat.mat", objects="Hair,Skirt,Body")
    assert set(result.outputs["objects"]) == {"Hair", "Skirt"}
    assert toon_ops.npr_node(bpy.data.objects["Body"].material_slots[0].material) is None
    hair = _core("Hair")
    assert hair["Base Color"].links[0].from_node.image.filepath == str(own)
    assert hair["Specular"].default_value == pytest.approx(1.7)
    assert toon_nodes.ramp_source(hair["Shine Ramp"]) == ramp
    assert _core("Skirt")["Threshold"].default_value == pytest.approx(0.31)
    assert bpy.data.objects["Hair"].material_slots[0].material[toon_ops.STYLE] == "pbr"

    assert "对不上" in _refused("lookdev.toon_take", asset="Hair.mat", objects="Body")
    _run("lookdev.toon_take", asset="Hair.mat", objects="Body", part="all")
    assert _core("Body")["Specular"].default_value == pytest.approx(1.7)
    assert "Coat.mat" in _refused("lookdev.toon_take", asset="没有", objects="Body")


def test_a_look_is_fitted_to_the_head_and_size_it_comes_to(no_preview, base):
    _ball("Face")
    _run("lookdev.toon_apply", objects="Face")
    _run("lookdev.toon_store", name="脸", objects="Face")
    _empty()
    face = _ball("Face")
    for vertex in face.data.vertices:
        vertex.co = vertex.co * 10 + type(vertex.co)((0, 0, 50))
    bpy.context.view_layer.update()
    _run("lookdev.toon_take", asset="脸", objects="Face")
    assert tuple(_core("Face")["Head Center"].default_value) == pytest.approx((0, 0, 50), abs=0.01)
    assert _core("Face")["Contact Distance"].default_value == pytest.approx(0.6, rel=0.01)


def test_a_material_dragged_from_the_browser_follows_the_key_light_here(no_preview, base):
    _ball("Coat")
    _run("lookdev.toon_apply", objects="Coat")
    path = _run("lookdev.toon_store", name="布", objects="Coat").outputs["assets"][0]["file"]
    _empty()
    for _ in range(2):  # what dragging does: append, with nothing of MRelay's own around it
        bpy.ops.wm.append(directory=f"{path}/Material/", filename="布", link=False)
    names = [g.name for g in bpy.data.node_groups]
    assert names.count(toon_nodes.LIGHT) == 1 and not [
        n for n in names if n.startswith(toon_nodes.LIGHT + ".")
    ]
    suns = [o for o in bpy.data.objects if o.type == "LIGHT"]
    assert [s.name for s in suns] == [toon_ops.SUN] and toon_ops.SUN in bpy.context.scene.objects
    assert shelf.sun_of(bpy.data.node_groups[toon_nodes.LIGHT]) == suns[0]


def test_objects_come_with_their_armature_and_materials(no_preview, base, tmp_path):
    coat = _ball("Coat", _picture(tmp_path / "coat.png"))
    rig = bpy.data.objects.new("Rig", bpy.data.armatures.new("Rig"))
    bpy.context.scene.collection.objects.link(rig)
    coat.parent = rig
    coat.modifiers.new("Armature", "ARMATURE").object = rig
    _run("lookdev.toon_apply", objects="Coat")
    before = _render(tmp_path / "before.png")
    stored = _run("lookdev.toon_store", kind="object", name="大衣", objects="Coat").outputs["assets"][0]
    assert stored["objects"] == 2 and stored["pictures"] == 1
    assert bpy.data.collections.keys() == ["Collection"]
    _empty()
    taken = _run("lookdev.toon_take", asset="大衣")
    assert sorted(taken.outputs["objects"]) == ["Coat", "Rig"]
    assert "Rig" in bpy.context.scene.objects
    assert [o.name for o in bpy.data.objects if o.type == "LIGHT"] == [toon_ops.SUN]
    _same(before, _render(tmp_path / "after.png"))


def _framed(path):
    """The preview shows something in its middle and nothing cut off at its border."""
    item, _note = shelf.load(shelf.Path(path), shelf.describe(shelf.Path(path))[0])
    size = item.preview.image_size[0]
    pixels = np.array(item.preview.image_pixels_float[:]).reshape(size, size, 4)[..., :3]
    seen = np.abs(pixels - pixels[0, 0]).max(axis=2) > 0.03
    border = np.r_[seen[0], seen[-1], seen[:, 0], seen[:, -1]]
    return seen[size // 2].any() and not border.any()


def test_light_balls_show_every_part(base):
    before = {k: set(getattr(bpy.data, k).keys()) for k in ("objects", "materials", "meshes", "scenes")}
    stored = _run("lookdev.toon_store", kind="balls").outputs["assets"][0]
    after = {k: set(getattr(bpy.data, k).keys()) for k in before}
    assert after == before
    assert _framed(stored["file"])
    taken = _run("lookdev.toon_take", asset="光照球", at_cursor=True)
    balls = [bpy.data.objects[n] for n in taken.outputs["objects"]]
    parts = {o.material_slots[0].material[toon_ops.PART] for o in balls}
    assert len(balls) == 7 and parts == {"skin", "face", "hair", "cloth", "metal", "eye", "brow"}


def _lit_scene():
    _ball("Coat")
    _run("lookdev.toon_apply", objects="Coat", outline=0.0)
    _run("lookdev.toon_light", azimuth=0.5, elevation=0.2, color="#FFE0C0", background="#334455")
    lamp = bpy.data.objects.new("补光", bpy.data.lights.new("补光", "AREA"))
    lamp.location, lamp.data.energy, lamp.data.size = (-2, -2, 1), 80, 1.0
    lamp.rotation_euler = (1.2, 0, -0.8)
    bpy.context.scene.collection.objects.link(lamp)
    bpy.context.scene.view_settings.exposure = 0.3
    _run("lookdev.toon_post", bloom=0.1)
    bpy.context.view_layer.update()


def test_a_set_of_lights_makes_the_same_picture_in_another_file(base, tmp_path):
    _lit_scene()
    before = _render(tmp_path / "before.png")
    objects = len(bpy.data.objects)
    _run("lookdev.toon_store", kind="lights", name="棚拍")
    assert len(bpy.data.objects) == objects
    assert bpy.data.collections.keys() == ["Collection"]
    _empty()
    _ball("Coat")
    _run("lookdev.toon_apply", objects="Coat", outline=0.0)
    for _ in range(2):  # a second time replaces the lamps, it does not add to them
        _run("lookdev.toon_take", asset="棚拍", objects="Coat")
    assert len([o for o in bpy.context.scene.objects if o.type == "LIGHT"]) == 2
    _same(before, _render(tmp_path / "after.png"))
    _run("lookdev.toon_remove")
    assert not [o for o in bpy.context.scene.objects if o.type == "LIGHT"]
    assert bpy.context.scene.view_settings.exposure == 0


def test_lights_grow_with_the_model(no_preview, base, begun):
    _lit_scene()
    _run("lookdev.toon_store", kind="lights", name="棚拍")
    bpy.ops.wm.open_mainfile(filepath=str(begun))
    big = _ball("Coat", x=5)
    big.scale = (10, 10, 10)
    bpy.context.view_layer.update()
    lamps = _run("lookdev.toon_take", asset="棚拍", objects="Coat").outputs["lamps"]
    lamp = bpy.data.objects[lamps[0]]
    assert tuple(lamp.location) == pytest.approx((-15, -20, 10), abs=0.05)
    assert lamp.data.energy == pytest.approx(8000, rel=0.01) and lamp.data.size == pytest.approx(10, rel=0.01)


def test_the_catalog_file_of_the_user_is_kept(no_preview, base):
    base.mkdir(parents=True)
    line = "11111111-2222-3333-4444-555555555555:道具:道具"
    (base / catalogs.FILE).write_text(f"VERSION 1\n\n{line}\n", encoding="utf-8")
    _ball("Coat")
    _run("lookdev.toon_apply", objects="Coat")
    _run("lookdev.toon_store", objects="Coat")
    text = (base / catalogs.FILE).read_text(encoding="utf-8")
    assert line in text and "MRelay/材质/布料" in text


def test_agents_may_store_and_take_and_files_carry_no_path_out(no_preview, base):
    store, take = REGISTRY.get("lookdev.toon_store"), REGISTRY.get("lookdev.toon_take")
    assert store.agent and take.agent and store.effect == "writes_files"
    _ball("Coat")
    _run("lookdev.toon_apply", objects="Coat")
    path = _run("lookdev.toon_store", name="../../逃", objects="Coat").outputs["assets"][0]["file"]
    assert shelf.describe(shelf.Path(path)) == ("material", "cloth")
    _item, note = shelf.load(path, "material")
    assert note["part"] == "cloth" and json.dumps(note)
    shutil.rmtree(base)


def test_a_batch_with_one_bad_material_writes_nothing(no_preview, base, tmp_path):
    group = bpy.data.node_groups.new("别处的", "ShaderNodeTree")
    bpy.data.libraries.write(str(tmp_path / "other.blend"), {group})
    bpy.data.node_groups.remove(group)
    with bpy.data.libraries.load(str(tmp_path / "other.blend"), link=True) as (_inside, here):
        here.node_groups = ["别处的"]
    _ball("Coat")
    _ball("Skirt", x=3)
    _run("lookdev.toon_apply", objects="Coat,Skirt")
    tree = bpy.data.objects["Skirt"].material_slots[0].material.node_tree
    tree.nodes.new("ShaderNodeGroup").node_tree = here.node_groups[0]
    count = len(bpy.data.materials)
    assert "本地化" in _refused("lookdev.toon_store", objects="Coat,Skirt")
    assert not list(base.rglob("*.blend")) and len(bpy.data.materials) == count


def _lamp(name):
    lamp = bpy.data.objects.new(name, bpy.data.lights.new(name, "POINT"))
    bpy.context.scene.collection.objects.link(lamp)


@pytest.mark.parametrize("own_sun", [False, True])
def test_the_next_set_of_lights_leaves_nothing_of_the_one_before(no_preview, base, begun, own_sun):
    _lit_scene()
    _run("lookdev.toon_store", kind="lights", name="带主光")
    bpy.ops.wm.open_mainfile(filepath=str(begun))
    toon_ops._hide_sun(bpy.context.scene)
    _lamp("灯")
    _run("lookdev.toon_store", kind="lights", name="只有灯")

    bpy.ops.wm.open_mainfile(filepath=str(begun))
    scene = bpy.context.scene
    if not own_sun:
        toon_ops._hide_sun(scene)
    stood = [tuple(row) for row in bpy.data.objects[toon_ops.SUN].matrix_basis]
    _run("lookdev.toon_take", asset="带主光")
    assert toon_ops.SUN in scene.objects and toon_ops._is_post(scene.compositing_node_group)
    result = _run("lookdev.toon_take", asset="只有灯")
    assert not toon_ops._is_post(scene.compositing_node_group)
    assert (toon_ops.SUN in scene.objects) == own_sun == (toon_ops.SUN in result.outputs["others"])
    assert len([o for o in scene.objects if o.type == "LIGHT"]) == 1 + own_sun
    if own_sun:
        now = bpy.data.objects[toon_ops.SUN].matrix_basis
        assert np.allclose(now, stood, atol=1e-4)


def test_a_film_look_made_for_one_camera_is_not_stored(no_preview, base):
    _lit_scene()
    camera = bpy.data.objects.new("机位", bpy.data.cameras.new("机位"))
    camera.location, camera.rotation_euler = (0, -8, 0), (np.pi / 2, 0, 0)
    bpy.context.scene.collection.objects.link(camera)
    bpy.context.scene.camera = camera
    mat = bpy.data.objects["Coat"].material_slots[0].material

    def values():
        core = toon_ops.npr_node(mat)
        return {n: np.array(core.inputs[n].default_value).tolist() for n in film_ops.VALUES}

    first = values()
    _run("lookdev.toon_film", mood="sunset")
    filmed = values()
    assert filmed != first
    _run("lookdev.toon_store", objects="Coat", name="外套")
    _run("lookdev.toon_store", kind="lights", name="傍晚")
    assert values() == filmed  # the scene itself keeps its film look
    _empty()
    _ball("Coat")
    _run("lookdev.toon_take", asset="外套", objects="Coat")
    mat = bpy.data.objects["Coat"].material_slots[0].material
    assert film_ops.KEPT not in mat
    assert all(np.allclose(value, first[name], atol=1e-5) for name, value in values().items())
    _run("lookdev.toon_take", asset="傍晚")
    post = bpy.context.scene.compositing_node_group
    assert toon_ops._is_post(post) and not json.loads(post["mrelay_values"]).get("film")


def test_a_baked_face_map_stays_with_the_face_it_was_drawn_for(no_preview, base):
    def bake():
        obj = bpy.data.objects["Face"]
        mat, image = obj.material_slots[0].material, bpy.data.images.new("阴影图", 4, 4)
        image[face_sdf.PICTURE] = True
        face_sdf.hook(mat.node_tree, toon_ops.npr_node(mat), image, face_sdf.LAYER)
        obj.data.uv_layers.new(name=face_sdf.LAYER)
        obj.data[face_sdf.OWN_UV] = face_sdf.LAYER

    _ball("Face")
    _run("lookdev.toon_apply", objects="Face")
    bake()
    _run("lookdev.toon_store", objects="Face", name="脸")
    kept = bpy.data.objects["Face"].material_slots[0].material.node_tree
    assert face_sdf.is_hooked(kept) and kept.nodes[face_sdf.NODES[1]].image

    result = _run("lookdev.toon_take", asset="脸", objects="Face")
    face = bpy.data.objects["Face"]
    assert not face_sdf.is_hooked(face.material_slots[0].material.node_tree)
    assert _core("Face")["Face Map Use"].default_value == 0
    assert face_sdf.LAYER not in face.data.uv_layers
    assert "toon_face_sdf" in result.message

    bake()
    result = _run("lookdev.toon_take", asset="脸", objects="Face", textures="own")
    assert face_sdf.is_hooked(face.material_slots[0].material.node_tree)
    assert face_sdf.LAYER in face.data.uv_layers and "toon_face_sdf" not in result.message


def test_every_tile_of_a_picture_must_be_there(tmp_path):
    for number in (1001, 1002):
        _picture(tmp_path / f"skin.{number}.png")
    image = bpy.data.images.load(str(tmp_path / "skin.1001.png"))
    image.source, image.filepath = "TILED", str(tmp_path / "skin.<UDIM>.png")
    if 1002 not in [tile.number for tile in image.tiles]:
        image.tiles.new(1002)
    shelf.check([image])
    (tmp_path / "skin.1002.png").unlink()
    with pytest.raises(ValueError, match="找不到贴图"):
        shelf.check([image])


def test_two_looks_of_one_material_are_two_balls(no_preview, base):
    _ball("Coat")
    _ball("Skirt", x=3)
    bpy.data.objects["Skirt"].material_slots[0].material = bpy.data.objects["Coat"].material_slots[0].material
    _run("lookdev.toon_apply", objects="Coat")
    _run("lookdev.toon_apply", objects="Skirt")
    skirt = bpy.data.objects["Skirt"].material_slots[0]
    if skirt.material == bpy.data.objects["Coat"].material_slots[0].material:
        skirt.material = skirt.material.copy()
    _core("Coat")["Threshold"].default_value = 0.31
    _core("Skirt")["Threshold"].default_value = 0.42
    _run("lookdev.toon_store", kind="balls", objects="Coat,Skirt", name="两种")
    _empty()
    _run("lookdev.toon_take", asset="两种")
    cores = [toon_ops.npr_node(m) for o in bpy.context.scene.objects for m in toon_ops._materials(o)]
    found = sorted(c.inputs["Threshold"].default_value for c in cores if c)
    assert found == pytest.approx([0.31, 0.42])


def test_a_cornea_put_on_an_iris_blends_like_an_iris(no_preview, base, tmp_path):
    _ball("Cornea", _picture(tmp_path / "eye.png"))
    _run("lookdev.toon_apply", objects="Cornea", part="eye")
    mat = bpy.data.objects["Cornea"].material_slots[0].material
    core = toon_ops.npr_node(mat)
    picture = core.inputs["Base Color"].links[0].from_node
    mat.node_tree.links.new(picture.outputs["Alpha"], core.inputs["Alpha"])
    core.inputs["Clear"].default_value = 1.0
    mat.surface_render_method = "DITHERED"
    _run("lookdev.toon_store", objects="Cornea", name="角膜")
    _empty()
    _ball("Iris")
    _run("lookdev.toon_take", asset="角膜", objects="Iris", part="all", textures="asset")
    assert _core("Iris")["Clear"].default_value == 0
    assert bpy.data.objects["Iris"].material_slots[0].material.surface_render_method == "BLENDED"


def test_taken_lights_replace_only_taken_lights_of_this_scene(no_preview, base):
    _lit_scene()
    bpy.data.objects[toon_ops.SUN].data.energy = 5.0
    _run("lookdev.toon_store", kind="lights", name="棚拍")
    _empty()
    _lamp("自己的轮廓光")
    bpy.data.objects["自己的轮廓光"][toon_ops.RIM] = True
    _lamp("关着的")
    bpy.data.objects["关着的"].hide_render = True
    result = _run("lookdev.toon_take", asset="棚拍")
    assert result.outputs["others"] == ["自己的轮廓光"]
    assert bpy.data.objects[toon_ops.SUN].data.energy == pytest.approx(5.0)
    (taken,) = result.outputs["lamps"]
    other = bpy.data.scenes.new("另一个场景")
    first = bpy.data.objects[taken]
    other.collection.objects.link(first)
    (again,) = _run("lookdev.toon_take", asset="棚拍").outputs["lamps"]
    here = {o.name for o in bpy.context.scene.objects if o.type == "LIGHT"}
    assert here == {"自己的轮廓光", "关着的", toon_ops.SUN, again}
    assert list(other.objects) == [first] and again != first.name


def test_a_taken_lamp_in_a_shared_collection_goes_from_this_scene_only(no_preview, base):
    _lit_scene()
    _run("lookdev.toon_store", kind="lights", name="棚拍")
    _empty()
    (first,) = _run("lookdev.toon_take", asset="棚拍").outputs["lamps"]
    lamp, scene = bpy.data.objects[first], bpy.context.scene
    outer, inner, off = (bpy.data.collections.new(n) for n in ("外层", "里层", "关掉的"))
    outer.children.link(inner)
    outer.children.link(off)
    prop = bpy.data.objects.new("道具", None)
    for obj in (lamp, prop):
        inner.objects.link(obj)
    scene.collection.objects.unlink(lamp)
    other = bpy.data.scenes.new("另一个场景")
    for one in (scene, other):
        one.collection.children.link(outer)
    bpy.context.view_layer.layer_collection.children[outer.name].children[off.name].exclude = True

    result = _run("lookdev.toon_take", asset="棚拍")
    assert result.outputs["others"] == []
    assert lamp not in scene.objects.values() and prop in scene.objects.values()
    assert set(other.objects) == {lamp, prop} and set(inner.objects) == {lamp, prop}
    (mine,) = [c for c in bpy.context.view_layer.layer_collection.children if c.name.startswith("外层")]
    assert mine.collection != outer and mine.children[off.name].exclude


@pytest.mark.parametrize("finish", [False, True])
def test_effects_that_follow_things_of_the_scene_stay_behind(no_preview, base, finish):
    _ball("Coat")
    scene = bpy.context.scene
    lamp = bpy.data.objects.new("Window lamp", bpy.data.lights.new("Window lamp", "SUN"))
    pane = bpy.data.objects.new("Pane", bpy.data.objects["Coat"].data.copy())
    for obj in (lamp, pane):
        scene.collection.objects.link(obj)
    _run("lookdev.toon_apply", objects="Coat")
    _run("lookdev.light_through", objects="Coat", lamp="Window lamp")
    _run("lookdev.hologram", objects="Coat", window="Pane")
    _run("lookdev.front", objects="Coat", preset="光点消融", bits=0, inside="Pane")
    if finish:
        _run("lookdev.material_post", objects="Coat")
    mat = bpy.data.objects["Coat"].material_slots[0].material
    mine = [n.name for n in mat.node_tree.nodes]
    result = _run("lookdev.toon_store", name="大衣", objects="Coat")
    for name in ("透光", "全息", "前沿"):
        assert name in result.message
    assert [n.name for n in mat.node_tree.nodes] == mine  # the one in the scene keeps them
    with bpy.data.libraries.load(result.outputs["assets"][0]["file"]) as (inside, _):
        assert inside.objects == ["shelf"] and inside.materials == ["大衣"]
    balls = _run("lookdev.toon_store", kind="balls", name="球", objects="Coat")
    assert "透光" in balls.message
    with bpy.data.libraries.load(balls.outputs["assets"][0]["file"]) as (inside, _):
        assert not {"Window lamp", "Pane"} & set(inside.objects)

    _empty()
    _ball("Jacket")
    taken = _run("lookdev.toon_take", asset="大衣", objects="Jacket")
    assert "lookdev.light_through" in taken.message and "Jacket" in taken.message
    worn = bpy.data.objects["Jacket"].material_slots[0].material
    out = next(n for n in worn.node_tree.nodes if n.type == "OUTPUT_MATERIAL")
    assert out.inputs["Surface"].is_linked
    assert ("mrelay_material_post" in worn) == finish


def test_effects_that_follow_nothing_are_stored(no_preview, base):
    _ball("Coat")
    _run("lookdev.toon_apply", objects="Coat")
    _run("lookdev.hologram", objects="Coat")
    result = _run("lookdev.toon_store", name="投影", objects="Coat")
    assert "没有存" not in result.message
    _empty()
    _ball("Jacket")
    assert "没有带过来" not in _run("lookdev.toon_take", asset="投影", objects="Jacket").message
    worn = bpy.data.objects["Jacket"].material_slots[0].material
    assert any(n.get("mrelay_hologram") for n in worn.node_tree.nodes)
