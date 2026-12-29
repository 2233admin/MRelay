import math
from pathlib import Path

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from mrelay.core.ops import REGISTRY  # noqa: E402
from mrelay.lookdev import cel_colors, cel_film, cel_nodes, cel_stand, pencil, pencil_hand  # noqa: E402

BARE = {k: 0.0 for k in ("round", "trace", "drop", "halation", "soft", "print", "grain", "weave", "carbon")}


@pytest.fixture(autouse=True)
def empty(enabled):
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)


def _run(op, **params):
    result = REGISTRY.invoke(op, params, bpy.context, actor="human")
    assert result.ok, result.message
    return result


def _says(op, **params):
    result = REGISTRY.invoke(op, params, bpy.context, actor="human")
    assert not result.ok
    return result.message


def _camera(size=120):
    data = bpy.data.cameras.new("cam")
    data.type, data.ortho_scale = "ORTHO", 4.0
    cam = bpy.data.objects.new("cam", data)
    cam.location, cam.rotation_euler = (0, -10, 0), (math.pi / 2, 0, 0)
    scene = bpy.context.scene
    scene.collection.objects.link(cam)
    scene.camera = cam
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 8
    scene.render.resolution_x = scene.render.resolution_y = size
    world = scene.world = bpy.data.worlds.new("w")
    next(n for n in world.node_tree.nodes if n.type == "BACKGROUND").inputs[0].default_value = (
        0.3,
        0.4,
        0.5,
        1,
    )


def _dressed(obj, name, color):
    obj.name = name
    mat = bpy.data.materials.new(name + ".mat")
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = color
    obj.data.materials.append(mat)
    return obj


def _ball(name="球", at=(0, 0, 0), radius=1.0, color=(0.8, 0.3, 0.1, 1)):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=radius, location=at)
    bpy.ops.object.shade_smooth()
    return _dressed(bpy.context.object, name, color)


def _light(**how):
    _run("lookdev.toon_light", background="", **{"azimuth": 0.7, "elevation": 0.6, **how})


def _load(path):
    image = bpy.data.images.load(str(path))
    try:
        pixels = np.empty(len(image.pixels), np.float32)
        image.pixels.foreach_get(pixels)
        return pixels.reshape(image.size[1], image.size[0], image.channels)
    finally:
        bpy.data.images.remove(image)


def _shot(tmp_path, name="shot"):
    """The picture as light: rows from the bottom up."""
    scene = bpy.context.scene
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.filepath = str(tmp_path / f"{name}.exr")
    bpy.ops.render.render(write_still=True)
    return _load(scene.render.filepath)[..., :3]


def _near(pixels, color, within=0.01):
    return np.abs(pixels - np.array(color[:3])).max(-1) < within


def test_shades_turn_their_hue_and_stay_on_the_screen():
    def hue(rgb):
        lab = cel_colors.to_lab(rgb)
        return math.atan2(lab[2], lab[1])

    for look in cel_colors.LOOKS:
        for hour in cel_colors.HOURS:
            for base in ((0.8, 0.4, 0.1), (0.1, 0.3, 0.7), (0.9, 0.9, 0.9), (0.0, 0.0, 0.0), (0, 1, 0)):
                found = cel_colors.tones(base, hour, look)
                assert all(0 <= c <= 1 for tone in found.values() for c in tone)
                light = [cel_colors.to_lab(found[k])[0] for k in ("deep", "shade", "base", "light")]
                assert np.diff(light).min() > -0.01  # black has nowhere to fall
        orange = cel_colors.tones((0.8, 0.4, 0.1), "昼", look)
        assert hue(orange["shade"]) < hue(orange["base"]) - 0.05  # towards red, not merely darker


def test_film_keeps_grey_and_bends_colour():
    dark, grey, white = (sum(cel_film.shown((x,) * 3)) / 3 for x in (0.02, 0.18, 1.0))
    assert dark < 0.02 and 0.14 < grey < 0.2 and 0.75 < white < 1
    lamp = cel_film.shown((8.0, 1.5, 0.4))
    assert min(lamp) / max(lamp) > 3 * 0.4 / 8.0  # a lamp burns out towards white
    assert cel_film.shown((0.3, 0.2, 0.1), 0.0) == (0.3, 0.2, 0.1)


def test_tones_are_flat_and_the_chosen_ones(tmp_path):
    _camera(400)
    _ball()
    _light()
    chosen = {"base": "#C06030", "shade": "#803050", "deep": "#402040", "light": "#FFE0C0"}
    _run("lookdev.cel_paint", objects="球", look="数码", trace_width=0.0, deep_start=0.3, **chosen)
    node = cel_nodes.cel_node(bpy.data.objects["球"].material_slots[0].material)
    wanted = [node.inputs[k].default_value[:3] for k in ("Shade", "Deep", "Light", "Base")]
    plain = _shot(tmp_path)
    ball = ~_near(plain, plain[2, 2], 0.03)
    hits = [_near(plain, c) & ball for c in wanted]
    assert all(hit.sum() > 20 for hit in hits)
    assert np.any(hits, 0).sum() > 0.93 * ball.sum()  # the rest are the pixels between two tones
    _run("lookdev.cel_paint", objects="球", remove=True)
    assert bpy.data.objects["球"].material_slots[0].material.name == "球.mat"
    assert not bpy.data.objects["球"].modifiers


def test_film_is_in_the_material_and_not_twice_under_the_stand(tmp_path):
    _camera()
    _ball()
    _light()
    _run("lookdev.cel_paint", objects="球", look="80 年代电影", trace_width=0.0, highlight=0.0)
    node = cel_nodes.cel_node(bpy.data.objects["球"].material_slots[0].material)
    filmed = cel_film.shown(node.inputs["Base"].default_value[:3])
    alone = _shot(tmp_path)
    _run("lookdev.cel_stand", **{**BARE, "print": 1.0})
    under = _shot(tmp_path, "stand")
    for picture in (alone, under):
        assert _near(picture, filmed, 0.012).sum() > 500
    _run("lookdev.cel_stand", remove=True)
    assert np.abs(_shot(tmp_path, "after") - alone).max() < 0.02
    assert bpy.context.scene.compositing_node_group is None
    assert not [a for a in bpy.context.scene.view_layers[0].aovs if a.name.startswith("cel_")]


def _wobble(mask):
    """How much the right-hand border of a shape turns this way and that, from row to row."""
    rows = [np.flatnonzero(row).max() for row in mask if row.any()]
    return int(np.abs(np.diff(rows, 2)).sum())


def test_a_bumpy_body_gets_one_simple_shadow(tmp_path):
    _camera(200)
    ball = _ball()
    for point in ball.data.vertices:
        point.co *= 1 + 0.05 * math.sin(11 * point.co.x) * math.sin(11 * point.co.z + 1)
    _light()
    found = []
    for simplify in (0.0, 0.25):
        style = {"look": "数码", "trace_width": 0.0, "highlight": 0.0, "tones": 1}
        _run("lookdev.cel_paint", objects="球", simplify=simplify, **style)
        node = cel_nodes.cel_node(ball.material_slots[0].material)
        shade = _near(_shot(tmp_path, f"s{simplify}"), node.inputs["Shade"].default_value, 0.03)
        found.append((shade.sum(), _wobble(shade)))
    (area, ragged), (after, clean) = found
    assert clean < 0.6 * ragged, found
    assert 0.7 < after / area < 1.4  # simpler, and still as large


def test_shadow_shapes_never_cross_a_hard_edge():
    bpy.ops.mesh.primitive_cube_add()
    cube = bpy.context.object
    cel_nodes.set_form(cube, 1.0)
    mesh = cube.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    got = np.empty(len(mesh.loops) * 3, np.float32)
    mesh.attributes[cel_nodes.NORMAL].data.foreach_get("vector", got)
    faces = [p for p in mesh.polygons for _ in p.loop_indices]
    np.testing.assert_allclose(got.reshape(-1, 3), [p.normal for p in faces], atol=1e-4)


def test_corners_of_one_point_agree():
    ball = _ball()
    cel_nodes.set_form(ball, 0.4)
    mesh = ball.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    got = np.empty(len(mesh.loops) * 3, np.float32)
    mesh.attributes[cel_nodes.NORMAL].data.foreach_get("vector", got)
    point = np.array([loop.vertex_index for loop in mesh.loops])
    first = np.zeros((len(mesh.vertices), 3), np.float32)
    first[point] = got.reshape(-1, 3)
    np.testing.assert_allclose(first[point], got.reshape(-1, 3), atol=1e-5)


def test_trace_line_has_the_width_asked_for(tmp_path):
    _camera(240)
    _ball()
    _light(azimuth=0.0, elevation=1.2)
    style = {"look": "数码", "highlight": 0.0, "tones": 1, "simplify": 0.0, "trace": "#00FF00"}
    for where in ("material", "stand"):
        wide = 4.0
        _run("lookdev.cel_paint", objects="球", trace_width=wide, **style)
        if where == "stand":
            _run("lookdev.cel_stand", **{**BARE, "trace": wide, "round": 6.0})
        column = _shot(tmp_path, where)[:, 120]
        green = np.clip(column[:, 1] - np.maximum(column[:, 0], column[:, 2]), 0, 1)
        width = green.sum() / green.max()
        assert abs(width - wide * 240 / 480) < 0.9, where


def test_layers_add_up_to_the_picture(tmp_path):
    _camera()
    _ball("球", (-0.6, 0, 0), 0.9)
    _ball("灯", (1.3, 0, 0.9), 0.3, (1, 0.6, 0.2, 1))
    _light()
    _run("lookdev.cel_paint", objects="球", look="数码")
    _run("lookdev.cel_paint", objects="灯", glow=1.0, simplify=0.0)
    _run("lookdev.pencil_lines", objects="球")
    film = {k: 0.0 for k in ("halation", "soft", "print", "grain", "weave")}
    _run("lookdev.cel_stand", **film)
    whole = _shot(tmp_path)
    scene = bpy.context.scene
    before = (
        scene.render.filepath,
        scene.render.image_settings.file_format,
        len(scene.compositing_node_group.nodes),
    )
    made = _run("lookdev.cel_layers", format="每层一个文件", clean=True).outputs
    after = (
        scene.render.filepath,
        scene.render.image_settings.file_format,
        len(scene.compositing_node_group.nodes),
    )
    assert before == after
    assert made["layers"] == ["BG", "DROP", "BASE", "SHADE1", "SHADE2", "HILITE", "TRACE", "LINE", "GLOW"]
    folder, image = Path(made["folder"]), None
    for name in made["layers"]:
        sheet = _load(next(f for f in folder.iterdir() if name in f.name))
        image = sheet[..., :3] if image is None else image * (1 - sheet[..., 3:]) + sheet[..., :3]
    assert np.abs(image - whole).max() < 0.03
    ground = _load(next(folder.glob("background_*.exr")))[..., :3]
    assert np.abs(ground - ground[2, 2]).max() < 0.02  # nothing stands before it
    assert bpy.data.objects["球"].visible_camera


def test_layers_in_one_file():
    _camera(60)
    _ball()
    _light()
    _run("lookdev.cel_paint", objects="球")
    assert "cel_stand" in _says("lookdev.cel_layers")
    _run("lookdev.cel_stand")
    files = _run("lookdev.cel_layers", start=1, end=2).outputs
    exr = [f for f in Path(files["folder"]).iterdir() if f.suffix == ".exr"]
    assert len(exr) == 2
    head = exr[0].read_bytes()[:6000]
    assert all(name.encode() in head for name in files["layers"])


def test_the_stand_shoots_any_scene_and_wants_to_be_first(tmp_path):
    _camera()
    _ball()
    _light()
    plain = _shot(tmp_path)
    _run("lookdev.cel_stand", **BARE)
    assert np.abs(_shot(tmp_path, "bare") - plain).max() < 0.02
    _run("lookdev.cel_stand")
    first = _shot(tmp_path, "one")
    assert np.abs(first - plain).max() > 0.02
    assert np.array_equal(first, _shot(tmp_path, "again"))
    bpy.context.scene.frame_set(2)
    assert not np.array_equal(first, _shot(tmp_path, "two"))  # other grain in the next frame
    _run("lookdev.cel_stand", remove=True)
    _run("lookdev.toon_post")
    assert "最前面" in _says("lookdev.cel_stand")


def test_drawings_stand_for_two_frames_and_the_camera_moves_in_each():
    _camera()
    ball, scene = _ball(), bpy.context.scene
    rig = bpy.data.objects.new("父级", None)
    scene.collection.objects.link(rig)
    ball.parent = rig
    for obj in (rig, scene.camera):
        for frame in (1, 9):
            obj.location.x = float(frame)
            obj.keyframe_insert("location", index=0, frame=frame)

    def places(obj):
        found = []
        for frame in range(1, 9):
            scene.frame_set(frame)
            found.append(round(obj.matrix_world.translation.x, 3))
        return found

    free = places(ball)
    _run("lookdev.cel_timing", step=2)
    held = places(ball)
    assert held[0::2] == held[1::2] == free[0::2]
    assert len(set(places(scene.camera))) == 8
    _run("lookdev.cel_timing", step=3)
    assert places(ball)[:3] == [free[0]] * 3
    _run("lookdev.cel_timing", step=1)
    assert places(ball) == free
    still = _ball("石头")
    assert "没有动画" in _says("lookdev.cel_timing", objects=still.name, step=2)


def test_lines_become_drawings_a_hand_can_change(tmp_path):
    _camera(200)
    ball = _ball()
    _light()
    for frame in (1, 5):
        ball.location.x = -0.5 + frame * 0.1
        ball.keyframe_insert("location", index=0, frame=frame)
    _run("lookdev.pencil_lines", objects="球")
    scene = bpy.context.scene
    scene.frame_set(1)
    computed = _shot(tmp_path)
    source = pencil.objects_of(scene)[0]
    drawing = (
        source.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.layers[0].current_frame().drawing
    )
    many = len(drawing.attributes["position"].data)
    made = _run("lookdev.pencil_hand", start=1, end=5, step=2).outputs
    hand = scene.objects[made["objects"][0]]
    assert [f.frame_number for f in hand.data.layers[0].frames] == [1, 3, 5]
    few = len(hand.data.layers[0].frames[0].drawing.attributes["position"].data)
    assert 4 < few < many / 4
    assert hand[pencil_hand.HAND] == source.name and source.hide_render
    assert np.abs(_shot(tmp_path, "hand") - computed).mean() < 0.004


def test_errors_say_what_is_there():
    _camera()
    _ball()
    assert "没有材质 铁" in _says("lookdev.cel_paint", objects="球", materials="铁")
    assert "球.mat" in _says("lookdev.cel_paint", objects="球", materials="铁")
    assert "RRGGBB" in _says("lookdev.cel_paint", objects="球", shade="红")
    assert "pencil_lines" in _says("lookdev.pencil_hand")
    _light()
    _run("lookdev.cel_paint", objects="球")
    bpy.context.scene.render.engine = "CYCLES"
    assert "EEVEE" in _says("lookdev.cel_stand")
    assert cel_stand.node_of(bpy.context.scene) is None


def _picture(tmp_path, name, colors):
    """A picture on disk, from rows of colours, the lowest first."""
    rows = np.asarray(colors, np.float32)
    image = bpy.data.images.new(name, rows.shape[1], rows.shape[0])
    image.pixels.foreach_set(np.concatenate([rows, np.ones((*rows.shape[:2], 1), np.float32)], -1).ravel())
    image.filepath_raw, image.file_format = str(tmp_path / f"{name}.png"), "PNG"
    image.save()
    return image.filepath_raw


def _fine(tmp_path, **how):
    """The ball with plain digital tones, its picture before and after, and the paint node."""
    _camera(200)
    ball = _ball()
    _light()
    _run("lookdev.cel_paint", objects="球", look="数码", trace_width=0.0, deep_start=0.3)
    before = _shot(tmp_path, "before")
    _run("lookdev.cel_surface", objects="球", **how)
    return before, _shot(tmp_path, "after"), cel_nodes.cel_node(ball.material_slots[0].material)


def _of(picture, node, name, within=0.02):
    return _near(picture, node.inputs[name].default_value, within)


def test_a_soft_border_only_changes_the_border(tmp_path):
    before, after, node = _fine(tmp_path, shade_soft=0.2)
    assert _of(after, node, "Base").sum() < _of(before, node, "Base").sum()
    between = ~_near(after, after[2, 2], 0.03) & ~np.any([_of(after, node, k) for k in cel_nodes.COLORS], 0)
    assert between.sum() > 1500  # colours that lie between the two tones
    _run("lookdev.cel_surface", objects="球")  # nothing asked for: as it was
    assert np.abs(_shot(tmp_path, "again") - before).max() < 0.01


def test_more_shades_lie_in_order(tmp_path):
    *_, node = _fine(tmp_path, shades="0.2=#00FF00, 0.1=#0000FF")
    _light(azimuth=1.5, elevation=0.2)
    after = _shot(tmp_path, "side")
    areas = [np.argwhere(_of(after, node, k)) for k in ("Base", "Shade", "Deep", "Deep 3", "Deep 4")]
    assert all(len(a) > 20 for a in areas)
    left = [a[:, 1].mean() for a in areas]
    assert left == sorted(left, reverse=True)


def test_a_picture_feeds_a_tone_and_can_be_taken_back(tmp_path):
    blue = _picture(tmp_path, "blue", [[(0, 0, 1)] * 4] * 4)
    before, after, node = _fine(tmp_path, shade_map=blue)
    shade = _near(after, (0, 0, 1), 0.02)
    assert shade.sum() > 300
    _run("lookdev.cel_surface", objects="球")
    assert np.abs(_shot(tmp_path, "again") - before).max() < 0.01
    assert not node.inputs["Shade"].is_linked


def test_dark_parts_of_the_offset_picture_fall_into_shade_first(tmp_path):
    halves = _picture(tmp_path, "halves", [[(0, 0, 0)] * 4] * 2 + [[(1, 1, 1)] * 4] * 2)
    before, after, node = _fine(tmp_path, shift_map=halves, shift_amount=0.3)
    grew = _of(after, node, "Base").sum(1) - _of(before, node, "Base").sum(1)
    assert grew[:100].sum() < -500  # the lower half is dark in the picture
    assert grew[100:].sum() > 100


def test_the_highlight_can_be_split_moved_and_masked(tmp_path):
    pane = {"light_square": 1.0, "light_split_x": 0.05, "light_split_y": 0.05}
    before, after, node = _fine(tmp_path, **pane)

    def pieces(mask):
        rows, columns = mask.any(1), mask.any(0)
        return tuple(int(np.diff(np.r_[0, line.astype(int)]).clip(0).sum()) for line in (rows, columns))

    assert pieces(_of(before, node, "Light")) == (1, 1)
    middle = np.argwhere(_of(after, node, "Light")).mean(0).round().astype(int)
    assert not _of(after, node, "Light")[tuple(middle)]
    _run("lookdev.cel_surface", objects="球", light_y=-0.2)
    moved = _of(_shot(tmp_path, "moved"), node, "Light")
    assert np.argwhere(moved)[:, 0].mean() < np.argwhere(_of(before, node, "Light"))[:, 0].mean() - 5
    black = _picture(tmp_path, "black", [[(0, 0, 0)] * 2] * 2)
    _run("lookdev.cel_surface", objects="球", light_mask=black)
    assert not _of(_shot(tmp_path, "masked"), node, "Light").any()


def test_metal_has_a_dark_horizon_under_a_bright_rim(tmp_path):
    _, after, node = _fine(tmp_path, metal=True)
    column = after[:, 100]
    dark, bright = (
        np.flatnonzero(_near(column, node.inputs[k].default_value, 0.03)) for k in ("Deep", "Light")
    )
    assert len(dark) > 2 and len(bright) > 2
    assert dark.mean() < bright.mean()


def test_the_mirror_shows_its_picture(tmp_path):
    ball = _picture(tmp_path, "ball", [[(1, 0, 0)] * 4] * 2 + [[(0, 0, 1)] * 4] * 2)
    _, after, _ = _fine(tmp_path, mirror=1.0, mirror_map=ball)
    assert np.argmax(after[70, 100]) == 0 and np.argmax(after[140, 90]) == 2


def test_the_two_normal_maps_work_apart(tmp_path):
    wave = _picture(tmp_path, "wave", [[(0.8 if k % 2 else 0.2, 0.5, 0.9) for k in range(16)]] * 2)
    before, after, node = _fine(tmp_path, light_bump_map=wave)
    assert np.abs(_of(before, node, "Shade").sum() - _of(after, node, "Shade").sum()) < 10
    assert (_of(before, node, "Light") != _of(after, node, "Light")).sum() > 50
    _run("lookdev.cel_surface", objects="球", bump_map=wave)
    assert (_of(before, node, "Shade") != _of(_shot(tmp_path, "both"), node, "Shade")).sum() > 200


def test_surface_errors_name_the_way_out():
    _camera()
    _ball()
    assert "cel_paint" in _says("lookdev.cel_surface", objects="球")
    _light()
    _run("lookdev.cel_paint", objects="球")
    assert "0.12=#401830" in _says("lookdev.cel_surface", objects="球", shades="暗")
    assert "找不到图片" in _says("lookdev.cel_surface", objects="球", base_map="D:/没有.png")
    assert "mirror_map" in _says("lookdev.cel_surface", objects="球", mirror=0.5)


def test_painting_again_keeps_the_fine_settings_and_the_lines(tmp_path):
    _, after, _ = _fine(tmp_path, metal=True)
    _run("lookdev.pencil_lines", materials="球.mat")
    _run("lookdev.cel_paint", objects="球", look="数码", trace_width=0.0, deep_start=0.3)
    node = cel_nodes.cel_node(bpy.data.objects["球"].material_slots[0].material)
    assert node.inputs["Metal"].default_value == 1.0
    assert len(pencil.objects_of(bpy.context.scene)[0].modifiers) == 2
    _run("lookdev.pencil_remove")
    assert np.abs(_shot(tmp_path, "again") - after).max() < 0.02
