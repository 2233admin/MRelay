import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from mrelay.blender import prefs  # noqa: E402
from mrelay.core.ops import REGISTRY  # noqa: E402
from mrelay.lookdev import (  # noqa: E402
    pencil,
    pencil_brush,
    pencil_paint,
    pencil_scene,
    pencil_zones,
    toon_lines,
    toon_nodes,
    toon_ops,
)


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


def _camera(perspective=False, size=200):
    data = bpy.data.cameras.new("cam")
    if not perspective:
        data.type, data.ortho_scale = "ORTHO", 4.0
    cam = bpy.data.objects.new("cam", data)
    cam.location, cam.rotation_euler = (0, -10, 0), (math.pi / 2, 0, 0)
    scene = bpy.context.scene
    scene.collection.objects.link(cam)
    scene.camera = cam
    scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform = "Standard"
    scene.eevee.taa_render_samples = 4
    scene.render.resolution_x = scene.render.resolution_y = size


def _cube(name, at=(0, 0, 0), size=1.6, turn=(0.45, 0, 0.6), color=(0.8, 0.3, 0.1, 1)):
    bpy.ops.mesh.primitive_cube_add(size=size, location=at, rotation=turn)
    return _paint(bpy.context.object, name, color)


def _ball(name, at=(0, 0, 0), radius=1.0, color=(0.8, 0.3, 0.1, 1)):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=radius, location=at)
    bpy.ops.object.shade_smooth()
    return _paint(bpy.context.object, name, color)


def _paint(obj, name, color):
    obj.name = name
    mat = bpy.data.materials.new(name + ".mat")
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = color
    obj.data.materials.append(mat)
    return obj


def _strokes(name="主线", hidden=False):
    """[(kind, points, radii, colours)] as they will be drawn."""
    graph, out = bpy.context.evaluated_depsgraph_get(), []
    for obj in pencil.objects_of(bpy.context.scene, name):
        for layer in obj.evaluated_get(graph).data.layers:
            drawing = layer.frames[0].drawing
            kinds, behind = ([d.value for d in drawing.attributes[n].data] for n in ("kind", "hidden"))
            first = 0
            for stroke in drawing.strokes:
                points = np.array([p.position[:] for p in stroke.points])
                radii = np.array([p.radius for p in stroke.points])
                colors = np.array([p.vertex_color[:3] for p in stroke.points])
                if (behind[first] > 0.5) == hidden:
                    out.append((pencil.KINDS[round(kinds[first])][0], points, radii, colors))
                first += len(points)
    return out


def _bare(**params):
    """Settings with every kind of line off but those asked for."""
    return {key: 0.0 for key, *_ in pencil.KINDS} | {"taper": 0.0, "smooth": 0} | params


def test_every_corner_of_a_box_starts_a_new_stroke(enabled):
    _camera()
    _cube("Box")
    _run("lookdev.pencil_lines", **_bare(outline=2.0, hard=1.0, split_angle=0.3))
    found = _strokes()
    assert sum(k == "outline" for k, *_ in found) == 6 and sum(k == "hard" for k, *_ in found) == 3
    for _, points, _, _ in found:  # straight from end to end: no corner was rounded or swallowed
        way = np.linalg.norm(np.diff(points[:, [0, 2]], axis=0), axis=1).sum()
        assert way == pytest.approx(np.linalg.norm(points[-1, [0, 2]] - points[0, [0, 2]]), rel=0.01)
    _run("lookdev.pencil_lines", **_bare(outline=2.0, split_angle=0.0))
    assert len(_strokes()) == 1


def test_the_test_scene_shows_every_kind_of_line(enabled):
    pencil_scene.build(bpy.context.scene, 320)
    _run("lookdev.pencil_lines")
    assert {k for k, *_ in _strokes()} >= {"outline", "inner", "intersection", "hard", "material"}


def test_width_is_in_pixels_and_thins_with_distance(enabled):
    _camera(perspective=True)
    _ball("Near", (-0.8, -4, 0), 0.5)
    _ball("Far", (3.0, 10, 0), 1.5)
    _run("lookdev.pencil_lines", **_bare(outline=4.0))

    def pixels():
        lens = 50 / 36 * pencil.RELATIVE  # square picture
        out = {}
        for _, points, radii, _ in _strokes():
            out["Near" if points[0][1] < 0 else "Far"] = np.median(2 * radii / (points[:, 1] + 10) * lens)
        return out

    assert pixels() == pytest.approx({"Near": 4.0, "Far": 4.0}, rel=0.02)
    _run("lookdev.pencil_lines", **_bare(outline=4.0, near=8.0, far=16.0, far_width=0.25))
    assert pixels() == pytest.approx({"Near": 4.0, "Far": 1.0}, rel=0.05)


def test_pressure_thins_the_ends(enabled):
    _camera()
    _cube("Box")
    _run("lookdev.pencil_lines", **_bare(hard=3.0, taper=1.0))
    for _, _, radii, _ in _strokes():
        assert radii[0] < 0.1 * radii.max() and radii[-1] < 0.1 * radii.max()
    _run("lookdev.pencil_lines", **_bare(hard=3.0, taper=1.0, pressure="收笔"))
    assert all(min(r[0], r[-1]) < 0.1 * r.max() < 0.9 * max(r[0], r[-1]) for _, _, r, _ in _strokes())


def test_named_objects_and_materials_leave_the_general_set(enabled):
    _camera()
    _ball("Ball", (-1, 0, 0), 0.7)
    two = _ball("Two", (1, 0, 0), 0.7)
    two.data.materials.append(bpy.data.materials.new("Cap"))
    for face in two.data.polygons:
        face.material_index = int(face.center.z > 0.2)
    _run("lookdev.pencil_lines", **_bare(outline=2.0, material=1.0))
    _run(
        "lookdev.pencil_lines",
        name="帽",
        materials="Cap",
        color="#FF0000",
        **_bare(outline=2.0, material=1.0),
    )
    rest, cap = _strokes(), _strokes("帽")
    assert "material" in {k for k, *_ in cap} and "material" not in {k for k, *_ in rest}
    assert all(p[:, 2].min() > 0.15 and p[:, 0].min() > 0 for _, p, _, _ in cap)
    # Where the cap was taken out nothing may run straight across.
    for _, points, _, _ in rest + cap:
        assert np.linalg.norm(np.diff(points, axis=0), axis=1).max() < 0.1
    assert cap[0][3][0] == pytest.approx((1, 0, 0), abs=0.01)

    _run("lookdev.pencil_lines", name="球", objects="Ball", **_bare(outline=5.0))
    assert all(p[:, 0].min() > 0 for _, p, _, _ in _strokes())
    _run("lookdev.pencil_remove", name="球")
    assert any(p[:, 0].max() < 0 for _, p, _, _ in _strokes())  # goes back to the general set
    _run("lookdev.pencil_remove")
    left = [*bpy.data.collections, *bpy.data.node_groups, *bpy.data.grease_pencils]
    assert not [x.name for x in left if x.name.startswith(pencil.NAME)]


def test_hidden_lines_are_dashed(enabled):
    _camera()
    _cube("Box")
    _run("lookdev.pencil_lines", **_bare(hard=2.0, hidden=0.5, hidden_dash=8.0))
    behind = _strokes(hidden=True)
    assert len(behind) > 9  # three edges, each in many pieces
    pixel = 4.0 / pencil.RELATIVE
    assert max(np.linalg.norm(p[-1] - p[0]) for _, p, _, _ in behind) < 9.5 * pixel * 2


def test_copies_brush_and_colour_of_the_surface(enabled):
    _camera()
    _cube("Box", color=(0.1, 0.2, 0.9, 1))
    _run("lookdev.pencil_lines", **_bare(hard=2.0, copies=3, spread=4.0, tint=1.0, brush="铅笔"))
    found = _strokes()
    _run("lookdev.pencil_lines", **_bare(hard=2.0))
    assert len(found) == 3 * len(_strokes())
    _run("lookdev.pencil_lines", **_bare(hard=2.0, brush="铅笔"))
    red, _, blue = found[0][3][0]
    assert blue > 3 * red
    ink = pencil.objects_of(bpy.context.scene)[0].data.materials[0].grease_pencil
    assert ink.stroke_style == "TEXTURE" and ink.stroke_image.packed_file
    for brush in pencil_brush.BRUSHES[1:]:
        ink = pencil_brush.alpha(brush)
        assert 0.1 < ink.mean() < 0.9 and ink[0].max() == 0.0  # grain inside, nothing on the rim


def test_replaces_the_other_lines_and_draws_on_plain_materials(enabled):
    _camera()
    ball = _ball("Shirt")
    _run("lookdev.toon_apply", objects="Shirt")
    _run("lookdev.toon_lines")
    _cube("Plain", (1, -2, 0), 0.5)
    _run("lookdev.pencil_lines")
    assert toon_lines.find(bpy.context.scene) is None and not ball.modifiers
    assert any(p[:, 1].max() < -1 for _, p, _, _ in _strokes())


def test_errors_say_what_is_there(enabled):
    _cube("Box")
    assert "相机" in _says("lookdev.pencil_lines")
    _camera()
    assert "没有要画的线" in _says("lookdev.pencil_lines", **_bare())
    assert "没有这个材质：X" in _says("lookdev.pencil_lines", materials="X")
    assert "没有这个线集：X" in _says("lookdev.pencil_remove", name="X")
    _run("lookdev.pencil_lines")
    assert "没有这种线" in _says("lookdev.pencil_render", kinds="歪线")
    assert "要写 3 个颜色" in _says("lookdev.pencil_zones", objects="Box", colors="#FFFFFF")
    assert "从小到大" in _says("lookdev.pencil_zones", objects="Box", cuts="0.6,0.2")


def _kinds(name="主线", **more):
    return {k for k, *_ in _strokes(name, **more)}


def test_the_same_scene_gives_the_same_lines(enabled):
    pencil_scene.build(bpy.context.scene, 320)
    _run("lookdev.pencil_lines", wobble=2.0, copies=2, intersection=0.0)
    first = _strokes()
    _run("lookdev.pencil_lines", wobble=2.0, copies=2, intersection=0.0)
    assert len(first) == len(_strokes()) > 50
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(first, _strokes(), strict=True))


def test_open_edges_folds_in_a_range_and_the_wireframe(enabled):
    _camera()
    bpy.ops.mesh.primitive_plane_add(size=1.5, rotation=(1.2, 0, 0.3))
    _paint(bpy.context.object, "Sheet", (0.5, 0.5, 0.5, 1))
    _run("lookdev.pencil_lines", **_bare(outline=2.0))
    assert _kinds() == {"outline"}
    _run("lookdev.pencil_lines", **_bare(outline=2.0, open_outline=False))
    assert not _strokes()
    bpy.data.objects.remove(bpy.data.objects["Sheet"])
    _cube("Box")
    _run("lookdev.pencil_lines", **_bare(fold=2.0, fold_min=1.5, fold_max=1.6))
    assert _kinds() == {"fold"}  # the corners of a box turn by a quarter
    _run("lookdev.pencil_lines", **_bare(fold=2.0, fold_min=0.5, fold_max=1.4))
    assert not _strokes()
    _run("lookdev.pencil_lines", **_bare(wire=1.0, split_angle=0.1))
    assert len(_strokes()) >= 9 and _kinds() == {"wire"}


def test_a_body_that_cuts_itself_and_materials_that_want_no_cuts(enabled):
    _camera()
    _cube("A", (-0.3, 0, 0), 1.2)
    _ball("B", (0.5, 0, 0.2), 0.8)
    _run("lookdev.pencil_lines", **_bare(intersection=2.0, self_intersection=False))
    assert _kinds() == {"intersection"}  # two objects
    _run("lookdev.pencil_lines", **_bare(intersection=2.0, no_intersection="B.mat"))
    assert not _strokes()
    bpy.ops.object.select_all(action="DESELECT")
    for name in "AB":
        bpy.data.objects[name].select_set(True)
    bpy.context.view_layer.objects.active = bpy.data.objects["A"]
    bpy.ops.object.join()
    _run("lookdev.pencil_lines", **_bare(intersection=2.0, self_intersection=False))
    assert not _strokes()
    _run("lookdev.pencil_lines", **_bare(intersection=2.0))
    assert _kinds() == {"intersection"}


def test_glass_shows_the_lines_behind_it_and_masks_hide_dashes(enabled):
    _camera()
    _cube("Back", (0, 2, 0), 1.0)
    _ball("Front", (0, -2, 0), 1.6)
    _run("lookdev.pencil_lines", name="后", objects="Back", **_bare(outline=2.0))
    _run("lookdev.pencil_lines", name="前", objects="Front", **_bare(outline=2.0))
    assert not _strokes("后")
    _run("lookdev.pencil_lines", name="后", objects="Back", see_through="Front.mat", **_bare(outline=2.0))
    assert _kinds("后") == {"outline"}
    _run("lookdev.pencil_lines", name="后", objects="Back", **_bare(outline=2.0, hidden=1.0))
    assert _strokes("后", hidden=True)
    _run("lookdev.pencil_lines", name="前", objects="Front", mask_hidden=True, **_bare(outline=2.0))
    assert not _strokes("后", hidden=True)


def test_every_kind_can_have_a_pen_of_its_own(enabled):
    _camera()
    _cube("Box")
    assert "没有这支笔" in _says("lookdev.pencil_lines", pens="硬边=棕笔")
    _run("lookdev.pencil_pen", name="棕笔", color="#FF0000", width=5.0, taper=0.0)
    _run("lookdev.pencil_lines", pens="硬边=棕笔", **_bare(outline=2.0, hard=1.0))
    found = {k: (r.max(), c[0]) for k, _, r, c in _strokes()}
    assert found["hard"][0] == pytest.approx(2.5 * found["outline"][0], rel=0.01)
    assert found["hard"][1] == pytest.approx((1, 0, 0), abs=0.01) and found["outline"][1][0] < 0.1
    _run("lookdev.pencil_pen", name="棕笔", color="#0000FF", width=5.0)  # what uses it follows
    assert next(c[0] for k, _, _, c in _strokes() if k == "hard") == pytest.approx((0, 0, 1), abs=0.01)


def test_objects_side_by_side_share_a_stroke_when_welded(enabled):
    _camera()
    _cube("Left", (-0.5, 0, 0), 1.0, (0, 0, 0))
    _cube("Right", (0.5, 0, 0), 1.0, (0, 0, 0))

    def longest():
        return max(np.ptp(p[:, 0]) for _, p, _, _ in _strokes())

    _run("lookdev.pencil_lines", **_bare(outline=2.0))
    assert longest() == pytest.approx(1.0, abs=0.05)
    _run("lookdev.pencil_lines", **_bare(outline=2.0, weld=True))
    assert longest() == pytest.approx(2.0, abs=0.05)


def _pixels(file):
    image = bpy.data.images.load(str(file))
    image.colorspace_settings.name = "Non-Color"
    return np.array(image.pixels[:]).reshape(image.size[1], image.size[0], 4)


def test_lines_come_out_alone_and_the_scene_is_as_before(enabled):
    _camera()
    box = _cube("Box")
    _run("lookdev.pencil_lines", outline=9.0, hidden=0.5, color="#FF0000")
    scene = bpy.context.scene
    before = (scene.render.film_transparent, scene.render.filepath, box.is_holdout, box.hide_render)
    picture = _pixels(_run("lookdev.pencil_render", which="看得见的").outputs["file"])
    assert before == (scene.render.film_transparent, scene.render.filepath, box.is_holdout, box.hide_render)
    assert picture[100, 60, 3] == 0 and picture[0, 0, 3] == 0  # neither the box nor the ground
    solid = picture[picture[..., 3] > 0.9]
    assert len(solid) > 50 and solid[:, 0].min() > 0.9 and solid[:, 1].max() < 0.1

    out = _run("lookdev.pencil_render", format="SVG", kinds="外轮廓").outputs
    text = Path(out["file"]).read_text("utf-8")
    assert text.count("<path") == out["strokes"] and "硬边" not in text and 'fill="#FF0000"' in text
    # The vector lines lie where the picture shows them.
    at = np.array([p.split() for d in re.findall(r'd="M(.*?)Z"', text) for p in d.split("L")], float)
    rows, columns = np.nonzero(picture[::-1, :, 3] > 0.5)
    assert at.min(0) == pytest.approx((columns.min(), rows.min()), abs=2.5)
    assert at.max(0) == pytest.approx((columns.max(), rows.max()), abs=2.5)


def test_vector_lines_follow_a_set_that_was_moved(enabled):
    _camera()
    _cube("Box", size=0.8)
    _run("lookdev.pencil_lines", **_bare(outline=6.0))
    for obj in pencil.objects_of(bpy.context.scene):
        obj.location, obj.scale = (0.3, 0.0, 0.2), (1.5, 1.5, 1.5)
    rows, columns = np.nonzero(_pixels(_run("lookdev.pencil_render").outputs["file"])[::-1, :, 3] > 0.5)
    text = Path(_run("lookdev.pencil_render", format="SVG").outputs["file"]).read_text("utf-8")
    at = np.array([p.split() for d in re.findall(r'd="M(.*?)Z"', text) for p in d.split("L")], float)
    assert at.min(0) == pytest.approx((columns.min(), rows.min()), abs=2.5)
    assert at.max(0) == pytest.approx((columns.max(), rows.max()), abs=2.5)


def test_zone_colours_are_converted_once(enabled, monkeypatch):
    # A working space other than Rec.709, told by a mark each conversion leaves.
    monkeypatch.setattr(toon_nodes, "scene_color", lambda c: (*(0.5 * n for n in c[:3]), 1.0))
    _camera()
    _cube("Box")
    _run(
        "lookdev.pencil_zones",
        objects="Box",
        zones=2,
        colors="#FF0000,#00FF00",
        stroke_color="#0000FF",
        stroke_size=0.1,
    )
    tree = pencil_zones.zone_node(bpy.data.objects["Box"].material_slots[0].material).node_tree
    found = {
        tuple(round(n, 3) for n in s.default_value[:3])
        for node in tree.nodes
        if node.type == "MIX"
        for s in node.inputs
        if s.type == "RGBA"
    }
    assert {(0.5, 0, 0), (0, 0.5, 0), (0, 0, 0.5)} <= found


def test_a_set_taken_away_without_a_camera_gives_its_objects_back(enabled):
    _camera()
    _cube("Box")
    scene = bpy.context.scene
    cam = scene.camera
    _run("lookdev.pencil_lines", **_bare(outline=2.0))
    count = len(_strokes())
    _run("lookdev.pencil_lines", **_bare(name="乙", objects="Box", outline=2.0))
    scene.camera = None
    scene.collection.objects.unlink(cam)
    _run("lookdev.pencil_remove", name="乙")
    scene.collection.objects.link(cam)
    scene.camera = cam
    _run("lookdev.pencil_render")
    assert count and len(_strokes()) == count


@pytest.mark.parametrize("was", [False, True])
def test_paper_turns_compositing_on_for_as_long_as_it_lies(enabled, was):
    _camera()
    render = bpy.context.scene.render
    render.use_compositing = was
    for style in ("水彩", "水粉"):
        _run("lookdev.pencil_paint", style=style)
        assert render.use_compositing
        render.use_compositing = False  # switched off by hand to look without it
    _run("lookdev.pencil_paint", style="去掉")
    assert render.use_compositing == was


def test_zones_are_flat_and_come_off_again(enabled, tmp_path):
    _camera()
    ball = _ball("Ball", radius=1.4)
    source = ball.data.materials[0]
    colors = {"colors": "#404040,#808080,#FFFFFF", "cuts": "0.3,0.5", "highlight": 0.0}
    scene = bpy.context.scene

    def shades(**more):
        _run("lookdev.pencil_zones", objects="Ball", **(colors | more))
        scene.render.filepath = str(tmp_path / "zones.png")
        bpy.ops.render.render(write_still=True)
        inside = _pixels(tmp_path / "zones.png")[40:160, 60:140, 0].ravel()
        return inside

    _run("lookdev.toon_light", azimuth=1.4, elevation=0.3)
    plain = shades()
    _, count = np.unique(np.round(plain, 1), return_counts=True)
    assert sum(count > 300) == 3 and np.sort(count)[-3:].sum() > 0.9 * count.sum()
    assert (
        shades(stroke_size=12.0, stroke_space=16.0, stroke_color="#000000").mean() < plain.mean() - 0.01
    )  # strokes over the shade
    assert pencil_zones.zone_node(ball.material_slots[0].material)
    _run("lookdev.pencil_zones", objects="Ball", remove=True)
    assert toon_ops._materials(ball) == [source]


def test_settings_stay_with_the_set(enabled):
    _camera()
    _cube("Box")
    _run("lookdev.pencil_lines", outline=7.0)
    _run("lookdev.pencil_lines", name="二", number=2)
    sets = pencil.owned(bpy.context.scene)
    assert list(sets) == ["主线", "二"] and sets["主线"]["outline"] == 7.0
    assert json.loads(pencil.objects_of(bpy.context.scene, "二")[0][pencil.OWN])["number"] == 2


def test_a_deleted_object_does_not_hold_up_the_others(enabled):
    _camera()
    _cube("Gone")
    _ball("Ball")
    _run("lookdev.pencil_lines", name="一", objects="Gone")
    bpy.data.objects.remove(bpy.data.objects["Gone"])
    _run("lookdev.pencil_lines", **_bare(outline=2.0))
    assert len(_strokes()) == 1 and not _strokes("一")


def test_line_colour_follows_a_painted_surface(enabled):
    _camera()
    box = _cube("Box")
    image = bpy.data.images.new("paint", 32, 32)
    image.pixels.foreach_set(np.tile(np.float32([0.2, 0.8, 0.2, 1.0]), 32 * 32))
    tree = box.data.materials[0].node_tree
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    tree.links.new(node.outputs[0], tree.nodes["Principled BSDF"].inputs["Base Color"])
    _run("lookdev.pencil_lines", **_bare(outline=2.0, tint=1.0))
    red, green, _ = _strokes()[0][3][0]
    assert green == pytest.approx(0.32 * 0.604, abs=0.02) and red < 0.1 * green


def test_the_hand_draws_again_every_few_frames(enabled):
    _camera()
    _cube("Box")
    _run("lookdev.pencil_lines", **_bare(hard=2.0, wobble=6.0, redraw=3))

    def at(frame):
        bpy.context.scene.frame_set(frame)
        return np.concatenate([p for _, p, _, _ in _strokes()])

    first, same, other = at(3), at(5), at(6)
    assert np.allclose(first, same) and not np.allclose(first, other, atol=1e-3)


def _shot(file):
    bpy.context.scene.render.filepath = str(file)
    bpy.ops.render.render(write_still=True)
    return _pixels(file)


def test_paper_goes_on_last_and_comes_off_clean(enabled, tmp_path):
    _camera()
    _ball("Ball")
    _run("lookdev.toon_light")
    scene = bpy.context.scene
    plain = _shot(tmp_path / "plain.png")
    seen = {}
    for style in pencil_paint.STYLES:
        _run("lookdev.pencil_paint", style=style)
        _run("lookdev.pencil_paint", style=style)  # again replaces it, it does not pile up
        assert sum(n.type == "GROUP" for n in scene.compositing_node_group.nodes) == 1
        seen[style] = _shot(tmp_path / f"{style}.png")
        assert np.abs(seen[style] - plain).mean() > 0.01
    assert np.abs(seen["水彩"] - seen["水粉"]).mean() > 0.01
    assert _run("lookdev.pencil_paint", style="去掉").outputs["removed"]
    assert scene.compositing_node_group is None
    assert not [g for g in bpy.data.node_groups if g.name.startswith(pencil_paint.NAME)]
    assert np.abs(_shot(tmp_path / "after.png") - plain).max() < 0.02
    assert not _run("lookdev.pencil_paint", style="去掉").outputs["removed"]


def test_paper_leaves_other_compositing_alone(enabled):
    _camera()
    _ball("Ball")
    scene = bpy.context.scene
    tree = scene.compositing_node_group = bpy.data.node_groups.new("own", "CompositorNodeTree")
    tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    layers, blur, out = (
        tree.nodes.new(kind) for kind in ("CompositorNodeRLayers", "CompositorNodeBlur", "NodeGroupOutput")
    )
    tree.links.new(layers.outputs[0], blur.inputs[0])
    assert "没有接到输出" in _says("lookdev.pencil_paint")
    tree.links.new(blur.outputs[0], out.inputs[0])
    _run("lookdev.pencil_paint")
    paper = out.inputs[0].links[0].from_node
    assert paper.inputs[0].links[0].from_node == blur
    _run("lookdev.pencil_paint", style="去掉")
    assert scene.compositing_node_group == tree and len(tree.nodes) == 3
    assert out.inputs[0].links[0].from_node == blur


def test_dabs_break_up_the_tone_and_ragged_the_rim(enabled, tmp_path):
    _camera()
    _ball("Ball")
    _run("lookdev.toon_light")
    bpy.context.scene.render.film_transparent = True
    looks = {"flat": {}, "dabs": {"dabs": 1.0, "dab_size": 4.0}, "ragged": {"ragged": 1.2, "dab_size": 4.0}}
    seen = {}
    for name, more in looks.items():
        _run("lookdev.pencil_zones", objects="Ball", highlight=0.0, **more)
        seen[name] = _shot(tmp_path / f"{name}.png")
    # Flat zones put most of the ball on one value; no two dabs are quite the same.
    most = {
        name: np.unique((p[60:140, 60:140, 0] * 255).round(), return_counts=True)[1].max() / 6400
        for name, p in seen.items()
    }
    assert most["flat"] > 0.4 and most["dabs"] < 0.5 * most["flat"], most
    cover = {name: (p[..., 3] > 0.5).mean() for name, p in seen.items()}
    assert cover["dabs"] == pytest.approx(cover["flat"], abs=0.002)
    assert 0.6 * cover["flat"] < cover["ragged"] < 0.97 * cover["flat"]
    assert (seen["ragged"][90:110, 90:110, 3] > 0.99).all()  # only the rim, not the middle


def test_the_landscape_has_everything_it_paints(enabled):
    objects = pencil_scene.landscape(bpy.context.scene, 320)
    assert {o.name.split(".")[0] for o in objects} == set(pencil_scene.PAINTED)
    assert set(pencil_scene.LINED) <= set(pencil_scene.PAINTED)
    for kind, look in pencil_scene.PAINTED.items():
        one = next(o.name for o in objects if o.name.startswith(kind))
        _run("lookdev.pencil_zones", objects=one, **pencil_scene.GOUACHE, **look)


def _loop(**how):
    """Points, widths and colours of the outline of a ball drawn in one even stroke."""
    _run("lookdev.pencil_lines", objects="球", **(_bare(outline=4.0) | how))
    return _strokes()


def test_an_offset_moves_the_line_by_as_many_pixels():
    _camera()
    _ball("球")
    pixel = 4.0 / 480  # the picture is 4 units and, by the reckoning of the pens, 480 pixels high

    def size(strokes):
        points = np.concatenate([s[1] for s in strokes])
        return np.linalg.norm(points[:, [0, 2]], axis=1).mean(), points[:, [0, 2]].mean(0)

    plain, middle = size(_loop())
    for way in (10.0, -10.0):
        assert size(_loop(shift=way))[0] - plain == pytest.approx(way * pixel, abs=0.3 * pixel)
    moved = size(_loop(shift_x=12.0, shift_y=-6.0))[1] - middle
    assert moved == pytest.approx([12 * pixel, -6 * pixel], abs=0.5 * pixel)


def test_closed_lines_run_the_way_asked_for():
    _camera()
    _ball("球")
    turns = []
    for way in ("顺时针", "逆时针"):
        x, z = _loop(direction=way)[0][1][:, [0, 2]].T
        turns.append(np.sum(x[:-1] * z[1:] - x[1:] * z[:-1]))
    assert turns[0] < 0 < turns[1]


def test_dashes_can_start_later_and_differ():
    _camera()
    _ball("球")
    lengths = {}
    for vary in (0.0, 0.8):
        strokes = _loop(dash=20.0, dash_gap=10.0, dash_vary=vary)
        lengths[vary] = [np.linalg.norm(np.diff(s[1], axis=0), axis=1).sum() for s in strokes]
    assert np.std(lengths[0.8]) > 2 * np.std(lengths[0.0])
    first, later = (_loop(dash=20.0, dash_gap=10.0, dash_start=k)[0][1] for k in (0.0, 15.0))
    assert np.linalg.norm(first[-1] - first[0]) > 2 * np.linalg.norm(later[-1] - later[0])


def test_pictures_give_width_and_colour(tmp_path):
    _camera()
    _ball("球")
    rows = np.ones((32, 2, 4), np.float32)
    rows[:16, :, :3] = 0.0
    image = bpy.data.images.new("halves", 2, 32)
    image.pixels.foreach_set(rows.ravel())
    image.filepath_raw, image.file_format = str(tmp_path / "halves.png"), "PNG"
    image.save()
    _, points, radii, colors = _loop(width_image=image.filepath_raw, color_image=image.filepath_raw)[0]
    top, bottom = np.abs(points[:, 2] - 0.6) < 0.2, np.abs(points[:, 2] + 0.6) < 0.2
    assert radii[top].min() > 5 * radii[bottom].max()
    assert colors[top][:, :3].min() > 0.8 > 0.2 > colors[bottom][:, :3].max()
    assert "找不到图片" in _says("lookdev.pencil_lines", width_image=str(tmp_path / "gone.png"))


def test_distance_can_thin_lines_along_a_curve():
    _camera()
    _ball("球")
    far = {"near": 5.0, "far": 15.0, "far_width": 0.0}
    straight, late = (_loop(far_curve=k, **far)[0][2].mean() for k in (1.0, 3.0))
    whole = _loop()[0][2].mean()
    assert straight / whole == pytest.approx(0.5, abs=0.03)
    assert late / whole == pytest.approx(1 - 0.5**3, abs=0.03)


def test_line_sets_of_an_older_version_can_be_drawn_again():
    _camera()
    _ball("球")
    _loop()
    obj = pencil.objects_of(bpy.context.scene)[0]
    old = json.loads(obj[pencil.OWN])
    for key in ("shift", "direction", "dash_vary", "width_image", "far_curve"):
        del old[key]
    obj[pencil.OWN] = json.dumps(old)
    _ball("新", (0, 0, 1))
    _run("lookdev.pencil_lines", name="第二", objects="新")
    assert _strokes()


def test_a_broad_nib_is_thin_along_its_edge():
    _camera()
    _ball("球")
    _, points, radii, _ = _loop(flat=1.0, flat_angle=0.0, shortest=0.0)[0]
    top, side = np.abs(points[:, 0]) < 0.05, np.abs(points[:, 2]) < 0.05
    assert radii[top].max() < 0.1 * radii[side].min()


def test_pressure_can_be_written_as_points():
    _camera()
    _ball("球")
    radii = _loop(pressure_curve="0=0.2,0.5=1,1=0.2", taper=1.0)[0][2]
    assert radii[len(radii) // 2] / radii[0] == pytest.approx(5, rel=0.05)
    assert "0=0.2,0.5=1,1=0" in _says("lookdev.pencil_lines", pressure_curve="重,轻")


def _sets():
    return {name: s["order"] for name, s in pencil.owned(bpy.context.scene).items()}


def test_a_failed_redraw_keeps_the_sets(enabled, monkeypatch):
    _camera()
    _cube("Box")
    _run("lookdev.pencil_lines", name="甲", outline=2.0)
    _run("lookdev.pencil_lines", name="乙", outline=3.0)
    kinds = [getattr(bpy.data, kind) for kind in pencil.MADE]
    before, had = _sets(), [sorted(i.name for i in kind) for kind in kinds]
    real = pencil._draw

    def draw(scene, camera, v, *rest):
        if v["name"] == "乙":
            raise ValueError("画到一半")
        return real(scene, camera, v, *rest)

    monkeypatch.setattr(pencil, "_draw", draw)
    assert "画到一半" in _says("lookdev.pencil_lines", name="丙", outline=1.0)
    assert "画到一半" in _says("lookdev.pencil_remove", name="甲")
    assert _sets() == before and [sorted(i.name for i in kind) for kind in kinds] == had
    monkeypatch.undo()
    _run("lookdev.pencil_lines", name="甲", outline=1.0)
    assert [sorted(i.name for i in kind) for kind in kinds] == had  # no numbers are left on the names
    assert _strokes("甲")


def test_a_set_outlives_the_thing_it_measures_from(enabled):
    _camera()
    _cube("Box")
    goal = bpy.data.objects.new("Goal", None)
    bpy.context.scene.collection.objects.link(goal)
    _run("lookdev.pencil_lines", name="甲", measure="Goal", near=1.0, far=20.0)
    bpy.data.objects.remove(goal)
    _run("lookdev.pencil_lines", name="乙")
    assert list(_sets()) == ["甲", "乙"] and _strokes("甲")


@pytest.mark.parametrize("surface", ["zones", "painted"])
def test_a_set_of_a_material_follows_it_into_ours_and_back(enabled, surface):
    _camera()
    _cube("Box")
    _cube("Other", at=(1.4, 0, 0))
    if surface == "zones":
        cover = ("lookdev.pencil_zones", {"objects": "Box"})
    else:
        sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
        bpy.context.scene.collection.objects.link(sun)
        cover = ("lookdev.painted_surface", {"objects": "Box", "kind": "木"})
    _run("lookdev.pencil_lines", **_bare(outline=2.0, materials="Box.mat"))
    count = len(_strokes())
    assert count
    _run(cover[0], **cover[1])
    assert len(_strokes()) == count
    _run("lookdev.pencil_lines", **_bare(outline=2.0, materials="Box.mat"))
    assert len(_strokes()) == count
    _run(cover[0], **cover[1], remove=True)
    assert len(_strokes()) == count
    # The same when it was asked for by the name of ours: painted again, and taken off.
    _run(cover[0], **cover[1])
    ours = bpy.data.objects["Box"].material_slots[0].material.name
    assert ours != "Box.mat"
    _run("lookdev.pencil_lines", **_bare(outline=2.0, materials=ours))
    _run(cover[0], **cover[1])
    assert len(_strokes()) == count
    _run(cover[0], **cover[1], remove=True)
    assert len(_strokes()) == count
    bpy.data.objects.remove(bpy.data.objects["Box"])
    _run("lookdev.pencil_lines", name="乙", objects="Other")
    assert not _strokes()  # its material is gone: it draws nothing, not everything


def _line_share(tmp_path):
    """How much of a plain render of the scene changes when the lines are hidden."""
    scene, seen = bpy.context.scene, []
    for hide in (False, True):
        for obj in pencil.objects_of(scene):
            obj.hide_render = hide
        scene.render.filepath = str(tmp_path / "whole.png")
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(scene.render.filepath, check_existing=False)
        seen.append(np.array(image.pixels[:]).reshape(-1, 4))
        bpy.data.images.remove(image)
    for obj in pencil.objects_of(scene):
        obj.hide_render = False
    return float((np.abs(seen[0] - seen[1]).max(1) > 0.1).mean())


@pytest.mark.parametrize("ours", [False, True])
@pytest.mark.parametrize("lost", [False, True])
def test_a_change_without_a_camera_reaches_the_lines(enabled, tmp_path, ours, lost):
    _camera()
    _cube("Box")
    scene = bpy.context.scene
    cam = scene.camera
    if ours:
        _run("lookdev.pencil_zones", objects="Box")
    name = bpy.data.objects["Box"].material_slots[0].material.name
    _run("lookdev.pencil_lines", **_bare(outline=8.0, color="#00FF00", materials=name))
    count = len(_strokes())
    before = _line_share(tmp_path)
    if lost:
        bpy.data.objects.remove(cam)
    scene.camera = None
    _run("lookdev.pencil_zones", objects="Box", remove=ours, stroke_size=0.0, edge=0.0)
    assert pencil.owned(scene)["主线"]["materials"] == "Box.mat"
    if lost:  # lines for another camera are drawn when they are asked for
        _camera()
        _run("lookdev.pencil_render")
    else:  # the plain render of the scene finds them drawn already
        scene.camera = cam
    assert count and len(_strokes()) == count
    assert before > 0.005 and _line_share(tmp_path) > 0.7 * before  # what lies under them has changed too


def test_zones_that_make_no_sense_leave_the_scene_alone(enabled):
    _camera()
    _cube("Box")
    scene = bpy.context.scene
    world, count = scene.world, len(scene.objects)
    assert "从小到大" in _says("lookdev.pencil_zones", cuts="0.6,0.2")
    assert scene.world == world and len(scene.objects) == count


def test_a_brush_picture_is_looked_for_in_the_project(enabled, tmp_path, monkeypatch):
    _camera()
    _cube("Box")
    home, away = tmp_path / "project", tmp_path / "elsewhere"
    for folder, side in ((home, 8), (away, 4)):
        folder.mkdir()
        image = bpy.data.images.new("dab", side, side)
        image.filepath_raw, image.file_format = str(folder / "dab.png"), "PNG"
        image.save()
        bpy.data.images.remove(image)
    monkeypatch.chdir(away)
    monkeypatch.setattr(prefs, "project_root", lambda *_: home)
    _run("lookdev.pencil_lines", brush_map="dab.png")
    ink = pencil.objects_of(bpy.context.scene)[0].data.materials[0].grease_pencil
    assert ink.stroke_image.size[0] == 8


def test_paper_leaves_what_was_built_on_it(enabled):
    _camera()
    scene = bpy.context.scene
    _run("lookdev.pencil_paint", style="水彩")
    _run("lookdev.pencil_paint", style="去掉")
    assert scene.compositing_node_group is None
    _run("lookdev.pencil_paint", style="水彩")
    tree = scene.compositing_node_group
    out = next(n for n in tree.nodes if n.type == "GROUP_OUTPUT")
    blur = tree.nodes.new("CompositorNodeBlur")
    paper = out.inputs[0].links[0].from_node
    tree.links.new(paper.outputs[0], blur.inputs[0])
    tree.links.new(blur.outputs[0], out.inputs[0])
    _run("lookdev.pencil_paint", style="水粉")
    _run("lookdev.pencil_paint", style="去掉")
    assert scene.compositing_node_group == tree
    assert out.inputs[0].links[0].from_node == blur and blur.inputs[0].links[0].from_node.type == "R_LAYERS"


@pytest.mark.parametrize("change", ["bypass", "mute", "layer"])
def test_paper_sees_that_the_wires_were_changed(enabled, change):
    _camera()
    scene = bpy.context.scene
    _run("lookdev.pencil_paint", style="水彩")
    tree = scene.compositing_node_group
    out = next(n for n in tree.nodes if n.type == "GROUP_OUTPUT")
    paper = out.inputs[0].links[0].from_node
    layers = paper.inputs[0].links[0].from_node
    if change == "bypass":  # as many wires as before, but the paper leads nowhere
        tree.links.new(layers.outputs["Image"], out.inputs[0])
        assert len(tree.links) == 2
    elif change == "mute":
        paper.mute = True
    else:
        scene.view_layers.new("更多")
        layers.layer = "更多"
    _run("lookdev.pencil_paint", style="去掉")
    assert scene.compositing_node_group == tree
    assert [n.type for n in tree.nodes if n not in (layers, out)] == []
    assert out.inputs[0].links[0].from_node == layers


def test_paper_that_was_taken_out_of_use_can_go(enabled):
    _camera()
    _run("lookdev.pencil_paint", style="水彩")
    tree = bpy.context.scene.compositing_node_group
    out = next(n for n in tree.nodes if n.type == "GROUP_OUTPUT")
    paper = out.inputs[0].links[0].from_node
    layers = paper.inputs[0].links[0].from_node
    tree.links.new(layers.outputs["Image"], out.inputs[0])
    tree.links.remove(paper.inputs[0].links[0])
    _run("lookdev.pencil_paint", style="去掉")
    assert out.inputs[0].links[0].from_node == layers and len(tree.nodes) == 2


def test_lines_alone_put_the_output_back(enabled):
    _camera(size=32)
    _cube("Box")
    _run("lookdev.pencil_lines")
    image = bpy.context.scene.render.image_settings
    image.file_format, image.color_depth, image.color_mode = "OPEN_EXR", "32", "RGB"
    result = _run("lookdev.pencil_render")
    assert (image.file_format, image.color_depth, image.color_mode) == ("OPEN_EXR", "32", "RGB")
    assert Path(result.outputs["file"]).name in result.message


@pytest.mark.parametrize("mark", [toon_nodes.THROUGH_ATTR, toon_nodes.SHELL_ATTR])
def test_copies_made_for_show_get_no_line(enabled, mark):
    """The eyes moved in front of the bangs, and fur shells, carry their attribute. Here one stands aside."""
    _camera()
    group = bpy.data.node_groups.new("copy", "GeometryNodeTree")
    for way, kind in (("INPUT", "NodeSocketGeometry"), ("OUTPUT", "NodeSocketGeometry")):
        group.interface.new_socket("Geometry", in_out=way, socket_type=kind)
    nodes, link = group.nodes, group.links.new
    source, out = nodes.new("NodeGroupInput"), nodes.new("NodeGroupOutput")
    moved = nodes.new("GeometryNodeTransform")
    moved.inputs["Translation"].default_value = (1.5, 0, 0)
    stored = nodes.new("GeometryNodeStoreNamedAttribute")
    stored.inputs["Name"].default_value, stored.inputs["Value"].default_value = mark, 1.0
    join = nodes.new("GeometryNodeJoinGeometry")
    link(source.outputs[0], moved.inputs["Geometry"])
    link(moved.outputs[0], stored.inputs["Geometry"])
    link(stored.outputs[0], join.inputs[0])
    link(source.outputs[0], join.inputs[0])
    link(join.outputs[0], out.inputs[0])
    _ball("Ball", at=(-0.75, 0, 0), radius=0.6).modifiers.new("copy", "NODES").node_group = group
    _run("lookdev.pencil_lines", **_bare(outline=2.0))
    ((_, points, _, _),) = _strokes()
    assert points[:, 0].max() < 0  # around the ball itself, on the left
