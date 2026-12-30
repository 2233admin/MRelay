"""The stamping pen, and what differs from stroke to stroke."""

import json

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from test_pencil import _ball, _bare, _camera, _loop, _paint, _run, _says, _strokes  # noqa: E402

from mrelay.lookdev import pencil  # noqa: E402

PIXEL = 4.0 / 480


@pytest.fixture(autouse=True)
def empty(enabled):
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    _camera()
    _ball("球")


def _flat(points):
    return points[:, [0, 2]]


def _long(points):
    return np.linalg.norm(np.diff(_flat(points), axis=0), axis=1).sum()


def _middles(strokes):
    return np.array([_flat(s[1]).mean(0) for s in strokes])


def _picture(tmp_path, name, pixels):
    high, wide = pixels.shape
    image = bpy.data.images.new(name, wide, high)
    full = np.ones((high, wide, 4), np.float32)
    full[..., :3] = pixels[..., None]
    image.pixels.foreach_set(full.ravel())
    image.filepath_raw, image.file_format = str(tmp_path / f"{name}.png"), "PNG"
    image.save()
    return image.filepath_raw


def test_the_tip_is_set_down_at_even_steps():
    round_ = _long(_loop()[0][1])
    marks = _loop(stamp="一个点", stamp_space=2.0)
    assert len(marks) == pytest.approx(round_ / (8 * PIXEL), abs=2)  # a line of 4 pixels, every two widths
    assert max(_long(s[1]) for s in marks) < 0.1 * PIXEL  # dots, not dashes
    apart = np.linalg.norm(_middles(marks), axis=1)
    assert apart.std() < 0.01
    thrown = np.linalg.norm(_middles(_loop(stamp="一个点", stamp_space=2.0, stamp_scatter=3.0)), axis=1)
    assert thrown.std() > 4 * PIXEL


def test_the_tip_can_be_long_and_turned():
    def leans(**how):
        marks = _loop(stamp="一个点", stamp_space=2.0, stamp_stretch=6.0, **how)
        ways = np.array([_flat(s[1])[-1] - _flat(s[1])[0] for s in marks])
        assert np.linalg.norm(ways, axis=1).mean() == pytest.approx(20 * PIXEL, rel=0.05)
        return ways / np.linalg.norm(ways, axis=1, keepdims=True), _middles(marks)

    ways, middles = leans(stamp_follow=False, stamp_angle=0.5)
    assert ways == pytest.approx(np.tile([np.cos(0.5), np.sin(0.5)], (len(ways), 1)), abs=0.01)
    ways, middles = leans()
    out = middles / np.linalg.norm(middles, axis=1, keepdims=True)
    assert np.abs((ways * out).sum(1)).max() < 0.1  # along the line of a round thing
    ways, middles = leans(stamp_angle=np.pi / 2)
    out = middles / np.linalg.norm(middles, axis=1, keepdims=True)
    assert np.abs((ways * out).sum(1)).min() > 0.98  # across it


def test_the_tip_can_be_a_cluster_or_have_grooves():
    plain = _loop(stamp="一个点", stamp_space=4.0)
    cluster = _loop(stamp="一簇点", stamp_space=4.0, stamp_points=7, stamp_point_size=0.2)
    assert len(cluster) == 7 * len(plain)
    assert max(s[2].max() for s in cluster) <= 0.21 * plain[0][2].max()
    split = _loop(stamp="一个点", stamp_space=4.0, stamp_groove=0.5, stamp_grooves=4)
    assert len(split) == 4 * len(plain)
    assert split[0][2].max() == pytest.approx(plain[0][2].max() / 8, rel=0.05)


def test_a_picture_can_be_the_tip(tmp_path):
    file = _picture(tmp_path, "tip", np.ones((16, 16), np.float32))
    scene = bpy.context.scene

    def ink(**how):
        _loop(color="#FF0000", stamp="一个点", stamp_space=3.0, stamp_size=3.0, **how)
        done = _run("lookdev.pencil_render").outputs["file"]
        image = bpy.data.images.load(done)
        return np.array(image.pixels[:]).reshape(scene.render.resolution_y, -1, 4)[..., 3].sum()

    dots, squares = ink(), ink(stamp_map=file)
    assert squares / dots == pytest.approx(4 / np.pi, abs=0.2)


def test_copies_can_be_even_or_missing():
    def radii(**how):
        marks = _loop(copies=5, spread=10.0, **how)
        return sorted(np.linalg.norm(_flat(s[1]), axis=1).mean() for s in marks)

    even = np.diff(radii(copies_even=True))
    assert even == pytest.approx([5 * PIXEL] * 4, abs=0.6 * PIXEL)
    counts = {len(radii(copies_vary=0.5, seed=k)) for k in range(4)}
    assert min(counts) >= 1 and len(counts) > 1 and max(counts) <= 5


def test_strokes_can_stray_and_take_their_own_colours():
    marks = _loop(copies=6, spread=0.0, shift_x_vary=20.0, color="#C04030", color_range="0.3,0,0")
    middles = _middles(marks)
    assert middles[:, 0].std() > 3 * PIXEL > 10 * middles[:, 1].std()
    assert np.array([s[3][0] for s in marks]).std(0).max() > 0.05
    assert "color_range" in _says("lookdev.pencil_lines", color_range="1,2")


def test_a_picture_can_push_the_line(tmp_path):
    file = _picture(tmp_path, "push", np.ones((4, 4), np.float32))
    plain = np.linalg.norm(_flat(_loop()[0][1]), axis=1).mean()
    pushed = np.linalg.norm(_flat(_loop(wobble_map=file, wobble_map_amount=9.0)[0][1]), axis=1).mean()
    assert abs(pushed - plain) > 5 * PIXEL
    halves = np.zeros((8, 8), np.float32)
    halves[:, 4:] = 1.0
    file = _picture(tmp_path, "halves", halves)
    _, points, radii, _ = _loop(width_image=file, uv="画面")[0]  # by where it is in the picture
    left, right = points[:, 0] < -0.5, points[:, 0] > 0.5
    assert radii[right].min() > 5 * radii[left].max()
    _, points, radii, _ = _loop(width_image=file, uv="画面", width_map_amount=0.5)[0]
    assert radii[points[:, 0] < -0.5].mean() == pytest.approx(radii[points[:, 0] > 0.5].mean() / 2, rel=0.1)


def _opacity():
    obj = pencil.objects_of(bpy.context.scene)[0]
    data = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    return np.array([p.opacity for s in data.layers[0].frames[0].drawing.strokes for p in s.points])


def test_opacity_has_curves_and_a_distance_of_its_own():
    _loop(fade_curve="0=1,0.5=0.2,1=1")
    along = _opacity()
    assert along[0] > 0.95 and along[len(along) // 2] == pytest.approx(0.2, abs=0.03)
    apart = {"near": 1.0, "far": 2.0, "far_width": 0.5, "far_opacity": 0.0}
    _loop(**apart, alpha_near=5.0, alpha_far=15.0)
    assert _opacity() == pytest.approx(0.5, abs=0.03)
    _loop(**apart, alpha_near=5.0, alpha_far=15.0, alpha_points="0=1,0.5=0.9,1=0")
    assert _opacity() == pytest.approx(0.9, abs=0.03)
    assert "alpha_points" not in _says(
        "lookdev.pencil_lines", alpha_points="1=0,0=1"
    )  # tells how to write it


def test_a_set_can_be_off_or_go_first():
    _run("lookdev.pencil_lines", name="甲", objects="球", **_bare(outline=2.0))
    _run("lookdev.pencil_lines", name="乙", objects="球", **_bare(outline=5.0))
    assert _strokes("甲") and _strokes("乙")
    _run("lookdev.pencil_lines", name="乙", objects="球", priority=1, **_bare(outline=5.0))
    assert _strokes("乙") and not _strokes("甲")
    _run("lookdev.pencil_lines", name="乙", objects="球", priority=1, on=False, **_bare(outline=5.0))
    assert _strokes("甲") and not _strokes("乙")
    assert json.loads(pencil.objects_of(bpy.context.scene, "乙")[0][pencil.OWN])["outline"] == 5.0


def test_hidden_lines_have_a_pen_of_their_own():
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0, 5, 0), rotation=(np.pi / 2, 0, 0))
    _paint(bpy.context.object, "板", (1, 1, 1, 1))
    _run(
        "lookdev.pencil_pen", name="虚笔", width=7.0, color="#00FF00", pressure="平", dash=30.0, dash_gap=5.0
    )
    _run("lookdev.pencil_lines", hidden=0.5, pens="隐藏线=虚笔", **_bare(outline=2.0, color="#FF0000"))
    seen, behind = _strokes(), _strokes(hidden=True)
    assert behind and all(s[3][0][1] > 0.9 > 0.1 > s[3][0][0] for s in behind)
    assert max(s[2].max() for s in behind) == pytest.approx(3.5 * PIXEL, rel=0.05)
    assert all(s[3][0][0] > 0.9 for s in seen)


def test_lines_come_out_as_depth_and_on_a_ground():
    _loop(color="#FF0000", outline=12.0)

    def load(**how):
        image = bpy.data.images.load(_run("lookdev.pencil_render", **how).outputs["file"])
        return np.array(image.pixels[:]).reshape(-1, 4)

    grey = load(depth=True, depth_near=5.0, depth_far=15.0)
    line = grey[grey[:, 3] > 0.99]
    assert line[:, :3].mean() == pytest.approx(0.5, abs=0.04) and np.ptp(line[:, :3], axis=1).max() < 0.02
    ground = load(background="#0000FF")
    assert ground[:, 3].min() == 1.0 and (ground[:, 2] > 0.9).mean() > 0.8
    assert (ground[:, 0] > 0.9).any()
    assert "depth_near" in _says("lookdev.pencil_render", depth=True, depth_near=9.0, depth_far=1.0)
    assert _strokes()[0][3][0][0] > 0.9  # as it was
