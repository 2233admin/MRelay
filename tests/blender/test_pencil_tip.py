"""The tip of the stamping pen, and strokes that begin, swing and repeat as asked."""

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

from test_pencil import _ball, _bare, _camera, _cube, _loop, _run, _says, _strokes  # noqa: E402

from mrelay.lookdev import pencil, pencil_stamp  # noqa: E402

PIXEL = 4.0 / 480
DOT = {"stamp": "一个点", "stamp_space": 4.0}
CLUSTER = {"stamp": "一簇点", "stamp_space": 6.0, "stamp_size": 5.0, "stamp_point_size": 0.1}


@pytest.fixture(autouse=True)
def empty(enabled):
    bpy.ops.wm.read_homefile(use_factory_startup=True, use_empty=True)
    _camera()
    _ball("球")


def _marks(**how):
    """(middle, way, width, opacity) of every mark, in pixels."""
    _loop(**how)
    out, graph = [], bpy.context.evaluated_depsgraph_get()
    for obj in pencil.objects_of(bpy.context.scene):
        for stroke in obj.evaluated_get(graph).data.layers[0].frames[0].drawing.strokes:
            ends = np.array([p.position[:] for p in stroke.points])[:, [0, 2]] / PIXEL
            first = stroke.points[0]
            out.append((ends.mean(0), ends[-1] - ends[0], 2 * first.radius / PIXEL, first.opacity))
    return [np.array(x) for x in zip(*out, strict=True)]


def _tip(**how):
    """The picture that is stamped, as how much ink lies where."""
    _loop(**DOT | how)
    pens = [m.grease_pencil for o in pencil.objects_of(bpy.context.scene) for m in o.data.materials]
    image = next(p.stroke_image for p in pens if p and p.stroke_image)
    return pencil_stamp.pixels_of(image)[..., 3]


def _file(tmp_path, pixels):
    image = bpy.data.images.new("tip", pixels.shape[1], pixels.shape[0])
    full = np.ones((*pixels.shape, 4), np.float32)
    full[..., :3] = pixels[..., None]
    image.pixels.foreach_set(full.ravel())
    image.filepath_raw, image.file_format = str(tmp_path / "tip.png"), "PNG"
    image.save()
    return image.filepath_raw


def test_a_loop_has_no_two_marks_where_it_closes():
    middle, *_ = _marks(**DOT)
    apart = np.linalg.norm(np.roll(middle, 1, axis=0) - middle, axis=1)
    assert np.ptp(apart) < 0.1 * apart.mean()


def test_a_tip_can_fade_towards_its_rim():
    middle, _, wide, _ = _marks(**DOT)
    many, _, wider, ink = _marks(**DOT, stamp_fade_start=0.2, stamp_fade_end=0.8)
    assert len(many) == pencil_stamp.RINGS * len(middle)
    assert wider.max() < 0.8 * wide[0] and wider.min() > 0.2 * wide[0]
    one = np.linalg.norm(many - many[0], axis=1) < 0.01
    held = [1 - np.prod(1 - ink[one & (wider > r * wide[0])]) for r in (0.1, 0.5, 0.9)]
    assert held == pytest.approx([1.0, 0.5, 0.0], abs=0.01)  # all there, half, none


def test_a_tip_can_fade_towards_its_middle():
    ink = _tip(stamp_fade_end=0.0)
    row = ink[len(ink) // 2]
    assert row[len(row) // 2] < 0.02 and row[4] > 0.9 and row[len(row) // 4] == pytest.approx(0.5, abs=0.02)


def test_points_of_a_cluster_can_stand_in_rows():
    def spread(**how):
        _, _, wide, _ = _marks(**CLUSTER, stamp_point_vary=0.0, stamp_follow=False, **how)
        return wide

    assert np.ptp(spread()) < 1e-3
    how = CLUSTER | {"stamp_point_vary": 0.0, "stamp_follow": False, "stamp_space": 40.0}
    middle, *_ = _marks(**how, stamp_gap_x=0.25, stamp_gap_y=0.5)
    # A tip of 20 pixels: 5 across and 3 up, without what lies outside the circle.
    one = middle[np.linalg.norm(middle - middle[0], axis=1) < 25]
    x, y = (np.unique(one[:, k].round(1)) for k in (0, 1))
    assert np.diff(x) == pytest.approx([5.0] * 4, abs=0.1) and np.diff(y) == pytest.approx(
        [10.0] * 2, abs=0.1
    )
    assert len(one) == 7
    stray, *_ = _marks(**how, stamp_gap_x=0.25, stamp_gap_y=0.5, stamp_gap_x_vary=1.0)
    stray = stray[: len(middle)] - middle
    assert np.abs(stray[:, 0]).max() > 1.0 > 0.01 > np.abs(stray[:, 1]).max()


def test_a_cluster_can_fade_and_has_a_limit():
    *_, ink = _marks(**CLUSTER, stamp_gap_x=0.2, stamp_fade_start=0.0)
    assert ink.max() > 0.98 and ink.min() < 0.12
    assert "太密" in _says("lookdev.pencil_lines", stamp="一簇点", stamp_gap_x=0.01)


def test_grooves_can_differ_but_run_on_from_mark_to_mark():
    how = DOT | {"stamp_size": 5.0, "stamp_groove": 0.5, "stamp_grooves": 5}
    _, _, wide, _ = _marks(**how)
    assert np.ptp(wide) < 1e-3
    _, _, wide, _ = _marks(**how, stamp_groove_vary=1.0)
    assert len(np.unique(wide.round(3))) in (4, 5)  # one width for every hair, the same in all marks


def test_a_picture_can_be_long_turned_and_weaker(tmp_path):
    flag = np.zeros((32, 32), np.float32)
    flag[:, 24:] = 1.0
    file = _file(tmp_path, flag)
    _, way, plain, _ = _marks(**DOT, stamp_map=file, stamp_follow=False, stamp_angle=2.5)
    way /= np.linalg.norm(way, axis=1, keepdims=True)  # the picture lies along it, all the way round
    assert way == pytest.approx(np.tile([np.cos(2.5), np.sin(2.5)], (len(way), 1)), abs=0.01)
    _, _, wide, _ = _marks(**DOT, stamp_map=file, stamp_stretch=3.0)
    assert wide.mean() == pytest.approx(3 * plain.mean(), rel=0.01)
    ink = _tip(stamp_map=file, stamp_stretch=3.0)
    high, across = ink[:, -4], ink[len(ink) // 2]
    assert (high > 0.5).mean() == pytest.approx(1 / 3, abs=0.03)
    assert (across > 0.5).mean() == pytest.approx(1 / 4, abs=0.03) and across[4] < 0.01
    ink = _tip(stamp_map=file, stamp_map_amount=0.4)
    assert (ink.min(), ink.max()) == pytest.approx((0.6, 1.0), abs=0.01)


@pytest.mark.parametrize("amount", [1.0, 0.25])
def test_the_picture_of_a_brush_can_be_weaker(amount):
    _loop(brush="毛笔", brush_amount=amount)
    pens = [m.grease_pencil for o in pencil.objects_of(bpy.context.scene) for m in o.data.materials]
    ink = pencil_stamp.pixels_of(next(p.stroke_image for p in pens if p and p.stroke_image))[..., 3]
    assert (ink.min(), ink.max()) == pytest.approx((1 - amount, 1.0), abs=0.01)


def test_a_line_can_be_repeated_more_often_by_chance():
    counts = {len(_loop(copies=2, copies_more=4, seed=k)) for k in range(8)}
    assert min(counts) >= 2 and max(counts) <= 6 and len(counts) > 2
    lone = {len(_loop(copies_more=1, copies_even=True, seed=k)) for k in range(8)}
    assert lone == {1, 2}


def test_all_strokes_can_swing_alike():
    def shapes(**how):
        found = _loop(copies=3, copies_even=True, spread=0.0, wobble=6.0, **how)
        return [np.linalg.norm(s[1][:, [0, 2]], axis=1) / PIXEL for s in found]

    one, *others = shapes(wobble_phase_vary=0.0)
    assert np.ptp(one) > 1 and all(np.abs(one - o).max() < 0.01 for o in others)
    one, *others = shapes()
    assert all(np.abs(one - o).max() > 1 for o in others)


@pytest.mark.parametrize("angle", [0.0, 1.5708, 3.14159])
def test_open_lines_can_begin_on_one_side(angle):
    bpy.data.objects.remove(bpy.data.objects["球"])
    _cube("Box")
    aim = np.array([np.cos(angle), np.sin(angle)])

    def early(**how):
        _run("lookdev.pencil_lines", **_bare(outline=3.0, hard=3.0, start_angle=angle, **how))
        return [(p[0] - p[-1])[[0, 2]] @ aim for _, p, *_ in _strokes()]

    assert min(early()) < -0.01  # as they come
    assert len(early(start_open=True)) >= 7 and min(early(start_open=True)) > -1e-4
    loop = early(start_open=True, direction="顺时针")  # what is part of a loop goes the way of the loop
    assert min(loop) < -0.01
