"""Property tests for the viewport tools' math (placement, handles, stretch, align, pack, scatter brush)."""

import ast
import itertools
import math
import random
from types import SimpleNamespace

import pytest
from geometry import arrange, brush, grouping, handles, logic, placement

from conftest import PACKAGE

PURE = ("placement.py", "handles.py", "arrange.py", "brush.py", "grouping.py", "gizmo_shapes.py", "logic.py")
RNG = random.Random(20261215)


def unit(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


def rand_unit(rng=RNG):
    while True:
        v = tuple(rng.uniform(-1, 1) for _ in range(3))
        if 0.1 < math.sqrt(sum(c * c for c in v)) <= 1:
            return unit(v)


def close(a, b, tol=1e-9):
    return all(abs(x - y) <= tol for x, y in zip(a, b, strict=True))


def det(m):
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


@pytest.mark.parametrize("name", PURE)
def test_pure_modules_do_not_touch_blender(name):
    tree = ast.parse((PACKAGE / "geometry" / name).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        else:
            continue
        assert not [n for n in names if n.split(".")[0] in {"bpy", "bmesh", "mathutils", "gpu", "blf"}], name


# --- placement -------------------------------------------------------------------------------


def test_follows_surface_table():
    for mode in placement.ALIGN_MODES:
        for kind in (placement.SURFACE_GROUND, placement.SURFACE_MODEL, placement.SURFACE_BOARD):
            plain = placement.follows_surface(mode, kind)
            assert plain == (mode == "ALWAYS" or (mode == "AUTO" and kind == placement.SURFACE_MODEL))
            assert placement.follows_surface(mode, kind, flipped=True) is not plain


def test_facing_normal_points_back_at_the_viewer():
    for _ in range(200):
        n, ray = rand_unit(), rand_unit()
        facing = placement.facing_normal(n, ray)
        assert sum(a * b for a, b in zip(facing, ray, strict=True)) <= 1e-12
        assert abs(math.sqrt(sum(c * c for c in facing)) - 1) < 1e-9


def test_slide_plane_is_ground_unless_the_view_is_nearly_level():
    for _ in range(200):
        view = rand_unit()
        normal = placement.slide_normal(view)
        if abs(view[2]) >= placement.LEVEL_SINE:
            assert normal == placement.UP
        else:
            assert normal[2] == 0 and abs(math.hypot(normal[0], normal[1]) - 1) < 1e-9
            assert normal[0] * view[0] + normal[1] * view[1] < 0


def test_ray_plane_hit_is_on_the_ray_and_the_plane():
    for _ in range(300):
        origin = tuple(RNG.uniform(-10, 10) for _ in range(3))
        direction, normal = rand_unit(), rand_unit()
        point = tuple(RNG.uniform(-10, 10) for _ in range(3))
        hit = placement.ray_plane(origin, direction, point, normal)
        if hit is None:
            continue
        assert abs(sum((h - p) * n for h, p, n in zip(hit, point, normal, strict=True))) < 1e-6
        t = sum((h - o) * d for h, o, d in zip(hit, origin, direction, strict=True))
        assert t > 0
        assert close(hit, tuple(o + d * t for o, d in zip(origin, direction, strict=True)), 1e-6)


def test_ground_point_meets_z_zero():
    assert placement.ground_point((0, 0, 5), (0, 0, -1)) == (0.0, 0.0, 0.0)
    assert placement.ground_point((0, 0, 5), (0, 0, 1)) is None


def test_upright_object_stands_in_front_of_a_board():
    rest = placement.resolve_rest(placement.SURFACE_BOARD, False, (1, 2, 3), (0, -1, 0), (0, 1, 0))
    assert rest.push == (0.0, -1.0, 0.0) and rest.location[2] == 0.0 and rest.normal == placement.UP
    floor = placement.resolve_rest(
        placement.SURFACE_BOARD, False, (1, 2, 3), (0, -1, 0), (0, 1, 0), floor=(0, 0, 1.5)
    )
    assert floor.location[2] == 1.5
    lying = placement.resolve_rest(placement.SURFACE_BOARD, False, (1, 2, 3), (0, 0, 1), (0, 0, -1))
    assert lying.kind == placement.SURFACE_GROUND and lying.push is None


def test_up_frame_stands_the_axis_on_the_normal_and_yaw_reads_back():
    for _ in range(300):
        axis, invert = RNG.choice(placement.AXES), RNG.random() < 0.5
        normal, turn = rand_unit(), RNG.uniform(-math.pi, math.pi)
        frame = placement.up_frame(axis, invert, normal, turn)
        assert abs(det(frame) - 1) < 1e-9
        assert close(placement.apply(frame, placement.axis_vector(axis, invert)), normal, 1e-9)
        yaw = placement.current_yaw(frame, axis, invert)
        assert abs(math.remainder(yaw - turn, math.tau)) < 1e-7


def test_rotation_between_handles_opposite_directions():
    for _ in range(100):
        a = rand_unit()
        b = tuple(-c for c in a)
        r = placement.rotation_between(a, b)
        assert close(placement.apply(r, a), b, 1e-9) and abs(det(r) - 1) < 1e-9


def test_snapper_turn_totals_land_on_steps():
    step = math.radians(15)
    for _ in range(50):
        s = placement.Snapper(0.0)
        applied = 0.0
        for _ in range(20):
            applied += s.step(RNG.uniform(-0.3, 0.3), snap=True, step=step, scale=False)
            assert abs(math.remainder(s.amount, step)) < 1e-9
        assert abs(applied - s.amount) < 1e-9


def test_snapper_scale_totals_land_on_tenths_and_compose():
    for _ in range(50):
        s = placement.Snapper(1.0)
        product = 1.0
        for _ in range(20):
            product *= s.step(RNG.uniform(0.7, 1.4), snap=RNG.random() < 0.5, step=0.1, scale=True)
            assert s.amount > 0
        assert abs(product - s.amount) < 1e-9
        s.step(1.0, snap=True, step=0.1, scale=True)
        assert abs(round(s.amount * 10) - s.amount * 10) < 1e-9 and s.amount >= 0.1 - 1e-12


def test_quarter_turn_snaps_forward_and_back():
    for _ in range(200):
        current = math.radians(RNG.uniform(-400, 400))
        up = placement.snap_quarter_turn(current, True)
        down = placement.snap_quarter_turn(current, False)
        assert abs(math.remainder(math.degrees(up), 90)) < 1e-6 and up > current - 1e-9
        assert abs(math.remainder(math.degrees(down), 90)) < 1e-6 and down < current + 1e-9
        assert math.degrees(up - current) <= 90 + 1e-6 and math.degrees(current - down) <= 90 + 1e-6


def test_wheel_steps_follow_modifiers():
    assert placement.wheel_step(raise_mode=False, shift=False, alt=False, wheel_up=True) == math.radians(15)
    assert placement.wheel_step(raise_mode=False, shift=True, alt=False, wheel_up=False) == -math.radians(1)
    assert placement.wheel_step(raise_mode=False, shift=False, alt=True, wheel_up=True) == math.radians(45)
    assert placement.wheel_step(raise_mode=True, shift=False, alt=False, wheel_up=True) == pytest.approx(0.1)
    assert placement.wheel_step(raise_mode=True, shift=True, alt=False, wheel_up=False) == pytest.approx(
        -0.01
    )


def test_ground_lift_and_quantize():
    assert placement.ground_lift(None) == 0 and placement.ground_lift(0.5) == 0
    assert placement.ground_lift(-0.25) == 0.25
    for value in (1e-5, -3e-7, 0.12345, 2.0):
        q = placement.quantize_object_scale(value)
        assert q != 0 and abs(q - value) <= max(abs(value) * 0.05, 5e-4)


def test_captions_name_the_surface():
    c = placement.placement_caption(
        placement.SURFACE_MODEL,
        "桌子",
        True,
        board_front=False,
        board_mode=False,
        flipped=True,
        rotation=math.radians(30),
        offset=0.5,
        above_ground=True,
    )
    assert c.title == "贴合到「桌子」" and c.badge == "贴合表面"
    assert "C：仅本次拖动" in c.detail and "已旋转 30°" in c.detail and "抬高 0.50 米" in c.detail
    assert (
        placement.placement_caption(
            "ground",
            "",
            False,
            board_front=False,
            board_mode=False,
            flipped=False,
            rotation=0,
            offset=0,
            above_ground=False,
        ).title
        == "放到地面"
    )
    assert placement.move_caption(1.234, 0, level=True).detail == "离地 1.23 米"
    assert (
        placement.turn_caption(math.radians(-15)) == "旋转 -15°"
        and placement.scale_caption(1.25) == "缩放 125%"
    )


# --- handles and stretch ---------------------------------------------------------------------


def test_twenty_six_handles():
    all_handles = handles.stretch_handles()
    assert len(all_handles) == 26
    assert len({h.sides for h in all_handles}) == 26
    assert [h.kind for h in all_handles].count("corner") == 8
    assert all(len(h.axes) == {"corner": 3, "face": 1, "edge": 2}[h.kind] for h in all_handles)


def test_arrow_hit_matches_its_shape():
    base, tip, _shaft, _head = handles.raise_arrow((100, 100), (0, 1))
    assert base == (100, 100 + handles.ARROW_GAP) and tip == (
        100,
        100 + handles.ARROW_GAP + handles.ARROW_LENGTH,
    )
    assert handles.arrow_hit((100, 130), (100, 100), (0, 1))
    assert not handles.arrow_hit((100, 100), (100, 100), (0, 1))
    assert not handles.arrow_hit((130, 130), (100, 100), (0, 1))


def test_keep_stretch_handles_spacing_and_size_limits():
    for _ in range(100):
        candidates = [
            (i, RNG.choice(("corner", "face", "edge")), (RNG.uniform(0, 300), RNG.uniform(0, 300)))
            for i in range(26)
        ]
        kept = handles.keep_stretch_handles(candidates, 400)
        points = {i: p for i, _k, p in candidates}
        for a in kept:
            for b in kept:
                if a < b:
                    assert math.dist(points[a], points[b]) >= handles.STRETCH_DEDUPE - 1e-9
        small = handles.keep_stretch_handles(candidates, 60)
        assert all(k == "corner" for i, k, _p in candidates if i in small)
        assert handles.keep_stretch_handles(candidates, 30) == []


def test_keeps_ratio_corner_default_and_shift():
    corner, face, edge = (1, 1, 1), (0, 0, 1), (1, 0, 1)
    assert handles.keeps_ratio(corner, False) and not handles.keeps_ratio(corner, True)
    assert not handles.keeps_ratio(corner, False, corners_even=False)
    assert handles.keeps_ratio(face, True) and not handles.keeps_ratio(edge, False)
    assert handles.is_corner((1, 1, 0), (False, False, True))


def test_stretch_factors_follow_the_pointer_along_one_axis():
    for _ in range(200):
        extent = RNG.uniform(0.5, 5)
        px = RNG.uniform(20, 200)
        drag = RNG.uniform(-50, 200)
        f = handles.stretch_factors([None, None, (0.0, px)], (1, 1, extent), (0, 0, 1), (0.0, drag))
        moved = drag / px
        expected = max(handles.MIN_FACTOR, (extent + moved) / extent)
        assert f[0] == f[1] == 1.0
        assert f[2] == pytest.approx(expected, rel=2e-3, abs=2e-3)
        centred = handles.stretch_factors(
            [None, None, (0.0, px)], (1, 1, extent), (0, 0, 1), (0.0, drag), centred=True
        )
        assert centred[2] == pytest.approx(
            max(handles.MIN_FACTOR, (extent + 2 * moved) / extent), rel=2e-3, abs=2e-3
        )
        snapped = handles.stretch_factors(
            [None, None, (0.0, px)], (1, 1, extent), (0, 0, 1), (0.0, drag), snap=True
        )
        assert abs(snapped[2] * 10 - round(snapped[2] * 10)) < 1e-9 and snapped[2] >= 0.1 - 1e-12


def test_even_factors_use_the_axis_furthest_from_one():
    assert handles.even_factors((1.5, 0.8, 1.0), (1, 1, 0), (False, False, False)) == (1.5, 1.5, 1.5)
    assert handles.even_factors((1.0, 0.4, 1.2), (0, 1, 1), (True, False, False)) == (1.0, 0.4, 0.4)


def random_box(rng=RNG):
    a = rand_unit(rng)
    b = unit(logic._cross(a, rand_unit(rng)))
    c = logic._cross(a, b)
    return handles.SelectionBox(
        tuple(rng.uniform(-5, 5) for _ in range(3)), (a, b, c), tuple(rng.uniform(0.2, 4) for _ in range(3))
    )


def test_stretch_keeps_the_anchor_and_scales_the_box():
    for _ in range(200):
        box = random_box()
        handle = RNG.choice(handles.stretch_handles())
        factors = tuple(RNG.uniform(0.2, 3) if handle.sides[a] else 1.0 for a in range(3))
        anchor = box.anchor(handle)
        m = handles.stretch_matrix(box, anchor, factors)
        assert close(handles.transform_point(m, anchor), anchor, 1e-9)
        for a in range(3):
            moved = handles.transform_direction(m, box.axes[a])
            assert close(moved, tuple(c * factors[a] for c in box.axes[a]), 1e-9)
        grab = box.handle_point(handle)
        after = handles.transform_point(m, grab)
        for a in range(3):
            if handle.sides[a]:
                along = sum((x - y) * z for x, y, z in zip(after, anchor, box.axes[a], strict=True))
                assert abs(abs(along) - box.extents[a] * factors[a]) < 1e-9


def test_decompose_stretch_has_no_shear():
    for _ in range(100):
        box = random_box()
        factors = tuple(RNG.uniform(0.3, 2) for _ in range(3))
        m = handles.stretch_matrix(box, box.origin, factors)
        cols = box.axes
        loc, kept, scale = handles.decompose_stretch((1, 2, 3), cols, (1.0, 2.0, 0.5), m)
        assert kept == cols
        assert close(scale, (factors[0], 2 * factors[1], 0.5 * factors[2]), 1e-9)
        assert close(loc, handles.transform_point(m, (1, 2, 3)), 1e-12)


def test_box_corners_edges_and_faces():
    box = handles.SelectionBox((0, 0, 0), handles.WORLD_AXES, (2, 3, 4))
    corners = box.corners()
    assert corners[handles.box_corner_index((1, 1, 1))] == (2, 3, 4)
    assert len(box.edges()) == 12 and all(
        sum(abs(p - q) > 0 for p, q in zip(a, b, strict=True)) == 1 for a, b in box.edges()
    )
    seen = box.faces_seen((10, 1, 2), (-1, 0, 0), True)
    assert seen[(0, 1)] and not seen[(0, -1)]
    flat = handles.SelectionBox((0, 0, 0), handles.WORLD_AXES, (2, 3, 0))
    assert flat.flat == (False, False, True)
    assert len(handles.box_edges(corners)) == 12


def test_ring_and_dashes():
    for _ in range(50):
        n, c, r = rand_unit(), tuple(RNG.uniform(-3, 3) for _ in range(3)), RNG.uniform(0.1, 3)
        for p in handles.ring_points(c, n, r, 24):
            d = tuple(a - b for a, b in zip(p, c, strict=True))
            assert (
                abs(math.sqrt(sum(x * x for x in d)) - r) < 1e-9
                and abs(sum(x * y for x, y in zip(d, n, strict=True))) < 1e-9
            )
    dashes = handles.dash_segments((0, 0), (100, 0), 5)
    assert len(dashes) % 2 == 0 and dashes[0] == (0, 0) and all(0 <= x <= 100 for x, _y in dashes)


def test_shape_hit_test_square():
    hit = handles.ShapeHitTest([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, -1, 0), (1, 1, 0), (-1, 1, 0)])
    identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    assert hit.hit(identity, 100, 100, (50, 50), 3)
    assert hit.hit(identity, 100, 100, (101, 50), 3)
    assert not hit.hit(identity, 100, 100, (120, 50), 3)


# --- align, distribute, pack, match size ---------------------------------------------------------


def random_measures(n, rng=RNG):
    out = []
    for i in range(n):
        low = tuple(rng.uniform(-10, 10) for _ in range(3))
        size = tuple(rng.uniform(0.1, 3) for _ in range(3))
        out.append(arrange.Measure(f"o{i}", low, tuple(a + b for a, b in zip(low, size, strict=True))))
    return out


def moved(m, delta):
    return arrange.Measure(
        m.key,
        tuple(a + d for a, d in zip(m.min, delta, strict=True)),
        tuple(a + d for a, d in zip(m.max, delta, strict=True)),
    )


def test_align_puts_every_point_on_the_target():
    for _ in range(100):
        ms = random_measures(RNG.randint(1, 6))
        methods = [RNG.choice(arrange.METHODS) for _ in range(3)]
        axes = {a for a in arrange.AXIS_NAMES if RNG.random() < 0.7}
        moves = arrange.align_moves(ms, methods, axes)
        whole = arrange.total(ms)
        for m in ms:
            after = moved(m, moves[m.key])
            for i, name in enumerate(arrange.AXIS_NAMES):
                if name in axes:
                    assert after.at(methods[i])[i] == pytest.approx(whole.at(methods[i])[i])
                else:
                    assert moves[m.key][i] == 0


def test_fixed_distribution_keeps_extent_and_evens_gaps():
    for _ in range(100):
        ms = random_measures(RNG.randint(2, 7))
        axis = RNG.randrange(3)
        name = arrange.AXIS_NAMES[axis]
        moves = arrange.distribute_moves(ms, sort_axis=axis, axes={name})
        # Order by the original centres: overlapping units get a negative gap, which can swap their minimums.
        after = [moved(m, moves[m.key]) for m in sorted(ms, key=lambda m: m.center[axis])]
        whole = arrange.total(ms)
        assert after[0].min[axis] == pytest.approx(whole.min[axis])
        assert after[-1].max[axis] == pytest.approx(whole.max[axis])
        gaps = [b.min[axis] - a.max[axis] for a, b in itertools.pairwise(after)]
        assert max(gaps) - min(gaps) < 1e-9
        if min(gaps) >= 0:
            assert arrange.total(after).min[axis] == pytest.approx(whole.min[axis])
            assert arrange.total(after).max[axis] == pytest.approx(whole.max[axis])


def test_fixed_distribution_of_crowded_units_can_pass_the_extent():
    spans = [(-0.05, 0.05), (-1.15, 1.75), (-0.85, 2.05), (0.85, 0.95)]
    ms = [arrange.Measure(str(i), (low, 0.0, 0.0), (high, 1.0, 1.0)) for i, (low, high) in enumerate(spans)]
    moves = arrange.distribute_moves(ms, sort_axis=0, axes={"X"})
    after = [moved(m, moves[m.key]) for m in ms]
    assert [b.min[0] - a.max[0] for a, b in itertools.pairwise(after)] == pytest.approx([-2.8 / 3] * 3)
    assert (after[0].min[0], after[-1].max[0]) == pytest.approx((-1.15, 2.05))
    whole = arrange.total(after)
    assert (whole.min[0], whole.max[0]) == pytest.approx((-1.15 + 0.1 - 2.8 / 3, 2.05 - 0.1 + 2.8 / 3))


def test_adjustment_distribution_spaces_from_the_active():
    for _ in range(100):
        ms = random_measures(RNG.randint(2, 6))
        spacing = RNG.uniform(0.0, 2)
        active = RNG.choice(ms).key
        moves = arrange.distribute_moves(
            ms, sort_axis=0, axes={"X"}, mode="ADJUSTMENT", spacing=spacing, active=active
        )
        assert moves[active] == (0.0, 0.0, 0.0)
        order = sorted(ms, key=lambda m: m.center[0])
        after = [moved(m, moves[m.key]) for m in order]
        for a, b in itertools.pairwise(after):
            assert b.min[0] - a.max[0] == pytest.approx(spacing)


def test_pack_row_has_no_gaps_and_keeps_order():
    for _ in range(100):
        ms = random_measures(RNG.randint(2, 6))
        x, y = RNG.choice((("X", "Z"), ("-X", "Z"), ("Y", "-Z"), ("X", "Y")))
        moves = arrange.pack_moves(ms, mode="ROW", x_axis=x, y_axis=y, active=ms[0].key)
        hx = arrange.AXIS_NAMES.index(x[-1])
        after = sorted((moved(m, moves[m.key]) for m in ms), key=lambda m: m.min[hx])
        for a, b in itertools.pairwise(after):
            assert b.min[hx] == pytest.approx(a.max[hx])
        depth = ({0, 1, 2} - {hx, arrange.AXIS_NAMES.index(y[-1])}).pop()
        assert all(m.center[depth] == pytest.approx(after[0].center[depth]) for m in after)


def test_pack_grid_rows_touch():
    ms = [arrange.Measure(f"o{i}", (i * 3.0, 0, 0), (i * 3.0 + 1, 1, 1)) for i in range(4)]
    moves = arrange.pack_moves(ms, mode="GRID", x_axis="X", y_axis="Z", active="o0")
    after = {m.key: moved(m, moves[m.key]) for m in ms}
    assert after["o1"].min[0] == pytest.approx(after["o0"].max[0])
    assert after["o2"].max[2] == pytest.approx(after["o0"].min[2])


def test_view_axes_and_presets():
    projected = {
        ("X", True): (100, 0),
        ("X", False): (-100, 0),
        ("Y", True): (30, 20),
        ("Y", False): (-30, -20),
        ("Z", True): (0, 100),
        ("Z", False): (0, -100),
    }
    assert arrange.screen_axes(projected) == (("X", "-X"), ("Z", "-Z"))
    methods, axes = arrange.align_by_view_args("Align_Left_Up", ("X", "-X"), ("Z", "-Z"))
    assert methods == ["MIN", "CENTER", "MAX"] and axes == {"X", "Z"}
    methods, axes = arrange.align_by_view_args("Align_Right_Down", ("X", "-X"), ("Z", "-Z"))
    assert methods == ["MAX", "CENTER", "MIN"] and axes == {"X", "Z"}
    assert arrange.align_by_view_args("Align_Center", ("X", "-X"), ("Z", "-Z")) == (
        ["CENTER"] * 3,
        {"X", "Y", "Z"},
    )
    assert arrange.orthogonal_view((1.0, 0.0, 0.0, 0.0)) == (("X", "-X"), ("Y", "-Y"))
    assert arrange.distribute_by_view_axis(("X", "-X"), ("Z", "-Z"), True) == 2


def test_match_size_and_mix():
    assert arrange.measured_extent((0, 0, 0), (2, 3, 1), "OVERALL") == 3
    assert arrange.match_factor(2.0, 4.0) == 0.5 and arrange.match_factor(1, 0) is None
    assert arrange.floor_pivot((0, 0, 1), (2, 4, 3)) == (1, 2, 1)
    own, target = ((1, 2, 3), (0.1, 0.2, 0.3), (1, 1, 1)), ((9, 9, 9), (0, 0, 0), (2, 2, 2))
    mixed = arrange.mix_transform(own, target, location={"X"}, rotation=None, scale={"Y", "Z"})
    assert mixed == ((9, 2, 3), (0.1, 0.2, 0.3), (1, 2, 2))


def test_ease_out_cubic():
    assert arrange.ease(0) == 0 and arrange.ease(1) == 1 and arrange.ease(2) == 1
    values = [arrange.ease(t / 20) for t in range(21)]
    assert values == sorted(values) and arrange.ease(0.5) > 0.5


def test_wall_layout_stands_boards_side_by_side():
    boards = [
        logic.RelayBounds(f"b{i}", (i * 0.3, 2.0, 1.0 + i), (i * 0.3 + 1.0, 2.05, 2.0 + i)) for i in range(3)
    ]
    moves = logic.wall_offsets(boards, mode="ROW", gap=0.1)
    after = sorted(
        (
            tuple(a + d for a, d in zip(b.minimum, moves[b.key], strict=True)),
            tuple(a + d for a, d in zip(b.maximum, moves[b.key], strict=True)),
        )
        for b in boards
    )
    for (_lo1, hi1), (lo2, _hi2) in itertools.pairwise(after):
        assert lo2[0] - hi1[0] == pytest.approx(0.1)
    assert min(lo[2] for lo, _hi in after) == pytest.approx(1.0)


# --- scatter brush -------------------------------------------------------------------------------


def test_brush_radius_density_and_scale_priorities():
    s = brush.BrushSettings()
    rng = random.Random(1)
    assert brush.effective_radius(s, 0.3, rng) == s.radius
    s.use_random_radius = True
    assert s.radius <= brush.effective_radius(s, 1, rng) <= s.radius_max
    s.use_pressure_radius = True
    assert brush.effective_radius(s, 0.5, rng) == pytest.approx(
        (s.pressure_radius_min + s.pressure_radius_max) / 2
    )
    s.use_pressure_density = True
    assert brush.stamp_target(brush.stamp_density(s, 0, rng), 1, pressure_density=True) == round(
        s.pressure_density_min * math.pi
    )
    assert brush.stamp_target(0.0, 1.0, pressure_density=False) == 1
    assert brush.stamp_target(1e6, 10, pressure_density=False) == brush.MAX_PER_STAMP
    s = brush.BrushSettings(use_random_scale=False, scale_min=0.7)
    assert brush.random_scale(s, 1, rng) == (0.7, 0.7, 0.7)
    s = brush.BrushSettings(random_scale_axis=True)
    for _ in range(50):
        assert all(s.scale_min <= v <= s.scale_max for v in brush.random_scale(s, 1, rng))


def test_disk_samples_stay_on_the_brush():
    for _ in range(300):
        c, n, r = tuple(RNG.uniform(-5, 5) for _ in range(3)), rand_unit(), RNG.uniform(0.1, 4)
        p = brush.disk_sample(c, n, r, RNG)
        d = tuple(a - b for a, b in zip(p, c, strict=True))
        assert math.sqrt(sum(x * x for x in d)) <= r + 1e-9
        assert abs(sum(x * y for x, y in zip(d, n, strict=True))) < 1e-9


def test_spacing_grid_never_accepts_two_close_points():
    s = brush.BrushSettings(min_dist=0.5)
    grid = brush.SpacingGrid(brush.grid_cell(s, [(0.1, 0.1, 0.1)]))
    rng = random.Random(3)
    accepted = [
        p
        for p in (tuple(rng.uniform(0, 5) for _ in range(3)) for _ in range(800))
        if grid.accept(p, 0.0, s, rng)
    ]
    for i, a in enumerate(accepted):
        for b in accepted[i + 1 :]:
            assert math.dist(a, b) >= 0.5 - 1e-12
    overlap = brush.BrushSettings(avoid_overlap=True, overlap_factor=1.0)
    grid = brush.SpacingGrid(brush.grid_cell(overlap, [(1, 1, 1)]))
    assert grid.accept((0, 0, 0), 0.4, overlap, rng) and not grid.accept((0.5, 0, 0), 0.4, overlap, rng)


def test_instance_rotation_aligns_up_to_the_normal_and_filters():
    s = brush.BrushSettings(random_rotation=True)
    for _ in range(100):
        n = rand_unit()
        r = brush.instance_rotation(s, n, RNG)
        assert close(placement.apply(r, (0, 0, 1)), n, 1e-9) and abs(det(r) - 1) < 1e-9
    tilted = brush.BrushSettings(tilt_max=20.0)
    for _ in range(100):
        n = rand_unit()
        up = placement.apply(brush.instance_rotation(tilted, n, RNG), (0, 0, 1))
        assert (
            math.degrees(math.acos(max(-1, min(1, sum(a * b for a, b in zip(up, n, strict=True))))))
            <= 20 + 1e-6
        )
    slope = brush.BrushSettings(use_slope_limit=True, slope_limit=30.0, use_height_limit=True, height_max=1.0)
    assert brush.passes_filters(slope, (0, 0, 0.5), (0, 0, 1))
    assert not brush.passes_filters(slope, (0, 0, 0.5), unit((1, 0, 1)))
    assert not brush.passes_filters(slope, (0, 0, 2), (0, 0, 1))


def test_weights_mask_and_radius_keys():
    rng = random.Random(5)
    picks = [brush.pick_weighted([0, 1, 0], rng) for _ in range(50)]
    assert set(picks) == {1}
    assert set(brush.pick_weighted([0, 0], rng) for _ in range(50)) == {0, 1}
    pixels = [0.0] * 16
    pixels[4:8] = [1.0, 1.0, 1.0, 1.0]
    assert brush.mask_value(pixels, 2, 2, 0.75, 0.25, invert=False) == pytest.approx(1.0)
    assert brush.mask_value(pixels, 2, 2, 0.25, 0.25, invert=True) == pytest.approx(1.0)
    assert (
        brush.radius_after_key(1.0, "LEFT_BRACKET") == 0.85
        and brush.radius_after_key(1.0, "RIGHT_BRACKET") == 1.18
    )
    assert brush.radius_after_wheel(0.001, False) == 0.001


def test_settings_read_angles_in_degrees():
    source = SimpleNamespace(radius=2.0, tilt_max=math.radians(10), slope_limit=math.radians(45))
    s = brush.BrushSettings.from_object(source)
    assert s.radius == 2.0 and s.tilt_max == pytest.approx(10) and s.slope_limit == pytest.approx(45)


# --- groups and locks ----------------------------------------------------------------------------


class Obj:
    def __init__(self, name, parent=None, group=False, locked=False):
        self.name, self.parent, self.children, self.hide_select = name, parent, [], locked
        self.props = {grouping.GROUP_PROP: 1} if group else {}
        self.selected = False
        if parent:
            parent.children.append(self)

    def get(self, key):
        return self.props.get(key)

    @property
    def children_recursive(self):
        out = []
        for c in self.children:
            out += [c, *c.children_recursive]
        return out

    def visible_get(self, **_kw):
        return True

    def select_get(self):
        return self.selected

    def select_set(self, value, **_kw):
        self.selected = value

    def as_pointer(self):
        return id(self)


def test_groups_select_as_one_unit_and_nest():
    outer = Obj("outer", group=True)
    inner = Obj("inner", outer, group=True)
    part = Obj("part", inner)
    loose = Obj("loose", outer)
    assert grouping.group_chain(part) == [outer, inner]
    assert grouping.selection_unit(part) is outer
    assert grouping.selection_unit(part, outer) is inner
    assert grouping.selection_unit(part, inner) is part
    assert grouping.expand_selection([part]) == 4 and all(o.selected for o in (outer, inner, part, loose))
    assert grouping.selection_units([outer, inner, part, loose]) == [outer]


def test_locks_cover_whole_assets():
    root = Obj("root")
    child = Obj("child", root)
    other = Obj("other")
    child.selected = True
    view_layer = SimpleNamespace(objects=SimpleNamespace(active=child))
    changed = grouping.set_locked([child], True, view_layer)
    assert changed == (root,) and root.hide_select and child.hide_select and not child.selected
    assert view_layer.objects.active is None
    assert grouping.locked_roots([root, child, other]) == (root,)
    assert grouping.locked_top(child) is root
    assert grouping.lock_targets([other], None) == (other,)
    grouping.set_locked([root], False)
    assert not root.hide_select and not child.hide_select
