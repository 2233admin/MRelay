import math
import random

import pytest
from geometry import logic
from geometry.logic import align_matrix, place_on_surface, scatter

OK = dict(size=(1, 2, 3), position=(0, 0, -1), rotation_deg=(0, 0, 30), color=(0.1, 0.3, 0.5))


def check(**change):
    args = {**OK, **change}
    return logic.check_primitive(
        args.pop("shape", "box"),
        args.pop("size"),
        args.pop("position"),
        args.pop("rotation_deg"),
        args.pop("color"),
    )


def test_valid_primitive_round_trip():
    part = check(shape="torus")
    assert part.shape == "torus" and part.size == (1.0, 2.0, 3.0)


@pytest.mark.parametrize(
    "change",
    [
        dict(shape=""),
        dict(size=(0, 1, 1)),
        dict(position=(0, 1, math.nan)),
        dict(color=(0, 1, 1.1)),
        dict(rotation_deg=(True, 0, 0)),
        dict(size=(1, 2)),
        dict(position=(1e7, 0, 0)),
    ],
)
def test_rejects_invalid(change):
    with pytest.raises(ValueError):
        check(**change)


@pytest.mark.parametrize("rings,sides", [(40, 16), (5, 3)])
def test_torus_is_closed_quad_surface(rings, sides):
    vertices, faces = logic.torus_mesh(rings, sides)
    assert len(vertices) == rings * sides and len(faces) == rings * sides
    assert all(len(set(f)) == 4 for f in faces)
    edges = {frozenset((f[k], f[(k + 1) % 4])) for f in faces for k in range(4)}
    assert len(vertices) - len(edges) + len(faces) == 0


def test_mirror_and_array_axes():
    assert logic.mirror_mask("Z") == (False, False, True)
    assert logic.array_offset("Z", 1.5) == (0.0, 0.0, 1.5)


def test_grid_layout_is_separated_and_centered():
    items = [logic.RelayBounds(f"o{i}", (0, 0, 0), (1, 1, 1)) for i in range(4)]
    offsets = logic.plan_offsets(items, gap=0.5)
    xs = sorted({round(o[0], 6) for o in offsets.values()})
    ys = sorted({round(o[1], 6) for o in offsets.values()})
    assert len(xs) == 2 and len(ys) == 2
    assert xs[1] - xs[0] == pytest.approx(1.5)
    assert sum(xs) == pytest.approx(0, abs=1e-6)


def test_duplicate_keys_rejected():
    item = logic.RelayBounds("a", (0, 0, 0), (1, 1, 1))
    with pytest.raises(ValueError, match="Duplicate"):
        logic.plan_offsets([item, item])


def test_ground_and_axis_alignment():
    items = [logic.RelayBounds("a", (0, 0, 2), (1, 1, 3)), logic.RelayBounds("b", (4, 0, 0), (6, 1, 1))]
    assert logic.layout_moves(items, mode="GROUND", columns=0, gap=0, jitter=0, seed=1, active=None)["a"] == (
        0,
        0,
        -2,
    )
    moved = logic.layout_moves(items, mode="X", columns=0, gap=0, jitter=0, seed=1, active="a")
    assert moved["b"] == pytest.approx((-4.5, 0.0, 0.0))
    with pytest.raises(ValueError):
        logic.layout_moves(items, mode="X", columns=0, gap=0, jitter=0, seed=1, active="missing")


def test_scatter_is_seeded():
    items = [logic.RelayBounds(f"o{i}", (0, 0, 0), (1, 1, 1)) for i in range(5)]
    kw = dict(mode="SCATTER", columns=2, gap=0.2, jitter=0.5, seed=7, active=None)
    assert logic.layout_moves(items, **kw) == logic.layout_moves(items, **kw)


def _unit(v):
    n = sum(c * c for c in v) ** 0.5
    return tuple(c / n for c in v)


def _apply(m, v):
    return tuple(sum(m[i][j] * v[j] for j in range(3)) for i in range(3))


def _corners(rng):
    lo = [rng.uniform(-2, 0) for _ in range(3)]
    hi = [lo[i] + rng.uniform(0.1, 3) for i in range(3)]
    return [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]


@pytest.mark.parametrize("align", [False, True])
def test_place_on_surface_lowest_point_on_plane(align):
    rng = random.Random(7)
    for _ in range(300):
        normal = _unit([rng.gauss(0, 1) for _ in range(3)])
        hit = tuple(rng.uniform(-5, 5) for _ in range(3))
        pivot = tuple(rng.uniform(-5, 5) for _ in range(3))
        offset = rng.uniform(-0.5, 0.5)
        points = _corners(rng)
        rotation, move = place_on_surface(points, pivot, hit, normal, offset=offset, align=align)
        moved = [
            tuple(
                pivot[i] + move[i] + _apply(rotation, tuple(p[i] - pivot[i] for i in range(3)))[i]
                for i in range(3)
            )
            for p in points
        ]
        plane = sum(h * n for h, n in zip(hit, normal, strict=True)) + offset
        heights = [sum(q[i] * normal[i] for i in range(3)) for q in moved]
        assert abs(min(heights) - plane) < 1e-5
        assert all(h >= plane - 1e-5 for h in heights)


def test_place_on_surface_aligns_plus_z_when_enabled():
    rng = random.Random(3)
    for _ in range(200):
        normal = _unit([rng.gauss(0, 1) for _ in range(3)])
        rotation = align_matrix(normal)
        column = tuple(rotation[i][2] for i in range(3))
        assert all(abs(column[i] - normal[i]) < 1e-9 for i in range(3))
        for i in range(3):
            for j in range(3):
                dot = sum(rotation[i][k] * rotation[j][k] for k in range(3))
                assert abs(dot - (1.0 if i == j else 0.0)) < 1e-9
    assert place_on_surface(_corners(rng), (0, 0, 0), (0, 0, 0), (0, 0, 1))[0] == (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )


def _triangles():
    square = [((0, 0, 0), (4, 0, 0), (4, 3, 0)), ((0, 0, 0), (4, 3, 0), (0, 3, 0))]
    tilted = [((0, 0, 1), (2, 0, 3), (0, 2, 1))]
    return square + tilted


def _bary(p, a, b, c):
    v0, v1, v2 = _sub(b, a), _sub(c, a), _sub(p, a)
    d00, d01, d11 = _dot(v0, v0), _dot(v0, v1), _dot(v1, v1)
    d20, d21 = _dot(v2, v0), _dot(v2, v1)
    denom = d00 * d11 - d01 * d01
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    return 1 - v - w, v, w


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_scatter_deterministic_for_seed_and_points_on_triangles():
    tris = _triangles()
    first = scatter(tris, count=60, seed=11, scale_min=0.5, scale_max=2.0, rotation="FULL")
    again = scatter(tris, count=60, seed=11, scale_min=0.5, scale_max=2.0, rotation="FULL")
    other = scatter(tris, count=60, seed=12, scale_min=0.5, scale_max=2.0, rotation="FULL")
    assert [i.position for i in first] == [i.position for i in again]
    assert [i.position for i in first] != [i.position for i in other]
    for inst in first:
        a, b, c = tris[inst.triangle]
        weights = _bary(inst.position, a, b, c)
        assert all(-1e-9 <= w <= 1 + 1e-9 for w in weights)
        assert abs(sum(weights) - 1) < 1e-9
        assert 0.5 <= inst.scale <= 2.0


def test_scatter_respects_count_and_minimum_distance():
    tris = _triangles()
    placed = scatter(tris, count=80, seed=5, min_distance=0.6)
    assert len(placed) <= 80
    assert len(placed) > 10
    for i, p in enumerate(placed):
        for q in placed[i + 1 :]:
            assert _dot(_sub(p.position, q.position), _sub(p.position, q.position)) >= 0.6 * 0.6 - 1e-12


def test_scatter_density_bounds_count_by_area():
    tris = _triangles()
    area = sum(
        _dot(_cross(_sub(b, a), _sub(c, a)), _cross(_sub(b, a), _sub(c, a))) ** 0.5 / 2 for a, b, c in tris
    )
    placed = scatter(tris, density=1.5, seed=2)
    assert len(placed) <= round(area * 1.5)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def test_scatter_aligns_normal_and_keeps_z_with_yaw():
    tris = _triangles()
    for inst in scatter(tris, count=30, seed=9, rotation="Z", align=True):
        a, b, c = tris[inst.triangle]
        n = _unit(_cross(_sub(b, a), _sub(c, a)))
        column = tuple(inst.rotation[i][2] for i in range(3))
        assert all(abs(column[i] - n[i]) < 1e-9 for i in range(3))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(count=-1),
        dict(count=10**6),
        dict(count=3, rotation="SIDEWAYS"),
        dict(count=3, scale_min=2.0, scale_max=1.0),
        dict(count=3, min_distance=-1.0),
    ],
)
def test_scatter_rejects_bad_options(kwargs):
    with pytest.raises(ValueError):
        scatter(_triangles(), **kwargs)
