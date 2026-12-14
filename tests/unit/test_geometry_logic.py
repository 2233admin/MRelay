import math

import pytest
from geometry import logic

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
