# SPDX-License-Identifier: GPL-3.0-only
"""The shared pixel functions: numpy alone, and OpenCV where it is there, against slow plain versions of the
same thing."""

import numpy as np
import pytest

from mrelay.vision import pixels, raster

RNG = np.random.default_rng(5)


def shapes():
    y, x = np.mgrid[:70, :90]
    ring = (np.hypot(x - 30, y - 33) < 22) & (np.hypot(x - 30, y - 33) > 9)
    return {
        "nothing": np.zeros((9, 7), bool),
        "everything": np.ones((6, 11), bool),
        "one pixel": np.pad(np.ones((1, 1), bool), ((3, 2), (0, 4))),
        "one row": np.ones((1, 8), bool),
        "corners": np.eye(6, dtype=bool) | np.eye(6, dtype=bool)[::-1],
        "ring at the edge": ring | (x > 80) | (y == 0),
        "noise": RNG.random((40, 53)) < 0.45,
        "comb": (x % 4 == 0) | (y == 69),
    }


@pytest.fixture(params=["numpy", "opencv"])
def engine(request, monkeypatch):
    if request.param == "numpy":
        monkeypatch.setattr(pixels, "_cv", None)
    else:
        monkeypatch.setattr(pixels, "_cv", pytest.importorskip("cv2"))
    return request.param


@pytest.mark.parametrize("name", list(shapes()))
@pytest.mark.parametrize("corners", [False, True])
def test_parts_hang_together_and_are_complete(engine, name, corners):
    mask = shapes()[name]
    found = pixels.parts(mask, corners=corners)
    left, sizes = mask.copy(), []
    steps = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a or b) and (corners or not (a and b))]
    for start in zip(*np.nonzero(mask), strict=True):
        if not left[start]:
            continue
        left[start], todo, count = False, [start], 0
        while todo:
            r, c = todo.pop()
            count += 1
            for a, b in steps:
                q = r + a, c + b
                if 0 <= q[0] < mask.shape[0] and 0 <= q[1] < mask.shape[1] and left[q]:
                    left[q] = False
                    todo.append(q)
        sizes.append(count)
    assert [len(r) for r, _ in found] == sorted(sizes, reverse=True)
    again = np.zeros(mask.shape, int)
    for r, c in found:
        again[r, c] += 1
    assert (again == mask).all()
    number, count = pixels.labels(mask, corners)
    assert count == len(sizes) and ((number > 0) == mask).all()
    assert all(len(np.unique(number[p])) == 1 for p in found)
    assert len(pixels.parts(mask, 5, corners)) == sum(s >= 5 for s in sizes)


@pytest.mark.parametrize("name", list(shapes()))
@pytest.mark.parametrize("reach", [0, 0.5, 1, 1.5, 2.9, 7])
def test_growing_is_round_and_shrinking_its_opposite(engine, name, reach):
    mask = shapes()[name]
    spots = np.argwhere(mask)
    y, x = np.mgrid[: mask.shape[0], : mask.shape[1]]
    want = np.zeros(mask.shape, bool)
    for r, c in spots:
        want |= (y - r) ** 2 + (x - c) ** 2 <= reach * reach
    assert (pixels.grown(mask, reach) == want).all()
    assert (pixels.shrunk(~mask, reach) == ~want).all()


@pytest.mark.parametrize("name", list(shapes()))
def test_distance_is_the_true_one(engine, name):
    mask = shapes()[name]
    got = pixels.distance(mask)
    if mask.all():
        assert np.isinf(got).all() and (pixels.distance(mask, 3) == 3).all()
        return
    out = np.argwhere(~mask)
    y, x = np.mgrid[: mask.shape[0], : mask.shape[1]]
    want = np.sqrt(((y[..., None] - out[:, 0]) ** 2 + (x[..., None] - out[:, 1]) ** 2).min(-1))
    assert got == pytest.approx(want, abs=1e-3)
    for most in (1, 2.5, 40):
        assert pixels.distance(mask, most) == pytest.approx(np.minimum(want, most), abs=1e-3)


def test_solid_drops_lines_and_keeps_areas(engine):
    mask = np.zeros((30, 30), bool)
    mask[5:7] = True
    mask[12:22, 4:20] = True
    assert not pixels.solid(mask)[:10].any() and pixels.solid(mask)[12:22, 5:19].all()


@pytest.mark.parametrize("name", list(shapes()))
def test_outlines_enclose_exactly_the_pixels(name):
    mask = shapes()[name]
    found = pixels.outlines(mask)
    assert sum(pixels.area(p) for p in found) == mask.sum()
    outside = [p for p in found if pixels.area(p) > 0]
    assert len(outside) == pixels.labels(mask)[1]
    for p in found:
        step = np.abs(np.roll(p, -1, 0) - p)
        assert (step.sum(1) == 1).all()  # closed, one side of a pixel at a time


def test_a_simple_line_stays_within_what_was_asked():
    y, x = np.mgrid[:200, :200]
    line = pixels.outlines(np.hypot(x - 90, (y - 100) * 0.7) < 60)[0]
    few = pixels.simple(line, 1.0)
    assert 8 < len(few) < len(line) / 8
    a, b = few, np.roll(few, -1, 0)
    share = np.clip(((line[:, None] - a) * (b - a)).sum(-1) / ((b - a) ** 2).sum(-1), 0, 1)
    off = np.linalg.norm(line[:, None] - a - share[..., None] * (b - a), axis=-1).min(1)
    assert off.max() <= 1.0 + 1e-9
    box = pixels.simple([[0, 0], [1, 0], [2, 0], [2, 1], [2, 2], [1, 2], [0, 2], [0, 1]], 0.1)
    assert sorted(map(tuple, box)) == [(0, 0), (0, 2), (2, 0), (2, 2)]


def test_the_nearest_triangle_wins_whatever_the_order():
    flat = np.array([[[2, 2, 5], [20, 2, 5], [2, 20, 5]], [[0, 0, 1], [9, 0, 9], [0, 9, 9]]], float)
    for order in ([0, 1], [1, 0]):
        first, deep = raster.frontmost(flat[order], 24, 30)
        number = np.array(order)[first]
        assert first[23, 29] == -1 and np.isinf(deep[23, 29])
        assert number[0, 0] == 1 and deep[0, 0] == pytest.approx(1)
        assert number[10, 10] == 0 and deep[10, 10] == pytest.approx(5)
        assert number[3, 3] == 0  # there the tilted one is behind
    off = flat - [1000, 0, 0]
    assert (raster.frontmost(off, 24, 30)[0] == -1).all()
    flat[0, 0, 0] = np.nan
    assert (raster.frontmost(flat, 24, 30)[0] != 0).all()
    assert (raster.frontmost(np.zeros((0, 3, 3)), 4, 5)[0] == -1).all()
