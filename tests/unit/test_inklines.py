import json
import time

import numpy as np
import pytest

from mrelay.character import inklines
from mrelay.vision import pixels

HAIR, INK = (1.0, 0.6, 0.3), (0.3, 0.1, 0.05)


def drawing(*columns, gap=0):
    """Hair 90 wide and 80 high, cut by upright lines that stop `gap` short of the top."""
    rgb = np.ones((100, 110, 3)) * HAIR
    for x in columns:
        rgb[10 + gap : 90, x : x + 2] = INK
    mask = np.zeros((100, 110), bool)
    mask[10:90, 10:100] = True
    return rgb, mask


def test_every_line_in_the_hair_is_found():
    rgb, mask = drawing(40, 70)
    found = inklines.lines(rgb, mask)
    assert len(found) == 2 and all(x["length"] > 65 for x in found)
    assert sorted(round(np.mean(x["points"], 0)[0]) for x in found) == [
        pytest.approx(40.5, abs=1.5),
        pytest.approx(70.5, abs=1.5),
    ]


def test_the_lines_cut_the_hair_into_locks_even_when_they_stop_short():
    rgb, mask = drawing(40, 70, gap=6)
    number = inklines.pieces(mask, inklines.lines(rgb, mask))
    assert number.max() == 3
    f = inklines.FINE
    assert len({number[50 * f, x * f] for x in (20, 55, 90)}) == 3
    assert (number > 0).sum() == mask.sum() * f * f


def test_a_missed_lock_and_one_too_many_are_told_apart():
    rgb, mask = drawing(40, 70)
    found = inklines.lines(rgb, mask)

    def model(*columns):
        edges = np.zeros(mask.shape, bool)
        for x in columns:
            edges[10:90, x] = True
        return inklines.compare(found, edges, mask)

    missed, extra, share = model(40, 71)
    assert not missed and not extra.any() and share == 1
    missed, extra, share = model(40)
    assert len(missed) == 1 and abs(missed[0][0][0] - 70) < 3 and share == pytest.approx(0.5, abs=0.05)
    missed, extra, _ = model(20, 40, 71)
    assert not missed and set(np.nonzero(extra)[1]) == {20}


def test_the_spine_follows_a_bent_lock_from_root_to_point():
    y, x = np.mgrid[0:120, 0:120]
    far = np.hypot(y - 10, x - 10)
    bow = (far > 70) & (far < 90) & (x >= 10) & (y >= 10)
    line = inklines.spine(bow, [90, 10])
    assert line[0]["middle"][1] < 20 and line[-1]["middle"][0] < 20
    for q in line[1:-1]:
        assert np.hypot(q["middle"][0] - 10, q["middle"][1] - 10) == pytest.approx(80, abs=3)
        assert q["wide"] == pytest.approx(19, abs=4)


@pytest.mark.parametrize("wide", [110, 900])
def test_a_line_is_as_strong_in_a_large_picture_and_plain_hair_has_none(wide):
    rgb, mask = drawing(40)
    big, where = np.ones((100, wide, 3)), np.zeros((100, wide), bool)
    big[:, :110], where[:, :110] = rgb, mask
    (line,) = inklines.lines(big, where)
    assert line["strength"] > 0.8 and line["length"] > 65
    big[:, 40:42] = np.array(HAIR) * 0.99  # a shade nobody drew
    assert inklines.lines(big, where) == []


@pytest.mark.parametrize("hair", [(0.25, 0.15, 0.10), (0.2, 0.22, 0.35), (0.8, 0.82, 0.86)])
def test_ink_is_measured_against_the_hair_it_runs_over(hair):
    rgb, mask = drawing(40, 70)
    rgb[mask & (rgb != INK).any(2)] = hair
    rgb[(rgb == INK).all(2)] = 0.03
    found = inklines.lines(rgb, mask)
    assert len(found) == 2 and min(x["strength"] for x in found) > 0.8


def test_a_small_shape_has_a_spine_of_numbers_and_an_empty_one_has_none():
    for tall, wide in ((1, 1), (1, 2), (2, 2), (1, 3), (3, 3)):
        mask = np.zeros((8, 9), bool)
        mask[2 : 2 + tall, 3 : 3 + wide] = True
        line = inklines.spine(mask, [0, 0])
        assert np.isfinite([[*q["middle"], q["wide"]] for q in line]).all()
        json.dumps(line, allow_nan=False)
    assert inklines.spine(np.zeros((8, 9), bool), [0, 0]) == []


def slow_bones(mask):
    """Zhang and Suen over the whole picture every time, as they wrote it."""
    on = np.pad(mask, 1)
    while True:
        before = on.copy()
        for turn in (0, 1):
            p = [np.roll(on, (-y, -x), (0, 1)) for y, x in inklines.AROUND]
            count = np.sum(p, 0)
            steps = np.sum([~a & b for a, b in zip(p, p[1:] + p[:1], strict=True)], 0)
            a, b = ((0, 2, 6), (0, 4, 6)) if turn else ((0, 2, 4), (2, 4, 6))
            free = ~np.all([p[i] for i in a], 0) & ~np.all([p[i] for i in b], 0)
            on = on & ~((count >= 2) & (count <= 6) & (steps == 1) & free)
        if (on == before).all():
            return on[1:-1, 1:-1]


def slow_grow(numbers, mask):
    out = np.pad(numbers, 1)
    while True:
        before = out
        for step, axis in ((1, 1), (-1, 1), (1, 0), (-1, 0)):
            out = np.where((out == 0) & np.pad(mask, 1), np.roll(before, step, axis), out)
        if (out == before).all():
            return out[1:-1, 1:-1]


@pytest.mark.parametrize("seed", range(12))
def test_only_looking_where_something_changed_gives_the_same(seed):
    dice = np.random.default_rng(seed)
    mask = pixels.grown(dice.random(dice.integers(3, 50, 2)) < 0.12, 1 + seed % 3)
    assert (inklines.bones(mask) == slow_bones(mask)).all()
    seeds = np.where(mask & (dice.random(mask.shape) < 0.05), dice.integers(1, 9, mask.shape), 0)
    assert (inklines._grow(seeds, mask) == slow_grow(seeds, mask)).all()


def test_a_large_picture_takes_seconds():
    y, x = np.mgrid[:1400, :1400]
    ball = (x - 700) ** 2 + (y - 700) ** 2 < 600**2
    start = time.perf_counter()
    assert inklines._grow(((x == 700) & (y == 700)).astype(int), ball).sum() == ball.sum()
    assert inklines._spread(ball & (x == 700), ball).sum() == ball.sum()
    assert len(inklines.spine(ball, [700, 100])) > 8
    assert time.perf_counter() - start < 15  # one of them alone took half a minute
