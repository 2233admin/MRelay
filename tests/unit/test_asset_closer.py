import numpy as np
import pytest

from mrelay.asset import closer


def pictures():
    one = np.full((120, 160, 3), 200.0)
    other = one.copy()
    other[30:50, 100:120] = 0  # a great difference
    other[80:100, 20:40] = 120  # a smaller one
    return one, other


def test_the_worst_places_come_first_and_do_not_overlap():
    a, b = closer.spots(closer.unlike(*pictures(), 5), 2, 30)
    assert a[0] <= 100 and a[2] >= 120 and a[1] <= 30 and a[3] >= 50
    assert b[0] <= 20 and b[2] >= 40 and b[1] <= 80 and b[3] >= 100


def test_nothing_is_shown_where_nothing_differs():
    one, _ = pictures()
    assert closer.spots(closer.unlike(one, one, 5), 3, 30) == []


def test_a_line_a_pixel_aside_counts_far_less_than_a_missing_one():
    one, aside, gone = (np.full((60, 60, 3), 255.0) for _ in range(3))
    one[:, 30], aside[:, 31] = 0, 0
    assert closer.unlike(one, aside, 9).sum() < 0.3 * closer.unlike(one, gone, 9).sum()


def test_the_mean_is_the_mean():
    a = np.random.default_rng(0).random((9, 8))
    assert closer._mean(a, 3)[4, 4] == pytest.approx(a[3:6, 3:6].mean())
