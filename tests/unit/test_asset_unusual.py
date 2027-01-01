# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
import pytest

from mrelay.asset import unusual

X, Z = np.meshgrid(np.arange(unusual.WIDE) * unusual.STEP, np.arange(unusual.HIGH) * unusual.STEP)


def face(seed, bump=None):
    a, b, c = np.random.default_rng(seed).normal(0, 0.03, 3)
    y = (0.5 + a) * X**2 + (0.25 + b) * (Z - 1) ** 2 + c * X * Z
    if bump:
        x, z, size = bump
        y = y + size * np.exp(-(((X - x) ** 2 + (Z - z) ** 2) / 0.15**2))
    y[((X - 0.45) / 0.25) ** 2 + ((Z - 1) / 0.1) ** 2 < 1] = np.nan
    return y


FINISHED = [face(i) for i in range(20)]


@pytest.mark.parametrize(
    ("bump", "place", "way"),
    [
        ((0, 1.55, -0.15), "额头", "靠前"),
        ((0.5, 0.48, 0.15), "脸颊", "靠后"),
        ((0, 0.7, -0.2), "鼻子", "靠前"),
    ],
)
def test_a_place_nobody_named_is_found(bump, place, way):
    first = unusual.unlike(face(99, bump), FINISHED)[0]
    assert first[0] == place and first[2] == way and first[1] > 1.5


def test_a_usual_face_has_little_to_say():
    assert all(times < 1.5 for s in range(50, 55) for _, times, _ in unusual.unlike(face(s), FINISHED))


def test_where_the_face_stands_does_not_matter():
    a, b = (unusual.unlike(face(99, (0, 1.55, -0.15)) + s, FINISHED) for s in (0, 3.0))
    assert [p for p, *_ in a] == [p for p, *_ in b] and np.allclose(
        [t for _, t, _ in a], [t for _, t, _ in b]
    )


def test_too_few_faces_are_refused():
    with pytest.raises(ValueError, match="at least"):
        unusual.unlike(face(1), FINISHED[:5])
