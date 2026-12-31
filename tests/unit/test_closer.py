"""Areas shut in by strokes, numbered the same at every size."""

import numpy as np

from mrelay.vision import closer


def sheet():
    a = np.full((90, 120, 3), [0.25, 0.35, 0.7])
    a[:, 58:61] = [0.05, 0.05, 0.2]
    return a


def test_a_stroke_parts_two_areas():
    number = closer.cells(sheet())[0] if isinstance(closer.cells(sheet()), tuple) else closer.cells(sheet())
    assert number[45, 20] != number[45, 100]
    assert number[10, 20] == number[80, 20]


def test_a_glint_does_not_part_anything():
    a = np.full((90, 120, 3), [0.25, 0.35, 0.7])
    a[40:50] = [0.30, 0.41, 0.78]
    assert closer.strokes(a)[42:48].max() < 0.45


def test_a_dark_line_is_a_stroke():
    ink = closer.strokes(sheet())
    assert ink[45, 59] > 0.9 and ink[45, 20] < 0.1
