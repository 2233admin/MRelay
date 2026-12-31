"""`groom.lines`: drawn lines against the relief of the model."""

import numpy as np
import pytest

pytest.importorskip("bpy")

from mrelay.character.groom import lines

SIZE = 300


def bent(shift=0, wide=1):
    """Five uneven curved lines, as a mask."""
    y, x = np.mgrid[:SIZE, :SIZE]
    out = np.zeros((SIZE, SIZE), bool)
    for k, at in enumerate((40, 74, 127, 171, 246)):
        out |= np.abs(x - at - shift - 12 * np.sin(y / (40 + 9 * k))) <= wide
    out[:20], out[-20:] = False, False
    return out


HAIR = np.ones((SIZE, SIZE), bool)


def test_the_same_lines_meet_and_lines_elsewhere_are_luck():
    same = lines.held(bent().astype(float), HAIR, bent())[0]
    away = lines.held(bent().astype(float), HAIR, bent(shift=14))[0]
    assert same["score"] > 0.95 and same["stray"] < 0.05
    assert away["score"] < 0.35 and away["stray"] > 0.4


def test_a_net_of_lines_everywhere_does_not_pay():
    """Whoever covers the head with creases meets every line and gains nothing."""
    x = np.mgrid[:SIZE, :SIZE][1]
    told = lines.held(bent().astype(float), HAIR, x % 6 < 2)[0]
    assert told["found"] > 0.8 and told["score"] < 0.3 and told["stray"] > 0.5


def test_what_is_missing_is_shown_and_a_drawing_without_lines_is_refused():
    half = bent()
    half[:, 150:] = False
    _, met, lost, _ = lines.held(bent().astype(float), HAIR, half)
    assert met[:, :110].any() and not lost[:, :110].any() and lost[:, 220:].any()
    with pytest.raises(ValueError, match="没有线"):
        lines.held(np.zeros((SIZE, SIZE)), HAIR, half)


def test_a_step_and_a_crease_are_relief_and_a_slope_is_not():
    x = np.mgrid[:60, :60][1].astype(float)
    up = np.zeros((60, 60, 3))
    up[..., 2] = 1
    assert not lines.relief(3 * x, up).any()  # steep, but smooth
    assert lines.relief(x + 6 * (x > 30), up)[30, 28:33].any()
    folded = up.copy()
    folded[:, 30:] = (0.8, 0, 0.6)
    assert lines.relief(x, folded)[30, 30]


@pytest.mark.parametrize("r", [1, 2, 5])
def test_near_is_a_disc(r):
    dot = np.zeros((21, 21), bool)
    dot[10, 10] = dot[0, 0] = True
    out, (y, x) = lines.near(dot, r), np.mgrid[:21, :21]
    assert np.array_equal(out, ((y - 10) ** 2 + (x - 10) ** 2 <= r * r + r) | (y**2 + x**2 <= r * r + r))
