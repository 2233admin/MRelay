import numpy as np
import pytest

from mrelay.character import likeness, trace
from mrelay.vision import raster

SKIN, HAIR = (1.0, 0.9, 0.84), (1.0, 0.56, 0.27)


def scene():
    """A drawing with hair above row 40 on a face, and a model that agrees with it."""
    model = np.full((100, 100), 2)
    model[:40] = 1
    return np.where((model == 1)[..., None], HAIR, SKIN), model, np.where(model == 1, 7, 0)


def test_what_agrees_is_right_and_what_does_not_is_named():
    rgb, model, lock = scene()
    drawn = likeness.drawing(rgb, likeness.colours(rgb, model == 1, model == 2))
    assert likeness.agreement(drawn, model) == 1 and likeness.compare(drawn, model, lock)[0] == []

    model[40:60, 10:30], lock[40:60, 10:30] = 1, 9  # a lock over the face
    model[20:40, 70:80] = 2  # and none where the drawing has some
    assert likeness.agreement(drawn, model) == pytest.approx(1 - 600 / 6200)
    assert [
        (w["kind"], w["lock"], w["wide"], w["tall"]) for w in likeness.compare(drawn, model, lock)[0]
    ] == [
        ("over", 9, 20, 20),
        ("bare", 7, 10, 20),
    ]
    # Where the drawings contradict each other a mistake counts for less, but it counts.
    weight = np.ones(drawn.shape)
    weight[40:60, 10:30] = 0.25
    assert likeness.agreement(drawn, model, weight) == pytest.approx(1 - 300 / 5900)


def test_an_iris_the_colour_of_hair_and_paper_do_not_count():
    rgb, model, _ = scene()
    two = likeness.colours(rgb, model == 1, model == 2)
    rgb = rgb.copy()
    rgb[60:70, 40:50] = HAIR
    rgb[80:, :20] = 1
    drawn = likeness.drawing(rgb, two)
    assert (drawn[60:70, 40:50] == 0).all() and (drawn[80:, :20] == 0).all()
    assert likeness.agreement(drawn, model) == 1


def test_colours_that_cannot_be_told_apart_are_refused():
    rgb, model, _ = scene()
    with pytest.raises(ValueError):
        likeness.colours(np.ones_like(rgb), model == 1, model == 2)
    with pytest.raises(ValueError):
        likeness.colours(rgb, model == 5, model == 2)


def test_the_triangle_in_front_wins_at_every_pixel():
    far = [(-1, -1, 5), (21, -1, 5), (-1, 21, 5)]
    near = [(2, 2, 1), (8, 2, 1), (2, 8, 3)]
    flat = [(0, 0, 0), (5, 5, 0), (10, 10, 0)]  # seen from its edge
    first, deep = raster.frontmost(np.array([far, near, flat], float), 10, 10)
    assert first[3, 3] == 1 and first[0, 0] == 0 and (first >= 0).all()
    assert (
        deep[2, 2] == pytest.approx(1) and deep[8, 2] == pytest.approx(3) and deep[0, 0] == pytest.approx(5)
    )
    alone, none = raster.frontmost(np.array([near], float), 10, 10)
    assert alone[9, 9] == -1 and none[9, 9] == np.inf
    # The same answer however many are done at a time.
    assert (raster.frontmost(np.array([far, near], float), 10, 10, chunk=1)[0] == first).all()


@pytest.mark.parametrize(
    "hair", [(0.25, 0.4, 0.9), (0.2, 0.13, 0.1), (0.17, 0.17, 0.2), (0.1, 0.12, 0.3), (0.8, 0.82, 0.86)]
)
def test_hair_is_hair_whatever_its_colour_and_ink_on_it_is_not(hair):
    rgb = np.array([[hair, SKIN, (1.0, 1.0, 1.0), np.array(hair) * 0.3]], float)
    two = likeness.apart(np.array(SKIN), np.array(hair))
    assert likeness.kinds(rgb, two).tolist() == [[1, 2, 0, 0]]


@pytest.mark.parametrize("wide", [200, 3000])
def test_the_strength_of_a_line_does_not_go_by_the_size_of_the_picture(wide):
    rgb = np.ones((160, wide, 3))
    rgb[20:140, 60:63] = 0.05
    dark, edge = trace.ink(rgb.mean(2)), trace.edge(rgb)
    assert dark[80, 58:66].max() > 0.9 and edge[80, 58:66].max() > 0.9
    assert dark[:, 100:].max() < 0.01 and edge[:, 100:].max() < 0.01
